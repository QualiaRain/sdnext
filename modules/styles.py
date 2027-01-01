from __future__ import annotations
from typing import TYPE_CHECKING
import re
import os
import csv
import json
import math
import time
import random
from hashlib import sha256
from modules import files_cache, shared, infotext, sd_checkpoint, sd_models, sd_vae
from modules.concurrency import get_executor
from modules.json_helpers import path_lock, writefile
from modules.logger import log

if TYPE_CHECKING:
    from modules.processing_class import StableDiffusionProcessing

debug_enabled = os.environ.get('SD_STYLES_DEBUG', None) is not None
reference_styles = os.path.join('data', 'art-styles.json') # part of the app: an update replaces it, so it is only read
restricted_sections = ('server', 'system-paths', 'huggingface', 'tokens', 'extensions', 'ui') # settings pages a style leaves alone: address, folders, downloads, keys, extensions and interface of the app
restricted_options = ('font', 'model_h1_llama_repo', 'caption_openclip_blip_model', 'disabled_extensions', 'scheduler_start', 'scheduler_end') # the same on other pages: a file to open, repositories to download, extensions to run, hours in which scheduled tasks run


class Style:
    def __init__(self, name: str, desc: str = "", prompt: str = "", negative_prompt: str = "", extra: str = "", wildcards: str = "", filename: str = "", preview: str = "", mtime: float = 0):
        self.name = name
        self.description = desc
        self.prompt = prompt
        self.negative_prompt = "" if negative_prompt is None else negative_prompt
        self.extra = extra
        self.wildcards = wildcards
        self.filename = filename
        self.preview = preview
        self.mtime = mtime


def merge_prompts(style_prompt: str, prompt: str) -> str:
    if style_prompt is None:
        return prompt
    if "{prompt}" in style_prompt:
        res = style_prompt.replace("{prompt}", prompt)
    else:
        original_prompt = prompt.strip()
        style_prompt = style_prompt.strip()
        parts = filter(None, (original_prompt, style_prompt))
        if original_prompt.endswith(","):
            res = " ".join(parts)
        else:
            res = ", ".join(parts)
    return res


def _split_choices(text: str) -> list[str]:
    """Split choices on '|' outside brackets, so [a|b] and (a|b) stay whole; text with unbalanced brackets splits on every '|' as before."""
    parts = []
    depth = 0
    start = 0
    for i, c in enumerate(text):
        if c in '<([{':
            depth += 1
        elif c in '>)]}':
            if depth > 0:
                depth -= 1
        elif c == '|' and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    if depth != 0:
        return text.split('|')
    parts.append(text[start:])
    return parts


def _append_style_to_template(template: str, style_prompt: str) -> str:
    style_prompt = style_prompt.strip()
    if not style_prompt:
        return template
    template = template.rstrip()
    separator = " " if template.endswith(",") else ", "
    return separator.join(filter(None, (template, style_prompt)))


def apply_styles_to_prompt(prompt, styles):
    for style in styles:
        prompt = merge_prompts(style, prompt)
    return prompt


def select_from_weighted_list(inner: str) -> str:
    def _split_weight(p: str):
        """Split 'name:weight' where the colon separator must not be inside brackets. Returns (name, wstr) or None."""
        depth = 0
        last_colon = -1
        for i, c in enumerate(p):
            if c in '<([{':
                depth += 1
            elif c in '>)]}':
                if depth > 0:
                    depth -= 1
            elif c == ':' and depth == 0:
                last_colon = i
        if last_colon < 0:
            return p, 1.0
        return p[:last_colon].strip(), p[last_colon + 1:].strip()

    if not inner or len(inner.strip()) == 0:
        return ''

    parts = [p.strip() for p in _split_choices(inner)]
    weighted: dict[str, float] = {}

    for p in parts:
        name, weight = _split_weight(p.rstrip(':')) # weight may end with a colon: 'name:weight:'
        try:
            w = float(weight)
            if w - w != 0: # inf and nan are text, not weights
                raise ValueError(weight)
        except Exception:
            name = p # not a weight, so the colon is part of the text
            w = 1.0
        weighted[name] = weighted.get(name, 0.0) + max(0.0, w)

    W = sum(weighted.values())
    if len(weighted) == 0:
        return inner
    if W == float('inf'): # finite weights whose sum overflows
        top = max(weighted.values())
        weighted = {k: v / top for k, v in weighted.items()}
        W = sum(weighted.values())
    if W <= 0.0: # every weight is zero: equal chances
        weighted = dict.fromkeys(weighted, 1.0)
        W = float(len(weighted))
    weighted = {k: v / W for k, v in weighted.items()} # normalize to sum=1
    names, weights = zip(*weighted.items(), strict=False)
    choice = random.choices(names, weights=weights, k=1)[0]
    return choice


def apply_curly_braces_to_prompt(prompt, seed=-1):
    # unweighted: woman with {white|green|{purple|yellow}} highlights and {red|blue} dress
    # weighted: woman with {white:0.6|green:0.2|{purple|yellow}} highlights and {red:.6|blue:.4} dress
    if not isinstance(prompt, str) or len(prompt) == 0:
        return prompt
    old_state = None
    if seed >= 0: # 0 is a seed like any other; a random seed (-1) was already resolved to a number by process_init
        old_state = random.getstate()
        random.seed(seed)
    prompt = prompt.strip()
    try:
        from modules.extra_networks import re_extra_net
        json.loads(re.sub(re_extra_net, '', prompt).strip(', \n')) # a json caption keeps its braces, with or without extra-network tags after it
        return prompt
    except Exception:
        pass
    try:
        pattern = re.compile(r'\{([^{}]*)\}', re.DOTALL) # innermost braces
        while True:
            m = pattern.search(prompt)
            if not m:
                break
            inner = m.group(1)
            choice = select_from_weighted_list(inner)
            prompt = prompt[:m.start()] + choice + prompt[m.end():] # replace this specific span (slice-based) to avoid accidental other replacements
    finally:
        if old_state is not None:
            random.setstate(old_state)
    return prompt


def apply_file_wildcards(prompt, replaced = None, not_found = None, recursion=0, seed=-1, p: StableDiffusionProcessing | None = None): # pylint: disable=unused-argument
    if not_found is None:
        not_found = []
    if replaced is None:
        replaced = []

    def check_wildcard_files(prompt, wildcard, files, file_only=True):
        trimmed = wildcard.replace('\\', os.path.sep).replace('/', os.path.sep).strip().lower()
        trailing_folder = trimmed.endswith(os.path.sep) # the documented folder form: __color/__
        trimmed = trimmed.strip(os.path.sep)
        if len(trimmed) == 0: # an empty name, such as a fill-in blank ____, names no file
            return prompt, False
        qualified = os.path.sep in trimmed and not trailing_folder
        root = os.path.join(wildcards_dir or '', '')
        for file in files:
            name = os.path.splitext(file[len(root):] if file.startswith(root) else os.path.basename(file))[0].lower() # path under the wildcards folder: folders above it never match
            if qualified:
                matched = name == trimmed
            elif file_only and not trailing_folder:
                matched = os.path.basename(name) == trimmed
            else:
                folders = os.path.sep + os.path.dirname(name) + os.path.sep
                matched = os.path.sep + trimmed + os.path.sep in folders # a folder under the wildcards folder
            if matched:
                try:
                    with open(file, encoding='utf-8-sig') as f: # a byte order mark, as Windows editors write, is not part of the first line
                        lines = f.readlines()
                        lines = [line.split('#')[0].strip('\n').strip() for line in lines]
                        lines = [line for line in lines if len(line) > 0]
                        if len(lines) > 0:
                            choice = random.choice(lines)
                            if '|' in choice:
                                choice = random.choice(choice.split('|')).strip(' []{}\n')
                            prompt = prompt.replace(f"__{wildcard}__", choice, 1)
                            if debug_enabled:
                                log.debug(f'Apply wildcard: select="{wildcard}" choice="{choice}" file="{file}" choices={len(lines)}')
                            replaced.append(wildcard)
                            return prompt, True
                except Exception as e:
                    log.error(f'Wildcards: wildcard={wildcard} file={file} {e}')
        if qualified or not file_only:
            return prompt, False
        return check_wildcard_files(prompt, wildcard, files, file_only=False)

    def get_wildcards(prompt):
        matches = re.findall(r'__(.*?)__', prompt)
        matches = [m for m in matches if m not in not_found]
        # matches = [m for m in matches if m not in replaced]
        return matches

    recursion += 1
    if not shared.opts.wildcards_enabled or recursion >= 10 or not isinstance(prompt, str) or len(prompt) == 0:
        return prompt, replaced, not_found
    wildcards = get_wildcards(prompt)
    if len(wildcards) == 0:
        return prompt, replaced, not_found
    wildcards_dir = files_cache.real_path(shared.opts.wildcards_dir)
    files = list(files_cache.list_files(wildcards_dir, ext_filter=[".txt"], recursive=True))
    if len(files) == 0:
        return prompt, replaced, not_found
    for wildcard in wildcards:
        prompt, found = check_wildcard_files(prompt, wildcard, files)
        if found and wildcard in not_found:
            not_found.remove(wildcard)
        elif not found and wildcard not in not_found:
            not_found.append(wildcard)
    prompt, replaced, not_found = apply_file_wildcards(prompt, replaced, not_found, recursion, seed) # recursive until we get early return
    return prompt, replaced, not_found


def apply_wildcards_to_prompt(prompt, all_wildcards, seed=-1, silent=False, p: StableDiffusionProcessing | None = None):
    if prompt is None or len(prompt) == 0:
        return prompt
    old_state = None
    if seed >= 0 and len(all_wildcards) > 0:
        old_state = random.getstate()
        random.seed(seed)
    replaced = {}
    t0 = time.time()
    for style_wildcards in all_wildcards:
        wildcards = [x.strip() for x in style_wildcards.replace('\n', ' ').split(";") if len(x.strip()) > 0]
        for wildcard in wildcards:
            try:
                what, words = wildcard.split("=", 1)
                if what in prompt:
                    words = [x.strip() for x in words.split(",") if len(x.strip()) > 0]
                    word = random.choice(words)
                    prompt = prompt.replace(what, word)
                    replaced[what] = word
            except Exception as e:
                log.error(f'Wildcards: wildcard="{wildcard}" error={e}')
    t1 = time.time()
    prompt, replaced_files, missing_files = apply_file_wildcards(prompt, [], [], recursion=0, seed=seed, p=p)
    t2 = time.time()
    if replaced and not silent:
        log.debug(f'Apply wildcards: {replaced} path="{shared.opts.wildcards_dir}" type=style time={t1-t0:.2f}')
    if (len(replaced_files) > 0 or len(missing_files) > 0) and not silent:
        log.debug(f'Apply wildcards: found={replaced_files} missing={missing_files} path="{shared.opts.wildcards_dir}" type=file seed={seed} time={t2-t1:.2f}')
        if p is not None:
            existing_wildcards = p.extra_generation_params.get('Wildcards', [])
            if p.batch_size > 1 and existing_wildcards == replaced_files:
                pass
            else:
                p.extra_generation_params['Wildcards'] = existing_wildcards + replaced_files
    if old_state is not None:
        random.setstate(old_state)
    return prompt


def get_reference_style():
    if getattr(shared.sd_model, 'sd_checkpoint_info', None) is None:
        return None
    name = shared.sd_model.sd_checkpoint_info.name
    name = name.replace('\\', '/').replace('Diffusers/', '')
    for k, v in shared.reference_models.items():
        model_file = os.path.splitext(v.get('path', '').split('@')[0])[0].replace('huggingface/', '')
        if k == name or model_file == name:
            return v.get('extras', None)
    return None


def is_restricted_option(name: str) -> bool:
    """whether a style has to leave the option out: it can come from a downloaded file and says how an image is made, not how the app runs, and what it sets is saved with the next change of the settings"""
    info = shared.opts.data_labels.get(name, None)
    section = getattr(info, 'section', None) or (None,)
    is_heading = getattr(getattr(info, 'component', None), '__name__', None) == 'HTML' # its text is placed in the settings page as it is
    return shared.is_restricted_override(name) or name in restricted_options or section[0] in restricted_sections or is_heading


def is_on(text: str) -> bool:
    return text.lower() not in ('false', 'no', 'off', 'none', '')


def option_value(name: str, value):
    """a value of a style as the type of its option, as a text file holds words and numbers only; raises an error when it does not fit"""
    default = shared.opts.get_default(name)
    if isinstance(default, bool) and isinstance(value, str):
        return is_on(value)
    if isinstance(default, str) and isinstance(value, bool): # infotext reads True and False as booleans
        return str(value).lower()
    if isinstance(default, list) and not isinstance(value, list):
        return [item.strip() for item in str(value).strip().removeprefix('[').removesuffix(']').split(',') if len(item.strip()) > 0]
    return value if default is None else finite(shared.opts.cast_value(name, value))


def finite(value):
    """the value, unless it is a number such as nan or 1e999: the settings are sent as json, which has none"""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f'not a number: {value}')
    return value


component_options = ('sd_vae', 'sd_unet', 'sd_unet_secondary', 'sd_text_encoder') # also take None, which their lists do not hold


def option_choices(name: str) -> list:
    """what an option offers, empty for one that takes any value or that a style leaves alone"""
    args = getattr(shared.opts.data_labels.get(name, None), 'component_args', None)
    if args is None or is_restricted_option(name):
        return []
    try:
        args = args() if callable(args) else args
    except Exception: # a list that is made with the ui
        return []
    return args.get('choices', None) or []


def is_listed(name: str, value) -> bool:
    """whether the option offers the value: any other one can be html for the page or a repository whose code its loader runs"""
    choices = option_choices(name)
    if len(choices) == 0 or (shared.opts.data_labels[name].component.__name__ == 'DropdownEditable' and name != 'sd_text_encoder'): # also takes a text of its own
        return True
    if name == 'sd_text_encoder' and is_own_encoder(value):
        return True
    if name in component_options and (value == 'None' or (name == 'sd_vae' and sd_vae.find_vae_by_name(value) is not None)): # the text of an image names a vae without its extension
        return True
    return all(item in choices for item in (value if isinstance(value, list) else [value]))


def is_own_encoder(name: str) -> bool:
    """whether a text encoder that is not in the list is on this computer: a file with weights, or a repository that was downloaded when it was selected"""
    from modules.api.helpers import is_foreign_share
    if name.lower().endswith(('.safetensors', '.gguf')):
        return not is_foreign_share(name, ()) and os.path.isfile(name)
    parts = name.split('/') # owner, repository and the folder in it
    return len(parts) > 1 and all(re.fullmatch(r'\w[\w.-]*', part) for part in parts) and os.path.isdir(os.path.join(shared.opts.hfcache_dir, f'models--{"--".join(parts[:2])}'))


def is_image_format(name: str) -> bool:
    """whether images can be saved in the format: any other name becomes the ending of a jpg, and one named html is opened as a page"""
    from PIL import Image
    ext = f'.{str(name).lower().strip(" .")}'
    return ext == '.exr' or Image.registered_extensions().get(ext, None) in Image.SAVE # some can only be read


def is_listed_detailer(names: str | list) -> bool:
    """whether each name is a detailer model the app lists: any other can name a repository, and the loaders of some models run the code it holds"""
    names = names if isinstance(names, list) else re.split(r'[\n,;]+', str(names))
    listed = getattr(shared.detailer, 'list', {})
    return all(name.split(':', 1)[0].strip() in listed for name in names if len(name.strip()) > 0)


def apply_styles_to_extra(p, style: Style):
    from fastapi.exceptions import HTTPException
    from modules.api.helpers import validate_extra
    if style is None:
        return
    name_map = {
        'sampler': 'sampler_name',
        'size-1': 'width',
        'size-2': 'height',
        'model': 'sd_model_checkpoint',
        'vae': 'sd_vae',
        'unet': 'sd_unet',
        'te': 'sd_text_encoder',
        'refine': 'enable_hr',
        'hires': 'hr_force',
    }
    name_exclude = [
        'size',
    ]
    vae_types = {'TAESD': 'Tiny', 'Micro': 'Micro', 'Remote': 'Remote', 'REPA-E': 'Repa'} # the infotext's vae word for each decode type that is not the full vae
    reference_style = get_reference_style()
    reference = infotext.parse(reference_style) if shared.opts.extra_network_reference_values else {}
    extra = reference.copy()
    style_extra = apply_wildcards_to_prompt(style.extra, [style.wildcards], silent=True, p=p)
    style_extra = ' ' + re.sub(r'(size\s*:\s*\d+)X(\d+)', r'\1x\2', style_extra, flags=re.IGNORECASE) # values keep their case: names of models, vae and other settings are matched as written; keys are lowercased below
    names = {} # a key repeated in another case is the same key: the last value is used
    style_extra = infotext.re_param.sub(lambda m: m.group(0).replace(m.group(1), names.setdefault(m.group(1).lower(), m.group(1)), 1), style_extra)
    parsed = infotext.parse(style_extra)
    # a leading key not in infotext's recognized-keyword list (e.g. 'Model:') gets swallowed into
    # a phantom prompt and dropped; recover it via a second parse() pass, merged before the
    # remainder so later duplicates still win, then strip any stray prompt/negative-prompt key
    leaked = parsed.pop('Prompt', None)
    parsed.pop('Negative prompt', None)
    if leaked:
        extra.update(infotext.parse(leaked))
    extra.update(parsed)
    for key in [k for k in extra if k.lower() in ('prompt', 'negative prompt')]:
        extra.pop(key)
    has_prompt = (style.prompt is not None) and len(style.prompt) > 2
    has_negative = (style.negative_prompt is not None) and len(style.negative_prompt) > 2
    if debug_enabled:
        log.trace(f'Apply style extra: {extra}')

    params = []
    settings = []
    skipped = []

    for k, v in extra.items():
        k = k.lower().replace(' ', '_')
        if k in name_map: # rename some fields
            k = name_map[k]
        if k in name_exclude: # exclude some fields
            continue
        if k == 'sd_vae' and v in vae_types and (v == 'TAESD' or v not in sd_vae.vae_dict): # what an image decoded another way records as its vae: a decode type and not a vae name, set as an override of this value sets it; a vae file with one of the other names is selected, as before
            k, v = 'vae_type', vae_types[v]
        if isinstance(v, str) and v not in (choices := option_choices(k)): # a choice written in another case
            v = next((choice for choice in (*choices, *(['None'] if k in component_options else [])) if isinstance(choice, str) and choice.lower() == v.lower()), v)
        if k in ('sd_model_checkpoint', 'sd_model_refiner') and not (k == 'sd_model_refiner' and v == 'None'): # a style can come from a downloaded file: it selects one of the user's models and does not fetch another
            model = sd_checkpoint.find_known_checkpoint(str(v)) # also a name such as 1.5, which is read as a number
            if model is None:
                log.warning(f'Apply style: name="{style.name}" option={k} model="{v}" not found')
                skipped.append(f'{k}={v}')
                continue
            v = model
        is_bool_text = isinstance(v, str) and v.lower() in ('true', 'false')
        if hasattr(p, k):
            orig = getattr(p, k)
            if orig is not None and not isinstance(orig, (bool, int, float, str)): # not a value to set: a method such as 'comment', which is also a name in the text of an image, or a list such as 'styles'
                skipped.append(f'{k}={v}')
                continue
            is_bool = isinstance(orig, bool)
            if is_bool_text and not is_bool:
                # Processing subclasses inherit parameter annotations from their base constructors.
                for cls in type(p).__mro__:
                    annotations = getattr(cls, '__annotations__', {})
                    init_annotations = getattr(vars(cls).get('__init__'), '__annotations__', {})
                    if k in annotations or k in init_annotations:
                        annotation = annotations.get(k, init_annotations.get(k))
                        if isinstance(annotation, str):
                            annotation = annotation.replace(' ', '').strip("'\"")
                        is_bool = annotation in (bool, bool | None, 'bool', 'bool|None', 'None|bool', 'Optional[bool]', 'typing.Optional[bool]')
                        break
            try:
                if is_bool and isinstance(v, str):
                    v = is_on(v)
                elif orig is None:
                    v = option_value(k, v)
                elif type(orig) != type(v) and not (type(orig) == int and type(v) == float): # dont convert float to int
                    v = type(orig)(v)
                finite(v)
                if k == 'detailer_models' and not is_listed_detailer(v):
                    raise ValueError(f'model not found: {v}')
                if k in ('samples_format', 'grid_format') and not is_image_format(v):
                    raise ValueError(f'unknown image format: {v}')
                validate_extra({k: v}) # a style can come from a downloaded file and a request can name any style
                setattr(p, k, v)
            except (HTTPException, AttributeError, OverflowError, TypeError, ValueError) as e: # the rest of the style is still applied
                log.warning(f'Apply style: name="{style.name}" param={k} {getattr(e, "detail", e)}')
                skipped.append(f'{k}={v}')
                continue
            if debug_enabled:
                log.trace(f'Apply style param: {k}={v}')
            params.append(f'{k}={v}')
        elif is_restricted_option(k): # the value would stay set
            log.warning(f'Apply style: name="{style.name}" option={k} is restricted')
            skipped.append(f'{k}={v}')
        elif k == 'detailer_args' and not is_listed_detailer(v):
            log.warning(f'Apply style: name="{style.name}" option={k} model="{v}" not found')
            skipped.append(f'{k}={v}')
        elif shared.opts.data_labels.get(k, None) is not None:
            try:
                v = option_value(k, v)
                if k not in ('sd_model_checkpoint', 'sd_model_refiner') and not is_listed(k, v): # a model is checked above, as it has more names than the one in the list
                    raise ValueError(f'not a choice: {v}')
            except (OverflowError, TypeError, ValueError) as e: # it would stay set
                log.warning(f'Apply style: name="{style.name}" option={k} {e}')
                skipped.append(f'{k}={v}')
                continue
            if debug_enabled:
                log.trace(f'Apply style setting: {k}={v}')
            shared.opts.data[k] = v
            if k == 'sd_model_checkpoint':
                sd_models.reload_model_weights()
            if k == 'sd_vae':
                sd_vae.reload_vae_weights()
            settings.append(f'{k}={v}')
        else:
            if debug_enabled:
                log.trace(f'Apply style skip: {k}={v}')
            skipped.append(f'{k}={v}')
    log.debug(f'Apply style: name="{style.name}" prompt={has_prompt} negative={has_negative} params={params} settings={settings} unknown={skipped} reference={reference}')


def as_text(value) -> str:
    """a field of a style file: one written by hand or by another app can also hold null or a number"""
    return '' if value is None else str(value)


class StyleDatabase:
    def __init__(self, opts):
        from modules import paths

        self.no_style = Style("None")
        self.styles = {}
        self.path = opts.styles_dir
        self.built_in = opts.extra_networks_styles
        if os.path.isfile(opts.styles_dir) or opts.styles_dir.endswith(".csv"):
            legacy_file = opts.styles_dir
            self.load_csv(legacy_file)
            opts.styles_dir = os.path.join(paths.models_path, "styles")
            self.path = opts.styles_dir
            try:
                os.makedirs(opts.styles_dir, exist_ok=True)
                self.save_styles(opts.styles_dir, verbose=True, overwrite=False)
                log.debug(f'Migrated styles: file="{legacy_file}" folder="{opts.styles_dir}"')
                self.reload()
            except Exception as e:
                log.error(f'styles failed to migrate: file="{legacy_file}" error={e}')
        if not os.path.isdir(opts.styles_dir):
            opts.styles_dir = os.path.join(paths.models_path, "styles")
            self.path = opts.styles_dir
            try:
                os.makedirs(opts.styles_dir, exist_ok=True)
            except Exception:
                pass

    def style_name(self, style: dict, fn: str, prefix: str | None = None) -> str:
        """the name a style is listed by: its own one below the folder of its file"""
        name = re.sub(r'[\t\r\n]', '', as_text(style.get('name')) or os.path.splitext(os.path.basename(fn))[0]).strip()
        return os.path.join(prefix if prefix is not None else os.path.dirname(os.path.relpath(fn, self.path)), name)

    def new_style(self, name: str) -> tuple[str, str]:
        """a name that is not in use, made from the one given, and a file for it"""
        count = 1
        while True:
            unique = name if count == 1 else f'{name} {count}'
            fn = os.path.join(self.path, sha256(json.dumps(unique).encode()).hexdigest()[0:8] + '.json')
            if unique not in self.styles and not os.path.exists(fn):
                return unique, fn
            count += 1

    def save_style(self, name: str, fn: str, values: dict) -> str:
        """write the values into the style with this name and return the file: the other styles of the file stay, and a changed style of the app becomes an own one"""
        is_reference = fn == reference_styles
        with path_lock(fn):
            data, style = self.read_style(name, fn)
            if is_reference:
                own_name, fn = self.new_style(style['name'])
                data = style = {**style, 'name': own_name}
            style.setdefault('name', name)
            style.update(values)
            writefile(data, fn, silent=True)
        return fn

    def delete_style(self, name: str, fn: str) -> bool:
        """take the style with this name out of its file, and remove the file when it holds no other"""
        if fn == reference_styles:
            log.warning(f'Style delete: name="{name}" file="{fn}" is part of the app')
            return False
        with path_lock(fn):
            data, style = self.read_style(name, fn)
            if isinstance(data, list) and len(data) > 1:
                writefile([entry for entry in data if entry is not style], fn, silent=True)
            elif os.path.exists(fn):
                os.remove(fn)
        return True

    def read_style(self, name: str, fn: str) -> tuple[dict | list, dict]:
        """content of a style file and the part of it that is the style: a file holds one style or a list of them"""
        data = {} # a style that was not saved before
        if os.path.exists(fn):
            with open(fn, encoding='utf-8') as f:
                data = json.load(f)
        if isinstance(data, dict):
            return data, data
        prefix = 'Reference' if fn == reference_styles else None
        found = [style for style in data if self.style_name(style, fn, prefix) == name]
        if len(found) == 0:
            raise ValueError(f'style not found: name="{name}" file="{fn}"')
        return data, found[-1] # the last one of a name is the one that is listed

    def load_style(self, fn, prefix=None):
        new_style = None
        try:
            with open(fn, encoding='utf-8') as f:
                all_styles = json.load(f)
            if type(all_styles) is dict:
                all_styles = [all_styles]
            for style in all_styles:
                if type(style) is not dict or "name" not in style:
                    raise ValueError('cannot parse style')
                name = self.style_name(style, fn, prefix)
                new_style = Style(
                    name=name,
                    desc=as_text(style.get('description', name)),
                    prompt=as_text(style.get("prompt", "")),
                    negative_prompt=as_text(style.get("negative", "")),
                    extra=as_text(style.get("extra", "")),
                    wildcards=as_text(style.get("wildcards", "")),
                    preview=style.get("preview", None),
                    filename=fn,
                    mtime=os.path.getmtime(fn),
                )
                # key by the prefixed name so styles with the same base name in different
                # subfolders do not collide and overwrite each other
                if name in self.styles:
                    log.warning(f'Style duplicate name: name="{name}" file="{fn}" existing="{self.styles[name].filename}"')
                self.styles[name] = new_style
        except Exception as e:
            log.error(f'Failed to load style: file="{fn}" error={e}')
        return new_style

    def reload(self):
        t0 = time.time()
        self.styles.clear()

        def list_folder(folder):
            import concurrent.futures
            future_items = {}
            style_files = list(files_cache.list_files(folder, ext_filter=['.json'], recursive=files_cache.not_hidden))
            with get_executor(max_workers=shared.max_workers) as executor:
                for fn in style_files:
                    future_items[executor.submit(self.load_style, fn, None)] = fn
                if self.built_in:
                    future_items[executor.submit(self.load_style, reference_styles, 'Reference')] = reference_styles
                for future in concurrent.futures.as_completed(future_items):
                    future.result()

        self.built_in = shared.opts.extra_networks_styles
        list_folder(self.path)
        self.styles = dict(sorted(self.styles.items(), key=lambda style: style[1].filename))
        t1 = time.time()
        log.info(f'Available Styles: path="{self.path}" items={len(self.styles.keys())} time={t1-t0:.2f}')

    def find_style(self, name):
        found = [style for style in self.styles.values() if style.name == name]
        return found[0] if len(found) > 0 else self.no_style

    def get_style_prompts(self, styles):
        if styles is None:
            return []
        if not isinstance(styles, list):
            log.error(f'Styles invalid: {styles}')
            return []
        return [self.find_style(x).prompt for x in styles]

    def get_negative_style_prompts(self, styles):
        if styles is None:
            return []
        if not isinstance(styles, list):
            log.error(f'Styles invalid: {styles}')
            return []
        return [self.find_style(x).negative_prompt for x in styles]

    def apply_styles_to_prompts(self, prompts, negatives, styles, seeds, p: StableDiffusionProcessing | None = None):
        if styles is None:
            return prompts, negatives
        if not isinstance(styles, list):
            log.error(f'Styles invalid styles: {styles}')
            return prompts, negatives
        if prompts is None or not isinstance(prompts, list):
            log.error(f'Styles invalid prompts: {prompts}')
            return prompts, negatives
        if seeds is None or not isinstance(seeds, list):
            log.error(f'Styles invalid seeds: {seeds}')
            return prompts, negatives
        if p is not None: # new lists on every call: copies of p, such as the cells of an xyz grid, share the lists of the first call
            p.all_templates = list(prompts)
            p.all_negative_templates = list(negatives)

        jobid = shared.state.begin('Styles')
        parsed_positive = []
        parsed_negative = []
        random_state = random.getstate()

        for i in range(len(prompts)):
            if seeds[i] >= 0:
                random.seed(seeds[i])
            prompt = prompts[i]
            prompt = apply_curly_braces_to_prompt(prompt, seeds[i])
            prompt = apply_styles_to_prompt(prompt, [self.find_style(x).prompt for x in styles])
            prompt = apply_wildcards_to_prompt(prompt, [self.find_style(x).wildcards for x in styles], seeds[i], p=p)
            parsed_positive.append(prompt)
            style_prompts = ' '.join([self.find_style(x).prompt for x in styles])
            p.all_templates[i] = _append_style_to_template(p.all_templates[i], style_prompts)
        for i in range(len(negatives)):
            if seeds[i] >= 0:
                random.seed(seeds[i])
            prompt = negatives[i]
            prompt = apply_curly_braces_to_prompt(prompt, seeds[i])
            prompt = apply_styles_to_prompt(prompt, [self.find_style(x).negative_prompt for x in styles])
            prompt = apply_wildcards_to_prompt(prompt, [self.find_style(x).wildcards for x in styles], seeds[i], p=p)
            parsed_negative.append(prompt)
            style_negative = ' '.join([self.find_style(x).negative_prompt for x in styles])
            p.all_negative_templates[i] = _append_style_to_template(p.all_negative_templates[i], style_negative)

        random.setstate(random_state)
        shared.state.end(jobid)
        return parsed_positive, parsed_negative

    def get_templates(self, prompt, negative, styles):
        """The prompts as typed, each followed by the text of its styles: the form in which a generation text keeps them, from which a paste takes the styles off again"""
        return _append_style_to_template(prompt, ' '.join(self.get_style_prompts(styles))), _append_style_to_template(negative, ' '.join(self.get_negative_style_prompts(styles)))

    def apply_styles_to_prompt(self, prompt, styles, wildcards:bool=True):
        if styles is None:
            return prompt
        if not isinstance(styles, list):
            log.error(f'Styles invalid: {styles}')
            return prompt
        prompt = apply_styles_to_prompt(prompt, [self.find_style(x).prompt for x in styles])
        if wildcards:
            prompt = apply_wildcards_to_prompt(prompt, [self.find_style(x).wildcards for x in styles])
        return prompt

    def apply_negative_styles_to_prompt(self, prompt, styles, wildcards:bool=True):
        if styles is None:
            return prompt
        if not isinstance(styles, list):
            log.error(f'Styles invalid: {styles}')
            return prompt
        prompt = apply_styles_to_prompt(prompt, [self.find_style(x).negative_prompt for x in styles])
        if wildcards:
            prompt = apply_wildcards_to_prompt(prompt, [self.find_style(x).wildcards for x in styles])
        return prompt

    def apply_styles_to_extra(self, p):
        if len(getattr(p, 'original_prompt', '')) == 0:
            p.original_prompt = p.prompt
        if len(getattr(p, 'original_negative', '')) == 0:
            p.original_negative = p.negative_prompt

        if p.styles is None:
            return
        if p.styles is None or not isinstance(p.styles, list):
            log.error(f'Styles invalid: {p.styles}')
            return

        for style in p.styles:
            if style is None or style == '':
                continue
            s = self.find_style(style)
            if s == self.no_style:
                log.warning(f'Apply style: name="{style}" not found')
                continue
            apply_styles_to_extra(p, s)

    def extract_comments(self, p):
        if not isinstance(p.prompt, str):
            return
        comments = []

        def remove_comment(match):
            comments.append(match.group().replace('/*', '').replace('*/', ''))
            return ''

        prompt = re.sub(r'/\*.*?\*/', remove_comment, p.prompt, flags=re.DOTALL)
        if comments:
            p.prompt = prompt
            p.extra_generation_params['Comment'] = ', '.join(comments)

    def save_styles(self, path, verbose=False, *, overwrite=True):
        def already_migrated(filename, style):
            if not os.path.isfile(filename):
                return False
            try:
                with open(filename, encoding='utf-8') as f:
                    return json.load(f) == style
            except (OSError, ValueError, RecursionError):
                return False

        mode = 'w' if overwrite else 'x'
        for name in list(self.styles):
            style = {
                "name": name,
                "prompt": self.styles[name].prompt,
                "negative": self.styles[name].negative_prompt,
                "extra": "",
                "preview": "",
            }
            keepcharacters = (' ','.','_')
            basename = "".join(c for c in name if c.isalnum() or c in keepcharacters).strip()
            stem = os.path.join(path, basename)
            fn = stem + ".json"
            try:
                suffix = 0
                while True:
                    try:
                        with open(fn, mode, encoding='utf-8') as f:
                            json.dump(style, f, indent=2)
                        if verbose:
                            log.debug(f'Saved style: name={name} file="{fn}"')
                        break
                    except FileExistsError:
                        if overwrite:
                            raise
                        if already_migrated(fn, style):
                            break
                        suffix += 1
                        fn = f"{stem}_{suffix}.json"
            except Exception as e:
                log.error(f'Failed to save style: name={name} file="{path}" error={e}')
        count = len(list(self.styles))
        if count > 0:
            log.debug(f'Saved styles: folder="{path}" items={count}')

    def load_csv(self, legacy_file):
        if not os.path.isfile(legacy_file):
            return
        with open(legacy_file, encoding="utf-8-sig", newline='') as file:
            reader = csv.DictReader(file, skipinitialspace=True)
            num = 0
            for row in reader:
                try:
                    name = row["name"]
                    prompt = row["prompt"] if "prompt" in row else row["text"]
                    negative = row.get("negative_prompt", "") if "negative_prompt" in row else row.get("negative", "")
                    self.styles[name] = Style(name, desc=name, prompt=prompt, negative_prompt=negative)
                    log.debug(f'Migrated style: {self.styles[name].__dict__}')
                    num += 1
                except Exception:
                    log.error(f'Styles error: file="{legacy_file}" row={row}')
            log.info(f'Load legacy styles: file="{legacy_file}" loaded={num} created={len(list(self.styles))}')
