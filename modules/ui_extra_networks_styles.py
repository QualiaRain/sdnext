import os
import html
import json
from datetime import datetime
from modules import shared, extra_networks, ui_extra_networks, styles
from modules.logger import log


class ExtraNetworksPageStyles(ui_extra_networks.ExtraNetworksPage):
    def __init__(self):
        super().__init__('Style')

    def refresh(self):
        shared.prompt_styles.reload()

    def parse_desc(self, desc):
        if not isinstance(desc, str):
            desc = ''
        lines = desc.strip().split("\n") if desc else []
        params = { 'name': '', 'description': '', 'prompt': '', 'negative': '', 'extra': '', 'wildcards': ''}
        found = ''
        for line in lines:
            line = line.strip()
            if line.lower().startswith('name:'):
                found = 'name'
                params['name'] = line[5:].strip()
            elif line.lower().startswith('description:'):
                found = 'description'
                params['description'] = line[12:].strip()
            elif line.lower().startswith('prompt:'):
                found = 'prompt'
                params['prompt'] = line[7:].strip()
            elif line.lower().startswith('negative:'):
                found = 'negative'
                params['negative'] = line[9:].strip()
            elif line.lower().startswith('extra:'):
                found = 'extra'
                params['extra'] = line[6:].strip()
            elif line.lower().startswith('wildcards:'):
                found = 'wildcards'
                params['wildcards'] = line[10:].strip()
            elif found != '':
                params[found] += '\n' + line
        if params['name'] == '':
            return None
        if params['description'] == '':
            params['description'] = params['name']
        return params

    def create_style(self, prompt: str, negative: str) -> dict | None:
        """item for a style with the text of an image: the style that has this text, else a new one named by its first words"""
        from modules.images import FilenameGenerator
        words = FilenameGenerator(p=None, seed=None, prompt=prompt, image=None, grid=False).prompt_words()
        if len(words) == 0:
            return None
        for name, style in list(shared.prompt_styles.styles.items()):
            if (style.prompt, style.negative_prompt) == (prompt, negative) and os.path.exists(style.filename):
                return self.create_item(name)
        name, fn = shared.prompt_styles.new_style(words)
        return {
            "type": 'Style',
            "name": name,
            "title": name,
            "filename": fn,
            "preview": None,
            "description": '',
            "prompt": prompt,
            "negative": negative,
            "extra": '',
            "wildcards": '',
            "local_preview": f"{os.path.splitext(fn)[0]}.{shared.opts.samples_format}",
            "is_new": True,
        }

    def create_item(self, k):
        item = None
        try:
            style = shared.prompt_styles.styles.get(k)
            fn = os.path.splitext(getattr(style, 'filename', ''))[0]
            name = getattr(style, 'name', '')
            if name == '':
                return item
            txt = f'Prompt: {getattr(style, "prompt", "") or ""}'
            if len(getattr(style, 'negative_prompt', '') or '') > 0:
                txt += f'\nNegative: {style.negative_prompt}'
            item = {
                "type": 'Style',
                "name": name,
                "title": k,
                "alias": os.path.splitext(os.path.basename(style.filename))[0],
                "filename": style.filename,
                "preview": style.preview if getattr(style, 'preview', None) is not None and style.preview.startswith('data:') else None,
                "description": style.description if getattr(style, 'description', None) is not None and len(style.description) > 0 else txt,
                "prompt": getattr(style, 'prompt', ''),
                "negative": getattr(style, 'negative_prompt', ''),
                "extra": getattr(style, 'extra', ''),
                "wildcards": getattr(style, 'wildcards', ''),
                "local_preview": f"{fn}.{shared.opts.samples_format}",
                "onclick": '"' + html.escape(f"""return selectStyle({json.dumps(name)})""") + '"',
                "mtime": datetime.fromtimestamp(int(getattr(style, 'mtime', 0))), # a date as on the other pages: shown in the details and parsed when the cards are sorted
                "size": os.path.getsize(style.filename),
            }
        except Exception as e:
            log.debug(f'Networks error: type=style file="{k}" {e}')
        return item

    def list_items(self):
        items = [self.create_item(k) for k in list(shared.prompt_styles.styles)]
        items = [item for item in items if item is not None]
        self.update_all_previews(items)
        default = self.create_action_item('Clear all', 'return clearAllStyles()')
        return [default, *items]

    def create_html(self, item, tabname: str):
        url = ui_extra_networks.embedded_preview_url(item.get('preview', None))
        if url is not None: # card links the embedded preview instead of inlining it, the item keeps its data uri for the api and the details view
            item = {**item, 'preview': url}
        return super().create_html(item, tabname)

    def allowed_directories_for_previews(self):
        return [v for v in [shared.opts.styles_dir] if v is not None] + ['html']


class ExtraNetworkStyles(extra_networks.ExtraNetwork):
    def __init__(self):
        super().__init__('style')
        self.indexes = {}

    def activate(self, p, params_list, *args, **kwargs):
        for param in params_list:
            if len(param.items) > 0:
                style = None
                search = param.items[0]
                # style = shared.prompt_styles.find_style(param.items[0])
                match = [s for s in shared.prompt_styles.styles.values() if s.name == search]
                if len(match) > 0:
                    style = match[0]
                else:
                    match = [s for s in shared.prompt_styles.styles.values() if s.name.startswith(search)]
                    if len(match) > 0:
                        i = self.indexes.get(search, 0)
                        self.indexes[search] = (i + 1) % len(match)
                        style = match[self.indexes[search]]
                if style is not None:
                    p.styles.append(style.name)
                    p.prompts = [styles.merge_prompts(style.prompt, prompt) for prompt in p.prompts]
                    p.negative_prompts = [styles.merge_prompts(style.negative_prompt, prompt) for prompt in p.negative_prompts]
                    styles.apply_styles_to_extra(p, style)

    def deactivate(self, p, force=False):
        pass
