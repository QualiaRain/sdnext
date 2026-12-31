# pylint: disable=unused-argument

import os
import re
from modules import shared, processing, sd_samplers, sd_models, sd_vae, sd_unet
from modules.api.helpers import validate_extra
from modules.logger import log


re_range = re.compile(r'([-+]?[0-9]*\.?[0-9]+)-([-+]?[0-9]*\.?[0-9]+):?([0-9]+)?')
re_plain_comma = re.compile(r"(?<!\\),")


def restore_comma(val: str):
    return val.replace(r"\,", ",")


def split_values(vals: str) -> list[str]:
    return [restore_comma(x.strip()) for x in re_plain_comma.split(vals) if x.strip()]


def apply_field(field):
    def fun(p, x, xs):
        log.debug(f'XYZ grid apply field: {field}={x}')
        setattr(p, field, x)
    return fun


def apply_task_arg(field):
    def fun(p, x, xs):
        log.debug(f'XYZ grid apply task-arg: {field}={x}')
        p.task_args[field] = x
    return fun


def apply_task_args(p, x, xs):
    for section in x.split(';'):
        k, v = section.split('=')
        k, v = k.strip(), v.strip()
        if v.replace('.','',1).isdigit():
            v = float(v) if '.' in v else int(v)
        p.task_args[k] = v
        log.debug(f'XYZ grid apply task-arg: {k}={type(v)}:{v}')


def apply_processing(p, x, xs):
    for section in x.split(';'):
        k, v = section.split('=', 1)
        k, v = k.strip(), v.strip()
        if v.replace('.','',1).isdigit():
            v = float(v) if '.' in v else int(v)
        found = 'existing' if hasattr(p, k) else 'new'
        setattr(p, k, validate_extra({k: v})[k]) # an api request can name any attribute
        if k == 'prompt':
            p.all_prompts = None
        elif k == 'negative_prompt':
            p.all_negative_prompts = None
        elif k == 'seed':
            p.all_seeds = None
        log.debug(f'XYZ grid apply processing-arg: type={found} {k}={type(v)}:{v} ')


option_changes = {} # option -> value before the running grid first wrote it, filled by set_option and put back by the settings helper
option_absent = object()


def remember_option(key):
    option_changes.setdefault(key, shared.opts.data.get(key, option_absent))


def set_option(key, value):
    """Write an option for the cells of a grid; the settings helper restores every option written this way, whatever the axis."""
    remember_option(key)
    shared.opts.data[key] = value


def apply_options(p, x, xs):
    for section in x.split(';'):
        k, v = section.split('=')
        k, v = k.strip(), v.strip()
        if v.replace('.','',1).isdigit():
            v = float(v) if '.' in v else int(v)
        if k in shared.restricted_opts: # left out as in a request override: they name the output folders
            log.warning(f'XYZ grid apply options: {k} is restricted')
            continue
        found = 'existing' if v in shared.opts.data else 'new'
        set_option(k, v)
        log.debug(f'XYZ grid apply options: type={found} {k}={type(v)}:{v} ')
        if k in model_options: # these act on the loaded model only when they are applied: written alone, they change nothing until a later load
            model_options[k](p, v, xs)


def apply_setting(field):
    def fun(p, x, xs):
        t = type(shared.opts.get(field))
        if t == bool:
            if isinstance(x, bool):
                x = bool(x)
            elif isinstance(x, str):
                x = x.lower() in ['true', 't', 'yes', 'y', 'on']
            elif isinstance(x, int) or isinstance(x, float):
                x = x > 0
            else:
                x = False
        elif t == int:
            x = int(x)
        elif t == float:
            x = float(x)
        elif t == str:
            x = str(x)
        log.debug(f'XYZ grid apply setting: {field}={t}:{x}')
        set_option(field, x)
    return fun


def attention_options() -> list:
    """Attention settings an axis can change; the stack helper restores exactly this set."""
    from modules import attention
    return ['cross_attention_optimization', 'hf_attention', *attention.reapply_options()]


def apply_attention(field):
    def fun(p, x, xs):
        from modules import attention
        apply_setting(field)(p, x, xs)
        attention.reapply() # backends read their settings when the chain is built, so a write on its own changes nothing
        owner = next((backend for backend in attention.registry.backends.values() if field in backend.options), None)
        plan = attention.get_plan()
        if owner is not None and plan is not None and owner.name not in plan.chain():
            log.warning(f'XYZ grid apply attention: {field} is read by "{owner.label}" which is not in the active chain={plan.chain()}')
    return fun


def apply_attention_dispatcher(p, x, xs):
    from modules import attention
    value = '' if str(x).strip().lower() in ['none', 'default'] else str(x).strip()
    shared.opts.data['hf_attention'] = value
    if shared.sd_loaded:
        attention.set_attention_dispatcher(shared.sd_model)
    log.debug(f'XYZ grid apply attention: dispatcher="{value}"')


def save_attention() -> dict:
    return {field: shared.opts.data[field] for field in attention_options() if field in shared.opts.data}


def restore_attention(saved: dict):
    """Put back whatever an attention axis changed, keys it introduced included, then rebuild what reads them."""
    from modules import attention
    changed = []
    for field in attention_options():
        if (field in saved) == (field in shared.opts.data) and saved.get(field, None) == shared.opts.data.get(field, None):
            continue
        changed.append(field)
        if field in saved:
            shared.opts.data[field] = saved[field]
        else:
            shared.opts.data.pop(field, None)
    if len(changed) == 0:
        return
    attention.reapply()
    if 'hf_attention' in changed and shared.sd_loaded:
        attention.set_attention_dispatcher(shared.sd_model)
    log.debug(f'XYZ grid restore attention: {changed}')


def apply_seed(p, x, xs):
    p.seed = x
    p.all_seeds = None
    log.debug(f'XYZ grid apply seed: {x}')


def apply_prompt(p, x, xs, fields):
    texts = [text for text in (getattr(p, field, None) for field in fields) if isinstance(text, str)]
    found = [s for s in xs if any(s in text for text in texts)]
    if len(found) == 0:
        return
    anchor = xs[0] if xs[0] in found else max(found, key=len) # one anchor per cell: no value matches inside another value or its replacement
    log.debug(f'XYZ grid apply prompt: fields={fields} "{anchor}"="{x}"')
    for field in fields:
        text = getattr(p, field, None)
        if isinstance(text, str):
            setattr(p, field, text.replace(anchor, x))


def apply_prompt_primary(p, x, xs):
    apply_prompt(p, x, xs, ('prompt', 'negative_prompt'))
    p.all_prompts = None
    p.all_negative_prompts = None


def apply_prompt_refine(p, x, xs):
    apply_prompt(p, x, xs, ('refiner_prompt', 'refiner_negative'))


def apply_prompt_detailer(p, x, xs):
    apply_prompt(p, x, xs, ('detailer_prompt', 'detailer_negative'))


def apply_prompt_all(p, x, xs):
    apply_prompt(p, x, xs, ('prompt', 'negative_prompt', 'refiner_prompt', 'refiner_negative', 'detailer_prompt', 'detailer_negative'))


def confirm_prompt(*fields):
    def fun(p, xs):
        texts = [getattr(p, field, None) for field in fields]
        if not any(s in text for text in texts if isinstance(text, str) for s in xs):
            log.warning(f'XYZ grid: search values={xs} not found fields={list(fields)}')
    return fun


def apply_order(p, x, xs):
    token_order = []
    for token in x:
        token_order.append((p.prompt.find(token), token))
    token_order.sort(key=lambda t: t[0])
    prompt_parts = []
    for _, token in token_order:
        n = p.prompt.find(token)
        prompt_parts.append(p.prompt[0:n])
        p.prompt = p.prompt[n + len(token):]
    prompt_tmp = ""
    for idx, part in enumerate(prompt_parts):
        prompt_tmp += part
        prompt_tmp += x[idx]
    p.prompt = prompt_tmp + p.prompt


def apply_sampler(p, x, xs):
    sampler_name = sd_samplers.samplers_map.get(x.lower(), None)
    if sampler_name is None:
        log.warning(f"XYZ grid: unknown sampler: {x}")
    else:
        p.sampler_name = sampler_name
    log.debug(f'XYZ grid apply sampler: "{x}"')


def apply_hr_sampler_name(p, x, xs):
    hr_sampler_name = sd_samplers.samplers_map.get(x.lower(), None)
    if hr_sampler_name is None:
        log.warning(f"XYZ grid: unknown sampler: {x}")
    else:
        p.hr_sampler_name = hr_sampler_name
    log.debug(f'XYZ grid apply HR sampler: "{x}"')


def confirm_samplers(p, xs):
    for x in xs:
        if x.lower() not in sd_samplers.samplers_map:
            log.warning(f"XYZ grid: unknown sampler: {x}")


def reload_model(p, load):
    """Run load(), which loads the model again or swaps one of its parts, for a cell."""
    if 'control' in getattr(p, 'ops', []): # control units run on a pipeline that wraps the loaded model: the load would change only the wrapper, or unload the units' models with the model
        from modules.control import run
        run.reload_model(p, load)
    else:
        load()


def reload_quantized():
    sd_models.unload_model_weights(op='model')
    sd_models.reload_model_weights()


def apply_sdnq_quant(p, x, xs):
    shared.opts.sdnq_quantize_weights_mode = x
    reload_model(p, reload_quantized)
    log.debug(f'XYZ grid apply sdnq quant: mode="{x}"')


def apply_sdnq_quant_te(p, x, xs):
    remember_option('sdnq_quantize_weights_mode_te')
    shared.opts.sdnq_quantize_weights_mode_te = x
    reload_model(p, reload_quantized)
    log.debug(f'XYZ grid apply sdnq quant te: mode="{x}"')


def apply_checkpoint(p, x, xs):
    if x == shared.opts.sd_model_checkpoint:
        return
    info = sd_models.get_closest_checkpoint_match(x)
    if info is None:
        log.warning(f"XYZ grid: apply checkpoint unknown checkpoint: {x}")
    else:
        if getattr(p, 'is_control', False) or 'control' in getattr(p, 'ops', []): # control units run on a pipeline that wraps the loaded model; with input processing skipped only the op marks the run
            from modules.control import run
            run.reload_checkpoint(p, info)
        else:
            sd_models.reload_model_weights(shared.sd_model, info)
        p.override_settings['sd_model_checkpoint'] = info.name
    log.debug(f'XYZ grid apply checkpoint: "{x}"')


def apply_refiner(p, x, xs):
    if x == shared.opts.sd_model_refiner:
        return
    if x == 'None': # drop the refiner a previous cell or the settings selected, which would otherwise load on first use
        shared.opts.data['sd_model_refiner'] = 'None'
        sd_models.unload_model_weights(op='refiner')
        p.override_settings['sd_model_refiner'] = 'None' # the cells share this dict: replace a previous cell's entry
        log.debug(f'XYZ grid apply refiner: "{x}"')
        return
    info = sd_models.get_closest_checkpoint_match(x)
    if info is None:
        log.warning(f"XYZ grid: apply refiner unknown checkpoint: {x}")
    else:
        sd_models.reload_model_weights(info=info, op='refiner') # replaces the loaded refiner, if any, and keeps the main model
        p.override_settings['sd_model_refiner'] = info.name
    log.debug(f'XYZ grid apply refiner: "{x}"')


def apply_unet(p, x, xs):
    if x == shared.opts.sd_unet:
        return
    if x == 'None':
        return
    p.override_settings['sd_unet'] = x
    shared.opts.data['sd_unet'] = x
    reload_model(p, lambda: sd_unet.load_unet(shared.sd_model))
    log.debug(f'XYZ grid apply unet: "{x}"')


def apply_clip_skip(p, x, xs):
    p.clip_skip = x
    log.debug(f'XYZ grid apply clip-skip: "{x}"')


def find_vae(name: str):
    if name.lower() in ['auto', 'automatic']:
        return sd_vae.unspecified
    if name.lower() == 'none':
        return None
    else:
        choices = [x for x in sorted(sd_vae.vae_dict, key=lambda x: len(x)) if name.lower().strip() in x.lower()]
        if len(choices) == 0:
            log.warning(f"No VAE found for {name}; using automatic")
            return sd_vae.unspecified
        else:
            return sd_vae.vae_dict[choices[0]]


def apply_vae(p, x, xs):
    remember_option('sd_vae') # the file is loaded onto the model while the option stays as it was: this tells the settings helper to load the VAE the option names again
    reload_model(p, lambda: sd_vae.reload_vae_weights(shared.sd_model, vae_file=find_vae(x)))
    log.debug(f'XYZ grid apply VAE: "{x}"')


model_options = {'sd_vae': apply_vae, 'sdnq_quantize_weights_mode': apply_sdnq_quant, 'sdnq_quantize_weights_mode_te': apply_sdnq_quant_te} # options the server options axis applies as their own axes do


def apply_axes(p, axes: list):
    """Apply a cell's axis values in the order given, except that a VAE axis waits for the axes that can load the model again: such a load puts back the VAE the options name."""
    loads = (apply_checkpoint, apply_te, apply_sdnq_quant, apply_sdnq_quant_te)
    axes = list(axes)
    last = max((i for i, axis in enumerate(axes) if axis[0].apply in loads), default=-1)
    first = next((i for i, axis in enumerate(axes) if axis[0].apply is apply_vae), last)
    if first < last:
        axes.insert(last, axes.pop(first))
    for opt, x, xs in axes:
        opt.apply(p, x, xs)


def list_lora():
    import sys
    lora = [v for k, v in sys.modules.items() if k == 'networks' or k == 'modules.lora.lora_load'][0]
    loras = [v.fullname for v in lora.available_networks.values()]
    return ['None'] + sorted(loras)


def apply_lora(p, x, xs):
    p.all_prompts = None
    p.all_negative_prompts = None
    if x == 'None':
        return
    x = os.path.basename(x)
    p.prompt = p.prompt + f" <lora:{x}:{shared.opts.extra_networks_default_multiplier}>"
    log.debug(f'XYZ grid apply LoRA: "{x}"')


def apply_lora_strength(p, x, xs):
    log.debug(f'XYZ grid apply LoRA strength: "{x}"')
    p.prompt = p.prompt.replace(':1.0>', '>')
    p.prompt = p.prompt.replace(f':{shared.opts.extra_networks_default_multiplier}>', '>')
    p.all_prompts = None
    p.all_negative_prompts = None
    shared.opts.data['extra_networks_default_multiplier'] = x


def list_lora_blocks():
    from modules.lora import lora_blocks
    from modules.merging.merge_presets import BLOCK_WEIGHTS_PRESETS, SDXL_BLOCK_WEIGHTS_PRESETS
    return ['None'] + list(lora_blocks.CLASSIC) + list(lora_blocks.CHAIN_NAMES) + sorted(BLOCK_WEIGHTS_PRESETS) + sorted(SDXL_BLOCK_WEIGHTS_PRESETS)


re_lora_tag = re.compile(r'<lora:([^>]+)>')


def apply_lora_blocks(p, x, xs):
    x = str(x or '').strip()
    if ':' in x or '>' in x:
        log.error(f'XYZ grid apply LoRA block weight: value="{x}" invalid characters')
        return
    def rewrite(m):
        items = [i for i in m.group(1).split(':') if not i.lower().startswith('lbw=')]
        if x and x.lower() != 'none':
            items.append(f'lbw={x}')
        return '<lora:' + ':'.join(items) + '>'
    p.prompt = re_lora_tag.sub(rewrite, p.prompt)
    p.all_prompts = None # a populated list would shadow the edited prompt in processing
    p.all_negative_prompts = None
    log.debug(f'XYZ grid apply LoRA block weight: "{x}"')


def apply_te(p, x, xs):
    shared.opts.data["sd_text_encoder"] = x
    reload_model(p, sd_models.reload_text_encoder)
    log.debug(f'XYZ grid apply text-encoder: "{x}"')


def apply_guidance(p, x, xs):
    from modules.modular_guiders import guiders
    guiders = list(guiders.keys())
    p.guidance_name = [g for g in guiders if g.lower().startswith(x.lower())][0]
    log.debug(f'XYZ grid apply guidance: "{p.guidance_name}"')


def apply_styles(p: processing.StableDiffusionProcessingTxt2Img, x: str, _):
    p.styles.extend(x.split(','))
    log.debug(f'XYZ grid apply style: "{x}"')


def apply_upscaler(p: processing.StableDiffusionProcessingTxt2Img, opt, x):
    p.enable_hr = True
    p.hr_force = True
    p.denoising_strength = 0.0
    p.hr_upscaler = opt
    log.debug(f'XYZ grid apply upscaler: "{x}"')


def apply_context(p: processing.StableDiffusionProcessingTxt2Img, opt, x):
    p.resize_mode = 5
    p.resize_context = opt
    log.debug(f'XYZ grid apply resize-context: "{x}"')


def apply_detailer(p, opt, x):
    p.detailer_enabled = bool(opt)
    log.debug(f'XYZ grid apply detailer: "{x}"')


def apply_control(field):
    def fun(p, x, xs):
        init_images = [p.control_input] if getattr(p, 'control_input', None) is not None else getattr(p, 'orig_init_images', None) or getattr(p, 'init_images', None) or getattr(p, 'orig_init_images', None) or [] # the input this pass of a control run processes: of a file list, the current file
        if init_images is None or len(init_images) == 0:
            log.error('XYZ grid apply control: init image is required')
            return
        if field in ['controlnet', 't2i adapter', 'processor']:
            from modules.control import run, processor
            unit_type = 'controlnet' # set default
            if field in ['controlnet', 't2i adapter']:
                unit_type = field
                model_id = x
                process_id = run.unit.current[0].process_id if len(run.unit.current) > 0 else None
            elif field == 'processor':
                model_id = (getattr(run.unit.current[0].controlnet, 'model_id', None) or run.unit.current[0].model_id) if len(run.unit.current) > 0 else None # the loaded model: a unit of the control tab holds its dropdown in model_id
                process_id = x
            else:
                model_id = None
                process_id = None
            start = run.unit.current[0].start if len(run.unit.current) > 0 else 0
            end = run.unit.current[0].end if len(run.unit.current) > 0 else 1.0
            strength = run.unit.current[0].strength if len(run.unit.current) > 0 else 1.0 # the unit's value: model_strength is the ui slider, which an api unit does not have
            unit = run.unit.Unit(
                    index = 0,
                    enabled = True,
                    unit_type = unit_type,
                    model_id = getattr(model_id, 'value', model_id), # gradio-component-to-string
                    process_id = getattr(process_id, 'value', process_id),
                    start = getattr(start, 'value', start),
                    end = getattr(end, 'value', end),
                    strength = getattr(strength, 'value', strength),
            )
            log.debug(f'XYZ grid apply control: {field}="{x}" unit={unit}')
            if len(run.unit.current) > 0:
                if hasattr(run.unit.current[0], 'reset'):
                    run.unit.current[0].reset()
                run.unit.current[0] = unit
            else:
                run.unit.current = [unit]
            run.init_units(run.unit.current)
            active_process, active_model, active_strength, active_start, active_end, active_units = run.check_active(p, unit.type, run.unit.current)
            has_models, selected_models, control_conditioning, control_guidance_start, control_guidance_end = run.check_enabled(p, unit.type, run.unit.current, active_model, active_strength, active_start, active_end)
            pipe = run.set_pipe(p, has_models, unit.type, selected_models, active_model, active_strength, active_units, control_conditioning, control_guidance_start, control_guidance_end, inputs=init_images if field == 'processor' else None) # without an input set_pipe builds no pipeline, and the cell would run with the control image of the request's own processor
            _processed_image, _blended_image = processor.preprocess_image(p, pipe, input_image=init_images[0], unit_type=unit.type, active_process=active_process, active_model=active_model, selected_models=selected_models, has_models=has_models)
            if pipe is not None:
                shared.sd_model = pipe
                pipe.restore_pipeline = run.restore_pipeline # as on the pipeline of the request: the grid puts the loaded model back when it ends
        elif field == 'control_start':
            log.debug(f'XYZ grid apply control: {field}={x}')
            p.task_args['control_guidance_start'] = float(x)
        elif field == 'control_end':
            log.debug(f'XYZ grid apply control: {field}={x}')
            p.task_args['control_guidance_end'] = float(x)
        elif field == 'control_strength':
            log.debug(f'XYZ grid apply control: {field}={x}')
            p.task_args['adapter_conditioning_scale'] = float(x)
            p.task_args['controlnet_conditioning_scale'] = float(x)
    return fun


def apply_override(field):
    def fun(p, x, xs):
        remember_option(field) # the cell's processing writes the override into the options and a cell does not restore them
        p.override_settings[field] = x
        log.debug(f'XYZ grid apply override: "{field}"="{x}"')
    return fun


def format_bool(p, opt, x):
    return f"{opt.label}: {x}"


def format_value_add_label(p, opt, x):
    if type(x) == float:
        x = round(x, 4)
    return f"{opt.label}: {x}"


def format_value(p, opt, x):
    if type(x) == float:
        x = round(x, 4)
    return x


def format_value_join_list(p, opt, x):
    return ", ".join(x)


def format_value_trim(p, opt, x):
    x = str(x)
    if len(x) > 40:
        x = x[:37] + '...' # block-weight vectors would flood the grid legend
    return f"{opt.label}: {x}"


def do_nothing(p, x, xs):
    pass


def format_nothing(p, opt, x):
    return ""


def str_permutations(x):
    """dummy function for specifying it in AxisOption's type when you want to get a list of permutations"""
    return x


def list_to_csv_string(data_list: list):
    return ",".join(data_list)
