from __future__ import annotations

import os
import glob
from typing import TYPE_CHECKING, cast
import torch
import safetensors.torch
from modules import shared, errors, paths, devices, sd_models, sd_detect
from modules.logger import log

if TYPE_CHECKING:
    from diffusers import DiffusionPipeline
    from modules.sd_checkpoint import CheckpointInfo


vae_ignore_keys = {"model_ema.decay", "model_ema.num_updates"}
vae_dict: dict[str, str] = {}
base_vae = None  # Unused
loaded_vae_file: str | None = None
checkpoint_info: CheckpointInfo | None = None
vae_path = os.path.abspath(os.path.join(paths.models_path, 'VAE'))
debug = os.environ.get('SD_VAE_DEBUG', None) is not None
unspecified = object()
vae_scale_override = {
    'WanPipeline': 16,
    'ChronoEditPipeline': 16,
    'AutoencoderKLWan': 16,
    'AutoencoderKLMiniMaxH3': 16,
    'AutoencoderKLMiniMaxH3Image': 16,
}


def get_vae_channels(model: DiffusionPipeline | None = None) -> int:
    if not shared.sd_loaded:
        return 64
    if model is None:
        model = shared.sd_model
    try:
        in_channels = getattr(model.vae.config, "latent_channels", 16)
    except Exception:
        in_channels = 16
    return in_channels


def get_vae_scale_factor(model: DiffusionPipeline | None = None, init_image: bool = False, patch: bool = True):
    if not shared.sd_loaded:
        vae_scale_factor = 8
        return vae_scale_factor
    patch_size = 1
    if model is None:
        model = shared.sd_model
    if model is None:
        vae_scale_factor = 8
    elif model.__class__.__name__ in vae_scale_override:
        vae_scale_factor = vae_scale_override[model.__class__.__name__]
    elif hasattr(model, 'vae') and model.vae.__class__.__name__ in vae_scale_override:
        vae_scale_factor = vae_scale_override[model.vae.__class__.__name__]
    elif hasattr(model, 'vae_scale_factor_spatial'):
        vae_scale_factor = model.vae_scale_factor_spatial
    elif hasattr(model, 'vae_scale_factor'):
        vae_scale_factor = model.vae_scale_factor
    elif hasattr(model, 'pipe') and hasattr(model.pipe, 'vae_scale_factor'):
        vae_scale_factor = model.pipe.vae_scale_factor
    elif hasattr(model, 'config') and hasattr(model.config, 'vae_scale_factor'):
        vae_scale_factor = model.config.vae_scale_factor
    elif hasattr(model, 'vae') and hasattr(model.vae, 'spatial_compression_ratio'):
        vae_scale_factor = model.vae.spatial_compression_ratio # video autoencoders carry the ratio on the instance, which also covers subclasses the name table misses
    else:
        # log.warning(f'VAE: cls={model.__class__.__name__ if model else "None"} scale=unknown')
        vae_scale_factor = 8
    if patch and model is not None and getattr(model, 'patch_size', None) is not None: # patch=False gives pixels per latent, sizes need the patch multiple; copy_diffuser_options writes absent attributes as None
        patch_size = model.patch_size
        if isinstance(patch_size, (tuple, list)): # 3d patch sizes are (t, h, w); spatial term is last
            patch_size = patch_size[-1]
    multiple = vae_scale_factor * patch_size
    if init_image and model is not None and hasattr(model, 'init_image_multiple'): # a pipeline that downsamples its source image needs a larger multiple than its output
        multiple = max(multiple, int(model.init_image_multiple))
    if debug:
        log.trace(f'VAE: cls={model.__class__.__name__ if model else "None"} scale={vae_scale_factor} patch={patch_size} multiple={multiple}')
    return multiple


def load_vae_dict(filename: str):
    vae_ckpt = sd_models.read_state_dict(filename, what='vae')
    vae_dict_1 = {k: v for k, v in vae_ckpt.items() if k[0:4] != "loss" and k not in vae_ignore_keys}
    return vae_dict_1


def get_filename(filepath: str):
    if filepath.lower().endswith(".json"):
        return os.path.basename(os.path.dirname(filepath))
    else:
        return os.path.basename(filepath)


def get_suffix_pattern(suffix: str):
    return ''.join(f'[{char}{char.upper()}]' if char.isalpha() else char for char in suffix) # glob pattern for a lower-case suffix in any case


def refresh_vae_list():
    global vae_path # pylint: disable=global-statement
    vae_path = shared.get_folder('vae_dir')
    vae_dict.clear()
    vae_paths = []
    if sd_models.model_path is not None and os.path.isdir(sd_models.model_path):
        vae_paths.append((os.path.join(sd_models.model_path, 'VAE'), '.vae.safetensors'))
    if shared.opts.ckpt_dir is not None and os.path.isdir(shared.opts.ckpt_dir):
        vae_paths.append((shared.opts.ckpt_dir, '.vae.safetensors'))
    if vae_path is not None and os.path.isdir(vae_path):
        vae_paths.append((vae_path, '.safetensors'))
    vae_paths += [
        (os.path.join(sd_models.model_path, 'VAE'), '.json'),
        (vae_path, '.json'),
    ]
    candidates = []
    for directory, suffix in vae_paths:
        candidates += glob.iglob(os.path.join(directory, f'**/*{get_suffix_pattern(suffix)}'), recursive=True)
    candidates = [os.path.abspath(path) for path in candidates]
    for filepath in candidates:
        name = get_filename(filepath)
        if name == 'VAE':
            continue
        if filepath.lower().endswith(".json"):
            vae_dict[name] = os.path.dirname(filepath)
        else:
            vae_dict[name] = filepath
    log.info(f'Available VAEs: path="{vae_path}" items={len(vae_dict)}')
    return vae_dict


def find_vae_near_checkpoint(checkpoint_file: str):
    checkpoint_path = os.path.splitext(checkpoint_file)[0]
    for suffix in ['.vae.pt', '.vae.ckpt', '.vae.safetensors']:
        if os.path.isfile(checkpoint_path + suffix):
            return checkpoint_path + suffix
        for vae_location in sorted(glob.iglob(glob.escape(checkpoint_path) + get_suffix_pattern(suffix))): # the vae list takes the suffix in any case, so does the lookup
            if os.path.isfile(vae_location):
                return vae_location
    return None


def find_vae_by_name(name: str):
    vae_file = vae_dict.get(f'{name}.safetensors', None)
    if vae_file is None:
        vae_file = next((v for k, v in vae_dict.items() if k[:-len('.safetensors')] == name and k.lower().endswith('.safetensors')), None) # the list keeps the suffix as the file has it
    return vae_file


def resolve_vae(checkpoint_file: str):
    if shared.opts.sd_vae == 'TAESD':
        return None, None
    if shared.cmd_opts.vae is not None: # 1st
        return cast("str", shared.cmd_opts.vae), 'forced'
    if shared.opts.sd_vae == "Default": # 2nd
        return None, None
    vae_near_checkpoint = find_vae_near_checkpoint(checkpoint_file)
    if vae_near_checkpoint is not None: # 3rd
        return vae_near_checkpoint, 'near-checkpoint'
    if shared.opts.sd_vae == "Automatic": # 4th
        basename = os.path.splitext(os.path.basename(checkpoint_file))[0]
        if vae_dict.get(basename, None) is not None:
            return vae_dict[basename], 'automatic'
        vae_automatic = find_vae_by_name(basename) # the vae list names a vae folder by the folder and a vae file with its extension
        if vae_automatic is not None and os.path.normcase(os.path.realpath(vae_automatic)) != os.path.normcase(os.path.realpath(checkpoint_file)): # not the model itself, which is listed when the vae folder holds the models or links to them
            return vae_automatic, 'automatic'
    else:
        vae_from_options = vae_dict.get(shared.opts.sd_vae, None) # 5th
        if vae_from_options is not None:
            return vae_from_options, 'settings'
        vae_from_options = find_vae_by_name(shared.opts.sd_vae) # 6th
        if vae_from_options is not None:
            return vae_from_options, 'settings'
        log.warning(f"VAE not found: {shared.opts.sd_vae}")
    return None, None


def apply_vae_config(model_file: str, vae_file: str, sd_model: DiffusionPipeline):
    def get_vae_config():
        config_file = os.path.join(paths.sd_configs_path, os.path.splitext(os.path.basename(model_file))[0] + '_vae.json')
        if config_file is not None and os.path.exists(config_file):
            return shared.readfile(config_file, as_type="dict")
        config_file = os.path.join(paths.sd_configs_path, os.path.splitext(os.path.basename(vae_file))[0] + '.json') if vae_file else None
        if config_file is not None and os.path.exists(config_file):
            return shared.readfile(config_file, as_type="dict")
        config_file = os.path.join(paths.sd_configs_path, shared.sd_model_type, 'vae', 'config.json')
        if config_file is not None and os.path.exists(config_file):
            return shared.readfile(config_file, as_type="dict")
        return {}

    if hasattr(sd_model, 'vae') and hasattr(sd_model.vae, 'config'):
        config = get_vae_config()
        for k, v in config.items():
            if k in sd_model.vae.config and not k.startswith('_'):
                sd_model.vae.config[k] = v


def load_vae(model_file: str, vae_file: str | None = None, vae_source: str | None = "unknown-source"):
    if vae_file is None:
        return None
    if not os.path.exists(vae_file):
        log.error(f'VAE not found: model{vae_file}')
        return None
    diffusers_load_config = {
        "low_cpu_mem_usage": False,
        "torch_dtype": devices.dtype_vae,
        "use_safetensors": True,
    }
    if shared.opts.diffusers_vae_load_variant == 'default':
        if devices.dtype_vae == torch.float16:
            diffusers_load_config['variant'] = 'fp16'
    elif shared.opts.diffusers_vae_load_variant == 'fp32':
        pass
    else:
        diffusers_load_config['variant'] = shared.opts.diffusers_vae_load_variant
    if shared.opts.diffusers_vae_upcast != 'default':
        diffusers_load_config['force_upcast'] = True if shared.opts.diffusers_vae_upcast == 'true' else False
    elif shared.opts.no_half_vae: # make the pipeline-level upcast_vae fast path apply so decode/encode skip manual weight casts
        diffusers_load_config['force_upcast'] = True
    _pipeline, model_type = sd_detect.detect_pipeline(model_file, 'vae')
    vae_config = sd_detect.get_load_config(model_file, model_type, config_type='json')
    if vae_config is not None:
        diffusers_load_config['config'] = os.path.join(vae_config, 'vae')
    vae = None
    try:
        import diffusers
        vae_class = None
        vae_loader = None
        sd_model = sd_models.model_data.sd_model # the model as it is now: shared.sd_model loads one when none is set, and a model load that preloads its vae gets here with none set
        if sd_model is not None and getattr(sd_model, 'vae', None) is not None:
            vae_class = sd_model.vae.__class__
            vae_loader = vae_class.from_single_file if os.path.isfile(vae_file) else vae_class.from_pretrained
        elif os.path.isfile(vae_file):
            size = os.path.getsize(vae_file)
            if size > 1310944880: # 1.3GB
                vae_class = diffusers.ConsistencyDecoderVAE
                vae_loader = vae_class.from_pretrained
                vae_file = 'openai/consistency-decoder'
            elif size < 25000000: # 25MB
                log.error(f'Load module: type=VAE file="{vae_file}" size={size} invalid')
                vae_loader = None
                vae_class = None
            else: # fallback
                vae_class = diffusers.AutoencoderKL
                vae_loader = vae_class.from_single_file
        else:
            if 'consistency-decoder' in vae_file:
                vae_class = diffusers.ConsistencyDecoderVAE
            else: # fallback
                vae_class = diffusers.AutoencoderKL
            vae_loader = vae_class.from_pretrained

        if vae_loader is not None:
            if os.path.isdir(vae_file): # the stored config stands in for the one a single file lacks: a folder has its own, and from_pretrained does not take the argument
                diffusers_load_config.pop('config', None)
                variant = diffusers_load_config.get('variant', None)
                if shared.opts.diffusers_vae_load_variant == 'default' and variant is not None and len(glob.glob(os.path.join(glob.escape(vae_file), f'*.{variant}.*'))) == 0:
                    diffusers_load_config.pop('variant', None) # the default asks for fp16 weights when the vae runs in half precision: a folder that has none loads the weights it has
            log.info(f'Load module: type=VAE model="{vae_file}" source={vae_source} cls={vae_class.__name__} config={diffusers_load_config}')
            vae_data = vae_file
            if os.path.isfile(vae_file) and vae_file.lower().endswith('.safetensors') and not vae_file.endswith('.safetensors'): # diffusers takes a file as safetensors by the lower-case suffix only, and the vae list holds the suffix in any case
                vae_data = safetensors.torch.load_file(vae_file, device='cpu')
            vae = vae_loader(vae_data, **diffusers_load_config)
            vae = vae.to(devices.dtype_vae)
            global loaded_vae_file # pylint: disable=global-statement
            loaded_vae_file = os.path.basename(vae_file)
            vae.sd_vae_file = loaded_vae_file # the name stays with the vae: reload_vae_weights reads it when this vae is put back
            vae.sd_vae_path = vae_file # the file it came from: reload_vae_weights does not load the same file again
            if shared.opts.diffusers_offload_mode == 'none':
                sd_models.move_model(vae, devices.device)
        return vae
    except Exception as e:
        log.error(f"Load module: type=VAE model={vae_file} {e}")
        if debug:
            errors.display(e, 'VAE')
    return None


def load_model_vae(sd_model: DiffusionPipeline):
    """The VAE a model comes with: a model loaded while a VAE file is selected gets that file in its place and never reads its own."""
    global loaded_vae_file # pylint: disable=global-statement
    model_file = sd_model.sd_checkpoint_info.path
    vae_folder = os.path.join(model_file, 'vae')
    vae_name = loaded_vae_file
    vae = None
    if os.path.isdir(vae_folder): # a model folder holds its vae as a folder
        vae = load_vae(model_file, vae_folder, 'model')
    elif os.path.isfile(model_file): # a single file holds it next to the other components, and the vae class reads its part
        vae = load_vae(model_file, model_file, 'model')
    loaded_vae_file = vae_name # load_vae names what it loads as the vae file in use: the caller says what is in use
    if vae is not None:
        del vae.sd_vae_file, vae.sd_vae_path # the marks of a vae file
    return vae


def reload_vae_weights(sd_model: DiffusionPipeline | None = None, vae_file = unspecified, force: bool = True):
    if not shared.sd_loaded and not force:
        return None
    if not sd_model:
        sd_model = shared.sd_model
    if sd_model is None:
        return None
    global checkpoint_info, loaded_vae_file # pylint: disable=global-statement
    checkpoint_info = sd_model.sd_checkpoint_info
    checkpoint_file = checkpoint_info.filename
    if vae_file == unspecified:
        vae_file_path, vae_source = resolve_vae(checkpoint_file)
    else:
        vae_file_path = cast("str | None", vae_file)
        vae_source = "function-argument"

    if vae_file_path is None or vae_file_path == 'None':
        vae_kept = sd_model.original_vae if hasattr(sd_model, 'original_vae') else getattr(sd_model, 'vae', None)
        if getattr(vae_kept, 'sd_vae_path', None) is not None and not getattr(vae_kept, 'sd_vae_own_missing', False): # what would come back or stay is a vae file: the model was loaded with it and never read its own, or its own did not come along when the pipeline was rebuilt
            vae = load_model_vae(sd_model)
            if vae is not None:
                sd_model.original_vae = vae
            else:
                vae_kept.sd_vae_own_missing = True # the model has no vae of its own that can be read: the file stays, and the next Default does not try and fail again
        if hasattr(sd_model, 'original_vae'):
            loaded_vae_file = getattr(sd_model.original_vae, 'sd_vae_file', None) # the name follows the vae that is back: none for the model's own, the file a model was loaded with
            sd_models.set_diffuser_options(sd_model, vae=sd_model.original_vae, op='vae')
            log.info("VAE restored")
            return None
    if loaded_vae_file == vae_file_path:
        return None
    vae_in_use = getattr(sd_model, 'vae', None)
    if vae_file_path is not None and getattr(vae_in_use, 'sd_vae_path', None) == vae_file_path: # this file is already the vae in use: loading it again gives the same weights
        loaded_vae_file = vae_in_use.sd_vae_file
        return None

    if vae_file_path is not None and hasattr(sd_model, "vae") and getattr(sd_model, "sd_checkpoint_info", None) is not None:
        vae = load_vae(sd_model.sd_checkpoint_info.filename, vae_file_path, vae_source)
        if vae is not None:
            if not hasattr(sd_model, 'original_vae'):
                sd_model.original_vae = sd_model.vae
                sd_models.move_model(sd_model.original_vae, devices.cpu)
            sd_models.set_diffuser_options(sd_model, vae=vae, op='vae')
            apply_vae_config(sd_model.sd_checkpoint_info.filename, vae_file_path, sd_model)

    if not shared.cmd_opts.lowvram and not shared.cmd_opts.medvram:
        sd_models.move_model(sd_model, devices.device)
    return sd_model
