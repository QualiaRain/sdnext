import os
import contextvars
from modules import shared, devices, files_cache, sd_models, model_quant, hashes
from modules.logger import log


unet_dict = {}
loaded_unet = None
loaded_unet_secondary = None
failed_unet = []
load_op = contextvars.ContextVar('sd_unet_load_op', default='model') # op of the model load running in this thread: load_diffuser sets it for its duration, as the family loaders are not passed op
debug = os.environ.get('SD_LOAD_DEBUG', None) is not None


dit_models = ['Flux', 'StableDiffusion3', 'HiDream', 'Lumina2', 'Chroma', 'Wan', 'Qwen', 'Anima']
# model types (shared.sd_model_type keyspace) the secondary UNET override applies to
DUAL_TRANSFORMER_TYPES = ('ideogram4', 'wanai')


def get_override(slot: str = 'primary'):
    """UNET override selected for the model being loaded: the option of the
    slot for the main model, ``'Default'`` for a refiner, which keeps the
    unet/transformer of its own checkpoint.
    """
    if load_op.get() == 'refiner':
        return 'Default'
    return getattr(shared.opts, 'sd_unet_secondary' if slot == 'secondary' else 'sd_unet', None)


def load_unet_sdxl_nunchaku(repo_id):
    try:
        from nunchaku.models.unets.unet_sdxl import NunchakuSDXLUNet2DConditionModel
    except Exception:
        log.error(f'Load module: quant=Nunchaku module=unet repo="{repo_id}" low nunchaku version')
        return None
    if 'turbo' in repo_id.lower():
        nunchaku_repo = 'nunchaku-ai/nunchaku-sdxl-turbo/svdq-int4_r32-sdxl-turbo.safetensors'
    else:
        nunchaku_repo = 'nunchaku-ai/nunchaku-sdxl/svdq-int4_r32-sdxl.safetensors'

    if shared.opts.nunchaku_offload:
        log.warning('Load module: quant=Nunchaku module=unet offload not supported for SDXL, ignoring')
    log.debug(f'Load module: quant=Nunchaku module=unet repo="{nunchaku_repo}"')
    unet = NunchakuSDXLUNet2DConditionModel.from_pretrained(
        nunchaku_repo,
        torch_dtype=devices.dtype,
        cache_dir=shared.opts.hfcache_dir,
        local_files_only=shared.opts.offline_mode,
    )
    unet.quantization_method = 'SVDQuant'
    return unet


def load_unet(model: str | None = None, repo_id: str | None = None, force: bool = True):
    global loaded_unet  # pylint: disable=global-statement
    if not shared.sd_loaded and not force:
        loaded_unet = None # no loaded model holds an override: the next load records the one it takes
        return
    if model is None:
        model = shared.sd_model

    if ("StableDiffusionXLPipeline" in model.__class__.__name__) and (repo_id is not None) and (("stable-diffusion-xl-base" in repo_id) or ("sdxl-turbo" in repo_id)):
        if model_quant.check_nunchaku("Model"):
            unet = load_unet_sdxl_nunchaku(repo_id)
            if unet is not None:
                model.unet = unet
                return

    if load_op.get() == 'refiner': # the selection belongs to the main model
        return

    if shared.opts.sd_unet == 'Default' or shared.opts.sd_unet == 'None':
        # Switching back to Default reverts a previously-loaded custom transformer.
        applied = getattr(getattr(model, 'unet', None), 'sd_unet_override', None) # a custom unet swapped in below, which loaded_unet does not record
        if loaded_unet in (None, 'Default', 'None') and applied is None:
            return
        log.info(f'Load module: type=UNet name="Default" (was="{applied or loaded_unet}") reverting to base transformer')
        if getattr(model, 'is_video', False):
            from modules.video_models.video_load import load_transformer_override
            handled = load_transformer_override(model, use_override=False)
            if handled is not None:
                if handled:
                    loaded_unet = shared.opts.sd_unet
                return
        loaded_unet = shared.opts.sd_unet
        sd_models.reload_model_weights(force=True)
        return

    if shared.opts.sd_unet not in list(unet_dict):
        log.error(f'Load module: type=UNet not found: {shared.opts.sd_unet}')
        return

    config_file = os.path.splitext(unet_dict[shared.opts.sd_unet])[0] + '.json'
    if os.path.exists(config_file):
        config = shared.readfile(config_file, as_type="dict")
    else:
        config = None
        config_file = 'default'

    try:
        if shared.opts.sd_unet == loaded_unet or shared.opts.sd_unet in failed_unet:
            pass
        elif "StableCascade" in model.__class__.__name__:
            from pipelines.model_stablecascade import init_prior
            prior_unet, prior_text_encoder = init_prior(unet_dict[shared.opts.sd_unet], config_file=config_file)
            loaded_unet = shared.opts.sd_unet
            if prior_unet is not None:
                model.prior_pipe.prior = None # Prevent OOM
                model.prior_pipe.prior = prior_unet.to(devices.device, dtype=devices.dtype_unet)
            if prior_text_encoder is not None:
                model.prior_pipe.text_encoder = None # Prevent OOM
                model.prior_pipe.text_encoder = prior_text_encoder.to(devices.device, dtype=devices.dtype)
        elif any([m in model.__class__.__name__ for m in dit_models]) or hasattr(model, 'transformer'): # noqa: C419 # pylint: disable=use-a-generator
            if getattr(model, 'is_video', False):
                from modules.video_models.video_load import load_transformer_override
                handled = load_transformer_override(model)
                if handled is not None:
                    if handled:
                        loaded_unet = shared.opts.sd_unet
                    return
            loaded_unet = shared.opts.sd_unet
            sd_models.reload_model_weights(force=True) # full reload: in-place transformer swap leaks memory
        else:
            if not hasattr(model, 'unet') or model.unet is None:
                log.error('Load module: type=UNET not found in current model')
                return
            log.info(f'Load module: type=UNet name="{shared.opts.sd_unet}" file="{unet_dict[shared.opts.sd_unet]}" config="{config_file}"')
            from diffusers import UNet2DConditionModel
            from safetensors.torch import load_file
            unet = UNet2DConditionModel.from_config(model.unet.config if config is None else config).to(devices.device, devices.dtype)
            state_dict = load_file(unet_dict[shared.opts.sd_unet])
            unet.load_state_dict(state_dict)
            model.unet = unet.to(devices.device, devices.dtype_unet)
            model.unet.sd_unet_override = shared.opts.sd_unet
            from modules.lora import lora_diffusers
            sd_models.clear_caches() # loaded networks are bound to the layers of the previous unet
            lora_diffusers.component_replaced()
            pipe = getattr(model, 'pipe', model)
            if hasattr(pipe, 'loaded_loras'):
                pipe.loaded_loras.clear() # the new unet carries none of the applied sets, so the same tags must apply again
    except Exception as e:
        log.error(f'Failed to load UNet model: {e}')
        if debug:
            from modules import errors
            errors.display(e, 'UNet load:')
        return
    if shared.opts.sd_unet in unet_dict: # a transformer load that rejects the override resets the selection to Default
        try:
            hashes.sha256(unet_dict[shared.opts.sd_unet], f'unet/{shared.opts.sd_unet}')
        except Exception as e:
            log.warning(f'Load module: type=UNet hash failed: name="{shared.opts.sd_unet}" {e}')
    devices.torch_gc()


def load_unet_secondary(model): # pylint: disable=unused-argument
    """Onchange handler for the secondary UNET override: a change means a
    full reload; for single-transformer models the selection is stored and
    applies on the next dual-transformer load.
    """
    global loaded_unet_secondary  # pylint: disable=global-statement
    selected = shared.opts.sd_unet_secondary

    if selected is None or selected in ('Default', 'None'):
        if loaded_unet_secondary in (None, 'Default', 'None'):
            return
        log.info(f'Load module: type=UNet slot=secondary name="Default" (was="{loaded_unet_secondary}") reverting to base transformer')
        loaded_unet_secondary = selected
        sd_models.reload_model_weights(force=True)
        return

    if selected not in list(unet_dict):
        log.error(f'Load module: type=UNet slot=secondary not found: {selected}')
        return
    if selected == loaded_unet_secondary or selected in failed_unet:
        return
    if shared.sd_model_type not in DUAL_TRANSFORMER_TYPES:
        log.warning(f'Load module: type=UNet slot=secondary name="{selected}" stored: model type={shared.sd_model_type} has a single transformer, applies on next dual-transformer load')
        return
    loaded_unet_secondary = selected
    sd_models.reload_model_weights(force=True)
    devices.torch_gc()


def refresh_unet_list():
    unet_dict.clear()
    for file in files_cache.list_files(shared.opts.unet_dir, ext_filter=[".safetensors", ".gguf", ".pth"]):
        basename = os.path.basename(file)
        name = os.path.splitext(basename)[0] if ".safetensors" in basename else basename
        unet_dict[name] = file
    log.info(f'Available UNets: path="{shared.opts.unet_dir}" items={len(unet_dict)}')
    return unet_dict
