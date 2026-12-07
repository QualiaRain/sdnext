from typing import Union
import time
import diffusers.utils
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
from modules.shared import log, opts
from modules.control.units import detect
from modules import sd_models


what = 'Reference'


def list_models():
    return ['Reference']


def unhack(unet):
    """Undo the forward overrides the reference pipeline puts on the shared unet, which would otherwise stay active in every later generation."""
    if unet is None or not hasattr(unet, 'modules'):
        return
    for module in unet.modules():
        for saved, bank, extra in (('_original_inner_forward', 'bank', ('attn_weight',)), ('original_forward', 'mean_bank', ('var_bank', 'gn_weight'))):
            if saved not in module.__dict__ or bank not in module.__dict__:
                continue
            current = module.__dict__.get('forward', None)
            if getattr(current, '__self__', None) is not module or not getattr(getattr(current, '__func__', None), '__name__', '').startswith('hack'):
                continue # forward was replaced again after the hack, for example when DeepCache restores its blocks first: leave the module as it is
            forward = module.__dict__.pop(saved)
            if getattr(forward, '__self__', None) is module: # a method of the module itself: the class forward applies again
                module.__dict__.pop('forward', None)
            else:
                module.forward = forward
            for attr in (bank, *extra):
                module.__dict__.pop(attr, None)


class ReferencePipeline():
    def __init__(self, pipeline: Union[StableDiffusionXLPipeline, StableDiffusionPipeline], dtype = None):
        t0 = time.time()
        self.orig_pipeline = pipeline
        self.pipeline = None
        if pipeline is None:
            log.error(f'Control {what} model pipeline: model not loaded')
            return
        if opts.diffusers_fuse_projections and hasattr(pipeline, 'unfuse_qkv_projections'):
            pipeline.unfuse_qkv_projections()
        if detect.is_sdxl(pipeline):
            cls = diffusers.utils.get_class_from_dynamic_module('stable_diffusion_xl_reference', module_file='pipeline.py')
            self.pipeline = cls(
                vae=pipeline.vae,
                text_encoder=pipeline.text_encoder,
                text_encoder_2=pipeline.text_encoder_2,
                tokenizer=pipeline.tokenizer,
                tokenizer_2=pipeline.tokenizer_2,
                unet=pipeline.unet,
                scheduler=pipeline.scheduler,
                feature_extractor=getattr(pipeline, 'feature_extractor', None),
            )
            sd_models.move_model(self.pipeline, pipeline.device)
        elif detect.is_sd15(pipeline):
            cls = diffusers.utils.get_class_from_dynamic_module('stable_diffusion_reference', module_file='pipeline.py')
            self.pipeline = cls(
                vae=pipeline.vae,
                text_encoder=pipeline.text_encoder,
                tokenizer=pipeline.tokenizer,
                unet=pipeline.unet,
                scheduler=pipeline.scheduler,
                feature_extractor=getattr(pipeline, 'feature_extractor', None),
                requires_safety_checker=False,
                safety_checker=None,
            )
            sd_models.move_model(self.pipeline, pipeline.device)
        else:
            log.error(f'Control {what} pipeline: class={pipeline.__class__.__name__} unsupported model type')
            return
        if dtype is not None and self.pipeline is not None:
            self.pipeline = self.pipeline.to(dtype)
        t1 = time.time()
        if self.pipeline is not None:
            log.debug(f'Control {what} pipeline: class={self.pipeline.__class__.__name__} time={t1-t0:.2f}')
        else:
            log.error(f'Control {what} pipeline: not initialized')

    def restore(self):
        unhack(getattr(self.orig_pipeline, 'unet', None))
        self.pipeline = None
        return self.orig_pipeline
