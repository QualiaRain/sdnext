import os
import torch
from PIL import Image
from modules import shared, devices
from modules.logger import log
from modules.upscaler import Upscaler, UpscalerData


class UpscalerAuraSR(Upscaler):
    def __init__(self, dirname): # pylint: disable=super-init-not-called
        self.name = "AuraSR"
        self.user_path = dirname
        self.model = None
        self.scalers = [
            UpscalerData(name="Aura SR 4x", path="stabilityai/sd-x2-latent-upscaler", upscaler=self, model=None, scale=4),
        ]

    def callback(self, _step: int, _timestep: int, _latents: torch.FloatTensor):
        pass

    def do_upscale(self, img: Image.Image, selected_model): # pylint: disable=arguments-differ
        from modules.postprocess.aurasr_arch import AuraSR
        if self.model is None:
            from huggingface_hub import snapshot_download
            folder = snapshot_download("vladmandic/aurasr", cache_dir=shared.opts.hfcache_dir, local_files_only=shared.opts.offline_mode) # the vendored from_pretrained does not take local_files_only
            self.model = AuraSR.from_pretrained(os.path.join(folder, "model.ckpt"), use_safetensors=False)
        devices.torch_gc()

        self.model.upsampler.to(devices.device)
        image = self.model.upscale_4x(img)
        self.model.upsampler.to(devices.cpu)

        if shared.opts.upscaler_unload:
            self.model = None
            log.debug(f"Upscaler unloaded: type={self.name} model={selected_model}")
            devices.torch_gc(force=True)
        return image
