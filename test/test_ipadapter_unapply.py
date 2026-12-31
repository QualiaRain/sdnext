import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from diffusers import FluxPipeline, FluxTransformer2DModel
from diffusers.models.transformers.transformer_flux import FluxAttnProcessor

from modules import ipadapter, shared


class SelectedProcessor(FluxAttnProcessor):
    pass


class TestIPAdapterUnapply(unittest.TestCase):
    def test_transformer_runs_as_before_the_adapter(self):
        torch.manual_seed(0)
        transformer = FluxTransformer2DModel(patch_size=1, in_channels=4, num_layers=1, num_single_layers=1, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32, pooled_projection_dim=32, axes_dims_rope=[4, 4, 8])
        transformer.set_attn_processor(SelectedProcessor())
        pipe = FluxPipeline(scheduler=None, vae=None, text_encoder=None, tokenizer=None, text_encoder_2=None, tokenizer_2=None, transformer=transformer)
        weights = {
            'image_proj': {'proj.weight': torch.randn(4 * 32, 16), 'proj.bias': torch.zeros(4 * 32), 'norm.weight': torch.ones(32), 'norm.bias': torch.zeros(32)},
            'ip_adapter': {'0.to_k_ip.weight': torch.randn(32, 32), '0.to_v_ip.weight': torch.randn(32, 32), '0.to_k_ip.bias': torch.randn(32), '0.to_v_ip.bias': torch.randn(32)},
        }

        def forward():
            with torch.no_grad():
                return transformer(hidden_states=torch.ones(1, 4, 4), encoder_hidden_states=torch.ones(1, 3, 32), pooled_projections=torch.ones(1, 32), timestep=torch.tensor([0.5]), img_ids=torch.zeros(4, 3), txt_ids=torch.zeros(3, 3), return_dict=False)[0]

        def processors():
            return [type(processor) for processor in transformer.attn_processors.values()]

        before, before_processors = forward(), processors()
        p = SimpleNamespace(
            task_args={}, extra_generation_params={}, ip_adapter_names=['tiny'], ip_adapter_images=[Image.new('RGB', (8, 8))], ip_adapter_scales=[1.0],
            ip_adapter_starts=[0.0], ip_adapter_ends=[1.0], ip_adapter_crops=[False], ip_adapter_masks=[],
        )
        with (
            patch.object(pipe, 'load_ip_adapter', lambda *_args, **_kwargs: transformer._load_ip_adapter_weights([weights], low_cpu_mem_usage=False), create=True), # pylint: disable=protected-access
            patch.object(ipadapter, 'load_image_encoder', return_value=True),
            patch.object(ipadapter, 'load_feature_extractor', return_value=True),
            patch.object(ipadapter, 'adapters_loaded', []),
            patch.object(ipadapter, 'adapters_applied', False),
            patch.dict(ipadapter.ADAPTERS_ALL, {'tiny': {'repo': 'tiny', 'name': 'tiny'}}),
            patch.object(ipadapter, 'shared', SimpleNamespace(sd_model_type='f1', opts=shared.opts, state=shared.state)),
        ):
            for _ in range(2): # the second round applies the adapter again after it was removed
                self.assertTrue(ipadapter.apply(pipe, p))
                self.assertNotEqual(processors(), before_processors)
                ipadapter.unapply(pipe)
                self.assertEqual(processors(), before_processors)
                self.assertTrue(torch.equal(forward(), before))


if __name__ == '__main__':
    unittest.main()
