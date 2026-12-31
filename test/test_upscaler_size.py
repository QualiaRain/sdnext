import importlib
import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
import torch

from modules import devices, shared
from modules.scripts_postprocessing import PostprocessedImage
from modules.upscaler import Upscaler, UpscalerData, unload_upscalers
from modules.upscaler_algo import UpscalerHQX, UpscalerICBI
from modules.upscaler_simple import UpscalerResize
from modules.upscaler_vae import UpscalerWanUpscale
from modules.video_models import video_upscale
from scripts import sd_upscale
from scripts.postprocessing_seedvr import ScriptSeedVR
from scripts.postprocessing_upscale import ScriptPostprocessingUpscale


class LifecycleUpscaler(Upscaler):
    name = 'Lifecycle'

    def __init__(self):
        self.enabled = True
        self.calls = []
        self.fail_upscale = False

    def load_model(self, path):
        self.calls.append(('load', path))

    def unload_model(self, path):
        self.calls.append(('unload', path))

    def do_upscale(self, img, selected_model=None):
        self.calls.append(('upscale', selected_model))
        if self.fail_upscale:
            raise RuntimeError('upscale failed')
        return img


class TestUpscalerSize(unittest.TestCase):
    def test_unload_upscaler_calls_each_registered_model(self):
        class ModelScaler:
            def __init__(self):
                self.unloaded = []

            def unload_model(self, path):
                self.unloaded.append(path)

        scaler = ModelScaler()
        registered = [
            SimpleNamespace(name='Model 2x', scaler=scaler),
            SimpleNamespace(name='Model 4x', scaler=scaler),
            SimpleNamespace(name='No scaler', scaler=None),
        ]

        with patch.object(shared, 'sd_upscalers', registered):
            unload_upscalers()

        self.assertEqual(scaler.unloaded, ['Model 2x', 'Model 4x'])

    def test_find_model_can_skip_remote_downloads(self):
        scaler = LifecycleUpscaler()
        remote_path = 'https://example.test/model.pth'
        info = UpscalerData('Remote model', remote_path, scaler)
        scaler.scalers = [info]

        with patch('modules.modelloader.load_file_from_url') as download:
            found = scaler.find_model('Remote model', download=False)

        self.assertIs(found, info)
        self.assertEqual(info.local_data_path, remote_path)
        download.assert_not_called()

    def test_unload_upscalers_does_not_download_remote_models(self):
        from modules.postprocess.scunet_model import UpscalerSCUNet

        scaler = object.__new__(UpscalerSCUNet)
        remote_path = 'https://example.test/scunet.pth'
        info = UpscalerData('SCUNet remote', remote_path, scaler)
        scaler.scalers = [info]
        scaler.models = {}

        with patch.object(shared, 'sd_upscalers', [info]), patch('modules.modelloader.load_file_from_url') as download:
            unload_upscalers()

        download.assert_not_called()

    def test_wan_unload_skips_gc_when_components_are_absent(self):
        scaler = UpscalerWanUpscale()
        scaler.selected = 'WAN Asymmetric Upscale 2x'

        with patch('modules.devices.torch_gc') as torch_gc:
            scaler.unload_model('WAN Asymmetric Upscale 2x')

        self.assertIsNone(scaler.selected)
        torch_gc.assert_not_called()

    def test_wan_unload_offloads_loaded_components(self):
        class Component:
            def __init__(self):
                self.devices = []

            def to(self, *, device):
                self.devices.append(device)
                return self

        scaler = UpscalerWanUpscale()
        scaler.selected = 'WAN Asymmetric Upscale 2x'
        encode = Component()
        decode = Component()
        scaler.vae_encode = encode
        scaler.vae_decode = decode

        with patch('modules.devices.torch_gc') as torch_gc:
            scaler.unload_model('WAN Asymmetric Upscale 2x')

        self.assertEqual(encode.devices, [devices.cpu])
        self.assertEqual(decode.devices, [devices.cpu])
        self.assertIsNone(scaler.vae_encode)
        self.assertIsNone(scaler.vae_decode)
        self.assertIsNone(scaler.selected)
        torch_gc.assert_called_once_with(force=True)

    def test_wan_load_drops_the_encode_vae_when_the_decode_vae_fails(self):
        scaler = UpscalerWanUpscale()
        encode = torch.nn.Linear(1, 1)

        with patch('diffusers.AutoencoderKLWan.from_pretrained', side_effect=[encode, OSError('no weights')]):
            with self.assertRaisesRegex(OSError, 'no weights'):
                scaler.load_model('WAN Asymmetric Upscale 2x')

        self.assertIsNone(scaler.vae_encode)
        self.assertIsNone(scaler.vae_decode)

    def test_selected_model_lifecycle_unloads_after_upscale(self):
        scaler = LifecycleUpscaler()
        image = Image.new('RGB', (8, 8))

        with patch.dict(shared.opts.data, {'upscaler_unload': True}):
            result = scaler.upscale(image, 1.0, 'test-model')

        self.assertIs(result, image)
        self.assertEqual(scaler.calls, [('load', 'test-model'), ('upscale', 'test-model'), ('unload', 'test-model')])

    def test_selected_model_lifecycle_unloads_after_upscale_failure(self):
        scaler = LifecycleUpscaler()
        scaler.fail_upscale = True
        image = Image.new('RGB', (8, 8))

        with patch.dict(shared.opts.data, {'upscaler_unload': True}):
            with self.assertRaisesRegex(RuntimeError, 'upscale failed'):
                scaler.upscale(image, 1.0, 'test-model')

        self.assertEqual(scaler.calls, [('load', 'test-model'), ('upscale', 'test-model'), ('unload', 'test-model')])

    def test_failed_load_resizes_the_image(self):
        scaler = LifecycleUpscaler()
        image = Image.new('RGB', (8, 8))

        with patch.object(scaler, 'load_model', side_effect=OSError('model file missing')), patch('modules.upscaler.errors.display'):
            result = scaler.upscale(image, 2.0, 'test-model')

        self.assertEqual(result.size, (16, 16))
        self.assertNotIn(('upscale', 'test-model'), scaler.calls)

    def test_upscale_scripts_select_the_model_by_name(self):
        ultimate = importlib.import_module('scripts.ultimate-upscale')
        image = Image.effect_noise((8, 8), 64).convert('RGB')
        expected = image.resize((16, 16), resample=Image.Resampling.NEAREST)
        upscaler = next(x for x in UpscalerResize().scalers if x.name == 'Resize Nearest') # an upscaler without a model file: it has a name and no path

        p = SimpleNamespace(init_images=[image], task_args={}, extra_generation_params={}, seed=1, all_seeds=None)
        with patch.object(shared, 'sd_upscalers', [upscaler]), patch.object(sd_upscale.processing, 'fix_seed'), patch.object(sd_upscale, 'split_grid', side_effect=InterruptedError) as split_grid:
            with self.assertRaises(InterruptedError): # the tiles are not processed
                sd_upscale.SDUpscaleScript().run(p, None, 0, 'Resize Nearest', 2.0)
        self.assertEqual(split_grid.call_args.args[0].tobytes(), expected.tobytes())

        scaler = ultimate.USDUpscaler.__new__(ultimate.USDUpscaler)
        scaler.p, scaler.image, scaler.scale_factor, scaler.scales, scaler.upscaler = SimpleNamespace(width=16, height=16), image, 2, [], upscaler
        scaler.upscale()
        self.assertEqual(scaler.image.tobytes(), expected.tobytes())

    def test_selected_model_stays_loaded_when_unload_is_disabled(self):
        scaler = LifecycleUpscaler()
        image = Image.new('RGB', (8, 8))

        with patch.dict(shared.opts.data, {'upscaler_unload': False}):
            scaler.upscale(image, 1.0, 'test-model')

        self.assertEqual(scaler.calls, [('load', 'test-model'), ('upscale', 'test-model')])

    def test_video_upscale_loads_and_unloads_around_frame_loop(self):
        class VideoScaler:
            def __init__(self):
                self.calls = []
                self.scale = None

            def load_model(self, path):
                self.calls.append(('load', path))

            def do_upscale(self, image, selected_model, output_type='pil', quiet=False):
                self.calls.append(('upscale', selected_model, output_type, quiet))
                return image

            def unload_model(self, path):
                self.calls.append(('unload', path))

        class Progress:
            def __enter__(self):
                return self

            def __exit__(self, _exc_type, _exc_value, _traceback):
                return False

            def add_task(self, **_kwargs):
                return 1

            def update(self, *_args, **_kwargs):
                pass

            def remove_task(self, _task):
                pass

        scaler = VideoScaler()
        model = SimpleNamespace(name='Video model', scaler=scaler)
        frames = torch.zeros((1, 3, 2, 4, 4))

        with patch.object(video_upscale, 'load_upscaler', return_value=model), \
             patch.object(video_upscale, 'pbar', Progress()), \
             patch.dict(shared.opts.data, {'upscaler_unload': True}):
            result = video_upscale.upscale_video(frames, scale=1.0, upscaler_name='Video model')

        self.assertEqual(result.shape, frames.shape)
        self.assertTrue(torch.equal(result, torch.full_like(frames, -1.0)))
        self.assertEqual(scaler.calls, [
            ('load', 'Video model'),
            ('upscale', 'Video model', 'tensor', True),
            ('upscale', 'Video model', 'tensor', True),
            ('unload', 'Video model'),
        ])

    def test_seedvr_postprocessing_unloads_selected_model(self):
        class SeedVRScaler:
            scale = 1.0

            def __init__(self):
                self.unloaded = []

            def do_upscale(self, image, selected_model, **_kwargs):
                return image

            def unload_model(self, path):
                self.unloaded.append(path)

        scaler = SeedVRScaler()
        model = SimpleNamespace(name='SeedVR model', scaler=scaler)
        params = {
            'seedvr_enabled': True,
            'seedvr_selected': 'SeedVR model',
            'seedvr_scale': 2,
            'seedvr_seed': -1,
            'seedvr_steps': 1,
            'seedvr_cfg_scale': 1.5,
            'seedvr_cfg_rescale': 0.0,
            'seedvr_tile_size': 1024,
            'seedvr_tile_overlap': 0.25,
            'seedvr_batch_size': 1,
            'seedvr_batch_overlap': 0,
            'seedvr_offload': True,
            'seedvr_interpolate': 0,
            'seedvr_codec': 'none',
            'seedvr_codec_opt': '',
            'seedvr_vae_memory': 0.5,
            'seedvr_vae_tile_encode': True,
            'seedvr_vae_tile_decode': True,
        }
        pp = PostprocessedImage(Image.new('RGB', (8, 8)))

        with patch.object(shared, 'sd_upscalers', [model]), patch.dict(shared.opts.data, {'upscaler_unload': True}):
            ScriptSeedVR().process(pp, **params)

        self.assertEqual(scaler.unloaded, ['SeedVR model'])

    def test_hqx_reaches_near_target_in_one_pass(self):
        scaler = UpscalerHQX()
        image = Image.new('RGB', (100, 100), 'white')

        with patch.object(scaler, 'do_upscale', wraps=scaler.do_upscale) as do_upscale:
            result = scaler.upscale(image, 2.04, 'HQX Interpolation')

        do_upscale.assert_called_once()
        self.assertEqual(result.size, (204, 204))

    def test_icb_reaches_target(self):
        image = Image.new('RGB', (24, 18), 'white')
        result = UpscalerICBI().upscale(image, 2.0, 'ICB Interpolation')

        self.assertEqual(result.size, (48, 36))

    def test_blend_with_second_upscaler_reaches_target(self):
        pp = PostprocessedImage(Image.new('RGB', (24, 18), 'white'))
        upscalers = UpscalerICBI().scalers + UpscalerResize().scalers

        with patch.object(shared, 'sd_upscalers', upscalers):
            ScriptPostprocessingUpscale().process(
                pp, upscale_mode=0, upscale_by=2.0, upscaler_1_name='ICB Interpolation',
                upscaler_2_name='Resize Lanczos', upscaler_2_visibility=0.5,
            )

        self.assertEqual(pp.image.size, (48, 36))
        self.assertEqual(pp.info['Postprocess upscaler 2'], 'Resize Lanczos')

    def test_hqx_exact_size_preserves_pixels(self):
        scaler = UpscalerHQX()
        image = Image.new('RGB', (100, 100), 'white')
        image.putpixel((50, 50), (32, 64, 128))
        expected = scaler.do_upscale(image, 'HQX Interpolation')

        result = scaler.upscale(image, 2.0, 'HQX Interpolation')

        self.assertEqual(result.size, (200, 200))
        self.assertEqual(result.tobytes(), expected.tobytes())

    def test_scale_to_crop_has_no_black_edge(self):
        pp = PostprocessedImage(Image.new('RGB', (100, 100), 'white'))

        with patch.object(shared, 'sd_upscalers', UpscalerHQX().scalers):
            ScriptPostprocessingUpscale().process(
                pp, upscale_mode=1, upscale_to_width=204, upscale_to_height=204,
                upscale_crop=True, upscaler_1_name='HQX Interpolation',
            )

        self.assertEqual(pp.image.size, (204, 204))
        self.assertEqual(pp.image.getextrema(), ((255, 255),) * 3)

    def test_scale_to_without_crop_covers_both_axes(self):
        with patch.object(shared, 'sd_upscalers', UpscalerHQX().scalers):
            for source, expected in [((12, 11), (16, 15)), ((11, 12), (15, 16))]:
                with self.subTest(source=source):
                    pp = PostprocessedImage(Image.new('RGB', source))
                    ScriptPostprocessingUpscale().process(
                        pp, upscale_mode=1, upscale_to_width=15, upscale_to_height=15,
                        upscale_crop=False, upscaler_1_name='HQX Interpolation',
                    )
                    self.assertEqual(pp.image.size, expected)

    def test_video_with_its_own_upscale_step_saves_the_frames_when_the_interpolation_and_the_upscaler_fail(self):
        from modules import rife
        from modules.minimax import minimax_video
        from modules.video_models import video_minimax

        p = SimpleNamespace(ops=[], task_args={}, seed=1, close=Mock())
        processed = SimpleNamespace(images=[Image.new('RGB', (16, 8), 'red')] * 3)
        options = {'mp4_interpolate': 1, 'mp4_scale': 2.0, 'mp4_upscaler': 'Broken', 'enable_audio': False, 'mp4_frames': False, 'steps': 1, 'mp4_fps': 24}
        args = {name: options.get(name) for name in list(inspect.signature(minimax_video.generate).parameters)[:-2]} # the last two are *args and **kwargs
        with (
            patch.object(minimax_video, 'load_model', return_value='t2va'),
            patch.object(minimax_video, 'prepare_inputs', return_value={}),
            patch.object(minimax_video.models_def, 'find', return_value=None),
            patch.object(minimax_video, 'progress'),
            patch.object(minimax_video, 'sd_models'),
            patch.object(minimax_video, 'scripts_manager'),
            patch.object(minimax_video, 'shared', SimpleNamespace(sd_model=None, sd_loaded=False, state=Mock(), mem_mon=Mock(), opts=shared.opts)),
            patch.object(minimax_video.video_utils, 'check_av'),
            patch.object(minimax_video.processing, 'StableDiffusionProcessingVideo', return_value=p),
            patch.object(minimax_video.processing, 'fix_seed'),
            patch.object(minimax_video.processing, 'process_images', return_value=processed),
            patch.object(video_minimax, 'apply_overrides'),
            patch.object(rife, 'interpolate_nchw', side_effect=RuntimeError('no weights')),
            patch.object(video_upscale, 'upscale_video', side_effect=RuntimeError('no weights')),
            patch.object(minimax_video.video_save, 'save_video', return_value=(3, 'video.mp4', None)) as save,
        ):
            video_file, _text = minimax_video._generate(**args) # pylint: disable=protected-access

        self.assertEqual(video_file, 'video.mp4')
        self.assertEqual(tuple(save.call_args.kwargs['pixels'].shape), (1, 3, 3, 8, 16))
        self.assertEqual(save.call_args.kwargs['mp4_fps'], 24) # no frames were added: a higher rate would play the video too fast


if __name__ == '__main__':
    unittest.main()
