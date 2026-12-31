import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from modules import extra_networks, sd_models, shared
from modules.modeldata import model_data
from modules.processing import process_images_inner
from modules.processing_class import StableDiffusionProcessing
from modules.processing_helpers import calculate_refiner_steps, get_refiner_start


class TestHiresRefinerStart(unittest.TestCase):
    def test_hires_start_overrides_primary_only_for_hires(self):
        p = SimpleNamespace(enable_hr=True, refiner_start=0.4, hr_refiner_start=0.8)

        self.assertEqual(get_refiner_start(p), 0.4)
        self.assertEqual(get_refiner_start(p, hires=True), 0.8)

    def test_default_or_disabled_hires_start_preserves_primary(self):
        for enabled, hr_start in ((True, 0), (False, 0.8)):
            with self.subTest(enabled=enabled, hr_start=hr_start):
                p = SimpleNamespace(enable_hr=enabled, refiner_start=0.4, hr_refiner_start=hr_start)
                self.assertEqual(get_refiner_start(p, hires=True), 0.4)

    def test_refiner_steps_use_selected_start(self):
        p = SimpleNamespace(enable_hr=True, refiner_start=0.4, hr_refiner_start=0.8, refiner_steps=20, denoising_strength=0.3)
        with patch('modules.processing_helpers.shared', SimpleNamespace(sd_refiner_type='sdxl')):
            primary_steps = calculate_refiner_steps(p)
            hires_steps = calculate_refiner_steps(p, refiner_start=get_refiner_start(p, hires=True))

        self.assertNotEqual(primary_steps, hires_steps)


class TestRefinerPromptNetworks(unittest.TestCase):
    def test_a_second_run_does_not_get_the_networks_of_the_refiner_prompt(self):
        class Pipe:
            sd_checkpoint_info = None

        used = []

        def generate(p): # as a hires pass with its own prompt does
            used.append([item.positional[0] for item in p.network_data['lora']])
            p.network_data.clear()
            _, p.network_data = extra_networks.parse_prompts([p.refiner_prompt], p.network_data)
            return [Image.new('RGB', (8, 8))]

        with (
            patch.object(model_data, 'sd_model', Pipe()), patch.object(model_data, 'locked', False),
            patch.object(sd_models, 'set_diffuser_pipe', side_effect=lambda pipe, _task: pipe),
            patch('modules.processing_diffusers.process_diffusers', side_effect=generate),
            patch.object(shared, 'history', Mock()),
        ):
            p = StableDiffusionProcessing(prompt='a cat <lora:base:1.0>', refiner_prompt='a dog <lora:refiner:1.0>', seed=1, width=8, height=8, do_not_save_samples=True)
            for _ in range(2): # control runs the same request once for each input
                process_images_inner(p)

        self.assertEqual(used, [['base'], ['base']])


if __name__ == '__main__':
    unittest.main()
