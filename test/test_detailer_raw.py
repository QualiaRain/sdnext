import os
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.detailer.detailer import _composite_raw, _raw_rgb


class TestDetailerRaw(unittest.TestCase):
    def test_raw_rgb_preserves_float_samples(self):
        raw = np.full((2, 3, 3), 0.375, dtype=np.float32)

        result = _raw_rgb(raw)

        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, raw)

    def test_composite_raw_applies_cropped_overlay(self):
        base = np.full((4, 4, 3), 0.25, dtype=np.float32)
        patch = np.full((2, 2, 3), 0.75, dtype=np.float32)
        overlay = np.zeros((4, 4, 4), dtype=np.uint8)
        overlay[:, :, 3] = 255
        overlay[1:3, 1:3, 3] = 0

        result = _composite_raw(base, patch, (1, 1, 2, 2), Image.fromarray(overlay), Image.new('RGB', (4, 4)))

        expected = base.copy()
        expected[1:3, 1:3] = patch
        np.testing.assert_array_equal(result, expected)

    def test_composite_raw_resizes_cropped_sample(self):
        base = np.full((4, 4, 3), 0.25, dtype=np.float32)
        patch = np.full((4, 4, 3), 0.75, dtype=np.float32)
        overlay = np.zeros((4, 4, 4), dtype=np.uint8)
        overlay[:, :, 3] = 255
        overlay[1:3, 1:3, 3] = 0

        result = _composite_raw(base, patch, (1, 1, 2, 2), Image.fromarray(overlay), Image.new('RGB', (4, 4)))

        expected = base.copy()
        expected[1:3, 1:3] = 0.75
        np.testing.assert_allclose(result, expected, atol=1e-7)

    def test_composite_raw_blends_soft_mask(self):
        base = np.full((2, 2, 3), 0.25, dtype=np.float32)
        patch = np.full((2, 2, 3), 0.75, dtype=np.float32)
        overlay = np.zeros((2, 2, 4), dtype=np.uint8)
        overlay[:, :, 3] = 128

        result = _composite_raw(base, patch, None, Image.fromarray(overlay), Image.new('RGB', (2, 2)))

        alpha = 128 / 255.0
        expected = patch * (1.0 - alpha) + base * alpha
        np.testing.assert_allclose(result, expected, atol=1e-7)


class TestDetailerLastResult(unittest.TestCase):
    def test_crop_pass_keeps_the_last_result(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from modules import processing, shared
        from modules.detailer import detailer, DetailerResult
        from modules.modeldata import model_data

        class Pipe: # the detailer puts back the class of the loaded pipeline
            sd_checkpoint_info = None

        def crop_pass(pc): # as process_images_inner does, with the crop's own result
            return processing.get_processed(pc, images_list=[Image.new('RGB', (64, 64), 'red')], seed=2)

        last = SimpleNamespace(images=[Image.new('RGB', (64, 64))], all_seeds=[1])
        with (
            patch.object(model_data, 'sd_model', Pipe()), patch.object(model_data, 'locked', False),
            patch.object(processing, 'processed', last), patch.object(processing, 'process_images_inner', crop_pass),
            patch.object(detailer, 'get_mode', lambda _model: 'edit'), patch.dict(shared.opts.data, detailer_args='', detailer_models=['stub']),
        ):
            instance = detailer.Detailer()
            instance.load = lambda name: (name, object())
            instance.predict = lambda *_args, **_kwargs: [DetailerResult(0, 'face', 0.9, [16, 16, 48, 48], Image.new('L', (64, 64), 255))]
            instance.filter = lambda items, *_args, **_kwargs: items
            p = instance.make_processing(last.images[0], prompt='face', seed=2)
            result, _raw = instance.restore(np.array(last.images[0]), p)
            self.assertEqual(result[0][0, 0].tolist(), [255, 0, 0])
            self.assertIs(processing.processed, last)


if __name__ == '__main__':
    unittest.main()
