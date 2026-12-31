"""CPU-only regression coverage for display-only sampler and upscaler filters."""

import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from modules import processing
from modules.ui_common import filter_ui_choices, reuse_seed


class TestUiChoiceFilters(unittest.TestCase):
    def setUp(self):
        self.choices = ['Default', 'Euler', 'DPM++ 2M', 'Lanczos']

    def test_empty_preferences_leave_choices_unfiltered(self):
        visible, filtered = filter_ui_choices(self.choices, [])
        self.assertEqual(visible, self.choices)
        self.assertFalse(filtered)

    def test_preferences_filter_only_current_catalog_choices(self):
        visible, filtered = filter_ui_choices(self.choices, ['Euler', 'Lanczos'])
        self.assertEqual(visible, ['Euler', 'Lanczos'])
        self.assertTrue(filtered)

    def test_stale_preferences_do_not_hide_the_catalog(self):
        visible, filtered = filter_ui_choices(self.choices, ['Removed sampler'])
        self.assertEqual(visible, self.choices)
        self.assertFalse(filtered)

    def test_saved_selection_remains_available_when_not_preferred(self):
        visible, filtered = filter_ui_choices(self.choices, ['Euler'], selected='DPM++ 2M')
        self.assertEqual(visible, ['Euler', 'DPM++ 2M'])
        self.assertTrue(filtered)

    def test_none_remains_the_first_choice(self):
        visible, filtered = filter_ui_choices(['Lanczos', 'None', 'Nearest'], ['Lanczos'], selected='None')
        self.assertEqual(visible, ['None', 'Lanczos'])
        self.assertTrue(filtered)


class TestReuseSeed(unittest.TestCase):
    def reuse(self, index, seeds, texts, first=0):
        click = Mock()
        reuse_seed(None, SimpleNamespace(click=click))
        infotexts = [f'a cat\nSteps: 4, {f"Seed: {seed}, " if seed is not None else ""}App: SD.Next' for seed in texts]
        result = SimpleNamespace(images=[None] * len(texts), seed=seeds[0], all_seeds=seeds, infotexts=infotexts, index_of_first_image=first)
        with patch.object(processing, 'processed', result):
            return click.call_args.kwargs['fn'](index)

    def test_each_image_gives_its_own_seed(self):
        for name, seeds, texts, first in (
            ('batch', [1, 2, 3], [1, 2, 3], 0),
            ('grid', [1, 2, 3], [1, 1, 2, 3], 1),
            ('stopped batch with a grid', [1, 2, 3, 4], [1, 1, 2, 3], 1),
            ('a mask before each image', [1, 2], [1, 1, 2, 2], 0),
        ):
            with self.subTest(name=name):
                self.assertEqual([self.reuse(i, seeds, texts, first) for i in range(len(texts))], texts)

    def test_no_selection_or_no_seed_in_the_text(self):
        self.assertEqual([self.reuse(i, [1, 2], [1, 2]) for i in (-1, 2)], [1, 1])
        self.assertEqual([self.reuse(i, [1, 2], [None] * 3, 1) for i in range(3)], [1, 1, 2])


if __name__ == '__main__':
    unittest.main()
