"""Offline regression for ranges such as 1-5 in the XYZ grid axis values."""

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.exceptions import HTTPException

import installer
from modules import cmd_args

# Initialize SD.Next arguments before importing the grid script.
with patch.object(sys, 'argv', sys.argv[:1]):
    cmd_args.parse_args()
installer.add_args(cmd_args.parser)
cmd_args.parsed, _ = cmd_args.parser.parse_known_args([])

from scripts import xyz_grid
from scripts.xyz import xyz_grid_shared


class GridValues(Exception):
    """Raised instead of drawing the grid, carries the parsed X values."""


def stop_at_grid(_p, xs, **_kwargs):
    raise GridValues(xs)


class TestXYZRange(unittest.TestCase):
    def axis_values(self, axis_type, values):
        script = xyz_grid.XYZGridScript()
        script.current_axis_options = [
            xyz_grid.AxisOption('Nothing', str, None),
            xyz_grid.AxisOption('Test', axis_type, None),
        ]
        p = SimpleNamespace(seed=1, all_seeds=[1], steps=1, n_iter=1, batch_size=1, enable_hr=False, detailer_enabled=False, override_settings={})
        state = Mock(interrupt_requests=0, interrupted=False)
        state.find.return_value = {'job': 'xyz grid', 'op': 'begin'}
        with (
            patch.object(xyz_grid, 'active', False),
            patch.object(xyz_grid, 'shared', SimpleNamespace(opts=SimpleNamespace(return_grid=True), state=state)),
            patch.object(xyz_grid, 'SharedSettingsStackHelper'),
            patch.object(xyz_grid, 'draw_xyz_grid', stop_at_grid),
        ):
            with self.assertRaises(GridValues) as stopped:
                script.process(
                    p, True,
                    'Test', values, [], 'Nothing', '', [], 'Nothing', '', [],
                    False, False, False, True, False, False, False, False, 0,
                    False, 'None', 2.0, False, 1, 0,
                )
        return stopped.exception.args[0]

    def test_range_without_count_includes_every_step(self):
        cases = (
            (int, '1-3', [1, 2, 3]),
            (int, '1-10', [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
            (int, '5-1', [5, 4, 3, 2, 1]),
            (int, '1-3, 20', [1, 2, 3, 20]),
            (float, '4-8', [4.0, 5.0, 6.0, 7.0, 8.0]),
            (float, '1.1-4.1', [1.1, 2.1, 3.1, 4.1]),
        )
        for axis_type, values, expected in cases:
            with self.subTest(type=axis_type.__name__, values=values):
                self.assertEqual(self.axis_values(axis_type, values), expected)

    def test_processing_args_axis_keeps_the_output_folders(self):
        from modules import shared
        with tempfile.TemporaryDirectory() as folder, patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[os.path.join(folder, 'allowed')])):
            allowed, outside = os.path.join(folder, 'allowed', 'cats'), os.path.join(folder, 'outside')
            p = SimpleNamespace(outpath_samples=None, steps=1)
            xyz_grid_shared.apply_processing(p, f'steps=2;outpath_samples={allowed}', [])
            self.assertEqual((p.steps, p.outpath_samples), (2, allowed))
            with self.assertRaises(HTTPException):
                xyz_grid_shared.apply_processing(p, f'outpath_samples={outside}', [])
            self.assertEqual(p.outpath_samples, allowed)

    def test_server_options_axis_leaves_out_the_restricted_options(self):
        with patch.object(xyz_grid_shared, 'set_option') as set_option:
            xyz_grid_shared.apply_options(None, 'save_init_img=1;outdir_init_images=outside;outdir_samples=outside;wildcards_dir=outside;browser_folders=outside', [])
        set_option.assert_called_once_with('save_init_img', 1)

    def test_range_with_count_and_short_range_are_unchanged(self):
        cases = (
            (int, '10-50:5', [10, 20, 30, 40, 50]),
            (int, '7', [7]),
            (float, '0.5-1.0', [0.5, 1.0]),
            (float, '0-1:5', [0.0, 0.25, 0.5, 0.75, 1.0]),
        )
        for axis_type, values, expected in cases:
            with self.subTest(type=axis_type.__name__, values=values):
                self.assertEqual(self.axis_values(axis_type, values), expected)


if __name__ == '__main__':
    unittest.main()
