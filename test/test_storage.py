#!/usr/bin/env python
"""
Folders of the images and videos on the storage page

No running server required.

- the folders are those the images are saved to, below the base folder when one is set
- a folder that several settings name is measured once

Usage:
    python test/test_storage.py
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
os.environ['SD_NODEBUG'] = '1'
sys.argv = [sys.argv[0]]

from modules import shared, storage  # pylint: disable=wrong-import-position


FOLDERS = {
    'outdir_txt2img_samples': 'Text', 'outdir_img2img_samples': 'Image', 'outdir_control_samples': 'Control', 'outdir_extras_samples': 'Extras', 'outdir_save': 'Save', 'outdir_video': 'Video',
    'outdir_txt2img_grids': 'Grids', 'outdir_img2img_grids': 'Grids', 'outdir_control_grids': 'Grids',
}


class TestStorageFolders(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(suffix='-storage')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def sizes(self, base, **folders):
        options = {name: f'outputs/{name}' for name in FOLDERS} | folders
        for i, (name, folder) in enumerate(options.items()):
            target = self.root / folder
            target.mkdir(parents=True, exist_ok=True)
            (target / f'{name}.png').write_bytes(b'x' * 10 ** (i % 6))
        with patch.dict(shared.opts.data, {**options, 'outdir_samples': base, 'outdir_grids': base}):
            return {location.name: location.size for location in storage.check_storage(types=['Images', 'Videos'], silent=True)}

    def test_folders_below_the_base_folder_are_measured(self):
        self.assertEqual(self.sizes(str(self.root)), {'Text': 1, 'Image': 10, 'Control': 100, 'Extras': 1000, 'Save': 10000, 'Video': 100000, 'Grids': 111})

    def test_folder_of_several_settings_is_measured_once(self):
        grids = {name: 'outputs/grids' for name, location in FOLDERS.items() if location == 'Grids'} # as by default
        (self.root / 'outputs/grids').mkdir(parents=True)
        (self.root / 'outputs/grids/grid.png').write_bytes(b'x' * 1000)
        self.assertEqual(self.sizes(str(self.root), **grids)['Grids'], 1111) # the file above and one for each of the three settings

    def test_full_path_ignores_the_base_folder(self):
        sizes = self.sizes(str(self.root / 'other'), **{name: str(self.root / name) for name in FOLDERS})
        self.assertEqual((sizes['Text'], sizes['Video'], sizes['Grids']), (1, 100000, 111))

    def test_empty_folder_never_measures_the_app(self):
        for base in ('', str(self.root)):
            with self.subTest(base=base), patch.dict(shared.opts.data, {**dict.fromkeys(FOLDERS, ''), 'outdir_samples': base, 'outdir_grids': base}):
                self.assertEqual([location.paths for location in storage.get_all_locations(['Images', 'Videos']) if location.paths], [])


if __name__ == '__main__':
    unittest.main()
