import json
import sys
import time
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from modules.image import save, save_max, save_std
from modules.image.save_max import check_imagecodecs_capabilities


FORMATS = (
    ('jpg', 'JPEG'),
    ('png', 'PNG'),
    ('webp', 'WEBP'),
    ('tiff', 'TIFF'),
    ('jp2', 'JP2'),
    ('jxl', 'JXL'),
    ('heif', 'HEIF'),
    ('avif', 'AVIF'),
    ('exr', 'EXR'),
)

STANDARD_CASES = (
    ('default', {}),
    ('lossless', {'image_lossless': True}),
)

ADVANCED_CASES = (
    ('default', {}),
    ('max-depth', {'image_max_depth': True}),
    ('optimize', {'image_optimize': True}),
    ('max-hdr', {'image_max_hdr': True}),
    ('lossless', {'image_lossless': True}),
    ('max-depth-lossless', {'image_max_depth': True, 'image_lossless': True}),
    ('max-hdr-lossless', {'image_max_hdr': True, 'image_lossless': True}),
)


class TestImageSave(unittest.TestCase):
    def test_supported_formats_and_image_options(self):
        Image.init()
        _, advanced_capabilities = check_imagecodecs_capabilities()
        source = Image.fromarray(np.arange(1024 * 1024 * 3, dtype=np.uint8).reshape(1024, 1024, 3))

        with tempfile.TemporaryDirectory() as temp_dir:
            for extension, fmt in FORMATS:
                standard_fmt = 'JPEG2000' if fmt == 'JP2' else fmt
                standard_supported = find_spec('OpenEXR') is not None if fmt == 'EXR' else standard_fmt in Image.SAVE
                modes = (
                    ('standard', False, standard_supported, STANDARD_CASES),
                    ('advanced', True, advanced_capabilities.get(fmt, False), ADVANCED_CASES),
                )
                for mode, advanced, supported, cases in modes:
                    if not supported:
                        with self.subTest(format=extension, mode=mode):
                            self.skipTest(f'{mode} encoder for {extension} is unavailable')
                        continue
                    for case, overrides in cases:
                        with self.subTest(format=extension, mode=mode, options=case):
                            values = {
                                'image_advanced': advanced,
                                'image_max_depth': False,
                                'image_optimize': False,
                                'image_max_hdr': False,
                                'image_lossless': False,
                                'image_quality': 85,
                                'image_compression': 5,
                            }
                            values.update(overrides)
                            options = SimpleNamespace(**values)
                            path = Path(temp_dir) / f'{extension}-{mode}-{case}.{extension}'
                            with (
                                patch.object(save.shared, 'opts', options),
                                patch.object(save_std, 'opts', options),
                                patch.object(save_max, 'opts', options),
                            ):
                                t0 = time.time()
                                result = save.save_image_to_file(source, str(path), extension, metadata=False)
                                t1 = time.time()
                                print(f'size={path.stat().st_size} time={t1 - t0} path={path}')

                            self.assertIs(result, source)
                            self.assertTrue(path.is_file())
                            self.assertGreater(path.stat().st_size, 0)

    def test_advanced_save_without_the_package_uses_the_standard_one(self):
        source = Image.new('RGB', (16, 16), 'red')
        check_imagecodecs_capabilities.cache_clear()
        self.addCleanup(check_imagecodecs_capabilities.cache_clear)
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(save.shared.opts.data, image_advanced=True), patch.dict(sys.modules, imagecodecs=None), patch('installer.install') as install:
            for index in range(2):
                path = Path(temp_dir) / f'image-{index}.png'
                save.save_image_to_file(source, str(path), 'PNG')
                with Image.open(path) as image:
                    self.assertEqual((image.format, image.size), ('PNG', (16, 16)))
        install.assert_called_once()

    def test_advanced_save_without_encoder_uses_the_standard_one(self):
        source = Image.new('RGB', (16, 16), 'red')
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(save.shared.opts.data, image_advanced=True), patch.object(save_max, 'check_imagecodecs_capabilities', lambda: ('test', {'WEBP': False})):
            for extension, fmt in (('webp', 'WEBP'), ('bmp', 'BMP')): # no encoder in the installed build, not written by the package at all
                with self.subTest(format=fmt):
                    path = Path(temp_dir) / f'image.{extension}'
                    save.save_image_to_file(source, str(path), fmt)
                    with Image.open(path) as image:
                        self.assertEqual((image.format, image.size), (fmt, (16, 16)))

    def test_the_log_names_the_save_that_wrote_the_file(self):
        Image.init()
        for extension, method in (('png', 'imagecodecs'), ('bmp', 'pil')):
            with self.subTest(format=extension), tempfile.TemporaryDirectory() as temp_dir, patch.dict(save.shared.opts.data, image_advanced=True), \
                    patch.object(save_max, 'check_imagecodecs_capabilities', lambda: ('test', {'PNG': True})), \
                    patch.object(save_max, 'save_image_max', lambda image, fn, *args, **kwargs: image.save(fn)), \
                    patch.object(save.log, 'info') as info:
                path = Path(temp_dir) / 'image'
                params = SimpleNamespace(image=Image.new('RGB', (16, 16), 'red'), pnginfo=None, raw=None)
                save.save_queue.put((params, str(path), f'.{extension}', '', None, False)) # the save thread writes it
                save.save_queue.join()
                self.assertTrue(path.with_suffix(f'.{extension}').is_file())
                self.assertIn(f'method={method} ', ' '.join(str(call.args[0]) for call in info.call_args_list))

    def test_save_button_keeps_the_text_of_each_image(self):
        import zipfile
        from modules import shared, ui_common
        options = {'outdir_samples': '', 'directories_filename_pattern': 'folder', 'save_txt': True, 'samples_save_zip': True, 'save_selected_only': False}
        with tempfile.TemporaryDirectory() as temp_dir:
            source, target = Path(temp_dir) / 'source', Path(temp_dir) / 'save'
            source.mkdir()
            for extension in ('png', 'jpg'):
                save.save_image_to_file(Image.new('RGB', (16, 16)), str(source / f'same.{extension}'), extension, exifinfo=f'text of {extension}', pnginfo={'parameters': f'text of {extension}'})
            files = [{'name': str(source / f'same.{extension}')} for extension in ('png', 'jpg')]
            expected = {'folder/same.png': None, 'folder/same.txt': 'text of png', 'folder/same-1.jpg': None, 'folder/same-1.txt': 'text of jpg'}
            with patch.dict(shared.opts.data, {**options, 'outdir_save': str(target)}), patch.object(ui_common.paths, 'temp_dir', 'none'), patch('modules.gr_tempdir.check_tmp_file', return_value=True):
                for _ in range(2): # the second save finds the files of the first one
                    ui_common.save_files('{}', files, '', -1)
                    self.assertEqual({path.relative_to(target).as_posix() for path in target.glob('folder/*')}, set(expected))
                    with zipfile.ZipFile(target / 'images.zip') as archive:
                        self.assertEqual(sorted(archive.namelist()), sorted(expected))
                        for name, text in expected.items():
                            if text is not None:
                                self.assertEqual(archive.read(name).decode().strip(), text)

    def test_save_button_names_images_without_generation_info(self):
        from modules import shared, ui_common
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / 'save'
            files = []
            for seed in (11, 12, 'abc'): # an image of another app can record any text as its seed
                files.append({'name': str(Path(temp_dir) / f'{seed}.png')})
                save.save_image_to_file(Image.new('RGB', (16, 16)), files[-1]['name'], 'png', pnginfo={'parameters': f'cat {seed}\nSteps: 4, Seed: {seed}, App: SD.Next'})
            options = {'outdir_samples': '', 'directories_filename_pattern': '[seed]-[prompt_words]-[steps]', 'samples_filename_pattern': '[seed]-[prompt_words]', 'save_images_add_number': False, 'samples_format': 'png', 'save_txt': False, 'samples_save_zip': False}
            # as from the control tab, from the process and gallery tabs, which hold the text of the shown image, and with the text of an image of another app
            for number, js_data in enumerate(('', 'cat 11\nSteps: 4, Seed: 11, App: SD.Next', '{"3": {"class_type": "KSampler"}, "prompt": {"4": {}}}', '5')):
                with self.subTest(js_data=js_data), patch.dict(shared.opts.data, options, outdir_save=str(target / f'{number}')), patch.object(ui_common.paths, 'temp_dir', 'none'), patch('modules.gr_tempdir.check_tmp_file', return_value=True):
                    ui_common.save_files(js_data, files, '', -1)
                    self.assertEqual(sorted(path.relative_to(target / f'{number}').as_posix() for path in (target / f'{number}').glob('**/*.png')), ['-cat abc-4/abc.png', '11-cat 11-4/11.png', '12-cat 12-4/12.png'])
                with self.subTest(js_data=js_data, unsaved=True), patch.dict(shared.opts.data, options, outdir_save=str(target / f'{number}-unsaved')), patch.object(ui_common.paths, 'temp_dir', temp_dir), patch('modules.gr_tempdir.check_tmp_file', return_value=True):
                    ui_common.save_files(js_data, [{**file, 'is_file': True} for file in files], '', -1) # not written to an output folder yet
                    self.assertEqual(sorted(path.name for path in (target / f'{number}-unsaved').glob('**/*.png')), ['-cat abc.png', '11-cat 11.png', '12-cat 12.png'])

    def test_save_button_reads_the_styles_of_the_infotext(self):
        from modules import shared, ui_common
        with tempfile.TemporaryDirectory() as temp_dir:
            source, target = Path(temp_dir) / 'image.png', Path(temp_dir) / 'save'
            Image.new('RGB', (16, 16)).save(source)
            options = {'outdir_samples': '', 'outdir_save': str(target), 'directories_filename_pattern': '[styles]', 'save_txt': False, 'samples_save_zip': False}
            with patch.dict(shared.opts.data, options), patch.object(ui_common.paths, 'temp_dir', 'none'), patch('modules.gr_tempdir.check_tmp_file', return_value=True), \
                    patch.object(shared.prompt_styles, 'styles', {'Warm, soft': None}):
                for styles, folder in (('Warm, soft', 'Warm, soft'), ('Warm, soft; ink', 'Warm, soft,ink'), ('ink, oil', 'ink,oil'), ('ink', 'ink')):
                    with self.subTest(styles=styles):
                        ui_common.save_files(json.dumps({'infotexts': [''], 'Styles': styles}), [{'name': str(source)}], '', -1)
                        self.assertTrue((target / folder / 'image.png').is_file(), [path.name for path in target.iterdir()])


if __name__ == '__main__':
    unittest.main()
