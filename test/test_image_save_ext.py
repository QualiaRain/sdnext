import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from modules import images, img2img, shared


class TestImageSaveExtension(unittest.TestCase):
    def _save_image(self, extension):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            shared.opts.data,
            save_to_dirs=False,
            save_images_add_number=False,
            image_max_depth=False,
            image_max_hdr=False,
        ):
            image = Image.new('RGB', (16, 16), 'white')
            filename, _, _ = images.save_image(image, path=directory, extension=extension, forced_filename='sample')

            self.assertEqual(filename, str(Path(directory) / f'sample{extension}'))
            return Path(filename).read_bytes()

    def test_uppercase_png(self):
        self.assertEqual(self._save_image('.PNG')[:8], b'\x89PNG\r\n\x1a\n')

    def test_uppercase_webp(self):
        header = self._save_image('.WEBP')[:12]
        self.assertEqual((header[:4], header[8:12]), (b'RIFF', b'WEBP'))

    def test_uppercase_tiff(self):
        self.assertIn(self._save_image('.TIFF')[:4], (b'II*\x00', b'MM\x00*'))

    def test_lowercase_png(self):
        self.assertEqual(self._save_image('.png')[:8], b'\x89PNG\r\n\x1a\n')

    def test_unknown_extension(self):
        self.assertEqual(self._save_image('.unknown')[:3], b'\xff\xd8\xff')

    def test_extension_never_adds_a_folder(self):
        for extension in ('/../../escaped.png', 'png/../../escaped.png', '..\\..\\escaped.png', '\uff0f..\uff0f..\uff0fescaped.png', 'a\0b.png'):
            with self.subTest(extension=extension), tempfile.TemporaryDirectory() as directory, patch.dict(
                shared.opts.data,
                save_to_dirs=False,
                save_images_add_number=False,
            ):
                folder = Path(directory) / 'one' / 'two'
                filename, _, _ = images.save_image(Image.new('RGB', (16, 16), 'white'), path=str(folder), extension=extension, forced_filename='sample')
                self.assertEqual([str(path) for path in Path(directory).rglob('*') if path.is_file()], [filename])
                self.assertEqual(Path(filename).parent, folder)
                self.assertNotIn('\\', Path(filename).name)


class TestBatchFolder(unittest.TestCase):
    def test_img2img_batch_saves_in_the_folder_of_the_other_images(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'input.png'
            Image.new('RGB', (16, 16), 'white').save(source)
            p = Mock(prompt='a cat', seed=1, n_iter=1, batch_size=1, scale_by=1, extra_generation_params={})
            with (
                patch.dict(shared.opts.data, outdir_samples=str(Path(directory) / 'base'), outdir_img2img_samples='image', save_to_dirs=False, use_original_name_batch=True),
                patch.object(img2img, 'scripts_manager', Mock(scripts_img2img=Mock(alwayson_scripts=[], run=Mock(return_value=None)))),
                patch.object(img2img.processing, 'fix_seed'),
                patch.object(img2img.processing, 'process_images', return_value=SimpleNamespace(images=[Image.new('RGB', (16, 16))])),
                patch.object(images, 'save_image', return_value=('', '', '')) as save,
                patch('os.makedirs'),
            ):
                img2img.process_batch(p, [SimpleNamespace(name=str(source))], '', '', '', [0])
            self.assertEqual(save.call_args.kwargs['path'], str(Path(directory) / 'base' / 'image'))


if __name__ == '__main__':
    unittest.main()
