import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
from PIL import Image

from modules import gr_hijack, shared, ui_common, ui_control_helpers
from scripts.watermark import get_watermark_path


class TestGradioInputFiles(unittest.TestCase):
    """The client names the files of file, video and audio inputs: only its uploads and files in the allowed folders are opened"""
    @classmethod
    def setUpClass(cls):
        gr_hijack.init()

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory(suffix='-inputs')
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name).resolve()
        self.uploads, self.allowed, self.outside = root / 'uploads', root / 'allowed', root / 'outside'
        for folder in (self.uploads / 'hash', self.allowed, self.outside):
            folder.mkdir(parents=True)
        self.secrets = self.allowed / 'secrets.json'
        for patcher in (
            patch.dict(os.environ, GRADIO_TEMP_DIR=str(self.uploads)),
            patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])),
            patch.object(shared.opts, 'secretsfn', str(self.secrets)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        with gr.Blocks(analytics_enabled=False) as self.blocks:
            button = gr.Button()
            for component in (gr.File(type='binary'), gr.File(file_count='multiple'), gr.Video(), gr.UploadButton()):
                button.click(fn=lambda x: x, inputs=[component], outputs=[])

    def read(self, fn_index, path):
        value = {'name': str(path), 'data': None, 'is_file': True}
        value = self.blocks.preprocess_data(fn_index, [[value] if fn_index == 1 else value], {})[0]
        value = value[0] if isinstance(value, list) else value
        if not isinstance(value, bytes):
            fn = value if isinstance(value, str) else value.name
            self.assertIn(self.uploads, Path(fn).resolve().parents)
            value = Path(fn).read_bytes()
        return value

    def test_uploads_and_allowed_files_are_opened(self):
        for path in (self.uploads / 'hash' / 'clip.mp4', self.allowed / 'clip.mp4'):
            path.write_bytes(b'media')
            for fn_index in range(4):
                with self.subTest(path=path.parent.name, fn_index=fn_index):
                    self.assertEqual(self.read(fn_index, path), b'media')

    def test_other_files_are_refused(self):
        self.secrets.write_text(json.dumps({'example': 'value'}), encoding='utf-8')
        (self.outside / 'clip.mp4').write_bytes(b'media')
        for path in (self.secrets, self.outside / 'clip.mp4', self.outside / 'missing.mp4', self.uploads / '..' / 'outside' / 'clip.mp4'):
            for fn_index in range(4):
                with self.subTest(path=path, fn_index=fn_index):
                    with self.assertRaisesRegex(PermissionError, 'file not allowed'):
                        self.read(fn_index, path)
        self.assertEqual([path.name for path in self.uploads.rglob('*') if path.is_file()], [], 'a refused file was copied to the folder of the uploads')

    def test_delete_returns_no_other_files_to_the_gallery(self):
        upload, outside = self.uploads / 'hash' / 'image.png', self.outside / 'image.png'
        for path in (upload, outside, self.secrets):
            path.write_bytes(b'image')
        files, _html = ui_common.delete_files('', [], [str(outside), f'http://127.0.0.1/file={upload}', str(self.secrets)], -1)
        self.assertEqual(files, [str(upload)])

    def test_delete_keeps_names_that_hold_the_text_of_a_link(self):
        folder = self.uploads / 'file=hash'
        folder.mkdir()
        names = [str(folder / 'image.png'), str(self.uploads / 'hash' / 'a file=b.png')]
        for name in names:
            Path(name).write_bytes(b'image')
        files, _html = ui_common.delete_files('', [], [*names, f'http://127.0.0.1/file={names[0]}'], -1)
        self.assertEqual(files, [*names, names[0]])

    def test_delete_of_the_next_image_removes_its_file(self):
        # the gallery gets the other images back after a delete: shown from a copy, the next delete removed the copy only
        saved = [self.outside / f'{name}.png' for name in ('first', 'second', 'third')]
        for path in saved:
            Image.new('RGB', (8, 8)).save(path)
        shared.demo.temp_file_sets = [{str(path) for path in saved}] # as after a generation
        shown = [str(path) for path in saved]
        for path in saved[:2]:
            files, html = ui_common.delete_files('', [{'name': name} for name in shown], shown, 0)
            shown = [item['name'] for item in gr.Gallery(render=False).postprocess(files)]
            self.assertIn(str(path), html)
            self.assertFalse(path.exists())
        self.assertEqual(shown, [str(saved[2])])
        self.assertTrue(saved[2].exists())

    def test_delete_keeps_the_files_of_the_other_galleries(self):
        # the page of the gallery tab also names the images of the other galleries: shown from their files, the next delete there removed them all
        opened, other = self.outside / 'opened.png', self.outside / 'other.png'
        for path in (opened, other):
            Image.new('RGB', (8, 8)).save(path)
        gallery = gr.Gallery(render=False)
        shared.demo.temp_file_sets = [{str(opened), str(other)}, gallery.temp_files] # as after a generation, and the copies of the gallery
        files, html = ui_common.delete_files('', [{'name': str(opened)}], [str(other), str(opened)], -1)
        self.assertIn(str(opened), html)
        shown = [item['name'] for item in gallery.postprocess(files)]
        self.assertEqual(len(shown), 1)
        self.assertIn(self.uploads, Path(shown[0]).parents)
        ui_common.delete_files('', [{'name': name} for name in shown], shown, -1)
        self.assertFalse(opened.exists())
        self.assertTrue(other.exists())

    def test_watermark_named_in_a_request(self):
        for path in (self.allowed / 'mark.png', self.outside / 'mark.png', self.secrets):
            path.write_bytes(b'image')
        self.assertEqual(get_watermark_path(str(self.allowed / 'mark.png')), str(self.allowed / 'mark.png'))
        self.assertEqual(get_watermark_path(SimpleNamespace(name='upload.png')), 'upload.png')
        for value in (str(self.outside / 'mark.png'), str(self.secrets), '', None):
            self.assertFalse(get_watermark_path(value), value)

    def test_control_takes_no_file_name_from_kanvas(self):
        path = self.allowed / 'mark.png'
        Image.new('RGB', (8, 8)).save(path)
        drawing = {'kanvas': True, 'image': base64.b64encode(path.read_bytes()).decode('ascii'), 'mask': ''}
        self.addCleanup(ui_control_helpers.select_input, 'Kanvas', 0, None, None, None, None, None) # clears the stored input
        for value in (str(path), [str(path)], [{'name': str(path)}], {'name': str(path)}, {'mask': None, 'image': str(path)}, {'kanvas': True, 'path': str(path)}):
            for args in ((value, None), (None, value), (value, value)):
                with self.subTest(args=args):
                    ui_control_helpers.select_input('Kanvas', 2, None, None, None, *args)
                    self.assertFalse([x for x in [*(ui_control_helpers.input_source or []), *(ui_control_helpers.input_init or [])] if x is not None])
        ui_control_helpers.select_input('Kanvas', 2, None, None, None, drawing, drawing)
        self.assertTrue(all(isinstance(x, Image.Image) for x in [*ui_control_helpers.input_source, *ui_control_helpers.input_init]))

    def test_grading_lut_named_in_a_request(self):
        from modules import processing_grading
        for folder in (self.uploads / 'hash', self.allowed, self.outside):
            path = folder / 'film.cube'
            path.write_text('LUT_3D_SIZE 2', encoding='utf8')
            with self.subTest(folder=folder.name), patch.object(processing_grading, '_ensure_pillow_lut') as pillow_lut:
                processing_grading._apply_lut(Image.new('RGB', (4, 4)), str(path), 1.0) # pylint: disable=protected-access
                self.assertEqual(pillow_lut.return_value.load_cube_file.called, folder != self.outside)


if __name__ == '__main__':
    unittest.main()
