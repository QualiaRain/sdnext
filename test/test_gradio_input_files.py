import base64
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gradio as gr
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from modules import generation_parameters_copypaste, gr_hijack, postprocessing, processing, shared, ui_common, ui_control_helpers, ui_postprocessing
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
        files, _info, _html = ui_common.delete_files('', [], [str(outside), f'http://127.0.0.1/file={upload}', str(self.secrets)], -1)
        self.assertEqual(files, [str(upload)])

    def test_delete_keeps_names_that_hold_the_text_of_a_link(self):
        folder = self.uploads / 'file=hash'
        folder.mkdir()
        names = [str(folder / 'image.png'), str(self.uploads / 'hash' / 'a file=b.png')]
        for name in names:
            Path(name).write_bytes(b'image')
        files, _info, _html = ui_common.delete_files('', [], [*names, f'http://127.0.0.1/file={names[0]}'], -1)
        self.assertEqual(files, [*names, names[0]])

    def test_delete_of_the_next_image_removes_its_file(self):
        # the gallery gets the other images back after a delete: shown from a copy, the next delete removed the copy only
        saved = [self.outside / f'{name}.png' for name in ('first', 'second', 'third')]
        for path in saved:
            Image.new('RGB', (8, 8)).save(path)
        shared.demo.temp_file_sets = [{str(path) for path in saved}] # as after a generation
        shown = [str(path) for path in saved]
        for path in saved[:2]:
            files, _info, html = ui_common.delete_files('', [{'name': name} for name in shown], shown, 0)
            shown = [item['name'] for item in gr.Gallery(render=False).postprocess(files)]
            self.assertIn(str(path), html)
            self.assertFalse(path.exists())
        self.assertEqual(shown, [str(saved[2])])
        self.assertTrue(saved[2].exists())

    def shown_seeds(self, generation_info, names, index):
        """The seeds of the info below the gallery and of the reuse seed button for the image at a position"""
        gallery, click = [{'name': name} for name in names], Mock()
        ui_common.reuse_seed(None, SimpleNamespace(click=click))
        _html_info, text = ui_common.update_generation_info(generation_info, '', index, gallery)
        return int(re.search(r'Seed: (\d+)', text)[1]), click.call_args.kwargs['fn'](index, generation_info, gallery)

    def generated(self, count, grid):
        """Images as a generation returns them: their names, the seed each records and the generation info of the page"""
        seeds = [*([100] if grid else []), *range(100, 100 + count)]
        names, texts = [str(self.outside / f'{i}.png') for i in range(len(seeds))], [f'a cat\nSteps: 4, Seed: {seed}, App: SD.Next' for seed in seeds]
        for name, text in zip(names, texts, strict=True):
            metadata = PngInfo()
            metadata.add_text('parameters', text)
            Image.new('RGB', (8, 8)).save(name, pnginfo=metadata)
        shared.demo.temp_file_sets = [set(names)]
        info = {'seed': 100, 'all_seeds': seeds[grid:], 'all_prompts': [f'cat {seed}' for seed in seeds[grid:]], 'all_negative_prompts': [''] * count, 'infotexts': texts, 'index_of_first_image': grid}
        return names, dict(zip(names, seeds, strict=True)), json.dumps(info)

    def test_info_and_seed_follow_the_image_after_a_delete(self):
        other = SimpleNamespace(infotexts=['a dog\nSteps: 4, Seed: 7, App: SD.Next'] * 5, seed=7, all_seeds=[7] * 5, index_of_first_image=0) # of another gallery
        for page_info in (True, False): # the control tab holds no generation info: the text is read from the file
            for grid in (0, 1):
                with self.subTest(page_info=page_info, grid=grid), patch.object(processing, 'processed', other):
                    names, seeds, info = self.generated(5, grid)
                    info = info if page_info else ''
                    for index in (grid + 1, grid + 1, grid + 2, grid): # middle, again, last, first
                        files, info, _html = ui_common.delete_files(info, [{'name': name} for name in names], names, index)
                        self.assertEqual(len(files), len(names) - 1)
                        names = [name for i, name in enumerate(names) if i != index]
                        for i, name in enumerate(names):
                            self.assertEqual(self.shown_seeds(info, names, i), (seeds[name], seeds[name]))
                    self.assertEqual(self.shown_seeds(info, names, -1), (seeds[names[0]],) * 2) # one image has no thumbnail to select
                    if page_info: # the save button names the files by these lists
                        data = json.loads(info)
                        self.assertEqual((data['all_seeds'], data['all_prompts']), ([seeds[names[-1]]], [f'cat {seeds[names[-1]]}']))
                    _files, info, _html = ui_common.delete_files(info, [{'name': name} for name in names], names, -1)
                    self.assertEqual(ui_common.update_generation_info(info, 'text', -1, []), ('', ''))

    def test_info_after_a_run_is_of_the_selected_image(self):
        # a new run fills the gallery and keeps the selected position, its result text holds the info of the first image
        names, seeds, info = self.generated(3, 1)
        gallery, first = [{'name': name} for name in names], ui_common.infotext_to_html(json.loads(info)['infotexts'][0])
        for page_info in (info, ''): # the control tab holds no generation info: the text is read from the file
            for message in ('', '<p>Ready | Frames 3</p>'):
                for index in range(-1, 4):
                    with self.subTest(page_info=bool(page_info), message=message, index=index):
                        html = ui_common.update_result_info(message + first, page_info, gallery, index)
                        self.assertEqual(html.partition('<p><b>')[0], message)
                        self.assertEqual(re.findall(r'Seed: (\d+)', html), [str(seeds[names[max(index, 0)]])])
        for shown in (None, []): # a failed run
            self.assertEqual(ui_common.update_result_info('<p>Error: failed</p>', '', shown, 2), '<p>Error: failed</p>')

    def test_process_tab_holds_the_text_of_the_selected_result(self):
        # its send buttons use the text: it was the one of the last image of a batch
        results = [Image.new('RGB', (8, 8)) for _ in range(3)]
        for i, image in enumerate(results):
            image.info['postprocessing'] = f'a cat\nSteps: 4, Seed: {100 + i}, App: SD.Next, Size: 16x16, Upscale: 2'
        with patch.object(postprocessing, 'run_postprocessing', return_value=(results, None, results[-1].info['postprocessing'], {})):
            _image, _video, text, html, images_info, _log = ui_postprocessing.submit_process('task(test)', 1, None, [], '', '', None, True, True)
        self.assertEqual((text, html), (results[0].info['postprocessing'], ui_common.infotext_to_html(text)))
        names = [str(self.outside / f'{i}.png') for i in range(3)]
        for name, image in zip(names, results, strict=True):
            image.save(name) # without metadata: the page holds the texts
        shared.demo.temp_file_sets = [set(names)]

        def shown(index):
            text, html = ui_common.update_shown_text(images_info, 'text of the input', index, [{'name': name} for name in names])
            self.assertEqual(html, ui_common.infotext_to_html(text))
            return int(re.search(r'Seed: (\d+)', text)[1])

        self.assertEqual([shown(i) for i in (-1, 0, 1, 2)], [100, 100, 101, 102])
        _files, images_info, _html = ui_common.delete_files(images_info, [{'name': name} for name in names], names, 1)
        names.pop(1)
        self.assertEqual([shown(i) for i in range(2)], [100, 102])
        for info, gallery in (('', []), ('', [{'name': names[0]}])): # a video, a failed run
            self.assertEqual(ui_common.update_shown_text(info, 'text', 0, gallery, 'text of the input'), ('text', gr.update()))

    def test_process_tab_holds_the_text_of_the_image_it_sends(self):
        # without results the send buttons use the input image: they sent it with the text of a deleted result, or with the message of a failed run
        texts = {name: f'{name}\nSteps: 4, Seed: {i}, App: SD.Next' for i, name in enumerate(('input', 'result'))}
        image = Image.new('RGB', (8, 8))
        image.info['parameters'] = texts['input']
        scripts = patch.object(ui_postprocessing.scripts_manager, 'scripts_postproc', SimpleNamespace(image_changed=lambda: None))
        scripts.start()
        self.addCleanup(scripts.stop)
        _html, _exif, text, source_info = ui_postprocessing.submit_info(image, '', 0, None)
        self.assertEqual((text, source_info), (texts['input'], texts['input']))

        def run(results, info, tab_index=0, video=None, params=None):
            for result in results:
                result.info['postprocessing'] = info
            with patch.object(postprocessing, 'run_postprocessing', return_value=(results, video, info, params or {})):
                _image, _video, text, html, images_info, _log = ui_postprocessing.submit_process('task(test)', tab_index, None, [], '', '', None, True, True)
            gallery = [{'name': str(self.outside / f'{i}.png')} for i in range(len(results))]
            return *ui_common.update_shown_text(images_info, text, 0, gallery, source_info), html, images_info, gallery

        text, _update, html, images_info, _gallery = run([], 'the upscaler failed')
        self.assertEqual((text, images_info), (texts['input'], ''))
        self.assertIn('the upscaler failed', html)
        for text, _update, html, images_info, _gallery in (run([], 'tensor a (64) must match', 3), run([], 'frames: 16', 3, 'video.mp4', {'frames': 16})): # a failed video run and one that was done
            self.assertEqual((text, images_info), (texts['input'], ''))
            self.assertRegex(html, 'must match|16')
        text, _update, html, images_info, _gallery = run([], texts['result'], 2, params={'Seed': 1}) # a folder whose results are not shown: the page shows the text of the last one
        self.assertEqual((text, images_info), (texts['result'], ''))
        self.assertIn('result', html)

        text, _update, _html, images_info, gallery = run([Image.new('RGB', (8, 8))], texts['result'])
        self.assertEqual(text, texts['result'])
        self.assertEqual(ui_postprocessing.submit_info(None, images_info, 0, gallery)[2:], (texts['result'], '')) # the input image is removed: the result is sent
        self.assertEqual(ui_postprocessing.submit_info(None, '', 0, None), ('', '', '', ''))
        self.assertEqual(ui_postprocessing.submit_video(None, images_info, 0, gallery, source_info)[1:], ('', texts['result'])) # an input video is removed
        self.assertEqual(ui_postprocessing.submit_video(None, '', 0, [], source_info)[1:], ('', texts['input']))
        self.assertEqual(ui_postprocessing.submit_video(None, '', 0, [], ''), ('', '', ''))

        gallery[0]['name'] = str(self.outside / 'result.png')
        image.save(gallery[0]['name'])
        shared.demo.temp_file_sets = [{gallery[0]['name']}]
        _files, images_info, _html = ui_common.delete_files(images_info, gallery, [gallery[0]['name']], 0)
        self.assertEqual(ui_common.update_shown_text(images_info, texts['result'], 0, [], source_info), (texts['input'], ui_common.infotext_to_html(texts['input'])))
        self.assertEqual(ui_common.update_shown_text(images_info, texts['result'], 0, [], ''), ('', ''))

    def test_image_without_a_text_is_sent_without_one(self):
        # the text of the last generation went to the other tab with an image of anywhere, in place of the prompt typed there
        from modules import generation_parameters_copypaste as copypaste, paths  # pylint: disable=import-outside-toplevel
        params = self.outside / 'params.txt'
        params.write_text('of the last generation\nSteps: 30, Seed: 777, App: SD.Next', encoding='utf8')
        fields = [(SimpleNamespace(value='', elem_id='txt2img_prompt'), 'Prompt'), (SimpleNamespace(value=1, elem_id='txt2img_seed'), 'Seed')]
        for last_params, text, expected in (
            (True, '', ['of the last generation', 777]),
            (False, '', [None, None]),
            (False, None, [None, None]),
            (False, 'of the image\nSteps: 4, Seed: 5, App: SD.Next', ['of the image', 5]),
        ):
            with self.subTest(last_params=last_params, text=text), patch.object(paths, 'params_path', str(params)):
                clicks = []
                copypaste.connect_paste(SimpleNamespace(click=lambda fn=None, clicks=clicks, **kwargs: clicks.append(fn)), list(fields), None, None, 'txt2img', last_params=last_params)
                self.assertEqual([update.get('value') for update in clicks[0]('first', text)], expected)

    def test_sent_image_is_the_result_or_the_input(self):
        # the page picks one of the two: after a batch the process tab had no input image, and sent none
        name = str(self.outside / 'result.png')
        Image.new('RGB', (16, 16)).save(name)
        shared.demo.temp_file_sets = [{name}]
        result, image = {'name': name, 'data': None, 'is_file': True}, Image.new('RGB', (8, 8))
        for args, size in (((result,), (16, 16)), ((result, None, '{}', 'text'), (16, 16)), ((None, image, '', 'text'), (8, 8)), ((image,), (8, 8))):
            self.assertEqual(generation_parameters_copypaste.send_image(*args).size, size)
        for args in ((None,), (None, None, '', '')): # nothing to send: it removed the image of the other tab
            self.assertEqual(generation_parameters_copypaste.send_image(*args), gr.update())

    def test_no_text_of_other_results_is_shown(self):
        names, _seeds, _info = self.generated(2, 0)
        for name in names:
            Image.new('RGB', (8, 8)).save(name) # saved without metadata
        other = SimpleNamespace(infotexts=['a dog\nSteps: 4, Seed: 7, App: SD.Next'] * 3, seed=7, all_seeds=[7] * 3, index_of_first_image=0)
        with patch.object(processing, 'processed', other):
            self.assertEqual(ui_common.update_generation_info('', '', 0, [{'name': name} for name in names]), ('', ''))

    def test_delete_keeps_the_files_of_the_other_galleries(self):
        # the page of the gallery tab also names the images of the other galleries: shown from their files, the next delete there removed them all
        opened, other = self.outside / 'opened.png', self.outside / 'other.png'
        for path in (opened, other):
            Image.new('RGB', (8, 8)).save(path)
        gallery = gr.Gallery(render=False)
        shared.demo.temp_file_sets = [{str(opened), str(other)}, gallery.temp_files] # as after a generation, and the copies of the gallery
        files, _info, html = ui_common.delete_files('', [{'name': str(opened)}], [str(other), str(opened)], -1)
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

    def test_image_named_in_the_gallery_of_a_face_script(self):
        from modules import face
        from scripts import pulid_ext
        uploaded, allowed, outside, hidden = self.uploads / 'hash' / 'face.png', self.allowed / 'face.png', self.outside / 'face.png', self.secrets
        for path in (uploaded, allowed, outside):
            Image.new('RGB', (8, 8), 'red').save(path)
        hidden.write_bytes(allowed.read_bytes()) # an image in the place of the secrets file, so that only its name can refuse it

        def run_pulid(gallery): # stops at the type of the model, which is checked when the images are open
            pulid_ext.PulIDScript().run(SimpleNamespace(), gallery)

        def run_face(gallery): # runs as an ordinary generation with the images open, and fails instead of making an image without the face
            with patch.object(type(shared), 'sd_model_type', 'sdxl'), patch.object(face.processing, 'process_images', side_effect=RuntimeError('images open')), self.assertRaises((RuntimeError, PermissionError)) as ctx:
                face.FaceScript().run(SimpleNamespace(), 'test', gallery, *[None] * 15)
            face.log.error(str(ctx.exception))

        for module, run, opened in ((pulid_ext, run_pulid, 'PuLID: class'), (face, run_face, 'images open')):
            for path, ok in ((uploaded, True), (allowed, True), (outside, False), (hidden, False), (self.uploads / '..' / 'outside' / 'face.png', False)):
                with self.subTest(script=module.__name__, path=path), patch.object(module.log, 'error') as error:
                    run([{'name': str(path), 'data': None, 'is_file': True}])
                    self.assertEqual(len(error.call_args_list), 1)
                    self.assertIn(opened if ok else 'file not allowed', error.call_args.args[0])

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
