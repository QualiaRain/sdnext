import ast
import os
import tempfile
import threading
import unittest
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.exceptions import HTTPException
from PIL import Image

from modules import shared
from modules import gr_tempdir, processing_grading
from modules.api import helpers
from modules.options_handler import keep_unreadable


class TestAPIValidatePath(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory(suffix='-validate-path')
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name).resolve()
        self.root = root
        self.allowed = root / 'outputs'
        self.allowed.mkdir()

        # symlinked folder registered as an allowed entry itself (gallery folder case)
        self.link_target = root / 'target'
        self.link_target.mkdir()
        (self.link_target / 'image.png').write_bytes(b'x')
        self.linked = root / 'linked'
        self.linked.symlink_to(self.link_target, target_is_directory=True)

        # symlinked child inside a real allowed parent
        self.child_target = root / 'child-target'
        self.child_target.mkdir()
        self.child_link = self.allowed / 'save'
        self.child_link.symlink_to(self.child_target, target_is_directory=True)

        # symlink pointing outside the allowed root
        self.outside = root / 'outside'
        self.outside.mkdir()
        (self.outside / 'secret.txt').write_text('s', encoding='utf-8')
        self.escape = self.allowed / 'escape'
        self.escape.symlink_to(self.outside, target_is_directory=True)

        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(root)

    def test_rejects_secrets_file_and_its_unreadable_copy(self):
        secrets = self.allowed / 'secrets.json'
        secrets.write_text('{"example": "value",', encoding='utf-8')
        keep_unreadable(str(secrets))
        self.assertTrue((self.allowed / 'secrets.json.bad').is_file())
        (self.allowed / 'config.json.bad').write_text('x', encoding='utf-8')
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])), patch.object(shared.opts, 'secretsfn', str(secrets)):
            for name in ('secrets.json', 'secrets.json.bad'):
                with self.subTest(name=name):
                    with self.assertRaises(HTTPException) as raised:
                        helpers.validate_path(f'outputs/{name}')
                    self.assertEqual(raised.exception.status_code, 403)
            self.assertEqual(helpers.validate_path('outputs/config.json.bad'), str(self.allowed / 'config.json.bad'))

    def test_accepts_allowed_folder_reached_through_symlink(self):
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=['linked'])):
            out = helpers.validate_path('linked', allowed_folder=True)
        self.assertEqual(Path(out), self.link_target)

    def test_accepts_symlinked_child_of_allowed_parent(self):
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])):
            out = helpers.validate_path('outputs/save', allowed_folder=True)
        self.assertEqual(Path(out), self.child_target)

    def test_rejects_parent_of_link_after_length_cut(self):
        # the sanitizer cuts a path over 256 characters from the end, which turns 'link/..b' into 'link/..'
        fill = 255 - len(str(self.allowed / 'escape')) - 1
        folder = self.allowed / ('d' * fill)
        folder.mkdir()
        link = folder / 'escape'
        link.symlink_to(self.outside, target_is_directory=True)
        self.assertEqual(os.path.basename(helpers.sanitize_filename(f'{link}/..b')), '..')
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=['outputs'])):
            with self.assertRaises(HTTPException) as caught:
                helpers.validate_path(f'{link}/..b', allowed_folder=True)
        self.assertEqual(caught.exception.status_code, 403)

    def test_names_no_file_can_have(self):
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])):
            for name, code in (('outputs/a\x00b', 400), ('outputs/a%00b', 400), ('outputs/a.' + 'x' * 300, 404)):
                for options in ({}, {'allowed_folder': True}):
                    with self.subTest(name=name[:12], options=options):
                        with self.assertRaises(HTTPException) as raised:
                            helpers.validate_path(name, **options)
                        self.assertEqual(raised.exception.status_code, code)

    def test_long_extension_does_not_loop_without_statvfs(self):
        fake_os = SimpleNamespace(path=os.path) # as on a system without statvfs, where the length limit is only the space the extension leaves
        with patch.object(helpers, 'os', fake_os):
            thread = threading.Thread(target=helpers.sanitize_filename, args=('outputs/image.' + 'x' * 300,), daemon=True)
            thread.start()
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive())

    def test_accepts_symlink_escape_under_allowed_root(self):
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])):
            out = helpers.validate_path('outputs/escape/secret.txt', allowed_file=True)
        self.assertEqual(Path(out), self.outside / 'secret.txt')

    def test_rejects_folder_outside_allowed(self):
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])):
            with self.assertRaises(HTTPException) as ctx:
                helpers.validate_path(str(self.link_target), allowed_folder=True)
        self.assertEqual(ctx.exception.status_code, 403)

    def test_rejects_sibling_path(self):
        # sanitize_filename drops '..' segments, so a path outside the allowed root stays outside
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])):
            with self.assertRaises(HTTPException) as ctx:
                helpers.validate_path('outside/secret.txt', allowed_file=True)
        self.assertEqual(ctx.exception.status_code, 403)

    def test_foreign_share_of_windows_is_refused_unread(self):
        """Looking for a file on a share signs in to the server that its name holds."""
        folders = (PureWindowsPath('C:\\out'), PureWindowsPath('//nas/Images/out'))
        own = ['C:\\out\\x', 'D:/x', 'x', '\\x', '', '\\\\nas\\images\\other', '//NAS/Images/x', '\\\\nas/images', 1, None]
        foreign = ['\\\\other\\images\\x', '//other/images/x', '\\\\nas\\other\\x', '/\\other/x/y', '\\\\other', '\\\\?\\UNC\\other\\images\\x', '\\??\\UNC\\other\\images\\x', '\\\\.\\pipe\\x']
        with patch.object(helpers.os, 'name', 'nt'):
            found = [name for name in [*own, *foreign] if helpers.is_foreign_share(name, folders)]
        self.assertEqual(found, foreign)
        self.assertEqual([name for name in foreign if helpers.is_foreign_share(name, folders)], []) # an ordinary name on other systems
        with patch.object(helpers, 'is_foreign_share', return_value=True), patch.object(helpers.Path, 'resolve', side_effect=AssertionError('looked up')), \
             patch.object(helpers, 'allowed_folders', return_value=()), patch.object(gr_tempdir.shared, 'demo', None), patch.object(os, 'stat', side_effect=AssertionError('looked up')):
            self.assertFalse(gr_tempdir.check_input_file('//other/images/x.cube'))
            with self.assertRaises(HTTPException) as ctx:
                helpers.validate_output_folder('//other/images')
        self.assertEqual(ctx.exception.status_code, 400)

    def test_color_table_is_checked_before_it_is_looked_up(self):
        image = Image.new('RGB', (2, 2))
        for allowed in (True, False):
            with self.subTest(allowed=allowed), patch.object(gr_tempdir, 'check_input_file', return_value=allowed), patch.object(processing_grading.os.path, 'isfile', return_value=False) as isfile, patch.object(processing_grading.log, 'error') as error:
                self.assertIs(processing_grading._apply_lut(image, 'x.cube', 1.0), image) # pylint: disable=protected-access
                self.assertEqual((isfile.called, error.called), (allowed, not allowed))

    def test_extra_attributes_write_only_below_the_output_and_allowed_folders(self):
        configured = self.root / 'configured'
        self.enterContext(patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])))
        self.enterContext(patch.dict(shared.opts.data, {'outdir_samples': str(configured), 'outdir_txt2img_samples': 'text', 'outdir_grids': '', 'outdir_txt2img_grids': str(self.root / 'grids')}))
        for folder in (str(configured / 'text' / 'cats'), str(self.root / 'grids'), 'grids/new', 'outputs/dogs', 'outputs/save/new', 'outputs/new/../dogs', '', None):
            for key in ('outpath_samples', 'outpath_grids'):
                with self.subTest(key=key, folder=folder):
                    self.assertEqual(helpers.validate_extra({key: folder}), {key: folder})
        for folder in (str(self.outside), 'outside/new', 'outputs/../outside', 'outputs/save/../new', 'outputs-other', str(self.root), 'outputs/a\0b', 1, ['outputs']):
            for key in ('outpath_samples', 'outpath_grids'):
                with self.subTest(key=key, folder=folder), self.assertRaises(HTTPException) as ctx:
                    helpers.validate_extra({key: folder})
                self.assertEqual(ctx.exception.status_code, 400)

    def test_extra_attributes_keep_the_limits_of_the_request_fields(self):
        self.assertEqual(helpers.validate_extra(None), {})
        self.assertEqual(helpers.validate_extra({'cfg_scale': 2, 'override_settings': None}), {'cfg_scale': 2, 'override_settings': {}})
        given = {'override_settings': {'outdir_init_images': str(self.outside), 'save_init_img': True}}
        self.assertEqual(helpers.validate_extra(given), {'override_settings': {'save_init_img': True}})
        self.assertIn('outdir_init_images', given['override_settings']) # the request itself is not changed
        for extra in ({'__dict__': {'outpath_samples': str(self.outside)}}, {'override_settings': 'outdir_init_images'}):
            with self.subTest(extra=extra), self.assertRaises(HTTPException) as ctx:
                helpers.validate_extra(extra)
            self.assertEqual(ctx.exception.status_code, 400)

    def test_generation_endpoints_check_the_extra_attributes(self):
        from modules.api import generate, models, video
        api = generate.APIGenerate(threading.Lock())
        requests = (
            lambda extra: api.post_text2img(models.ReqTxt2Img(extra=extra)),
            lambda extra: api.post_img2img(models.ReqImg2Img(init_images=['x'], extra=extra)),
            lambda extra: video.APIVideo(threading.Lock()).post_video(video.ReqVideo(extra=extra)),
        )
        with (
            patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])),
            patch.object(helpers, 'validate_sampler_name'),
            patch.object(video.video_run, 'resolve_model', return_value=(None, False)),
            patch.object(video.APIVideo, 'prepare_scripts', return_value=(None, [])),
        ):
            for index, request in enumerate(requests):
                with self.subTest(index=index), self.assertRaises(HTTPException) as ctx:
                    request({'outpath_samples': str(self.outside)})
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertIn('output folder not allowed', ctx.exception.detail)

    def test_created_video_stays_below_the_output_and_allowed_folders(self):
        from PIL import Image
        from scripts import postprocessing_video
        images = [Image.new('RGB', (8, 8), color) for color in ('red', 'blue')]
        options = {'video_type': 'GIF', 'duration': 1, 'loop': False, 'pad': 0, 'interpolate': 0, 'scale': 1, 'change': 0}
        self.enterContext(patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.allowed)])))
        self.enterContext(patch.dict(shared.opts.data, {'outdir_samples': '', 'outdir_video': str(self.root / 'videos')}))
        cases = (('clip', self.root / 'videos'), (str(self.allowed / 'new' / 'clip'), self.allowed / 'new'), (os.path.join('outputs', 'clip'), self.allowed), (str(self.outside / 'clip'), None), (os.path.join('outputs', '..', 'outside', 'clip'), self.allowed / 'outside'), (f'{self.outside}/../outputs/clip', None), (f'{self.outside}/clip'.replace('/', '\uff0f', 1), None))
        for filename, folder in cases:
            with self.subTest(filename=filename):
                before = set(self.root.rglob('*.gif'))
                with patch.object(postprocessing_video.video, 'threading', SimpleNamespace(Thread=lambda target, args, kwargs: SimpleNamespace(start=lambda: target(*args, **kwargs)))): # write before the check below
                    postprocessing_video.ScriptPostprocessingVideo().postprocess(images, filename, **options)
                self.assertEqual({fn.parent for fn in set(self.root.rglob('*.gif')) - before}, {folder} if folder else set())

    def test_option_adds_to_the_allowed_folders(self):
        source = Path(helpers.__file__).parents[2] / 'webui.py' # importing it starts the app
        function = next(node for node in ast.parse(source.read_text(encoding='utf-8')).body if isinstance(node, ast.FunctionDef) and node.name == 'get_paths')
        namespace = {'os': os, 'shared': shared, '__file__': str(source)}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace) # pylint: disable=exec-used
        with patch.object(shared.cmd_opts, 'data_dir', str(self.link_target)), patch.object(shared.cmd_opts, 'allowed_paths', [str(self.child_target)]), patch.dict(shared.opts.data, {'allowed_paths': f'{self.allowed}, {self.root / "missing"}'}):
            allowed = namespace['get_paths']()
        for folder in (source.parent, self.link_target, self.child_target, self.allowed):
            self.assertIn(str(folder), allowed)
        self.assertNotIn(str(self.root / 'missing'), allowed)


if __name__ == '__main__':
    unittest.main()
