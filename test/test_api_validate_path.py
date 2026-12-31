import ast
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.exceptions import HTTPException

from modules import shared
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
