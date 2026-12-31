import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from modules import shared
from modules.api import gallery


class FakeApi:
    """Minimal stand-in for modules.api.api.Api; gallery.register_api only needs app, credentials and add_api_route."""

    def __init__(self, app):
        self.app = app
        self.credentials = {}

    def add_api_route(self, path, fn, **kwargs):
        self.app.add_api_route(path, fn, **kwargs)


class TestAPIGalleryWS(unittest.TestCase):
    ws_path = '/sdapi/v1/browser/files'

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory(suffix='-gallery')
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name).resolve()
        self.working_dir = root / 'working'
        self.data_dir = root / 'data'
        self.private_dir = root / 'private'
        for folder in (self.working_dir, self.data_dir, self.private_dir):
            folder.mkdir()
        gallery_dir = self.working_dir / 'gallery'
        gallery_dir.mkdir()
        (gallery_dir / 'image.png').write_bytes(b'x')
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.working_dir)

        demo = SimpleNamespace(allowed_paths=[str(self.working_dir)])
        opts = SimpleNamespace(
            outdir_samples=str(self.data_dir),
            outdir_grids=str(self.data_dir),
            outdir_txt2img_samples='outputs/text',
            outdir_img2img_samples='outputs/img2img-image',
            outdir_control_samples='outputs/control',
            outdir_extras_samples='outputs/extras',
            outdir_save='outputs/saved',
            outdir_video='outputs/video',
            outdir_init_images='outputs/init-images',
            outdir_txt2img_grids='outputs/grids',
            outdir_img2img_grids='outputs/grids',
            outdir_control_grids='outputs/grids',
            browser_folders='',
        )
        cmd_opts = SimpleNamespace(cors_origins=None, cors_regex=None, auth_file=None)
        for patcher in (
            patch.object(shared, 'demo', demo),
            patch.object(shared, 'opts', opts),
            patch.object(shared, 'cmd_opts', cmd_opts),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

        app = FastAPI()
        gallery.register_api(FakeApi(app))
        self.client = TestClient(app)
        self.gallery_dir = str(gallery_dir)

    def collect(self, ws):
        messages = []
        while True:
            message = ws.receive_text()
            if message == '#END#':
                break
            messages.append(message)
        return messages

    def assertListsGallery(self, messages):
        self.assertTrue(any('##F##image.png' in message for message in messages), messages)

    def test_ws_lists_allowed_folder(self):
        with self.client.websocket_connect(self.ws_path, headers={'origin': 'http://testserver'}) as ws:
            ws.send_text(self.gallery_dir)
            messages = self.collect(ws)
        self.assertListsGallery(messages)

    def test_ws_allows_missing_origin(self):
        # non-browser clients do not send an Origin header; no cross-site context applies
        with self.client.websocket_connect(self.ws_path, headers={}) as ws:
            ws.send_text(self.gallery_dir)
            messages = self.collect(ws)
        self.assertListsGallery(messages)

    def test_ws_allows_configured_cors_origin(self):
        with patch.object(shared.cmd_opts, 'cors_origins', 'https://allowed.example'):
            with self.client.websocket_connect(self.ws_path, headers={'origin': 'https://allowed.example'}) as ws:
                ws.send_text(self.gallery_dir)
                messages = self.collect(ws)
        self.assertListsGallery(messages)

    def test_ws_rejects_cross_origin(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect(self.ws_path, headers={'origin': 'https://evil.example'}):
                pass

    def test_ws_rejects_folder_outside_allowed(self):
        with self.client.websocket_connect(self.ws_path, headers={'origin': 'http://testserver'}) as ws:
            ws.send_text(str(self.private_dir))
            with self.assertRaises(WebSocketDisconnect):
                ws.receive_text()

    def list_folder(self, name):
        with self.client.websocket_connect(self.ws_path, headers={'origin': 'http://testserver'}) as ws:
            ws.send_text(name)
            return self.collect(ws)

    def link(self, name, target):
        try:
            (self.working_dir / name).symlink_to(target, target_is_directory=True)
        except OSError as e:
            self.skipTest(f'links not available: {e}')

    def test_ws_lists_link_by_the_name_sent(self):
        # the page finds the thumbnails it caches by the folder name it sent
        self.link('linked', self.gallery_dir)
        self.assertEqual(self.list_folder('linked'), ['linked##F##image.png'])

    def test_http_lists_the_folder_as_the_ws_does(self):
        # the page falls back to http and caches the thumbnails by the same folder name
        self.link('linked too', self.gallery_dir)
        for name in ('gallery', 'linked too', self.gallery_dir):
            with self.subTest(name=name.replace(str(self.working_dir), '')):
                self.assertEqual(self.client.get(self.ws_path, params={'folder': name}).json(), self.list_folder(name))
        self.assertEqual(self.client.get(self.ws_path, params={'folder': 'gallery'}).json(), ['gallery##F##image.png'])
        self.assertEqual(self.client.get(self.ws_path, params={'folder': str(self.private_dir)}).json(), [])

    def test_ws_lists_the_folder_with_a_percent_name(self):
        # the page sends plain names; an encoded one is still decoded when no folder has it
        for name in ('a b', 'a%20b'):
            (self.working_dir / name).mkdir()
            (self.working_dir / name / f'{name}.png').write_bytes(b'x')
        self.assertEqual(self.list_folder('a b'), ['a%20b##F##a%20b.png'])
        self.assertEqual(self.list_folder(str(self.working_dir / 'a%20b'))[0].split('##F##')[1], 'a%2520b.png')
        self.assertEqual(self.list_folder('%61 b'), ['a%20b##F##a%20b.png'])
        self.link('50%25', self.gallery_dir)
        self.assertEqual(self.list_folder('50%25'), ['50%2525##F##image.png'])

    def test_ws_link_name_lists_only_the_checked_folder(self):
        # 'link/../../private' leads to working/a/private, but as text it names the private folder outside
        deep = self.working_dir / 'a' / 'b' / 'c'
        inside = self.working_dir / 'a' / 'private'
        deep.mkdir(parents=True)
        inside.mkdir()
        (inside / 'inside.png').write_bytes(b'x')
        (self.private_dir / 'outside.png').write_bytes(b'x')
        self.link('link', deep)
        for name in (f'{self.working_dir}/link/../../private', 'link/../../private'):
            with self.subTest(name=name.replace(str(self.working_dir), '')):
                self.assertEqual([message.split('##F##')[1] for message in self.list_folder(name)], ['inside.png'])

    def test_ws_tilde_name_does_not_list_home(self):
        tilde = self.working_dir / '~'
        tilde.mkdir()
        (tilde / 'tilde.png').write_bytes(b'x')
        (self.private_dir / 'home.png').write_bytes(b'x')
        with patch.dict(os.environ, HOME=str(self.private_dir), USERPROFILE=str(self.private_dir)):
            messages = self.list_folder('~')
        self.assertEqual([message.split('##F##')[1] for message in messages], ['tilde.png'])


if __name__ == '__main__':
    unittest.main()
