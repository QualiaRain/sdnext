import base64
import io
import tempfile
import unittest
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from modules import shared
from modules.api import dlss


class TestAPIDLSS(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        dlss.register_api(SimpleNamespace(queue_lock=Lock(), add_api_route=app.add_api_route))
        self.client = self.enterContext(TestClient(app))
        self.runner = self.enterContext(patch('scripts.dlss.dlss_run.dlss_run', return_value=None))
        with io.BytesIO() as buffer:
            Image.new('RGB', (4, 4)).save(buffer, format='PNG')
            self.image = base64.b64encode(buffer.getvalue()).decode('ascii')

    def post(self, operations, **inputs):
        return self.client.post('/sdapi/v1/dlss', json={'dlss_enabled': operations, **inputs})

    def test_invalid_selection_returns_422(self):
        choices = 'NeuralRender, SuperRes, FrameGen'
        for operations, detail in (
            (['Unrecognized'], choices), ([' s '], choices), (', ,', choices),
            ('FrameGen', 'at least two frames'), (['Super Frame', 'Unrecognized'], 'at least two frames'),
        ):
            with self.subTest(operations=operations):
                response = self.post(operations, image=self.image)
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIn(detail, response.json()['detail'])
        self.runner.assert_not_called()

    def test_supported_selection_reaches_the_runner(self):
        self.runner.side_effect = lambda _p, pp, **_kwargs: pp
        for operations in (['sUpErReS'], ' N , s ', ['SuperRes', 'FrameGen'], ['Neural Frame'], ['Unrecognized', 'vsr']):
            with self.subTest(operations=operations):
                response = self.post(operations, image=self.image)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(self.runner.call_args.kwargs['dlss_enabled'], operations)

    def test_video_must_be_a_file_in_the_allowed_folders(self):
        self.runner.side_effect = lambda _p, pp, **_kwargs: pp
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for name in ('allowed/clip.mp4', 'allowed/auth.txt', 'outside/clip.mp4'): # the stub only needs an existing path
            (root / name).parent.mkdir(exist_ok=True)
            (root / name).write_bytes(b'')
        self.enterContext(patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(root / 'allowed')])))
        self.enterContext(patch.object(shared.cmd_opts, 'auth_file', str(root / 'allowed' / 'auth.txt')))
        for name, code in (('allowed/clip.mp4', 200), ('allowed/missing.mp4', 404), ('allowed/auth.txt', 403), ('outside/clip.mp4', 403), ('outside/missing.mp4', 403)):
            with self.subTest(name=name):
                self.runner.reset_mock()
                response = self.post(' fg ', video=str(root / name))
                self.assertEqual(response.status_code, code, response.text)
                self.assertEqual(self.runner.called, code == 200)


if __name__ == '__main__':
    unittest.main()
