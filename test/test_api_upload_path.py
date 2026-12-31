import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from modules import shared
from modules.api import upload


class TestAPIUploadPath(unittest.IsolatedAsyncioTestCase):
    payload = b'upload test'
    filename = 'upload.bin'

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory(suffix='-upload')
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name).resolve()
        self.working_dir = root / 'working'
        self.data_dir = root / 'data'
        self.working_dir.mkdir()
        self.data_dir.mkdir()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.working_dir)

        demo = SimpleNamespace(allowed_paths=[str(self.working_dir), str(self.data_dir)])
        for patcher in (
            patch.multiple(upload.paths, script_path=str(self.working_dir), data_path=str(self.data_dir)),
            patch.object(shared, 'demo', demo),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

        app = FastAPI()
        upload.register_api(app)
        self.transport = httpx.ASGITransport(app=app)

    async def put_file(self, path, **headers):
        async with httpx.AsyncClient(transport=self.transport, base_url='http://test') as client:
            return await client.put('/sdapi/v1/upload', headers={'filename': self.filename, 'path': str(path), **headers}, content=self.payload)

    async def test_upload_to_data_only_directory(self):
        folder = self.data_dir / 'uploads'
        folder.mkdir()
        response = await self.put_file(folder.name)
        self.assertEqual(response.status_code, 200, response.text)
        target = folder / self.filename
        self.assertEqual(response.json()['output'], str(target))
        self.assertEqual(target.read_bytes(), self.payload)

    async def test_rejects_working_directory_only(self):
        folder = self.working_dir / 'uploads'
        folder.mkdir()
        response = await self.put_file(folder.name)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['detail'], 'Invalid path')

    async def test_rejects_rewritten_upload_directory(self):
        (self.data_dir / 'uploads').mkdir()
        response = await self.put_file('uploads_')
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['detail'], 'Invalid path')
        self.assertFalse((self.data_dir / 'uploads' / self.filename).exists())

    async def test_rejects_rewritten_data_directory(self):
        data_dir = self.data_dir / 'my  data'
        for root in (data_dir, self.data_dir / 'my data'):
            (root / 'uploads').mkdir(parents=True)
        with patch.object(upload.paths, 'data_path', str(data_dir)):
            response = await self.put_file('uploads')
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['detail'], 'Invalid path')
        self.assertFalse((self.data_dir / 'my data' / 'uploads' / self.filename).exists())

    async def test_upload_through_a_link_only_to_an_allowed_folder(self):
        outside, inside, registered = self.data_dir.parent / 'outside', self.data_dir / 'inside', self.data_dir.parent / 'registered'
        for name, folder in (('to-outside', outside), ('to-inside', inside), ('to-registered', registered)):
            folder.mkdir()
            (self.data_dir / name).symlink_to(folder, target_is_directory=True)
        shared.demo.allowed_paths.append(str(self.data_dir / 'to-registered')) # a link that is an allowed folder itself, such as a linked models folder
        for path, folder, code in (('to-outside', outside, 403), ('to-inside', inside, 200), ('to-registered', registered, 200)):
            with self.subTest(path=path):
                response = await self.put_file(path)
                self.assertEqual(response.status_code, code, response.text)
                self.assertEqual((folder / self.filename).exists(), code == 200)

    async def test_rejects_overwriting_a_linked_file_outside(self):
        outside = self.data_dir.parent / 'outside.bin'
        outside.write_bytes(b'original')
        (self.data_dir / 'uploads').mkdir()
        (self.data_dir / 'uploads' / self.filename).symlink_to(outside)
        response = await self.put_file('uploads', overwrite='true')
        self.assertEqual(response.status_code, 403, response.text)
        self.assertEqual(outside.read_bytes(), b'original')

    async def test_rejects_absolute_path(self):
        folder = self.data_dir / 'uploads'
        folder.mkdir()
        response = await self.put_file(folder)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['detail'], 'Invalid path')

    async def test_rejects_protected_folder(self):
        folder = self.data_dir / 'scripts'
        folder.mkdir()
        (self.working_dir / folder.name).mkdir()
        response = await self.put_file(folder.name)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['detail'], 'Uploads to executable folders are not allowed')

    async def test_app_folders_are_protected_in_the_install_folder_only(self):
        app_dir = self.data_dir / 'app' # a data folder above the install folder reaches it by name
        for folder in (app_dir / 'ui', app_dir / 'outputs', self.data_dir / 'ui', self.data_dir / 'test'):
            folder.mkdir(parents=True)
        with patch.object(upload.paths, 'script_path', str(app_dir)):
            for path, code in (('app', 400), ('app/ui', 400), ('app/outputs', 200), ('ui', 200), ('test', 200)):
                with self.subTest(path=path):
                    response = await self.put_file(path)
                    self.assertEqual(response.status_code, code, response.text)
                    self.assertEqual((self.data_dir / path / self.filename).exists(), code == 200)


if __name__ == '__main__':
    unittest.main()
