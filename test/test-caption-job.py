#!/usr/bin/env python
"""
Offline tests for the job of a VLM caption: it ends with the call, also when the image cannot be read.

An open job reads as running to the page and to api clients until the next one begins.

No running server required, and no model is loaded.

Usage:
    python test/test-caption-job.py
"""

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.chdir(Path(__file__).resolve().parent.parent)

import numpy as np
from PIL import Image

from modules import shared
from modules.caption import vqa


def open_jobs():
    ended = {entry['id'] for entry in shared.state.state_history if entry['op'] == 'end'}
    return [entry['job'] for entry in shared.state.state_history if entry['op'] == 'begin' and entry['id'] not in ended]


class CaptionJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='sdnext-caption-job-')
        cls.addClassCleanup(cls.temp.cleanup)
        cls.model = next(name for name, repo in vqa.vlm_models.items() if 'florence' in repo.lower())
        data = io.BytesIO()
        Image.fromarray(np.random.default_rng(1).integers(0, 256, (128, 128, 4), dtype=np.uint8)).save(data, 'PNG') # with alpha: it is read when it is converted
        cls.cut = os.path.join(cls.temp.name, 'cut.png')
        with open(cls.cut, 'wb') as file:
            file.write(data.getvalue()[:2000])

    def setUp(self):
        self.vqa = vqa.VQA()
        shared.state.state_history.clear()
        for patcher in (patch.object(vqa, 'offload_aux'), patch.object(self.vqa, '_florence', side_effect=AssertionError('the model is not to be used'))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def check(self):
        self.assertEqual(open_jobs(), [])
        self.assertEqual([entry['op'] for entry in shared.state.state_history], ['begin', 'end'])
        self.assertEqual(shared.state.job_count, 0)
        self.assertIsNone(self.vqa.generation_overrides)

    def caption(self, **kwargs):
        return self.vqa.caption(question='<CAPTION>', generation_kwargs={'max_tokens': 5}, **{'model_name': self.model, **kwargs})

    def test_image_that_cannot_be_read(self):
        for name, image in (('cut off', Image.open(self.cut)), ('entry cut off', {'name': self.cut}), ('entry missing', {'name': f'{self.cut}.none'}), ('path missing', f'{self.cut}.none')):
            with self.subTest(image=name):
                shared.state.state_history.clear()
                with self.assertRaises(OSError):
                    self.caption(image=image)
                self.check()

    def test_request_that_is_refused(self):
        image = Image.new('RGB', (8, 8))
        for name, kwargs in (('no image', {'image': None}), ('empty list', {'image': []}), ('unknown model', {'image': image, 'model_name': 'other/repo'})):
            with self.subTest(request=name):
                shared.state.state_history.clear()
                self.assertTrue(self.caption(**kwargs).startswith('Error:'))
                self.check()

    def test_prompt_that_is_missing(self):
        for question in ('Use Prompt', *(name for name, value in vqa.vlm_prompt_mapping.items() if value in ('POINT_MODE', 'DETECT_MODE'))):
            with self.subTest(question=question):
                shared.state.state_history.clear()
                answer = self.vqa.caption(question=question, prompt=' ', image=Image.new('RGB', (8, 8)), model_name=self.model, generation_kwargs={'max_tokens': 5})
                self.assertTrue(answer.startswith('Error:'))
                self.check()

    def test_model_answers(self):
        seen = []

        def florence(*_args):
            seen.append(dict(self.vqa.generation_overrides))
            return 'a cat'

        with patch.object(self.vqa, '_florence', florence):
            self.assertEqual(self.caption(image=Image.new('RGB', (8, 8))), 'a cat')
        self.assertEqual(seen, [{'max_tokens': 5}])
        self.check()

    def test_model_fails(self):
        with patch.object(self.vqa, '_florence', side_effect=RuntimeError('no memory')):
            self.assertEqual(self.caption(image=Image.new('RGB', (8, 8))), 'Error: RuntimeError: no memory')
        self.check()

    def test_offload_fails(self):
        self.vqa.model = object()
        with patch.object(self.vqa, '_florence', return_value='a cat'), patch.object(vqa, 'offload_aux', side_effect=RuntimeError('no device')):
            with self.assertRaisesRegex(RuntimeError, 'no device'):
                self.caption(image=Image.new('RGB', (8, 8)))
        self.check()


if __name__ == '__main__':
    unittest.main()
