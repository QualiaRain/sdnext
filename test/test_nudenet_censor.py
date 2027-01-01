#!/usr/bin/env python
"""
Parts of an image that NudeNet censors

No running server required, the model is not loaded.

- a part at the edge of the image is censored, its box reaches over the edge
- an overlay image that is not set, missing, unreadable or without transparency still censors

Usage:
    python test/test_nudenet_censor.py
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
os.environ['SD_NODEBUG'] = '1'
sys.argv = [sys.argv[0]]

import numpy as np  # pylint: disable=wrong-import-position
from PIL import Image  # pylint: disable=wrong-import-position
from scripts.nudenet import nudenet  # pylint: disable=wrong-import-position, no-name-in-module


WIDTH, HEIGHT = 96, 64
BOXES = {'middle': [30, 20, 24, 24], 'left': [-6, 20, 24, 24], 'top': [30, -6, 24, 24], 'right': [80, 20, 24, 24], 'bottom': [30, 50, 24, 24], 'all': [-5, -5, 110, 80], 'tiny': [95, 63, 2, 2]}
RED = (255, 0, 0)


class TestNudeNetCensor(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(1).integers(40, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        folder = tempfile.TemporaryDirectory(suffix='-nudenet')
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def censor(self, boxes, **kwargs):
        detector = nudenet.NudeDetector.__new__(nudenet.NudeDetector) # without the model
        detector.detect = lambda image, min_score: [{'label': 'feet', 'score': 1.0, 'box': list(box)} for box in boxes]
        return np.array(detector.censor(Image.fromarray(self.image), censor=['feet'], **kwargs).output)

    def inside(self, box):
        x, y, w, h = box
        mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        mask[max(y, 0):y + h, max(x, 0):x + w] = True
        return mask

    def test_every_method_covers_the_box_and_nothing_else(self):
        for method in ('pixelate', 'blur', 'gaussian blur', 'median blur', 'block', 'image'):
            for blocks in (3, 4, 10):
                for name, box in BOXES.items():
                    if name == 'tiny' and method != 'block': # a single pixel keeps its color
                        continue
                    with self.subTest(method=method, blocks=blocks, box=name), self.assertNoLogs('sd', 'CRITICAL'):
                        changed = (self.censor([box], method=method, blocks=blocks) != self.image).any(axis=2)
                        mask = self.inside(box)
                        self.assertGreater(changed[mask].mean(), 0.9)
                        self.assertFalse(changed[~mask].any())

    def test_box_outside_of_the_image_changes_nothing(self):
        for method in ('pixelate', 'blur', 'block', 'image'):
            for box in ([-30, 10, 20, 20], [10, -30, 20, 20], [100, 10, 20, 20], [10, 10, 0, 0]):
                with self.subTest(method=method, box=box):
                    result = self.censor([box, BOXES['middle']], method=method)
                    changed = (result != self.image).any(axis=2)
                    self.assertGreater(changed[self.inside(BOXES['middle'])].mean(), 0.9) # the next one is still censored
                    self.assertFalse(changed[~self.inside(BOXES['middle'])].any())

    def test_overlay_image(self):
        half = Image.new('RGBA', (8, 8), (*RED, 255))
        half.paste((0, 0, 0, 0), (0, 0, 8, 4))
        files = {
            'solid.png': (Image.new('RGBA', (8, 8), (*RED, 255)), RED), 'plain.png': (Image.new('RGB', (8, 8), RED), RED), 'gray.png': (Image.new('L', (8, 8), 9), (9, 9, 9)),
            'palette.png': (Image.new('RGB', (8, 8), RED).convert('P'), RED), 'b\u00fcld.png': (Image.new('RGB', (8, 8), RED), RED),
        }
        for file, (image, color) in files.items():
            with self.subTest(file=file):
                path = os.path.join(self.folder, file)
                image.save(path)
                for box in BOXES.values():
                    self.assertTrue((self.censor([box], method='image', overlay=path)[self.inside(box)] == color).all())
        half.save(os.path.join(self.folder, 'half.png'))
        result = self.censor([BOXES['middle']], method='image', overlay=os.path.join(self.folder, 'half.png'))
        self.assertTrue((result[20:30, 30:54] == self.image[20:30, 30:54]).all()) # the transparent half stays visible
        self.assertTrue((result[34:44, 30:54] == RED).all())

    def test_without_an_overlay_image_it_is_a_block(self):
        broken = os.path.join(self.folder, 'broken.png')
        with open(broken, 'w', encoding='utf8') as file:
            file.write('not an image')
        for overlay in (None, '', os.path.join(self.folder, 'missing.png'), broken, self.folder):
            with self.subTest(overlay=overlay), patch.object(nudenet, 'default_overlay', os.path.join(self.folder, 'none.png')), self.assertLogs('sd', 'ERROR') as logs:
                result = self.censor([BOXES['left'], BOXES['middle']], method='image', overlay=overlay)
                self.assertFalse(result[self.inside(BOXES['left']) | self.inside(BOXES['middle'])].any())
                self.assertEqual(len(logs.output), 1)


if __name__ == '__main__':
    unittest.main()
