"""Offline tests for the details panel of the networks tabs: what it shows of an item and what its buttons change. No running server required."""

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('SD_INSTALL_QUIET', '1')

import installer  # pylint: disable=wrong-import-position
from modules import cmd_args  # pylint: disable=wrong-import-position

cmd_args.parse_args()
installer.add_args(cmd_args.parser)
cmd_args.parsed, _ = cmd_args.parser.parse_known_args([])

from modules import shared, styles  # pylint: disable=wrong-import-position


class TestStyleFiles(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.enterContext(patch.dict(shared.opts.data, styles_dir=self.folder))
        self.styles = styles.StyleDatabase(shared.opts)

    def write(self, name, data):
        fn = os.path.join(self.folder, name)
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        with open(fn, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        self.styles.reload()
        return fn

    def read(self, fn):
        with open(fn, encoding='utf-8') as f:
            return json.load(f)

    def test_save_keeps_the_other_styles_of_the_file(self):
        fn = self.write('sub/many.json', [{'name': name, 'prompt': name, 'own': 1} for name in ('one', 'two', 'three')])
        self.assertEqual(self.styles.save_style(os.path.join('sub', 'two'), fn, {'prompt': 'new'}), fn)
        self.assertEqual(self.read(fn), [{'name': 'one', 'prompt': 'one', 'own': 1}, {'name': 'two', 'prompt': 'new', 'own': 1}, {'name': 'three', 'prompt': 'three', 'own': 1}])

    def test_save_of_one_style(self):
        fn = self.write('one.json', {'name': 'one', 'prompt': 'one', 'preview': 'data:x'})
        self.styles.save_style('one', fn, {'prompt': 'new'})
        self.assertEqual(self.read(fn), {'name': 'one', 'prompt': 'new', 'preview': 'data:x'})

    def test_saved_new_style_is_listed(self):
        name, fn = self.styles.new_style('a red fox')
        self.styles.save_style(name, fn, {'prompt': 'a red fox'})
        self.styles.reload()
        self.assertEqual((name, self.styles.styles['a red fox'].prompt), ('a red fox', 'a red fox'))

    def test_new_style_replaces_none(self):
        self.write('one.json', {'name': 'fox', 'prompt': 'one'})
        name, fn = self.styles.new_style('fox')
        self.styles.save_style(name, fn, {'prompt': 'two'})
        with open(fn, 'w', encoding='utf-8') as f: # renamed by hand in the same file
            json.dump({'name': 'renamed', 'prompt': 'two'}, f)
        self.styles.reload()
        other, other_fn = self.styles.new_style('fox')
        self.assertEqual((name, other), ('fox 2', 'fox 3'))
        self.assertFalse(os.path.exists(other_fn))

    def test_changed_style_of_the_app_becomes_an_own_one(self):
        with open(styles.reference_styles, 'rb') as f:
            before = f.read()
        self.styles.reload()
        name, style = next((name, style) for name, style in self.styles.styles.items() if name.startswith('Reference'))
        fn = self.styles.save_style(name, style.filename, {'prompt': 'new'})
        self.assertFalse(self.styles.delete_style(name, style.filename))
        with open(styles.reference_styles, 'rb') as f:
            self.assertEqual(f.read(), before)
        saved = self.read(fn)
        self.assertEqual((os.path.dirname(fn), saved['name'], saved['prompt'], saved['preview']), (self.folder, os.path.relpath(name, 'Reference'), 'new', style.preview))

    def test_delete_keeps_the_other_styles_of_the_file(self):
        fn = self.write('many.json', [{'name': 'one', 'prompt': '1'}, {'name': 'two', 'prompt': '2'}])
        self.assertTrue(self.styles.delete_style('one', fn))
        self.assertEqual(self.read(fn), [{'name': 'two', 'prompt': '2'}])
        self.assertTrue(self.styles.delete_style('two', fn))
        self.assertFalse(os.path.exists(fn))

    def test_file_that_changed_stays_as_it_is(self):
        fn = self.write('many.json', [{'name': 'one'}, {'name': 'two'}])
        for call in (lambda: self.styles.save_style('three', fn, {'prompt': 'x'}), lambda: self.styles.delete_style('three', fn)):
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(self.read(fn), [{'name': 'one'}, {'name': 'two'}])


if __name__ == '__main__':
    unittest.main()
