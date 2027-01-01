#!/usr/bin/env python
"""
Text of files and sites in the tables of the settings, extensions, CivitAI and autocomplete pages

No running server required.

- names, descriptions, tags and prompts with markup are shown as they are and never become part of the page

Usage:
    python test/test_table_text.py
"""

import os
import sys
import unittest
from html.parser import HTMLParser
from types import SimpleNamespace
from unittest.mock import patch


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
os.environ['SD_NODEBUG'] = '1'
sys.argv = [sys.argv[0]]

from modules import shared  # initializes what the others need  # pylint: disable=wrong-import-position,unused-import
from modules import ui_extensions, ui_loadsave  # pylint: disable=wrong-import-position
from modules.civitai import metadata_civitai  # pylint: disable=wrong-import-position
from scripts import autocomplete  # pylint: disable=wrong-import-position


def markup(name):
    return f'''<img src=x onerror="{name}">' onclick='{name}' " onmouseover="{name}" <b>{name}</b>'''


class Page(HTMLParser):
    """names of the tags and attributes that a browser makes of a text, and the text it shows"""
    def __init__(self, text):
        super().__init__()
        self.found, self.attributes, self.shown = set(), [], ''
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.found.update([tag, *[name for name, _value in attrs]])
        self.attributes += [value for _name, value in attrs]

    def handle_data(self, data):
        self.shown += data


class TestTableText(unittest.TestCase):
    def check(self, text, names, attributes=()):
        page = Page(text)
        self.assertFalse(page.found & {'img', 'onerror', 'onmouseover', 'b', 'src'}, page.found)
        self.assertEqual([name for name in names if markup(name) not in page.shown], [])
        self.assertEqual([name for name in attributes if markup(name) not in page.attributes], [])
        return page

    def test_changed_defaults(self):
        page = ui_loadsave.UiLoadsave('unused.json')
        with patch.object(page, 'iter_changes', lambda values: [(markup('name'), None, markup('new'), markup('default')), ('two', ['a', 1], True, 0.5)]):
            shown = self.check(page.ui_view(), ['name', 'new', 'default']).shown
        for value in ('None', "['a', 1]", 'True', '0.5'):
            self.assertIn(value, shown)

    def test_extensions(self):
        entry = {'name': markup('name'), 'description': markup('description'), 'tags': [markup('tag')], 'url': f'https://github.com/{markup("author").replace("/", "")}/name', 'updated': '2026-01-01T00:00:00Z', 'created': '2026-01-01T00:00:00Z'}
        with patch.object(ui_extensions, 'extensions_list', [entry]), patch.object(ui_extensions, 'get_installed', lambda ext: None):
            page = Page(ui_extensions.create_html('', next(iter(ui_extensions.sort_ordering))))
        self.assertFalse(page.found & {'img', 'onerror', 'onmouseover', 'b', 'src'}, page.found)
        for name in ('name', 'description', 'tag', 'author'):
            self.assertIn(f'onerror="{name}"', page.shown)
        self.assertEqual(page.attributes.count(entry['url']), 2) # link and title

    def test_civitai_tables(self):
        row = metadata_civitai.CivitModel(markup('file'), 'x', sha=markup('sha'))
        row.name = markup('name')
        self.check(metadata_civitai.create_table(['File', 'Hash', 'Name', 'ID'], [[row.file, row.sha, row.name, row.id], ['two', None, '', 1]]), ['file', 'sha', 'name'])

    def test_civitai_sweeps_fill_their_table(self):
        name = markup('name')
        item = {'name': name, 'filename': 'x.safetensors', 'hash': None}
        page = SimpleNamespace(name='model', title='Model', list_items=lambda: [item])
        client = SimpleNamespace(get_version_ids_by_hash=lambda shas: ([], set()), get_models_raw=lambda ids: ({}, {}), get_versions_by_hash=lambda shas: ([], {}))
        with patch('modules.ui_extra_networks.get_pages', lambda title=None: [page]), patch.object(metadata_civitai, 'client', client), patch.object(metadata_civitai, 'needs_metadata', lambda item: True), patch.object(metadata_civitai, 'resolve_sha256', lambda entries, **kwargs: ({}, {'x.safetensors': markup('note')})):
            update = list(metadata_civitai.civit_update_metadata())
            search = list(metadata_civitai.civit_search_metadata())
        self.assertIn('Not hashed', self.check(update[-1], ['name']).shown)
        self.check(search[-1], ['name', 'note'])

    def test_answer_of_a_git_server(self):
        answer = f"Cmd('git') failed\n  stderr: 'remote: {markup('server')}'"
        with patch.object(ui_extensions, 'extensions_list', []), patch.object(ui_extensions.extensions, 'extensions', []), patch('git.Repo.clone_from', side_effect=RuntimeError(answer)) as clone:
            _table, message = ui_extensions.install_extension_from_url('', 'https://git.test/maker/name-of-the-test', '', '', next(iter(ui_extensions.sort_ordering)))
        clone.assert_called_once()
        page = self.check(message, ['server'])
        self.assertEqual(page.found, {'br'})

    def test_autocomplete_messages(self):
        name = markup('remote')
        api = autocomplete.ac_api
        with patch.object(api, 'fetch_manifest_sync', return_value=[{'name': name, 'version': '2'}]), patch.object(api, 'local_version', return_value='1'), patch.object(api, 'download_sync'):
            self.check(autocomplete.on_update([name]), ['remote'])
        with patch.object(api, 'fetch_manifest_sync', side_effect=RuntimeError(name)):
            self.check(autocomplete.on_update([name]), ['remote'])
            self.check(autocomplete.on_refresh()[1], ['remote'])

    def test_autocomplete_entry_without_a_description(self):
        shown = Page(autocomplete.format_status(set(), [{'name': 'one', 'description': None}, {'name': 2, 'description': 3}, {}], True)).shown
        self.assertIn('one |  | 0 tags', shown)
        self.assertIn('2 | 3 | 0 tags', shown)
        self.assertNotIn('None', shown)

    def test_autocomplete_dictionaries(self):
        page = Page(autocomplete.format_status({markup('local')}, [{'name': markup('remote'), 'description': markup('description'), 'tag_count': 1000}], True))
        self.assertLessEqual(page.found, {'b', 'br'}) # the names are bold
        for name in ('local', 'remote', 'description'):
            self.assertIn(markup(name), page.shown)
        self.assertIn('1,000 tags', page.shown)


if __name__ == '__main__':
    unittest.main()
