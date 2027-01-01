"""Offline tests for the details panel of the networks tabs: what it shows of an item and what its buttons change. No running server required."""

import base64
import io
import json
import os
import shutil
import tempfile
import time
import unittest
from html import escape
from html.parser import HTMLParser
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('SD_INSTALL_QUIET', '1')

import installer  # pylint: disable=wrong-import-position
from modules import cmd_args  # pylint: disable=wrong-import-position

cmd_args.parse_args()
installer.add_args(cmd_args.parser)
cmd_args.parsed, _ = cmd_args.parser.parse_known_args([])

import gradio as gr  # pylint: disable=wrong-import-position
import torch  # pylint: disable=wrong-import-position
from PIL import Image, UnidentifiedImageError  # pylint: disable=wrong-import-position
from PIL.PngImagePlugin import PngInfo  # pylint: disable=wrong-import-position
from safetensors.torch import save_file  # pylint: disable=wrong-import-position
from modules import processing  # imports processing_info when it is complete itself  # pylint: disable=wrong-import-position,unused-import
from modules import paths, processing_info, shared, styles, ui_extra_networks  # pylint: disable=wrong-import-position
from modules.lora import lora_load  # pylint: disable=wrong-import-position
from modules.ui_extra_networks_lora import ExtraNetworksPageLora  # pylint: disable=wrong-import-position
from modules.ui_extra_networks_styles import ExtraNetworksPageStyles  # pylint: disable=wrong-import-position
from modules.ui_extra_networks_textual_inversion import ExtraNetworksPageTextualInversion  # pylint: disable=wrong-import-position
from modules.ui_extra_networks_wildcards import ExtraNetworksPageWildcards  # pylint: disable=wrong-import-position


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

    def test_fields_that_hold_no_text(self):
        """A table of styles of an older version is read into such files, with null for a cell that is not there."""
        keys = {'prompt': 'prompt', 'negative': 'negative_prompt', 'extra': 'extra', 'wildcards': 'wildcards', 'description': 'description'}
        for value, text in ((None, ''), (30, '30'), (['a'], "['a']"), ({'Steps': 30}, "{'Steps': 30}")):
            with self.subTest(value=value):
                self.write('one.json', {'name': 'one', **dict.fromkeys(keys, value)})
                style = self.styles.styles['one']
                self.assertEqual({key: getattr(style, name) for key, name in keys.items()}, dict.fromkeys(keys, text))
                p = processing.StableDiffusionProcessingTxt2Img(prompt='fox', negative_prompt='', styles=['one'], seed=1)
                self.styles.apply_styles_to_prompts(['fox'], [''], ['one'], [1], p=p)
                styles.apply_styles_to_extra(p, style)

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


class Cards(HTMLParser):
    """ids and files in the html of a page with networks"""

    def __init__(self):
        super().__init__()
        self.ids = []
        self.files = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.append(attrs['id'])
        if 'data-filename' in attrs:
            self.files.append(attrs['data-filename'])


def clicked(demo, button):
    """function that a button calls"""
    return next(demo.fns[i].fn for i, event in enumerate(demo.dependencies) if button._id in event['targets']) # pylint: disable=protected-access


class Browser:
    """a page of the app: presses buttons as the browser does and keeps what it got, each page on its own"""

    def __init__(self, demo):
        self.demo = demo
        self.values = {}
        self.visible = {}

    def find(self, elem_id):
        return next(i for i, block in self.demo.blocks.items() if getattr(block, 'elem_id', None) == f'txt2img_extra_{elem_id}')

    def event(self, elem_id):
        return next((i, event) for i, event in enumerate(self.demo.dependencies) if self.find(elem_id) in event['targets'])

    def outputs(self, elem_id):
        return self.event(elem_id)[1]['outputs']

    def press(self, elem_id, *sent):
        index, event = self.event(elem_id)
        result = self.demo.fns[index].fn(*(sent or [self.values.get(i) for i in event['inputs']]))
        for i, value in zip(event['outputs'], [result] if len(event['outputs']) == 1 else result or [], strict=True):
            if isinstance(value, dict) and '__type__' in value: # gr.update
                self.visible[i] = value.get('visible', self.visible.get(i))
                if 'value' in value:
                    self.values[i] = value['value']
            else:
                self.values[i] = value

    def open(self, page, name, filename=None):
        """click on the details of a card, of the one with this file when more have the name"""
        files = [item.get('filename') for item in ui_extra_networks.get_pages(page)[0].items if item['name'] == name and filename in (None, item.get('filename'))]
        self.press('details_btn', json.dumps({'page': page, 'item': name, 'filename': files[0] if files else filename}))

    def text(self, label):
        """text box of the details"""
        return next(i for i, block in self.demo.blocks.items() if isinstance(block, gr.Textbox) and block.label == label)

    def is_open(self):
        return self.visible.get(self.find('details'), False)


class Listed(ui_extra_networks.ExtraNetworksPage):
    """a page for models that lists what it is given"""

    def __init__(self, items):
        super().__init__('Model')
        self.items_of = items

    def list_items(self):
        items = self.items_of()
        self.update_all_previews(items)
        return items

    def allowed_directories_for_previews(self):
        return []


class TestDetailsPanel(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        os.makedirs(os.path.join(self.folder, 'styles'))
        self.enterContext(patch.dict(shared.opts.data, styles_dir=os.path.join(self.folder, 'styles'), extra_networks_styles=False))
        self.enterContext(patch.object(shared.cmd_opts, 'lora_dir', self.folder))
        self.enterContext(patch.object(shared, 'prompt_styles', styles.StyleDatabase(shared.opts)))
        self.enterContext(patch.object(shared, 'extra_networks', [ExtraNetworksPageStyles(), ExtraNetworksPageLora()]))

    def write(self, name, data):
        fn = os.path.join(self.folder, name)
        with open(fn, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        return fn

    def read(self, name):
        with open(os.path.join(self.folder, name), encoding='utf-8') as f:
            return json.load(f)

    def lora(self, name, metadata=None):
        save_file({'lora_unet_x.alpha': torch.ones(1)}, os.path.join(self.folder, f'{name}.safetensors'), metadata=metadata)

    def browser(self, count=1):
        """pages of an app that lists the files as they are now"""
        shared.prompt_styles.reload()
        lora_load.list_available_networks()
        with gr.Blocks() as demo:
            self.ui = ui_extra_networks.create_ui(gr.Group(), gr.Button(), 'txt2img') # pylint: disable=attribute-defined-outside-init
        browsers = [Browser(demo) for _ in range(count)]
        return browsers if count > 1 else browsers[0]

    def test_text_of_the_style_that_is_opened(self):
        for name in ('one', 'two'):
            self.write(f'styles/{name}.json', {'name': name, 'description': f'about {name}', 'prompt': f'prompt {name}', 'negative': f'negative {name}', 'extra': f'extra {name}', 'wildcards': f'wildcards {name}'})
        self.write('styles/empty.json', {'name': 'empty', 'description': 'about empty'})
        page = self.browser()
        for name in ('one', 'two', 'empty'):
            with self.subTest(name=name):
                page.open('Style', name)
                shown = [page.values[page.text(label)] for label in ('Description', 'Network prompt', 'Network negative prompt', 'Network parameters', 'Wildcards')]
                self.assertEqual(shown, ['about empty', '', '', '', ''] if name == 'empty' else [f'about {name}', f'prompt {name}', f'negative {name}', f'extra {name}', f'wildcards {name}'])
        page.open('Style', 'two')
        page.press('details_save_style')
        self.assertEqual(self.read('styles/two.json'), {'name': 'two', 'description': 'about two', 'prompt': 'prompt two', 'negative': 'negative two', 'extra': 'extra two', 'wildcards': 'wildcards two'})

    def test_style_without_a_description_gets_none(self):
        self.write('styles/one.json', {'name': 'one', 'description': '', 'prompt': 'a fox', 'negative': 'blurry'}) # as quick save writes it
        page = self.browser()
        for prompt in ('a fox', 'an owl'):
            page.open('Style', 'one')
            self.assertEqual(page.values[page.text('Description')], '')
            page.values[page.text('Network prompt')] = prompt
            page.press('details_save_style')
        shared.prompt_styles.reload()
        self.assertEqual(ui_extra_networks.get_pages('Style')[0].create_item('one')['description'], 'Prompt: an owl\nNegative: blurry')

    def test_text_of_files_is_no_markup(self):
        class Tags(HTMLParser):
            def __init__(self, text):
                super().__init__()
                self.found, self.shown = set(), ''
                self.feed(text)

            def handle_starttag(self, tag, attrs):
                self.found.update([tag, *[name for name, _value in attrs]])

            def handle_data(self, data):
                self.shown += data

        def text(name):
            return f'''<img src=x onerror="{name}">' onclick='{name}' <b>{name}</b>'''

        meta = ('modelspec.architecture', 'modelspec.title', 'modelspec.resolution', 'ss_sd_model_name', 'ss_resolution', 'ss_num_train_images', 'ss_training_comment')
        for title in ('Model', 'Lora', 'Style', 'VAE'):
            for start in ('', 'Diffusers/'):
                item = SimpleNamespace(name=start + text('name'), filename=text('filename'), description=text('description'), preview='', alias=text('alias'), hash=text('hash'), tags={text('tag'): 1} if title == 'Lora' else [text('tag')])
                with self.subTest(title=title, start=start):
                    page = Tags(ui_extra_networks.details_html(title, item, {'id': text('id'), 'tags': [text('user')]}, {name: text(name) for name in meta}, 0, text('mtime')))
                    self.assertLessEqual(page.found, {'h2', 'table', 'tbody', 'tr', 'td', 'a', 'br', 'style', 'href', 'target'})
                    names = ['name', 'filename', 'alias', 'hash', 'tag', 'mtime'] + ([] if start else ['id'])
                    names += {'Model': list(meta[:3]), 'Lora': ['user', *meta[3:]], 'Style': ['description']}.get(title, [])
                    self.assertEqual([name for name in names if text(name) not in page.shown], [])

    def test_details_of_odd_metadata(self):
        item = SimpleNamespace(name='x', filename='x', tags=None)
        for title, info, meta in (('Lora', {'tags': None}, {}), ('Lora', {'tags': 'one two', 'nsfw': True, 'id': 1}, {}), ('Model', {}, {'sd_merge_models': None}), ('Model', {}, {'sd_merge_models': {'a': 1}})):
            with self.subTest(info=info, meta=meta):
                self.assertIn('</table>', ui_extra_networks.details_html(title, item, info, meta, 0, ''))

    def test_details_open_with_any_preview(self):
        data = io.BytesIO()
        Image.new('RGB', (64, 64), 'red').save(data, 'PNG')
        whole = base64.b64encode(data.getvalue()).decode()
        previews = {'whole': f'data:image/png;base64,{whole}', 'cut': f'data:image/png;base64,{whole[:80]}', 'words': 'data:image/png;base64,no image', 'empty': 'data:', 'none': '', 'null': None}
        for name, preview in previews.items():
            self.write(f'styles/{name}.json', {'name': name, 'prompt': name, 'preview': preview})
        page = self.browser()
        for name in previews:
            with self.subTest(name=name):
                page.open('Style', name)
                self.assertTrue(page.is_open())
                shown = page.values[page.find('details_img')]
                self.assertEqual(getattr(shown, 'size', shown), (64, 64) if name == 'whole' else 'ui/assets/missing.png')

    def test_details_of_an_embedding_with_a_preview(self):
        save_file({'emb_params': torch.ones(1, 768)}, os.path.join(self.folder, 'word.safetensors'))
        preview = os.path.join(self.folder, 'word.png')
        Image.effect_noise((64, 64), 50).save(preview)
        with patch.object(shared, 'extra_networks', [ExtraNetworksPageTextualInversion()]), patch.object(shared.cmd_opts, 'embeddings_dir', self.folder), patch.dict(shared.opts.data, embeddings_dir=self.folder, samples_format='png'):
            page = self.browser()
            page.open('Embedding', 'word')
        self.assertTrue(page.is_open())
        self.assertEqual(page.values[page.find('details_img')], preview)

    def save_last(self, page, prompt, negative=''):
        """press the button that makes a style of the last image"""
        with patch.object(processing_info, 'args', {'Steps': 20, 'Original prompt': prompt, 'Original negative': negative}), patch.object(processing_info, 'infotext', 'text'):
            page.press('save')

    def test_last_image_becomes_a_style(self):
        page = self.browser()
        self.save_last(page, 'a red fox in the snow', 'blurry')
        self.assertEqual([page.visible.get(page.find(name)) for name in ('details', 'details_tabs', 'details_text')], [True, False, True])
        page.values[page.text('Description')] = 'my fox'
        page.press('details_save_style')
        shared.prompt_styles.reload()
        style = shared.prompt_styles.styles['a red fox in the snow']
        self.assertEqual((style.prompt, style.negative_prompt, style.description), ('a red fox in the snow', 'blurry', 'my fox'))

    def test_last_image_never_replaces_another_style(self):
        page = self.browser()
        start = 'one two three four five six seven eight'
        for prompt in (f'{start} nine', f'{start} ten', f'{start} nine'):
            self.save_last(page, prompt)
            page.press('details_save_style')
            shared.prompt_styles.reload()
        self.assertEqual({name: style.prompt for name, style in shared.prompt_styles.styles.items()}, {start: f'{start} nine', f'{start} 2': f'{start} ten'})

    def test_last_images_of_two_pages_become_two_styles(self):
        start = 'one two three four five six seven eight'
        pages = self.browser(2)
        for page, prompt in zip(pages, (f'{start} nine', f'{start} ten'), strict=True):
            self.save_last(page, prompt) # both are given the same name
        pages[0].press('details_save_style')
        pages[1].press('details_delete_style') # was not saved
        for page in (*pages, pages[0]): # a second press saves no copy
            page.press('details_save_style')
        shared.prompt_styles.reload()
        self.assertEqual({name: style.prompt for name, style in shared.prompt_styles.styles.items()}, {start: f'{start} nine', f'{start} 2': f'{start} ten'})

    def test_last_image_that_is_a_style_opens_it(self):
        self.write('styles/mine.json', {'name': 'mine', 'prompt': 'a red fox', 'negative': 'blurry', 'extra': 'Steps: 30', 'description': 'about it'})
        page = self.browser()
        self.save_last(page, 'a red fox', 'blurry')
        page.press('details_save_style')
        self.assertEqual(self.read('styles/mine.json'), {'name': 'mine', 'prompt': 'a red fox', 'negative': 'blurry', 'extra': 'Steps: 30', 'description': 'about it', 'wildcards': ''})
        self.assertEqual(os.listdir(os.path.join(self.folder, 'styles')), ['mine.json'])

    def test_last_image_without_a_prompt(self):
        self.write('styles/mine.json', {'name': 'mine', 'prompt': ''})
        page = self.browser()
        page.open('Style', 'mine')
        for prompt in ('', ' ', '...'):
            self.save_last(page, prompt)
            self.assertFalse(page.is_open())
        with patch.object(processing_info, 'args', {}), patch.object(processing_info, 'infotext', ''), patch.object(paths, 'params_path', os.path.join(self.folder, 'params.txt')):
            page.press('save') # nothing was generated yet
        self.assertFalse(page.is_open())

    def quick_save(self, page, name, prompt):
        with patch.object(processing_info, 'args', {'Prompt': prompt}), patch.object(processing_info, 'infotext', 'text'):
            page.press('quicksave', name)

    def test_quick_save_makes_one_style_for_each_name(self):
        page = self.browser()
        names = ['Mr. Smith', 'Mr. Jones', 'v1.5', 'AC/DC', '../outside', 'what?', 'plain', 'plain.json']
        for name in names:
            self.quick_save(page, f' {name} ', f'prompt of {name}')
        self.assertEqual({name: style.prompt for name, style in shared.prompt_styles.styles.items()}, {name: f'prompt of {name}' for name in names})
        self.assertEqual(os.listdir(self.folder), ['styles'])
        self.assertEqual([name for name in ('Mr. Smith', 'Mr. Jones', 'v1.5', 'plain') if self.read(f'styles/{name}.json')['name'] != name], [])
        for name in ('', ' ', None):
            self.quick_save(page, name, 'no name')
        self.assertEqual(len(shared.prompt_styles.styles), len(names))

    def test_quick_save_with_a_long_name(self):
        page = self.browser()
        names = ['a' * 300, '\u732b' * 100] # the limit of a file name is in bytes
        for name in names:
            for prompt in ('first', 'second'):
                self.quick_save(page, name, prompt)
        self.assertEqual({name: style.prompt for name, style in shared.prompt_styles.styles.items()}, dict.fromkeys(names, 'second'))

    def test_quick_save_replaces_only_the_style_with_the_name(self):
        self.write('styles/mine.json', [{'name': 'one', 'prompt': 'prompt one'}, {'name': 'two', 'prompt': 'prompt two', 'extra': 'Steps: 30'}])
        page = self.browser()
        self.quick_save(page, 'two', 'new')
        self.quick_save(page, 'mine', 'of mine') # the name of the file is no name of a style
        self.assertEqual({name: (style.prompt, style.extra) for name, style in shared.prompt_styles.styles.items()}, {'one': ('prompt one', ''), 'two': ('new', ''), 'mine': ('of mine', '')})

    def test_quick_save_while_the_styles_are_hidden(self):
        with patch.dict(shared.opts.data, extra_networks=['Lora']):
            page = self.browser()
            for prompt in ('first', 'second'):
                self.quick_save(page, 'foo', prompt)
        self.assertEqual({name: style.prompt for name, style in shared.prompt_styles.styles.items()}, {'foo': 'second'})

    def test_folder_with_the_name_of_a_tab(self):
        os.makedirs(os.path.join(self.folder, 'txt2img'))
        for name in ('txt2img/one', "txt2img/it's id='txt2img_x ~tabname"):
            self.lora(name)
        lora_load.list_available_networks()
        tabs = ('txt2img', 'img2img', 'control')
        with patch.dict(shared.opts.data, extra_networks=['Lora']), gr.Blocks() as demo:
            uis = [ui_extra_networks.create_ui(gr.Group(), gr.Button(), tab) for tab in tabs]
            shown = {ui.pages[0]._id: ui.pages[0].value for ui in uis} # pylint: disable=protected-access
            copies = [event for event in demo.dependencies if event['js'] is not None and '.replaceAll(' in event['js']]
            self.assertEqual([len(html) > 0 for html in shown.values()], [True, False, False])
            for event in copies: # done by the browser when it opens the page
                old, new = json.loads(f"[{event['js'].partition('.replaceAll(')[2].partition(')')[0]}]")
                shown[event['outputs'][0]] = shown[event['inputs'][0]].replace(old, new)
            refreshed = [clicked(demo, ui.button_refresh)('Lora')[0] for ui in uis]
        files = sorted(item['filename'] for item in ui_extra_networks.get_pages('Lora')[0].items)
        self.assertEqual(len([name for name in files if name]), 2) # the card that clears all has none
        for tab, *pages in zip(tabs, shown.values(), refreshed, strict=True):
            for html in pages:
                cards = Cards()
                cards.feed(html)
                self.assertEqual((cards.ids, sorted(cards.files)), ([f'{tab}_lora_subdirs', f'{tab}_lora_cards'], files))

    def test_fit_of_the_cards_is_no_markup(self):
        """A style of an earlier version could set this option to any text, which is saved with the settings."""
        value = 'cover\'><img src=x onerror="alert(1)">'
        page = ui_extra_networks.ExtraNetworksPage('Test')
        for card in (ui_extra_networks.card_full, ui_extra_networks.card_list):
            page.card = card
            with patch.dict(shared.opts.data, extra_networks_card_fit=value):
                text = page.create_html({'name': 'one', 'filename': 'one.safetensors'}, 'txt2img')
            self.assertIn("data-name='one'", text)
            self.assertNotIn('<img src=x', text)
            self.assertEqual(escape(value, quote=True) in text, card is ui_extra_networks.card_full)

    def test_details_of_a_wildcard_show_and_save_its_lines(self):
        os.makedirs(os.path.join(self.folder, 'wild', 'color'))
        files = {'color.txt': 'red\nblue\n', 'color/dark.txt': '\ufeffblack\r\n<lora:one:1>\r\n'}
        for name, lines in files.items():
            with open(os.path.join(self.folder, 'wild', name), 'w', encoding='utf-8', newline='') as f:
                f.write(lines)

        def lines(name):
            with open(os.path.join(self.folder, 'wild', name), encoding='utf-8') as f:
                return f.read()

        with patch.object(shared, 'extra_networks', [ExtraNetworksPageWildcards()]), patch.dict(shared.opts.data, wildcards_dir=os.path.join(self.folder, 'wild')):
            page = self.browser()
            box = page.outputs('details_save_desc')[0]
            page.open('Wildcards', 'color/dark')
            self.assertEqual(page.values[box], 'black\n<lora:one:1>\n')
            page.values[box] += 'grey'
            page.press('details_save_desc')
            self.assertEqual(lines('color/dark.txt'), 'black\n<lora:one:1>\ngrey')
            page.values[box] = ''
            page.press('details_save_desc')
            self.assertEqual(lines('color/dark.txt'), 'black\n<lora:one:1>\ngrey')
            page.open('Wildcards', 'color', os.path.join(self.folder, 'wild', 'color.txt'))
            self.assertEqual(page.values[box], 'red\nblue\n')
            page.open('Wildcards', 'color', os.path.join(self.folder, 'wild', 'color'))
            self.assertTrue(page.is_open())
            self.assertEqual(page.values[box], '')
            page.values[box] = 'about this folder'
            for button in ('details_save_desc', 'details_delete_desc'):
                page.press(button)
                self.assertEqual(lines('color.txt'), 'red\nblue\n')

    def test_wildcard_that_cannot_be_read_stays(self):
        files = {'latin.txt': 'gr\xfcn\nblau\n'.encode('latin-1'), 'COLOR.TXT': b'red\n'}
        os.makedirs(os.path.join(self.folder, 'wild'))
        for name, data in files.items():
            with open(os.path.join(self.folder, 'wild', name), 'wb') as f:
                f.write(data)
        with patch.object(shared, 'extra_networks', [ExtraNetworksPageWildcards()]), patch.dict(shared.opts.data, wildcards_dir=os.path.join(self.folder, 'wild')):
            page = self.browser()
            box = page.outputs('details_save_desc')[0]
            for name, shown in (('latin', ''), ('COLOR', 'red\n')):
                page.open('Wildcards', name)
                self.assertEqual(page.values[box], shown)
                page.values[box] += 'blue'
                page.press('details_save_desc')
        found = {}
        for name in os.listdir(os.path.join(self.folder, 'wild')):
            with open(os.path.join(self.folder, 'wild', name), 'rb') as f:
                found[name] = f.read().replace(b'\r\n', b'\n')
        self.assertEqual(found, {**files, 'COLOR.TXT': b'red\nblue'})

    def test_description_of_a_network_that_is_not_here(self):
        os.makedirs(os.path.join(self.folder, 'model'))
        names = [os.path.join(self.folder, name) for name in ('cloud-3', 'maker/gone', 'model')]
        with patch.object(shared, 'extra_networks', [Listed(lambda: [{'type': 'Model', 'name': os.path.basename(name), 'filename': name, 'description': '', 'metadata': {}} for name in names])]):
            page = self.browser()
            box = page.outputs('details_save_desc')[0]
            for name in names:
                page.open('Model', os.path.basename(name))
                page.values[box] = 'about it'
                page.press('details_save_desc')
        self.assertEqual(sorted(os.listdir(self.folder)), ['model', 'model.txt', 'styles'])

    def test_saved_metadata_keeps_the_versions(self):
        self.lora('one')
        self.lora('two')
        info = {'id': 1, 'name': 'one', 'modelVersions': [{'id': 2, 'baseModel': 'SDXL 1.0', 'trainedWords': ['red fox']}]}
        self.write('one.json', info)
        page = self.browser()
        page.open('Lora', 'one')
        self.assertEqual(page.values[page.outputs('details_save_info')[0]], {**info, 'modelVersions': []})
        page.press('details_save_info')
        self.assertEqual(self.read('one.json'), info)
        page.open('Lora', 'two') # has no metadata: an empty file would keep a scan from getting it
        page.press('details_save_info')
        self.assertFalse(os.path.exists(os.path.join(self.folder, 'two.json')))

    def test_buttons_act_on_the_item_that_is_shown(self):
        for name in ('one', 'two'):
            self.lora(name)
        first, second = self.browser(count=2)
        first.open('Lora', 'one')
        second.open('Lora', 'two') # another window of the browser
        first.press('details_delete_desc')
        self.assertEqual([os.path.exists(os.path.join(self.folder, f'{name}.safetensors')) for name in ('one', 'two')], [False, True])

    def files(self, *names):
        for name in names:
            fn = os.path.join(self.folder, name)
            if name.endswith(('.jpg', '.png')):
                Image.new('RGB', (8, 8)).save(fn)
            else:
                with open(fn, 'wb') as f:
                    f.write(b'x')

    def test_delete_removes_the_files_of_the_network(self):
        sides = ('txt', 'json', 'jpg', 'preview.png', 'thumb.jpg')
        for ext in ('pt', 'ckpt', 'safetensors'):
            with self.subTest(ext=ext):
                self.lora('one')
                os.rename(os.path.join(self.folder, 'one.safetensors'), os.path.join(self.folder, f'one.{ext}'))
                self.files('one.more.txt', 'one2.txt', *[f'one.{side}' for side in sides if side != 'json'])
                self.write('one.json', {'id': 1})
                page = self.browser()
                page.open('Lora', 'one')
                page.press('details_delete_desc')
                self.assertEqual(sorted(os.listdir(self.folder)), ['one.more.txt', 'one2.txt', 'styles'])

    def test_delete_keeps_another_network_with_the_name(self):
        self.lora('one')
        self.files('one.gguf', 'one.txt', 'one.jpg')
        page = self.browser()
        page.open('Lora', 'one')
        page.press('details_delete_desc')
        self.assertEqual(sorted(os.listdir(self.folder)), ['one.gguf', 'one.jpg', 'one.txt', 'styles'])

    def test_delete_of_a_network_that_is_no_file(self):
        self.lora('one')
        page = self.browser()
        page.open('Lora', 'one')
        os.remove(os.path.join(self.folder, 'one.safetensors'))
        os.makedirs(os.path.join(self.folder, 'one.safetensors'))
        self.files('one.txt', 'one.safetensors/model.bin')
        page.press('details_delete_desc')
        self.assertEqual(sorted(os.listdir(self.folder)), ['one.safetensors', 'one.txt', 'styles'])

    def test_delete_of_a_style_removes_its_picture(self):
        for name, data in {'alone': {'name': 'alone'}, 'many': [{'name': 'first'}, {'name': 'last'}]}.items():
            self.write(f'styles/{name}.json', data)
            self.files(f'styles/{name}.jpg')
        page = self.browser()
        for name in ('alone', 'first'):
            page.open('Style', name)
            page.press('details_delete_style')
        self.assertEqual(sorted(os.listdir(os.path.join(self.folder, 'styles'))), ['many.jpg', 'many.json'])

    def test_picture_of_a_list_with_one_style(self):
        """A list of one is a file of its own as well: what is next to it is not the picture of others."""
        self.write('styles/list.json', [{'name': 'alone'}])
        self.files('styles/list.jpg', 'result.png')
        with patch.dict(shared.opts.data, samples_format='jpg'):
            page = self.browser()
            self.ui.gallery = SimpleNamespace(temp_files={os.path.join(self.folder, 'result.png')})
            page.open('Style', 'alone')
            page.press('details_save_img')
            self.assertEqual(self.read('styles/list.json'), [{'name': 'alone'}])
            self.assertTrue(os.path.exists(os.path.join(self.folder, 'styles', 'list.jpg')))
            page.press('details_delete_img')
        self.assertEqual(os.listdir(os.path.join(self.folder, 'styles')), ['list.json'])

    def test_picture_of_a_style_that_is_gone_from_its_file(self):
        self.write('styles/many.json', [{'name': 'first'}, {'name': 'last'}])
        self.files('styles/many.jpg', 'result.png')
        page = self.browser()
        self.ui.gallery = SimpleNamespace(temp_files={os.path.join(self.folder, 'result.png')})
        page.open('Style', 'last')
        data = [{'name': 'first'}, {'name': 'other'}]
        self.write('styles/many.json', data)
        page.press('details_save_img')
        page.press('details_delete_img')
        self.assertEqual((self.read('styles/many.json'), sorted(os.listdir(os.path.join(self.folder, 'styles')))), (data, ['many.jpg', 'many.json']))

    def test_style_without_a_name_is_listed_by_its_file(self):
        """The other styles of the file are listed and can be changed."""
        self.write('styles/many.json', [{'name': 'first'}, {'name': None, 'prompt': 'no name'}, {'name': 15, 'prompt': 'a number'}, {'name': 'last'}])
        page = self.browser()
        self.assertEqual({name: style.prompt for name, style in shared.prompt_styles.styles.items()}, {'first': '', 'many': 'no name', '15': 'a number', 'last': ''})
        for name in ('first', 'many', '15', 'last'):
            page.open('Style', name)
            page.values[page.text('Network prompt')] = f'new {name}'
            page.press('details_save_style')
        self.assertEqual([style['prompt'] for style in self.read('styles/many.json')], ['new first', 'new many', 'new 15', 'new last'])

    def test_picture_of_a_new_style_is_not_the_one_of_another_page(self):
        start = 'one two three four five six seven eight'
        with patch.dict(shared.opts.data, samples_format='jpg'):
            pages = self.browser(2)
            self.files('result.png')
            self.ui.gallery = SimpleNamespace(temp_files={os.path.join(self.folder, 'result.png')})
            for page, prompt in zip(pages, (f'{start} nine', f'{start} ten'), strict=True):
                self.save_last(page, prompt) # both are given the same name
            pages[0].press('details_save_style')
            saved = os.listdir(os.path.join(self.folder, 'styles'))
            picture = os.path.join(self.folder, 'styles', saved[0].replace('.json', '.jpg'))
            pages[1].press('details_save_img')
            self.assertEqual(os.listdir(os.path.join(self.folder, 'styles')), saved)
            with open(picture, 'wb') as f:
                f.write(b'picture of the saved one')
            pages[1].press('details_save_img')
            pages[1].press('details_delete_img')
            with open(picture, 'rb') as f:
                self.assertEqual(f.read(), b'picture of the saved one')

    def test_picture_of_a_file_with_many_styles_stays(self):
        self.write('styles/many.json', [{'name': 'first'}, {'name': 'last'}])
        self.files('styles/many.jpg')
        page = self.browser()
        for name in ('first', 'last'):
            page.open('Style', name)
            page.press('details_delete_img')
        self.assertEqual(sorted(os.listdir(os.path.join(self.folder, 'styles'))), ['many.jpg', 'many.json'])

    def test_picture_of_a_model_that_is_a_folder(self):
        models = {'maker/one': 'models--maker--one/snapshots/123', 'two': 'two', 'three-v1': 'three-v1', 'three-v1.5': 'three-v1.5', 'four-v1.5': 'four-v1.5'}
        pictures = {'maker/one': 'models--maker--one/maker--one', **{name: f'{name}/{name}' for name in models if '/' not in name}}
        for folder in models.values():
            os.makedirs(os.path.join(self.folder, 'hub', folder))
        app = os.path.abspath(paths.reference_path)
        names = [name for name in os.listdir(app) if name.endswith('.jpg')]
        self.files('result.png')

        def listed():
            return [{'type': 'Model', 'name': name, 'filename': os.path.join(self.folder, 'hub', folder), 'description': '', 'metadata': {}} for name, folder in models.items()]

        with patch.object(shared, 'extra_networks', [Listed(listed)]), patch.dict(shared.opts.data, diffusers_dir=os.path.join(self.folder, 'hub'), samples_format='jpg'), patch.object(ui_extra_networks, 'preview_map', {}):
            page = self.browser()
            network = ui_extra_networks.get_pages('Model')[0]
            self.ui.gallery = SimpleNamespace(temp_files={os.path.join(self.folder, 'result.png')})
            for name, picture in pictures.items():
                with self.subTest(name=name):
                    fn = os.path.join(self.folder, 'hub', picture)
                    self.files(f'hub/{picture}.thumb.jpg') # of the one before
                    page.open('Model', name)
                    page.press('details_save_img')
                    self.assertEqual([os.path.exists(fn + ext) for ext in ('.jpg', '.thumb.jpg')], [True, False])
                    card = next(item for item in network.list_items() if item['name'] == name)
                    self.assertIn(os.path.basename(fn) + '.jpg', card['preview'])
                    self.assertIn('hub', card['preview'])
                    page.press('details_delete_img')
                    self.assertFalse(os.path.exists(fn + '.jpg'))
            left = list(pictures.values())
            self.files(*[f'hub/{picture}.jpg' for picture in left])
            for name, picture in pictures.items(): # the pictures of the others stay
                page.open('Model', name)
                page.press('details_delete_img')
                left.remove(picture)
                self.assertEqual([fn for fn in pictures.values() if os.path.exists(os.path.join(self.folder, 'hub', f'{fn}.jpg'))], left)
        self.assertEqual([name for name in os.listdir(app) if name.endswith('.jpg')], names)

    def test_files_next_to_a_model_that_is_a_folder(self):
        """What is before a dot in the name of a folder is no name without its ending: another model can have it."""
        names = {'one-v1': 'one-v1', 'one-v1.5': 'one-v1.5', 'two-v1.5': 'two-v1'} # a text that was saved before is still found
        for name in names:
            os.makedirs(os.path.join(self.folder, 'hub', name))
        self.files('hub/one-v1.safetensors', 'hub/one-v1.jpg', 'hub/one-v1/one-v1.jpg')

        def listed():
            page = ui_extra_networks.get_pages('Model')[0]
            files = {name: os.path.join(self.folder, 'hub', name) for name in (*names, 'one-v1.safetensors')}
            return [{'type': 'Model', 'name': name, 'filename': fn, 'description': page.find_description(fn), 'info': page.find_info(fn), 'metadata': {}} for name, fn in files.items()]

        with patch.object(shared, 'extra_networks', [Listed(listed)]), patch.dict(shared.opts.data, diffusers_dir=os.path.join(self.folder, 'hub')):
            buttons = ('details_save_desc', 'details_save_info')
            page = self.browser()
            for name in names:
                page.open('Model', name)
                for button, value in zip(buttons, (f'about {name}', {'id': name}), strict=True):
                    page.values[page.outputs(button)[0]] = value
                    page.press(button)
            page = self.browser()
            for name in names:
                with self.subTest(name=name):
                    page.open('Model', name)
                    self.assertEqual([page.values[page.outputs(button)[0]] for button in buttons], [f'about {name}', {'id': name}])
                    self.assertTrue(os.path.isfile(os.path.join(self.folder, 'hub', f'{names[name]}.txt')))
            page.open('Model', 'one-v1.safetensors')
            page.press('details_delete_img')
        self.assertEqual([os.path.exists(os.path.join(self.folder, 'hub', fn)) for fn in ('one-v1.jpg', 'one-v1/one-v1.jpg')], [False, True])

    def test_picture_of_a_reference_model_stays(self):
        app = os.path.join(self.folder, 'app')
        os.makedirs(app)
        self.files('app/one.jpg', 'result.png')
        with open(os.path.join(app, 'one.jpg'), 'rb') as f:
            before = f.read()
        item = {'type': 'Model', 'name': 'one', 'filename': os.path.join(app, 'one'), 'local_preview': os.path.join(app, 'one.jpg'), 'description': '', 'metadata': {}}
        with patch.object(shared, 'extra_networks', [Listed(lambda: [dict(item)])]), patch.object(paths, 'reference_path', app):
            page = self.browser()
            self.ui.gallery = SimpleNamespace(temp_files={os.path.join(self.folder, 'result.png')})
            page.open('Model', 'one')
            page.press('details_save_img')
            page.press('details_delete_img')
        with open(os.path.join(app, 'one.jpg'), 'rb') as f:
            self.assertEqual(f.read(), before)
        self.assertEqual(os.listdir(app), ['one.jpg'])

    def test_picture_of_a_style_goes_where_it_is_shown(self):
        old = f'data:image/png;base64,{base64.b64encode(b"old").decode()}'
        self.write('styles/plain.json', {'name': 'plain'})
        self.write('styles/embedded.json', {'name': 'embedded', 'preview': old})
        self.write('styles/many.json', [{'name': 'first'}, {'name': 'last', 'preview': old}])
        Image.new('RGBA', (1024, 512), (255, 0, 0, 128)).save(os.path.join(self.folder, 'result.png'))
        with patch.dict(shared.opts.data, samples_format='jpg'):
            page = self.browser()
            self.ui.gallery = SimpleNamespace(temp_files={os.path.join(self.folder, 'result.png')})
            for name in ('plain', 'embedded', 'first', 'last'):
                page.open('Style', name)
                page.press('details_save_img')
            self.assertEqual(sorted(os.listdir(os.path.join(self.folder, 'styles'))), ['embedded.json', 'many.json', 'plain.jpg', 'plain.json'])
            shared.prompt_styles.reload()
            ui_extra_networks.get_pages('Style')[0].items = ui_extra_networks.get_pages('Style')[0].list_items()
            for name in ('plain', 'embedded', 'first', 'last'):
                with self.subTest(name=name):
                    page.open('Style', name)
                    shown = page.values[page.find('details_img')]
                    self.assertEqual((Image.open(shown) if isinstance(shown, str) else shown).size, (512, 256))
                    page.press('details_delete_img')
        self.assertEqual(self.read('styles/embedded.json'), {'name': 'embedded', 'preview': ''})
        self.assertEqual(self.read('styles/many.json'), [{'name': 'first', 'preview': ''}, {'name': 'last', 'preview': ''}])
        self.assertFalse(os.path.exists(os.path.join(self.folder, 'styles', 'plain.jpg')))

    def test_picture_stays_when_the_new_one_cannot_be_saved(self):
        self.lora('one')
        self.files('one.jpg', 'result.png')
        with patch.dict(shared.opts.data, samples_format='unknown'):
            page = self.browser()
            self.ui.gallery = SimpleNamespace(temp_files={os.path.join(self.folder, 'result.png')})
            page.open('Lora', 'one')
            page.press('details_save_img')
        self.assertTrue(os.path.exists(os.path.join(self.folder, 'one.jpg')))

    def test_picture_of_a_style_of_the_app(self):
        folder = os.path.join(self.folder, 'app')
        os.makedirs(folder)
        self.files('result.png')
        data = [{'name': 'Fox', 'prompt': 'a fox', 'preview': 'data:image/png;base64,'}, {'name': 'Owl', 'prompt': 'an owl', 'preview': 'data:image/png;base64,'}]
        reference = self.write('app/art-styles.json', data)
        with patch.object(styles, 'reference_styles', reference), patch.object(ui_extra_networks, 'reference_styles', reference), patch.dict(shared.opts.data, extra_networks_styles=True):
            page = self.browser()
            self.ui.gallery = SimpleNamespace(temp_files={os.path.join(self.folder, 'result.png')})
            page.open('Style', 'Reference/Fox')
            page.press('details_delete_img')
            page.press('details_save_img')
            shared.prompt_styles.reload()
        self.assertEqual(self.read('app/art-styles.json'), data)
        self.assertEqual(os.listdir(folder), ['art-styles.json'])
        self.assertEqual(shared.prompt_styles.styles['Fox'].prompt, 'a fox')
        self.assertNotEqual(shared.prompt_styles.styles['Fox'].preview, data[0]['preview'])

    def test_only_an_invalid_picture_is_removed(self):
        page = ExtraNetworksPageLora()
        names = ('large.png', 'locked.png', 'decoder.heic', 'plugin.png', 'text.png', 'broken.png', 'short.png', 'empty.png', 'fresh.png', 'good.png')
        text = PngInfo()
        text.add_text('parameters', 'x' * 2000000, zip=True)
        for name in names:
            Image.effect_noise((1200, 1200), 50).save(os.path.join(self.folder, name), 'PNG', pnginfo=text if name == 'text.png' else None)
        for name, size in {'broken.png': None, 'short.png': 200000, 'empty.png': 0, 'fresh.png': 200000}.items():
            with open(os.path.join(self.folder, name), 'rb+') as f:
                f.truncate(size) if size is not None else f.write(b'no picture')
        for name in names:
            age = 60 if name == 'fresh.png' else 3600 # still being written
            os.utime(os.path.join(self.folder, name), (time.time() - age, time.time() - age))
        load = Image.open

        def open_image(fn):
            if fn.endswith('large.png'):
                raise Image.DecompressionBombError('too large')
            if fn.endswith('locked.png'):
                raise PermissionError(13, 'in use')
            if fn.endswith('decoder.heic'):
                raise UnidentifiedImageError('cannot identify image file')
            if fn.endswith('plugin.png'):
                raise OSError('decoder jpeg not available')
            return load(fn)

        for name in names:
            page._queue_missing_thumb(os.path.join(self.folder, name)) # pylint: disable=protected-access
        known = {ext: name for ext, name in Image.registered_extensions().items() if ext != '.heic'}
        with patch.object(Image, 'open', open_image), patch.object(Image, 'registered_extensions', lambda: known):
            page.create_thumb()
        self.assertEqual(sorted(os.listdir(self.folder)), ['decoder.heic', 'fresh.png', 'good.png', 'good.thumb.jpg', 'large.png', 'locked.png', 'plugin.png', 'styles', 'text.png'])

    def test_nothing_is_open_for_a_card_that_is_no_network(self):
        self.lora('one')
        page = self.browser()
        page.open('Lora', 'one')
        self.assertTrue(page.is_open())
        for name in ('Clear all', 'gone', None):
            page.open('Lora', name)
            self.assertFalse(page.is_open(), name)
            for button in ('details_delete_desc', 'details_save_desc', 'details_save_info', 'details_save_style', 'details_delete_style'):
                page.press(button)
        self.assertEqual(sorted(os.listdir(self.folder)), ['one.safetensors', 'styles'])


if __name__ == '__main__':
    unittest.main()
