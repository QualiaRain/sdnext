"""Offline tests for applying style extra parameters to a processing request and server options."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('SD_INSTALL_QUIET', '1')

import installer  # pylint: disable=wrong-import-position
from modules import cmd_args  # pylint: disable=wrong-import-position

cmd_args.parse_args()
installer.add_args(cmd_args.parser)
cmd_args.parsed, _ = cmd_args.parser.parse_known_args([])

from modules import model_te, modelloader, sd_checkpoint, sd_unet, shared, styles  # pylint: disable=wrong-import-position
from modules.processing_class import StableDiffusionProcessingTxt2Img  # pylint: disable=wrong-import-position


class TestStyleExtra(unittest.TestCase):
    def test_refine_and_hires_false(self):
        for value in ('False', 'false', 'FALSE', 'fAlSe'):
            with self.subTest(value=value):
                p = StableDiffusionProcessingTxt2Img(prompt='x', enable_hr=True, hr_force=True)
                styles.apply_styles_to_extra(p, styles.Style('test', extra=f'Refine: {value}, HiReS: {value}'))
                self.assertIs(p.enable_hr, False)
                self.assertIs(p.hr_force, False)

    def test_save_to_dirs_boolean(self):
        for value, expected in (('False', False), ('fAlSe', False), ('True', True), ('tRuE', True)):
            with self.subTest(value=value), patch.dict(shared.opts.data, save_to_dirs=not expected):
                p = StableDiffusionProcessingTxt2Img(prompt='x')
                styles.apply_styles_to_extra(p, styles.Style('test', extra=f'save_to_dirs: {value}'))
                self.assertIs(shared.opts.data['save_to_dirs'], expected)

    def test_refine_and_hires_true(self):
        p = StableDiffusionProcessingTxt2Img(prompt='x', enable_hr=False, hr_force=False)
        styles.apply_styles_to_extra(p, styles.Style('test', extra='Refine: True, Hires: tRuE'))
        self.assertIs(p.enable_hr, True)
        self.assertIs(p.hr_force, True)

    def test_numbers_and_style_wildcard(self):
        for size in ('1152x864', '1152X864'):
            with self.subTest(size=size):
                p = StableDiffusionProcessingTxt2Img(prompt='x', steps=20, cfg_scale=7.0, width=512, height=512)
                style = styles.Style('test', extra='Steps: 30, CFG scale: 5.5, Size: {size}', wildcards=f'{{size}}={size}')
                styles.apply_styles_to_extra(p, style)
                self.assertEqual((p.steps, p.cfg_scale, p.width, p.height), (30, 5.5, 1152, 864))

    def test_unset_boolean_field(self):
        p = StableDiffusionProcessingTxt2Img(prompt='x')
        styles.apply_styles_to_extra(p, styles.Style('test', extra='samples_save: fAlSe'))
        self.assertIs(p.samples_save, False)

    def test_boolean_spelling_in_string_option(self):
        with patch.dict(shared.opts.data, grid_background='#000000'):
            p = StableDiffusionProcessingTxt2Img(prompt='x')
            styles.apply_styles_to_extra(p, styles.Style('test', extra='grid_background: True'))
            self.assertEqual(shared.opts.data['grid_background'], 'true')

    def test_output_folder_stays_inside_the_allowed_folders(self):
        with tempfile.TemporaryDirectory() as root, patch.object(shared, 'demo', None):
            root = root.replace('\\', '/')
            with patch.dict(shared.opts.data, outdir_samples='', outdir_txt2img_samples=f'{root}/images'):
                for key in ('outpath_samples', 'Outpath grids'):
                    attribute = key.lower().replace(' ', '_')
                    for folder, expected in ((f'{root}/images/cats', f'{root}/images/cats'), (f'{root}/other', 'before'), (f'{root}/images/../other', 'before')):
                        with self.subTest(key=key, folder=folder):
                            p = StableDiffusionProcessingTxt2Img(prompt='x')
                            setattr(p, attribute, 'before')
                            styles.apply_styles_to_extra(p, styles.Style('test', extra=f'{key}: "{folder}", Steps: 30'))
                            self.assertEqual((getattr(p, attribute), p.steps), (expected, 30))

    def test_restricted_options_are_left_out(self):
        values = {'outdir_init_images': 'before', 'samples_filename_pattern': '[seq]', 'allowed_paths': '', 'browser_folders': '', 'openai_endpoint': '', 'save_init_img': False}
        with patch.dict(shared.opts.data, values):
            p = StableDiffusionProcessingTxt2Img(prompt='x')
            styles.apply_styles_to_extra(p, styles.Style('test', extra='outdir_init_images: other, samples_filename_pattern: [seed], allowed_paths: /, browser_folders: /, openai_endpoint: "http://other", save_init_img: True'))
            self.assertEqual({k: shared.opts.data[k] for k in values}, {**values, 'save_init_img': True})

    def test_options_of_the_app_itself_are_left_out(self):
        """A style can come from someone else and what it sets is saved with the settings: the address, folders, keys, downloads, extensions and interface of the app stay as they are."""
        extra = {
            'server_listen': 'true', 'server_rate_limit': '0', 'subpath': '"\\"><img src=x>"', 'ui_disabled': 'settings', 'offload_sep': '"<img src=x>"', 'font': 'other.ttf',
            'huggingface_token': 'other', 'openai_api_key': 'other', 'google_location_id': 'other.example/', 'huggingface_mirror': 'HF-Mirror', 'model_h1_llama_repo': 'other/repo',
            'civitai_save_subfolder_enabled': 'true', 'civitai_save_subfolder': '../../other', 'civitai_discard_hash_mismatch': 'false', 'disable_all_extensions': 'all', 'disabled_extensions': 'none',
            'scheduler_start': '"00:00"', 'scheduler_end': '"00:00"',
        }
        before = {k: shared.opts.data.get(k, None) for k in extra}
        with patch.dict(shared.opts.data):
            for k, v in extra.items():
                with self.subTest(option=k):
                    p = StableDiffusionProcessingTxt2Img(prompt='x')
                    styles.apply_styles_to_extra(p, styles.Style('test', extra=f'Steps: 30, {k}: {v}'))
                    self.assertEqual((shared.opts.data.get(k, None), p.steps), (before[k], 30))

    def test_settings_of_the_image_are_taken(self):
        extra = {'save_to_dirs': ('true', True), 'image_background': ('#ffffff', '#ffffff'), 'upscaler_tile_size': ('256', 256), 'diffusers_vae_tiling': ('true', True), 'lora_stack_mode': ('sum', 'sum'), 'detailer_merge': ('true', True)}
        for k, (text, value) in extra.items():
            with self.subTest(option=k), patch.dict(shared.opts.data):
                p = StableDiffusionProcessingTxt2Img(prompt='x')
                styles.apply_styles_to_extra(p, styles.Style('test', extra=f'Steps: 30, {k}: {text}'))
                self.assertEqual(getattr(p, k) if hasattr(p, k) else shared.opts.data[k], value)

    def test_detailer_model_is_one_the_app_lists(self):
        """A name with an owner is a repository, and the loaders of some models run its code."""
        listed = SimpleNamespace(list={'face-yolo8n': 'url', 'hand_yolov8n': 'url', 'Florence-2-base-ft': 'Florence-2-base-ft'})
        with patch.object(shared, 'detailer', listed):
            for text, names in (('face-yolo8n', ['face-yolo8n']), ('[face-yolo8n]', ['face-yolo8n']), ('"face-yolo8n, hand_yolov8n"', ['face-yolo8n', 'hand_yolov8n']), ('"[face-yolo8n:conf=0.4, Florence-2-base-ft]"', ['face-yolo8n:conf=0.4', 'Florence-2-base-ft']),
                                ('other/Florence-2-base-ft', None), ('"face-yolo8n, other/Rex-Omni"', None), ('unknown', None)):
                with self.subTest(field='detailer_models', text=text):
                    p = StableDiffusionProcessingTxt2Img(prompt='x')
                    styles.apply_styles_to_extra(p, styles.Style('test', extra=f'Steps: 30, Detailer models: {text}'))
                    self.assertEqual((p.detailer_models, p.steps), (names, 30))
                with self.subTest(field='detailer_args', text=text), patch.dict(shared.opts.data, detailer_args='before'):
                    text = text.replace('[', '').replace(']', '')
                    p = StableDiffusionProcessingTxt2Img(prompt='x')
                    styles.apply_styles_to_extra(p, styles.Style('test', extra=f'Steps: 30, Detailer args: {text}'))
                    self.assertEqual(shared.opts.data['detailer_args'], text.strip('"') if names is not None else 'before')

    def test_text_of_an_image_is_taken_as_parameters(self):
        """The parameters can be the text of an image, whose names can also be those of methods and lists of the request."""
        p = StableDiffusionProcessingTxt2Img(prompt='x', styles=['test'])
        text = 'Steps: 30, Size: 1152x864, Sampler: Euler a, CFG scale: 5.5, Seed: 12, Comment: "made by hand, twice", Styles: test, Init: 1, Script args: x, Override settings: x, Extra generation params: x, Clip skip: 2'
        styles.apply_styles_to_extra(p, styles.Style('test', extra=text))
        self.assertEqual((p.steps, p.width, p.height, p.sampler_name, p.cfg_scale, p.seed, p.styles), (30, 1152, 864, 'Euler a', 5.5, 12, ['test']))
        self.assertTrue(callable(p.comment) and callable(p.init))
        self.assertEqual((p.override_settings, p.script_args), ({}, []))

    def test_value_that_does_not_fit_is_left_out(self):
        """One wrong value does not fail the request, and an option does not keep a value of another type."""
        with patch.dict(shared.opts.data, n_rows=-1, upscaler_tile_overlap=8):
            p = StableDiffusionProcessingTxt2Img(prompt='x', steps=20)
            styles.apply_styles_to_extra(p, styles.Style('test', extra='Steps: many, CFG scale: 5.5, Sd model: x, detailer_conf: high, n_rows: few, upscaler_tile_overlap: 16'))
            self.assertEqual((p.steps, p.cfg_scale, p.detailer_conf, shared.opts.data['n_rows'], shared.opts.data['upscaler_tile_overlap']), (20, 5.5, None, -1, 16))

    def test_number_that_json_cannot_hold_is_left_out(self):
        """The settings are sent as json, and the page does not start when they hold NaN or Infinity."""
        before = {'fb_threshold': 0.07, 'lora_stack_density': 0.5, 'upscaler_tile_overlap': 8, 'schedulers_shift': 3}
        for text in ('nan', 'NaN', 'inf', '-inf', '1e999', '-1e999'):
            with self.subTest(text=text), patch.dict(shared.opts.data, before):
                p = StableDiffusionProcessingTxt2Img(prompt='x', steps=20, cfg_scale=7.0, width=512)
                styles.apply_styles_to_extra(p, styles.Style('test', extra=', '.join(f'{k}: {text}' for k in (*before, 'Steps', 'CFG scale', 'Width')) + ', Seed: 12'))
                self.assertEqual({k: shared.opts.data[k] for k in before}, before)
                self.assertEqual((p.steps, p.cfg_scale, p.width, p.schedulers_shift, p.seed), (20, 7.0, 512, None, 12))

    def test_option_takes_only_what_it_offers(self):
        """Any other value can be html for the page or a repository whose code is run, and it would stay set."""
        html = '"cover\'><img src=x onerror=alert(1)>"'
        values = {
            'extra_networks_card_fit': ('cover', {'contain': 'contain', 'FILL': 'fill'}, [html, 'other']),
            'sd_text_encoder': ('Default', {'mine': 'mine', 'None': 'None', 'none': 'None'}, ['other/repo', html]),
            'sd_unet': ('Default', {'mine': 'mine', 'None': 'None', 'NONE': 'None'}, ['other/repo', html]),
            'sd_vae': ('Automatic', {'mine.safetensors': 'mine.safetensors', 'mine': 'mine', 'default': 'Default', 'None': 'None', 'none': 'None'}, ['other', html]),
            'sdp_options': (['Math'], {'"Flash, Memory"': ['Flash', 'Memory'], '[Flash]': ['Flash']}, ['"Flash, other"', html]),
            'caption_vlm_prompt': ('before', {'"describe the dog"': 'describe the dog', 'none': 'none'}, []), # takes a text of its own
        }
        for k, (before, taken, left_out) in values.items():
            for text, value in [*taken.items(), *[(text, before) for text in left_out]]:
                with self.subTest(option=k, text=text), patch.dict(shared.opts.data, {k: before}), patch.dict(model_te.te_dict, {'mine': 'te'}), patch.dict(sd_unet.unet_dict, {'mine': 'unet'}), patch.dict(styles.sd_vae.vae_dict, {'mine.safetensors': 'vae'}), \
                     patch.object(styles.sd_vae, 'reload_vae_weights'):
                    p = StableDiffusionProcessingTxt2Img(prompt='x')
                    styles.apply_styles_to_extra(p, styles.Style('test', extra=f'Steps: 30, {k}: {text}'))
                    self.assertEqual((shared.opts.data[k], p.steps), (value, 30))

    def test_text_encoder_outside_the_list_is_one_that_is_here(self):
        """The setting also takes a file and a repository. One that was not downloaded before can be of anyone, and some loaders run its code."""
        with tempfile.TemporaryDirectory() as folder:
            folder = folder.replace('\\', '/')
            for name in ('own.gguf', 'own.safetensors', 'own.py'):
                with open(f'{folder}/{name}', 'wb') as f:
                    f.write(b'x')
            os.makedirs(f'{folder}/cache/models--maker--encoder')
            taken = ['maker/encoder', 'maker/encoder/text_encoder', f'{folder}/own.gguf', f'{folder}/own.safetensors']
            left_out = ['maker/other', 'other/encoder', 'encoder', '../maker/encoder', 'maker/encoder/../../other', 'maker/encoder/', f'{folder}/own.py', f'{folder}/other.gguf', folder]
            for name in [*taken, *left_out]:
                with self.subTest(name=name), patch.dict(shared.opts.data, sd_text_encoder='Default', hfcache_dir=f'{folder}/cache'):
                    p = StableDiffusionProcessingTxt2Img(prompt='x')
                    styles.apply_styles_to_extra(p, styles.Style('test', extra=f'Steps: 30, TE: "{name}"'))
                    self.assertEqual((shared.opts.data['sd_text_encoder'], p.steps), (name if name in taken else 'Default', 30))

    def test_image_format_is_one_that_can_be_saved(self):
        for field in ('samples_format', 'grid_format'):
            for text, value in (('png', 'png'), ('WEBP', 'webp'), ('bmp', 'bmp'), ('exr', 'exr'), ('html', None), ('svg', None), ('psd', None), ('png/../../a.html', None)):
                with self.subTest(field=field, text=text):
                    p = StableDiffusionProcessingTxt2Img(prompt='x')
                    styles.apply_styles_to_extra(p, styles.Style('test', extra=f'Steps: 30, {field}: {text}'))
                    self.assertEqual((getattr(p, field), p.steps), (value, 30))

    def test_values_take_the_type_of_the_option(self):
        options = {'sdp_options': (['Math'], '"Flash, Memory"', ['Flash', 'Memory']), 'schedulers_shift': (None, '2.5', 2.5), 'image_quality': (None, '80', 80), 'font_color': ('#FFFFFF', '123456', '123456'), 'mask_apply_overlay': (None, 'no', False),
                   'save_to_dirs': (True, 'off', False), 'image_advanced': (False, 'yes', True)}
        for k, (before, text, value) in options.items():
            with self.subTest(option=k), patch.dict(shared.opts.data, {} if before is None else {k: before}):
                p = StableDiffusionProcessingTxt2Img(prompt='x')
                styles.apply_styles_to_extra(p, styles.Style('test', extra=f'Steps: 30, {k}: {text}'))
                result = getattr(p, k) if hasattr(p, k) else shared.opts.data[k]
                self.assertEqual((result, type(result)), (value, type(value)))

    def test_recovered_scheduler_and_repeated_steps(self):
        p = StableDiffusionProcessingTxt2Img(prompt='x')
        style = styles.Style('test', extra='schedulers_beta_schedule: LINEAR, STEPS: 10, steps: 20, STEPS: 30')
        styles.apply_styles_to_extra(p, style)
        self.assertEqual((p.schedulers_beta_schedule, p.steps), ('linear', 30))

    def test_recovered_model_reloads_once(self):
        p = StableDiffusionProcessingTxt2Img(prompt='x')
        with patch.dict(shared.opts.data), patch.dict(sd_checkpoint.checkpoint_aliases, {'second': SimpleNamespace(path='second.safetensors')}), patch.object(styles.sd_models, 'reload_model_weights') as reload_model:
            styles.apply_styles_to_extra(p, styles.Style('test', extra='Model: first, Steps: 30, MODEL: second'))
            self.assertEqual(shared.opts.data['sd_model_checkpoint'], 'second')
            reload_model.assert_called_once_with()

    def test_model_is_one_the_app_lists(self):
        listed = {'1.5': SimpleNamespace(path='1.5.safetensors'), 'mine': SimpleNamespace(path='mine.safetensors')}
        reference = {'Curated': {'path': 'huggingface/maker/curated'}, 'Variant': {'path': 'maker/variant', 'subfolder': 'small'}}
        with tempfile.TemporaryDirectory() as folder:
            outside = os.path.join(folder, 'outside.safetensors').replace('\\', '/')
            with open(outside, 'wb') as f:
                f.write(b'x')
            downloaded = [{'name': name, 'friendly': f'models/Diffusers/{name}', 'path': f'models/Diffusers/models--{name.replace("/", "--")}/snapshots/1', 'hash': '1'} for name in ('maker/own', 'maker/variant')]
            listed.update({repo['path']: SimpleNamespace(path=repo['path'], title=f'Diffusers/{repo["name"]} [1]') for repo in downloaded})
            listed.update({'Diffusers/maker/own [1]': listed[downloaded[0]['path']]})
            taken = { # name in the style: name by which the app finds it, also when it may not look on the hub
                'mine': 'mine', '1.5': '1.5', 'huggingface/maker/curated': 'huggingface/maker/curated', 'maker/curated': 'huggingface/maker/curated',
                'maker/variant': 'maker/variant', 'maker/variant+small': 'maker/variant+small', 'huggingface/maker/variant': 'maker/variant', 'https://huggingface.co/maker/variant+small': 'maker/variant+small',
                'maker/own': 'Diffusers/maker/own [1]', 'huggingface/maker/own': 'Diffusers/maker/own [1]', 'https://huggingface.co/maker/own': 'Diffusers/maker/own [1]', 'models/Diffusers/maker/own': 'Diffusers/maker/own [1]',
            }
            left_out = ['huggingface/other/repo', 'https://huggingface.co/other/repo', 'other/repo', 'other/repo/folder', 'maker/own-other', 'maker', 'huggingface/', 'https://civitai.com/api/download/models/1', outside, 'unknown']
            for key, option in (('Model', 'sd_model_checkpoint'), ('sd_model_refiner', 'sd_model_refiner')):
                for name in [*taken, *left_out]:
                    with self.subTest(key=key, name=name), patch.dict(shared.opts.data, {option: 'before', 'sd_checkpoint_autodownload': False}), patch.dict(sd_checkpoint.checkpoint_aliases, listed), \
                         patch.object(shared, 'reference_models', reference), patch.object(modelloader, 'diffuser_repos', downloaded), patch.object(modelloader, 'hf_login'), patch.object(modelloader, 'find_diffuser') as search, patch.object(styles.sd_models, 'reload_model_weights') as reload_model:
                        p = StableDiffusionProcessingTxt2Img(prompt='x')
                        styles.apply_styles_to_extra(p, styles.Style('test', extra=f'Steps: 30, {key}: "{name}"'))
                        self.assertEqual(shared.opts.data[option], taken.get(name, 'before'))
                        found = sd_checkpoint.get_closest_checkpoint_match(shared.opts.data[option]) if name in taken else None
                        self.assertEqual(found is not None, name in taken)
                        self.assertEqual(getattr(found, 'subfolder', None), 'small' if name in taken and 'variant' in name else None)
                        self.assertEqual(reload_model.call_count, 1 if name in taken and key == 'Model' else 0)
                        self.assertEqual(p.steps, 30)
                        search.assert_not_called()

    def test_refiner_can_be_turned_off(self):
        p = StableDiffusionProcessingTxt2Img(prompt='x')
        with patch.dict(shared.opts.data, sd_model_refiner='before'):
            styles.apply_styles_to_extra(p, styles.Style('test', extra='Steps: 30, sd_model_refiner: none'))
            self.assertEqual(shared.opts.data['sd_model_refiner'], 'None')


class TestStyleTemplates(unittest.TestCase):
    @staticmethod
    def apply_style(prompt, negative_prompt, style):
        db = styles.StyleDatabase.__new__(styles.StyleDatabase)
        db.no_style = styles.Style('None')
        db.styles = {
            'plain': styles.Style('plain', prompt='masterpiece', negative_prompt='blurry'),
            'cinematic': styles.Style('cinematic', prompt='cinematic, {prompt}, 4k', negative_prompt='noise, {prompt}'),
            'empty': styles.Style('empty'),
            'negative-only': styles.Style('negative-only', negative_prompt='blurry'),
        }
        p = StableDiffusionProcessingTxt2Img(prompt=prompt, negative_prompt=negative_prompt, styles=[style], seed=1234)
        generated = db.apply_styles_to_prompts([prompt], [negative_prompt], p.styles, [p.seed], p=p)
        return p, generated

    def assert_templates(self, p, positive, negative):
        with self.subTest(field='Template'):
            self.assertEqual(p.all_templates, [positive])
        with self.subTest(field='Negative template'):
            self.assertEqual(p.all_negative_templates, [negative])

    def test_plain_style_separates_templates(self):
        p, _ = self.apply_style('a cat', 'ugly', 'plain')
        self.assert_templates(p, 'a cat, masterpiece', 'ugly, blurry')

    def test_template_reuses_trailing_comma(self):
        p, _ = self.apply_style('a cat,', 'ugly,\t', 'plain')
        self.assert_templates(p, 'a cat, masterpiece', 'ugly, blurry')

    def test_template_keeps_literal_placeholder(self):
        p, _ = self.apply_style('a cat', 'ugly', 'cinematic')
        self.assert_templates(p, 'a cat, cinematic, {prompt}, 4k', 'ugly, noise, {prompt}')

    def test_empty_original_has_no_separator(self):
        p, _ = self.apply_style('', '', 'plain')
        self.assert_templates(p, 'masterpiece', 'blurry')

    def test_empty_style_keeps_original_templates(self):
        p, _ = self.apply_style(' a cat ', 'ugly, ', 'empty')
        self.assert_templates(p, ' a cat ', 'ugly, ')

    def test_negative_only_style_preserves_whitespace(self):
        p, _ = self.apply_style(' a cat ', ' ugly ', 'negative-only')
        self.assert_templates(p, ' a cat ', ' ugly, blurry')

    def test_generated_prompts_are_unchanged(self):
        cases = [
            ('plain', 'a cat, masterpiece', 'ugly, blurry'),
            ('cinematic', 'cinematic, a cat, 4k', 'noise, ugly'),
        ]
        for style, positive, negative in cases:
            with self.subTest(style=style):
                _, generated = self.apply_style('a cat', 'ugly', style)
                self.assertEqual(generated, ([positive], [negative]))


if __name__ == '__main__':
    unittest.main()
