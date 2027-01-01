import unittest
from unittest.mock import Mock, patch

from modules import shared
from modules.options import OptionInfo
from modules.options_handler import Options, cmd_opts


class TestOptionsFreeze(unittest.TestCase):
    callback: Mock
    opts: Options

    def setUp(self):
        self.callback = Mock()
        self.enterContext(patch.object(cmd_opts, 'freeze', False))
        info = OptionInfo('jpg', 'Image file format', onchange=self.callback)
        with patch.object(Options, 'load'):
            self.opts = Options({'samples_format': info})

    def test_frozen_write_is_rejected(self):
        with patch.object(cmd_opts, 'freeze', True):
            updated = self.opts.set('samples_format', 'png')

        self.assertEqual(self.opts.samples_format, 'jpg')
        self.assertFalse(updated)
        self.callback.assert_not_called()

    def test_writable_write_runs_callback(self):
        self.assertTrue(self.opts.set('samples_format', 'png'))
        self.assertEqual(self.opts.samples_format, 'png')
        self.callback.assert_called_once_with()

    def test_noop_skips_callback(self):
        self.assertFalse(self.opts.set('samples_format', 'jpg'))
        self.assertEqual(self.opts.samples_format, 'jpg')
        self.callback.assert_not_called()

    def test_forced_writable_noop_runs_callback(self):
        self.assertTrue(self.opts.set('samples_format', 'jpg', force=True))
        self.assertEqual(self.opts.samples_format, 'jpg')
        self.callback.assert_called_once_with()

    def test_every_output_folder_is_restricted(self):
        folders = {key for key, info in shared.opts.data_labels.items() if key.startswith('outdir_') and info.folder}
        self.assertIn('outdir_samples', folders)
        self.assertEqual(folders - shared.restricted_opts, set())

    def test_request_override_cannot_name_the_metadata_file(self):
        from modules.processing_class import StableDiffusionProcessing
        p = StableDiffusionProcessing(override_settings={'save_log_fn': 'other.json', 'save_txt': True})
        self.assertEqual(p.override_settings, {'save_txt': True})
        with patch.object(cmd_opts, 'hide_ui_dir_config', False), patch.dict(shared.opts.data, save_log_fn=''):
            self.assertTrue(shared.opts.set('save_log_fn', 'other.json')) # the settings page still sets it

    def test_restricted_request_override_is_logged_by_name(self):
        from modules.processing_class import StableDiffusionProcessing
        with patch.object(shared.log, 'warning') as warning:
            p = StableDiffusionProcessing(override_settings={'outdir_samples': '/private', 'jpeg_quality': 80})
            StableDiffusionProcessing(override_settings={'jpeg_quality': 80})
        self.assertEqual(p.override_settings, {'jpeg_quality': 80})
        self.assertEqual([call.args[0] for call in warning.call_args_list if 'Override' in call.args[0]], ["Override: options=['outdir_samples'] restricted"]) # without the value

    def test_request_override_cannot_replace_an_attribute_of_the_options(self):
        from modules.processing_class import StableDiffusionProcessing
        overrides = {'filename': 'other.json', 'secretsfn': 'other.json', 'data': {}, 'secrets': {}, 'save': None, 'clip_skip': 2, 'samples_format': 'png'}
        p = StableDiffusionProcessing(override_settings=overrides)
        self.assertEqual(p.override_settings, {'clip_skip': 2, 'samples_format': 'png'})

    def test_request_override_cannot_name_a_folder(self):
        from modules.api.helpers import validate_extra
        from modules.processing_class import StableDiffusionProcessing
        folders = {key: 'other' for key, info in shared.opts.data_labels.items() if info.folder}
        self.assertLessEqual({'wildcards_dir', 'allowed_paths', 'lora_dir'}, set(folders))
        overrides = {**folders, 'browser_folders': 'other', 'clip_skip': 2, 'samples_format': 'png'}
        with patch.dict(shared.opts.data_labels, added_later=OptionInfo('', 'Folder of an extension', folder=True)):
            overrides['added_later'] = 'other'
            for kept in (StableDiffusionProcessing(override_settings=overrides).override_settings, validate_extra({'override_settings': overrides})['override_settings']):
                self.assertEqual(kept, {'clip_skip': 2, 'samples_format': 'png'})
        with patch.object(cmd_opts, 'hide_ui_dir_config', True), patch.dict(shared.opts.data, wildcards_dir='', browser_folders=''): # the settings page still sets them, as before
            self.assertTrue(shared.opts.set('browser_folders', 'other'))
            self.assertFalse(shared.opts.refused('wildcards_dir'))

    def test_address_of_a_stored_key_is_restricted(self):
        from modules.processing_class import StableDiffusionProcessing
        p = StableDiffusionProcessing(override_settings={'openai_endpoint': 'http://other', 'openai_model': 'name'})
        self.assertEqual(p.override_settings, {'openai_model': 'name'})
        with patch.object(cmd_opts, 'hide_ui_dir_config', True), patch.dict(shared.opts.data, openai_endpoint=''):
            self.assertTrue(shared.opts.set('openai_endpoint', 'http://localhost:1234')) # the settings page still sets it

    def test_custom_pipeline_code_is_restricted(self):
        from modules.processing_class import StableDiffusionProcessing
        p = StableDiffusionProcessing(override_settings={'diffusers_pipeline': 'Custom Diffusers Pipeline', 'custom_diffusers_pipeline': 'name'})
        self.assertEqual(p.override_settings, {'diffusers_pipeline': 'Custom Diffusers Pipeline'})
        with patch.object(cmd_opts, 'hide_ui_dir_config', True), patch.dict(shared.opts.data, custom_diffusers_pipeline=''):
            self.assertTrue(shared.opts.set('custom_diffusers_pipeline', 'name')) # the settings page still sets it

    def test_pasted_settings_are_not_restricted(self):
        from modules.infotext import mapping
        self.assertEqual([name for _, name in mapping if shared.is_restricted_override(name)], [])

    def test_forced_frozen_noop_is_rejected(self):
        with patch.object(cmd_opts, 'freeze', True):
            updated = self.opts.set('samples_format', 'jpg', force=True)

        self.assertEqual(self.opts.samples_format, 'jpg')
        self.assertFalse(updated)
        self.callback.assert_not_called()


if __name__ == '__main__':
    unittest.main()
