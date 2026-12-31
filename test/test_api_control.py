import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.exceptions import HTTPException

from modules import processing_helpers, scripts_manager, sd_samplers
from modules.api import control as control_api, helpers


class TestAPIControlScripts(unittest.TestCase):
    class Script:
        def __init__(self, name, alwayson=True, args_from=1, args_to=3):
            self.name = name
            self.alwayson = alwayson
            self.args_from = args_from
            self.args_to = args_to

        def title(self):
            return self.name

    def _runner(self, *scripts):
        return SimpleNamespace(scripts=list(scripts), initialize_scripts=Mock())

    def test_post_control_passes_named_alwayson_args_and_preserves_selectable_args(self):
        api = control_api.APIControl(threading.Lock())
        api.default_script_arg = [0, False, 0.5]
        runner = self._runner(self.Script('NudeNet'))
        request = control_api.ReqControl(
            script_name='selectable',
            script_args=[42],
            alwayson_scripts={'NudeNet': {'args': [True, 0.8]}},
        )

        with patch.object(scripts_manager, 'scripts_control', runner), \
                patch.object(api, 'prepare_face_module'), \
                patch.object(api, 'prepare_control'), \
                patch.object(api, 'prepare_xyz_grid'), \
                patch.object(api, 'prepare_ip_adapter', return_value={}), \
                patch.object(control_api.run, 'control_set') as set_control_args, \
                patch.object(control_api.run, 'control_run', return_value=[]) as run_control, \
                patch.object(control_api.shared.mem_mon, 'reset'), \
                patch.object(control_api.shared.state, 'begin', return_value='job'), \
                patch.object(control_api.shared.state, 'end'), \
                patch.object(control_api.shared.state, 'error', None), \
                patch('modules.ui_control.return_stats', return_value=''):
            api.post_control(request)

        self.assertEqual(set_control_args.call_args.args[0]['per_script_args'], {'NudeNet': [True, 0.8]})
        self.assertNotIn('alwayson_scripts', run_control.call_args.kwargs)
        self.assertEqual(run_control.call_args.kwargs['override_script_name'], 'selectable')
        self.assertEqual(run_control.call_args.kwargs['override_script_args'], [42])

    def test_missing_alwayson_values_use_defaults_without_named_overrides(self):
        api = control_api.APIControl(threading.Lock())
        api.default_script_arg = [0, False, 0.5]
        runner = self._runner(self.Script('NudeNet'))

        with patch.object(scripts_manager, 'scripts_control', runner):
            overrides = api.prepare_scripts(control_api.ReqControl())

        self.assertEqual(overrides, {})

    def test_unknown_and_selectable_scripts_are_rejected(self):
        api = control_api.APIControl(threading.Lock())
        api.default_script_arg = [0, False, 0.5]
        cases = (
            (self._runner(self.Script('NudeNet')), 'missing'),
            (self._runner(self.Script('Selectable', alwayson=False)), 'Selectable'),
        )

        for runner, name in cases:
            with self.subTest(script=name), patch.object(scripts_manager, 'scripts_control', runner):
                request = control_api.ReqControl(alwayson_scripts={name: {'args': [True, 0.8]}})
                with self.assertRaises(HTTPException) as error:
                    api.prepare_scripts(request)
                self.assertEqual(error.exception.status_code, 422)

    def test_xyz_field_becomes_alwayson_args_in_the_grid_ui_order(self):
        import inspect
        from scripts import xyz_grid
        api = control_api.APIControl(threading.Lock())
        request = control_api.ReqControl(script_name='selectable', script_args=[42], xyz={'x_type': 'Seed', 'x_values': '1,2', 'y_type': 'Steps', 'y_values': '3', 'include_images': True, 'draw_legend': False})

        api.prepare_xyz_grid(request)

        args = request.alwayson_scripts['xyz grid']['args']
        names = list(inspect.signature(xyz_grid.XYZGridScript.process).parameters)[2:] # after self and p
        self.assertEqual(len(args), len(names))
        named = dict(zip(names, args))
        self.assertEqual(
            {name: named[name] for name in ('enabled', 'x_type', 'x_values', 'y_type', 'y_values', 'z_type', 'z_values', 'csv_mode', 'draw_legend', 'no_fixed_seeds', 'include_grid', 'include_subgrids', 'include_images', 'create_video')},
            {'enabled': True, 'x_type': 'Seed', 'x_values': '1,2', 'y_type': 'Steps', 'y_values': '3', 'z_type': '', 'z_values': '', 'csv_mode': True, 'draw_legend': False, 'no_fixed_seeds': False, 'include_grid': True, 'include_subgrids': False, 'include_images': True, 'create_video': False},
        )
        self.assertEqual((request.script_name, request.script_args), ('selectable', [42]))
        self.assertFalse(hasattr(request, 'xyz'))

    def test_xyz_field_keeps_explicit_alwayson_grid_args(self):
        api = control_api.APIControl(threading.Lock())
        request = control_api.ReqControl(xyz={'x_type': 'Seed', 'x_values': '1,2'}, alwayson_scripts={'XYZ Grid': {'args': [True, 'Steps']}, 'NudeNet': {'args': [True]}})

        api.prepare_xyz_grid(request)

        self.assertEqual(request.alwayson_scripts, {'XYZ Grid': {'args': [True, 'Steps']}, 'NudeNet': {'args': [True]}})

    def test_request_without_xyz_is_left_alone(self):
        api = control_api.APIControl(threading.Lock())
        request = control_api.ReqControl(alwayson_scripts={'NudeNet': {'args': [True]}})

        api.prepare_xyz_grid(request)

        self.assertEqual(request.alwayson_scripts, {'NudeNet': {'args': [True]}})


class TestAPIControlSampler(unittest.TestCase):
    def test_sampler_name_is_found_as_in_the_other_endpoints(self):
        sd_samplers.list_samplers()
        for asked in ('Euler a', 'euler a', 'EULER A', 'UniPC', 'unipc', 'Default'):
            with self.subTest(asked=asked), patch.object(processing_helpers.log, 'warning') as warning:
                self.assertEqual(sd_samplers.samplers[processing_helpers.get_sampler_index(asked)].name, helpers.validate_sampler_name(asked))
                warning.assert_not_called()

    def test_unknown_sampler_runs_the_default_and_says_so(self):
        sd_samplers.list_samplers()
        with patch.object(processing_helpers.log, 'warning') as warning:
            self.assertEqual(sd_samplers.samplers[processing_helpers.get_sampler_index('nonsense')].name, 'Default')
        self.assertIn('nonsense', warning.call_args.args[0])

    def test_no_sampler_is_the_default(self):
        sd_samplers.list_samplers()
        for asked in ('', 'None', None):
            with self.subTest(asked=asked), patch.object(processing_helpers.log, 'warning') as warning:
                self.assertEqual(sd_samplers.samplers[processing_helpers.get_sampler_index(asked)].name, 'Default')
                warning.assert_not_called()


if __name__ == '__main__':
    unittest.main()
