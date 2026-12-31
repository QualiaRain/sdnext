from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
import torch

from modules import progress, scheduler, sd_offload, sd_offload_aux, sd_offload_group
from modules.call_queue import SideJob
from modules.caption import openclip, vqa


class TestProgressTask(unittest.TestCase):
    def test_tracked_task_finishes_after_success(self):
        with patch.object(progress, 'start_task') as start, patch.object(progress, 'finish_task') as finish:
            result = progress.run_tracked_task('task(test)', 'Test', lambda: 'done')

        self.assertEqual(result, 'done')
        start.assert_called_once_with('task(test)', job_name='Test')
        finish.assert_called_once_with('task(test)')

    def test_tracked_task_finishes_after_exception(self):
        def fail():
            raise RuntimeError('failed')

        with patch.object(progress, 'start_task') as start, patch.object(progress, 'finish_task') as finish:
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                progress.run_tracked_task('task(test)', 'Test', fail)

        start.assert_called_once_with('task(test)', job_name='Test')
        finish.assert_called_once_with('task(test)')

    def test_finish_task_logs_duration_to_two_decimal_places(self):
        with patch.object(progress.time, 'time', side_effect=[1.0, 3.45678]), \
                patch.object(progress.log, 'debug') as debug:
            progress.start_task('task(test-log)', job_name='Test')
            progress.finish_task('task(test-log)')

        debug.assert_called_with('Task: end id=task(test-log) name="Test" time=2.46')

    def test_nested_tracked_task_reuses_outer_lifecycle(self):
        def nested():
            return progress.run_tracked_task('task(inner)', 'Inner', lambda: 'done')

        with patch.object(progress, 'start_task') as start, patch.object(progress, 'finish_task') as finish:
            result = progress.run_tracked_task('task(outer)', 'Outer', nested)

        self.assertEqual(result, 'done')
        start.assert_called_once_with('task(outer)', job_name='Outer')
        finish.assert_called_once_with('task(outer)')

    def test_progress_names_the_task_after_a_nested_job_ended(self):
        state = progress.shared.state
        request = progress.ProgressRequest(id_task='task(test-job)')
        with patch.object(progress, 'task_id', None), patch.object(progress, 'task_name', None), patch.object(progress, 'finished_tasks', []):
            progress.start_task('task(test-job)', job_name='Text')
            outer = state.begin('Inference')
            self.assertEqual(progress.api_progress(request).job, 'Inference')
            nested = state.begin('TE Encode')
            self.assertEqual(progress.api_progress(request).job, 'TE Encode')
            state.end(nested)
            self.assertEqual(progress.api_progress(request).job, 'Text')
            state.end(outer)
            progress.finish_task('task(test-job)')

    def test_progress_of_a_task_beside_a_request_is_active(self):
        from modules import call_queue
        request = progress.ProgressRequest(id_task='task(test-beside)')
        with patch.object(progress, 'finished_tasks', []), patch.object(progress, 'task_id', 'task(test-request)'), patch.object(call_queue, 'beside_request', return_value=True):
            res = progress.run_tracked_task('task(test-beside)', 'Caption', progress.api_progress, request)
            self.assertEqual((res.active, res.completed, res.job, res.steps), (True, False, 'Caption', None)) # active, without the steps of the request
            res = progress.api_progress(request)
            self.assertEqual((res.active, res.completed), (False, True))
            self.assertEqual(progress.task_id, 'task(test-request)')
        self.assertEqual(progress._tracked_tasks, []) # pylint: disable=protected-access

    def test_control_click_closed_before_its_task_starts_is_not_queued(self):
        from modules import ui_control
        click = ui_control.generate_click_generator('task(test-close)', '', '', '')
        next(click) # 'Control: starting'
        self.assertIn('task(test-close)', progress.pending_tasks)
        click.close()
        self.assertNotIn('task(test-close)', progress.pending_tasks)

    def test_scheduled_control_starts_tracking_when_worker_executes(self):
        task = {'id': 42, 'mode': 'control'}
        with patch.object(scheduler, '_execute_control_task') as execute, \
                patch.object(progress, 'start_task') as start, \
                patch.object(progress, 'finish_task') as finish:
            scheduler._execute_task(task)

        execute.assert_called_once_with(task)
        start.assert_called_once_with('task(scheduler-42)', job_name='Scheduled Control')
        finish.assert_called_once_with('task(scheduler-42)')

    def test_scheduled_base_video_starts_tracking_when_worker_executes(self):
        task = {'id': 43, 'mode': 'video', 'parameters': {'video': {'surface': 'video'}}}
        with patch.object(scheduler, '_execute_video_task') as execute, \
                patch.object(progress, 'start_task') as start, \
                patch.object(progress, 'finish_task') as finish:
            scheduler._execute_task(task)

        execute.assert_called_once_with(task)
        start.assert_called_once_with('task(scheduler-43)', job_name='Scheduled Video')
        finish.assert_called_once_with('task(scheduler-43)')

    def test_clip_batch_ends_its_job_when_the_unload_fails(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / 'image.png'
            Image.new('RGB', (8, 8)).save(file)
            for failing in ('load_captioner', 'unload_clip_model'):
                with (
                    self.subTest(failing=failing),
                    patch.object(openclip, 'ci', SimpleNamespace(config=SimpleNamespace(quiet=True))),
                    patch.object(openclip, 'load_captioner'),
                    patch.object(openclip, 'unload_clip_model'),
                    patch.object(openclip, 'caption', return_value='a square'),
                    patch.object(openclip, failing, side_effect=RuntimeError('no memory')),
                ):
                    with self.assertRaisesRegex(RuntimeError, 'no memory'):
                        openclip.caption_batch([SimpleNamespace(name=str(file))], None, '', 'clip', 'blip', 'fast', False, False, False)
                    self.assertTrue(progress.shared.state.ended)
                    self.assertEqual(progress.shared.state.job_count, 0)

    def test_vlm_batch_ends_its_job_when_the_batch_or_the_offload_fails(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / 'image.png'
            Image.new('RGB', (8, 8)).save(file)
            for target, name in ((vqa.BatchWriter, 'close'), (vqa, 'offload_aux')):
                captioner = vqa.VQA()
                with (
                    self.subTest(failing=name),
                    patch.object(captioner, 'caption', return_value='a square'),
                    patch.object(target, name, side_effect=RuntimeError('no memory')),
                ):
                    with self.assertRaisesRegex(RuntimeError, 'no memory'):
                        captioner.batch('model', None, [SimpleNamespace(name=str(file))], None, '', '', '', True, False, False, False)
                    self.assertTrue(progress.shared.state.ended)
                    self.assertEqual(progress.shared.state.job_count, 0)

    def test_vlm_caption_ends_its_job_when_the_offload_fails(self):
        from modules.caption import joytag # pylint: disable=import-outside-toplevel
        name = next(name for name, repo in vqa.vlm_models.items() if 'joytag' in repo.lower())
        for error in (None, RuntimeError('no tags')): # the caption may have failed before
            captioner = vqa.VQA()
            captioner.model, captioner.loaded = object(), vqa.get_vlm_repo(name)
            with (
                self.subTest(error=error),
                patch.object(joytag, 'predict', return_value='a square', side_effect=error),
                patch.object(vqa, 'offload_aux', side_effect=RuntimeError('no memory')),
                patch('modules.call_queue.SideJob.end', autospec=True, side_effect=SideJob.end) as end,
            ):
                with self.assertRaisesRegex(RuntimeError, 'no memory'):
                    captioner.caption('describe', image=Image.new('RGB', (8, 8)), model_name=name, generation_kwargs={'max_tokens': 5})
                end.assert_called_once()
                self.assertTrue(progress.shared.state.ended)
                self.assertEqual(progress.shared.state.job_count, 0)
                self.assertIsNone(captioner._generation_overrides) # pylint: disable=protected-access

    def test_idle_offload_runs_after_timeout(self):
        model = object()
        shared = SimpleNamespace(opts=progress.shared.opts, sd_model=model, sd_loaded=True)
        with (
            patch.object(progress, 'task_id', None),
            patch.object(progress, 'task_end', 1.0),
            patch.object(progress, 'task_idle_offload', False),
            patch.object(progress, 'task_idle_unload', True),
            patch.object(progress, 'shared', shared),
            patch.object(progress.time, 'time', return_value=3.0),
            patch.dict(shared.opts.data, {'offload_timeout': 1, 'unload_timeout': -1}),
            patch.object(sd_offload, 'offload_all') as offload,
            patch.object(sd_offload_aux, 'offload_aux_all'),
        ):
            progress.check_idle()

            offload.assert_called_once_with(model, reason='idle')
            self.assertTrue(progress.task_idle_offload)

    def test_idle_offload_failure_is_reported_and_retried(self):
        shared = SimpleNamespace(opts=progress.shared.opts, sd_model=None, sd_loaded=True)
        with (
            patch.object(progress, 'task_id', None),
            patch.object(progress, 'task_end', 1.0),
            patch.object(progress, 'task_idle_offload', False),
            patch.object(progress, 'task_idle_unload', True),
            patch.object(progress, 'shared', shared),
            patch.object(progress.time, 'time', return_value=3.0),
            patch.dict(shared.opts.data, {'offload_timeout': 1, 'unload_timeout': -1}),
            patch.object(sd_offload, 'offload_all', side_effect=RuntimeError('move failed')),
            patch.object(progress.log, 'error') as error,
        ):
            progress.check_idle()

            self.assertFalse(progress.task_idle_offload)
            error.assert_called_once_with('Idle: offload failed: move failed')

    def test_idle_offload_runs_again_after_work_without_a_task(self):
        from modules import call_queue
        shared = SimpleNamespace(opts=progress.shared.opts, sd_model=None, sd_loaded=True)
        with (
            patch.object(progress, 'task_id', None),
            patch.object(progress, 'task_end', 1.0),
            patch.object(progress, 'task_idle_offload', True),
            patch.object(progress, 'task_idle_unload', True),
            patch.object(progress, 'shared', shared),
            patch.object(progress.time, 'time', return_value=3.0) as now,
            patch.dict(shared.opts.data, {'offload_timeout': 1, 'unload_timeout': -1}),
            patch.object(sd_offload, 'offload_all') as offload,
            patch.object(sd_offload_aux, 'offload_aux_all'),
        ):
            with patch.object(call_queue, 'is_locked', return_value=True): # a model load that starts no task
                progress.check_idle()
            now.return_value = 3.5
            progress.check_idle()
            offload.assert_not_called()
            now.return_value = 5.0
            progress.check_idle()
            offload.assert_called_once_with(None, reason='idle')

    def test_idle_balanced_offload_forces_all_modules(self):
        model = SimpleNamespace()
        with (
            patch.dict(progress.shared.opts.data, {'diffusers_offload_mode': 'balanced'}),
            patch.object(sd_offload, 'apply_balanced_offload') as apply,
            patch.object(sd_offload.devices, 'torch_gc'),
        ):
            sd_offload.offload_all(model, reason='test')

        apply.assert_called_once_with(model, force=True, silent=True)

    def test_idle_group_offload_installs_a_forward_hook_for_resident_modules(self):
        component = torch.nn.Linear(2, 2)
        component._supports_group_offloading = False
        pipe = SimpleNamespace(unet=component, _internal_dict={'unet': None})
        with (
            patch.dict(progress.shared.opts.data, {'diffusers_offload_mode': 'group'}),
            patch.object(sd_offload, 'offload_all_groups') as groups,
            patch.object(sd_offload, 'offload_ondemand') as ondemand,
            patch.object(component, 'to', wraps=component.to) as move,
            patch.object(sd_offload.devices, 'torch_gc'),
        ):
            sd_offload.offload_all(pipe, reason='test')

        groups.assert_called_once_with(pipe)
        ondemand.assert_called_once_with(pipe, reason='test', force=True)
        self.assertTrue(component.sdnext_ondemand)
        self.assertEqual(pipe.sdnext_ondemand_modules, ['unet'])
        move.assert_called_once_with(sd_offload.devices.cpu)

    def test_idle_model_offload_frees_hooks_and_excluded_modules(self):
        component = torch.nn.Linear(2, 2)
        free_hooks = Mock()
        pipe = SimpleNamespace(unet=component, _exclude_from_cpu_offload=['unet'], maybe_free_model_hooks=free_hooks)
        model = SimpleNamespace(has_accelerate=True)
        with (
            patch.dict(progress.shared.opts.data, {'diffusers_offload_mode': 'model'}),
            patch.object(sd_offload.sd_models, 'get_diffusers_task', return_value=sd_offload.sd_models.DiffusersTaskType.TEXT_2_IMAGE),
            patch.object(sd_offload, 'get_pipe_variants', return_value=[pipe]),
            patch.object(sd_offload, 'get_module_names', return_value=['unet']),
            patch.object(component, 'to', wraps=component.to) as move,
            patch.object(sd_offload.devices, 'torch_gc'),
        ):
            sd_offload.offload_all(model, reason='test')

        free_hooks.assert_called_once_with()
        move.assert_called_once_with(sd_offload.devices.cpu)

    def test_idle_sequential_offload_moves_excluded_modules(self):
        component = torch.nn.Linear(2, 2)
        pipe = SimpleNamespace(unet=component, _exclude_from_cpu_offload=['unet'])
        model = SimpleNamespace(has_accelerate=True)
        with (
            patch.dict(progress.shared.opts.data, {'diffusers_offload_mode': 'sequential'}),
            patch.object(sd_offload.sd_models, 'get_diffusers_task', return_value=sd_offload.sd_models.DiffusersTaskType.TEXT_2_IMAGE),
            patch.object(sd_offload, 'get_pipe_variants', return_value=[pipe]),
            patch.object(sd_offload, 'get_module_names', return_value=['unet']),
            patch.object(component, 'to', wraps=component.to) as move,
            patch.object(sd_offload.devices, 'torch_gc'),
        ):
            sd_offload.offload_all(model, reason='test')

        move.assert_called_once_with(sd_offload.devices.cpu)

    def test_idle_group_sweep_offloads_each_group_once(self):
        group = SimpleNamespace(offload_=Mock())
        hook = SimpleNamespace(group=group)
        registry = SimpleNamespace(get_hook=lambda _name: hook)
        component = torch.nn.Sequential(torch.nn.Linear(2, 2))
        for module in component.modules():
            module._diffusers_hook = registry
        pipe = SimpleNamespace(unet=component, _internal_dict={'unet': None})

        with patch.object(sd_offload_group.devices, 'torch_gc'):
            sd_offload_group.offload_all_groups(pipe)

        group.offload_.assert_called_once_with()

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required for device-transfer coverage')
    def test_idle_group_offload_reloads_a_resident_component(self):
        device = sd_offload_group.devices.device
        component = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.ReLU()).to(device)
        sample = torch.randn(1, 2, device=device)
        with torch.inference_mode():
            expected = component(sample)
        pipe = SimpleNamespace(unet=component, _internal_dict={'unet': None})

        with patch.dict(progress.shared.opts.data, {
            'diffusers_offload_mode': 'group',
            'group_offload_type': 'leaf_level',
            'group_offload_stream': False,
            'diffusers_offload_nonblocking': False,
        }):
            sd_offload.offload_all(pipe, reason='test')
            self.assertTrue(all(parameter.device.type == 'cpu' for parameter in component.parameters()))
            with torch.inference_mode():
                actual = component(sample)

        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual.device.type, device.type)
        self.assertTrue(all(parameter.device.type == 'cpu' for parameter in component.parameters()))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required for device-transfer coverage')
    def test_idle_group_offload_bridges_encode_and_decode(self):
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(2, 2)

            def encode(self, sample):
                return self.proj(sample)

            def decode(self, sample):
                return self.proj(sample)

        device = sd_offload_group.devices.device
        component = Encoder().to(device)
        sample = torch.randn(1, 2, device=device)
        with torch.inference_mode():
            expected = component.encode(sample)
        pipe = SimpleNamespace(vae=component, _internal_dict={'vae': None})

        with patch.dict(progress.shared.opts.data, {
            'diffusers_offload_mode': 'group',
            'group_offload_type': 'leaf_level',
            'group_offload_stream': False,
            'diffusers_offload_nonblocking': False,
        }):
            sd_offload.offload_all(pipe, reason='test')
            self.assertTrue(sd_offload_group.has_entry_bridge(component))
            self.assertTrue(all(parameter.device.type == 'cpu' for parameter in component.parameters()))
            with torch.inference_mode():
                actual = component.encode(sample)

        torch.testing.assert_close(actual, expected)
        sd_offload_group.offload_ondemand(pipe, reason='test')
        self.assertTrue(all(parameter.device.type == 'cpu' for parameter in component.parameters()))


if __name__ == '__main__':
    unittest.main()
