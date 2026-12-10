#!/usr/bin/env python
"""
Offline tests for a stop or skip that lands while a VAE encode, a latent upscale or a VAE decode runs.

A stop (interrupt) or a skip sets a flag that ``vae_encode`` and ``vae_decode`` read, and they return nothing then. These tests
check what is around that:

- ``vae_encode`` ends its 'VAE Encode' job when it returns nothing: after a stop or a skip, and for a model without a VAE
- ``vae_decode`` leaves no 'VAE Decode' job open when the latent unpack of the model raises
- ``resize_image`` with a latent upscaler on an image: a stop or skip during the encode or during the upscale gives the image
  resampled to the asked size, where it raised before; without a stop the result is the decoded latent upscale, and a model
  without a VAE fails the resize, as before

A stop is made the way a click on Stop makes it: the flag is set right after a named job begins. The VAE is a few random weights
on a pipeline stub installed as ``shared.sd_model``. No model, no running server required.

Usage:
    python test/test-vae-stop.py
"""

import os
import sys
import time
from types import SimpleNamespace

script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, script_dir)
os.chdir(script_dir)

os.environ['SD_INSTALL_QUIET'] = '1'

# Bootstrap cmd_args before any module that pulls in shared.py.
import modules.cmd_args  # pylint: disable=wrong-import-position
import installer  # pylint: disable=wrong-import-position
orig_argv = sys.argv
sys.argv = [sys.argv[0]]
try:
    modules.cmd_args.parse_args()
finally:
    sys.argv = orig_argv
installer.add_args(modules.cmd_args.parser)
modules.cmd_args.parsed, _ = modules.cmd_args.parser.parse_known_args([])

import torch                                                    # pylint: disable=wrong-import-position
from PIL import Image                                           # pylint: disable=wrong-import-position
from diffusers import AutoencoderKL                             # pylint: disable=wrong-import-position
from diffusers.image_processor import VaeImageProcessor         # pylint: disable=wrong-import-position
from modules import shared, processing_vae                      # pylint: disable=wrong-import-position
from modules.image.resize import resize_image                   # pylint: disable=wrong-import-position
from modules.upscaler_simple import UpscalerLatent              # pylint: disable=wrong-import-position
from modules.modeldata import model_data                        # pylint: disable=wrong-import-position
from modules.errors import log                                  # pylint: disable=wrong-import-position

results: dict[str, dict] = {}


def category(name: str):
    if name not in results:
        results[name] = {'passed': 0, 'failed': 0, 'skipped': 0, 'tests': []}
    return name


def record(cat: str, status: str, name: str, detail: str = ''):
    results[cat][{'PASS': 'passed', 'FAIL': 'failed', 'SKIP': 'skipped'}[status]] += 1
    results[cat]['tests'].append((status, name))
    msg = f'  {status}: {name}'
    if detail:
        msg += f' ({detail})'
    if status == 'PASS':
        log.info(msg)
    elif status == 'SKIP':
        log.warning(msg)
    else:
        log.error(msg)


def run_test(cat: str, fn):
    name = fn.__name__
    try:
        ok = fn()
        if isinstance(ok, str):
            record(cat, 'SKIP', name, ok)
        else:
            record(cat, 'FAIL' if ok is False else 'PASS', name)
    except AssertionError as e:
        record(cat, 'FAIL', name, str(e))
    except Exception as e:  # pylint: disable=broad-except
        record(cat, 'FAIL', name, f'exception: {type(e).__name__}: {e}')


class Jobs:
    """Records the jobs begun and not ended while active, and sets the stop or skip flag right after the job ``stop_after`` begins."""

    def __init__(self, stop_after: str | None = None, action: str = 'interrupt'):
        self.stop_after, self.action = stop_after, action
        self.open: dict[str, str] = {}
        self.begun: list[str] = []
        self.orig_begin, self.orig_end = None, None

    def __enter__(self):
        self.orig_begin, self.orig_end = shared.state.begin, shared.state.end

        def begin(title='', *args, **kwargs):
            jobid = self.orig_begin(title, *args, **kwargs)
            self.open[jobid] = title
            self.begun.append(title)
            if title == self.stop_after:
                if self.action == 'skip':
                    shared.state.skip()
                else:
                    shared.state.interrupt()
            return jobid

        def end(task_id=None, *args, **kwargs):
            self.open.pop(task_id, None)
            return self.orig_end(task_id, *args, **kwargs)

        shared.state.begin, shared.state.end = begin, end
        return self

    def __exit__(self, *exc):
        shared.state.begin, shared.state.end = self.orig_begin, self.orig_end
        shared.state.interrupted, shared.state.skipped = False, False
        return False


def tiny_vae():
    torch.manual_seed(1)
    vae = AutoencoderKL(block_out_channels=(8,), layers_per_block=1, latent_channels=4, norm_num_groups=4, sample_size=16)
    return vae.eval().requires_grad_(False)


def with_model(pipe, call):
    """Run ``call`` with ``pipe`` as ``shared.sd_model`` and the latent upscalers listed; returns the result or the exception."""
    saved_model, saved_upscalers = model_data.sd_model, shared.sd_upscalers
    saved_offload = shared.opts.data.get('diffusers_offload_mode', None)
    shared.opts.data['diffusers_offload_mode'] = 'none'
    model_data.sd_model = pipe
    shared.sd_upscalers = UpscalerLatent().scalers
    try:
        try:
            return call()
        except Exception as e:  # pylint: disable=broad-except
            return e
    finally:
        model_data.sd_model = saved_model
        shared.sd_upscalers = saved_upscalers
        shared.opts.data['diffusers_offload_mode'] = saved_offload


def pipe_with_vae():
    return SimpleNamespace(vae=tiny_vae(), image_processor=VaeImageProcessor(vae_scale_factor=1))


def picture():
    return Image.new('RGB', (16, 16), (120, 60, 30))


def test_encode_ends_its_job_after_a_stop():
    """Red before the fix: the encode returned nothing and left 'VAE Encode' open."""
    for action in ['interrupt', 'skip']:
        with Jobs(stop_after='VAE Encode', action=action) as jobs:
            outcome = with_model(pipe_with_vae(), lambda: processing_vae.vae_encode(picture(), shared.sd_model))
        assert isinstance(outcome, list) and len(outcome) == 0, f'{action}: the encode gave {type(outcome).__name__}, it gives nothing after a stop'
        assert not jobs.open, f'{action}: job left open: {list(jobs.open.values())}'
    return True


def test_encode_ends_its_job_without_a_vae():
    """Red before the fix: a model without a vae left 'VAE Encode' open."""
    with Jobs() as jobs:
        outcome = with_model(SimpleNamespace(), lambda: processing_vae.vae_encode(picture(), shared.sd_model))
    assert isinstance(outcome, list) and len(outcome) == 0, f'the encode gave {type(outcome).__name__}'
    assert not jobs.open, f'job left open: {list(jobs.open.values())}'
    return True


def test_decode_leaves_no_job_open_when_the_unpack_raises():
    """Red before the fix: the decode began 'VAE Decode' before the unpack, which raised past its end."""
    def unpack(*_args):
        raise ValueError('unpack failed')
    pipe = SimpleNamespace(vae=tiny_vae(), image_processor=VaeImageProcessor(vae_scale_factor=1), vae_scale_factor=1, _unpack_latents=unpack)
    with Jobs() as jobs:
        outcome = with_model(pipe, lambda: processing_vae.vae_decode(torch.zeros(1, 16, 4), pipe, output_type='pil', width=16, height=16))
    assert isinstance(outcome, ValueError), f'the unpack error did not reach the caller: {outcome!r}'
    assert not jobs.open, f'job left open: {list(jobs.open.values())}'
    return True


def test_latent_resize_without_a_stop_is_unchanged():
    """The encode, latent upscale and decode a latent resize runs, done by hand, give the same pixels."""
    pipe = pipe_with_vae()
    upscaler = UpscalerLatent().scalers[0]

    def by_hand():
        latents = processing_vae.vae_encode(picture(), shared.sd_model, sample=False) # the resize takes the mode of the latent distribution
        latents = upscaler.scaler.upscale(latents, 2, upscaler.name)
        return processing_vae.vae_decode(latents, shared.sd_model, output_type='pil')[0]

    def resized():
        return resize_image(1, picture(), 32, 32, upscaler_name='Latent Nearest')

    with Jobs() as jobs:
        expected = with_model(pipe, by_hand)
        outcome = with_model(pipe, resized)
    assert isinstance(expected, Image.Image), f'the decode by hand gave {expected!r}'
    assert isinstance(outcome, Image.Image) and outcome.size == (32, 32), f'the resize gave {outcome!r}'
    assert outcome.tobytes() == expected.tobytes(), 'the latent resize differs from its encode, upscale and decode by hand'
    assert not jobs.open, f'job left open: {list(jobs.open.values())}'
    return True


def test_latent_resize_does_not_depend_on_the_random_state():
    """Red before the fix: the encode sampled the latent distribution from the process-wide random state, so the same resize gave other pixels after another request."""
    pipe = pipe_with_vae()

    def resized(seed):
        torch.manual_seed(seed) # stands for whatever the request before left behind
        return resize_image(1, picture(), 32, 32, upscaler_name='Latent Nearest')

    first = with_model(pipe, lambda: resized(42))
    second = with_model(pipe, lambda: resized(7))
    assert isinstance(first, Image.Image) and isinstance(second, Image.Image), f'the resize gave {first!r} and {second!r}'
    assert first.tobytes() == second.tobytes(), 'the same latent resize gave different pixels for two random states'
    return True


def test_encode_samples_unless_asked_for_the_mode():
    """Other callers keep the sampled encode; the mode is the same on every call."""
    pipe = pipe_with_vae()

    def encode(seed, sample):
        torch.manual_seed(seed)
        return processing_vae.vae_encode(picture(), shared.sd_model, sample=sample)

    sampled = [with_model(pipe, lambda: encode(1, True)), with_model(pipe, lambda: encode(1, True)), with_model(pipe, lambda: encode(2, True))]
    mode = [with_model(pipe, lambda: encode(1, False)), with_model(pipe, lambda: encode(2, False))]
    assert torch.equal(sampled[0], sampled[1]) and not torch.equal(sampled[0], sampled[2]), 'the default encode does not sample from the random state'
    assert torch.equal(mode[0], mode[1]), 'the mode differs between two random states'
    return True


def test_latent_resize_without_a_vae_fails_as_before():
    """Only a stop or skip gives the resampled image: an encode that gives nothing for another reason fails the resize, as before."""
    with Jobs():
        outcome = with_model(SimpleNamespace(), lambda: resize_image(1, picture(), 32, 32, upscaler_name='Latent Nearest'))
    assert isinstance(outcome, AttributeError), f'the resize gave {outcome!r}, it failed before'
    return True


def test_latent_resize_after_a_stop_resamples():
    """Red before the fix: a stop during the encode raised AttributeError in the upscale, one during the upscale IndexError after the decode."""
    for stop_after in ['VAE Encode', 'Upscale']:
        for action in ['interrupt', 'skip']:
            with Jobs(stop_after=stop_after, action=action) as jobs:
                outcome = with_model(pipe_with_vae(), lambda: resize_image(1, picture(), 32, 32, upscaler_name='Latent Nearest'))
                flags = shared.state.interrupted or shared.state.skipped
            assert isinstance(outcome, Image.Image), f'{action} after {stop_after}: the resize gave {outcome!r}'
            assert outcome.size == (32, 32), f'{action} after {stop_after}: the resize gave {outcome.size}, the asked size is (32, 32)'
            assert flags, f'{action} after {stop_after}: the stop flag is gone, the caller does not see the stop'
            assert not jobs.open, f'{action} after {stop_after}: job left open: {list(jobs.open.values())}'
    return True


def run_all():
    cat = category('vae jobs')
    for fn in [
        test_encode_ends_its_job_after_a_stop,
        test_encode_ends_its_job_without_a_vae,
        test_decode_leaves_no_job_open_when_the_unpack_raises,
    ]:
        run_test(cat, fn)
    cat = category('latent resize')
    for fn in [
        test_latent_resize_without_a_stop_is_unchanged,
        test_latent_resize_without_a_vae_fails_as_before,
        test_latent_resize_after_a_stop_resamples,
        test_latent_resize_does_not_depend_on_the_random_state,
        test_encode_samples_unless_asked_for_the_mode,
    ]:
        run_test(cat, fn)

    log.warning('=== Results ===')
    total = {'passed': 0, 'failed': 0, 'skipped': 0}
    for cat_name, info in results.items():
        status = 'PASS' if info['failed'] == 0 else 'FAIL'
        log.info(f"  {cat_name}: {info['passed']} passed, {info['failed']} failed, {info['skipped']} skipped [{status}]")
        for key in total:
            total[key] += info[key]
    log.warning(f"Total: {total['passed']} passed, {total['failed']} failed, {total['skipped']} skipped")
    return total['failed'] == 0


if __name__ == '__main__':
    t0 = time.time()
    ok = run_all()
    log.warning(f'Total time: {time.time() - t0:.2f}s')
    sys.exit(0 if ok else 1)
