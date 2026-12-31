#!/usr/bin/env python
"""
Offline tests for the VAE hijack (``sd_hijack_vae.hijack_vae_decode`` and ``hijack_vae_encode``).

The hijack wraps a VAE's ``decode`` and ``encode`` with the offload handling, the dtype cast and the state job. It is
installed on the VAE of a pipeline, and it decodes and encodes with that VAE.

Covers:

- the loaded model: a hijacked decode and encode return what the VAE's own entry points return, the job is ended
- a second hijacked pipeline beside the loaded model (a refiner): it decodes and encodes with its own VAE, in its own dtype,
  also when the loaded model's VAE carries no hijack
- the 2x upscale decoder (``_asymmetric_upscale_vae``): the decode it reshapes is its own
- a task variant of a model (another pipeline object over the same VAE): the hijack is installed once and keeps working
- a decode that raises: the caller gets ``None``, the job is ended
- the decorated entry points group offload looks for are still found on a hijacked VAE

The VAEs are a few random weights and the pipelines are stubs, the first installed as ``shared.sd_model``. No model, no
running server.

Usage:
    python test/test-vae-hijack.py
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
from diffusers import AutoencoderKL                             # pylint: disable=wrong-import-position
from modules import shared, sd_hijack_vae, sd_offload_group     # pylint: disable=wrong-import-position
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


def tiny_vae(seed: int):
    """A VAE of a few random weights; two seeds decode the same latent to different pixels."""
    torch.manual_seed(seed)
    vae = AutoencoderKL(block_out_channels=(8,), layers_per_block=1, latent_channels=4, norm_num_groups=4, sample_size=16)
    return vae.eval().requires_grad_(False)


def pipe_of(vae, hijack=True):
    pipe = SimpleNamespace(vae=vae)
    if hijack:
        sd_hijack_vae.init_hijack(pipe)
    return pipe


def latent():
    return torch.linspace(-1, 1, 64).reshape(1, 4, 4, 4)


def image():
    return torch.linspace(-1, 1, 3 * 16 * 16).reshape(1, 3, 16, 16)


def open_job():
    """The job that has not ended; the state keeps the name of the last job after its end."""
    return '' if shared.state.ended else shared.state.job


def with_model(pipe, call):
    """Run ``call`` with ``pipe`` as ``shared.sd_model``; returns (result or exception, job before, job after)."""
    saved_model = model_data.sd_model
    saved_offload = shared.opts.data.get('diffusers_offload_mode', None)
    shared.opts.data['diffusers_offload_mode'] = 'none'
    model_data.sd_model = pipe
    job_before = open_job()
    try:
        try:
            outcome = call()
        except Exception as e:  # pylint: disable=broad-except
            outcome = e
        return outcome, job_before, open_job()
    finally:
        model_data.sd_model = saved_model
        shared.opts.data['diffusers_offload_mode'] = saved_offload


def test_loaded_model_decodes_and_encodes_with_its_vae():
    main = pipe_of(tiny_vae(1))
    expected_decode = main.vae.orig_decode(latent(), return_dict=False)[0]
    expected_encode = main.vae.orig_encode(image()).latent_dist.mean

    def call():
        return main.vae.decode(latent(), return_dict=False)[0], main.vae.encode(image()).latent_dist.mean

    outcome, job_before, job_after = with_model(main, call)
    assert isinstance(outcome, tuple), f'caller got {outcome!r}'
    assert torch.equal(outcome[0], expected_decode), 'the hijacked decode differs from the vae\'s own decode'
    assert torch.equal(outcome[1], expected_encode), 'the hijacked encode differs from the vae\'s own encode'
    assert job_after == job_before, f'job left open: job={job_after!r}, before {job_before!r}'
    return True


def test_second_pipeline_decodes_with_its_own_vae():
    """Red before the fix: the hijack decoded with the loaded model's vae, whichever vae it was installed on."""
    main, refiner = pipe_of(tiny_vae(1)), pipe_of(tiny_vae(2).double())
    own = refiner.vae.orig_decode(latent().double(), return_dict=False)[0]
    other = main.vae.orig_decode(latent(), return_dict=False)[0]
    assert not torch.allclose(own.float(), other), 'the two test vaes decode alike'

    outcome, job_before, job_after = with_model(main, lambda: refiner.vae.decode(latent(), return_dict=False))
    assert isinstance(outcome, tuple), f'caller got {outcome!r}'
    assert outcome[0].dtype == torch.float64, f'decoded in {outcome[0].dtype}, the called vae is float64'
    assert torch.equal(outcome[0], own), 'the second pipeline\'s decode is not that of its own vae'
    assert job_after == job_before, f'VAE Decode job left open: job={job_after!r}, before {job_before!r}'
    return True


def test_second_pipeline_encodes_with_its_own_vae():
    """Red before the fix: the hijack encoded with the loaded model's vae."""
    main, refiner = pipe_of(tiny_vae(1)), pipe_of(tiny_vae(2))
    own = refiner.vae.orig_encode(image()).latent_dist.mean
    other = main.vae.orig_encode(image()).latent_dist.mean
    assert not torch.allclose(own, other), 'the two test vaes encode alike'

    outcome, job_before, job_after = with_model(main, lambda: refiner.vae.encode(image()))
    assert hasattr(outcome, 'latent_dist'), f'caller got {outcome!r}'
    assert torch.equal(outcome.latent_dist.mean, own), 'the second pipeline\'s encode is not that of its own vae'
    assert job_after == job_before, f'VAE Encode job left open: job={job_after!r}, before {job_before!r}'
    return True


def test_second_pipeline_beside_a_model_without_hijack():
    """Red before the fix: the loaded model's vae has no orig_decode (an SD 1.5 or SDXL model), so the caller got None."""
    main, refiner = pipe_of(tiny_vae(1), hijack=False), pipe_of(tiny_vae(2))
    own_decode = refiner.vae.orig_decode(latent(), return_dict=False)[0]
    own_encode = refiner.vae.orig_encode(image()).latent_dist.mean

    outcome, _, _ = with_model(main, lambda: (refiner.vae.decode(latent(), return_dict=False), refiner.vae.encode(image())))
    assert isinstance(outcome, tuple), f'caller got {outcome!r}'
    decoded, encoded = outcome
    assert decoded is not None and torch.equal(decoded[0], own_decode), f'decode returned {type(decoded).__name__}'
    assert encoded is not None and torch.equal(encoded.latent_dist.mean, own_encode), f'encode returned {type(encoded).__name__}'
    return True


class UpscaleVAE(torch.nn.Module):
    """The decode shape of the 2x upscale decoder: 12 channels per frame, which the hijack pixel-shuffles to 3."""

    def __init__(self, value):
        super().__init__()
        self.value = value
        self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    @property
    def dtype(self):
        return self.weight.dtype

    def decode(self, z, **kwargs):  # pylint: disable=unused-argument
        return (torch.full((1, 12, 1, 4, 4), self.value),)

    def encode(self, x, **kwargs):  # pylint: disable=unused-argument
        return (torch.full((1, 4), self.value),)


def test_upscale_decoder_reshapes_its_own_decode():
    """Red before the fix: the reshaped decode came from the loaded model's vae."""
    main, second = pipe_of(UpscaleVAE(1.0)), pipe_of(UpscaleVAE(2.0))
    second.vae._asymmetric_upscale_vae = True # pylint: disable=protected-access

    outcome, _, _ = with_model(main, lambda: (main.vae.decode(torch.zeros(1, 16, 1, 4, 4)), second.vae.decode(torch.zeros(1, 16, 1, 4, 4))))
    assert isinstance(outcome, tuple), f'caller got {outcome!r}'
    plain, upscaled = outcome
    assert list(plain[0].shape) == [1, 12, 1, 4, 4] and float(plain[0].mean()) == 1.0, f'loaded model decoded {list(plain[0].shape)} of {float(plain[0].mean())}'
    assert list(upscaled[0].shape) == [1, 3, 1, 8, 8], f'upscale decode has shape {list(upscaled[0].shape)}'
    assert float(upscaled[0].mean()) == 2.0, f'upscale decode holds {float(upscaled[0].mean())}, its own vae decodes 2.0'
    return True


def test_task_variant_shares_the_hijack():
    """Switching the pipeline class makes a new pipeline over the same vae: one hijack, which works for whichever is loaded."""
    vae = tiny_vae(1)
    main = pipe_of(vae)
    decode, encode, orig_decode = vae.decode, vae.encode, vae.orig_decode
    variant = pipe_of(vae) # what restore_pipe_components does for the new pipeline
    assert vae.decode == decode and vae.encode == encode and vae.orig_decode == orig_decode, 'a second install wrapped the vae again'
    expected = orig_decode(latent(), return_dict=False)[0]

    for loaded in (main, variant):
        outcome, _, _ = with_model(loaded, lambda: variant.vae.decode(latent(), return_dict=False))
        assert isinstance(outcome, tuple) and torch.equal(outcome[0], expected), f'caller got {outcome!r}'
    return True


def test_decode_failure_returns_none():
    main = pipe_of(tiny_vae(1))

    outcome, job_before, job_after = with_model(main, lambda: main.vae.decode(torch.zeros(1, 5, 4, 4), return_dict=False)) # one latent channel too many
    assert outcome is None, f'caller got {outcome!r}'
    assert job_after == job_before, f'VAE Decode job left open: job={job_after!r}, before {job_before!r}'
    return True


def test_entry_points_still_found_by_group_offload():
    """Group offload onloads a vae at its decorated decode and encode, which the hijack keeps under orig_."""
    vae = tiny_vae(1)
    assert sd_offload_group.has_entry_bridge(vae), 'the plain vae has no decorated entry point'
    pipe_of(vae)
    assert sd_offload_group.has_entry_bridge(vae), 'the hijacked vae lost its decorated entry points'
    return True


def run_all():
    cat = category('loaded model')
    for fn in [
        test_loaded_model_decodes_and_encodes_with_its_vae,
        test_task_variant_shares_the_hijack,
        test_decode_failure_returns_none,
        test_entry_points_still_found_by_group_offload,
    ]:
        run_test(cat, fn)
    cat = category('second pipeline')
    for fn in [
        test_second_pipeline_decodes_with_its_own_vae,
        test_second_pipeline_encodes_with_its_own_vae,
        test_second_pipeline_beside_a_model_without_hijack,
        test_upscale_decoder_reshapes_its_own_decode,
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
