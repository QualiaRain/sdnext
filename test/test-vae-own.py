#!/usr/bin/env python
"""
Offline tests for getting the model's own VAE back when the model was loaded while a VAE file was selected.

A model load with a VAE file selected passes that VAE to the pipeline, so the model never reads its own and there is
nothing to restore when the selection goes back to Default. ``sd_vae.reload_vae_weights`` then loads the model's VAE
component on its own.

Covers:

- the own VAE of a model folder loads without the marks of a VAE file and leaves the stored name alone
- Default on a model loaded with a VAE file puts the own VAE in use and clears the name
- Default after a second VAE file was selected on such a model gives the own VAE, not the first file
- a model without a readable VAE keeps the VAE in use, as before, and its own VAE is tried once

The model folder holds a small autoencoder with random weights, built in a temp dir. No model download, no running server.

Usage:
    python test/test-vae-own.py
"""

import os
import sys
import time
import shutil
import tempfile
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
import diffusers                                                # pylint: disable=wrong-import-position
from modules import sd_vae, sd_models, sd_detect, devices       # pylint: disable=wrong-import-position
from modules.modeldata import model_data                        # pylint: disable=wrong-import-position
from modules.errors import log                                  # pylint: disable=wrong-import-position

results: dict[str, dict] = {}
work_dir = tempfile.mkdtemp(prefix='sdnext-vae-own-')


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
        record(cat, 'FAIL' if ok is False else 'PASS', name)
    except AssertionError as e:
        record(cat, 'FAIL', name, str(e))
    except Exception as e:  # pylint: disable=broad-except
        record(cat, 'FAIL', name, f'exception: {type(e).__name__}: {e}')


def small_vae(seed: int):
    torch.manual_seed(seed)
    return diffusers.AutoencoderKL(block_out_channels=[32, 32], down_block_types=['DownEncoderBlock2D'] * 2, up_block_types=['UpDecoderBlock2D'] * 2, latent_channels=4, norm_num_groups=32, layers_per_block=1)


def same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return set(sa) == set(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


def vae_folder(name: str, seed: int):
    path = os.path.join(work_dir, name)
    if not os.path.isdir(path):
        small_vae(seed).save_pretrained(path)
    return path


def with_model(fn, own_on_disk: bool = True):
    """Run ``fn(pipe, own)`` with a stub pipeline that was loaded with the VAE folder ``first``: its own VAE is on disk in the model folder and was never read."""
    model_path = os.path.join(work_dir, 'model' if own_on_disk else 'model-no-vae')
    os.makedirs(model_path, exist_ok=True)
    own = small_vae(1)
    if own_on_disk:
        own.save_pretrained(os.path.join(model_path, 'vae'))
    info = SimpleNamespace(filename=model_path, path=model_path, name='stub')
    pipe = SimpleNamespace(vae=None, sd_checkpoint_info=info)
    saved = model_data.sd_model, sd_vae.loaded_vae_file, sd_models.set_diffuser_options, sd_models.move_model, sd_detect.detect_pipeline, sd_detect.get_load_config, devices.dtype_vae
    sd_models.set_diffuser_options = lambda sd_model, vae=None, op='model', **kwargs: setattr(sd_model, 'vae', vae) # pylint: disable=unused-argument
    sd_models.move_model = lambda *args, **kwargs: None
    sd_detect.detect_pipeline = lambda *args, **kwargs: (None, 'Stable Diffusion')
    sd_detect.get_load_config = lambda *args, **kwargs: None
    devices.dtype_vae = torch.float32
    model_data.sd_model = None
    sd_vae.loaded_vae_file = None
    try:
        pipe.vae = sd_vae.load_vae(info.path, vae_folder('first', 2), 'test') # the way a model load preloads the selected vae
        model_data.sd_model = pipe
        return fn(pipe, own)
    finally:
        model_data.sd_model, sd_vae.loaded_vae_file, sd_models.set_diffuser_options, sd_models.move_model, sd_detect.detect_pipeline, sd_detect.get_load_config, devices.dtype_vae = saved


def test_own_vae_loads_without_file_marks():
    def run(pipe, own):
        vae = sd_vae.load_model_vae(pipe)
        assert vae is not None and same_weights(vae, own), 'the loaded VAE is not the one in the model folder'
        assert not hasattr(vae, 'sd_vae_file') and not hasattr(vae, 'sd_vae_path'), 'the own VAE carries the marks of a VAE file'
        assert sd_vae.loaded_vae_file == 'first', f'the stored name changed: {sd_vae.loaded_vae_file!r}'
        return True
    return with_model(run)


def test_default_gives_the_own_vae():
    """Red before the fix: Default kept the VAE file the model was loaded with."""
    def run(pipe, own):
        assert not hasattr(pipe, 'original_vae') and sd_vae.loaded_vae_file == 'first'
        sd_vae.reload_vae_weights(pipe, vae_file=None)
        assert same_weights(pipe.vae, own), 'Default kept the VAE file'
        assert sd_vae.loaded_vae_file is None, f'own VAE in use, name says {sd_vae.loaded_vae_file!r}'
        first = sd_vae.reload_vae_weights(pipe, vae_file=vae_folder('first', 2)) # and back to the file, then Default again without another load of the own vae
        assert first is not None and sd_vae.loaded_vae_file == 'first' and not same_weights(pipe.vae, own)
        kept = pipe.original_vae
        sd_vae.reload_vae_weights(pipe, vae_file=None)
        assert pipe.vae is kept and sd_vae.loaded_vae_file is None, 'the own VAE was not kept for the second restore'
        return True
    return with_model(run)


def test_default_after_a_second_file_gives_the_own_vae():
    """Red before the fix: the file the model was loaded with was kept as the model's own VAE, and Default went back to it."""
    def run(pipe, own):
        sd_vae.reload_vae_weights(pipe, vae_file=vae_folder('second', 3))
        assert sd_vae.loaded_vae_file == 'second', sd_vae.loaded_vae_file
        sd_vae.reload_vae_weights(pipe, vae_file=None)
        assert same_weights(pipe.vae, own) and sd_vae.loaded_vae_file is None, 'Default did not give the own VAE'
        return True
    return with_model(run)


def test_model_without_a_vae_on_disk_keeps_the_vae_in_use():
    def run(pipe, own): # pylint: disable=unused-argument
        first = pipe.vae
        sd_vae.reload_vae_weights(pipe, vae_file=None)
        assert pipe.vae is first and sd_vae.loaded_vae_file == 'first' and not hasattr(pipe, 'original_vae'), 'the VAE in use changed'
        sd_vae.reload_vae_weights(pipe, vae_file=vae_folder('second', 3))
        sd_vae.reload_vae_weights(pipe, vae_file=None)
        assert pipe.vae is first and sd_vae.loaded_vae_file == 'first', 'the VAE the model was loaded with did not come back'
        return True
    return with_model(run, own_on_disk=False)


def test_unreadable_own_vae_is_tried_once():
    """A model whose own VAE cannot be read keeps the file, and a later Default does not read and fail again."""
    def run(pipe, own): # pylint: disable=unused-argument
        os.makedirs(os.path.join(pipe.sd_checkpoint_info.path, 'vae'), exist_ok=True) # a vae folder with no weights in it
        first = pipe.vae
        calls = []
        load_vae = sd_vae.load_vae
        sd_vae.load_vae = lambda *args, **kwargs: calls.append(args) or load_vae(*args, **kwargs)
        try:
            for _ in range(3):
                sd_vae.reload_vae_weights(pipe, vae_file=None)
            assert pipe.vae is first and sd_vae.loaded_vae_file == 'first' and not hasattr(pipe, 'original_vae'), 'the VAE in use changed'
            assert len(calls) == 1, f'the own VAE was tried {len(calls)} times'
            sd_vae.reload_vae_weights(pipe, vae_file=vae_folder('second', 3))
            sd_vae.reload_vae_weights(pipe, vae_file=None)
            assert pipe.vae is first and sd_vae.loaded_vae_file == 'first' and len(calls) == 2, f'the VAE the model was loaded with did not come back, or the own VAE was tried again: loads={len(calls)}'
        finally:
            sd_vae.load_vae = load_vae
            shutil.rmtree(os.path.join(pipe.sd_checkpoint_info.path, 'vae'), ignore_errors=True)
        return True
    return with_model(run, own_on_disk=False)


def run_tests():
    t0 = time.time()
    cat = category('own_vae')
    for fn in (test_own_vae_loads_without_file_marks, test_default_gives_the_own_vae, test_default_after_a_second_file_gives_the_own_vae, test_model_without_a_vae_on_disk_keeps_the_vae_in_use, test_unreadable_own_vae_is_tried_once):
        run_test(cat, fn)
    shutil.rmtree(work_dir, ignore_errors=True)
    failed = 0
    for name, data in results.items():
        failed += data['failed']
        log.info(f'  {name}: {data["passed"]} passed, {data["failed"]} failed')
    log.warning(f'Total time: {time.time() - t0:.2f}s')
    return failed == 0


if __name__ == '__main__':
    sys.exit(0 if run_tests() else 1)
