#!/usr/bin/env python
"""
Offline tests for loading a VAE in diffusers folder format (``config.json`` plus weights), which the VAE list offers next to single files.

``sd_vae.load_vae`` passes a stored config to the loader. That config is for a single file, which has none of its own;
the folder loader does not take the argument.

Covers:

- a folder loads, with no model set and with a model set, and has the weights of the folder
- a single file still gets the stored config
- a safetensors file whose suffix is in upper case, which diffusers does not take as safetensors, is handed over as its weights
- half precision with the default variant setting: a folder without fp16 weights loads the weights it has, a folder with fp16 weights loads those

The folder is a small autoencoder with random weights, built in a temp dir. No model download, no running server.

Usage:
    python test/test-vae-folder.py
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
from safetensors.torch import save_file                         # pylint: disable=wrong-import-position
from modules import sd_vae, sd_models, sd_detect, devices       # pylint: disable=wrong-import-position
from modules.modeldata import model_data                        # pylint: disable=wrong-import-position
from modules.errors import log                                  # pylint: disable=wrong-import-position

results: dict[str, dict] = {}
work_dir = tempfile.mkdtemp(prefix='sdnext-vae-folder-')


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
        if ok is True:
            record(cat, 'PASS', name)
        else:
            record(cat, 'FAIL', name, str(ok))
    except AssertionError as e:
        record(cat, 'FAIL', name, str(e))
    except Exception as e:
        record(cat, 'FAIL', name, f'exception: {type(e).__name__}: {e}')


def small_vae():
    return diffusers.AutoencoderKL(block_out_channels=(32, 32), down_block_types=('DownEncoderBlock2D', 'DownEncoderBlock2D'), up_block_types=('UpDecoderBlock2D', 'UpDecoderBlock2D'), layers_per_block=1, latent_channels=4)


def vae_folder(name: str):
    """A VAE folder with random weights; returns its path and one weight to compare with."""
    path = os.path.join(work_dir, name)
    vae = small_vae()
    vae.save_pretrained(path)
    return path, vae.decoder.conv_out.weight.detach().clone()


class RecordingVAE:
    """Stands in for an autoencoder class: records what the single-file loader is called with."""
    calls: list[dict] = []

    @classmethod
    def from_single_file(cls, path, **kwargs):
        cls.calls.append({'path': path, **kwargs})
        return cls()

    def to(self, *args, **kwargs):  # pylint: disable=unused-argument
        return self


def load(vae_path: str, pipe=None, dtype=None):
    """Run ``sd_vae.load_vae`` for a Stable Diffusion model whose stored config is found, as with the default settings; ``dtype`` sets the VAE precision of the device."""
    saved = model_data.sd_model, sd_vae.loaded_vae_file, sd_models.move_model, sd_detect.detect_pipeline, sd_detect.get_load_config, devices.dtype_vae
    devices.dtype_vae = dtype or devices.dtype_vae
    sd_models.move_model = lambda *args, **kwargs: None
    sd_detect.detect_pipeline = lambda *args, **kwargs: (None, 'Stable Diffusion')
    sd_detect.get_load_config = lambda *args, **kwargs: 'configs/sd15'
    model_data.sd_model = pipe
    try:
        return sd_vae.load_vae(os.path.join(work_dir, 'stub-model.safetensors'), vae_path, 'test')
    finally:
        model_data.sd_model, sd_vae.loaded_vae_file, sd_models.move_model, sd_detect.detect_pipeline, sd_detect.get_load_config, devices.dtype_vae = saved


def test_folder_loads_with_no_model_set():
    """Red before the fix: the load failed with "got multiple values for argument 'config'"."""
    path, weight = vae_folder('folder-a')
    vae = load(path)
    assert vae is not None, 'the folder did not load'
    assert torch.equal(vae.decoder.conv_out.weight.float(), weight), 'the loaded vae does not have the weights of the folder'
    assert vae.sd_vae_file == 'folder-a' and vae.sd_vae_path == path, (vae.sd_vae_file, vae.sd_vae_path)
    return True


def test_folder_loads_with_a_model_set():
    """Red before the fix: same failure when the class comes from the loaded model's VAE."""
    path, weight = vae_folder('folder-b')
    vae = load(path, pipe=SimpleNamespace(vae=small_vae()))
    assert vae is not None, 'the folder did not load'
    assert torch.equal(vae.decoder.conv_out.weight.float(), weight), 'the loaded vae does not have the weights of the folder'
    return True


def test_single_file_keeps_the_stored_config():
    path = os.path.join(work_dir, 'file.safetensors')
    with open(path, 'wb'):
        pass
    RecordingVAE.calls.clear()
    vae = load(path, pipe=SimpleNamespace(vae=RecordingVAE()))
    assert vae is not None and len(RecordingVAE.calls) == 1, RecordingVAE.calls
    assert RecordingVAE.calls[0].get('config') == os.path.join('configs/sd15', 'vae'), RecordingVAE.calls[0]
    return True


def test_single_file_with_an_upper_case_suffix():
    path = os.path.join(work_dir, 'upper.SAFETENSORS')
    save_file({'decoder.conv_out.bias': torch.ones(3)}, path)
    RecordingVAE.calls.clear()
    vae = load(path, pipe=SimpleNamespace(vae=RecordingVAE()))
    assert vae is not None and len(RecordingVAE.calls) == 1, RecordingVAE.calls
    weights = RecordingVAE.calls[0]['path']
    assert isinstance(weights, dict) and torch.equal(weights['decoder.conv_out.bias'], torch.ones(3)), weights
    assert vae.sd_vae_path == path, vae.sd_vae_path
    return True


def test_half_precision_folder_without_fp16_weights():
    """Red before the fix: in half precision the default variant setting asks for fp16 weights and a folder without them failed to load."""
    path, weight = vae_folder('folder-c')
    vae = load(path, dtype=torch.float16)
    assert vae is not None, 'the folder did not load'
    assert vae.dtype == torch.float16 and torch.equal(vae.decoder.conv_out.weight, weight.half()), 'not the weights of the folder in half precision'
    return True


def test_half_precision_folder_with_fp16_weights():
    path, _weight = vae_folder('folder-d')
    other = small_vae().half()
    other.save_pretrained(path, variant='fp16') # a second set of weights next to the first: the fp16 one is the one to load
    vae = load(path, dtype=torch.float16)
    assert vae is not None, 'the folder did not load'
    assert torch.equal(vae.decoder.conv_out.weight, other.decoder.conv_out.weight), 'the fp16 weights of the folder were not the ones loaded'
    return True


def run_all():
    log.warning('=== VAE folder ===')
    cat = category('folder')
    for fn in [
        test_folder_loads_with_no_model_set,
        test_folder_loads_with_a_model_set,
        test_single_file_keeps_the_stored_config,
        test_single_file_with_an_upper_case_suffix,
        test_half_precision_folder_without_fp16_weights,
        test_half_precision_folder_with_fp16_weights,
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
    try:
        ok = run_all()
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    log.warning(f'Total time: {time.time() - t0:.2f}s')
    sys.exit(0 if ok else 1)
