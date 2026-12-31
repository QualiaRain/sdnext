#!/usr/bin/env python
"""
Offline tests for the VAE setting ``Automatic`` (``sd_vae.resolve_vae``): a VAE with the same name as the model is used, otherwise the model's own VAE.

The VAE list (``sd_vae.refresh_vae_list``) names a VAE folder by the folder and a VAE file with its extension.

Covers:

- a VAE file with the model's name in the VAE folder is found, also for a model that is a folder
- a VAE folder with the model's name is found, and comes before a file with that name
- no VAE with the model's name: the model's own VAE
- a VAE next to the model comes before one in the VAE folder
- the model is not taken as its own VAE when the VAE folder is the models folder or a link to it
- Default and a VAE chosen by name are not affected
- the suffix of a VAE file is taken in any case, as the VAE list does

Files are empty placeholders and nothing is loaded. No model, no running server.

Usage:
    python test/test-vae-resolve.py
"""

import os
import sys
import time
import shutil
import tempfile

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

from modules import shared, sd_vae, sd_models                   # pylint: disable=wrong-import-position
from modules.errors import log                                  # pylint: disable=wrong-import-position

results: dict[str, dict] = {}
work_dir = tempfile.mkdtemp(prefix='sdnext-vae-resolve-')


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


def resolve(files: list[str], model: str = 'Stable-diffusion/model.safetensors', setting: str = 'Automatic', vae_folder: str = 'VAE', links: dict[str, str] | None = None):
    """Create ``files`` (paths relative to a fresh folder) and the folder links ``links`` (name: target), list the VAEs in ``vae_folder`` and resolve the VAE of ``model`` with the VAE setting ``setting``.
    Returns the resolved path relative to that folder and the source."""
    root = tempfile.mkdtemp(dir=work_dir)
    for f in files:
        path = os.path.join(root, f)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb'):
            pass
    for name, target in (links or {}).items():
        os.symlink(os.path.join(root, target), os.path.join(root, name), target_is_directory=True)
    keys = ('sd_vae', 'vae_dir', 'ckpt_dir')
    saved = {k: shared.opts.data[k] for k in keys if k in shared.opts.data}, sd_models.model_path, dict(sd_vae.vae_dict)
    shared.opts.data.update({'sd_vae': setting, 'vae_dir': os.path.join(root, vae_folder), 'ckpt_dir': os.path.join(root, 'Stable-diffusion')})
    sd_models.model_path = os.path.join(root, 'Stable-diffusion')
    try:
        sd_vae.refresh_vae_list()
        path, source = sd_vae.resolve_vae(os.path.join(root, model))
        return (os.path.relpath(path, root) if path is not None else None), source
    finally:
        for k in keys:
            shared.opts.data.pop(k, None)
        shared.opts.data.update(saved[0])
        sd_models.model_path = saved[1]
        sd_vae.vae_dict.clear()
        sd_vae.vae_dict.update(saved[2])


def test_vae_file_with_the_model_name():
    """Red before the fix: the list names the file model.safetensors, Automatic looked for model."""
    found = resolve(['Stable-diffusion/model.safetensors', 'VAE/model.safetensors', 'VAE/other.safetensors'])
    assert found == ('VAE/model.safetensors', 'automatic'), found
    found = resolve(['Diffusers/model/model_index.json', 'VAE/model.safetensors'], model='Diffusers/model')
    assert found == ('VAE/model.safetensors', 'automatic'), f'model folder: {found}'
    return True


def test_vae_folder_with_the_model_name():
    found = resolve(['Stable-diffusion/model.safetensors', 'VAE/model/config.json', 'VAE/model/diffusion_pytorch_model.safetensors'])
    assert found == ('VAE/model', 'automatic'), found
    found = resolve(['Stable-diffusion/model.safetensors', 'VAE/model/config.json', 'VAE/model.safetensors'])
    assert found == ('VAE/model', 'automatic'), f'folder and file: {found}'
    return True


def test_no_vae_with_the_model_name():
    found = resolve(['Stable-diffusion/model.safetensors', 'VAE/other.safetensors', 'VAE/model-v2.safetensors'])
    assert found == (None, None), found
    return True


def test_vae_next_to_the_model_comes_first():
    found = resolve(['Stable-diffusion/model.safetensors', 'Stable-diffusion/model.vae.safetensors', 'VAE/model.safetensors'])
    assert found == ('Stable-diffusion/model.vae.safetensors', 'near-checkpoint'), found
    return True


def test_model_is_not_its_own_vae():
    found = resolve(['Stable-diffusion/model.safetensors', 'Stable-diffusion/other.safetensors'], vae_folder='Stable-diffusion')
    assert found == (None, None), found
    try:
        found = resolve(['Stable-diffusion/model.safetensors', 'Stable-diffusion/other.safetensors'], vae_folder='VAE', links={'VAE': 'Stable-diffusion'})
    except OSError as e: # creating a link can need extra rights on Windows
        return f'link not created: {e}'
    assert found == (None, None), f'vae folder is a link to the models folder: {found}'
    return True


def test_default_and_named_vae_unchanged():
    files = ['Stable-diffusion/model.safetensors', 'VAE/model.safetensors', 'VAE/other.safetensors']
    assert resolve(files, setting='Default') == (None, None), 'Default'
    assert resolve(files, setting='other') == ('VAE/other.safetensors', 'settings'), 'name without extension'
    assert resolve(files, setting='other.safetensors') == ('VAE/other.safetensors', 'settings'), 'name with extension'
    return True


def test_suffix_in_any_case():
    model = 'Stable-diffusion/model.safetensors'
    found = resolve([model, 'VAE/model.SAFETENSORS'])
    assert found == ('VAE/model.SAFETENSORS', 'automatic'), f'automatic: {found}'
    found = resolve([model, 'VAE/other.SafeTensors'], setting='other')
    assert found == ('VAE/other.SafeTensors', 'settings'), f'name without extension: {found}'
    for suffix in ['.VAE.SAFETENSORS', '.vae.PT', '.Vae.Ckpt']:
        path, source = resolve([model, f'Stable-diffusion/model{suffix}'])
        assert source == 'near-checkpoint' and path.lower() == f'stable-diffusion/model{suffix}'.lower(), f'next to the model: {path}' # a file system that ignores case gives the name asked for
    path, source = resolve(['Stable-diffusion/model [v1].safetensors', 'Stable-diffusion/model [v1].VAE.safetensors', 'Stable-diffusion/model v.VAE.safetensors'], model='Stable-diffusion/model [v1].safetensors')
    assert source == 'near-checkpoint' and '[v1]' in path, f'brackets in the name: {path}'
    found = resolve([model, 'VAE/MODEL.SAFETENSORS'])
    assert found == (None, None), f'name in another case: {found}'
    return True


def run_all():
    log.warning('=== VAE resolve ===')
    cat = category('automatic')
    for fn in [
        test_vae_file_with_the_model_name,
        test_vae_folder_with_the_model_name,
        test_no_vae_with_the_model_name,
        test_vae_next_to_the_model_comes_first,
        test_model_is_not_its_own_vae,
        test_default_and_named_vae_unchanged,
        test_suffix_in_any_case,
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
