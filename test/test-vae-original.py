#!/usr/bin/env python
"""
Offline tests for the model's own VAE (``original_vae``) across a pipeline class change.

``sd_vae.reload_vae_weights`` keeps the VAE a model had before the first VAE file as ``original_vae`` and puts it back for Default.
``sd_models.set_diffuser_pipe`` builds a new pipeline object for img2img, inpaint and back to txt2img; the attributes SD.Next
keeps on the pipeline go over with ``backup_pipe_components`` and ``restore_pipe_components``.

Covers:

- the own VAE goes over to the new pipeline object
- a pipeline without one gets none: Default then leaves the VAE as it is

The pipelines are stubs. No model, no running server.

Usage:
    python test/test-vae-original.py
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

from modules import shared, sd_models                           # pylint: disable=wrong-import-position,unused-import # shared before sd_models: the other order is a circular import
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


def pipeline(**attrs):
    return SimpleNamespace(vae=object(), **attrs)


def test_own_vae_goes_over():
    """Red before the fix: after img2img the new pipeline had no own VAE, so Default kept the VAE file."""
    old = pipeline(original_vae=object())
    new = pipeline()
    sd_models.restore_pipe_components(new, sd_models.backup_pipe_components(old))
    assert getattr(new, 'original_vae', None) is old.original_vae, 'the own VAE did not go over to the new pipeline'
    return True


def test_no_own_vae_stays_none():
    new = pipeline()
    sd_models.restore_pipe_components(new, sd_models.backup_pipe_components(pipeline()))
    assert not hasattr(new, 'original_vae'), 'a pipeline that had no own VAE to put back got one'
    return True


def run_all():
    log.warning('=== VAE original ===')
    cat = category('class change')
    for fn in [
        test_own_vae_goes_over,
        test_no_own_vae_stays_none,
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
