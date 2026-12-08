#!/usr/bin/env python
"""
Offline tests for the model name to hub repo id helper (``sd_models_utils.path_to_repo``).

The helper removes one known prefix (``Diffusers``, ``huggingface``, ``models--``, a hub url, or one of the model folders)
and turns what is left into ``owner/name``. The prefix must be removed as a prefix: the result must not depend on which
letters the prefix and the repo owner have in common.

Covers:

- names the app builds itself (``owner/name``, ``Diffusers/owner/name``, with a variant suffix, with Windows separators)
- hub cache folder names (``models--owner--name``), as listed for the Huggingface cache table
- hub urls and paths inside the checkpoint, diffusers and hub cache folders, for several folder layouts
- ``sd_models.list_hfcache`` on a synthetic cache folder

No network, no running server.

Usage:
    python test/test-path-to-repo.py
"""

import os
import sys
import time
import shutil
import tempfile
import contextlib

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

from modules import shared, sd_models                   # pylint: disable=wrong-import-position
from modules.sd_models_utils import path_to_repo         # pylint: disable=wrong-import-position
from modules.errors import log                           # pylint: disable=wrong-import-position

results: dict[str, dict] = {}
work_dir = tempfile.mkdtemp(prefix='sdnext-path-to-repo-', suffix='-work')
folder_opts = ('ckpt_dir', 'diffusers_dir', 'hfcache_dir')
model = 'stable-model-1.0'
# owners that start with letters of the prefixes (models--, Diffusers, huggingface, the urls, the folders) and owners that do not
owners = [
    'stabilityai', 'segmind', 'dataautogpt3', 'diffusers', 'models', 'openai', 'madebyollin', 'lllyasviel', 'microsoft', 'laion', 'depth-anything',
    'hf-internal-testing', 'fal', 'tencent', 'shuttleai', 'h94', 'google', 'facebook', 'nvidia', 'sd-community', 'stable-diffusion-v1-5',
    'black-forest-labs', 'runwayml', 'Tongyi-MAI', 'Qwen', 'Disty0', 'vladmandic', 'SG161222', 'Kwai-Kolors', 'THUDM', 'Wan-AI', 'CompVis', 'Lykon',
]
layouts = {
    'default': {},
    'absolute': {'ckpt_dir': '/data/sd/models/Stable-diffusion', 'diffusers_dir': '/data/sd/models/Diffusers', 'hfcache_dir': '/data/sd/models/huggingface'},
    'custom': {'ckpt_dir': '/mnt/ai/checkpoints', 'diffusers_dir': '/mnt/ai/hub', 'hfcache_dir': '/home/someone/.cache/huggingface/hub'},
    'dashes': {'ckpt_dir': '/data/sd-models/checkpoints', 'diffusers_dir': '/data/sd-models/diffusers-hub', 'hfcache_dir': '/data/sd-models/hf-cache'},
    'windows': {'ckpt_dir': 'D:\\AI\\models\\Stable-diffusion', 'diffusers_dir': 'D:\\AI\\models\\Diffusers', 'hfcache_dir': 'D:\\AI\\models\\huggingface'},
}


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


@contextlib.contextmanager
def folders(**override):
    saved = {k: shared.opts.data.get(k, None) for k in folder_opts}
    current = {k: getattr(shared.opts, k) for k in folder_opts}
    try:
        for k in folder_opts:
            shared.opts.data[k] = override.get(k, current[k])
        yield {k: shared.opts.data[k].replace('\\', '/') for k in folder_opts}
    finally:
        for k, v in saved.items():
            if v is None:
                shared.opts.data.pop(k, None)
            else:
                shared.opts.data[k] = v


def check(cases: list[tuple[str, str]]):
    wrong = [(given, got, want) for given, want in cases if (got := path_to_repo(given)) != want]
    assert not wrong, f'{len(wrong)} of {len(cases)} wrong, first: {wrong[0][0]!r} gave {wrong[0][1]!r} expected {wrong[0][2]!r}'
    return True


def test_names_built_by_the_app():
    cases = []
    for owner in owners:
        repo = f'{owner}/{model}'
        cases += [(repo, repo), (f'Diffusers/{repo}', repo), (f'Diffusers\\{owner}\\{model}', repo), (f'huggingface/{repo}', repo), (f'{repo}+fp16', repo), (f'Diffusers/{repo}+fp16', repo)]
    for layout in layouts.values():
        with folders(**layout) as dirs:
            names = [os.path.basename(dirs[k]) for k in folder_opts if os.name == 'nt' or '\\' not in layout.get(k, '')] # a Windows path has no basename on other platforms
            check(cases + [(f'{name}/{owner}/{model}', f'{owner}/{model}') for owner in owners for name in names])
    return True


def test_cache_folder_names():
    return check([(f'models--{owner}--{model}', f'{owner}/{model}') for owner in owners])


def test_hub_urls():
    return check([(f'{scheme}://huggingface.co/{owner}/{model}', f'{owner}/{model}') for owner in owners for scheme in ('https', 'http')])


def test_paths_in_model_folders():
    for name, layout in layouts.items():
        with folders(**layout) as dirs:
            cases = []
            for owner in owners:
                repo = f'{owner}/{model}'
                for k in folder_opts:
                    cases += [(f'{dirs[k]}/{repo}', repo), (f'{dirs[k]}/models--{owner}--{model}', repo)]
                    if '\\' in layout.get(k, ''):
                        cases.append((f'{layout[k]}\\models--{owner}--{model}', repo))
            try:
                check(cases)
            except AssertionError as e:
                raise AssertionError(f'layout={name}: {e}') from e
    return True


def test_list_hfcache_names():
    cache = os.path.join(work_dir, 'hfcache')
    repos = [f'{owner}/{model}' for owner in owners]
    for repo in repos:
        os.makedirs(os.path.join(cache, 'models--' + repo.replace('/', '--'), 'snapshots', '0123abcd'))
    os.makedirs(os.path.join(cache, 'blobs')) # not a model folder
    with folders(hfcache_dir=cache):
        found = {os.path.basename(info.filename): info.name for info in sd_models.list_hfcache()}
    wrong = {folder: name for folder, name in found.items() if folder != 'models--' + name.replace('/', '--')}
    assert len(found) == len(repos), f'listed {len(found)} of {len(repos)}'
    assert not wrong, f'{len(wrong)} of {len(found)} names wrong, first: {next(iter(wrong.items()))}'
    return True


def run_all():
    log.warning('=== Path to repo ===')
    cat = category('names')
    for fn in [
        test_names_built_by_the_app,
        test_cache_folder_names,
        test_hub_urls,
    ]:
        run_test(cat, fn)
    cat = category('folders')
    for fn in [
        test_paths_in_model_folders,
        test_list_hfcache_names,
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
