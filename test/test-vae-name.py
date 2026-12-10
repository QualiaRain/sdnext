#!/usr/bin/env python
"""
Offline tests for the VAE name bookkeeping (``sd_vae.loaded_vae_file``), the name the infotext writes as ``VAE:``.

``sd_vae.reload_vae_weights`` loads a VAE file onto the loaded model or puts back the VAE the model had before
the first file. The stored name has to follow the VAE that is on the model.

Covers:

- a file, then the model's own VAE: the name is cleared when the own VAE is back
- two files, then the model's own VAE
- a model that was loaded with a VAE file: that file's name is back together with its VAE
- a file that fails to load: VAE and name stay as they were
- no file and nothing to put back: nothing changes
- the file already in use: not loaded again, its name stays; a file with the same name in another folder still loads
- a model loaded with a VAE file, that file selected again: nothing is loaded and nothing changes
- a VAE loaded while no model is set, as a model load does for its own VAE: no second model load is started

The pipeline and the VAE are stubs, files are empty placeholders. No model, no running server.

Usage:
    python test/test-vae-name.py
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

from modules import sd_vae, sd_models, sd_detect                # pylint: disable=wrong-import-position
from modules.modeldata import model_data                        # pylint: disable=wrong-import-position
from modules.errors import log                                  # pylint: disable=wrong-import-position

results: dict[str, dict] = {}
work_dir = tempfile.mkdtemp(prefix='sdnext-vae-name-')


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


class StubVAE:
    """Stands in for an autoencoder: the loader reads the class of the loaded model's VAE and calls its from_single_file."""

    def __init__(self, source=None):
        self.source = source

    @classmethod
    def from_single_file(cls, path, **kwargs):  # pylint: disable=unused-argument
        if 'broken' in os.path.basename(path):
            raise RuntimeError('stub vae failure')
        return cls(os.path.basename(path))

    def to(self, *args, **kwargs):  # pylint: disable=unused-argument
        return self


def vae_file(name: str) -> str:
    path = os.path.join(work_dir, name)
    with open(path, 'wb'):
        pass
    return path


def with_model(fn, loaded_with: str | None = None):
    """Run ``fn(pipe)`` with a stub pipeline as the loaded model; ``loaded_with`` loads it with that VAE file, the way a model load passes one in."""
    info = SimpleNamespace(filename=os.path.join(work_dir, 'stub-model.safetensors'), path=os.path.join(work_dir, 'stub-model.safetensors'), name='stub')
    pipe = SimpleNamespace(vae=StubVAE(), sd_checkpoint_info=info)
    saved = model_data.sd_model, sd_vae.loaded_vae_file, sd_models.set_diffuser_options, sd_models.move_model, sd_detect.detect_pipeline, sd_detect.get_load_config
    sd_models.set_diffuser_options = lambda sd_model, vae=None, op='model', **kwargs: setattr(sd_model, 'vae', vae) # pylint: disable=unused-argument
    sd_models.move_model = lambda *args, **kwargs: None
    sd_detect.detect_pipeline = lambda *args, **kwargs: (None, 'Stable Diffusion')
    sd_detect.get_load_config = lambda *args, **kwargs: None
    model_data.sd_model = pipe
    sd_vae.loaded_vae_file = None
    try:
        if loaded_with is not None:
            pipe.vae = sd_vae.load_vae(info.path, vae_file(loaded_with), 'test')
        return fn(pipe)
    finally:
        model_data.sd_model, sd_vae.loaded_vae_file, sd_models.set_diffuser_options, sd_models.move_model, sd_detect.detect_pipeline, sd_detect.get_load_config = saved


def test_own_vae_back_clears_the_name():
    """Red before the fix: the name stayed at the file after the model's own VAE was put back."""
    def run(pipe):
        own = pipe.vae
        sd_vae.reload_vae_weights(pipe, vae_file=vae_file('first.safetensors'))
        assert pipe.vae.source == 'first.safetensors' and sd_vae.loaded_vae_file == 'first.safetensors', (pipe.vae.source, sd_vae.loaded_vae_file)
        sd_vae.reload_vae_weights(pipe, vae_file=None)
        assert pipe.vae is own, 'the own VAE is not back'
        assert sd_vae.loaded_vae_file is None, f'own VAE in use, name says {sd_vae.loaded_vae_file!r}'
        return True
    return with_model(run)


def test_two_files_then_own_vae():
    def run(pipe):
        own = pipe.vae
        sd_vae.reload_vae_weights(pipe, vae_file=vae_file('first.safetensors'))
        sd_vae.reload_vae_weights(pipe, vae_file=vae_file('second.safetensors'))
        assert pipe.vae.source == 'second.safetensors' and sd_vae.loaded_vae_file == 'second.safetensors', (pipe.vae.source, sd_vae.loaded_vae_file)
        sd_vae.reload_vae_weights(pipe, vae_file=None)
        assert pipe.vae is own and sd_vae.loaded_vae_file is None, (pipe.vae.source, sd_vae.loaded_vae_file)
        sd_vae.reload_vae_weights(pipe, vae_file=vae_file('first.safetensors'))
        assert pipe.vae.source == 'first.safetensors' and sd_vae.loaded_vae_file == 'first.safetensors', (pipe.vae.source, sd_vae.loaded_vae_file)
        return True
    return with_model(run)


def test_model_loaded_with_a_file_gets_its_name_back():
    """A model loaded with a VAE file has that VAE as the one to put back: its name returns with it."""
    def run(pipe):
        assert sd_vae.loaded_vae_file == 'startup.safetensors', sd_vae.loaded_vae_file
        sd_vae.reload_vae_weights(pipe, vae_file=vae_file('first.safetensors'))
        assert sd_vae.loaded_vae_file == 'first.safetensors', sd_vae.loaded_vae_file
        sd_vae.reload_vae_weights(pipe, vae_file=None)
        assert pipe.vae.source == 'startup.safetensors', pipe.vae.source
        assert sd_vae.loaded_vae_file == 'startup.safetensors', f'{pipe.vae.source} in use, name says {sd_vae.loaded_vae_file!r}'
        return True
    return with_model(run, loaded_with='startup.safetensors')


def test_failed_load_keeps_vae_and_name():
    def run(pipe):
        sd_vae.reload_vae_weights(pipe, vae_file=vae_file('first.safetensors'))
        sd_vae.reload_vae_weights(pipe, vae_file=vae_file('broken.safetensors'))
        assert pipe.vae.source == 'first.safetensors' and sd_vae.loaded_vae_file == 'first.safetensors', (pipe.vae.source, sd_vae.loaded_vae_file)
        return True
    return with_model(run)


def test_nothing_to_put_back_changes_nothing():
    def run(pipe):
        own = pipe.vae
        sd_vae.reload_vae_weights(pipe, vae_file=None)
        assert pipe.vae is own and sd_vae.loaded_vae_file is None, (pipe.vae.source, sd_vae.loaded_vae_file)
        return True
    return with_model(run)


def test_file_in_use_is_not_loaded_again():
    """Red before the fix: the file already on the model was read from disk again (the stored name is a file name, the request a path)."""
    def run(pipe):
        path = vae_file('first.safetensors')
        sd_vae.reload_vae_weights(pipe, vae_file=path)
        first = pipe.vae
        sd_vae.reload_vae_weights(pipe, vae_file=path)
        assert pipe.vae is first, 'the file in use was loaded again'
        assert sd_vae.loaded_vae_file == 'first.safetensors', sd_vae.loaded_vae_file
        os.makedirs(os.path.join(work_dir, 'other'), exist_ok=True)
        sd_vae.reload_vae_weights(pipe, vae_file=vae_file(os.path.join('other', 'first.safetensors')))
        assert pipe.vae is not first and pipe.vae.source == 'first.safetensors', 'a file with the same name in another folder was not loaded'
        return True
    return with_model(run)


def test_model_loaded_with_a_file_keeps_it_when_selected_again():
    def run(pipe):
        startup = pipe.vae
        sd_vae.reload_vae_weights(pipe, vae_file=os.path.join(work_dir, 'startup.safetensors'))
        assert pipe.vae is startup, 'the file the model was loaded with was loaded again'
        assert not hasattr(pipe, 'original_vae') and sd_vae.loaded_vae_file == 'startup.safetensors', (hasattr(pipe, 'original_vae'), sd_vae.loaded_vae_file)
        return True
    return with_model(run, loaded_with='startup.safetensors')


def test_vae_preload_starts_no_model_load():
    """Red before the fix: the loader read shared.sd_model, which loads the selected model when none is set, so a model load that preloads its VAE ran twice."""
    from modules import shared
    loads = []
    saved = model_data.sd_model, model_data.locked, shared.opts.data.get('sd_model_checkpoint'), sd_models.reload_model_weights, sd_detect.detect_pipeline, sd_detect.get_load_config
    sd_models.reload_model_weights = lambda *args, **kwargs: loads.append(kwargs) # the getter of shared.sd_model calls this
    sd_detect.detect_pipeline = lambda *args, **kwargs: (None, 'Stable Diffusion')
    sd_detect.get_load_config = lambda *args, **kwargs: None
    model_data.sd_model, model_data.locked, shared.opts.data['sd_model_checkpoint'] = None, False, 'stub'
    try:
        sd_vae.load_vae(os.path.join(work_dir, 'stub-model.safetensors'), vae_file('preload.safetensors'), 'test')
        assert len(loads) == 0, f'model loads started: {len(loads)}'
        return True
    finally:
        model_data.sd_model, model_data.locked, shared.opts.data['sd_model_checkpoint'], sd_models.reload_model_weights, sd_detect.detect_pipeline, sd_detect.get_load_config = saved


def run_all():
    log.warning('=== VAE name ===')
    cat = category('reload')
    for fn in [
        test_own_vae_back_clears_the_name,
        test_two_files_then_own_vae,
        test_model_loaded_with_a_file_gets_its_name_back,
        test_failed_load_keeps_vae_and_name,
        test_nothing_to_put_back_changes_nothing,
        test_file_in_use_is_not_loaded_again,
        test_model_loaded_with_a_file_keeps_it_when_selected_again,
        test_vae_preload_starts_no_model_load,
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
