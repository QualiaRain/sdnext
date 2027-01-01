#!/usr/bin/env python
"""
Offline test for the HDR script's 16-bit PNG save on paths with non-ASCII characters,
and for the folder that script and differential diffusion save to.

``cv2.imwrite`` writes nothing and returns False for such paths on Windows; the script encodes
with ``cv2.imencode`` and writes the bytes itself. The ``cv2.imwrite`` control is logged so a
Windows run shows the failure the save avoids.

No running server required.

Usage:
    python test/test-hdr-save.py
"""

import os
import sys
import time
import shutil
import tempfile
import importlib.util
from types import SimpleNamespace
from unittest.mock import patch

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

import cv2                                                           # pylint: disable=wrong-import-position
import numpy as np                                                   # pylint: disable=wrong-import-position
from PIL import Image                                                # pylint: disable=wrong-import-position
from modules import processing, shared                               # pylint: disable=wrong-import-position
from modules.errors import log                                       # pylint: disable=wrong-import-position

results = {'passed': 0, 'failed': 0}
work_dir = tempfile.mkdtemp(prefix='sdnext-hdr-save-', suffix='-work')


def load_hdr_script(name='hdr_sd'):
    spec = importlib.util.spec_from_file_location(f'{name}_script', os.path.join(script_dir, 'scripts', f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hdr_array() -> np.ndarray:
    """16-bit three-channel gradient, the dtype and layout HDRScript.merge returns."""
    y, x = np.mgrid[0:32, 0:48]
    return np.stack([x * 1300, y * 2000, (x + y) * 800], axis=-1).astype(np.uint16)


def test_hdr_png_round_trip_on_non_ascii_path():
    hdr = load_hdr_script()
    folder = os.path.join(work_dir, 'выход 出力') # Cyrillic and CJK
    os.makedirs(folder)
    array = hdr_array()
    control = os.path.join(folder, 'control.png')
    log.info(f'  control: cv2.imwrite non-ascii path returned={cv2.imwrite(control, array)} file={os.path.isfile(control)}')
    fn = os.path.join(folder, 'image-ü-hdr.png')
    assert hdr.save_hdr_png(fn, array) is True, 'save reported failure'
    assert os.path.isfile(fn), f'no file at "{fn}"'
    read = cv2.imdecode(np.fromfile(fn, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert read is not None and read.dtype == np.uint16 and read.shape == array.shape, f'read back {None if read is None else (read.dtype, read.shape)}'
    assert np.array_equal(read, array), 'pixels changed in the round trip'


def test_images_are_saved_below_the_base_folder():
    base = os.path.join(work_dir, 'base')
    image = Image.new('RGB', (64, 64), 'gray')
    saved = []

    def save_image(_image, path, *_args, **_kwargs):
        saved.append(path)
        return os.path.join(path, 'image.png'), None, None

    hdr, diff = load_hdr_script(), load_hdr_script('differential_diffusion')
    with patch.dict(shared.opts.data, {'outdir_samples': base, 'outdir_save': 'outputs/save', 'outdir_init_images': 'outputs/inputs', 'save_init_img': True}), patch.object(hdr.images, 'save_image', save_image):
        with patch.object(hdr, 'shared', SimpleNamespace(sd_model_type='sd', opts=shared.opts)), patch.object(hdr, 'save_hdr_png') as save_hdr_png, patch.object(hdr, 'get_processed'), \
             patch.object(processing, 'fix_seed'), patch.object(processing, 'process_images', lambda p: SimpleNamespace(images=[image], info='')):
            hdr.HDRScript().run(SimpleNamespace(seed=1, prompt='', task_args={}), 0.65, True, False, 1.0, 1.0, 1.0)
        diff.DifferentialDiffusionScript().depthmap(image, image.convert('L'), 'None', 1.0, False)
    folders = [os.path.join(base, 'outputs', name) for name in ('save', 'inputs')]
    assert saved == folders, f'saved to {saved}'
    assert save_hdr_png.call_args.args[0] == os.path.join(folders[0], 'image-hdr.png'), f'hdr saved to {save_hdr_png.call_args.args[0]}'


def run_all():
    log.warning('=== HDR save ===')
    for fn in [test_hdr_png_round_trip_on_non_ascii_path, test_images_are_saved_below_the_base_folder]:
        try:
            fn()
            results['passed'] += 1
            log.info(f'  PASS: {fn.__name__}')
        except AssertionError as e:
            results['failed'] += 1
            log.error(f'  FAIL: {fn.__name__} ({e})')
        except Exception as e:  # pylint: disable=broad-except
            results['failed'] += 1
            log.error(f'  FAIL: {fn.__name__} (exception: {type(e).__name__}: {e})')
    log.warning(f"Total: {results['passed']} passed, {results['failed']} failed")
    return results['failed'] == 0


if __name__ == '__main__':
    t0 = time.time()
    try:
        ok = run_all()
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    log.warning(f'Total time: {time.time() - t0:.2f}s')
    sys.exit(0 if ok else 1)
