import os
import shutil
import tempfile
from collections import namedtuple
from pathlib import Path
from PIL import Image
from modules import shared, paths
from modules.logger import log


Savedfile = namedtuple("Savedfile", ["name"])
debug = log.trace if os.environ.get('SD_PATH_DEBUG', None) is not None else lambda *args, **kwargs: None


def register_tmp_file(gradio, filename):
    if hasattr(gradio, 'temp_file_sets'):
        gradio.temp_file_sets[0] = gradio.temp_file_sets[0] | {os.path.abspath(filename)}


ffprobe_warned = False


def patch_video_conversion():
    """Route gradio's video preview probe and conversion through av; its ffmpeg and ffprobe CLI calls remain only for when av cannot be imported.

    gradio's Video component looks the three functions up on processing_utils at call time and probes only when ffmpeg_installed() is true."""
    try:
        import gradio.processing_utils as processing_utils
        original_probe = processing_utils.video_is_playable
        original_convert = processing_utils.convert_video_to_playable_mp4
        if getattr(original_convert, '_sdnext_preserve_original', False):
            return
        from modules.video_models import video_convert
        from modules.video_models.video_utils import check_av

        def ffmpeg_installed():
            return bool(shared.opts.ui_video_convert)

        def video_is_playable(video_path):
            global ffprobe_warned # pylint: disable=global-statement
            av = check_av()
            if av is not None:
                return video_convert.is_playable(av, os.fspath(video_path))
            try:
                return original_probe(video_path)
            except Exception as e: # ffmpy raises FFExecutableNotFoundError for a missing ffprobe, which gradio does not catch
                if not ffprobe_warned:
                    log.warning(f'Video conversion: av unavailable and ffprobe failed, previews shown as saved: {e}')
                    ffprobe_warned = True
                return True

        def convert_video_to_playable_mp4(video_path):
            if not shared.opts.ui_video_convert:
                return video_path
            video_path = os.fspath(video_path)
            temp_dir = shared.opts.temp_dir or os.path.join(paths.temp_dir, 'gradio')
            os.makedirs(temp_dir, exist_ok=True)
            av = check_av()
            if av is not None:
                return video_convert.convert_for_preview(av, video_path, temp_dir)
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(video_path).suffix or '.mp4', dir=temp_dir) as tmp:
                temp_path = tmp.name
            converted_path = temp_path
            try:
                shutil.copy2(video_path, temp_path)
                converted_path = original_convert(temp_path)
                log.debug(f'Video conversion: original="{video_path}" converted="{converted_path}"')
                return converted_path
            finally:
                if converted_path != temp_path and os.path.exists(temp_path): # the converter writes beside the copy
                    os.remove(temp_path)

        for fn in (ffmpeg_installed, video_is_playable, convert_video_to_playable_mp4):
            fn._sdnext_preserve_original = True # pylint: disable=protected-access
        processing_utils.ffmpeg_installed = ffmpeg_installed
        processing_utils.video_is_playable = video_is_playable
        processing_utils.convert_video_to_playable_mp4 = convert_video_to_playable_mp4
    except Exception as e:
        log.error(f'Video conversion: {e}')


def check_tmp_file(gradio, filename):
    ok = False
    if hasattr(gradio, 'temp_file_sets'):
        ok = ok or any(filename in fileset for fileset in gradio.temp_file_sets)
    # Check resolved output paths (base + specific)
    base_samples = shared.opts.outdir_samples
    base_grids = shared.opts.outdir_grids
    resolved_paths = [paths.resolve_output_path(base, specific) for base, specific in (
        (base_samples, shared.opts.outdir_txt2img_samples),
        (base_samples, shared.opts.outdir_img2img_samples),
        (base_samples, shared.opts.outdir_extras_samples),
        (base_samples, shared.opts.outdir_control_samples),
        (base_samples, shared.opts.outdir_save),
        (base_samples, shared.opts.outdir_video),
        (base_samples, shared.opts.outdir_init_images),
        (base_grids, shared.opts.outdir_txt2img_grids),
        (base_grids, shared.opts.outdir_img2img_grids),
        (base_grids, shared.opts.outdir_control_grids),
    ) if specific or base] # an empty folder with an empty base resolves to '.', the install folder: every file in it would pass
    # Also check base folders directly if set
    if base_samples:
        resolved_paths.append(base_samples)
    if base_grids:
        resolved_paths.append(base_grids)
    for path in resolved_paths:
        if path:
            try:
                ok = ok or Path(path).resolve() in Path(filename).resolve().parents
            except Exception:
                pass
    return ok


def upload_folder():
    """The folder of gradio's uploads and copies, as gradio picks it, which does not read the temp_dir option"""
    return os.environ.get('GRADIO_TEMP_DIR') or os.path.join(tempfile.gettempdir(), 'gradio')


def check_input_file(filename):
    """The client may name this file as the value of a file, video or audio input: one in the folder of gradio's uploads and copies, or in the allowed folders, but never the secrets or auth file"""
    from modules.api.helpers import allowed_folders, is_credentials_file, is_foreign_share
    from modules.ui_gallery import media_allowed
    if is_foreign_share(filename, allowed_folders((upload_folder(), *(shared.demo.allowed_paths if shared.demo is not None else ())))):
        return False
    return not is_credentials_file(filename) and (Path(upload_folder()).resolve() in Path(filename).resolve().parents or media_allowed(filename))


def open_gallery_image(item):
    """Open an image of a gallery that a script takes as its input: the client sends the name of the file, in the page as in an api request"""
    from modules.api.helpers import is_credentials_file
    fn = os.path.normpath(item['name'])
    if is_credentials_file(fn) or not (check_tmp_file(shared.demo, fn) or check_input_file(fn)):
        raise PermissionError(f'file not allowed: {fn}')
    return Image.open(fn)


def pil_to_temp_file(self, img: Image.Image, dir: str, format="png") -> str: # pylint: disable=redefined-builtin,unused-argument
    folder = dir
    already_saved_as = getattr(img, 'already_saved_as', None)
    exists = os.path.isfile(already_saved_as) if already_saved_as is not None else False
    debug(f'Image lookup: {already_saved_as} exists={exists}')
    if already_saved_as and exists:
        register_tmp_file(shared.demo, already_saved_as)
        file_obj = Savedfile(already_saved_as)
        name = file_obj.name
        debug(f'Image registered: {name}')
        return name

    mp = round(img.width * img.height / 1000 / 1000, 2)
    if mp > shared.opts.image_max_size:
        log.warning(f'Save temp: width={img.width} height={img.height} mp={mp} max={shared.opts.image_max_size} image too large')
        scale = shared.opts.image_max_size * 1000 / mp
        img = img.resize((int(img.width * scale), int(img.height * scale)), resample=Image.Resampling.NEAREST)

    if shared.opts.temp_dir != "":
        folder = shared.opts.temp_dir
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
        log.debug(f'Created temp folder: path="{folder}"')
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png", dir=folder) as tmp:
        name = tmp.name
        from modules.image.save import save_image_to_file
        save_image_to_file(img, name, image_format='png', pnginfo=img.info, lossless=True)
        img.already_saved_as = name
        size = os.path.getsize(name)
        log.debug(f'Save temp: image="{name}" width={img.width} height={img.height} size={size}')
        shared.state.image_history += 1
    params = ', '.join([f'{k}: {v}' for k, v in img.info.items()])
    params = params[12:] if params.startswith('parameters: ') else params
    if len(params) > 2:
        with open(paths.params_path, "w", encoding="utf8") as file:
            file.write(params)
    return name


# override save to file function so that it also writes PNG info

def on_tmpdir_changed():
    if shared.opts.temp_dir == "":
        return
    register_tmp_file(shared.demo, os.path.join(shared.opts.temp_dir, "x"))


def mark_tmpdir(temp_dir):
    """Record this process as a user of the temp folder and return the pids of other running processes recorded in it.
    Uploads, batch inputs and gallery files of every instance on the machine share the folder unless each sets its own."""
    import psutil
    pid = os.getpid()
    marker = os.path.join(temp_dir, f'sdnext-{pid}.pid')
    with open(f'{marker}.tmp', 'w', encoding='utf8') as f:
        f.write(f'{pid} {psutil.Process(pid).create_time()}')
    os.replace(f'{marker}.tmp', marker) # written before the others are read: of two instances that start together, at least one sees the other
    running = []
    for name in os.listdir(temp_dir):
        if not (name.startswith('sdnext-') and name.endswith('.pid')) or name == os.path.basename(marker):
            continue
        try:
            with open(os.path.join(temp_dir, name), encoding='utf8') as f:
                other, created = f.read().split()
            try:
                alive = abs(psutil.Process(int(other)).create_time() - float(created)) < 2 # the start time tells a reused pid from the process that wrote the marker
            except psutil.NoSuchProcess:
                alive = False
            except psutil.Error: # cannot be read: counted as running
                alive = True
            if alive:
                running.append(int(other))
            else:
                os.remove(os.path.join(temp_dir, name)) # left by an instance that has stopped
        except Exception:
            pass
    return running


def cleanup_tmpdr():
    temp_dir = shared.opts.temp_dir
    if temp_dir == "" or not os.path.isdir(temp_dir):
        temp_dir = os.path.join(paths.temp_dir, "gradio")
    running = []
    try:
        if not os.environ.get('GRADIO_TEMP_DIR', ''): # gradio's default folder, made on its first write: the marker has to be there before that
            os.makedirs(temp_dir, exist_ok=True)
        if os.path.isdir(temp_dir):
            running = mark_tmpdir(temp_dir)
    except Exception as e:
        log.debug(f'Temp folder: path="{temp_dir}" marker: {e}')
    if not os.path.isdir(temp_dir):
        log.info(f'Temp folder: path="{temp_dir}" exists=False')
        return
    if shared.opts.clean_temp_dir_at_start and len(running) > 0: # another running instance may be reading its uploads, batch inputs or gallery files from this folder
        log.info(f'Temp folder: path="{temp_dir}" exists=True cleanup=False running={running}')
        return
    removed = 0
    if shared.opts.clean_temp_dir_at_start:
        from modules.video_models.video_codecs import VIDEO_EXTENSIONS
        from modules.image import IMAGE_EXTENSIONS
        extensions = set(IMAGE_EXTENSIONS) | {f'.{ext}' for ext in VIDEO_EXTENSIONS} # preview copies keep the source container
        for root, _dirs, files in os.walk(temp_dir, topdown=False):
            for name in files:
                try:
                    _, extension = os.path.splitext(name)
                    if extension not in extensions:
                        continue
                    filename = os.path.join(root, name)
                    os.remove(filename)
                    removed += 1
                except Exception:
                    pass
        log.info(f'Temp folder: path="{temp_dir}" exists=True cleanup=True removed={removed}')
    else:
        log.info(f'Temp folder: path="{temp_dir}" exists=True cleanup=False')
