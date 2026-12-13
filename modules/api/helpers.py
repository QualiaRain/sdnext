import io
import os
import base64
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote
from PIL import Image
from fastapi.exceptions import HTTPException
from modules import shared, sd_samplers
from modules.logger import log


_upload_store_getter = None
MAX_B64_BYTES = 512 * 1024 * 1024 # base64 expands ~4/3 and the response is built in memory; larger artifacts are fetched by path instead
debug = os.environ.get('SD_PATH_DEBUG', None) is not None


def register_upload_store(getter_fn):
    global _upload_store_getter # pylint: disable=global-statement
    _upload_store_getter = getter_fn


def validate_sampler_name(name):
    if sd_samplers.is_separator(name):  # dropdown divider, not a selectable sampler
        raise HTTPException(status_code=404, detail="Sampler not found")
    config = sd_samplers.all_samplers_map.get(name, None)
    if config is not None:
        return name
    # accept case-insensitive and alias variants, returning the canonical name so the
    # exact-match lookup in create_sampler resolves instead of silently using the model default
    if isinstance(name, str) and name not in ('', 'None'):
        sampler = sd_samplers.find_sampler(name)
        if sampler is not None:
            return sampler.name
    raise HTTPException(status_code=404, detail="Sampler not found")


def decode_base64_to_image(encoding, quiet=False, keep_alpha=False, preserve_mode=False, metadata=False):
    if encoding is None:
        return None
    if isinstance(encoding, str) and encoding.startswith("upload:"):
        return _resolve_upload_ref(encoding, quiet)
    if encoding.startswith("data:image/"):
        parts = encoding.split(";", 1)
        if len(parts) == 2:
            parts2 = parts[1].split(",", 1)
            encoding = parts2[1] if len(parts2) == 2 else parts2[0]
    try:
        decoded = base64.b64decode(encoding)
        data = io.BytesIO(decoded)
        image = Image.open(data)
        if metadata: # the image as opened: a converted copy keeps image.info but not the tiff tags
            image.load()
            return image
        if preserve_mode:
            image.load()
            return image.copy()
        image = image.convert('RGBA') if keep_alpha else image.convert('RGB')
        return image
    except Exception as e:
        log.warning(f'API cannot decode image: {e}')
        # from modules import errors
        # errors.display(e, 'API cannot decode image')
        if not quiet:
            raise HTTPException(status_code=400, detail="Invalid encoded image") from e # data the client sent that cannot be decoded is a client error, like an unknown upload reference
        return None


def _resolve_upload_ref(encoding: str, quiet: bool = False):
    ref_id = encoding[len("upload:"):]
    try:
        if _upload_store_getter is None:
            raise RuntimeError("Upload store not registered")
        store = _upload_store_getter()
        image = store.resolve_to_image(ref_id)
        if image is not None:
            return image
    except Exception as e:
        log.warning(f'API cannot resolve upload ref={ref_id}: {e}')
        if not quiet:
            raise HTTPException(status_code=400, detail=f"Upload reference not found: {encoding}") from e
        return None
    if not quiet:
        raise HTTPException(status_code=400, detail=f"Upload reference not found: {encoding}")
    return None


def encode_pil_to_base64(image, ext: str | None = None):
    if not isinstance(image, Image.Image):
        log.error('API cannot encode image: not a PIL image')
        return ''
    buffered = io.BytesIO()
    from modules.image.save import save_image_to_file
    extension = ext or shared.opts.samples_format
    image_format = Image.registered_extensions().get(f'.{extension.lower()}', None if ext else 'PNG') # the file format option can name a format pillow cannot write, such as exr: sent as png like the ui gallery shows it
    if image_format is None: # a format the caller asked for by name is a client error, not a server fault
        raise HTTPException(status_code=400, detail=f"Unsupported image format: {ext[:32]!r}, use a file extension such as png, jpg or webp")
    try:
        save_image_to_file(image, buffered, image_format, exifinfo=image.info.get('parameters', ''), pnginfo=image.info)
    except (KeyError, OSError, ValueError) as e: # pillow reads the format but has no encoder for it (KeyError) or the format cannot hold this image mode (OSError, or ValueError from some encoders such as blp, eps, pcx)
        if not ext:
            raise
        raise HTTPException(status_code=400, detail=f"Unsupported image format: {ext[:32]!r}, {image_format} cannot be written: {e}") from e
    b64 = base64.b64encode(buffered.getvalue())
    return b64


def encode_file_to_base64(fn: str, max_bytes: int = MAX_B64_BYTES) -> str | None:
    try:
        if fn is None or not os.path.isfile(fn):
            return None
        size = os.path.getsize(fn)
        if size > max_bytes:
            log.warning(f'API cannot encode file: fn="{fn}" size={size} max={max_bytes}')
            return None
        with open(fn, 'rb') as f:
            return base64.b64encode(f.read()).decode('ascii')
    except Exception as e:
        log.warning(f'API cannot encode file: fn="{fn}" {e}')
        return None


def upscaler_to_index(name: str):
    try:
        return [x.name.lower() for x in shared.sd_upscalers].index(name.lower())
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid upscaler, needs to be one of these: {' , '.join([x.name for x in shared.sd_upscalers])}") from e


def sanitize_filename(filename):
    import unicodedata
    # starting reference: <https://learn.microsoft.com/en-us/windows/win32/fileio/naming-a-file>
    invalid_chars = (
        "#<>\"'`"                         # ASCII quote and backtick
        "’‚‛\u2018\u2019\u201B"           # smart single quotes and variants # noqa: RUF001
        "\u02BB"                          # modifier letter turned comma
        "\u201C\u201D\u201F"              # smart double quotes and variants
        "|?*^%$\u00A0\u2013\u2014\n\t\r"  # pipes, wildcards, percent, currency, NBSP, dashes, control chars
    )
    invalid_folder = ':'
    invalid_files = ['CON', 'PRN', 'AUX', 'NUL', 'NULL', 'COM0', 'COM1', 'LPT0', 'LPT1']
    invalid_prefix = ', '
    invalid_suffix = '.,_ '
    fn, ext = os.path.splitext(unicodedata.normalize('NFKC', filename))
    fn = fn.strip()
    ext = ext.strip()
    parts = Path(fn).parts
    newparts = []
    for i, part in enumerate(parts):
        part = part.translate({ ord(x): '_' for x in invalid_chars })
        if i > 0 or (len(part) >= 2 and part[1] != invalid_folder): # skip drive, otherwise remove
            part = part.translate({ ord(x): '_' for x in invalid_folder })
        part = part.lstrip(invalid_prefix).rstrip(invalid_suffix)
        if part in invalid_files: # reserved names
            [part := part.replace(word, '_') for word in invalid_files] # pylint: disable=expression-not-assigned
        newparts.append(part)
    fn = str(Path(*newparts))
    fn = fn.replace('  ', ' ').strip()
    max_length = max(256 - len(ext), os.statvfs(__file__).f_namemax - 32 if hasattr(os, 'statvfs') else 256 - len(ext))
    while len(os.path.abspath(fn)) > max_length:
        fn = fn[:-1]
    fn += ext
    return fn


@lru_cache(maxsize=16)
def allowed_folders(folders: tuple[str, ...]) -> tuple[Path, ...]:
    return tuple({Path(folder).absolute() for folder in folders} | {Path(folder).resolve() for folder in folders}) # resolved forms match files reached through symlinks


def is_credentials_file(file: str) -> bool: # the secrets file holds the tokens the options api leaves out of its answers, the auth file holds passwords
    for fn in (shared.opts.secretsfn, shared.cmd_opts.auth_file):
        try:
            if fn and os.path.samefile(file, fn): # any spelling, case on case-insensitive disks, links
                return True
        except (OSError, ValueError): # missing file, or a name with a null byte
            pass
    return False


def is_protected_folder(fn: str) -> bool: # folders the app itself uses, which a folder delete must never remove: the install, data and models folders with their direct children, the allowed roots, and every folder an option names, with their parents
    from modules import paths

    def identities(folders): # device and inode, so any spelling of a folder matches: case on case-insensitive disks, bind mounts
        found = set()
        for folder in folders:
            try:
                st = os.stat(folder)
                if st.st_ino: # some network disks report no inode
                    found.add((st.st_dev, st.st_ino))
            except (OSError, ValueError):
                pass
        return found

    resolved = Path(fn).resolve()
    roots = {Path(folder).resolve() for folder in (paths.script_path, paths.data_path, paths.models_path)}
    holders = {Path(folder).resolve() for folder in (shared.opts.ckpt_dir, shared.opts.diffusers_dir, shared.opts.hfcache_dir) if folder} # the models list deletes the folders in these, also when one of them is the models folder itself
    parent = identities([resolved.parent])
    if (parent & (identities(roots) - identities(holders))) if parent else (resolved.parent in roots - holders): # app top-level folders such as modules, extensions-builtin, outputs or models/Reference
        return True
    folders = [*roots, *(shared.demo.allowed_paths if shared.demo is not None else [])]
    for key, info in shared.opts.data_labels.items():
        value = getattr(shared.opts, key, None) if getattr(info, 'folder', False) else None
        if not isinstance(value, str) or not value.strip():
            continue
        if key.startswith('outdir_') and key not in ('outdir_samples', 'outdir_grids'): # relative output folders are below their base folder
            value = paths.resolve_output_path(shared.opts.outdir_grids if '_grids' in key else shared.opts.outdir_samples, value)
        folders.append(value)
    for cred in (shared.opts.secretsfn, shared.cmd_opts.auth_file): # the folders that hold the secrets and auth files, also through a link: validate_path accepts a folder before its credentials-file check
        if isinstance(cred, str) and cred.strip():
            folders.extend((os.path.dirname(os.path.abspath(cred)), os.path.dirname(os.path.realpath(cred))))
    protected = {Path(f).resolve() for f in folders}
    if any(resolved == folder or resolved in folder.parents for folder in protected):
        return True
    ancestors = set()
    for folder in protected:
        ancestors.update((folder, *folder.parents))
    return bool(identities([resolved]) & identities(ancestors))


def validate_path(fn: str, allowed_dirs: list[str] | None = None, allowed_folder: bool = False, allowed_file: bool = False):
    if shared.demo is None:
        raise HTTPException(status_code=503, detail="server not ready")
    if not fn.strip():
        raise HTTPException(status_code=400, detail="file path is required")

    allowed = allowed_folders(tuple(shared.demo.allowed_paths))
    if allowed_dirs is not None:
        allowed += allowed_folders(tuple(allowed_dirs))
    decoded = unquote(fn).replace('%3A', ':')
    existing = None if allowed_file else next((name for name in (fn, decoded) if os.path.exists(name) and any(folder in Path(name).resolve().parents for folder in allowed)), None) # an existing file or folder inside the allowed folders is used as named, as given first and decoded once only when that does not exist, so a name with a literal %XX is not taken for its decoded sibling: the file-name sanitizer rewrites names to another existing file, or to none; outside paths keep the sanitized lookup, so answers tell nothing about what exists there
    sanitized = existing or sanitize_filename(decoded)
    resolved = Path(sanitized).resolve()
    if not any(folder in resolved.parents for folder in allowed):
        if debug:
            log.error(f'API validate allowed: fn="{fn}" sanitized="{sanitized}" resolved="{resolved}" parents={resolved.parents} allowed={allowed}')
        raise HTTPException(status_code=403, detail=f"file not allowed: {resolved}")
    if resolved.is_dir():
        if allowed_folder:
            return str(resolved)
        if debug:
            log.error(f'API validate folder: fn="{fn}" sanitized="{sanitized}" resolved="{resolved}" parents={resolved.parents} allowed={allowed}')
        raise HTTPException(status_code=403, detail=f"directory not allowed: {resolved}")
    if not resolved.is_file():
        if allowed_file:
            return str(resolved)
        if debug:
            log.error(f'API validate file:: fn="{fn}" sanitized="{sanitized}" resolved="{resolved}" parents={resolved.parents} allowed={allowed}')
        raise HTTPException(status_code=404, detail=f"file not found: {resolved}")
    if is_credentials_file(str(resolved)): # inside an allowed folder by default, such as secrets.json in the install folder
        raise HTTPException(status_code=403, detail="file not allowed")
    return str(resolved)
