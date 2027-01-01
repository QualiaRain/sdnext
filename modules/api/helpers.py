import io
import os
import base64
import binascii
import ntpath
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote
from PIL import Image, UnidentifiedImageError
from fastapi.exceptions import HTTPException
from modules import shared, sd_samplers
from modules.logger import log


_upload_store_getter = None
_B64_WHITESPACE = str.maketrans('', '', ' \t\r\n')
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


def decode_base64_to_image(encoding, quiet=False, keep_alpha=False, preserve_mode=False, convert=True, *, preserve_transparency=False):
    if encoding is None:
        return None
    if isinstance(encoding, str) and encoding.startswith("upload:"):
        return _resolve_upload_ref(encoding, quiet)
    status_code = 500
    try:
        try:
            if isinstance(encoding, str):
                payload = encoding.strip()
                if payload.startswith("data:image/"):
                    parts = payload.split(";", 1)
                    if len(parts) == 2:
                        parts2 = parts[1].split(",", 1)
                        payload = parts2[1] if len(parts2) == 2 else parts2[0]
                payload = payload.translate(_B64_WHITESPACE)
            elif isinstance(encoding, (bytes, bytearray)):
                payload = bytes(encoding).translate(None, b' \t\r\n')
            else:
                raise TypeError(f'Expected base64 string or bytes, got {type(encoding).__name__}')
            if not payload:
                raise ValueError('Empty base64 image payload')
            decoded = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            status_code = 400 # clear input rejection: malformed or empty base64 payload
            raise
        data = io.BytesIO(decoded)
        try:
            image = Image.open(data)
            if not convert:
                image.load()
                return image # as opened: convert() and copy() drop format metadata such as TIFF tag_v2
            if preserve_mode:
                image.load()
                return image.copy()
            if keep_alpha or (preserve_transparency and image.has_transparency_data):
                return image.convert('RGBA')
            return image.convert('RGB')
        except (UnidentifiedImageError, Image.DecompressionBombError):
            status_code = 400 # clear input rejection: unidentifiable image or active pixel limit; keep ambiguous Pillow/decoder errors at 500
            raise
    except Exception as e:
        log.warning(f'API cannot decode image: {e}')
        if not quiet:
            raise HTTPException(status_code=status_code, detail="Invalid encoded image") from e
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
    try:
        image_format = Image.registered_extensions()[f'.{extension.lower()}']
    except Exception:
        image_format = extension.upper()
    try:
        save_image_to_file(image, buffered, image_format, exifinfo=image.info.get('parameters', ''), pnginfo=image.info)
    except Exception as e:
        if ext:
            if not isinstance(e, (KeyError, OSError, ValueError)):
                raise
            raise HTTPException(status_code=400, detail=f"Unsupported image format: {ext[:32]!r}, {image_format[:32]} cannot be written: {e}") from e # a format the caller asked for by name is a client error: unknown or without an encoder (KeyError), or it cannot hold this image mode (OSError, or ValueError from some encoders such as blp, eps, pcx)
        if image_format == 'PNG':
            raise
        log.warning(f'API encode image: format={image_format} fallback=PNG {e}') # the file format option can name a format that cannot be written here, such as exr without its package
        buffered = io.BytesIO()
        save_image_to_file(image, buffered, 'PNG', exifinfo=image.info.get('parameters', ''), pnginfo=image.info)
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


def upscaler_to_index(name: str, names=None):
    if names is None:
        names = [x.name for x in shared.sd_upscalers]
    try:
        return [x.lower() for x in names].index(name.lower())
    except (AttributeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid upscaler, needs to be one of these: {' , '.join(names)}") from e


def validate_upscaler_name(name, names):
    if name in (None, '', 'None') or name in names:
        return name
    return names[upscaler_to_index(name, names)]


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
    while fn and len(os.path.abspath(fn)) > max_length: # an empty name stands for the current folder, which can be longer than the limit on its own: with a long extension the limit has no lower bound where statvfs is missing
        fn = fn[:-1]
    fn += ext
    return fn


@lru_cache(maxsize=16)
def allowed_folders(folders: tuple[str, ...]) -> tuple[Path, ...]:
    return tuple({Path(folder).absolute() for folder in folders} | {Path(folder).resolve() for folder in folders}) # resolved forms match files reached through symlinks


def is_foreign_share(fn: str, folders: tuple[Path, ...]) -> bool:
    """Whether a name is on a network share of Windows that holds none of the folders: already looking for the file signs in to the server it names, and a style can name one."""
    def share(name):
        name = str(name).replace('/', '\\').lower()
        return (ntpath.splitdrive(name)[0] or name) if name.startswith(('\\\\', '\\??\\')) else ''

    return os.name == 'nt' and share(fn) not in ('', *[share(folder) for folder in folders])


def is_credentials_file(file: str) -> bool: # the secrets file holds the tokens the options api leaves out of its answers, the auth file holds passwords
    secrets = shared.opts.secretsfn
    for fn in (secrets, f'{secrets}.bad' if secrets else None, shared.cmd_opts.auth_file): # .bad is the copy options_handler.keep_unreadable makes of a secrets file that does not parse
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
    if shared.demo is not None and not any(folder == resolved or folder in resolved.parents for folder in allowed_folders(tuple(shared.demo.allowed_paths))): # reached through a link inside an allowed folder: validate_path accepts it, but its content is not the app's to delete
        return True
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


def validate_output_folder(folder: str):
    """Images of a request go below the configured output folders or another allowed folder; the folder does not have to exist."""
    from modules.paths import resolve_output_path
    roots = list(shared.demo.allowed_paths) if shared.demo is not None else []
    for key in shared.opts.data_labels:
        value = getattr(shared.opts, key, None) if key.startswith('outdir_') else None
        if isinstance(value, str) and value.strip():
            roots.append(resolve_output_path(shared.opts.outdir_grids if '_grids' in key else shared.opts.outdir_samples, value)) # relative output folders are below their base folder
    allowed = allowed_folders(tuple(roots))
    if is_foreign_share(folder, allowed):
        raise HTTPException(status_code=400, detail=f"output folder not allowed: {folder}: add it to the allowed folders")
    try:
        path = Path(folder).resolve()
        logical = Path(os.path.abspath(folder))
        forms = [path, logical] if logical.resolve() == path else [path] # as in validate_path: a link inside an allowed folder counts, '..' after a link does not
    except (OSError, RuntimeError, TypeError, ValueError) as e: # not a text, a null byte, a loop of links
        raise HTTPException(status_code=400, detail="invalid output folder") from e
    if not any(root == form or root in form.parents for form in forms for root in allowed):
        raise HTTPException(status_code=400, detail=f"output folder not allowed: {folder}: use a folder below the configured output folders or add it to the allowed folders")


def validate_extra(extra: dict | None) -> dict:
    """Extra attributes a client sets on the processing object, refused or filtered where they would reach files that its own fields do not reach."""
    extra = dict(extra or {})
    for key in extra:
        if key.startswith('_'): # such as __dict__, which replaces every attribute at once
            raise HTTPException(status_code=400, detail=f"extra attribute not allowed: {key}")
    for key in ('outpath_samples', 'outpath_grids'):
        if extra.get(key) not in (None, ''): # none saves nothing, empty saves to the folder of manually saved images
            validate_output_folder(extra[key])
    if 'override_settings' in extra: # set after the init of the processing object, which leaves out the restricted options
        overrides = extra['override_settings'] or {}
        if not isinstance(overrides, dict):
            raise HTTPException(status_code=400, detail="override_settings must be an object")
        extra['override_settings'] = shared.allowed_overrides(overrides)
    return extra


def validate_path(fn: str, allowed_dirs: list[str] | None = None, allowed_folder: bool = False, allowed_file: bool = False, allowed_link: bool = True):
    if shared.demo is None:
        raise HTTPException(status_code=503, detail="server not ready")
    if not fn.strip():
        raise HTTPException(status_code=400, detail="file path is required")

    allowed = allowed_folders(tuple(shared.demo.allowed_paths))
    if allowed_dirs is not None:
        allowed += allowed_folders(tuple(allowed_dirs))
    decoded = unquote(fn).replace('%3A', ':')
    if '\x00' in decoded: # no file has such a name, and every file system call below raises on it
        raise HTTPException(status_code=400, detail="invalid file path")

    def is_allowed(*forms: Path) -> bool: # inside an allowed folder, or the allowed folder itself
        return any(folder == path or folder in path.parents for path in forms for folder in allowed)

    def is_allowed_name(name: str) -> bool: # the lexical form counts only when it leads to the same place: '..' after a symlink does not
        path = Path(name).resolve()
        logical = Path(os.path.abspath(name))
        return is_allowed(path) or (is_allowed(logical) and logical.resolve() == path)

    existing = None if allowed_file else next((name for name in (fn, decoded) if os.path.exists(name) and is_allowed_name(name)), None) # an existing file or folder inside the allowed folders is used as named, as given first and decoded once only when that does not exist, so a name with a literal %XX is not taken for its decoded sibling: the file-name sanitizer rewrites names to another existing file, or to none; outside paths keep the sanitized lookup, so answers tell nothing about what exists there
    sanitized = existing or sanitize_filename(decoded)
    resolved = Path(sanitized).resolve()
    logical = Path(os.path.abspath(sanitized)) # lexically normalized form that preserves symlinks
    # a path may reach an allowed folder through a symlink, or be the allowed folder itself; accept either form
    if not is_allowed_name(sanitized) or not (allowed_link or is_allowed(resolved)): # checked again: the sanitizer can cut a long path so that it ends in '..' after a symlink
        if debug:
            log.error(f'API validate allowed: fn="{fn}" sanitized="{sanitized}" logical="{logical}" resolved="{resolved}" allowed={allowed}')
        raise HTTPException(status_code=403, detail=f"file not allowed: {resolved}")
    if os.path.isdir(resolved): # unlike Path.is_dir, false for a name that is too long for the disk
        if allowed_folder:
            return str(resolved)
        if debug:
            log.error(f'API validate folder: fn="{fn}" sanitized="{sanitized}" resolved="{resolved}" parents={resolved.parents} allowed={allowed}')
        raise HTTPException(status_code=403, detail=f"directory not allowed: {resolved}")
    if not os.path.isfile(resolved):
        if allowed_file:
            return str(resolved)
        if debug:
            log.error(f'API validate file:: fn="{fn}" sanitized="{sanitized}" resolved="{resolved}" parents={resolved.parents} allowed={allowed}')
        raise HTTPException(status_code=404, detail=f"file not found: {resolved}")
    if is_credentials_file(str(resolved)): # inside an allowed folder by default, such as secrets.json in the install folder
        raise HTTPException(status_code=403, detail="file not allowed")
    return str(resolved)
