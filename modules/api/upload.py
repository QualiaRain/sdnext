import asyncio
import os
import tempfile
from pathlib import Path
from pydantic import BaseModel
from fastapi import Request, Header, UploadFile, Form
from fastapi.exceptions import HTTPException
from modules import paths
from modules.logger import log
from modules.images import FilenameGenerator


"""
new endpoint: `/sdapi/v1/upload`
- if path is not given, file fill be uploaded to system temp folder
- if path is given, its considered as relative to sdnext root (datadir) and must exist
- absolute paths or paths outside of sdnext root are not allowed

example using post with form-data:
> curl -X POST "http://localhost:7860/sdapi/v1/upload" -F "file=@sdnext/config.json" -F overwrite=true -F path=data

example using put with raw-bytes:
> curl -X PUT "http://localhost:7860/sdapi/v1/upload" -T sdnext/config.json -H "filename:config.json" -H "path:data" -H "overwrite:true"
"""


class ResUpload(BaseModel):
    input: str
    output: str
    mime: str
    size: int
    overwrite: bool


def is_within_path(path: Path, parent: Path) -> bool:
    path_parts = tuple(part.casefold() for part in path.parts)
    parent_parts = tuple(part.casefold() for part in parent.parts)
    return len(path_parts) >= len(parent_parts) and path_parts[:len(parent_parts)] == parent_parts


def check_file(filename, path, overwrite):
    if len(path) > 0 and (os.path.isabs(path) or '\x00' in path):
        raise HTTPException(status_code=400, detail="Invalid path")
    fn = os.path.basename(filename)
    if not fn or fn in {'.', '..'} or '\x00' in fn: # a NUL byte makes every later file system call raise
        raise HTTPException(status_code=400, detail="Invalid filename")
    namegen = FilenameGenerator()
    fn = os.path.join(path, fn)
    parts = len(Path(fn).parts)
    root = os.path.join(paths.data_path, '') if len(path) > 0 and len(paths.data_path) > 0 else '' # a file in a folder is stored below the data folder: look for a free name there
    fn = namegen.sanitize(root + fn, base=root, unique=len(overwrite) == 0)[len(root):] # with overwrite, the name a first upload gets
    if os.path.isabs(fn):
        raise HTTPException(status_code=400, detail="Absolute paths are not allowed")
    if len(Path(fn).parts) < parts: # the file name sanitized to nothing: the folder would be taken as the name
        raise HTTPException(status_code=400, detail="Invalid filename")
    if path and (Path(fn).anchor or Path(fn).parent != Path(path)):
        raise HTTPException(status_code=400, detail="Invalid path")
    name = fn
    if Path(fn).parent == Path('.'): # just filename, no path
        fn = os.path.join(tempfile.gettempdir(), fn)
    else:
        fn = os.path.join(paths.data_path, fn)
    target = Path(fn).resolve()
    protected_folders = {'extensions', 'extensions-builtin', 'scripts', 'modules', 'pipelines'}
    protected_paths = (
        (Path(root) / folder).resolve()
        for root in (paths.script_path, paths.data_path)
        for folder in protected_folders
    )
    install_path = Path(paths.script_path).resolve()
    install_folders = {'.git', '.github', 'cli', 'node_modules', 'test', 'ui', 'venv'} # code of the app only in the install folder: a separate data folder can have its own folders with these names
    protected_paths = (*protected_paths, *((install_path / folder).resolve() for folder in install_folders), Path(paths.extensions_dir).resolve())
    if any(is_within_path(target, folder) for folder in protected_paths) or str(target.parent).casefold() == str(install_path).casefold(): # the launcher and requirements files are directly in the install folder
        raise HTTPException(status_code=400, detail="Uploads to executable folders are not allowed")
    from modules.api import helpers
    too_long = len(os.path.abspath(fn)) > 256 # the path check cuts a path only above this length
    fn = helpers.validate_path(fn, allowed_file=True, allowed_link=False) # a link inside an allowed folder is for reading: a file is stored only where the link leads if that is allowed too
    if Path(fn).parent != target.parent or os.path.basename(fn) == os.path.splitext(os.path.basename(name))[1]: # the path check changed the folder, or its length limit cut into the folder or left only the extension
        raise HTTPException(status_code=400, detail="Path too long" if too_long else "Invalid path" if os.path.basename(fn) == os.path.basename(name) else "Invalid filename") # a short path that loses its name has a name the path check strips, such as CON
    if path and not os.path.isdir(target.parent):
        raise HTTPException(status_code=400, detail="Invalid path")
    stem, ext = os.path.splitext(os.path.basename(fn))
    if os.path.basename(fn) != os.path.basename(name) and os.path.basename(name).startswith(stem) and os.path.basename(name).endswith(ext) and len(overwrite) == 0: # the path limit cut the name again, after sanitize looked for a free name: number the stored name by the same test
        folder, counter = os.path.join(paths.data_path, os.path.dirname(name)), 1
        while os.path.lexists(os.path.join(folder, os.path.basename(fn))):
            suffix = f'-{counter}'
            fn = os.path.join(os.path.dirname(fn), stem[:len(stem) - len(suffix)] + suffix + ext) # same length, so the name still fits
            counter += 1
    if os.path.exists(fn) and len(overwrite) == 0:
        raise HTTPException(status_code=400, detail="File exists")
    return fn

async def put_upload(request: Request,
                     filename: str = Header(''),
                     filetype: str = Header('application/octet-stream'),
                     overwrite: str = Header(''),
                     path: str = Header('')
                    ) -> ResUpload:
    fn = await asyncio.to_thread(check_file, filename, path, overwrite)
    try:
        content = await request.body()
        await asyncio.to_thread(Path(fn).write_bytes, content)
        res = ResUpload(input=filename, output=fn, mime=filetype, size=len(content), overwrite=len(overwrite) > 0)
        log.trace(f'API upload: {res.dict()}')
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail="Upload failed") from e

def post_upload(file: UploadFile, overwrite: str = Form(''), path: str = Form('')) -> ResUpload:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    fn = check_file(file.filename, path, overwrite)
    try:
        content = file.file.read()
        with open(fn, 'wb') as f:
            f.write(content)
        import mimetypes
        mime = file.content_type if file.content_type is not None else (mimetypes.guess_type(os.path.basename(file.filename))[0] or 'application/octet-stream') # a part without a content type: from the file name, as the PUT route defaults; the base name only, a name shaped like a URL with a bad host makes guess_type raise
        res = ResUpload(input=file.filename, output=fn, mime=mime, size=len(content), overwrite=len(overwrite) > 0)
        log.trace(f'API upload: {res.dict()}')
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail="Upload failed") from e

def register_api(api=None):
    if api is None: # fallback for callers relying on the shared global
        from modules.shared import api as shared_api
        api = shared_api
    api.add_api_route("/sdapi/v1/upload", post_upload, methods=["POST"], response_model=ResUpload, tags=["Upload"])
    api.add_api_route("/sdapi/v1/upload", put_upload, methods=["PUT"], response_model=ResUpload, tags=["Upload"])
