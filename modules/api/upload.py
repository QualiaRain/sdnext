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


def check_file(filename, path, overwrite):
    if len(path) > 0 and (os.path.isabs(path) or not os.path.isdir(os.path.join(paths.data_path, path))): # relative to the data folder, where the file is stored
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
    name = fn
    if Path(fn).parent == Path('.'): # just filename, no path
        fn = os.path.join(tempfile.gettempdir(), fn)
    else:
        fn = os.path.join(paths.data_path, fn)
    from modules.api import helpers
    cut = helpers.sanitize_filename(fn) # the path check cuts a long path to this
    too_long = len(os.path.abspath(fn)) > 256 # the path check cuts a path only above this length
    requested = Path(os.path.dirname(fn)).resolve()
    fn = helpers.validate_path(fn, allowed_file=True)
    if Path(cut).parent.resolve() != requested or os.path.basename(cut) == os.path.splitext(os.path.basename(name))[1]: # the path limit cut the whole name, or into the folder
        raise HTTPException(status_code=400, detail="Path too long" if too_long else "Invalid filename") # a short path that loses its name has a name the path check strips, such as CON
    if len(path) > 0 and Path(name).parent != Path('.'):
        try:
            same = os.path.samefile(os.path.join(paths.data_path, path), os.path.join(paths.data_path, Path(name).parent))
        except (OSError, ValueError):
            same = False
        if not same: # the path check changed the name of the requested folder: the file would land in another folder, or in none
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

def put_upload(request: Request,
               filename: str = Header(''),
               filetype: str = Header('application/octet-stream'),
               overwrite: str = Header(''),
               path: str = Header('')
              ) -> ResUpload:
    fn = check_file(filename, path, overwrite)
    try:
        from anyio import from_thread
        content = from_thread.run(request.body) # read on the server loop: a new loop in this worker thread waits forever when the body arrives after the headers
        with open(fn, 'wb') as f:
            f.write(content)
        res = ResUpload(input=filename, output=fn, mime=filetype, size=len(content), overwrite=len(overwrite) > 0)
        log.trace(f'API upload: {res.dict()}')
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail="Upload failed") from e

def post_upload(file: UploadFile, overwrite: str = Form(''), path: str = Form('')) -> ResUpload:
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

def register_api():
    from modules.shared import api
    api.add_api_route("/sdapi/v1/upload", post_upload, methods=["POST"], response_model=ResUpload, tags=["Upload"])
    api.add_api_route("/sdapi/v1/upload", put_upload, methods=["PUT"], response_model=ResUpload, tags=["Upload"])
