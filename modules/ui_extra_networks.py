import os
import io
from functools import lru_cache
import random
import re
import time
import json
import html
import base64
import hashlib
import urllib.parse
import threading
from types import SimpleNamespace
from html.parser import HTMLParser
from collections import OrderedDict
import gradio as gr
from PIL import Image
from starlette.responses import FileResponse, JSONResponse, Response
from modules import paths, shared, devices, files_cache, errors, infotext, ui_symbols, ui_components, modelstats
from modules.logger import log
from modules.json_helpers import writefile
from modules.styles import reference_styles
from modules.image import IMAGE_EXTENSIONS


allowed_dirs = []
refresh_time = 0
clone_pages = {} # txt2img page components by page name, other tabs copy them in the browser
extra_pages = shared.extra_networks
debug = log.trace if os.environ.get('SD_EN_DEBUG', None) is not None else lambda *args, **kwargs: None

card_empty = '<div class="card"></div>'
card_full = '''
    <div class='card' onclick={card_click} title='{name}' data-page='{page}' data-name='{name}' data-filename='{filename}' data-short='{short}' data-tags='{tags}' data-mtime='{mtime}' data-size='{size}' data-search='{search}' data-version='{version}' data-pinned='{pinned}' style='--data-color: {color}'>
        <div class='overlay'>
            <div class='name {reference}'>{title}</div>
        </div>
        <div class='tags'></div>
        <div class='version'>{version}</div>
        <div class='actions'>
            <span class='details' title="Get details" onclick="showCardDetails(event)">&#x1f6c8;</span>
            <div class='additional'><ul></ul></div>
        </div>
        <img class='preview' src='{preview}' style='width: {width}; height: {height}; object-fit: {fit}' loading='lazy'></img>
    </div>
'''
card_list = '''
    <div class='card card-list' onclick={card_click} title='{name}' data-page='{page}' data-name='{name}' data-filename='{filename}' data-short='{short}' data-tags='{tags}' data-mtime='{mtime}' data-version='{version}' data-size='{size}' data-search='{search}' data-pinned='{pinned}'>
        <div style='display: flex'>
            <span class='details' title="Get details" onclick="showCardDetails(event)">&#x1f6c8;</span>&nbsp;
            <div class='name {reference}' style='flex-flow: column'>{title}&nbsp;
                <div class='tags tags-list'></div>
            </div>
        </div>
    </div>
'''
preview_map = None
embedded_previews = {} # key -> base64 image data uri, served by /sdapi/v1/network/preview instead of being inlined in the page html
network_types = ['.safetensors', '.ckpt', '.pt', '.pth', '.bin', '.gguf']
embedded_types = ['image/jpeg', 'image/png', 'image/webp', 'image/gif', 'image/avif', 'image/bmp']


def embedded_preview_url(preview: str | None):
    # url for a base64 raster data uri; key is a content hash so the url changes whenever the image does
    if not isinstance(preview, str) or not preview.startswith('data:'):
        return None
    header, _sep, payload = preview.partition(',')
    params = [p.strip().lower() for p in header[5:].split(';')]
    if params[0] not in embedded_types or 'base64' not in params[1:] or len(payload) == 0:
        return None
    key = hashlib.sha256(preview.encode()).hexdigest()[:16]
    embedded_previews[key] = preview
    return f"{shared.opts.subpath}/sdapi/v1/network/preview?key={key}"


@lru_cache(maxsize=4096)
def _read_info_file_cached(path: str, _mtime_ns: int, _size: int, _inode: int, error: bool): # pylint: disable=unused-argument
    return shared.readfile(path, silent=True, error=error, as_type="dict")


@lru_cache(maxsize=4096)
def _read_description_file_cached(path: str, _mtime_ns: int, _size: int, _inode: int): # pylint: disable=unused-argument
    with open(path, encoding="utf-8-sig", errors="replace") as f: # without a leading byte order mark
        return f.read()


def clear_extra_network_caches():
    modelstats.clear_stat_cache()
    _read_info_file_cached.cache_clear()
    _read_description_file_cached.cache_clear()
    for page in shared.extra_networks:
        file_cache = getattr(page, '_info_dir_files', None)
        if file_cache is not None:
            file_cache.clear()


def init_api():

    def get_thumb(filename: str = ""):
        from modules.api import helpers
        if os.path.join('ui', 'assets') not in allowed_dirs:
            allowed_dirs.append(os.path.join('ui', 'assets'))
        if filename is None or len(filename) == 0:
            return JSONResponse({ "error": "no filename" }, status_code=400)
        fn = helpers.validate_path(filename, allowed_dirs)
        if not os.path.exists(fn) or not os.path.isfile(fn) or os.path.getsize(fn) == 0:
            return FileResponse('ui/assets/missing.png', headers={"Accept-Ranges": "bytes"})
        if fn.startswith('html/') or fn.startswith('models/') or fn.startswith('data/') or fn.startswith('ui/'):
            return FileResponse(fn, headers={"Accept-Ranges": "bytes"})
        if os.path.splitext(fn)[1].lower() not in IMAGE_EXTENSIONS:
            return JSONResponse({"error": f"file {fn}: not an image file"}, status_code=403)
        return FileResponse(fn, headers={"Accept-Ranges": "bytes"})

    def get_preview(key: str = ""):
        preview = embedded_previews.get(key, None)
        if preview is not None:
            header, _sep, payload = preview.partition(',')
            try:
                content = base64.b64decode(urllib.parse.unquote_to_bytes(payload) + b'==') # browsers accept unpadded base64, extra padding is ignored
                return Response(content=content, media_type=header[5:].split(';')[0].strip().lower(), headers={"Cache-Control": "max-age=31536000, immutable", "X-Content-Type-Options": "nosniff"})
            except Exception as e:
                debug(f'EN preview: key={key} {e}')
        return FileResponse('ui/assets/missing.png', headers={"Cache-Control": "no-cache"})

    def get_metadata(page: str = "", item: str = ""):
        page_dict = next(iter([x for x in shared.extra_networks if x.name.lower() == page.lower()]), None)
        if page_dict is None:
            return JSONResponse({ 'metadata': 'none' })
        metadata = page_dict.metadata.get(item, 'none')
        if metadata is None:
            metadata = ''
        # log.debug(f"Networks metadata: page='{page}' item={item} len={len(metadata)}")
        return JSONResponse({"metadata": metadata})

    def get_info(page: str = "", item: str = ""):
        page_dict = next(iter([x for x in get_pages() if x.name.lower() == page.lower()]), None)
        if page_dict is None:
            return JSONResponse({ 'info': 'none' })
        item_dict = next(iter([x for x in page_dict.items if x['name'].lower() == item.lower()]), None)
        if item_dict is None:
            return JSONResponse({ 'info': 'none' })
        info = page_dict.find_info(item_dict.get('filename', None) or item_dict.get('name', None))
        if info is None:
            info = {}
        # log.debug(f"Networks info: page='{page.name}' item={item['name']} len={len(info)}")
        return JSONResponse({"info": info})

    def get_desc(page: str = "", item: str = ""):
        page_dict = next(iter([x for x in get_pages() if x.name.lower() == page.lower()]), None)
        if page_dict is None:
            return JSONResponse({ 'description': 'none' })
        item_dict = next(iter([x for x in page_dict.items if x['name'].lower() == item.lower()]), None)
        if item_dict is None:
            return JSONResponse({ 'description': 'none' })
        desc = page_dict.find_description(item_dict.get('filename', None) or item_dict.get('name', None))
        if desc is None:
            desc = ''
        # log.debug(f"Networks desc: page='{page.name}' item={item['name']} len={len(desc)}")
        return JSONResponse({"description": desc})

    def get_network(page: str = "", item: str = ""):
        page_dict = next(iter([x for x in get_pages() if x.name.lower() == page.lower()]), None)
        if page_dict is None:
            return JSONResponse({ 'page': 'none' })
        item_dict = next(iter([x for x in page_dict.items if ((x.get('alias') is not None and x['alias'].lower() == item.lower()) or x['name'].lower() == item.lower())]), None) # checkpoint, wildcards and history items have no alias
        if item_dict is None:
            return JSONResponse({ 'item': 'none' })
        obj = json.dumps(item_dict, cls=DateTimeEncoder)
        return JSONResponse(obj)

    shared.api.add_api_route("/sdapi/v1/network", get_network, methods=["GET"])
    shared.api.add_api_route("/sdapi/v1/network/thumb", get_thumb, methods=["GET"]) # serves any image below the allowed folders, saved outputs included: card images send the login cookie
    shared.api.add_api_route("/sdapi/v1/network/preview", get_preview, methods=["GET"], auth=False)
    shared.api.add_api_route("/sdapi/v1/network/metadata", get_metadata, methods=["GET"])
    shared.api.add_api_route("/sdapi/v1/network/info", get_info, methods=["GET"])
    shared.api.add_api_route("/sdapi/v1/network/desc", get_desc, methods=["GET"])


class DateTimeEncoder(json.JSONEncoder):
    def default(self, o):
        from datetime import datetime
        if isinstance(o, datetime):
            return o.isoformat()
        return super().default(o)


class ExtraNetworksPage:
    def __init__(self, title: str):
        self.title = title
        self.name = title.lower()
        self.allow_negative_prompt = False
        self.metadata = {}
        self.info = {}
        self.html = ''
        self.items = []
        self.missing_thumbs: set[str] = set()
        self.missing_thumbs_lock = threading.Lock()
        self.refresh_time = 0
        self.page_time = 0
        self.list_time = 0
        self.info_time = 0
        self.desc_time = 0
        self.preview_time = 0
        self.dirs = {}
        self._info_dir_files: dict[str, set[str]] = {}
        self.view = shared.opts.extra_networks_view
        self.card = card_full if shared.opts.extra_networks_view == 'gallery' else card_list

    def __str__(self):
        return f'Page(title="{self.title}" name="{self.name}" items={len(self.items)})'

    def switch_view(self, tabname: str):
        new_view = 'gallery' if self.view == 'list' else 'list'
        self.view = new_view
        self.card = card_full if new_view == 'gallery' else card_list
        self.html = ''
        self.create_page(tabname)
        if shared.opts.extra_networks_view != new_view:
            shared.opts.extra_networks_view = new_view
            shared.opts.save()

    def refresh(self):
        pass

    def setup_ui(self, tabname: str):
        pass

    def has_file(self, path: str):
        path = files_cache.real_path(path)
        if path is None:
            return False
        directory = os.path.dirname(path)
        if directory not in self._info_dir_files:
            cached_directory = files_cache.get_directory(directory)
            self._info_dir_files[directory] = set(cached_directory.files) if cached_directory else set()
        return path in self._info_dir_files[directory]

    def patch(self, text: str, tabname: str):
        """the html of the page for a tab: the name of the tab stands in ids only, and in names of files the quote is escaped"""
        return text.replace("id='~tabname_", f"id='{tabname}_")

    def create_xyz_grid(self):
        pass

    def find_version(self, item, info):
        all_versions = info.get('modelVersions', [])
        if len(all_versions) == 0:
            return {}
        try:
            if item is None:
                return all_versions[0]
            elif hasattr(item, 'hash') and item.hash is not None:
                current_hash = item.hash[:8].upper()
            elif hasattr(item, 'shorthash') and item.shorthash is not None:
                current_hash = item.shorthash[:8].upper()
            elif hasattr(item, 'sha256') and item.sha256 is not None:
                current_hash = item.sha256[:8].upper()
            else:
                return all_versions[0]
            for v in info.get('modelVersions', []):
                for f in v.get('files', []):
                    if any(h.startswith(current_hash) for h in f.get('hashes', {}).values()):
                        return v
        except Exception as e:
            errors.display(e, 'Network version')
        return all_versions[0]

    @lru_cache(maxsize=2048, typed=False)
    def link_preview(self, filename: str):
        if filename == 'ui/assets/missing.png':
            return f"{shared.opts.subpath}/sdapi/v1/network/thumb?filename={filename}"
        just_file = not bool(os.path.dirname(filename))
        if just_file or not os.path.exists(filename):
            ref = os.path.join(paths.reference_path, filename)
            if os.path.exists(ref):
                filename = ref
            else:
                filename = 'ui/assets/missing.png'
        if os.path.isabs(filename):
            working_dir = os.path.abspath(os.getcwd())
            absolute_filename = os.path.abspath(filename)
            try:
                if os.path.commonpath((working_dir, absolute_filename)) == working_dir:
                    filename = os.path.relpath(absolute_filename, working_dir)
            except ValueError:
                pass
        quoted_filename = urllib.parse.quote(filename.replace('\\', '/'))
        preview = f"{shared.opts.subpath}/sdapi/v1/network/thumb?filename={quoted_filename}"
        return preview

    def get_exif(self, image: Image.Image):
        import piexif
        import piexif.helper
        parameters = ''
        try:
            info = image.info or {}
            for key in ('parameters', 'UserComment'):
                value = info.get(key)
                if value and str(value).strip():
                    parameters = str(value)
                    break
        except Exception:
            pass
        if not parameters:
            try:
                exif_bytes = (image.info or {}).get('exif')
                if exif_bytes:
                    parsed = piexif.load(exif_bytes)
                    raw = parsed.get('Exif', {}).get(piexif.ExifIFD.UserComment)
                    if raw:
                        decoded = piexif.helper.UserComment.load(raw)
                        if decoded and decoded.strip():
                            parameters = decoded
            except Exception:
                pass
        return piexif.dump({ "Exif": { piexif.ExifIFD.UserComment: piexif.helper.UserComment.dump(parameters, encoding="unicode") } })

    def _queue_missing_thumb(self, filename: str):
        with self.missing_thumbs_lock:
            self.missing_thumbs.add(filename)

    def create_thumb(self):
        debug(f'EN create-thumb: {self.name}')
        created = 0
        with self.missing_thumbs_lock:
            files = self.missing_thumbs
            self.missing_thumbs = set()
        for f in files:
            if os.path.join('models', 'Reference') in f or not os.path.exists(f):
                continue
            fn = os.path.splitext(f)[0].replace('.preview', '')
            fn = f'{fn}.thumb.jpg'
            if os.path.exists(fn): # thumbnail already exists
                continue
            img = None
            try:
                size = os.path.getsize(f)
                img = Image.open(f)
                if img.width <= 1024 and img.height <= 1024 and size <= 65536:
                    img.close()
                    continue
                img.load()
            except Exception as e:
                if not is_broken_image(f, e):
                    log.warning(f'Network create thumbnail={f} {e}')
                    continue
                img = None
                log.warning(f'Network removing invalid: image={f} {e}')
            try:
                if img is None:
                    img = None
                    os.remove(f)
                else:
                    exif = self.get_exif(img)
                    img = img.convert('RGB')
                    img.thumbnail((512, 512), Image.Resampling.HAMMING)
                    img.save(fn, quality=50, exif=exif)
                    img.close()
                    created += 1
            except Exception as e:
                log.warning(f'Network create thumbnail={f} {e}')
                errors.display(e, 'thumbnail')
        if created > 0:
            log.info(f'Network thumbnails: type={self.name} created={created}')

    def create_items(self, tabname: str):
        if self.refresh_time is not None and self.refresh_time > refresh_time: # cached results
            return
        t0 = time.time()
        self._info_dir_files.clear()
        try:
            self.items = list(self.list_items())
            self.refresh_time = time.time()
        except Exception as e:
            self.items = []
            log.error(f'Networks: listing items class={self.__class__.__name__} tab={tabname} {e}')
            if os.environ.get('SD_EN_DEBUG', None):
                errors.display(e, f'Networks: listing items: class={self.__class__.__name__} tab={tabname}')
        for item in self.items:
            if item is None:
                continue
            self.metadata[item["name"]] = item.get("metadata", {})
        t1 = time.time()
        debug(f'EN create-items: page={self.name} items={len(self.items)} time={t1-t0:.2f}')
        self.list_time += t1-t0

    def create_page(self, tabname: str, skip = False):
        debug(f'EN create-page: {self.name}')
        if self.page_time > refresh_time and len(self.html) > 0: # cached page
            return self.patch(self.html, tabname)
        self_name_id = self.name.replace(" ", "_")
        if skip:
            return f"<div id='{tabname}_{self_name_id}_subdirs' class='extra-network-subdirs'></div><div id='{tabname}_{self_name_id}_cards' class='extra-network-cards'>Network page not ready<br>Click refresh to try again</div>"
        subdirs = {}
        allowed_folders = [os.path.abspath(x) for x in self.allowed_directories_for_previews() if os.path.exists(x)]
        diffusers_base = os.path.basename(shared.opts.diffusers_dir)
        for parentdir, dirs in {d: files_cache.walk(d, cached=True, recurse=files_cache.not_hidden) for d in allowed_folders}.items():
            for tgt in dirs:
                tgt = tgt.path
                if os.path.join(paths.models_path, 'Reference') in tgt:
                    continue
                if shared.opts.diffusers_dir in tgt:
                    continue
                if 'models--' in tgt:
                    continue
                subdir = tgt[len(parentdir):].replace("\\", "/")
                while subdir.startswith("/"):
                    subdir = subdir[1:]
                if not subdir:
                    continue
                subdirs[subdir] = 1
        debug(f'Networks: page="{self.name}" subfolders={list(subdirs)}')
        subdirs = OrderedDict(sorted(subdirs.items()))
        if (self.name == 'model') and shared.opts.extra_network_reference_enable and not shared.opts.offline_mode:
            subdirs['Local'] = 1
            subdirs['Base'] = 1
            subdirs['Distilled'] = 1
            subdirs['Quantized'] = 1
            if devices.backend == 'cuda':
                subdirs['Nunchaku'] = 1
            subdirs['Community'] = 1
            subdirs['Cloud'] = 1
            subdirs[diffusers_base] = 1
        if self.name == 'style' and shared.opts.extra_networks_styles:
            subdirs['Local'] = 1
            subdirs['Reference'] = 1
        subdirs['All'] = 1
        if 'All' in subdirs:
            subdirs.move_to_end('All', last=False)
        if 'Local' in subdirs:
            subdirs.move_to_end('Local', last=True)
        if os.path.basename(shared.opts.diffusers_dir) in subdirs:
            subdirs.move_to_end(os.path.basename(shared.opts.diffusers_dir), last=True)
        if 'Base' in subdirs:
            subdirs.move_to_end('Base', last=True)
        if 'Reference' in subdirs:
            subdirs.move_to_end('Reference', last=True)
        if 'Distilled' in subdirs:
            subdirs.move_to_end('Distilled', last=True)
        if 'Quantized' in subdirs:
            subdirs.move_to_end('Quantized', last=True)
        if 'Nunchaku' in subdirs:
            subdirs.move_to_end('Nunchaku', last=True)
        if 'Community' in subdirs:
            subdirs.move_to_end('Community', last=True)
        if 'Cloud' in subdirs:
            subdirs.move_to_end('Cloud', last=True)
        subdirs_html = ''
        for subdir in subdirs:
            if len(subdir) == 0:
                continue
            if subdir in ['All', 'Local', 'Diffusers']:
                style = 'network-local'
            elif subdir in ['Base', 'Reference', 'Distilled', 'Quantized', 'Community', 'Cloud']:
                style = 'network-reference'
            elif subdir in ['Nunchaku'] and devices.backend == 'cuda':
                style = 'network-reference'
            else:
                style = 'network-folder'
            subdirs_html += f'<button class="lg secondary gradio-button custom-button {style}" onclick="extraNetworksSearchButton(event)">{html.escape(subdir)}</button><br>'

        self.html = ''
        self.create_items(tabname)
        versions = sorted({item.get("version", "") for item in self.items if item.get("version")})
        for v in ['ref', 'reference', 'ready', 'download']:
            if v in versions:
                versions.remove(v)
        versions_html = ''
        for ver in versions:
            versions_html += f'<button class="lg secondary gradio-button custom-button network-model" onclick="extraNetworksFilterVersion(event)">{html.escape(ver)}</button><br>'
        self.create_xyz_grid()
        htmls = []

        pinned_items = [item for item in self.items if item.get('pinned')]
        regular_items = [item for item in self.items if not item.get('pinned')]
        if len(regular_items) > 0 and regular_items[0].get('mtime', None) is not None:
            if shared.opts.extra_networks_sort == 'Default':
                pass
            elif shared.opts.extra_networks_sort == 'Name [A-Z]':
                regular_items.sort(key=lambda x: x["name"])
            elif shared.opts.extra_networks_sort == 'Name [Z-A]':
                regular_items.sort(key=lambda x: x["name"], reverse=True)
            elif shared.opts.extra_networks_sort == 'Date [Newest]':
                regular_items.sort(key=lambda x: x["mtime"], reverse=True)
            elif shared.opts.extra_networks_sort == 'Date [Oldest]':
                regular_items.sort(key=lambda x: x["mtime"])
            elif shared.opts.extra_networks_sort == 'Size [Largest]':
                regular_items.sort(key=lambda x: x["size"], reverse=True)
            elif shared.opts.extra_networks_sort == 'Size [Smallest]':
                regular_items.sort(key=lambda x: x["size"])
        self.items = pinned_items + regular_items

        for item in self.items:
            htmls.append(self.create_html(item, tabname))
        self.html += ''.join(htmls)
        self.page_time = time.time()
        self.html = f"""<div id='~tabname_{self_name_id}_subdirs' class='extra-network-subdirs'>{subdirs_html}{versions_html}</div><div id='~tabname_{self_name_id}_cards' class='extra-network-cards'>{self.html}</div>"""
        log.debug(f'Networks: type="{self.name}" items={len(self.items)} subfolders={len(subdirs)} tab={tabname} folders={self.allowed_directories_for_previews()} list={self.list_time:.2f} thumb={self.preview_time:.2f} desc={self.desc_time:.2f} info={self.info_time:.2f} workers={shared.max_workers}')
        if len(self.missing_thumbs) > 0:
            threading.Thread(target=self.create_thumb).start()
        return self.patch(self.html, tabname)

    def list_items(self):
        raise NotImplementedError

    def allowed_directories_for_previews(self):
        return []

    def get_title(self, item):
        remove_suffix = ['.safetensors', '.ckpt', 'diffusers']
        basename = os.path.basename(item["name"])
        for suffix in remove_suffix:
            if basename.endswith(suffix):
                basename = basename[: -len(suffix)]
                break
        title = basename.replace('_', ' ').strip()
        return title

    def create_action_item(self, name: str, action: str):
        return {
            "type": self.title,
            "name": name,
            "filename": "",
            "preview": self.link_preview('ui/assets/clear.png'),
            "pinned": True,
            "action": True, # a button of the networks ui, not a network: the api leaves it out
            "onclick": '"' + html.escape(action) + '"',
        }

    def create_html(self, item, tabname: str):
        def random_bright_color():
            r = random.randint(100, 255)
            g = random.randint(100, 255)
            b = random.randint(100, 255)
            return f'#{r:02x}{g:02x}{b:02x}' # pylint: disable=consider-using-f-string

        try:
            onclick = f'cardClicked({item.get("prompt", None)})'
            tags = item.get("tags", {})
            if isinstance(tags, list):
                tags = '|'.join(tags)
            elif isinstance(tags, dict):
                tags = '|'.join(list(tags.keys()))
            else:
                tags = str(tags)
            args = { # values from file names and metadata are escaped: the card attributes are single-quoted
                # "tabname": tabname,
                "page": self.name,
                "name": html.escape(item.get('name', ''), quote=True),
                "title": html.escape(self.get_title(item), quote=True),
                "filename": html.escape(item.get('filename', ''), quote=True),
                "short": html.escape(os.path.splitext(os.path.basename(item.get('filename', '')))[0], quote=True),
                "tags": html.escape(tags, quote=True),
                "preview": html.escape(item.get('preview', None) or self.link_preview('ui/assets/missing.png')),
                "width": 'var(--card-size)',
                "height": 'var(--card-size)' if shared.opts.extra_networks_card_square else 'auto',
                "fit": html.escape(str(shared.opts.extra_networks_card_fit), quote=True),
                "prompt": item.get("prompt", None),
                "search": html.escape(str(item.get("search_term", "")), quote=True),
                "description": item.get("description") or "",
                "card_click": item.get("onclick", '"' + html.escape(onclick) + '"'),
                "pinned": 'true' if item.get('pinned') else '',
                "mtime": item.get("mtime", 0),
                "size": item.get("size", 0),
                "version": html.escape(str(item.get("version", '')), quote=True),
                "color": random_bright_color(),
                "reference": "reference" if 'Reference' in item.get('name', '') else "",
            }
            # alias = item.get("alias", None)
            # if alias is not None:
            #     args['title'] += f'\nAlias: {alias}'
            return self.card.format(**args)
        except Exception as e:
            log.error(f'Networks: item error: page={tabname} item={item["name"]} {e}')
            if os.environ.get('SD_EN_DEBUG', None) is not None:
                errors.display(e, 'Networks')
            return ""

    @lru_cache(maxsize=2048, typed=False)
    def find_preview_file(self, path: str | None):
        if path is None:
            return 'ui/assets/missing.png'
        if os.path.join('models', 'Reference') in path:
            if shared.cmd_opts.test and not os.path.exists(path):
                log.warning(f'Networks: missing-preview type="{self.name}" fn="{path}"')
            return path
        exts = [ext.lstrip('.') for ext in IMAGE_EXTENSIONS]
        reference_path = os.path.abspath(os.path.join('models', 'Reference'))
        files = list(files_cache.list_files(reference_path, ext_filter=exts, recursive=False))
        if shared.opts.diffusers_dir in path:
            path = os.path.relpath(path, shared.opts.diffusers_dir)
            fn = os.path.join(reference_path, path.replace('models--', '').replace('\\', '/').split('/')[0]) # pylint: disable=use-maxsplit-arg
        else:
            fn = os.path.splitext(path)[0]
            files += list(files_cache.list_files(os.path.dirname(path), ext_filter=exts, recursive=False))
        for file in [f'{fn}{mid}{ext}' for ext in exts for mid in ['.thumb.', '.', '.preview.']]:
            if file in files:
                if '.thumb.' not in file:
                    self._queue_missing_thumb(file)
                return file
        return 'ui/assets/missing.png'

    @lru_cache(maxsize=2048, typed=False)
    def find_preview(self, filename: str):
        t0 = time.time()
        preview_file = self.find_preview_file(filename)
        self.preview_time += time.time() - t0
        return self.link_preview(preview_file)

    def update_all_previews(self, items):
        global preview_map # pylint: disable=global-statement
        if preview_map is None:
            preview_file = os.path.join('data', 'previews.json')
            preview_map = shared.readfile(preview_file, silent=True, as_type="dict")
        t0 = time.time()
        reference_path = os.path.abspath(os.path.join('models', 'Reference'))
        possible_paths = list(set([os.path.dirname(item['filename']) for item in items] + [reference_path]))
        exts = [ext.lstrip('.') for ext in IMAGE_EXTENSIONS]
        all_previews = {} # basename -> its first file
        for fn in files_cache.list_files(*possible_paths, ext_filter=exts, recursive=False):
            all_previews.setdefault(os.path.basename(fn), fn)
        for item in items:
            if item.get('preview', None) is not None and 'missing.png' not in item.get('preview', 'missing.png'):
                continue
            base = network_base(item['filename'])
            folder = None # of a model that is a folder: its own picture is in there
            if item.get('local_preview', None) is None:
                item['local_preview'] = f'{base}.{shared.opts.samples_format}'
            if shared.opts.diffusers_dir in base:
                if 'models--' in base:
                    match = re.search(r"models--([^/^\\]+)[/\\]", base)
                    if match is None:
                        match = re.search(r"models--(.*)", base)
                    base = os.path.join(reference_path, match[1])
                    folder = os.path.join(shared.opts.diffusers_dir, match[0])
                    item['local_preview'] = f'{os.path.join(folder, match[1])}.{shared.opts.samples_format}'
                elif os.path.isdir(item['filename']):
                    folder = item['filename']
                    item['local_preview'] = os.path.join(folder, f'{os.path.basename(folder)}.{shared.opts.samples_format}')
            base = os.path.basename(base)
            own_previews = {os.path.basename(fn): fn for fn in files_cache.list_files(folder, ext_filter=exts, recursive=False)} if folder is not None else {}
            own_base = os.path.basename(os.path.splitext(item['local_preview'])[0])
            file = next((previews[name] for name_base, previews in ((own_base, own_previews), (base, all_previews)) for ext in exts for mid in ['.thumb.', '.', '.preview.'] if (name := f'{name_base}{mid}{ext}') in previews), None)
            if file is not None:
                if '.thumb.' not in os.path.basename(file):
                    self._queue_missing_thumb(file)
                item['preview'] = self.link_preview(file)
            if item.get('preview', None) is None or 'missing.png' in item.get('preview', ''):
                found = preview_map.get(base, None)
                if found is not None:
                    item['preview'] = self.link_preview(found)
                    debug(f'EN: mapped-preview {item["name"]}={found}')
            if item.get('preview', None) is None:
                item['preview'] = self.link_preview('ui/assets/missing.png')
                debug(f'Networks: missing-preview type={item["type"]} name="{item["name"]}"')
        self.preview_time += time.time() - t0

    def find_description(self, path: str | None, info=None):
        t0 = time.time()
        class HTMLFilter(HTMLParser):
            text = ""
            def handle_data(self, data):
                self.text += data
            def handle_endtag(self, tag):
                if tag == 'p':
                    self.text += '\n'

        if path is not None:
            fn = network_base(path) + '.txt'
            if self.has_file(fn):
                try:
                    status = os.stat(fn)
                    txt = _read_description_file_cached(fn, status.st_mtime_ns, status.st_size, status.st_ino)
                    return re.sub('[<>]', '', txt)
                except OSError:
                    pass
            if info is None:
                info = self.find_info(path)
        if not isinstance(info, dict):
            self.desc_time += time.time() - t0
            return ''
        desc = info.get('description', '') or ''
        f = HTMLFilter()
        f.feed(desc)
        t1 = time.time()
        self.desc_time += t1-t0
        return f.text

    def find_info(self, path: str | None):
        data = {}
        if shared.cmd_opts.no_metadata:
            return data
        error = not shared.cmd_opts.test
        if path is not None:
            t0 = time.time()
            candidates = [network_base(path) + '.json']
            if os.path.isdir(path):
                candidates.extend((
                    os.path.join(path, 'model_index.json'),
                    os.path.join(path, 'modular_model_index.json'),
                ))
            for fn in candidates:
                if data:
                    break
                if self.has_file(fn):
                    try:
                        status = os.stat(fn)
                    except OSError:
                        continue
                    data = dict(_read_info_file_cached(fn, status.st_mtime_ns, status.st_size, status.st_ino, error))
            t1 = time.time()
            self.info_time += t1-t0
        return data


def initialize():
    shared.extra_networks.clear()
    clone_pages.clear()


def register_page(page: ExtraNetworksPage):
    # registers extra networks page for the UI; recommend doing it in on_before_ui() callback for extensions
    debug(f'EN register-page: {page}')
    if page in shared.extra_networks:
        debug(f'EN register-page: {page} already registered')
        return
    shared.extra_networks.append(page)
    for folder in page.allowed_directories_for_previews():
        if folder not in allowed_dirs:
            allowed_dirs.append(os.path.abspath(folder))


def register_pages():
    debug('EN register-pages')
    shared.extra_networks.clear()
    allowed_dirs.clear()
    from modules.ui_extra_networks_checkpoints import ExtraNetworksPageCheckpoints
    register_page(ExtraNetworksPageCheckpoints())
    from modules.ui_extra_networks_vae import ExtraNetworksPageVAEs
    register_page(ExtraNetworksPageVAEs())
    from modules.ui_extra_networks_styles import ExtraNetworksPageStyles
    register_page(ExtraNetworksPageStyles())
    from modules.ui_extra_networks_lora import ExtraNetworksPageLora
    register_page(ExtraNetworksPageLora())
    from modules.ui_extra_networks_wildcards import ExtraNetworksPageWildcards
    register_page(ExtraNetworksPageWildcards())
    from modules.ui_extra_networks_unet import ExtraNetworksPageUNets
    register_page(ExtraNetworksPageUNets())
    from modules.ui_extra_networks_video import ExtraNetworksPageVideo
    register_page(ExtraNetworksPageVideo())
    if shared.opts.latent_history > 0:
        from modules.ui_extra_networks_history import ExtraNetworksPageHistory
        register_page(ExtraNetworksPageHistory())
    if shared.opts.diffusers_enable_embed:
        from modules.ui_extra_networks_textual_inversion import ExtraNetworksPageTextualInversion
        register_page(ExtraNetworksPageTextualInversion())
    allowed_dirs.append(os.path.abspath(shared.opts.diffusers_dir))
    allowed_dirs.append(os.path.abspath(shared.opts.hfcache_dir))


def get_pages(title: str | None = None):
    visible = shared.opts.extra_networks
    pages: list[ExtraNetworksPage] = []
    if 'All' in visible or visible == []: # default en sort order
        visible = ['Model', 'Video', 'Lora', 'Finetune', 'Style', 'Wildcards', 'Embedding', 'VAE', 'History', 'Hypernetwork']

    titles = [page.title for page in shared.extra_networks]
    if title is None:
        for page in visible:
            try:
                idx = titles.index(page)
                pages.append(shared.extra_networks[idx])
            except ValueError:
                continue
    else:
        try:
            idx = titles.index(title)
            pages.append(shared.extra_networks[idx])
        except ValueError:
            pass
    return pages


def network_base(fn: str) -> str:
    """The path that the files next to a network start with, which is the one without its extension. A model that is a folder has none: what is before a dot in its name can be the name of another model."""
    base = os.path.splitext(fn)[0]
    return fn if base != fn and shared.opts.diffusers_dir in fn and os.path.isdir(fn) and os.path.exists(base) else base


def is_broken_image(fn: str, error: Exception) -> bool:
    """Whether the error of opening a file says that it is no image or ends too early, so that it can be removed and downloaded again. The image can be good after any other error: too large, too much text in it, in use, no decoder for it, or still being written."""
    if not isinstance(error, (OSError, SyntaxError)) or getattr(error, 'errno', None) is not None or os.path.splitext(fn)[1].lower() not in Image.registered_extensions() or str(error).endswith('not available'):
        return False
    return time.time() - os.path.getmtime(fn) > 600


def is_app_file(fn: str) -> bool:
    """Whether a picture is part of the app, as the ones of the reference models are: an update puts it back."""
    return os.path.abspath(fn).startswith(tuple(os.path.abspath(folder) + os.sep for folder in (paths.reference_path, 'ui')))


def has_embedded_preview(item: SimpleNamespace) -> bool:
    return (item.preview or '').startswith('data:')


def embedded_preview_image(item: SimpleNamespace):
    """image from the data uri of a style, None when there is none or it cannot be read"""
    if not has_embedded_preview(item):
        return None
    try:
        image = Image.open(io.BytesIO(base64.b64decode(item.preview.split(',', 1)[1])))
        image.load() # reads the pixels, a cut off image fails here and not when it is shown
        return image
    except Exception as e:
        log.warning(f'Networks: embedded preview: {e}')
        return None


def details_html(title: str, item: SimpleNamespace, info: dict, meta: dict, size: int, mtime) -> str:
    """table in the details of a network: names, tags and metadata come from files that others made, so each value is shown as text"""
    def row(name: str, value):
        return f'<tr><td>{name}</td><td>{html.escape(str(value))}</td></tr>'

    def words(tags):
        if isinstance(tags, dict):
            return ' '.join(f'{k}:{v}' for k, v in tags.items())
        return ' '.join(str(tag) for tag in tags) if isinstance(tags, list) else tags or ''

    if item.name.startswith('Diffusers'):
        repo = html.escape(item.name.replace('Diffusers/', ''))
        url = f'<a href="https://huggingface.co/{repo}" target="_blank">https://huggingface.co/models/{repo}</a>'
    elif info.get('id', None) is not None:
        url = html.escape(f'civitai.{"red" if info.get("nsfw", False) else "com"}/models/{info["id"]}')
        url = f'<a href="https://{url}" target="_blank">{url}</a>'
    else:
        url = 'N/A'
    rows = [
        row('Type', title),
        row('Alias', getattr(item, 'alias', 'N/A')),
        row('Filename', item.filename),
        row('Hash', getattr(item, 'hash', 'N/A')),
        row('Size', f'{round(size/1024/1024, 2)} MB'),
        row('Last modified', mtime),
        f'<tr><td>Source URL</td><td>{url}</td></tr>',
        row('Tags', words(getattr(item, 'tags', []))),
        '<tr><td style="border-top: 1px solid var(--button-primary-border-color);"></td><td></td></tr>',
    ]
    if title == 'Lora':
        rows += [
            row('Model tags', words(getattr(item, 'tags', []))),
            row('User tags', words(info.get('tags', []))),
            row('Base model', meta.get('ss_sd_model_name', 'N/A')),
            row('Resolution', meta.get('ss_resolution', 'N/A')),
            row('Training images', meta.get('ss_num_train_images', 'N/A')),
            row('Comment', meta.get('ss_training_comment', 'N/A')),
        ]
    if title == 'Model':
        merge = len(meta.get('sd_merge_models', None) or [])
        if merge > 0:
            rows.append(row('Merge models', f'{merge} recipes'))
        if meta.get('modelspec.architecture', None) is not None:
            rows += [
                row('Architecture', meta.get('modelspec.architecture', 'N/A')),
                row('Title', meta.get('modelspec.title', 'N/A')),
                row('Resolution', meta.get('modelspec.resolution', 'N/A')),
            ]
    if title == 'Style':
        rows += [
            row('Name', item.name),
            row('Description', item.description),
            row('Preview Embedded', has_embedded_preview(item)),
        ]
    note = f'<br>Target filename: {html.escape(item.filename)}' if not os.path.exists(item.filename) else ''
    return f'''
        <h2 style="border-bottom: 1px solid var(--button-primary-border-color); margin: 0em 0px 1em 0 !important">{html.escape(item.name)}</h2>
        <table style="width: 100%; line-height: 1.5em;"><tbody>
            {"".join(rows)}
        </tbody></table>
        {note}
    '''


class ExtraNetworksUi:
    def __init__(self):
        self.tabname: str = None
        self.pages: list[str] = None
        self.visible: gr.State = None
        self.state: gr.Textbox = None
        self.details: gr.Group = None
        self.details_tabs: gr.Group = None
        self.details_text: gr.Group = None
        self.tabs: gr.Tabs = None
        self.gallery: gr.Gallery = None
        self.description: gr.Textbox = None
        self.search: gr.Textbox = None
        self.button_details: gr.Button = None
        self.button_refresh: gr.Button = None
        self.button_scan: gr.Button = None
        self.button_view: gr.Button = None
        self.button_quicksave: gr.Button = None
        self.button_save: gr.Button = None
        self.button_sort: gr.Button = None
        self.button_apply: gr.Button = None
        self.button_close: gr.Button = None
        self.button_model: gr.Checkbox = None
        self.details_components: list = []
        self.item: gr.State = None


def create_ui(container, button_parent: gr.Button, tabname: str, skip_indexing = False):
    if 'networks' in shared.opts.ui_disabled:
        return None
    debug(f'EN create-ui: {tabname}')
    ui = ExtraNetworksUi()
    ui.tabname = tabname
    ui.pages = []
    ui.state = gr.Textbox('{}', elem_id=f"{tabname}_extra_state", visible=False) # page, name and file of the card whose details are opened, as json from the browser
    ui.item = gr.State(None) # the network the details show, kept for each browser page: the buttons of the details act on it # pylint: disable=abstract-class-instantiated
    ui.visible = gr.State(value=False) # pylint: disable=abstract-class-instantiated
    ui.details = gr.Group(elem_id=f"{tabname}_extra_details", elem_classes=["extra-details"], visible=False)
    ui.tabs = gr.Tabs(elem_id=f"{tabname}_extra_tabs")
    ui.button_details = gr.Button('Details', elem_id=f"{tabname}_extra_details_btn", visible=False)

    def get_item(state_text):
        try:
            state = json.loads(state_text)
            page = next(iter([x for x in get_pages() if x.title == state['page']]), None)
            item = next(iter([x for x in page.items if x['name'] == state['item'] and x.get('filename') == state.get('filename')]), None) if page is not None else None # the file as well: a folder and a file of wildcards can have the same name
        except Exception as e:
            log.error(f'Networks: state="{state_text}" {e}')
            return None, None
        if item is None or item.get('action', False): # a card that is a button is no network
            return page, None
        return page, SimpleNamespace(**item)

    def is_type(item, name):
        return getattr(item, 'type', None) == name

    def toggle_visibility(is_visible):
        is_visible = not is_visible
        return is_visible, gr.update(visible=is_visible), gr.update(variant=("secondary-down" if is_visible else "secondary"))

    with ui.details:
        details_close = ui_components.ToolButton(ui_symbols.close, elem_id=f"{tabname}_extra_details_close", elem_classes=['extra-details-close'])
        details_close.click(fn=lambda: gr.update(visible=False), inputs=[], outputs=[ui.details])
        with gr.Row():
            with gr.Column(scale=1):
                text = gr.HTML('<div>title</div>')
                ui.details_components.append(text)
            with gr.Column(scale=1):
                img = gr.Image(value=None, show_label=False, interactive=False, container=False, show_download_button=False, elem_id=f"{tabname}_extra_details_img", elem_classes=['extra-details-img'])
                ui.details_components.append(img)
                with gr.Row():
                    btn_save_img = gr.Button('Replace', elem_classes=['small-button'], elem_id=f'{tabname}_extra_details_save_img')
                    btn_delete_img = gr.Button('Delete', elem_classes=['small-button'], elem_id=f'{tabname}_extra_details_delete_img')
        with gr.Group(elem_id=f"{tabname}_extra_details_tabs", visible=False) as ui.details_tabs:
            with gr.Tabs():
                with gr.Tab('Description', elem_classes=['extra-details-tabs']):
                    desc = gr.Textbox('', show_label=False, lines=8, placeholder="Network description...")
                    ui.details_components.append(desc)
                    with gr.Row():
                        btn_save_desc = gr.Button('Save', elem_classes=['small-button'], elem_id=f'{tabname}_extra_details_save_desc')
                        btn_delete_desc = gr.Button('Delete', elem_classes=['small-button'], elem_id=f'{tabname}_extra_details_delete_desc')
                        btn_close_desc = gr.Button('Close', elem_classes=['small-button'], elem_id=f'{tabname}_extra_details_close_desc')
                        btn_close_desc.click(fn=lambda: gr.update(visible=False), inputs=[], outputs=[ui.details])
                with gr.Tab('Model metadata', elem_classes=['extra-details-tabs']):
                    info = gr.JSON({}, show_label=False)
                    ui.details_components.append(info)
                    with gr.Row():
                        btn_save_info = gr.Button('Save', elem_classes=['small-button'], elem_id=f'{tabname}_extra_details_save_info')
                        btn_delete_info = gr.Button('Delete', elem_classes=['small-button'], elem_id=f'{tabname}_extra_details_delete_info')
                        btn_close_info = gr.Button('Close', elem_classes=['small-button'], elem_id=f'{tabname}_extra_details_close_info')
                        btn_close_info.click(fn=lambda: gr.update(visible=False), inputs=[], outputs=[ui.details])
                with gr.Tab('Embedded metadata', elem_classes=['extra-details-tabs']):
                    meta = gr.JSON({}, show_label=False)
                    ui.details_components.append(meta)
                with gr.Tab('Preview metadata', elem_classes=['extra-details-tabs']):
                    thumb = gr.JSON({}, show_label=False)
                    ui.details_components.append(thumb)
        with gr.Group(elem_id=f"{tabname}_extra_details_text", elem_classes=["extra-details-text"], visible=False) as ui.details_text:
            description = gr.Textbox(label='Description', lines=1, placeholder="Style description...")
            prompt = gr.Textbox(label='Network prompt', lines=2, placeholder="Prompt...")
            negative = gr.Textbox(label='Network negative prompt', lines=2, placeholder="Negative prompt...")
            extra = gr.Textbox(label='Network parameters', lines=2, placeholder="Generation parameters overrides...")
            wildcards = gr.Textbox(label='Wildcards', lines=2, placeholder="Wildcard prompt replacements...")
            ui.details_components += [description, prompt, negative, extra, wildcards]
            with gr.Row():
                btn_save_style = gr.Button('Save', elem_classes=['small-button'], elem_id=f'{tabname}_extra_details_save_style')
                btn_delete_style = gr.Button('Delete', elem_classes=['small-button'], elem_id=f'{tabname}_extra_details_delete_style')
                btn_close_style = gr.Button('Close', elem_classes=['small-button'], elem_id=f'{tabname}_extra_details_close_style')
                btn_close_style.click(fn=lambda: gr.update(visible=False), inputs=[], outputs=[ui.details])

    with ui.tabs:
        def ui_tab_change(page):
            scan_visible = page in ['Model', 'Lora', 'VAE', 'Finetune', 'Hypernetwork', 'Embedding']
            save_visible = page in ['Style']
            model_visible = page in ['Model', 'Finetune']
            return [gr.update(visible=scan_visible), gr.update(visible=save_visible), gr.update(visible=model_visible)]

        ui.button_refresh = ui_components.ToolButton(ui_symbols.refresh, elem_id=f"{tabname}_extra_refresh")
        ui.button_scan = ui_components.ToolButton(ui_symbols.scan, elem_id=f"{tabname}_extra_scan", visible=True)
        ui.button_quicksave = ui_components.ToolButton(ui_symbols.book, elem_id=f"{tabname}_extra_quicksave", visible=False)
        ui.button_save = ui_components.ToolButton(ui_symbols.book, elem_id=f"{tabname}_extra_save", visible=False)
        ui.button_sort = ui_components.ToolButton(ui_symbols.sort, elem_id=f"{tabname}_extra_sort", visible=True)
        ui.button_view = ui_components.ToolButton(ui_symbols.view, elem_id=f"{tabname}_extra_view", visible=True)
        ui.button_close = ui_components.ToolButton(ui_symbols.close, elem_id=f"{tabname}_extra_close", visible=True)
        ui.button_model = ui_components.ToolButton(ui_symbols.refine, elem_id=f"{tabname}_extra_model", visible=True)
        ui.search = gr.Textbox('', show_label=False, elem_id=f"{tabname}_extra_search", placeholder="Search...", elem_classes="textbox", lines=2, container=False)
        ui.description = gr.Textbox('', show_label=False, elem_id=f"{tabname}_description", elem_classes=["textbox", "extra-description"], lines=2, interactive=False, container=False)

        if ui.tabname == 'txt2img': # refresh only once
            global refresh_time # pylint: disable=global-statement
            refresh_time = time.time()
            clone_pages.clear()
            clear_extra_network_caches()
        if not skip_indexing:
            from modules.concurrency import get_executor
            with get_executor(max_workers=shared.max_workers) as executor:
                for page in get_pages():
                    executor.submit(page.create_items, ui.tabname)
        clone_src, clone_dst = [], []
        for page in get_pages():
            page.create_page(ui.tabname, skip_indexing)
            with gr.Tab(page.title, id=page.title.lower().replace(" ", "_"), elem_classes="extra-networks-tab") as tab:
                page_html = gr.HTML(page.patch(page.html, tabname), elem_id=f'{tabname}{page.name}_extra_page', elem_classes="extra-networks-page")
                ui.pages.append(page_html)
                page.setup_ui(tabname)
                tab.select(ui_tab_change, _js="getENActivePage", inputs=[ui.button_details], outputs=[ui.button_scan, ui.button_save, ui.button_model])
            if ui.tabname == 'txt2img':
                clone_pages[page.name] = page_html
            elif (src := clone_pages.get(page.name)) is not None and len(page_html.value) > 0 and page_html.value == src.value.replace("id='txt2img_", f"id='{tabname}_"):
                clone_src.append(src)
                clone_dst.append(page_html)
        if len(clone_dst) > 0: # same html as txt2img except for the tab name: ship it once and let the browser copy it on load
            js = f"""(...pages) => pages.slice(0, {len(clone_dst)}).map((html) => html.replaceAll("id='txt2img_", "id='{tabname}_"))"""
            try:
                from gradio.context import Context
                Context.root_block.load(fn=None, _js=js, inputs=clone_src, outputs=clone_dst, queue=False, show_progress='hidden')
                for page_html in clone_dst:
                    page_html.value = ''
            except Exception as e:
                log.debug(f'Networks: clone pages tab={tabname} {e}')

    def preview_files(item):
        names = dict.fromkeys(name for name in (network_base(item.filename), os.path.splitext(getattr(item, 'local_preview', None) or '')[0]) if name) # a model that is a folder has its picture in there
        files = [f'{name}{mid}{ext}' for name in names for ext in IMAGE_EXTENSIONS for mid in ['.thumb', '.preview', '']]
        return [file for file in files if os.path.isfile(file) and not is_app_file(file)]

    def is_taken(item):
        """whether the file of a style that is not saved yet is there from another page, which was given the same name"""
        return getattr(item, 'is_new', False) and os.path.exists(item.filename)

    def holds_more_styles(item):
        """whether a picture next to the file of a style would be the one of others as well"""
        data = shared.prompt_styles.read_style(item.name, item.filename)[0] if is_type(item, 'Style') else None
        return isinstance(data, list) and len(data) > 1

    def fn_save_img(item):
        if getattr(item, 'local_preview', None) is None:
            return 'ui/assets/missing.png'
        if is_taken(item):
            log.warning(f'Network save image: item="{item.name}" filename="{item.filename}" is the style of another page')
            return gr.update()
        if is_app_file(item.local_preview):
            log.warning(f'Network save image: item="{item.name}" filename="{item.local_preview}" is part of the app')
            return gr.update()
        images = []
        if ui.gallery is not None:
            images = list(ui.gallery.temp_files) # gallery cannot be used as input component so looking at most recently registered temp files
        if len(images) < 1:
            log.warning(f'Network no image: item="{item.name}"')
            return 'ui/assets/missing.png'
        try:
            images.sort(key=lambda f: os.path.getmtime(f), reverse=True)
            image = Image.open(images[0]).convert('RGB')
            image.thumbnail((512, 512), Image.Resampling.HAMMING)
        except Exception as e:
            log.error(f'Network error opening image: item="{item.name}" {e}')
            return 'ui/assets/missing.png'
        try:
            data = io.BytesIO() # the old picture is removed only when the new one can be written
            if is_type(item, 'Style') and (has_embedded_preview(item) or holds_more_styles(item)):
                image.save(data, 'JPEG', quality=50)
                fn = shared.prompt_styles.save_style(item.name, item.filename, { 'preview': f'data:image/jpeg;base64,{base64.b64encode(data.getvalue()).decode()}' })
                clear_extra_network_caches()
            else:
                fn = item.local_preview
                image.save(data, Image.registered_extensions()[os.path.splitext(fn)[1].lower()], quality=50)
                fn_delete_img(item)
                with open(fn, 'wb') as f:
                    f.write(data.getvalue())
            log.debug(f'Networks save image: item="{item.name}" filename="{fn}"')
        except Exception as e:
            log.error(f'Network save image: item="{item.name}" filename="{item.filename}" {e}')
        return image

    def fn_delete_img(item):
        if item is None:
            return 'ui/assets/missing.png'
        try:
            if is_taken(item):
                log.warning(f'Network delete image: item="{item.name}" filename="{item.filename}" is the style of another page')
                return gr.update()
            if is_type(item, 'Style') and has_embedded_preview(item) and os.path.exists(item.filename):
                if item.filename == reference_styles:
                    log.warning(f'Network delete image: item="{item.name}" filename="{item.filename}" is part of the app')
                    return gr.update()
                shared.prompt_styles.save_style(item.name, item.filename, { 'preview': '' })
                clear_extra_network_caches()
                log.debug(f'Network delete image: item="{item.name}" filename="{item.filename}"')
                return 'ui/assets/missing.png'
            if holds_more_styles(item):
                log.warning(f'Network delete image: item="{item.name}" filename="{item.filename}" holds more styles with this image')
                return gr.update()
            for file in preview_files(item):
                os.remove(file)
                log.debug(f'Network delete image: item="{item.name}" filename="{file}"')
        except Exception as e:
            log.error(f'Network delete image: item="{item.name}" filename="{item.filename}" {e}')
            return gr.update()
        return 'ui/assets/missing.png'

    def read_wildcard(item):
        """lines of a wildcard, none for a folder and for a file in another encoding than the one they are read with for an image"""
        try:
            with open(item.filename, encoding='utf-8-sig') as f:
                return f.read()
        except Exception as e:
            log.error(f'Network wildcard: item="{item.name}" filename="{item.filename}" {e}')
            return None

    def fn_save_desc(item, desc):
        if item is None:
            return desc
        if is_type(item, 'Style'):
            params = get_pages('Style')[0].parse_desc(desc)
            if params is not None:
                shared.prompt_styles.save_style(item.name, item.filename, params)
                clear_extra_network_caches()
        elif is_type(item, 'Wildcard') and (len(desc.strip()) == 0 or read_wildcard(item) is None): # the text file is the wildcard itself: it is never emptied, a folder has none, and lines that were not shown are not replaced
            log.warning(f'Network save desc: item="{item.name}" filename="{item.filename}" nothing to save')
        elif not os.path.exists(item.filename):
            log.warning(f'Network save desc: item="{item.name}" filename="{item.filename}" is not on this computer')
        else:
            fn = item.filename if is_type(item, 'Wildcard') else network_base(item.filename) + '.txt'
            with open(fn, 'w', encoding='utf-8') as f:
                f.write(desc)
            clear_extra_network_caches()
            log.debug(f'Network save desc: item="{item.name}" filename="{fn}"')
        return desc

    def fn_delete_network(item, desc):
        if item is None:
            return desc
        if not os.path.isfile(item.filename): # a folder, or a model that is not here
            log.warning(f'Network delete: item="{item.name}" filename="{item.filename}" is not a file')
            return desc
        base = os.path.splitext(item.filename)[0]
        candidates = [item.filename]
        if not any(os.path.isfile(base + ext) for ext in network_types if base + ext != item.filename): # another network with the same name still needs the files next to it
            candidates += [fn for fn in [f'{base}.txt', f'{base}.json', *preview_files(item)] if os.path.isfile(fn) and fn != item.filename]
        msg = f'Network delete: item="{item.name}" files={candidates}'
        log.debug(msg)
        for fn in candidates:
            os.remove(fn)
        clear_extra_network_caches()
        return msg

    def fn_save_info(item, info):
        if item is None or not isinstance(info, dict) or len(info) == 0:
            return info
        fn = network_base(item.filename) + '.json'
        versions = shared.readfile(fn, silent=True, as_type="dict").get('modelVersions', None)
        writefile(info if versions is None else { **info, 'modelVersions': versions }, fn, silent=True) # the details show no versions for their size: the trigger words are in them
        clear_extra_network_caches()
        log.debug(f'Network save info: item="{item.name}" filename="{fn}"')
        return info

    def fn_save_style(item, description, prompt, negative, extra, wildcards):
        if not is_type(item, 'Style'):
            return
        try:
            name, fn = item.name, item.filename
            values = { 'description': description, 'prompt': prompt, 'negative': negative, 'extra': extra, 'wildcards': wildcards }
            if is_taken(item):
                saved = shared.prompt_styles.read_style(name, fn)[1]
                if any(saved.get(key, None) != value for key, value in values.items()): # of another page, which was given the same name
                    name, fn = shared.prompt_styles.new_style(name)
            fn = shared.prompt_styles.save_style(name, fn, values)
            clear_extra_network_caches()
            log.debug(f'Network save style: item="{name}" filename="{fn}"')
        except Exception as e:
            log.error(f'Network save style: item="{item.name}" filename="{item.filename}" {e}')

    def fn_delete_style(item):
        if not is_type(item, 'Style') or getattr(item, 'is_new', False): # not saved: the file can be there from another page, which was given the same name
            return
        try:
            if shared.prompt_styles.delete_style(item.name, item.filename):
                if not os.path.exists(item.filename): # was its only style: a later one with this file name does not get its picture
                    fn_delete_img(item)
                clear_extra_network_caches()
                log.debug(f'Network delete style: item="{item.name}" filename="{item.filename}"')
        except Exception as e:
            log.error(f'Network delete style: item="{item.name}" filename="{item.filename}" {e}')

    for button, fn, inputs, outputs in [
        (btn_save_img, fn_save_img, [ui.item], [img]),
        (btn_delete_img, fn_delete_img, [ui.item], [img]),
        (btn_save_desc, fn_save_desc, [ui.item, desc], [desc]),
        (btn_delete_desc, fn_delete_network, [ui.item, desc], [desc]),
        (btn_save_info, fn_save_info, [ui.item, info], [info]),
        (btn_delete_info, fn_delete_network, [ui.item, info], [desc]),
        (btn_save_style, fn_save_style, [ui.item, description, prompt, negative, extra, wildcards], []),
        (btn_delete_style, fn_delete_style, [ui.item], []),
    ]:
        button.click(fn=fn, inputs=inputs, outputs=outputs).then(fn=None, _js=f"() => closeDetailsEN('{tabname}')") # lists the networks again: not before the change is done

    def show_details(state_text):
        page, item = get_item(state_text)
        return get_details(page, item)

    def get_details(page, item):
        from modules import images
        if item is None or not hasattr(item, 'filename'):
            return [gr.update()] * len(ui.details_components) + [None, gr.update(visible=False), gr.update(), gr.update()]
        is_style = page.title == 'Style'
        description, prompt, negative, parameters, wildcards = '', '', '', '', ''
        stat_size = getattr(item, 'size', 0)
        stat_mtime = getattr(item, 'mtime', None)
        if not stat_size or stat_mtime is None:
            stat_size, stat_mtime = modelstats.stat_cached(item.filename)
        if hasattr(item, 'size') and item.size > 0:
            stat_size = item.size
        if hasattr(item, 'mtime') and item.mtime is not None:
            stat_mtime = item.mtime
        desc = item.description
        if is_type(item, 'Wildcard') and os.path.isfile(item.filename): # its text file is the wildcard, so the text box shows what its save button writes
            desc = read_wildcard(item) or ''
        info = shared.readfile(network_base(item.filename) + '.json', silent=True, as_type="dict") if not is_style else {} # the file of a style is no metadata
        if 'modelVersions' in info: # sanitize massive objects
            info['modelVersions'] = []

        meta = page.metadata.get(item.name, {}) or {}
        if type(meta) is str:
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        if not isinstance(meta, dict):
            meta = {}

        img = embedded_preview_image(item)
        local_preview = getattr(item, 'local_preview', None)
        if img is None and local_preview is not None and os.path.exists(local_preview) and os.path.getsize(local_preview) >= 1024: # sanity check
            img = local_preview
        if img is None:
            img = page.find_preview_file(item.filename)

        _geninfo, thumb = images.read_info_from_image(img)

        if is_style:
            description = getattr(shared.prompt_styles.styles.get(item.name, None), 'description', None) or '' # the card of a style without one shows its prompt
            prompt = item.prompt
            negative = item.negative
            parameters = item.extra
            wildcards = item.wildcards
        text = details_html(page.title, item, info, meta, stat_size, stat_mtime)
        return [
            text, # gr.html
            img, # gr.image
            desc, # gr.textbox
            info, # gr.json
            meta, # gr.json
            thumb, # gr.json
            description, # gr.textbox
            gr.update(value=prompt, visible=is_style), # gr.textbox
            gr.update(value=negative, visible=is_style), # gr.textbox
            gr.update(value=parameters, visible=is_style), # gr.textbox
            gr.update(value=wildcards, visible=is_style), # gr.textbox
            item, # gr.state
            gr.update(visible=True), # details ui visible
            gr.update(visible=not is_style), # details ui tabs visible
            gr.update(visible=is_style), # details ui text visible
        ]

    def ui_refresh_click(title):
        ExtraNetworksPage.find_preview.cache_clear()
        ExtraNetworksPage.find_preview_file.cache_clear()
        clear_extra_network_caches()
        pages = []
        for page in get_pages():
            if page.title != title:
                pages.append(page.patch(page.html, ui.tabname) if skip_indexing else gr.update()) # the browser already has the other pages; with build on first access they can still be empty in this tab, so send them
                continue
            page.page_time = 0
            page.refresh_time = 0
            page.refresh()
            page.create_page(ui.tabname)
            log.debug(f'Networks: refresh page="{page.title}" items={len(page.items)} tab={ui.tabname}')
            pages.append(page.patch(page.html, ui.tabname))
        ui.search.update(title)
        return pages

    def ui_view_cards(title):
        pages = []
        for page in get_pages():
            page.switch_view(ui.tabname)
            log.debug(f'Networks: refresh page="{page.title}" items={len(page.items)} tab={ui.tabname} view={page.view}')
            pages.append(page.patch(page.html, ui.tabname))
        ui.search.update(title)
        return pages

    def ui_scan_click(title):
        from modules.civitai.metadata_civitai import civit_search_metadata
        for _generator in civit_search_metadata(title): # need to read generator output so python does not optimize function away
            pass
        return ui_refresh_click(title)

    def get_last_prompt():
        from modules.processing_info import get_last_args
        params, text = get_last_args()
        if (not params) or (not text) or (len(text) == 0):
            if os.path.exists(paths.params_path):
                with open(paths.params_path, encoding="utf8") as file:
                    text = file.read()
            else:
                text = ''
            params = infotext.parse(text)
        prompt = params.get('Original prompt', None) or params.get('Prompt', '')
        negative = params.get('Original negative', None) or params.get('Negative prompt', '')
        return [' '.join(value) if isinstance(value, list) else value or '' for value in (prompt, negative)]

    def ui_save_click():
        prompt, negative = get_last_prompt()
        page = next(iter(get_pages('Style')), None)
        item = page.create_style(prompt, negative) if page is not None else None
        if item is None:
            log.warning(f'Network save style: prompt="{prompt}" has no words to name a style')
        return get_details(page, SimpleNamespace(**item) if item is not None else None)

    def ui_quicksave_click(name):
        name = (name or '').strip()
        if len(name) < 1:
            log.warning("Network quick save style: no name provided")
            return [gr.update()] * len(ui.pages)
        prompt, negative = get_last_prompt()
        style = shared.prompt_styles.styles.get(name, None) # a style with this name is replaced
        fn = style.filename if style is not None else os.path.join(shared.opts.styles_dir, name if name.lower().endswith('.json') else f'{name}.json')
        if style is None and (os.path.exists(fn) or len(os.fsencode(name)) > 200 or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)): # the file is of another style, or cannot have this name
            name, fn = shared.prompt_styles.new_style(name)
        fn = shared.prompt_styles.save_style(name, fn, { 'description': '', 'prompt': prompt, 'negative': negative, 'extra': '', 'wildcards': '', 'preview': '' })
        if len(prompt) > 0:
            log.debug(f'Networks type=style quicksave style: item="{name}" filename="{fn}" prompt="{prompt}"')
        else:
            log.warning(f'Networks type=style quicksave model: item="{name}" filename="{fn}" prompt is empty')
        if all(page.title != 'Style' for page in get_pages()): # the styles are read again with their page, which can be hidden
            shared.prompt_styles.reload()
        return ui_refresh_click('Style')

    def ui_sort_cards(sort_order):
        if shared.opts.extra_networks_sort != sort_order:
            shared.opts.extra_networks_sort = sort_order
            shared.opts.save()
        return f'Networks: sort={sort_order}'

    details_outputs = ui.details_components + [ui.item, ui.details, ui.details_tabs, ui.details_text]
    button_parent.click(fn=toggle_visibility, inputs=[ui.visible], outputs=[ui.visible, container, button_parent])
    ui.button_close.click(fn=toggle_visibility, inputs=[ui.visible], outputs=[ui.visible, container])
    ui.button_sort.click(fn=ui_sort_cards, _js='sortExtraNetworks', inputs=[ui.search], outputs=[ui.description])
    ui.button_view.click(fn=ui_view_cards, inputs=[ui.search], outputs=ui.pages)
    ui.button_refresh.click(fn=ui_refresh_click, _js='getENActivePage', inputs=[ui.search], outputs=ui.pages)
    ui.button_scan.click(fn=ui_scan_click, _js='getENActivePage', inputs=[ui.search], outputs=ui.pages)
    ui.button_save.click(fn=ui_save_click, inputs=[], outputs=details_outputs)
    ui.button_quicksave.click(fn=ui_quicksave_click, _js="() => prompt('Prompt name', '')", inputs=[ui.search], outputs=ui.pages)
    ui.button_details.click(show_details, _js="getCardDetails", inputs=[ui.state], outputs=details_outputs)
    return ui


def setup_ui(ui, gallery: gr.Gallery = None):
    if ui is None:
        return
    ui.gallery = gallery
