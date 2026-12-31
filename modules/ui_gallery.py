import os
import html
from pathlib import Path
from urllib.parse import unquote
import gradio as gr
from PIL import Image
from modules import shared, ui_symbols, ui_common, images, video, modelstats
from modules.logger import log
from modules.ui_components import ToolButton
from modules.video_models.video_codecs import is_video_file


def media_allowed(fn):
    """The file is below an allowed folder, the check of the gallery thumbnail route, by resolved path or by its own path through a link and without its name rewriting"""
    from modules.api import helpers
    if shared.demo is None:
        return False
    folders = helpers.allowed_folders(tuple(shared.demo.allowed_paths))
    resolved, logical = Path(fn).resolve(), Path(os.path.abspath(fn))
    if any(folder in resolved.parents for folder in folders):
        return True
    return logical.resolve() == resolved and any(folder in logical.parents for folder in folders) # the file's own path counts only when it leads to the same place: '..' after a link does not


def in_gallery_folders(fn):
    """The file is below a folder the gallery tab lists (the folders of /sdapi/v1/browser/folders), by absolute or resolved path"""
    from modules.paths import resolve_output_path
    base_samples, base_grids = shared.opts.outdir_samples, shared.opts.outdir_grids
    folders = [base_samples, base_grids, os.path.join('models', 'Reference'), *shared.opts.browser_folders.split(',')]
    folders += [resolve_output_path(base_samples, getattr(shared.opts, key)) for key in ('outdir_txt2img_samples', 'outdir_img2img_samples', 'outdir_control_samples', 'outdir_extras_samples', 'outdir_save', 'outdir_video', 'outdir_init_images')]
    folders += [resolve_output_path(base_grids, getattr(shared.opts, key)) for key in ('outdir_txt2img_grids', 'outdir_img2img_grids', 'outdir_control_grids')]
    absolute, resolved = Path(os.path.abspath(fn)), Path(fn).resolve()
    for folder in folders:
        folder = folder.strip()
        if folder and (Path(os.path.abspath(folder)) in absolute.parents or Path(folder).resolve() in resolved.parents):
            return True
    return False


def read_media(fn):
    from modules.api.helpers import is_credentials_file # the secrets and auth files are never gallery images
    if not os.path.isfile(fn): # the page sends plain names: a name with a literal %XX is not taken for its decoded form
        fn = unquote(fn).replace('%3A', ':')
    if not os.path.isfile(fn) or not media_allowed(fn) or is_credentials_file(fn): # the same answer for a file outside the allowed folders as for a missing one
        log.error(f'Gallery not found: file="{fn}"')
        return [[], None, '', '', f'Media not found: {html.escape(fn)}'] # the name comes from the client and the message is shown as html
    stat_size, stat_mtime = modelstats.stat(fn)
    if is_video_file(fn):
        geninfo = ''
        try:
            frames, fps, duration, w, h, codec, _frame = video.get_video_params(fn)
            info_html = f'''
                <p>Video <b>{w} x {h}</b>
                | Codec <b>{codec}</b>
                | Frames <b>{frames:,}</b>
                | FPS <b>{fps:.2f}</b>
                | Duration <b>{duration:.2f}</b>
                | Size <b>{stat_size:,}</b>
                | Modified <b>{stat_mtime}</b></p><br>
                '''
        except Exception as e:  # keep preview even if probing fails
            log.warning(f'Video probe failed: file="{fn}" {e}')
            info_html = f'''
                <p>Video
                | Size <b>{stat_size:,}</b>
                | Modified <b>{stat_mtime}</b></p><br>
                '''
        return [
            gr.update(visible=False, value=[]),          # hide image gallery preview
            gr.update(visible=True, value=fn),           # show video player
            geninfo, geninfo, info_html
        ]
    else:  # image
        image = Image.open(fn)
        if in_gallery_folders(fn): # shown and registered as the file itself, which the gallery delete then accepts; any other allowed file is shown through a temp copy, the name comes from the client
            image.already_saved_as = fn
        geninfo, _items = images.read_info_from_image(image)
        info_html = f'''
            <p>Image <b>{image.width} x {image.height}</b>
            | Format <b>{image.format}</b>
            | Mode <b>{image.mode}</b>
            | Size <b>{stat_size:,}</b>
            | Modified <b>{stat_mtime}</b></p><br>
            '''
        return [gr.update(visible=True, value=[image]), gr.update(visible=False), geninfo, geninfo, info_html]


def open_media(fn):
    """read_media for the gallery tab: the infotext goes to the formatted panel as escaped html, not raw into the hidden html_info, which gradio still renders as html"""
    updates = read_media(fn)
    updates[2] = ui_common.infotext_to_html(updates[2])
    return updates


def create_ui():
    log.debug('UI initialize: tab=gallery')
    with gr.Blocks() as tab:
        with gr.Row(elem_id='tab-gallery-sort-buttons'):
            sort_buttons = []
            sort_buttons.append(sort_name := ToolButton(value=ui_symbols.sort_alpha, elem_classes=['gallery-sort']))
            sort_buttons.append(sort_size := ToolButton(value=ui_symbols.sort_size, elem_classes=['gallery-sort']))
            sort_buttons.append(sort_res := ToolButton(value=ui_symbols.sort_num, elem_classes=['gallery-sort']))
            sort_buttons.append(sort_time := ToolButton(value=ui_symbols.sort_time, elem_classes=['gallery-sort']))
            sort_buttons.append(clear_cache := ToolButton(value=ui_symbols.clear, elem_classes=['gallery-sort']))
            gr.Textbox(show_label=False, placeholder='Search', elem_id='tab-gallery-search')
            gr.HTML('', elem_id='tab-gallery-status')
            gr.HTML('', elem_id='tab-gallery-progress')
        with gr.Row():
            with gr.Column():
                gr.HTML('', elem_id='tab-gallery-folders')
            with gr.Column():
                gr.HTML('', elem_id='tab-gallery-files')
            with gr.Column():
                btn_gallery_image = gr.Button('', elem_id='tab-gallery-send-image', visible=False, interactive=True)
                gallery_video = gr.Video(None, elem_id='tab-gallery-video', show_label=False, visible=False)
                gallery_images, gen_info, html_info, html_info_formatted, html_log = ui_common.create_output_panel("gallery")
                btn_gallery_image.click(fn=open_media, _js='gallerySendImage', inputs=[html_info], outputs=[gallery_images, gallery_video, html_info_formatted, gen_info, html_log])

    sort_name.click(fn=None, _js='() => gallerySort("name")')
    sort_size.click(fn=None, _js='() => gallerySort("size")')
    sort_res.click(fn=None, _js='() => gallerySort("res")')
    sort_time.click(fn=None, _js='() => gallerySort("mod")')
    clear_cache.click(fn=None, _js='clearCache')

    return [(tab, 'Gallery', 'tab-gallery')]
