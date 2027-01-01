import json
import html
import os
import re
import shutil
import filecmp
import inspect
import platform
import subprocess
from weakref import WeakSet
import gradio as gr
from modules import paths, call_queue, shared, errors, ui_sections, ui_symbols, ui_components, generation_parameters_copypaste, images, scripts_manager, script_callbacks, infotext, processing
from modules.logger import log


folder_symbol = ui_symbols.folder
debug = log.trace if os.environ.get('SD_PASTE_DEBUG', None) is not None else lambda *args, **kwargs: None

warn_once_set = WeakSet()


def filter_ui_choices(choices: list[str], preferences: list[str] | None = None, selected: str | None = None) -> tuple[list[str], bool]:
    """Return display choices while preserving the current selection."""
    available = list(dict.fromkeys(choices))
    preferred = set(preferences or [])
    filtered = [choice for choice in available if choice in preferred]
    if not filtered:
        return available, False
    if selected in available and selected not in filtered:
        filtered.append(selected)
    if 'None' in filtered:
        filtered.remove('None')
        filtered.insert(0, 'None')
    return filtered, len(filtered) < len(available)


def gr_show(visible=True):
    return {"visible": visible, "__type__": "update"}


def get_image_info(generation_info, gallery, index):
    """The infotext of one gallery image and the generation info it was found in: the one the page holds for this gallery, else the file of the image, else the last results"""
    from modules.api.helpers import is_credentials_file # the secrets and auth files are never gallery images
    from modules.gr_tempdir import check_tmp_file # a file this server put in a gallery, or one in the output folders: the names come from the client
    index = max(int(index), 0) # a single image has no selected thumbnail
    if generation_info:
        info = json.loads(generation_info)
    else: # the control tab holds none
        if gallery and index < len(gallery):
            fn = os.path.normpath(gallery[index]['name'])
            text = images.read_info_from_image(fn)[0] if check_tmp_file(shared.demo, fn) and not is_credentials_file(fn) else ''
            if text:
                return text, {}
        processed = processing.processed
        if processed is None or (gallery and len(gallery) != len(processed.infotexts)): # of another gallery, or of this one before a delete
            return '', {}
        info = {k: getattr(processed, k) for k in ('infotexts', 'seed', 'all_seeds', 'index_of_first_image')}
    infotexts = info.get('infotexts', [])
    return infotexts[index] if index < len(infotexts) else '', info


def update_generation_info(generation_info, html_info, img_index, gallery=None):
    try:
        text, info = get_image_info(generation_info, gallery, img_index) if generation_info or gallery else ('', {})
        if text:
            return html_info, infotext_to_html(text)
        if len(info.get('infotexts', [])) > 0:
            return html_info, 'error fetching infotext'
        if not gallery: # all images were deleted: the next generation fills an empty text also when it repeats the last one
            return '', ''
    except Exception as e:
        log.trace(f'Update info: info="{generation_info}" {e}')
    return html_info, html_info


def update_shown_text(images_info, text, img_index, gallery, source_info=''):
    """The text of the selected image and its html for the process tab, where the send buttons use the text: without results they send the input image, so the text is the one of that image then; the text of a video and the message of a failed run stay"""
    try:
        selected = get_image_info(images_info, gallery, img_index)[0] if images_info and gallery else ''
    except Exception as e:
        log.trace(f'Update info: info="{images_info}" {e}')
        selected = ''
    if not selected and images_info and not gallery: # all results were deleted
        return source_info, infotext_to_html(source_info)
    return (selected, infotext_to_html(selected)) if selected else (text or source_info, gr.update())


def update_result_info(result, generation_info, gallery, img_index):
    """The html below a new result, which holds a message, if any, and the info of the first image: the gallery keeps the selected position, so the info is the one of that image"""
    try:
        text = get_image_info(generation_info, gallery, img_index)[0] if gallery and img_index > 0 else ''
    except Exception as e:
        log.trace(f'Update info: info="{generation_info}" {e}')
        text = ''
    return result.partition('<p><b>')[0] + infotext_to_html(text) if text else result


def plaintext_to_html(text, elem_classes=None):
    if elem_classes is None:
        elem_classes = []
    res = f'<p class="plaintext {" ".join(elem_classes)}">' + '<br>\n'.join([f"{html.escape(x)}" for x in text.split('\n')]) + '</p>'
    return res


def infotext_to_html(text):
    res = infotext.parse(text)
    prompt = res.get('Prompt', '')
    res.pop('Prompt', None)
    negative = res.get('Negative prompt', '')
    res.pop('Negative prompt', None)
    template = res.get('Template', '')
    res.pop('Template', None)
    negative_template = res.get('Negative template', '')
    res.pop('Negative template', None)

    runtime = {}
    if 'App' in res:
        runtime['App'] = res.get('App', '')
        res.pop('App', None)
    if 'Version' in res:
        runtime['Version'] = res.get('Version', '')
        res.pop('Version', None)
    if 'Pipeline' in res:
        runtime['Pipeline'] = res.get('Pipeline', '')
        res.pop('Pipeline', None)
    if 'Operations' in res:
        runtime['Operations'] = res.get('Operations', '')
        res.pop('Operations', None)

    params = [f'{k}: {v}' for k, v in res.items() if v is not None and not k.endswith('-1') and not k.endswith('-2')]
    params = '| '.join(params) if len(params) > 0 else ''

    runtime = [f'{k}: {v}' for k, v in runtime.items() if v is not None and not k.endswith('-1') and not k.endswith('-2')]
    runtime = '| '.join(runtime) if len(runtime) > 0 else ''

    code = ''
    if prompt is not None and len(prompt) > 0:
        code += f'<p><b>Prompt:</b> {html.escape(prompt)}</p>'
    if negative is not None and len(negative) > 0:
        code += f'<p><b>Negative:</b> {html.escape(negative)}</p>'
    if template is not None and len(template) > 0:
        code += f'<p><b>Template:</b> {html.escape(template)}</p>'
    if negative_template is not None and len(negative_template) > 0:
        code += f'<p><b>Negative Template:</b> {html.escape(negative_template)}</p>'
    if runtime is not None and len(runtime) > 0:
        code += f'<p><b>Runtime:</b> {html.escape(runtime)}</p>'
    if params is not None and len(params) > 0:
        code += f'<p><b>Parameters:</b> {html.escape(params)}</p>'
    return code


def remove_image_info(js_data, removed):
    """The generation info without the images removed from the gallery: info, seed and save look it up by the position in the gallery"""
    try:
        data = json.loads(js_data)
    except Exception:
        return js_data
    if len(removed) == 0 or not isinstance(data, dict) or not isinstance(data.get('infotexts'), list):
        return js_data
    first = data.get('index_of_first_image', 0)
    for key, start in (('infotexts', 0), ('all_prompts', first), ('all_negative_prompts', first), ('all_seeds', first)):
        data[key] = [v for i, v in enumerate(data.get(key) or [], start) if i not in removed]
    data['index_of_first_image'] = first - len([i for i in removed if i < first])
    return json.dumps(data)


def delete_files(js_data, files, all_files, index):
    from PIL import Image
    from modules.api.helpers import is_credentials_file # the secrets and auth files are never gallery images
    from modules.gr_tempdir import check_tmp_file, check_input_file # a file this server put in a gallery, or one in the output folders: the names come from the client

    def shown_image(fn): # the gallery shows an image with the name of its file from that file: a plain name is copied to the temp folder, and the next delete would remove the copy only
        if fn not in shown or not os.path.isfile(fn) or not check_tmp_file(shared.demo, fn):
            return fn
        image = Image.new('L', (1, 1))
        image.already_saved_as = fn
        return image

    shown = {os.path.normpath(filedata['name']) for filedata in files if isinstance(filedata, dict) and isinstance(filedata.get('name'), str)} # the images of this gallery: the page of the gallery tab also names those of the other galleries, which stay copies
    try:
        data = json.loads(js_data)
    except Exception:
        data = {}
    start_index = 0
    first_index = data.get('index_of_first_image', 0) if isinstance(data, dict) else 0 # the process tab posts the metadata of its input image, which can be json of another kind
    if (index > -1) and shared.opts.save_selected_only and (index >= first_index):  # ensures we are looking at a specific non-grid picture, and we have save_selected_only # pylint: disable=no-member
        if index < len(files):
            files = [files[index]]
            start_index = index
        else:
            log.error(f'Delete: index={index} first={first_index} files={len(files)} out of range')
            files = []
    deleted = []
    removed = set() # positions in the gallery
    all_files = [f.split('/file=', 1)[-1] if f.startswith(('http://', 'https://')) else f for f in all_files] if isinstance(all_files, list) else [] # a plain name can hold 'file=' itself
    all_files = [os.path.normpath(f) for f in all_files]
    all_files = [f for f in all_files if check_input_file(f) or (check_tmp_file(shared.demo, f) and not is_credentials_file(f))] # the gallery serves these, or a copy in the temp folder
    reference_dir = os.path.join('models', 'Reference')
    for image_index, filedata in enumerate(files, start_index):
        try:
            fn = os.path.normpath(filedata['name'])
            if reference_dir in fn or is_credentials_file(fn) or not check_tmp_file(shared.demo, fn):
                log.warning(f'Delete: file="{fn}" not allowed')
                continue
            if os.path.exists(fn) and os.path.isfile(fn):
                deleted.append(fn)
                os.remove(fn)
                if fn in all_files:
                    all_files.remove(fn)
                    removed.add(image_index)
                    log.warning(f'Delete: image="{fn}"')
                else:
                    log.warning(f'Delete: image="{fn}" ui mismatch')
            base, _ext = os.path.splitext(fn)
            desc = f'{base}.txt'
            if os.path.exists(desc) and os.path.isfile(desc) and not is_credentials_file(desc):
                os.remove(desc)
                log.warning(f'Delete: text="{fn}"')
        except Exception as e:
            log.error(f'Delete: file="{fn}" {e}')
    deleted = ', '.join(deleted) if len(deleted) > 0 else 'none'
    return [shown_image(f) for f in all_files], remove_image_info(js_data, removed), plaintext_to_html(f"Deleted: {deleted}", ['performance'])


def save_files(js_data, files, html_info, index):
    from modules.api.helpers import is_credentials_file # the secrets and auth files are never gallery images
    from modules.gr_tempdir import check_tmp_file # a file this server put in a gallery, or one in the output folders: the names come from the client
    os.makedirs(paths.resolve_output_path(shared.opts.outdir_samples, shared.opts.outdir_save), exist_ok=True)

    class PObject: # pylint: disable=too-few-public-methods
        def __init__(self, d=None):
            for k, v in (d or {}).items():
                setattr(self, k, v)
            self.prompt = getattr(self, 'prompt', None) or getattr(self, 'Prompt', None) or ''
            self.negative_prompt = getattr(self, 'negative_prompt', None) or getattr(self, 'Negative prompt', None) or ''
            self.sampler = getattr(self, 'sampler', None) or getattr(self, 'Sampler', None) or ''
            self.sampler_name = self.sampler
            self.seed = getattr(self, 'seed', None) or getattr(self, 'Seed', None) or 0
            if not isinstance(self.seed, int): # an image of another app can record any text as its seed
                self.seed = 0
            self.steps = getattr(self, 'steps', None) or getattr(self, 'Steps', None) or 0
            self.width = getattr(self, 'width', None) or getattr(self, 'Width', None) or getattr(self, 'Size-1', None) or 0
            self.height = getattr(self, 'height', None) or getattr(self, 'Height', None) or getattr(self, 'Size-2', None) or 0
            self.cfg_scale = getattr(self, 'cfg_scale', None) or getattr(self, 'CFG scale', None) or 0
            self.clip_skip = getattr(self, 'clip_skip', None) or getattr(self, 'CLiP-skip', None) or 1
            self.denoising_strength = getattr(self, 'denoising_strength', None) or getattr(self, 'Denoising', None) or 0
            self.index_of_first_image = getattr(self, 'index_of_first_image', 0)
            self.styles = getattr(self, 'styles', None) or getattr(self, 'Styles', None) or []
            if isinstance(self.styles, str): # as in the paste: the infotext joins styles with '; ', a style name may hold a comma
                separator = ';' if ';' in self.styles or self.styles.strip() in shared.prompt_styles.styles else ','
                self.styles = [s.strip() for s in self.styles.split(separator) if s.strip()]

            self.outpath_grids = paths.resolve_output_path(shared.opts.outdir_grids, shared.opts.outdir_txt2img_grids)
            self.infotexts = getattr(self, 'infotexts', [html_info])
            self.infotext = self.infotexts[0] if len(self.infotexts) > 0 else html_info
            self.all_negative_prompt = getattr(self, 'all_negative_prompts', [self.negative_prompt])
            self.all_prompts = getattr(self, 'all_prompts', [self.prompt])
            self.all_seeds = getattr(self, 'all_seeds', [self.seed])

            self.n_iter = 1
            self.batch_size = 1

    def name_taken(source, target):
        if os.path.exists(target):
            return not filecmp.cmp(source, target, shallow=False)
        return shared.opts.save_txt and os.path.exists(f"{os.path.splitext(target)[0]}.txt") # the text of an image with another extension

    try:
        data = json.loads(js_data)
    except Exception:
        data = None
    if not isinstance(data, dict) or 'infotexts' not in data: # the control tab holds no generation info, the process and gallery tabs the text of the shown image: the names are made from what each file records
        data = None
    p = PObject(data)
    start_index = 0
    if (index > -1) and shared.opts.save_selected_only and (index >= p.index_of_first_image):  # ensures we are looking at a specific non-grid picture, and we have save_selected_only # pylint: disable=no-member
        if index < len(files):
            files = [files[index]]
            start_index = index
        elif len(files) == 1:
            start_index = 0
        else:
            log.error(f'Save: index={index} first={p.index_of_first_image} files={len(files)} out of range')
            files = []
    filenames = []
    fullfns = []
    zip_entries = [] # (file, name in zip): filenames also holds the .txt names, which fullfns leaves out
    for image_index, filedata in enumerate(files, start_index):
        is_grid = image_index < p.index_of_first_image # pylint: disable=no-member
        i = 0 if is_grid else (image_index - p.index_of_first_image) # pylint: disable=no-member
        while len(p.all_seeds) <= i:
            p.all_seeds.append(p.seed)
        while len(p.all_prompts) <= i:
            p.all_prompts.append(p.prompt)
        while len(p.infotexts) <= i:
            p.infotexts.append(p.infotext)
        if 'name' in filedata and (paths.temp_dir not in filedata['name']) and os.path.isfile(filedata['name']):
            fullfn = os.path.normpath(filedata['name'])
            if is_credentials_file(fullfn) or not check_tmp_file(shared.demo, fullfn):
                log.warning(f'Save: file="{fullfn}" not allowed')
                continue
            fullfns.append(fullfn)
            base = paths.resolve_output_path(shared.opts.outdir_samples, shared.opts.outdir_save)
            if data is None:
                info = PObject(infotext.parse(images.read_info_from_image(fullfn)[0]))
                namegen = images.FilenameGenerator(info, seed=info.seed, prompt=info.prompt, image=None)
            else:
                namegen = images.FilenameGenerator(p, seed=p.all_seeds[i], prompt=p.all_prompts[i], image=None)  # pylint: disable=no-member
            dirname = namegen.apply(shared.opts.directories_filename_pattern or "[prompt_words]").lstrip(' ').rstrip('\\ /')
            destination = os.path.join(base, dirname)
            destination = namegen.sanitize(destination, base=base, unique=False) # an existing folder is used again, a new number is only for a file name
            os.makedirs(destination, exist_ok = True)
            tgt_filename = os.path.join(destination, os.path.basename(fullfn))
            name, ext = os.path.splitext(os.path.basename(fullfn))
            number = 0
            while name_taken(fullfn, tgt_filename): # another image of the same name was saved here before: both are kept
                number += 1
                tgt_filename = os.path.join(destination, f'{name}-{number}{ext}')
            relfn = os.path.relpath(tgt_filename, paths.resolve_output_path(shared.opts.outdir_samples, shared.opts.outdir_save))
            filenames.append(relfn)
            zip_entries.append((fullfn, relfn))
            if not os.path.exists(tgt_filename):
                try:
                    shutil.copy(fullfn, tgt_filename)
                    log.info(f'Copying image: file="{fullfn}" folder="{destination}"')
                except Exception as e:
                    log.error(f'Copying image: {fullfn} {e}')
            if shared.opts.save_txt:
                try:
                    from PIL import Image
                    image = Image.open(fullfn)
                    info, _ = images.read_info_from_image(image)
                    filename_txt = f"{os.path.splitext(tgt_filename)[0]}.txt"
                    zip_entries.append((filename_txt, os.path.relpath(filename_txt, base))) # also when it exists already
                    with open(filename_txt, "x", encoding="utf8") as file:
                        file.write(f"{info}\n")
                    log.debug(f'Save: text="{filename_txt}"')
                except FileExistsError:
                    log.warning(f'Save: text="{filename_txt}" already exists, skipping write')
                except Exception as e:
                    log.warning(f'Image description save failed: {filename_txt} {e}')
            script_callbacks.image_save_btn_callback(tgt_filename)
        else:
            image = generation_parameters_copypaste.image_from_url_text(filedata)
            info = p.infotexts[i + 1] if len(p.infotexts) > len(p.all_seeds) else p.infotexts[i] # infotexts may be offset by 1 because the first image is the grid
            if len(info) == 0:
                info = None
            if data is None and image is not None and image.info is not None:
                info, _items = images.read_info_from_image(image)
                items = infotext.parse(info)
                p = PObject(items)
            try:
                seed = p.all_seeds[i] if i < len(p.all_seeds) else p.seed
                prompt = p.all_prompts[i] if i < len(p.all_prompts) else p.prompt
                fullfn, txt_fullfn, _exif = images.save_image(image, paths.resolve_output_path(shared.opts.outdir_samples, shared.opts.outdir_save), "", seed=seed, prompt=prompt, info=info, extension=shared.opts.samples_format, grid=is_grid, p=p)
            except Exception as e:
                fullfn, txt_fullfn = None, None
                log.error(f'Save: image={image} i={i} seeds={p.all_seeds} prompts={p.all_prompts}')
                errors.display(e, 'save')
            if fullfn is None:
                continue
            filename = os.path.relpath(fullfn, paths.resolve_output_path(shared.opts.outdir_samples, shared.opts.outdir_save))
            filenames.append(filename)
            fullfns.append(fullfn)
            zip_entries.append((fullfn, filename))
            if txt_fullfn:
                filenames.append(os.path.basename(txt_fullfn))
                zip_entries.append((txt_fullfn, os.path.relpath(txt_fullfn, paths.resolve_output_path(shared.opts.outdir_samples, shared.opts.outdir_save))))
                # fullfns.append(txt_fullfn)
            script_callbacks.image_save_btn_callback(filename)
    if shared.opts.samples_save_zip and len(fullfns) > 1:
        zip_filepath = os.path.join(paths.resolve_output_path(shared.opts.outdir_samples, shared.opts.outdir_save), "images.zip")
        from zipfile import ZipFile
        with ZipFile(zip_filepath, "w") as zip_file:
            for zip_fullfn, zip_name in zip_entries:
                if os.path.isfile(zip_fullfn) and not is_credentials_file(zip_fullfn): # a text file that already existed can be the auth file
                    with open(zip_fullfn, mode="rb") as f:
                        zip_file.writestr(zip_name, f.read())
        fullfns.insert(0, zip_filepath)
    return gr.File.update(value=fullfns, visible=True), plaintext_to_html(f"Saved: {filenames[0] if len(filenames) > 0 else 'none'}", ['performance'])


def open_folder(result_gallery, gallery_index = 0):
    try:
        if gallery_index >= len(result_gallery):
            gallery_index = 0
        folder = os.path.dirname(result_gallery[gallery_index]['name'])
    except Exception:
        folder = shared.opts.outdir_samples
    if len(folder) == 0:
        return
    if not os.path.exists(folder):
        log.warning(f'Folder open: folder="{folder}" does not exist')
        return
    elif not os.path.isdir(folder):
        log.warning(f'Folder open: folder="{folder}" not a folder')
        return

    if not shared.cmd_opts.hide_ui_dir_config:
        path = os.path.normpath(folder)
        if platform.system() == "Windows":
            os.startfile(path) # pylint: disable=no-member
            return
        if platform.system() == "Darwin":
            opener = "open"
        elif "microsoft-standard-WSL2" in platform.uname().release:
            opener = "wslview" if shutil.which("wslview") is not None else "wsl-open"
        else:
            opener = "xdg-open"
        subprocess.Popen([opener, path])  # pylint: disable=consider-using-with


def create_output_panel(tabname, preview=True, prompt=None, height=None, transfer=True, scale=1, result_info=None, html_log_val='', images_info=None, source_info=None):
    with gr.Column(variant='panel', elem_id=f"{tabname}_results", scale=scale):
        with gr.Group(elem_id=f"{tabname}_gallery_container"):
            if tabname == "txt2img":
                gr.HTML(value="", elem_id="main_info", visible=False, elem_classes=["main-info"])
            result_gallery = gr.Gallery(value=[],
                                        label='Output',
                                        show_label=False,
                                        show_download_button=True,
                                        allow_preview=True,
                                        container=False,
                                        preview=preview,
                                        columns=shared.opts.ui_columns,
                                        object_fit='scale-down',
                                        height=height,
                                        elem_id=f"{tabname}_gallery",
                                        elem_classes=["gallery_main"],
                                       )
            if prompt is not None:
                ui_sections.create_caption_button(tab=tabname, inputs=result_gallery, outputs=prompt, what='output')
            button_image_fit = gr.Button(ui_symbols.resize, elem_id=f"{tabname}_image_fit", elem_classes=['image-fit'])
            button_image_fit.click(fn=None, _js="cycleImageFit", inputs=[], outputs=[])

        with gr.Column(elem_id=f"{tabname}_footer", elem_classes="gallery_footer"):
            dummy_component = gr.Label(visible=False)
            with gr.Row(elem_id=f"image_buttons_{tabname}", elem_classes="image-buttons"):
                if not shared.cmd_opts.listen:
                    open_folder_button = gr.Button('Open folder', visible=not shared.cmd_opts.hide_ui_dir_config, elem_id=f'open_folder_{tabname}')
                    open_folder_button.click(open_folder, _js="(gallery, dummy) => [gallery, selected_gallery_index()]", inputs=[result_gallery, dummy_component], outputs=[])
                else:
                    clip_files = gr.Button('Copy', elem_id=f'open_folder_{tabname}')
                    clip_files.click(fn=None, _js='clip_gallery_urls', inputs=[result_gallery], outputs=[])
                save = gr.Button('Save', elem_id=f'save_{tabname}')
                delete = gr.Button('Delete', elem_id=f'delete_{tabname}')
                if transfer:
                    buttons = generation_parameters_copypaste.create_buttons(["control", "txt2img", "img2img", "extras", "caption"])
                    if tabname in ("gallery", "txt2img", "img2img", "extras"):
                        prompt_buttons = generation_parameters_copypaste.create_buttons(["control"], label_prefix="✎", label_override="prompt", id_suffix="_prompt")
                        params_buttons = generation_parameters_copypaste.create_buttons(["control"], label_prefix="⚙", label_override="params", id_suffix="_params")
                    else:
                        prompt_buttons = None
                        params_buttons = None
                else:
                    buttons = None
                    prompt_buttons = None
                    params_buttons = None

            download_files = gr.File(None, file_count="multiple", interactive=False, show_label=False, visible=False, elem_id=f'download_files_{tabname}')
            with gr.Group():
                html_info = gr.HTML(elem_id=f'html_info_{tabname}', elem_classes="infotext", visible=False) # contains raw infotext as returned by wrapped call
                html_info_formatted = gr.HTML(elem_id=f'html_info_formatted_{tabname}', elem_classes="infotext", visible=True) # contains html formatted infotext
                html_log = gr.HTML(elem_id=f'html_log_{tabname}', elem_classes=["hint"], value=html_log_val)
                generation_info = gr.Textbox(visible=False, elem_id=f'generation_info_{tabname}')
                generation_info_button = gr.Button(visible=False, elem_id=f"{tabname}_generation_info_button")
                html_info.change(fn=lambda info, *args: update_result_info(infotext_to_html(info), *args), show_progress='hidden',
                    _js=f'(x, y, z) => [x, y, z, selected_gallery_index("{tabname}")]',
                    inputs=[html_info, generation_info, result_gallery, html_info],
                    outputs=[html_info_formatted],
                )

                source_text = dict(source_text_component=prompt or generation_info, last_params=tabname not in ('gallery', 'extras')) # these two show images of anywhere
                if images_info is None:
                    images_info, shown_info, update_info, more_info = generation_info, html_info, update_generation_info, []
                else: # the process tab: its generation_info is the plain text of the image shown, which can be an input image that was added after the results
                    shown_info, update_info, more_info = generation_info, update_shown_text, [source_info]
                    source_text.update(source_text_component=[images_info, generation_info], source_text_js='extract_text_from_process')
                result_field = result_info or html_info_formatted
                generation_info_dict = dict(fn=update_info, show_progress='hidden',
                    _js="(x, y, z, i, ...args) => [x, y, selected_gallery_index(), i, ...args]", # triggered on gallery change from js
                    inputs=[images_info, shown_info, html_info, result_gallery, *more_info],
                    outputs=[shown_info, result_field],
                )
                generation_info_button.click(**generation_info_dict)
                save.click(fn=call_queue.wrap_gradio_call(save_files), show_progress='hidden',
                    _js="(x, y, z, i) => [x, y, z, selected_gallery_index()]",
                    inputs=[generation_info, result_gallery, html_info, html_info],
                    outputs=[download_files, html_log],
                )
                delete_click = delete.click(fn=call_queue.wrap_gradio_call(delete_files), show_progress='hidden',
                    _js=f'(x, y, i, j) => [x, y, ...selected_gallery_files("{tabname}")]',
                    inputs=[images_info, result_gallery, html_info, html_info],
                    outputs=[result_gallery, images_info, html_log],
                )
                if tabname in ('txt2img', 'img2img', 'control', 'extras'): # the tabs that show the info of the selected image
                    delete_click.then(**generation_info_dict)
                if tabname == 'gallery':
                    delete_click.then(fn=None, _js='galleryRefresh') # the thumbnails of the open folder are listed by the page: without it the deleted file stays there

            if tabname == "txt2img":
                paste_field_names = scripts_manager.scripts_txt2img.paste_field_names
            elif tabname == "img2img":
                paste_field_names = scripts_manager.scripts_img2img.paste_field_names
            elif tabname == "control":
                paste_field_names = scripts_manager.scripts_control.paste_field_names
            else:
                paste_field_names = []
            debug(f'Paste field: tab={tabname} fields={paste_field_names}')
            if buttons is not None:
                for paste_tabname, paste_button in buttons.items():
                    debug(f'Create output panel: source={tabname} target={paste_tabname} button={paste_button}')
                    bindings = generation_parameters_copypaste.ParamBinding(
                        paste_button=paste_button,
                        tabname=paste_tabname,
                        source_tabname=tabname,
                        source_image_component=result_gallery,
                        paste_field_names=paste_field_names,
                        **source_text,
                    )
                    generation_parameters_copypaste.register_paste_params_button(bindings)
            if prompt_buttons is not None:
                for paste_tabname, paste_button in prompt_buttons.items():
                    debug(f'Create output panel prompt-only: source={tabname} target={paste_tabname} button={paste_button}')
                    generation_parameters_copypaste.register_paste_params_button(generation_parameters_copypaste.ParamBinding(
                        paste_button=paste_button,
                        tabname=paste_tabname,
                        source_tabname=tabname,
                        source_image_component=result_gallery,
                        paste_field_names=paste_field_names,
                        skip_image=True,
                        only_prompt=True,
                        **source_text,
                    ))
            if params_buttons is not None:
                for paste_tabname, paste_button in params_buttons.items():
                    debug(f'Create output panel params-only: source={tabname} target={paste_tabname} button={paste_button}')
                    generation_parameters_copypaste.register_paste_params_button(generation_parameters_copypaste.ParamBinding(
                        paste_button=paste_button,
                        tabname=paste_tabname,
                        source_tabname=tabname,
                        source_image_component=result_gallery,
                        paste_field_names=paste_field_names,
                        skip_image=True,
                        **source_text,
                    ))
            return result_gallery, generation_info, html_info, html_info_formatted, html_log


def create_refresh_button(refresh_component, refresh_method, refreshed_args = None, elem_id = None, visible: bool = True):
    def refresh():
        result = refresh_method()
        if refreshed_args is None:
            args = {"choices": result}
        elif callable(refreshed_args):
            args = refreshed_args()
        else:
            args = refreshed_args
        for k, v in args.items():
            setattr(refresh_component, k, v)
        accepted = inspect.signature(refresh_component.update).parameters
        if not any(p.kind == p.VAR_KEYWORD for p in accepted.values()):
            args = {k: v for k, v in args.items() if k in accepted} # creation-only args such as multiselect: gradio passes an update to the component's update(), which rejects them
        return gr.update(**args)

    refresh_button = ui_components.ToolButton(value=ui_symbols.refresh, elem_id=elem_id, visible=visible)
    refresh_button.click(fn=refresh, inputs=[], outputs=[refresh_component], show_progress='hidden')
    return refresh_button


def create_override_inputs(tab): # pylint: disable=unused-argument
    with gr.Row(elem_id=f"{tab}_override_settings_row"):
        visible = tab == 'control'
        override_settings = gr.Dropdown([], value=None, label="Override settings", visible=visible, elem_id=f"{tab}_override_settings", multiselect=True)
        override_settings.change(fn=lambda x: gr.Dropdown.update(visible=len(x) > 0), inputs=[override_settings], outputs=[override_settings])
    return override_settings


def reuse_seed(seed_component: gr.Number, reuse_button: gr.Button, generation_info: gr.Textbox | None = None, gallery: gr.Gallery | None = None):
    def reuse_click(selected_gallery_index, generation_info='', gallery=None):
        selected_gallery_index = int(selected_gallery_index)
        text, info = get_image_info(generation_info, gallery, selected_gallery_index)
        seed = info.get('seed', -1) # of the first image, when all were deleted
        image_seed = infotext.parse(text).get('Seed') # what the image itself records: grids, masks and a stopped batch shift the images against the list of seeds
        all_seeds = info.get('all_seeds', [])
        if isinstance(image_seed, int):
            seed = image_seed
        elif len(all_seeds) > 0:
            index = selected_gallery_index - info.get('index_of_first_image', 0)
            seed = all_seeds[index if 0 <= index < len(all_seeds) else 0]
        log.debug(f'Reuse seed: index={selected_gallery_index} seed={seed}')
        return seed

    inputs = [seed_component] + [c for c in (generation_info, gallery) if c is not None]
    reuse_button.click(fn=reuse_click, _js="(x, ...args) => [selected_gallery_index(), ...args]", inputs=inputs, outputs=[seed_component], show_progress='hidden')


def connect_reuse_seed(seed: gr.Number, reuse_seed_btn: gr.Button, generation_info: gr.Textbox):
    """Connects a reuse button to the seed from generation info."""
    def copy_seed(gen_info_string: str, index: int):
        restore_seed = -1
        try:
            gen_info = json.loads(gen_info_string)
            log.debug(f'Reuse: info={gen_info}')
            index -= gen_info.get('index_of_first_image', 0)
            index = int(index)
            all_seeds = gen_info.get('all_seeds', [-1])
            restore_seed = all_seeds[index if 0 <= index < len(all_seeds) else 0]
        except json.decoder.JSONDecodeError:
            if gen_info_string != '':
                log.error(f"Error parsing JSON generation info: {gen_info_string}")
        return [restore_seed, gr_show(False)]
    dummy_component = gr.Number(visible=False, value=0)
    reuse_seed_btn.click(fn=copy_seed, _js="(x, y) => [x, selected_gallery_index()]", show_progress='hidden', inputs=[generation_info, dummy_component], outputs=[seed, dummy_component])


def tokens_outer(*inner: str):
    return f"""<div class='gr-box gr-text-input token-counter-contents'>{"".join(inner)}</div>"""


def tokens_details(counts: list[int]):
    return f"""[<div class='token-counter-detailed'>{', '.join([str(t) for t in counts])}</div>]"""  # Note: "[" and "]" are outside of the div tag


def tokens_summary(total: int | str, max_length: int | str):
    return f"""<div class='token-counter-totals'>{total}/{max_length}</div>"""


def update_token_counter(text: str):
    if shared.state.job_count > 0:
        log.debug('Tokenizer busy')
        return gr.update(value=tokens_outer(tokens_summary("--", "--")), visible=True)

    from modules.extra_networks import parse_prompt

    max_length = 0
    prompt, _ = parse_prompt(text)
    prompt_list = [prompt]
    ids = []
    if shared.sd_loaded and hasattr(shared.sd_model, 'tokenizer') and shared.sd_model.tokenizer is not None:
        if shared.opts.prompt_attention == 'native':
            p_split = re.compile(r'\bBREAK\b|\n' if shared.opts.sd_textencder_linebreak else r'\bBREAK\b')
            prompt_list = re.split(p_split, prompt)

        tokenizer = shared.sd_model.tokenizer
        # For multi-modal processors (e.g., PixtralProcessor), use the underlying text tokenizer
        if hasattr(tokenizer, 'tokenizer') and tokenizer.tokenizer is not None:
            tokenizer = tokenizer.tokenizer
        has_bos_token = getattr(tokenizer, 'bos_token_id', None) is not None
        has_eos_token = getattr(tokenizer, 'eos_token_id', None) is not None
        model_max_length = getattr(tokenizer, 'model_max_length', 77)
        max_length = model_max_length - int(has_bos_token) - int(has_eos_token)
        if max_length is None or max_length < 0 or max_length > 10000:
            max_length = 0

        try:
            try:
                ids: list = getattr(tokenizer(prompt_list), 'input_ids', [])
            except TypeError:
                for p in prompt_list:
                    ids.append(getattr(tokenizer(p), 'input_ids', []))
        except Exception as e:
            if tokenizer not in warn_once_set:
                log.warning(f"Token counter: {e}")
                warn_once_set.add(tokenizer)
            return gr.update(value=tokens_outer(tokens_summary("??", max_length)), visible=True)

        token_counts = [len(group) - int(has_bos_token) - int(has_eos_token) for group in ids]
        token_counts = [tc for tc in token_counts if tc > 0]
        if len(token_counts) > 1:
            details_html = tokens_details(token_counts)
            totals_html = tokens_summary(sum(token_counts), max_length)
            return gr.update(value=tokens_outer(details_html, totals_html), visible=True)
        elif len(token_counts) == 1 and token_counts[0] > 0:
            totals_html = tokens_summary(token_counts[0], max_length)
            return gr.update(value=tokens_outer(totals_html), visible=True)
    return gr.update(value=tokens_outer(tokens_summary(0, max_length)), visible=False)
