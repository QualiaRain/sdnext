import os
import json
import gradio as gr
from modules import scripts_manager, shared, ui_common, postprocessing, call_queue, generation_parameters_copypaste
from modules.logger import log


def submit_info(image, images_info='', img_index=0, gallery=None):
    from modules.extras import run_pnginfo
    _, geninfo, info = run_pnginfo(image)
    if hasattr(scripts_manager, 'scripts_postproc'):
        scripts_manager.scripts_postproc.image_changed()
    text = geninfo if image is not None else ui_common.update_shown_text(images_info, '', img_index, gallery)[0] # results stay when the input image is removed
    return ui_common.infotext_to_html(text), info, text, geninfo


def submit_video(video, images_info='', img_index=0, gallery=None, source_info=''):
    if not video or not isinstance(video, str) or not os.path.isfile(video): # was removed: the results and the input image stay
        text = ui_common.update_shown_text(images_info, '', img_index, gallery, source_info)[0]
        return ui_common.infotext_to_html(text), '', text
    from html import escape
    from modules.video import get_video_info, get_video_metadata
    info = get_video_info(video)
    metadata = get_video_metadata(video)
    if metadata:
        info['metadata'] = metadata
    html = [f'<b>{k}</b>: {escape(str(v))}' for k, v in info.items()] # the metadata is whatever the maker of the file wrote
    html = '<br>'.join(html)
    text = next((v for k, v in metadata.items() if k.lower() == 'comment'), '') # the generation text of a video made here
    return html, '', text


def submit_process(job_id, tab_index, extras_image, image_batch, extras_batch_input_dir, extras_batch_output_dir, extras_video, show_extras_results, save_output, *script_inputs): # pylint: disable=unused-argument
    from modules.ui_common import infotext_to_html
    result_images, result_video, geninfo, params = postprocessing.run_postprocessing(tab_index, extras_image, image_batch, extras_batch_input_dir, extras_batch_output_dir, extras_video, show_extras_results, *script_inputs, save_output=save_output)

    gr_result_image = gr.update(value=result_images, visible=tab_index != 3)
    gr_result_video = gr.update(value=result_video, visible=tab_index == 3)
    if tab_index == 3 and result_video is None: # geninfo holds the failure reason, which is not infotext
        from html import escape
        return gr_result_image, gr_result_video, '', f'<p><b>Error:</b> {escape(geninfo)}</p>', '', ''
    infos = [image.info.get('postprocessing', '') for image in result_images]
    if len(infos) > 0: # else the text of a video, of an error or of images that are not shown
        geninfo = infos[0]
    text = geninfo if len(infos) > 0 or (params and tab_index != 3) else '' # an error has no params; neither it nor the properties of a video are a text to send
    return gr_result_image, gr_result_video, text, infotext_to_html(geninfo), json.dumps({'infotexts': infos}) if len(infos) > 0 else '', '' # the last one takes the time of the run


def create_ui():
    log.debug('UI initialize: tab=process')
    tab_index = gr.State(value=0) # pylint: disable=abstract-class-instantiated
    images_info = gr.Textbox(visible=False, elem_id="extras_images_info") # the texts of all results: generation_info holds the one of the image shown, which the send buttons use
    source_info = gr.Textbox(visible=False, elem_id="extras_source_info") # the text of the input image
    with gr.Row(equal_height=False, variant='compact', elem_classes="extras", elem_id="extras_tab"):
        with gr.Column(variant='compact'):
            with gr.Tabs(elem_id="mode_extras"):
                with gr.Tab('Process Image', id="single_image", elem_id="extras_single_tab") as tab_single:
                    extras_image = gr.Image(label="Source", interactive=True, type="pil", elem_id="extras_image")
                with gr.Tab('Process Batch', id="batch_process", elem_id="extras_batch_process_tab") as tab_batch:
                    image_batch = gr.Files(label="Batch process", interactive=True, elem_id="extras_image_batch")
                with gr.Tab('Process Folder', id="batch_from_directory", elem_id="extras_batch_directory_tab") as tab_batch_dir:
                    extras_batch_input_dir = gr.Textbox(label="Input directory", **shared.hide_dirs, placeholder="A directory on the same machine where the server is running.", elem_id="extras_batch_input_dir")
                    extras_batch_output_dir = gr.Textbox(label="Output directory", **shared.hide_dirs, placeholder="Leave blank to save images to the default path.", elem_id="extras_batch_output_dir")
                    show_extras_results = gr.Checkbox(label='Show result images', value=True, elem_id="extras_show_extras_results")
                with gr.Tab('Process Video', id="process_video", elem_id="extras_process_video_tab") as tab_process_video:
                    extras_video = gr.Video(label="Input Video", show_label=False, height=512, interactive=True, elem_id="extras_video")
            with gr.Row():
                save_output = gr.Checkbox(label='Save output', value=True, elem_id="extras_save_output")

            script_inputs = scripts_manager.scripts_postproc.setup_ui()
        with gr.Column(elem_id="extras_output_column"):
            id_part = 'extras'
            with gr.Row(elem_id=f"{id_part}_generate_box", elem_classes="generate-box"):
                submit = gr.Button('Process', elem_id=f"{id_part}_generate", variant='primary')
                interrupt = gr.Button('Stop', elem_id=f"{id_part}_interrupt", variant='secondary')
                interrupt.click(fn=shared.state.interrupt, inputs=[], outputs=[])
                skip = gr.Button('Skip', elem_id=f"{id_part}_skip", variant='secondary')
                skip.click(fn=shared.state.skip, inputs=[], outputs=[])
                pause = gr.Button('Pause', elem_id=f"{id_part}_pause")
                pause.click(fn=shared.state.pause, _js='checkPaused', inputs=[], outputs=[])

            with gr.Tabs(elem_id="extras_output_tabs"):
                with gr.Tab('Image', id="process_output_image", elem_id="extras_output_image_tab"):
                    result_images, generation_info, _html_info, html_info_formatted, html_log = ui_common.create_output_panel("extras", images_info=images_info, source_info=source_info)
                with gr.Tab('Video', id="process_output_video", elem_id="extras_output_video_tab"):
                    result_video = gr.Video(label="Video", show_label=False, interactive=False, elem_id="extras_output_video", visible=False)

            gr.HTML('File metadata')
            exif_info = gr.HTML(elem_id="pnginfo_html_info")

            with gr.Row(elem_id='copy_buttons_process'):
                copy_process_buttons = generation_parameters_copypaste.create_buttons(["txt2img", "img2img", "control", "caption"])

        for tabname, button in copy_process_buttons.items():
            generation_parameters_copypaste.register_paste_params_button(generation_parameters_copypaste.ParamBinding(paste_button=button, tabname=tabname, source_image_component=[result_images, extras_image, images_info, generation_info], source_image_js='extract_image_from_process', source_text_component=[result_images, extras_image, images_info, source_info, generation_info], source_text_js='extract_image_text_from_process', last_params=False))
        generation_parameters_copypaste.add_paste_fields("extras", extras_image, None)

    job_id = gr.Textbox(value='none', visible=False)
    tab_single.select(fn=lambda: 0, inputs=[], outputs=[tab_index])
    tab_batch.select(fn=lambda: 1, inputs=[], outputs=[tab_index])
    tab_batch_dir.select(fn=lambda: 2, inputs=[], outputs=[tab_index])
    tab_process_video.select(fn=lambda: 3, inputs=[], outputs=[tab_index])

    extras_image.change(
        _js='(x, y, z, i) => [x, y, selected_gallery_index("extras"), i]',
        fn=submit_info,
        inputs=[extras_image, images_info, images_info, result_images],
        outputs=[html_info_formatted, exif_info, generation_info, source_info],
    )
    extras_video.change(
        _js='(x, y, z, i, j) => [x, y, selected_gallery_index("extras"), i, j]',
        fn=submit_video,
        inputs=[extras_video, images_info, images_info, result_images, source_info],
        outputs=[html_info_formatted, exif_info, generation_info],
    )

    submit.click(
        _js="submit_postprocessing",
        fn=call_queue.wrap_gradio_gpu_call(submit_process, extra_outputs=[None, None, '', '', ''], name='Postprocess'),
        inputs=[
            job_id,
            tab_index,
            extras_image,
            image_batch,
            extras_batch_input_dir,
            extras_batch_output_dir,
            extras_video,
            show_extras_results,
            save_output,
            *script_inputs,
        ],
        outputs=[
            result_images,
            result_video,
            generation_info,
            html_info_formatted,
            images_info,
            html_log,
        ]
    ).then( # the gallery keeps the selected position
        _js='(x, y, z, i, j) => [x, y, selected_gallery_index("extras"), i, j]',
        fn=ui_common.update_shown_text,
        inputs=[images_info, generation_info, generation_info, result_images, source_info],
        outputs=[generation_info, html_info_formatted],
        show_progress='hidden',
    )
