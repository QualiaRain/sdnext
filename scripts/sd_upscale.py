import math
import gradio as gr
from PIL import Image
from modules import processing, shared, images, devices, scripts_manager
from modules.processing import get_processed
from modules.shared import opts, state, log
from modules.image.util import flatten
from modules.image.grid import split_grid


class SDUpscaleScript(scripts_manager.Script):
    def title(self):
        return "SD Upscale"

    def show(self, is_img2img):
        return is_img2img

    def ui(self, _is_img2img):
        with gr.Row():
            info = gr.HTML("<span>&nbsp SD Upscale</span><br>")
        with gr.Row():
            overlap = gr.Slider(minimum=0, maximum=256, step=16, label='Tile overlap', value=64, elem_id=self.elem_id("overlap"))
            scale_factor = gr.Slider(minimum=1.0, maximum=4.0, step=0.05, label='Scale Factor', value=2.0, elem_id=self.elem_id("scale_factor"))
        with gr.Row():
            upscaler_index = gr.Dropdown(label='Upscaler', choices=[x.name for x in shared.sd_upscalers], value=shared.sd_upscalers[0].name, type="index", elem_id=self.elem_id("upscaler_index"))
        return [info, overlap, upscaler_index, scale_factor]

    def run(self, p, _, overlap, upscaler_index, scale_factor): # pylint: disable=arguments-differ
        init_img = None
        if getattr(p, 'init_images', None) is not None and len(p.init_images) > 0: # a control request without an input image has an empty list
            init_img = p.init_images[0]
        elif p.task_args.get('image', None) is not None and len(p.task_args['image']) > 0:
            init_img = p.task_args['image'][0]

        if init_img is None:
            log.error('SD upscale: no input image')
            return None
        init_img = flatten(init_img, opts.img2img_background_color)

        if isinstance(upscaler_index, str):
            upscaler_index = [x.name.lower() for x in shared.sd_upscalers].index(upscaler_index.lower())
        processing.fix_seed(p)
        upscaler = shared.sd_upscalers[upscaler_index]
        p.extra_generation_params["SD upscale overlap"] = overlap
        p.extra_generation_params["SD upscale upscaler"] = upscaler.name
        initial_info = None
        seed = p.seed
        if upscaler.name != "None":
            img = upscaler.scaler.upscale(init_img, scale_factor, upscaler.data_path)
        else:
            img = init_img
        devices.torch_gc()
        grid = split_grid(img, tile_w=init_img.width, tile_h=init_img.height, overlap=overlap)
        p.extra_generation_params["SD upscale overlap"] = grid.overlap # the overlap used: one that is not smaller than the tile is reduced
        batch_size = p.batch_size
        upscale_count = p.n_iter
        p.n_iter = 1
        p.do_not_save_grid = True
        save_combined = not p.do_not_save_samples # the tiles are never saved, the combined image only when the request saves its images
        p.do_not_save_samples = True
        work = []
        for _y, _h, row in grid.tiles:
            for tiledata in row:
                work.append(tiledata[2])

        batch_count = math.ceil(len(work) / batch_size)
        state.job_count = batch_count * upscale_count
        log.info(f"SD upscale: images={len(work)} tiles={len(grid.tiles)} batches={state.job_count}")

        result_images = []
        infotexts = [] # of the first tile of each upscale
        error = '' # of the first tile pass that failed: the passes after it begin their jobs with the error cleared
        for n in range(upscale_count):
            if n > 0 and state.stop_requested() and not state.error: # stopped by the user: the remaining upscales do not start
                break
            start_seed = seed + n
            p.seed = start_seed
            work_results = []
            initial_info = None
            failed = False
            p.all_seeds = [start_seed + x for x in range(batch_size)] # each upscale runs with its own seed; processing keeps the seeds it already has
            for i in range(batch_count):
                p.batch_size = batch_size
                p.init_images = work[i * batch_size:(i + 1) * batch_size]
                processed = processing.process_images(p)
                if state.error:
                    failed = True
                    error = error or state.error
                if not initial_info: # a failed pass has none
                    initial_info = processed.info
                work_results += processed.images
                work_results += [Image.new("RGB", (p.width, p.height)) for _ in range(len(p.init_images) - len(processed.images))] # a failed or stopped pass returns fewer images than tiles: blank ones keep the tiles of the next passes in their places
                if state.stop_requested() and not state.error: # stopped by the user: the remaining tiles do not start, each would run to its first step; a tile that failed does not end the run
                    break

            image_index = 0
            for _y, _h, row in grid.tiles:
                for tiledata in row:
                    tiledata[2] = work_results[image_index] if image_index < len(work_results) else Image.new("RGB", (p.width, p.height))
                    image_index += 1

            combined_image = images.combine_grid(grid)
            if initial_info is not None:
                combined_image.info['parameters'] = initial_info # as a generated image carries it: the api and an unsaved gallery image embed what the image holds
            result_images.append(combined_image)
            infotexts.append(initial_info)

            if opts.samples_save and save_combined and (processing.get_opt(p, 'keep_incomplete') or not (failed or state.stop_requested())): # a stopped upscale, or one with a failed tile, is saved only with 'Save interrupted media', as processing does with a stopped image
                images.save_image(combined_image, p.outpath_samples, "", start_seed, p.prompt, opts.samples_format, info=initial_info, p=p)

        if error and not state.error:
            state.error = error # reported with the result, as the failed batch of a plain request is
        processed = get_processed(p, result_images, seed, infotexts[0] if len(infotexts) > 0 else None, all_seeds=[seed + n for n in range(len(result_images))], infotexts=infotexts)
        log.info(f"SD upscale: images={result_images}")
        return processed
