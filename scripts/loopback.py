import math
import random

import gradio as gr
from modules import images, processing, scripts_manager
from modules.processing import Processed
from modules.shared import opts, state, log


class LoopbackScript(scripts_manager.Script):
    def title(self):
        return "Loopback"

    def show(self, _is_img2img):
        return True

    def ui(self, _is_img2img):
        with gr.Row():
            gr.HTML("<span>&nbsp Loopback</span><br>")
        with gr.Row():
            loops = gr.Slider(minimum=1, maximum=32, step=1, label='Loops', value=2, elem_id=self.elem_id("loops"))
            final_denoising_strength = gr.Slider(minimum=0, maximum=1, step=0.01, label='Final strength', value=0.5, elem_id=self.elem_id("final_denoising_strength"))
        with gr.Row():
            denoising_curve = gr.Dropdown(label="Strength curve", choices=["Aggressive", "Linear", "Lazy"], value="Linear")
        with gr.Row():
            randomize_seed = gr.Checkbox(label="Randomize seed after each loop iteration", value=False)

        return [loops, final_denoising_strength, denoising_curve, randomize_seed]

    def run(self, p, loops, final_denoising_strength, denoising_curve, randomize_seed): # pylint: disable=arguments-differ
        processing.fix_seed(p)
        request = (p.denoising_strength, p.seed, p.n_iter)
        try:
            return self.run_loops(p, loops, final_denoising_strength, denoising_curve, randomize_seed)
        finally:
            p.denoising_strength, p.seed, p.n_iter = request # a list of inputs, as in the img2img batch tab or the control tab, runs this script again on the same p: each run starts from the request's strength, seed and batch count, not from where the last loop left them

    def run_loops(self, p, loops, final_denoising_strength, denoising_curve, randomize_seed):
        initial_batch_count = p.n_iter
        p.extra_generation_params['Loopback'] = final_denoising_strength
        p.batch_size = 1
        p.n_iter = 1
        if getattr(p, 'loopback_save_grid', None) is None:
            p.loopback_save_grid = not p.do_not_save_grid # as the request set it: the passes below turn it off for their own grids, and a list of inputs runs this script again on the same p
        info = None
        initial_seed = None
        initial_info = None
        initial_denoising_strength = p.denoising_strength
        initial_color_corrections = [processing.setup_color_correction(p.init_images[0])] if p.init_images is not None and len(p.init_images) > 0 else None
        grids = []
        all_images = []
        all_seeds = [] # seed and infotext of every image returned, each from the pass that made it
        all_infotexts = []
        initial_init_images = p.init_images
        first_seed = p.seed
        state.job_count = loops * initial_batch_count
        history = []
        error = '' # of the first pass that failed: the passes after it begin their jobs with the error cleared

        def calculate_denoising_strength(loop):
            strength = initial_denoising_strength
            if loops == 1:
                return strength
            progress = loop / (loops - 1)
            if denoising_curve == "Aggressive":
                strength = math.sin((progress) * math.pi * 0.5)
            elif denoising_curve == "Lazy":
                strength = 1 - math.cos((progress) * math.pi * 0.5)
            else:
                strength = progress
            change = (final_denoising_strength - initial_denoising_strength) * strength
            return initial_denoising_strength + change

        for _n in range(initial_batch_count):
            p.init_images = initial_init_images
            p.denoising_strength = initial_denoising_strength
            p.seed = first_seed + _n # each batch runs with its own seed, as batches of a plain generation do
            p.all_seeds = [p.seed] # processing keeps the seeds it already has
            last_image = None
            skipped = False

            for i in range(loops):
                p.n_iter = 1
                p.batch_size = 1
                p.do_not_save_grid = True
                if opts.img2img_color_correction:
                    p.color_corrections = initial_color_corrections
                processed = processing.process_images(p)
                error = error or state.error
                if processed is None:
                    log.error("Loopback: processing output is none")
                    return Processed(p, [], None, None)
                if state.interrupted or state.skipped:
                    break
                if len(processed.images) == 0: # skipped before its first step: processing has already cleared the skip, end this chain as a skip during sampling does
                    skipped = True
                    break
                if initial_seed is None:
                    initial_seed = processed.seed
                    initial_info = processed.info
                if randomize_seed:
                    p.seed = random.randrange(4294967294)
                    p.all_seeds = [p.seed]
                p.denoising_strength = calculate_denoising_strength(i + 1)
                last_image = processed.images[0]
                last_seed, last_info = processed.seed, processed.info
                p.init_images = [last_image]
                log.info(f'Loopback: iteration={i} seed={p.seed} curve={denoising_curve} strength={p.denoising_strength}:{final_denoising_strength}')
                if initial_batch_count == 1:
                    history.append(last_image)
                    all_images.append(last_image)
                    all_seeds.append(last_seed)
                    all_infotexts.append(last_info)

            if (initial_batch_count > 1) and (not skipped) and (not state.skipped) and (not state.interrupted):
                history.append(last_image)
                all_images.append(last_image)
                all_seeds.append(last_seed)
                all_infotexts.append(last_info)
            if state.interrupted:
                break

        if error and not state.error:
            state.error = error # reported with the result, as the failed batch of a plain request is
        if len(history) > 1:
            grid = images.image_grid(history, rows=1)
            if opts.grid_save and p.loopback_save_grid:
                images.save_image(grid, p.outpath_grids, "grid", initial_seed, p.prompt, opts.grid_format, info=info, grid=True, p=p)
            if opts.return_grid:
                grids.append(grid)
        all_images = grids + all_images
        processed = Processed(p, all_images, initial_seed, initial_info, all_seeds=[initial_seed] * len(grids) + all_seeds, infotexts=[initial_info] * len(grids) + all_infotexts) # one entry per returned image, the grid included
        return processed
