import base64
import io
import unittest
from threading import Lock
from unittest.mock import Mock, patch

from PIL import Image

from modules import progress, scripts_manager, sd_models, sd_samplers, shared
from modules.api import generate, models
from modules.modeldata import model_data


def encode_png(image, **save_options):
    with io.BytesIO() as buffer:
        image.save(buffer, format='PNG', **save_options)
        return base64.b64encode(buffer.getvalue()).decode('ascii')


class TestAPIImg2ImgAlpha(unittest.TestCase):
    def prepare_inits(self, *payloads, background=None, script_name='', extra=None):
        api = generate.APIGenerate(Lock())
        api.default_script_arg_img2img = [0]
        script = Mock(args_from=1, args_to=1)
        script.title.return_value = 'test'
        runner = Mock(scripts=[script], selectable_scripts=[script])
        runner.after.return_value = None
        request = models.ReqImg2Img(
            init_images=list(payloads), width=8, height=8, send_images=False, img2img_background_color=background, script_name=script_name, extra=extra,
        )
        decoded = []
        flattened = []
        runner.run.side_effect = lambda p, *_: decoded.extend(p.init_images)

        def initialize(processing):
            # Exercise the real init-image processing without running inference.
            decoded.extend(processing.init_images)
            processing.init()
            flattened.extend(processing.init_images)

        with (
            patch.object(scripts_manager, 'scripts_img2img', runner),
            patch.object(model_data, 'get_sd_model', return_value=None),
            patch.object(sd_models, 'set_diffuser_pipe', return_value=None),
            patch.dict(sd_samplers.all_samplers_map, {'Default': object()}),
            patch.dict(shared.opts.data, img2img_background_color='#0000ff', img2img_color_correction=False, save_init_img=False),
            patch.object(shared, 'state', Mock(error=None)),
            patch.object(progress, 'start_task'),
            patch.object(progress, 'finish_task'),
            patch.object(generate, 'process_images', side_effect=initialize),
        ):
            self.response = api.post_img2img(request)
        return decoded, flattened

    def test_request_fill_replaces_hidden_red_and_preserves_opaque_rgb(self):
        transparent = Image.new('RGBA', (8, 8), (255, 0, 0, 0))
        opaque = Image.new('RGB', (8, 8), (14, 75, 38))
        decoded, flattened = self.prepare_inits(encode_png(transparent), encode_png(opaque), background='#ffffff')

        self.assertEqual(decoded[1].mode, 'RGB')
        self.assertEqual(flattened[1].mode, 'RGB')
        self.assertEqual(flattened[1].tobytes(), opaque.tobytes())
        self.assertEqual(flattened[0].mode, 'RGB')
        self.assertEqual(flattened[0].getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(decoded[0].getpixel((0, 0)), (255, 0, 0, 0))

    def test_selected_script_receives_composited_rgb(self):
        image = Image.new('RGBA', (8, 8), (255, 0, 0, 0))
        (script_image, *_), _ = self.prepare_inits(encode_png(image), background='#ffffff', script_name='test')

        self.assertEqual(script_image.getpixel((0, 0)), (255, 255, 255))

    def test_configured_fill_blends_partial_alpha(self):
        image = Image.new('RGBA', (8, 8), (255, 0, 0, 128))
        image.putpixel((1, 0), (24, 50, 90, 255))
        _, (flattened,) = self.prepare_inits(encode_png(image))

        self.assertEqual(flattened.getpixel((1, 0)), (24, 50, 90))
        self.assertEqual(flattened.getpixel((0, 0)), (128, 0, 127))

    def test_palette_png_transparency_uses_fill(self):
        image = Image.new('P', (8, 8))
        image.putpalette([255, 0, 0, 0, 255, 0])
        image.putpixel((1, 0), 1)
        data_url = f'data:image/png;base64,{encode_png(image, transparency=0)}'
        _, (flattened,) = self.prepare_inits(data_url)

        self.assertEqual(flattened.getpixel((1, 0)), (0, 255, 0))
        self.assertEqual(flattened.getpixel((0, 0)), (0, 0, 255))

    def test_images_in_the_extra_attributes_are_decoded(self):
        red, green = (encode_png(Image.new('RGB', (8, 8), color)) for color in ('red', 'lime'))
        for payloads in ((), (red,)):
            with self.subTest(payloads=len(payloads)):
                (decoded,), (init,) = self.prepare_inits(*payloads, extra={'init_images': [green]})
                self.assertEqual(self.response.parameters['extra'], {}) # the answer leaves out the images, as it does for the request's own
                self.assertEqual(decoded.getpixel((0, 0)), (0, 255, 0))
                self.assertEqual(init.getpixel((0, 0)), (0, 255, 0))

    def test_txt2img_takes_null_for_the_extra_attributes(self):
        api = generate.APIGenerate(Lock())
        api.default_script_arg_txt2img = [0]
        runner = Mock(scripts=[Mock()], selectable_scripts=[])
        runner.after.return_value = None
        with (
            patch.object(scripts_manager, 'scripts_txt2img', runner),
            patch.object(model_data, 'get_sd_model', return_value=None),
            patch.dict(sd_samplers.all_samplers_map, {'Default': object()}),
            patch.object(shared, 'state', Mock(error=None)),
            patch.object(progress, 'start_task'),
            patch.object(progress, 'finish_task'),
            patch.object(generate, 'process_images') as process,
        ):
            api.post_text2img(models.ReqTxt2Img(width=8, height=8, send_images=False, extra=None))
        process.assert_called_once()


if __name__ == '__main__':
    unittest.main()
