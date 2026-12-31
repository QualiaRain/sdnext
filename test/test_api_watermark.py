import base64
import io
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.exceptions import HTTPException
from PIL import Image

from modules import shared
from modules.api import endpoints, helpers, models
from modules.image import watermark


class TestAPIWatermark(unittest.TestCase):
    def test_mask_runs_for_rgb_watermark_received_by_api(self):
        def encode(image):
            with io.BytesIO() as buffer:
                image.save(buffer, format="PNG")
                return base64.b64encode(buffer.getvalue()).decode("ascii")

        self.addCleanup(watermark.load_watermark.cache_clear)
        watermark.load_watermark.cache_clear()
        with patch("modules.rembg.lucida.remove", return_value=Image.new("RGBA", (2, 2), "white")) as remove:
            watermark.post_watermark(
                image=encode(Image.new("RGB", (8, 8), "black")),
                wm_image=encode(Image.new("RGB", (2, 2), "white")),
                position="center",
                mask=True,
            )
        remove.assert_called_once()
        watermark.load_watermark.cache_clear()

    def test_generation_watermark_respects_auto_mask(self):
        from modules import scripts_manager
        from scripts import watermark as watermark_script

        self.addCleanup(watermark.load_watermark.cache_clear)
        watermark.load_watermark.cache_clear()
        with tempfile.TemporaryDirectory() as output_dir, patch.object(shared, "demo", SimpleNamespace(allowed_paths=[output_dir])): # a file named in a request must be in an allowed folder
            mark_path = os.path.join(output_dir, "mark.png")
            mark = Image.new("RGB", (2, 2), "white")
            mark.putpixel((1, 1), (255, 0, 0))
            mark.save(mark_path)
            masked_mark = Image.new("RGBA", mark.size, (255, 255, 255, 0))
            masked_mark.putpixel((1, 1), (255, 0, 0, 255))
            for auto_mask, background in ((True, (0, 0, 0)), (False, (255, 255, 255))):
                with self.subTest(auto_mask=auto_mask):
                    pp = scripts_manager.PostprocessImageArgs(image=Image.new("RGB", (8, 8), "black"))
                    with patch("modules.rembg.lucida.remove", return_value=masked_mark) as remove:
                        watermark_script.ScriptWatermark().postprocess_image(None, pp, "center", mark_path, auto_mask, 1.0, 1.0, 0, "")
                    self.assertEqual(remove.call_count, int(auto_mask))
                    self.assertEqual(pp.image.getpixel((3, 3)), background)
                    self.assertEqual(pp.image.getpixel((4, 4)), (255, 0, 0))

    def test_script_marks_a_video_without_an_image(self):
        from modules import scripts_manager
        from scripts import watermark as watermark_script

        pp = scripts_manager.PostprocessImageArgs(image=None, video="clip.mp4")
        with patch.object(watermark_script, "set_video_watermark", return_value="marked.mp4") as apply_video:
            watermark_script.ScriptWatermark().postprocess_image(None, pp, "center", SimpleNamespace(name="mark.png"), False, 1.0, 1.0, 0, "")
        self.assertEqual(apply_video.call_args.kwargs["wm_image"], "mark.png")
        self.assertEqual(pp.video, "marked.mp4")

    def test_scripts_refuse_a_watermark_file_outside_the_allowed_folders(self):
        from modules import scripts_manager, scripts_postprocessing
        from scripts import watermark as watermark_script

        self.addCleanup(watermark.load_watermark.cache_clear)
        with tempfile.TemporaryDirectory() as root:
            allowed, outside = os.path.join(root, "allowed"), os.path.join(root, "outside")
            for folder in (allowed, outside):
                os.mkdir(folder)
                Image.new("RGB", (2, 2), "white").save(os.path.join(folder, "mark.png"))
            for folder, color in ((allowed, (255, 255, 255)), (outside, (0, 0, 0))):
                mark_path = os.path.join(folder, "mark.png")
                with self.subTest(folder=os.path.basename(folder)), patch.object(shared, "demo", SimpleNamespace(allowed_paths=[allowed])):
                    pp = scripts_manager.PostprocessImageArgs(image=Image.new("RGB", (8, 8), "black"))
                    watermark_script.ScriptWatermark().postprocess_image(None, pp, "center", mark_path, False, 1.0, 1.0, 0, "")
                    self.assertEqual(pp.image.getpixel((4, 4)), color)
                    extras = scripts_postprocessing.PostprocessedImage(Image.new("RGB", (8, 8), "black"))
                    watermark_script.ScriptPostprocessingWatermark().process(extras, "center", mark_path, False, 1.0, 1.0, 0, "")
                    self.assertEqual(extras.image.getpixel((4, 4)), color)

    def test_censor_refuses_an_overlay_file_outside_the_allowed_folders(self):
        from fastapi.exceptions import HTTPException
        from modules import scripts_manager
        from modules.api import nudenet as nudenet_api
        from scripts import nudenet_ext
        from scripts.nudenet import nudenet

        detector = nudenet.NudeDetector.__new__(nudenet.NudeDetector) # without its model
        args = {"score": 0.2, "blocks": 3, "censor": ["item"], "method": "image"}
        encoded = helpers.encode_pil_to_base64(Image.new("RGB", (8, 8), "black")).decode("ascii")
        with tempfile.TemporaryDirectory() as root:
            allowed, outside = os.path.join(root, "allowed"), os.path.join(root, "outside")
            for folder in (allowed, outside):
                os.mkdir(folder)
                Image.new("RGBA", (8, 8), "white").save(os.path.join(folder, "overlay.png"))
            with patch.object(shared, "demo", SimpleNamespace(allowed_paths=[allowed])), patch.object(nudenet, "detector", detector), \
                    patch.object(detector, "detect", return_value=[{"label": "item", "score": 1.0, "box": [0, 0, 8, 8]}]):
                for folder, used in ((allowed, True), (outside, False)):
                    overlay = os.path.join(folder, "overlay.png")
                    with self.subTest(folder=os.path.basename(folder)):
                        pp = scripts_manager.PostprocessImageArgs(image=Image.new("RGB", (8, 8), "gray"))
                        nudenet_ext.process(pp=pp, overlay=overlay, **args)
                        self.assertEqual(pp.image.getpixel((4, 4)), (255, 255, 255) if used else (0, 0, 0))
                        if used:
                            result = nudenet_api.nudenet_censor(image=encoded, overlay=overlay, **args)
                            self.assertEqual(helpers.decode_base64_to_image(result["image"]).getpixel((4, 4)), (255, 255, 255))
                        else:
                            with self.assertRaises(HTTPException) as raised:
                                nudenet_api.nudenet_censor(image=encoded, overlay=overlay, **args)
                            self.assertEqual(raised.exception.status_code, 403)

    def test_watermark_decode_preserves_source_alpha_mode(self):
        image = Image.new("RGB", (2, 2), "white")
        encoded = watermark.encode_pil_to_base64(image, ext="PNG").decode("ascii")

        decoded = helpers.decode_base64_to_image(encoded, preserve_mode=True)

        self.assertEqual(decoded.mode, "RGB")

    def test_watermark_helper_applies_image_options_and_verifies_text(self):
        with patch.object(watermark, "decode_base64_to_image", side_effect=["image", "watermark"]), \
                patch.object(watermark, "set_image_watermark", return_value="visible") as apply_image, \
                patch.object(watermark, "set_text_watermark", return_value="complete") as apply_text, \
                patch.object(watermark, "encode_pil_to_base64", return_value="encoded") as encode:
            result = watermark.post_watermark(
                image="image-data",
                wm_text="hidden",
                wm_image="watermark-data",
                position="bottom/right",
                fmt="WEBP",
                quiet=True,
                mask=True,
                scale=0.5,
                opacity=0.7,
                pad=12,
                verify=True,
            )

        self.assertEqual(result, "encoded")
        self.assertEqual(apply_image.call_args.args, ("image", "watermark", "bottom/right"))
        self.assertEqual(apply_image.call_args.kwargs, {
            "mask": True,
            "scale": 0.5,
            "opacity": 0.7,
            "pad": 12,
            "quiet": True,
        })
        apply_text.assert_called_once_with("visible", "hidden", quiet=True, verify=True)
        encode.assert_called_once_with("complete", ext="WEBP")

    def test_post_image_forwards_optional_watermark_settings(self):
        request = models.ReqWatermark(
            image="image-data",
            wm_text="hidden",
            wm_image="watermark-data",
            position="bottom/right",
            mask=True,
            scale=0.5,
            opacity=0.7,
            pad=12,
            verify=True,
            image_format="WEBP",
        )
        with patch.object(watermark, "post_watermark", return_value="result") as apply:
            result = endpoints.post_watermark(request)

        self.assertEqual(result, "result")
        self.assertEqual(apply.call_args.kwargs, {
            "image": "image-data",
            "video": None,
            "video_format": None,
            "wm_text": "hidden",
            "wm_image": "watermark-data",
            "position": "bottom/right",
            "fmt": "WEBP",
            "mask": True,
            "scale": 0.5,
            "opacity": 0.7,
            "pad": 12,
            "verify": True,
            "quiet": True,
        })

    def test_post_requires_exactly_one_media_input(self):
        for request in (
            models.ReqWatermark(),
            models.ReqWatermark(image="image-data", video="video-data"),
        ):
            with self.subTest(request=request), self.assertRaises(HTTPException) as caught:
                endpoints.post_watermark(request)
            self.assertEqual(caught.exception.status_code, 400)

    def test_post_video_returns_encoded_result_and_forwards_options(self):
        with tempfile.TemporaryDirectory() as output_dir:
            output_path = os.path.join(output_dir, "watermarked.mp4")

            def fake_watermark(**kwargs):
                with open(output_path, "wb") as file:
                    file.write(b"watermarked video")
                self.assertEqual(kwargs["position"], "center")
                self.assertTrue(kwargs["mask"])
                self.assertEqual(kwargs["scale"], 0.75)
                self.assertEqual(kwargs["opacity"], 0.5)
                self.assertEqual(kwargs["pad"], 8)
                return output_path

            request = models.ReqWatermark(
                video=base64.b64encode(b"source video").decode("ascii"),
                video_format="mp4",
                wm_image="",
                position="center",
                mask=True,
                scale=0.75,
                opacity=0.5,
                pad=8,
            )
            with patch.object(watermark, "set_video_watermark", side_effect=fake_watermark):
                result = endpoints.post_watermark(request)

            self.assertEqual(base64.b64decode(result), b"watermarked video")
            self.assertFalse(os.path.exists(output_path))

    def test_post_video_classifies_read_and_write_failures(self):
        from modules import video

        mark = helpers.encode_pil_to_base64(Image.new("RGBA", (1, 1), "white"), ext="PNG").decode("ascii")
        header = b"YUV4MPEG2 W2 H2 F25:1 Ip A1:1 C420jpeg\n"
        frame = b"FRAME\n" + bytes((16, 16, 16, 16, 128, 128))
        for case, data, container, status, detail in (
            ("unreadable container", b"not a video at all", "mp4", 400, "Unable to read video"),
            ("no decodable frame", header, "y4m", 400, "Unable to read video"),
            ("writer failure", header + frame, "y4m", 500, "Unable to apply watermark to video"),
        ):
            with self.subTest(case=case):
                request = models.ReqWatermark(
                    video=base64.b64encode(data).decode("ascii"),
                    video_format=container,
                    wm_image=mark,
                    position="center",
                )
                with patch.object(video, "save_video", side_effect=video.VideoWriteError("forced write failure")) as save, self.assertRaises(HTTPException) as caught:
                    endpoints.post_watermark(request)
                self.assertEqual(caught.exception.status_code, status)
                self.assertEqual(caught.exception.detail, detail)
                self.assertEqual(save.call_count, int(status == 500))

    def test_video_playlist_opens_no_other_file(self):
        import av
        from modules import video
        from modules.video_models.video_reader import read_frames

        with tempfile.TemporaryDirectory() as folder:
            clip = os.path.join(folder, "clip.ts")
            with av.open(clip, mode="w") as container:
                stream = container.add_stream("mpeg2video", rate=25)
                stream.width = stream.height = 64
                stream.pix_fmt = "yuv420p"
                for frame in [av.VideoFrame.from_image(Image.effect_noise((64, 64), 100).convert("RGB"))] * 4 + [None]: # noise, for enough packets to recognize the container
                    container.mux(stream.encode(frame))
            self.assertEqual(len(read_frames(clip)), 4)
            playlists = {
                "m3u8": f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{clip}\n#EXT-X-ENDLIST\n",
                "ffconcat": "ffconcat version 1.0\nfile 'clip.ts'\n",
            }
            mark = helpers.encode_pil_to_base64(Image.new("RGBA", (1, 1), "white"), ext="PNG").decode("ascii")
            for ext, text in playlists.items():
                with self.subTest(ext=ext):
                    path = os.path.join(folder, f"list.{ext}")
                    with open(path, "w", encoding="utf8") as file:
                        file.write(text)
                    self.assertIn("error", video.get_video_info(path))
                    with self.assertRaises(RuntimeError):
                        read_frames(path)
                    request = models.ReqWatermark(video=base64.b64encode(text.encode()).decode("ascii"), video_format=ext, wm_image=mark, position="center")
                    with patch.object(video, "save_video", side_effect=video.VideoWriteError("unexpected write")), self.assertRaises(HTTPException) as caught:
                        endpoints.post_watermark(request)
                    self.assertEqual(caught.exception.status_code, 400)

    def test_video_rejects_image_only_text_watermarking(self):
        request = models.ReqWatermark(video="video-data", wm_text="hidden")
        with self.assertRaises(HTTPException) as caught:
            endpoints.post_watermark(request)
        self.assertEqual(caught.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
