import io
import unittest

import numpy as np
from PIL import Image

from app.inference import (
    InferenceError,
    class_activation,
    heatmap_overlay,
    jet,
    load_image,
    preprocess,
)


def encode(image, fmt):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


class PreprocessTest(unittest.TestCase):
    def test_mobilenet_scales_to_minus_one_and_one(self):
        white = preprocess(Image.new("RGB", (30, 20), (255, 255, 255)), "mobilenet_v2")
        black = preprocess(Image.new("RGB", (30, 20), (0, 0, 0)), "mobilenet_v2")
        self.assertEqual(white.shape, (224, 224, 3))
        self.assertTrue(np.allclose(white, 1.0))
        self.assertTrue(np.allclose(black, -1.0))

    def test_resnet_swaps_to_bgr_and_subtracts_the_mean(self):
        result = preprocess(Image.new("RGB", (30, 20), (10, 20, 30)), "resnet50")
        expected = np.array([30 - 103.939, 20 - 116.779, 10 - 123.68], dtype=np.float32)
        self.assertTrue(np.allclose(result[0, 0], expected, atol=1e-4))


class ActivationTest(unittest.TestCase):
    def test_activation_is_rectified_and_normalised(self):
        features = np.zeros((2, 2, 3), dtype=np.float32)
        features[0, 0] = [1, 0, 0]
        features[1, 1] = [0, 2, 0]
        kernel = np.zeros((3, 5), dtype=np.float32)
        kernel[0, 1] = 1.0
        kernel[1, 1] = -1.0
        cam = class_activation(features, kernel, 1)
        self.assertEqual(cam[0, 0], 1.0)
        self.assertEqual(cam[1, 1], 0.0)
        self.assertEqual(cam.max(), 1.0)

    def test_all_zero_activation_does_not_produce_nan(self):
        cam = class_activation(np.zeros((2, 2, 3), dtype=np.float32), np.ones((3, 5), dtype=np.float32), 0)
        self.assertFalse(np.isnan(cam).any())

    def test_overlay_keeps_size_and_mode(self):
        image = Image.new("RGB", (80, 50), (120, 120, 120))
        overlay = heatmap_overlay(image, np.random.rand(7, 7))
        self.assertEqual(overlay.size, image.size)
        self.assertEqual(overlay.mode, "RGB")

    def test_jet_range(self):
        colors = jet(np.linspace(0, 1, 11))
        self.assertEqual(colors.dtype, np.uint8)
        self.assertEqual(colors.shape, (11, 3))


class UploadTest(unittest.TestCase):
    def test_png_with_transparency_is_flattened_on_white(self):
        transparent = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        result = load_image(encode(transparent, "PNG"))
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.getpixel((5, 5)), (255, 255, 255))

    def test_non_image_is_rejected(self):
        with self.assertRaises(InferenceError):
            load_image(b"plain text")

    def test_unsupported_format_is_rejected(self):
        with self.assertRaises(InferenceError):
            load_image(encode(Image.new("RGB", (8, 8)), "GIF"))


if __name__ == "__main__":
    unittest.main()
