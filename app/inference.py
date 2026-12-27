import base64
import io
import threading
import time
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 40_000_000

CLASS_NAMES = ["Cargo", "Military", "Carrier", "Cruise", "Tankers"]
IMAGE_SIZE = (224, 224)
DISPLAY_SIZE = 640
CAFFE_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

MODEL_SPECS = {
    "mobilenet_v2": {"label": "MobileNetV2", "file": "mobilenet_v2_float32.tflite"},
    "resnet50": {"label": "ResNet50", "file": "resnet50_dynamic.tflite"},
}
HEAD_WEIGHTS_FILE = "head_weights.npz"


class InferenceError(ValueError):
    pass


def load_image(data):
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in ALLOWED_FORMATS:
                raise InferenceError("Unsupported file type. Please upload a JPEG, PNG, or WebP image.")
            source.load()
            image = ImageOps.exif_transpose(source)
    except InferenceError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise InferenceError("The uploaded file could not be read as an image.")

    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def display_copy(image):
    preview = image.copy()
    preview.thumbnail((DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.BILINEAR)
    return preview


def to_data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def preprocess(image, model_name):
    array = np.asarray(image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)
    if model_name == "mobilenet_v2":
        return array / 127.5 - 1.0
    return np.ascontiguousarray(array[..., ::-1] - CAFFE_MEAN)


def class_activation(features, kernel, class_index):
    cam = np.maximum(np.tensordot(features, kernel[:, class_index], axes=([2], [0])), 0)
    peak = cam.max()
    return cam / peak if peak > 0 else cam


def jet(values):
    red = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    green = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    blue = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    return (np.stack([red, green, blue], axis=-1) * 255).astype(np.uint8)


def heatmap_overlay(image, cam, opacity=0.45):
    resized = Image.fromarray(cam.astype(np.float32)).resize(image.size, Image.Resampling.BILINEAR)
    heat = jet(np.clip(np.asarray(resized), 0, 1))
    base = np.asarray(image, dtype=np.float32)
    blended = (1 - opacity) * base + opacity * heat.astype(np.float32)
    return Image.fromarray(blended.astype(np.uint8))


class TFLiteModel:
    def __init__(self, path):
        self.lock = threading.Lock()
        self.interpreter = Interpreter(model_path=str(path))
        self.interpreter.allocate_tensors()
        self.input_index = self.interpreter.get_input_details()[0]["index"]
        outputs = self.interpreter.get_output_details()
        self.probability_index = next(o["index"] for o in outputs if len(o["shape"]) == 2)
        self.feature_index = next(o["index"] for o in outputs if len(o["shape"]) == 4)

    def __call__(self, array):
        with self.lock:
            self.interpreter.set_tensor(self.input_index, array[None].astype(np.float32))
            self.interpreter.invoke()
            probabilities = np.copy(self.interpreter.get_tensor(self.probability_index)[0])
            features = np.copy(self.interpreter.get_tensor(self.feature_index)[0])
        return probabilities, features


class ShipClassifier:
    def __init__(self, models_dir):
        models_dir = Path(models_dir)
        required = [spec["file"] for spec in MODEL_SPECS.values()] + [HEAD_WEIGHTS_FILE]
        missing = [name for name in required if not (models_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing files in {models_dir}: {', '.join(missing)}")

        weights = np.load(models_dir / HEAD_WEIGHTS_FILE)
        self.kernels = {name: weights[name] for name in MODEL_SPECS}
        self.models = {name: TFLiteModel(models_dir / spec["file"]) for name, spec in MODEL_SPECS.items()}

    def predict(self, image, preview, model_name):
        started = time.perf_counter()
        probabilities, features = self.models[model_name](preprocess(image, model_name))
        elapsed = (time.perf_counter() - started) * 1000

        top = int(np.argmax(probabilities))
        cam = class_activation(features, self.kernels[model_name], top)
        return {
            "model": model_name,
            "model_label": MODEL_SPECS[model_name]["label"],
            "predicted": CLASS_NAMES[top],
            "confidence": float(probabilities[top]),
            "probabilities": [
                {"class": name, "probability": float(value)}
                for name, value in zip(CLASS_NAMES, probabilities)
            ],
            "gradcam": to_data_url(heatmap_overlay(preview, cam)),
            "inference_ms": round(elapsed, 1),
        }
