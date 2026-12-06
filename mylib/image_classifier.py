"""
Image classification (ONNX Runtime) and preprocessing utilities.

All functions operate on PIL Image objects in memory so they can be reused
cleanly by both the CLI (reading/writing files on disk) and the FastAPI service
(reading/returning bytes over HTTP).
"""

import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "model_artifacts"
IMAGE_SIZE = (224, 224)


def _validate_image(image: Image.Image) -> None:
    """Verify that the input is a valid PIL Image instance."""
    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image object")


class ONNXImageClassifier:
    """Wrapper around an ONNX Runtime InferenceSession for image classification."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        intra_op_num_threads: int = 2,
    ) -> None:
        model_path = Path(model_dir) / "model.onnx"
        labels_path = Path(model_dir) / "class_names.json"
        metadata_path = Path(model_dir) / "metadata.json"

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = intra_op_num_threads

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.classes: list[str] = json.loads(labels_path.read_text(encoding="utf-8"))[
            "classes"
        ]
        self.metadata: dict = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.exists()
            else {}
        )

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Resize to 224x224 RGB, scale to [0, 1], and format as (1, 3, 224, 224)."""
        _validate_image(image)
        resized = image.convert("RGB").resize(IMAGE_SIZE)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        return np.expand_dims(arr, axis=0)

    def predict(self, image: Image.Image) -> str:
        """Run ONNX inference and return the predicted class label."""
        input_tensor = self.preprocess(image)
        outputs = self.session.run(None, {self.input_name: input_tensor})
        logits = outputs[0][0]
        return self.classes[int(np.argmax(logits))]


def predict_image(
    image: Image.Image, classifier: ONNXImageClassifier | None = None
) -> str:
    """Predict the class of an image using an ONNXImageClassifier."""
    _validate_image(image)
    active_classifier = classifier or ONNXImageClassifier()
    return active_classifier.predict(image)


def resize_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize an image to the target (width, height) dimensions."""
    _validate_image(image)
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive integers")
    return image.resize((width, height))


def grayscale_image(image: Image.Image) -> Image.Image:
    """Convert an image to grayscale (mode 'L')."""
    _validate_image(image)
    return image.convert("L")


def rotate_image(image: Image.Image, angle: float) -> Image.Image:
    """Rotate an image counter-clockwise by the given angle in degrees."""
    _validate_image(image)
    return image.rotate(angle, expand=True)


def image_to_jpeg_bytes(image: Image.Image) -> bytes:
    """Serialize a PIL Image to JPEG bytes, converting unsupported modes to RGB."""
    _validate_image(image)
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()
