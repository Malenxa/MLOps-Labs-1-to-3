"""Unit testing of the image classifier and preprocessing logic."""

import io
import json

from PIL import Image
import pytest

from mylib.image_classifier import (
    DEFAULT_MODEL_DIR,
    ONNXImageClassifier,
    grayscale_image,
    image_to_jpeg_bytes,
    predict_image,
    resize_image,
    rotate_image,
)


@pytest.fixture
def sample_image():
    """Create a small in-memory RGB image for unit tests."""
    return Image.new("RGB", (100, 80), color=(255, 0, 0))


def test_model_artifacts_exist():
    """Verify that the exported ONNX model and class labels exist."""
    assert (DEFAULT_MODEL_DIR / "model.onnx").is_file()
    assert (DEFAULT_MODEL_DIR / "class_names.json").is_file()


def test_predict_image(sample_image):
    """Verify that predict_image returns one of the exported class labels."""
    classes = json.loads(
        (DEFAULT_MODEL_DIR / "class_names.json").read_text(encoding="utf-8")
    )["classes"]
    classifier = ONNXImageClassifier()
    prediction = predict_image(sample_image, classifier=classifier)
    assert prediction in classes


def test_resize_image(sample_image):
    """Verify that resize_image produces the exact requested dimensions."""
    resized = resize_image(sample_image, 50, 40)
    assert resized.size == (50, 40)


@pytest.mark.parametrize("width, height", [(0, 40), (50, 0), (-10, 40), (50, -5)])
def test_resize_invalid_dimensions(sample_image, width, height):
    """Verify that non-positive dimensions raise ValueError."""
    with pytest.raises(ValueError, match="positive integers"):
        resize_image(sample_image, width, height)


def test_grayscale_image(sample_image):
    """Verify that grayscale_image converts the image to gray."""
    gray = grayscale_image(sample_image)
    assert gray.mode == "L"
    assert gray.size == sample_image.size


def test_rotate_image(sample_image):
    """Verify that rotating by 90 degrees with expand swaps width and height."""
    rotated = rotate_image(sample_image, 90)
    assert rotated.size == (80, 100)


def test_invalid_image_object():
    """Verify that non-Image inputs raise TypeError."""
    with pytest.raises(TypeError, match="PIL Image"):
        predict_image("not_an_image")


def test_image_to_jpeg_bytes_from_rgba():
    """Verify that RGBA images are safely converted and serialized as JPEG bytes."""
    rgba = Image.new("RGBA", (20, 20), color=(0, 255, 0, 128))
    data = image_to_jpeg_bytes(rgba)
    reopened = Image.open(io.BytesIO(data))
    assert reopened.format == "JPEG"
    assert reopened.mode == "RGB"
    assert reopened.size == (20, 20)
