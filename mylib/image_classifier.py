"""
Image classification and preprocessing utilities.
"""

import io
import random

from PIL import Image

CLASSES = ["cat", "dog", "bird", "car", "tree"]


def _validate_image(image: Image.Image) -> None:
    """Verify that the input is a valid PIL Image instance."""
    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image object")


def predict_image(image: Image.Image) -> str:
    """Randomly predict the class of an image."""
    _validate_image(image)
    return random.choice(CLASSES)


def resize_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize an image to the target (width, height) dimensions."""
    _validate_image(image)
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive integers")
    return image.resize((width, height))


def grayscale_image(image: Image.Image) -> Image.Image:
    """Convert an image to grayscale."""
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
