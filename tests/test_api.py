"""Integration testing with the FastAPI application."""

import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from api.api import app
from mylib.image_classifier import DEFAULT_MODEL_DIR

SAMPLE_IMAGE_PATH = Path(__file__).resolve().parent / "images" / "sample.jpg"


@pytest.fixture
def client():
    """Testing client from FastAPI using a context manager so lifespan runs."""
    with TestClient(app) as test_client:
        yield test_client


def _load_sample_image_bytes() -> tuple[io.BytesIO, tuple[int, int]]:
    """Open the sample repository image and return (JPEG BytesIO, (width, height))."""
    with Image.open(SAMPLE_IMAGE_PATH) as img:
        rgb_img = img.convert("RGB")
        img_bytes = io.BytesIO()
        rgb_img.save(img_bytes, format="JPEG")
        img_bytes.seek(0)
        return img_bytes, rgb_img.size


def test_home_endpoint(client):
    """Verify that the endpoint / returns the home page."""
    response = client.get("/")
    assert response.status_code == 200
    assert "Image Classifier" in response.text


def test_health_endpoint(client):
    """Verify that the health check answers."""
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "model" in payload


def test_predict_endpoint(client):
    """Verify that /predict returns a valid class name for an uploaded image."""
    classes = json.loads(
        (DEFAULT_MODEL_DIR / "class_names.json").read_text(encoding="utf-8")
    )["classes"]
    img_bytes, _ = _load_sample_image_bytes()
    response = client.post(
        "/predict",
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["filename"] == "sample.jpg"
    assert payload["predicted_class"] in classes


def test_predict_invalid_file(client):
    """Verify that /predict rejects non-image uploads with HTTP 400."""
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", io.BytesIO(b"not an image"), "text/plain")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image file"


def test_resize_endpoint(client):
    """Verify that /resize returns a JPEG image with the target dimensions."""
    img_bytes, _ = _load_sample_image_bytes()
    response = client.post(
        "/resize",
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
        data={"width": "50", "height": "40"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    resized = Image.open(io.BytesIO(response.content))
    assert resized.size == (50, 40)


def test_resize_invalid_dimensions(client):
    """Verify that /resize rejects non-positive dimensions with HTTP 400."""
    img_bytes, _ = _load_sample_image_bytes()
    response = client.post(
        "/resize",
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
        data={"width": "0", "height": "40"},
    )
    assert response.status_code == 400
    assert "positive integers" in response.json()["detail"]


def test_resize_invalid_parameters(client):
    """Verify that /resize rejects non-integer or missing form parameters."""
    img_bytes, _ = _load_sample_image_bytes()
    response = client.post(
        "/resize",
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
        data={"width": "fifty"},  # non-numeric and missing height
    )
    assert response.status_code == 422


def test_grayscale_endpoint(client):
    """Verify that /grayscale returns a grayscale JPEG image."""
    img_bytes, (width, height) = _load_sample_image_bytes()
    response = client.post(
        "/grayscale",
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    gray = Image.open(io.BytesIO(response.content))
    assert gray.mode == "L"
    assert gray.size == (width, height)


def test_rotate_endpoint(client):
    """Verify that /rotate rotates the uploaded image."""
    img_bytes, (width, height) = _load_sample_image_bytes()
    response = client.post(
        "/rotate",
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
        data={"angle": "90"},
    )
    assert response.status_code == 200
    rotated = Image.open(io.BytesIO(response.content))
    assert rotated.size == (height, width)
