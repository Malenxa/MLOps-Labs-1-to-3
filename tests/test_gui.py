"""Unit tests for the Gradio GUI frontend."""

from unittest.mock import MagicMock, patch

import gradio as gr
from PIL import Image
import requests

from gui.app import API_URL, TIMEOUT, demo, predict


def test_demo_interface_initialized():
    """Verify that the Gradio interface object is created properly."""
    assert isinstance(demo, gr.Blocks)


def test_predict_no_image():
    """Verify predict prompts the user when no image is provided."""
    assert predict(None) == "Please upload an image."


def test_predict_success_rgba_and_request_payload():
    """Verify predict converts RGBA, calls /predict with expected args, and returns class."""
    img = Image.new("RGBA", (32, 32), color=(255, 0, 0, 255))
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "filename": "image.jpg",
        "predicted_class": "dog",
    }
    mock_response.raise_for_status.return_value = None

    with patch("gui.app.requests.post", return_value=mock_response) as mock_post:
        result = predict(img)

    assert result == "dog"
    mock_post.assert_called_once()
    args, kwargs = mock_post.call_args
    assert args[0] == f"{API_URL}/predict"
    assert "file" in kwargs["files"]
    assert kwargs["files"]["file"][0] == "image.jpg"
    assert kwargs["files"]["file"][2] == "image/jpeg"
    assert kwargs["timeout"] == TIMEOUT


def test_predict_missing_key_returns_unknown():
    """Verify predict falls back to 'Unknown' if predicted_class is absent."""
    img = Image.new("RGB", (24, 24), color=(10, 20, 30))
    mock_response = MagicMock()
    mock_response.json.return_value = {"other_field": "value"}
    mock_response.raise_for_status.return_value = None

    with patch("gui.app.requests.post", return_value=mock_response):
        assert predict(img) == "Unknown"


def test_predict_timeout_error():
    """Verify predict handles request timeouts cleanly."""
    img = Image.new("RGB", (24, 24), color=(10, 20, 30))

    with patch(
        "gui.app.requests.post",
        side_effect=requests.Timeout("Request timed out"),
    ):
        result = predict(img)

    assert "Error: the API did not answer in time" in result


def test_predict_api_error():
    """Verify predict handles HTTP/connection errors gracefully."""
    img = Image.new("RGB", (32, 32), color=(0, 255, 0))

    with patch(
        "gui.app.requests.post",
        side_effect=requests.RequestException("Connection failed"),
    ):
        result = predict(img)

    assert "Error calling API:" in result
    assert "Connection failed" in result
