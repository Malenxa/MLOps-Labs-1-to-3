"""Gradio frontend for the image classifier.

Calls the FastAPI backend's /predict endpoint over HTTP (no direct import of mylib).
"""

import io
import os

import gradio as gr
from PIL import Image
import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

TIMEOUT = float(os.environ.get("API_TIMEOUT", "60"))


def predict(image: Image.Image | None) -> str:
    """Send an image to the FastAPI /predict endpoint and return the class label."""
    if image is None:
        return "Please upload an image."

    rgb_image = image.convert("RGB") if image.mode not in ("RGB", "L") else image
    img_bytes = io.BytesIO()
    rgb_image.save(img_bytes, format="JPEG")
    img_bytes.seek(0)

    try:
        response = requests.post(
            f"{API_URL}/predict",
            files={"file": ("image.jpg", img_bytes, "image/jpeg")},
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        return response.json().get("predicted_class", "Unknown")
    except requests.exceptions.Timeout:
        return "Error: the API did not answer in time"
    except requests.RequestException as exc:
        return f"Error calling API: {exc}"


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Input Image"),
    outputs=gr.Textbox(label="Predicted Class"),
    title="Image Classifier",
    description="Upload an image to predict its class.",
    # flagging_mode="never",
    # allow_flagging="never"
)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
