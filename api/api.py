"""
REST API of the image classifier built with FastAPI.

Endpoints:
    GET  /           home page with a link (/docs) to the interactive documentation
    GET  /health     health check (Docker HEALTHCHECK, CI smoke test, Render)
    POST /predict    predict the class of an uploaded image (JSON)
    POST /resize     resize an uploaded image (returns JPEG)
    POST /grayscale  convert an uploaded image to grayscale (returns JPEG)
    POST /rotate     rotate an uploaded image (returns JPEG)
"""

import io
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from mylib.image_classifier import (
    grayscale_image,
    image_to_jpeg_bytes,
    predict_image,
    resize_image,
    rotate_image,
)

app = FastAPI(
    title="Image Classifier API using FastAPI",
    description="API to classify and preprocess images using mylib.image_classifier",
    version="0.1.0",
)

# The templates folder is located relative to this file so the API works
# regardless of the working directory (locally, in Docker, or in tests)
TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=TEMPLATES_DIR)


def _read_upload_image(file: UploadFile) -> Image.Image:
    """Read an uploaded binary file and decode it into a PIL Image."""
    contents = file.file.read()
    try:
        with Image.open(io.BytesIO(contents)) as img:
            return img.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc


def _image_response(image: Image.Image) -> Response:
    """Serialize a PIL Image as a JPEG HTTP response."""
    return Response(content=image_to_jpeg_bytes(image), media_type="image/jpeg")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Home page with a link to the interactive documentation (/docs)."""
    return templates.TemplateResponse(request, "home.html")


@app.get("/health")
def health():
    """Health check: answers while the API is running."""
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    """Predict the class of the uploaded image."""
    image = _read_upload_image(file)
    predicted_class = predict_image(image)
    return {"filename": file.filename, "predicted_class": predicted_class}


@app.post("/resize")
def resize(
    file: UploadFile = File(...),
    width: int = Form(...),
    height: int = Form(...),
):
    """Resize the uploaded image to the requested width and height."""
    image = _read_upload_image(file)
    try:
        processed = resize_image(image, width, height)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _image_response(processed)


@app.post("/grayscale")
def grayscale(file: UploadFile = File(...)):
    """Convert the uploaded image to grayscale."""
    image = _read_upload_image(file)
    processed = grayscale_image(image)
    return _image_response(processed)


@app.post("/rotate")
def rotate(
    file: UploadFile = File(...),
    angle: float = Form(...),
):
    """Rotate the uploaded image counter-clockwise by angle degrees."""
    image = _read_upload_image(file)
    processed = rotate_image(image, angle)
    return _image_response(processed)


# Entry point (for direct execution only: python -m api.api)
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)
