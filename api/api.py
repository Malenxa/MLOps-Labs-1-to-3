"""
REST API of the image classifier built with FastAPI and ONNX Runtime.

Endpoints:
    GET  /           home page with a link to the interactive documentation
    GET  /health     health check with loaded model metadata
    POST /predict    predict the class of an uploaded image (JSON)
    POST /resize     resize an uploaded image (returns JPEG)
    POST /grayscale  convert an uploaded image to grayscale (returns JPEG)
    POST /rotate     rotate an uploaded image (returns JPEG)
"""

from contextlib import asynccontextmanager
import io
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from mylib.image_classifier import (
    ONNXImageClassifier,
    grayscale_image,
    image_to_jpeg_bytes,
    resize_image,
    rotate_image,
)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Load the ONNX classifier once at startup and reuse it across requests."""
    fastapi_app.state.classifier = ONNXImageClassifier()
    yield


app = FastAPI(
    title="Image Classifier API using FastAPI",
    description="API to classify and preprocess images using ONNX Runtime",
    version="0.2.0",
    lifespan=lifespan,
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
def health(request: Request):
    """Health check: answers while the API is running and reports model info."""
    classifier: ONNXImageClassifier = request.app.state.classifier
    return {
        "status": "ok",
        "model": classifier.metadata,
    }


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    """Predict the class of the uploaded image using the preloaded ONNX model."""
    image = await run_in_threadpool(_read_upload_image, file)
    classifier: ONNXImageClassifier = request.app.state.classifier
    predicted_class = await run_in_threadpool(classifier.predict, image)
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
    """Rotate the uploaded image clockwise by angle degrees."""
    image = _read_upload_image(file)
    processed = rotate_image(image, angle)
    return _image_response(processed)


# Entry point (for direct execution only: python -m api.api)
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)
