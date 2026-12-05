"""Modal deployment for the FastAPI backend using the Docker Hub image."""

import os
import sys

import modal

DOCKER_IMAGE = os.environ.get("DOCKER_IMAGE", "malcha2/mlops-lab2-api:latest")

image = modal.Image.from_registry(DOCKER_IMAGE)
app = modal.App("mlops-lab2-api")


@app.function(image=image, scaledown_window=120)
@modal.asgi_app()
def serve():
    """Returns the FastAPI app included in the image; Modal serves it at a public URL."""
    sys.path.insert(0, "/app")
    # pylint: disable=import-outside-toplevel
    from api.api import app as fastapi_app

    return fastapi_app