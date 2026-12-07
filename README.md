[![CICD](https://github.com/Malenxa/MLOps-Labs-1-to-3/actions/workflows/CICD.yml/badge.svg)](https://github.com/Malenxa/MLOps-Labs-1-to-3/actions/workflows/CICD.yml)

# MLOps-Labs-1-to-3

End-to-end MLOps image classification project built across **Labs 1 to 3** for the **Oxford-IIIT Pet** dataset:

* **Logic (`mylib/image_classifier.py`)**: reusable inference and preprocessing library powered by **ONNX Runtime** (`CPUExecutionProvider`) and `Pillow` (`resize`, `grayscale`, `rotate`).
* **Training & Experiment Tracking (`training/`)**: transfer learning with `MobileNetV2`, hyperparameter tuning with **Optuna** (`TPESampler` + `MedianPruner`), experiment tracking and Model Registry with **MLflow** (Databricks / local), and ONNX export (`opset_version=18`).
* **CLI (`cli/cli.py`)**: command-line interface built with `click`.
* **REST API (`api/api.py`)**: microservice built with `FastAPI` loading the ONNX model once at startup via `lifespan` and serving `templates/home.html`.
* **GUI (`gui/app.py`)**: **Gradio** frontend calling `POST /predict` on the FastAPI backend.
* **Tests (`tests/`)**: unit and integration tests (`pytest`, `CliRunner`, `TestClient`) with ≥ 90% coverage.
* **CI/CD (`.github/workflows/CICD.yml`)**: automated `black --check`, `pylint`, `pytest`, Docker build + `/health` smoke test + Docker Hub push, and serverless deployment to **Modal**.

## Project structure

```text
├── mylib/image_classifier.py  # ONNX inference & image preprocessing (shared by CLI and API)
├── cli/cli.py                 # command-line interface (click)
├── api/api.py                 # REST API (FastAPI + lifespan ONNX loading)
├── gui/
│   ├── app.py                 # Gradio frontend
│   └── requirements.txt       # frontend-only dependencies
├── training/
│   ├── data.py                # Oxford-IIIT Pet dataset & reproducible splits
│   ├── model.py               # MobileNetV2 with embedded ImageNet normalization
│   ├── train.py               # training loop + MLflow logging & registration
│   ├── tune.py                # Optuna hyperparameter search with nested MLflow runs
│   └── export_onnx.py         # champion selection, test evaluation & ONNX export
├── model_artifacts/           # exported model.onnx, class_names.json & metadata.json
├── templates/home.html        # API home page
├── tests/                     # unit & integration tests (logic, CLI, API, GUI)
├── Dockerfile                 # multi-stage build for the API
├── modal_app.py / gui_app.py  # Modal deployment definitions
├── Makefile                   # common tasks
├── pyproject.toml / uv.lock   # runtime, dev, and train dependency groups
└── .github/workflows/CICD.yml # CI/CD pipeline
```

## Run locally

Requirements: [uv](https://docs.astral.sh/uv/) (installed by `make install` if missing).

```bash
make install          # installs runtime + dev dependencies from uv.lock
make test             # runs tests with coverage (fails below 90%)
make format           # formats the code with black
make format-check     # verifies formatting without modifying files
make lint             # runs pylint
make all              # install + format-check + lint + test (same as CI)
```

### CLI examples

```bash
uv run python -m cli.cli --help
uv run python -m cli.cli predict tests/images/sample.jpg
uv run python -m cli.cli resize tests/images/sample.jpg 128 128 -o resized.jpg
uv run python -m cli.cli grayscale tests/images/sample.jpg -o gray.jpg
uv run python -m cli.cli rotate tests/images/sample.jpg 90 -o rotated.jpg
```

### API & GUI

```bash
make run-api          # starts FastAPI at http://localhost:8000/docs
make run-gui          # starts Gradio at http://localhost:7860 (in another terminal)
```

| Method | Path | Input | Response |
|---|---|---|---|
| `GET` | `/` | – | Home page with a link to `/docs` |
| `GET` | `/health` | – | `{"status": "ok", "model": ...}` |
| `POST` | `/predict` | `file` (`UploadFile`) | JSON `{"filename": ..., "predicted_class": ...}` |
| `POST` | `/resize` | `file` (`UploadFile`), `width`, `height` (`Form`) | Resized JPEG image (`400` if dimensions ≤ 0) |
| `POST` | `/grayscale` | `file` (`UploadFile`) | Grayscale JPEG image |
| `POST` | `/rotate` | `file` (`UploadFile`), `angle` (`Form`) | Rotated JPEG image |

## Training & ONNX export (Lab 3)

Training dependencies (`torch`, `torchvision`, `mlflow`, `optuna`, `onnx`, `onnxscript`) live in the `train` dependency group so they are excluded from CI and the production Docker image:

```bash
uv sync --group train --inexact
uv run --env-file .env python -m training.tune --n-trials 4 --epochs 2 --final-epochs 3
uv run --env-file .env python -m training.export_onnx
```
