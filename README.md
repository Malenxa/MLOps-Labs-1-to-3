[![CICD](https://github.com/Malenxa/MLOps-Labs-1-to-3/actions/workflows/CICD.yml/badge.svg)](https://github.com/Malenxa/MLOps-Labs-1-to-3/actions/workflows/CICD.yml)

# MLOps-Labs-1-to-3

MLOps project built across Labs 1 to 3 to classify and preprocess images.
In **Lab 1**, the focus is on structuring the codebase, testing, linting, and automating a Continuous Integration (CI) pipeline with GitHub Actions:

* **Logic (`mylib/image_classifier.py`)**: reusable library with random class prediction (`cat`, `dog`, `bird`, `car`, `tree`) and image preprocessing (`resize`, `grayscale`, `rotate`).
* **CLI (`cli/cli.py`)**: command-line interface built with `click`.
* **REST API (`api/api.py`)**: microservice built with `FastAPI` and a home page template (`templates/home.html`).
* **Tests (`tests/`)**: unit and integration tests using `pytest`, `CliRunner`, and `TestClient` with ≥ 90% coverage.
* **GUI (`gui/app.py`)**: Gradio frontend calling `/predict` on the FastAPI backend.
* **Docker & Modal (`Dockerfile`, `modal_app.py`, `gui_app.py`)**: containerized API and serverless deployment on Modal.
* **CI/CD (`CICD.yml`)**: automated format checking (`black`), linting (`pylint`), testing (`pytest`), Docker build/smoke-test/push, and deployment on every push to `main`.

## Project structure

```text
├── mylib/image_classifier.py  # business logic (shared by the CLI and the API)
├── cli/cli.py                 # command-line interface (click)
├── api/api.py                 # REST API (FastAPI)
├── templates/home.html        # home page of the API
├── tests/
│   ├── test_logic.py          # unit tests of the logic
│   ├── test_cli.py            # integration tests of the CLI (CliRunner)
│   └── test_api.py            # integration tests of the API (TestClient)
├── Makefile                   # common tasks
├── pyproject.toml / uv.lock   # dependencies (runtime and dev group)
└── .github/workflows/CI.yml   # CI pipeline
```

## Run it locally

Requirements: [uv](https://docs.astral.sh/uv/) (installed by `make install` if missing).

```bash
make install          # installs all dependencies (runtime + dev) from uv.lock
make test             # runs tests with coverage (fails below 90%)
make format           # formats the code with black
make format-check     # verifies formatting without modifying files
make lint             # runs pylint
make all              # install + format-check + lint + test (same as CI)
```

### CLI examples

```bash
uv run python -m cli.cli --help
uv run python -m cli.cli predict path/to/image.jpg
uv run python -m cli.cli resize path/to/image.jpg 128 128 -o resized.jpg
uv run python -m cli.cli grayscale path/to/image.jpg -o gray.jpg
uv run python -m cli.cli rotate path/to/image.jpg 90 -o rotated.jpg
```

### API endpoints

Start the server locally with `make run-api` and open `http://localhost:8000/docs`.

| Method | Path | Input | Response |
|---|---|---|---|
| `GET` | `/` | – | Home page with a link to `/docs` |
| `GET` | `/health` | – | `{"status": "ok"}` |
| `POST` | `/predict` | `file` (`UploadFile`) | JSON `{"filename": ..., "predicted_class": ...}` |
| `POST` | `/resize` | `file` (`UploadFile`), `width`, `height` (`Form`) | Resized JPEG image (`400` if dimensions ≤ 0) |
| `POST` | `/grayscale` | `file` (`UploadFile`) | Grayscale JPEG image |
| `POST` | `/rotate` | `file` (`UploadFile`), `angle` (`Form`) | Rotated JPEG image |
