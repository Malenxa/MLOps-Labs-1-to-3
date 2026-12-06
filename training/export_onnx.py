"""Select the best registered MLflow model, evaluate on test, and export to ONNX."""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import onnxruntime as ort
import torch

from training.data import DEFAULT_DATA_DIR, get_dataloaders

load_dotenv()


def _evaluate_test_accuracy(model: torch.nn.Module, data_dir: Path) -> float:
    """Evaluate the selected model once on the held-out test partition."""
    _, _, test_loader, _ = get_dataloaders(batch_size=32, data_dir=data_dir)
    correct, total = 0, 0
    model.eval()
    with torch.no_grad():
        for x, y in test_loader:
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)


def select_and_export_model(
    registered_model_name: str = "workspace.default.oxford_iiit_pet_classifier",
    output_dir: Path = Path("model_artifacts"),
    onnx_filename: str = "model.onnx",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Path:
    """Query MLflow Registry, pick best version, test once, export ONNX, and set champion alias."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    client = MlflowClient()
    output_dir.mkdir(parents=True, exist_ok=True)

    versions = client.search_model_versions(f"name='{registered_model_name}'")
    if not versions:
        raise RuntimeError(
            f"No registered versions found for '{registered_model_name}'"
        )

    best_version = None
    best_val_acc = -1.0
    for version in versions:
        run_data = client.get_run(version.run_id).data
        val_acc = float(run_data.metrics.get("best_val_acc", 0.0))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_version = version

    model_uri = f"models:/{registered_model_name}/{best_version.version}"
    model = mlflow.pytorch.load_model(model_uri)
    model.to("cpu")
    model.eval()

    test_acc = _evaluate_test_accuracy(model, data_dir)
    client.log_metric(best_version.run_id, "test_accuracy", test_acc)

    dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32, device="cpu")
    onnx_path = output_dir / onnx_filename
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=18,
        external_data=False,
    )

    # Verify ONNX output matches PyTorch output
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    ort_out = session.run(None, {input_name: dummy_input.numpy()})[0]
    np.testing.assert_allclose(torch_out, ort_out, rtol=1e-3, atol=1e-5)

    # Download class_names.json artifact from the winning run
    downloaded_labels = mlflow.artifacts.download_artifacts(
        run_id=best_version.run_id,
        artifact_path="class_names.json",
    )
    labels_data = json.loads(Path(downloaded_labels).read_text(encoding="utf-8"))
    (output_dir / "class_names.json").write_text(
        json.dumps(labels_data, indent=2),
        encoding="utf-8",
    )

    client.set_registered_model_alias(
        registered_model_name, "champion", best_version.version
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "registered_model": registered_model_name,
                "version": str(best_version.version),
                "run_id": best_version.run_id,
                "metrics": {
                    "best_val_acc": best_val_acc,
                    "test_accuracy": test_acc,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return onnx_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--registered-model-name", default="workspace.default.oxford_iiit_pet_classifier")
    parser.add_argument("--output-dir", type=Path, default=Path("model_artifacts"))
    parser.add_argument("--onnx-filename", default="model.onnx")
    args = parser.parse_args()

    out = select_and_export_model(
        registered_model_name=args.registered_model_name,
        output_dir=args.output_dir,
        onnx_filename=args.onnx_filename,
    )
    print(f"Selected champion model and exported ONNX to: {out}")
