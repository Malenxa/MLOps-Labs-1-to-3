import argparse
import os
from pathlib import Path
import tempfile

from dotenv import load_dotenv
import mlflow
from mlflow.models import infer_signature
import optuna
import torch
from torch import nn

from training.data import DEFAULT_DATA_DIR, get_dataloaders
from training.model import build_model, set_seed

load_dotenv()


def _eval_epoch(loader, model, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += criterion(out, y).item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


def train_model(
    model_name: str = "mobilenet_v2",
    lr: float = 1e-3,
    batch_size: int = 32,
    epochs: int = 2,
    seed: int = 42,
    data_dir: Path = DEFAULT_DATA_DIR,
    experiment_name: str = "/Users/chacon.145983@e.unavarra.es/oxford-iiit-pet",
    registered_model_name: str = "workspace.default.oxford_iiit_pet_classifier",
    register: bool = True,
    nested: bool = False,
    run_name: str | None = None,
    trial: optuna.Trial | None = None,
):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(experiment_name)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _, classes = get_dataloaders(
        batch_size=batch_size, data_dir=data_dir, seed=seed
    )
    model = build_model(model_name=model_name, num_classes=len(classes), seed=seed).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    best_val_acc = 0.0
    name = run_name or f"{model_name}_lr={lr}_bs={batch_size}_seed={seed}"

    with mlflow.start_run(run_name=name, nested=nested) as run:
        mlflow.log_params(
            {
                "model": model_name,
                "dataset": "oxford-iiit-pet",
                "lr": lr,
                "batch_size": batch_size,
                "epochs": epochs,
                "seed": seed,
            }
        )
        mlflow.log_dict({"classes": classes}, "class_names.json")

        for epoch in range(1, epochs + 1):
            model.train()
            loss_sum, correct, total = 0.0, 0, 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * y.size(0)
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)

            train_acc = correct / max(total, 1)
            val_loss, val_acc = _eval_epoch(val_loader, model, criterion, device)
            best_val_acc = max(best_val_acc, val_acc)

            mlflow.log_metrics(
                {
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "best_val_acc": best_val_acc,
                },
                step=epoch,
            )
            print(f"Epoch {epoch}/{epochs} | train_acc={train_acc:.4f} | val_acc={val_acc:.4f}")

            if trial is not None:
                trial.report(val_acc, step=epoch)
                if trial.should_prune():
                    mlflow.set_tag("pruned", "true")
                    raise optuna.TrialPruned()

        model_uri = None
        if register:
            sample_x, _ = next(iter(val_loader))
            sample_np = sample_x[:1].numpy()
            model.eval()
            with torch.no_grad():
                sample_out = model(sample_x[:1].to(device)).cpu().numpy()

            info = mlflow.pytorch.log_model(
                model,
                artifact_path="model",
                registered_model_name=registered_model_name,
                serialization_format="pickle",
                signature=infer_signature(sample_np, sample_out),
            )
            model_uri = info.model_uri

            with tempfile.TemporaryDirectory() as tmp_dir:
                weights_file = Path(tmp_dir) / "weights.pt"
                torch.save(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    weights_file,
                )
                mlflow.log_artifact(str(weights_file), artifact_path="weights")

        return {"run_id": run.info.run_id, "model_uri": model_uri, "best_val_acc": best_val_acc}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="mobilenet_v2")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args()
    train_model(
        model_name=args.model_name,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
        register=not args.no_register,
    )