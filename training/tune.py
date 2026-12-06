import argparse
import os
from pathlib import Path
import tempfile

from dotenv import load_dotenv
import mlflow
import optuna

from training.data import DEFAULT_DATA_DIR
from training.train import train_model

load_dotenv()


def run_tuning(
    n_trials: int = 5,
    epochs: int = 2,
    final_epochs: int = 3,
    model_name: str = "mobilenet_v2",
    seed: int = 42,
    data_dir: Path = DEFAULT_DATA_DIR,
    experiment_name: str = "/Users/chacon.145983@e.unavarra.es/oxford-iiit-pet",
):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(experiment_name)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1),
    )

    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [8, 16, 32, 64])
        res = train_model(
            model_name=model_name,
            lr=lr,
            batch_size=batch_size,
            epochs=epochs,
            seed=seed,
            data_dir=data_dir,
            experiment_name=experiment_name,
            register=False,
            nested=True,
            run_name=f"trial_{trial.number}_{model_name}_lr={lr:.2e}_bs={batch_size}",
            trial=trial,
        )
        return float(res["best_val_acc"])

    with mlflow.start_run(run_name="optuna_search"):
        mlflow.log_params({"n_trials": n_trials, "epochs": epochs, "final_epochs": final_epochs, "seed": seed})
        study.optimize(objective, n_trials=n_trials)

        best_lr = float(study.best_params["lr"])
        best_bs = int(study.best_params["batch_size"])
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_acc", float(study.best_value))

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "trials.csv"
            study.trials_dataframe().to_csv(csv_path, index=False)
            mlflow.log_artifact(str(csv_path), artifact_path="optuna")

        best_res = train_model(
            model_name=model_name,
            lr=best_lr,
            batch_size=best_bs,
            epochs=final_epochs,
            seed=seed,
            data_dir=data_dir,
            experiment_name=experiment_name,
            register=True,
            nested=True,
            run_name=f"best_{model_name}_lr={best_lr:.2e}_bs={best_bs}",
        )

    print(f"Best params: {study.best_params} | best_val_acc={study.best_value:.4f} | run_id={best_res['run_id']}")
    return study, best_res["run_id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--final-epochs", type=int, default=3)
    parser.add_argument("--model-name", default="mobilenet_v2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_tuning(args.n_trials, args.epochs, args.final_epochs, args.model_name, args.seed)