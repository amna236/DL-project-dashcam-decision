"""Week 3 experiments. Each run is saved, so an interrupted session can continue.

    python src/week3.py tune ablation

Everything here uses training and validation data only. The test set is used in
notebooks/02_proposed_model.ipynb, after all choices are fixed.
"""
import json
import sys

import pandas as pd
import torch

from augment import augment
from model import SimpleCNN
from proposed_model import ProposedModel
from train import fit, predict
from utils import ROOT, load_crops, scores, set_seed

OUT = ROOT / "runs" / "week3"
MAX_EPOCHS, PATIENCE = 15, 3
N_TRIALS, TUNE_EPOCHS = 8, 6
SEEDS = (1, 2, 3)
_data = {}


def data():
    if not _data:
        for s in ("train", "val"):
            _data[s] = load_crops(s)
    return _data["train"][:2] + _data["val"][:2]


def run(name, seed, arch="proposed", pretrained=True, augmentation=True, dropout=0.3, lr=3e-4,
        batch_size=64, optimizer="AdamW", epochs=MAX_EPOCHS):
    """Train one configuration, or load it if it has already been trained."""
    folder = OUT / name
    result = folder / "result.json"
    if result.exists():
        return json.loads(result.read_text())
    print(f"\n=== {name}", flush=True)
    x_train, y_train, x_val, y_val = data()
    set_seed(seed)
    if arch == "baseline":
        # Week 2 baseline, with exactly its Week 2 settings
        model, extra = SimpleCNN(dropout=0.3), {}
        lr, batch_size, optimizer, dropout, pretrained, augmentation = 1e-3, 64, "Adam", 0.3, False, False
    else:
        model = ProposedModel(dropout=dropout, pretrained=pretrained)
        extra = {"optimizer": optimizer, "weight_decay": 0.01 if optimizer == "AdamW" else 0.0,
                 "cosine": True, "amp": True, "augment": augment if augmentation else None}
    model, history, seconds = fit(model, x_train, y_train, x_val, y_val, folder / "tb", epochs=epochs, lr=lr,
                                  batch_size=batch_size, patience=PATIENCE, seed=seed, **extra)
    val = scores(y_val, predict(model, x_val).argmax(1).numpy())
    kept = min(history, key=lambda h: h["val_loss"])
    torch.save(model.state_dict(), folder / "model.pt")
    info = {"name": name, "seed": seed, "arch": arch, "pretrained": pretrained, "augmentation": augmentation,
            "dropout": dropout, "lr": lr, "batch_size": batch_size, "optimizer": optimizer,
            "epochs_run": len(history), "kept_epoch": kept["epoch"], "val_loss": kept["val_loss"],
            "val": val, "seconds": seconds, "history": history,
            "params": sum(p.numel() for p in model.parameters())}
    result.write_text(json.dumps(info, indent=1))
    print(f"{name}: val macro F1 {val['F1-score']:.4f}, {seconds / 60:.1f} min", flush=True)
    return info


def tune():
    """Optuna search on the full model. The winner has the best validation macro F1."""
    import optuna
    OUT.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42),
                                study_name="week3", storage=f"sqlite:///{(OUT / 'optuna.db').as_posix()}", load_if_exists=True)

    def objective(trial):
        params = {"lr": trial.suggest_float("lr", 5e-5, 2e-3, log=True),
                  "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
                  "optimizer": trial.suggest_categorical("optimizer", ["Adam", "AdamW"]),
                  "dropout": trial.suggest_float("dropout", 0.2, 0.5, step=0.1)}
        return run(f"tune_{trial.number + 1}", 42, epochs=TUNE_EPOCHS, **params)["val"]["F1-score"]

    done = len([t for t in study.trials if t.state.name == "COMPLETE"])
    if done < N_TRIALS:
        study.optimize(objective, n_trials=N_TRIALS - done)
    (OUT / "best_params.json").write_text(json.dumps(study.best_params, indent=1))
    print("best", study.best_params, study.best_value, flush=True)


def best_params():
    return json.loads((OUT / "best_params.json").read_text())


# Each row changes one thing compared with the row above it.
ABLATION = {
    "A. Baseline CNN": dict(arch="baseline"),
    "B. EfficientNet-B0 from scratch": dict(pretrained=False, augmentation=False, dropout=0.0),
    "C. + Transfer learning": dict(augmentation=False, dropout=0.0),
    "D. + Augmentation": dict(dropout=0.0),
    "E. Full model (+ Dropout)": dict(),
}


def ablation(seeds=SEEDS):
    rows = []
    for label, change in ABLATION.items():
        for seed in seeds:
            cfg = {**best_params(), **change}
            rows.append({"Configuration": label, **run(f"ablation_{label[0]}_seed{seed}", seed, **cfg)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if sys.platform == "win32":   # keep Windows awake while this script runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    for step in sys.argv[1:]:
        {"tune": tune, "ablation": ablation}[step]()
