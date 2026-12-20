"""Shared helpers: seeding, crop loading, metrics and plots."""
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
CROPS = ROOT / "data" / "processed" / "crops"
FIGURES = ROOT / "reports" / "figures"
CLASSES = ["person", "car", "truck", "traffic light"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_crops(split):
    """Return images (N, 128, 128, 3) uint8, labels (N,) and the crop table.

    The crops are packed into one .npy file the first time and then read from
    disk on demand, so the whole set never has to fit in memory.
    """
    table = pd.read_csv(SPLITS / f"crops_{split}.csv", keep_default_na=False)
    packed = CROPS.parent / f"crops_{split}.npy"
    if not packed.exists():
        part = packed.with_suffix(".part")
        x = np.lib.format.open_memmap(part, "w+", np.uint8, (len(table), 128, 128, 3))
        for i, file in enumerate(table.file):
            with Image.open(CROPS / file) as im:
                x[i] = np.asarray(im)
        x.flush()
        del x
        part.rename(packed)
    x = np.load(packed, mmap_mode="r")
    assert len(x) == len(table), f"{packed} is out of date, delete it and rerun"
    y = table["class"].map(CLASSES.index).to_numpy(dtype=np.int64, copy=True)
    return x, y, table


def scores(y_true, y_pred):
    """Accuracy plus macro precision, recall and F1 (every class counts equally)."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"Accuracy": accuracy_score(y_true, y_pred), "Precision": p, "Recall": r, "F1-score": f}


def plot_confusion(y_true, y_pred, title, file=None, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4.5))
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    if file:
        ax.figure.savefig(FIGURES / file, dpi=150, bbox_inches="tight")
    return ax
