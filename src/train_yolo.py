"""Fine-tune YOLOv8s on our 4 classes in two stages.

    python src/train_yolo.py            # run both stages, or continue after a stop
    python src/train_yolo.py --trial    # short speed test on 5% of the images

Stage 1 freezes the pretrained backbone (first 10 layers) while the new head
learns our classes. Stage 2 trains the whole model. The best epoch is chosen on
the validation split; the test split is never used here.
"""
import argparse
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "yolo" / "data.yaml"
RUNS = ROOT / "runs" / "yolo"
COMMON = dict(data=str(DATA), imgsz=640, batch=8, optimizer="SGD", cos_lr=True, seed=42,
              workers=4, project=str(RUNS), exist_ok=True)
STAGES = [
    ("stage1_frozen", dict(epochs=3, freeze=10, lr0=0.01, close_mosaic=0)),
    ("stage2_full", dict(epochs=37, patience=10, lr0=0.005, close_mosaic=10)),
]


def train_stage(name, start_weights, settings):
    """Train one stage, or continue it, and return the path of its best weights."""
    folder = RUNS / name
    done, best, last = folder / "done.txt", folder / "weights" / "best.pt", folder / "weights" / "last.pt"
    if done.exists():
        print(f"{name} is already finished")
        return best
    if last.exists():
        print(f"Continuing {name}")
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(str(start_weights)).train(name=name, **COMMON, **settings)
    done.write_text("finished\n")
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    if sys.platform == "win32":   # keep Windows awake while this script runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    weights = ROOT / "models" / "yolov8s.pt"
    if args.trial:
        YOLO(str(weights)).train(name="trial", **COMMON, epochs=2, fraction=0.05, val=False, plots=False)
        return
    for name, settings in STAGES:
        weights = train_stage(name, weights, settings)
    shutil.copy(weights, ROOT / "models" / "yolov8s_bdd.pt")
    print("Saved models/yolov8s_bdd.pt")


if __name__ == "__main__":
    main()
