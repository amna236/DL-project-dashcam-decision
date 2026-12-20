"""Evaluate a YOLO detector on our split: overall, daytime and night.

    python src/eval_detector.py yolov8s.pt --split test --name coco_baseline

A COCO model numbers its classes differently from ours, so the same boxes are
also written with COCO class numbers. Both kinds of model are therefore scored
on identical images and boxes.
"""
import argparse
import os
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
YOLO_DIR = ROOT / "data" / "processed" / "yolo"
COCO_DIR = ROOT / "data" / "processed" / "yolo_coco"
CLASSES = ["person", "car", "truck", "traffic light"]
COCO_IDS = [0, 2, 7, 9]


def coco_copy(split):
    for kind in ("images", "labels"):
        (COCO_DIR / kind / split).mkdir(parents=True, exist_ok=True)
    for src in (YOLO_DIR / "labels" / split).glob("*.txt"):
        rows = [line.split(" ", 1) for line in src.read_text().splitlines()]
        text = "\n".join(f"{COCO_IDS[int(c)]} {rest}" for c, rest in rows)
        (COCO_DIR / "labels" / split / src.name).write_text(text)
        link = COCO_DIR / "images" / split / f"{src.stem}.jpg"
        if not link.exists():
            os.link(YOLO_DIR / "images" / split / f"{src.stem}.jpg", link)
    return COCO_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    model = YOLO(a.weights)
    is_coco = len(model.names) == 80
    base = coco_copy(a.split) if is_coco else YOLO_DIR
    ids = COCO_IDS if is_coco else list(range(4))
    table = pd.read_csv(ROOT / "data" / "splits" / f"{a.split}.csv", keep_default_na=False)
    rows = []
    for condition in ("all", "daytime", "night"):
        part = table if condition == "all" else table[table.timeofday == condition]
        listing = base / f"{a.split}_{condition}.txt"
        listing.write_text("\n".join((base / "images" / a.split / f"{i}.jpg").as_posix() for i in part.image))
        names = "\n".join(f"  {i}: {n}" for i, n in model.names.items())
        data = base / f"{a.split}_{condition}.yaml"
        data.write_text(f"path: {base.as_posix()}\ntrain: {listing.name}\nval: {listing.name}\nnames:\n{names}\n")
        m = model.val(data=str(data), imgsz=a.imgsz, batch=a.batch, classes=ids, workers=2, plots=False,
                      verbose=False, project=str(ROOT / "runs" / "detector_eval"), name=f"{a.name}_{condition}", exist_ok=True)
        rows.append({"condition": condition, "class": "all", "images": len(part), "precision": m.box.mp,
                     "recall": m.box.mr, "mAP50": m.box.map50, "mAP50-95": m.box.map})
        for i, c in enumerate(m.box.ap_class_index):
            p, r, ap50, ap95 = m.box.class_result(i)
            rows.append({"condition": condition, "class": CLASSES[ids.index(int(c))], "images": len(part),
                         "precision": p, "recall": r, "mAP50": ap50, "mAP50-95": ap95})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(ROOT / "reports" / f"detector_{a.name}_{a.split}.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
