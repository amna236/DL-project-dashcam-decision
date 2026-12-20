"""Week 2 data preparation for BDD100K.

Steps (run in order, or all at once):
    python src/prepare_data.py index   # read every label, hash every image
    python src/prepare_data.py split   # stratified 70/15/15 split, seed 42
    python src/prepare_data.py crops   # object crops for the classifiers
    python src/prepare_data.py yolo    # YOLO-format labels for the detector

Split rule (Week 2 brief, Section 5): BDD100K has official train and test
folders, so test comes from official test and validation is created from
official train. The split is made on whole images BEFORE cropping, so objects
from one photo can never appear in two sets.
"""
import hashlib
import json
import os
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("BDD_ROOT", ROOT / "data" / "raw" / "bdd100k"))
IMAGES, LABELS = RAW / "images" / "100k", RAW / "labels" / "100k"
SPLITS = ROOT / "data" / "splits"
PROCESSED = ROOT / "data" / "processed"

CLASSES = ["person", "car", "truck", "traffic light"]
# "rider" (a person on a bike) counts as a person, as in COCO.
CLASS_OF = {"person": "person", "rider": "person", "car": "car",
            "truck": "truck", "traffic light": "traffic light"}
SIZES = {"train": 8400, "val": 1800, "test": 1800}   # 70 / 15 / 15
MIN_SIDE = 16        # crops smaller than this (pixels) are unreadable
MAX_PER_CLASS = 2    # crops per class per image, same rule in every set
CROP_SIZE = 128
WIDTH, HEIGHT = 1280, 720


def _read_one(args):
    folder, name = args
    data = json.loads((LABELS / folder / f"{name}.json").read_text(encoding="utf-8"))
    attrs = data.get("attributes") or {}
    image = IMAGES / folder / f"{name}.jpg"
    row = {"image": name, "folder": folder,
           "timeofday": attrs.get("timeofday", "undefined"),
           "weather": attrs.get("weather", "undefined"),
           "scene": attrs.get("scene", "undefined"),
           "md5": hashlib.md5(image.read_bytes()).hexdigest() if image.exists() else ""}
    boxes = []
    for frame in data.get("frames", []):
        for obj in frame.get("objects", []):
            box, cls = obj.get("box2d"), CLASS_OF.get(obj["category"])
            if not box or cls is None:
                continue
            x1, x2 = np.clip([box["x1"], box["x2"]], 0, WIDTH)
            y1, y2 = np.clip([box["y1"], box["y2"]], 0, HEIGHT)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            colour = (obj.get("attributes") or {}).get("trafficLightColor", "")
            boxes.append((name, folder, cls, round(float(x1), 2), round(float(y1), 2),
                          round(float(x2), 2), round(float(y2), 2),
                          colour if cls == "traffic light" else ""))
    for cls in CLASSES:
        row[f"n_{cls}"] = sum(b[2] == cls for b in boxes)
    return row, boxes


def build_index():
    jobs = [(f, p.stem) for f in ("train", "test") for p in sorted((LABELS / f).glob("*.json"))]
    rows, boxes = [], []
    with ThreadPoolExecutor(16) as pool:
        for i, (row, b) in enumerate(pool.map(_read_one, jobs, chunksize=64), 1):
            rows.append(row)
            boxes.extend(b)
            if i % 10000 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PROCESSED / "image_index.csv.gz", index=False)
    cols = ["image", "folder", "class", "x1", "y1", "x2", "y2", "light_colour"]
    pd.DataFrame(boxes, columns=cols).to_csv(PROCESSED / "box_index.csv.gz", index=False)
    print(f"indexed {len(rows)} images, {len(boxes)} boxes")


def make_split():
    df = pd.read_csv(PROCESSED / "image_index.csv.gz", keep_default_na=False)
    missing = int((df.md5 == "").sum())
    df = df[df.md5 != ""]
    # Every copy after the first is dropped. Test is listed first so that a
    # photo found in both folders is removed from train, not from test.
    df = df.sort_values(["folder", "image"])
    duplicates = int(df.duplicated("md5").sum())
    df = df.drop_duplicates("md5")
    print(f"missing images: {missing}, duplicate images removed: {duplicates}")

    # Stratify on time of day and on which of the less common classes appear.
    has = lambda c: (df[f"n_{c}"] > 0).astype(int).astype(str)
    df["stratum"] = (df.timeofday + "|p" + has("person") + "|t" + has("truck")
                     + "|l" + has("traffic light"))
    rare = df.groupby(["folder", "stratum"]).image.transform("size") < 50
    df.loc[rare, "stratum"] = "rare"

    pool, test_pool = df[df.folder == "train"], df[df.folder == "test"]
    trainval, _ = train_test_split(pool, train_size=SIZES["train"] + SIZES["val"],
                                   stratify=pool.stratum, random_state=SEED)
    counts = trainval.stratum.value_counts()
    key = trainval.stratum.where(trainval.stratum.map(counts) >= 10, "rare")
    train, val = train_test_split(trainval, test_size=SIZES["val"], stratify=key,
                                  random_state=SEED)
    test, _ = train_test_split(test_pool, train_size=SIZES["test"],
                               stratify=test_pool.stratum, random_state=SEED)

    SPLITS.mkdir(parents=True, exist_ok=True)
    sets = {"train": train, "val": val, "test": test}
    for name, part in sets.items():
        part.sort_values("image").drop(columns="stratum").to_csv(SPLITS / f"{name}.csv", index=False)

    names = {k: set(v.image) for k, v in sets.items()}
    hashes = {k: set(v.md5) for k, v in sets.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not names[a] & names[b] and not hashes[a] & hashes[b], f"leakage {a}/{b}"
    assert {k: len(v) for k, v in sets.items()} == SIZES
    print("no image appears in more than one set")


def load_split(name):
    return pd.read_csv(SPLITS / f"{name}.csv", keep_default_na=False)


def _letterbox(crop):
    """Resize to a square without distorting the object."""
    scale = CROP_SIZE / max(crop.size)
    w, h = (max(1, round(s * scale)) for s in crop.size)
    canvas = Image.new("RGB", (CROP_SIZE, CROP_SIZE), (114, 114, 114))
    canvas.paste(crop.resize((w, h), Image.BILINEAR), ((CROP_SIZE - w) // 2, (CROP_SIZE - h) // 2))
    return canvas


def make_crops():
    boxes = pd.read_csv(PROCESSED / "box_index.csv.gz", keep_default_na=False)
    out = PROCESSED / "crops"
    if out.exists():
        shutil.rmtree(out)
    for name in SIZES:
        images = load_split(name)
        b = boxes[boxes.image.isin(set(images.image))].copy()
        b["short_side"] = np.minimum(b.x2 - b.x1, b.y2 - b.y1)
        b = b[b.short_side >= MIN_SIDE].sample(frac=1, random_state=SEED)
        b = b[b.groupby(["image", "class"]).cumcount() < MAX_PER_CLASS].sort_values(["image", "class", "x1", "y1"])
        b["file"] = [f"{name}/{img}_{i}.jpg" for i, img in zip(b.groupby("image").cumcount(), b.image)]
        b = b.merge(images[["image", "timeofday", "weather"]], on="image")
        (out / name).mkdir(parents=True)

        def cut(group):
            first = group[0]
            with Image.open(IMAGES / first.folder / f"{first.image}.jpg") as im:
                im = im.convert("RGB")
                for r in group:
                    box = (int(r.x1), int(r.y1), int(np.ceil(r.x2)), int(np.ceil(r.y2)))
                    _letterbox(im.crop(box)).save(out / r.file, quality=92)

        groups = [list(g.itertuples(index=False)) for _, g in b.groupby("image")]
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(cut, groups))
        b.to_csv(SPLITS / f"crops_{name}.csv", index=False)
        share = (b["class"].value_counts(normalize=True) * 100).round(1)
        print(name, len(b), b["class"].value_counts().to_dict(), "%", share.to_dict(), flush=True)


def make_yolo():
    boxes = pd.read_csv(PROCESSED / "box_index.csv.gz", keep_default_na=False)
    groups = dict(list(boxes.groupby("image")))
    out = PROCESSED / "yolo"
    for name in SIZES:
        (out / "images" / name).mkdir(parents=True, exist_ok=True)
        (out / "labels" / name).mkdir(parents=True, exist_ok=True)
        n = 0
        for r in load_split(name).itertuples():
            link = out / "images" / name / f"{r.image}.jpg"
            if not link.exists():
                os.link(IMAGES / r.folder / f"{r.image}.jpg", link)   # no extra disk space
            lines = []
            for b in groups.get(r.image, pd.DataFrame()).itertuples(index=False):
                cx, cy = (b.x1 + b.x2) / 2 / WIDTH, (b.y1 + b.y2) / 2 / HEIGHT
                w, h = (b.x2 - b.x1) / WIDTH, (b.y2 - b.y1) / HEIGHT
                lines.append(f"{CLASSES.index(b[2])} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            (out / "labels" / name / f"{r.image}.txt").write_text("\n".join(lines))
            n += len(lines)
        print(name, "yolo boxes", n, flush=True)
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")


STEPS = {"index": build_index, "split": make_split, "crops": make_crops, "yolo": make_yolo}

if __name__ == "__main__":
    random.seed(SEED)
    np.random.seed(SEED)
    for step in sys.argv[1:] or list(STEPS):
        print(f"== {step}", flush=True)
        STEPS[step]()
