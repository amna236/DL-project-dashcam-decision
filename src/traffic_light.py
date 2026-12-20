"""Read the colour of a traffic light from its box, using HSV colour ranges.

    python src/traffic_light.py      # accuracy against BDD100K's colour labels

Red needs two ranges, because red lies at both ends of the hue scale.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HUES = {"red": [(0, 10), (170, 180)], "yellow": [(14, 34)], "green": [(40, 100)]}
MIN_SATURATION, MIN_VALUE = 80, 110     # a lit lamp is colourful and bright
MIN_SHARE = 0.02                        # fewer matching pixels than this means "unknown"


def light_color(crop):
    """crop: BGR image of one traffic light. Returns red, yellow, green or None."""
    if crop is None or crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    share = {}
    for name, ranges in HUES.items():
        mask = sum(cv2.inRange(hsv, np.array([lo, MIN_SATURATION, MIN_VALUE]), np.array([hi, 255, 255])) // 255
                   for lo, hi in ranges)
        share[name] = float(mask.mean())
    best = max(share, key=share.get)
    return best if share[best] >= MIN_SHARE else None


def evaluate(split="val", min_height=14):
    """Compare with the colour labels. 14 px is the smallest light the rules use (2% of 720)."""
    import pandas as pd
    raw = Path(os.environ.get("BDD_ROOT", ROOT / "data" / "raw" / "bdd100k"))
    table = pd.read_csv(ROOT / "data" / "splits" / f"{split}.csv", keep_default_na=False)
    rows = []
    for name, time in zip(table.image, table.timeofday):
        folder = next(f for f in ("train", "test", "val") if (raw / "labels" / "100k" / f / f"{name}.json").exists())
        objects = json.loads((raw / "labels" / "100k" / folder / f"{name}.json").read_text())["frames"][0]["objects"]
        boxes = [(o["box2d"], o["attributes"]["trafficLightColor"]) for o in objects
                 if o["category"] == "traffic light" and "box2d" in o
                 and o["attributes"]["trafficLightColor"] in HUES and o["box2d"]["y2"] - o["box2d"]["y1"] >= min_height]
        if not boxes:
            continue
        image = cv2.imread(str(raw / "images" / "100k" / folder / f"{name}.jpg"))
        for b, true in boxes:
            crop = image[int(b["y1"]):int(b["y2"]) + 1, int(b["x1"]):int(b["x2"]) + 1]
            rows.append({"timeofday": time, "true": true, "predicted": light_color(crop) or "unknown"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import pandas as pd
    result = evaluate()
    print(pd.crosstab(result.true, result.predicted))
    right = result.true == result.predicted
    print(f"\nAccuracy {right.mean():.3f} on {len(result)} lights")
    print(right.groupby(result.timeofday).mean().round(3).to_string())
