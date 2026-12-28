"""Small CNN that reads the colour of a traffic light: red, yellow, green or none.

    python src/light_classifier.py prepare     # cut the light crops from our split images
    python src/light_classifier.py train       # train, choose the epoch on validation
    python src/light_classifier.py test        # final check on the test split, run once

Replaces the HSV rule of traffic_light.py, which was right for only 76.9% of the
validation lights. "none" is BDD100K's NA label: the lamp is not visible or not lit.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("BDD_ROOT", ROOT / "data" / "raw" / "bdd100k"))
DATA = ROOT / "data" / "processed" / "lights"
MODEL = ROOT / "models" / "light_color.pt"
COLORS = ["red", "yellow", "green", "none"]
H, W = 48, 24                    # lights are tall and thin
MIN_HEIGHT = 8                   # pixels; smaller lights are not used for training


def crop(image, box, pad=0.15):
    """Light crop with a small margin, resized to H x W (BGR, uint8)."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    h, w = image.shape[:2]
    x1, y1 = max(int(x1 - dx), 0), max(int(y1 - dy), 0)
    x2, y2 = min(int(x2 + dx) + 1, w), min(int(y2 + dy) + 1, h)
    if x2 <= x1 or y2 <= y1:
        return None
    patch = image[y1:y2, x1:x2]
    if patch.shape[1] > patch.shape[0] * 1.3:          # a horizontal light: turn it upright
        patch = cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(patch, (W, H), interpolation=cv2.INTER_AREA)


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        table = pd.read_csv(ROOT / "data" / "splits" / f"{split}.csv", keep_default_na=False)
        images, rows = [], []
        for name, folder, time in zip(table.image, table.folder, table.timeofday):
            objects = json.loads((RAW / "labels" / "100k" / folder / f"{name}.json").read_text())["frames"][0]["objects"]
            lights = [o for o in objects if o["category"] == "traffic light" and "box2d" in o]
            if not lights:
                continue
            image = cv2.imread(str(RAW / "images" / "100k" / folder / f"{name}.jpg"))
            for o in lights:
                b = o["box2d"]
                height = b["y2"] - b["y1"]
                color = o["attributes"].get("trafficLightColor", "NA")
                color = {"NA": "none", "none": "none"}.get(color, color)
                if height < MIN_HEIGHT or color not in COLORS:
                    continue
                patch = crop(image, (b["x1"], b["y1"], b["x2"], b["y2"]))
                if patch is None:
                    continue
                images.append(patch)
                rows.append({"image": name, "timeofday": time, "color": color, "height": height})
        np.save(DATA / f"{split}.npy", np.stack(images))
        pd.DataFrame(rows).to_csv(DATA / f"{split}.csv", index=False)
        print(split, len(rows), pd.Series([r["color"] for r in rows]).value_counts().to_dict())


class LightNet(nn.Module):
    def __init__(self):
        super().__init__()
        block = lambda i, o: [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
        self.net = nn.Sequential(*block(3, 16), *block(16, 32), *block(32, 64), nn.AdaptiveAvgPool2d(1),
                                 nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, len(COLORS)))

    def forward(self, x):                # x: N x 3 x H x W, RGB, 0 to 1
        return self.net(x)


def tensors(split, device):
    x = np.load(DATA / f"{split}.npy")[..., ::-1].copy()          # BGR to RGB
    table = pd.read_csv(DATA / f"{split}.csv", keep_default_na=False)
    y = table.color.map(COLORS.index).to_numpy()
    x = torch.tensor(x, dtype=torch.float32, device=device).permute(0, 3, 1, 2) / 255
    return x, torch.tensor(y, device=device), table


def augment(x):
    """Brightness and contrast change and a small shift. Hue is never changed."""
    n = len(x)
    x = x * torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.6, 1.4)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.7, 1.3) + mean
    x = torch.roll(x, shifts=(int(np.random.randint(-3, 4)), int(np.random.randint(-2, 3))), dims=(2, 3))
    return x.clamp(0, 1)


def scores(model, x, y, table):
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(x[i:i + 2048]).argmax(1) for i in range(0, len(x), 2048)]).cpu().numpy()
    true = y.cpu().numpy()
    lit = true < 3                        # red, yellow or green: the lights the old check was scored on
    big = (table.height >= 14).to_numpy()  # the lights the rules look at (2% of 720 px)
    from sklearn.metrics import f1_score
    return {"accuracy_all": float((pred == true).mean()),
            "accuracy_lit_14px": float((pred == true)[lit & big].mean()),
            "accuracy_lit_14px_day": float((pred == true)[lit & big & (table.timeofday == "daytime").to_numpy()].mean()),
            "accuracy_lit_14px_night": float((pred == true)[lit & big & (table.timeofday == "night").to_numpy()].mean()),
            "macro_f1": float(f1_score(true, pred, average="macro")), "n_lit_14px": int((lit & big).sum())}, pred


def train(epochs=25, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    xt, yt, _ = tensors("train", device)
    xv, yv, tv = tensors("val", device)
    weights = len(yt) / (len(COLORS) * torch.bincount(yt, minlength=len(COLORS)).float())
    model = LightNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best, log = -1, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(xt), device=device)
        for i in range(0, len(order), 256):
            idx = order[i:i + 256]
            loss = loss_fn(model(augment(xt[idx])), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        s, _ = scores(model, xv, yv, tv)
        log.append({"epoch": epoch, **s})
        print(epoch, {k: round(v, 4) for k, v in s.items()}, flush=True)
        if s["macro_f1"] > best:
            best = s["macro_f1"]
            MODEL.parent.mkdir(exist_ok=True)
            torch.save(model.state_dict(), MODEL)
    pd.DataFrame(log).to_csv(ROOT / "reports" / "w4_light_training.csv", index=False)


def load(device="cpu"):
    model = LightNet().to(device)
    model.load_state_dict(torch.load(MODEL, map_location=device))
    return model.eval()


def test():
    from traffic_light import light_color
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for split in ("val", "test"):
        x, y, table = tensors(split, device)
        s, pred = scores(load(device), x, y, table)
        rows.append({"split": split, "method": "CNN", **s})
        # The old HSV rule on the same crops, for comparison (it has no "none" answer)
        bgr = np.load(DATA / f"{split}.npy")
        hsv = np.array([COLORS.index(light_color(c) or "none") for c in bgr])
        true = y.cpu().numpy(); lit = true < 3; big = (table.height >= 14).to_numpy()
        day = (table.timeofday == "daytime").to_numpy(); night = (table.timeofday == "night").to_numpy()
        rows.append({"split": split, "method": "HSV rule", "accuracy_all": float((hsv == true).mean()),
                     "accuracy_lit_14px": float((hsv == true)[lit & big].mean()),
                     "accuracy_lit_14px_day": float((hsv == true)[lit & big & day].mean()),
                     "accuracy_lit_14px_night": float((hsv == true)[lit & big & night].mean()), "n_lit_14px": int((lit & big).sum())})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(ROOT / "reports" / "w4_light_color.csv", index=False)
    print(out.to_string(index=False))


class LightReader:
    """Used by the video pipeline: colour of each light box in a frame."""

    def __init__(self, device="cpu"):
        self.device, self.model = device, load(device)

    def __call__(self, frame, boxes):
        patches = [crop(frame, b) for b in boxes]
        keep = [i for i, p in enumerate(patches) if p is not None]
        colors = [None] * len(boxes)
        if keep:
            x = torch.tensor(np.stack([patches[i][..., ::-1] for i in keep]).copy(), dtype=torch.float32, device=self.device)
            with torch.no_grad():
                pred = self.model(x.permute(0, 3, 1, 2) / 255).argmax(1).tolist()
            for i, p in zip(keep, pred):
                colors[i] = None if COLORS[p] == "none" else COLORS[p]
        return colors


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    {"prepare": prepare, "train": train, "test": test}[sys.argv[1]]()
