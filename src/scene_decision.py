"""The decision step tested in round 5: what the detector sees, plus the look of the whole scene.

Twice a second a logistic regression (models/scene_model.npz, trained by
train_scene.py) chooses the advisory from two groups of numbers:

1. road signals from the tracked objects. Whether a vehicle is in our path is judged
   in metres from the size of its box, so it works for different camera angles;
2. 40 numbers that summarise the picture, from a ConvNeXt-Tiny pretrained on ImageNet.

The reason shown with the advisory is a fact measured from the tracked objects. The
picture part has no such explanation: when no measured fact fits, the reason says that
the advice comes from the scene as a whole.
"""
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from rules import MAINTAIN, SLOW, SPEED, STOP, Decision, moving_to_path

ORDER = [STOP, SLOW, MAINTAIN, SPEED]
FILE = Path(__file__).resolve().parents[1] / "models" / "scene_model.npz"
TALL = {"car": 1.5, "truck": 3.0, "person": 1.7}      # assumed heights in metres
FOCAL = 1.2                    # assumed focal length, in frame heights
WIDE = 16 / 9
LANE = 1.7                     # up to this many metres from the middle counts as our path
EVERY = 15                     # frames between two decisions
PICTURES = 4                   # the picture numbers are averaged over the last 4 decisions (2 seconds)
HOLD = {STOP: 1, SLOW: 2, MAINTAIN: 2, SPEED: 3}      # decisions in a row before a new advisory is shown
WINDOWS = (15, 30, 90)         # frames
NAMES = ["near", "near_lat", "cars_path", "near2", "closing", "next_near", "n_side", "n_all", "person_lane", "person_edge", "person_n",
         "person_move", "red", "red_big", "red_conf", "yellow", "green", "lights", "bright", "flow", "objects", "cut_in"]
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)


class RoadSignals:
    """One frame at a time; returns the NAMES averaged over the last 0.5, 1 and 3 seconds."""

    def __init__(self):
        self.far, self.past = deque(maxlen=1500), deque(maxlen=max(WINDOWS))

    def centre(self):
        """Where the road ahead sits in the picture: far vehicles gather there."""
        k = min(len(self.far), 300)
        return float(np.clip((np.median(self.far) * k + 0.5 * 300) / (k + 300), 0.4, 0.6)) if k else 0.5

    def values(self, objects, brightness, flow):
        objects = [o for o in objects if o.confidence >= 0.35 and len(o.history) >= 3]
        height = lambda o: o.box[3] - o.box[1]
        middle = lambda b: (b[0] + b[2]) / 2
        vehicles = [o for o in objects if o.name in ("car", "truck") and height(o) >= 0.012]
        self.far.extend(middle(o.box) for o in vehicles if height(o) < 0.06)
        c, seen = self.centre(), []
        for o in vehicles:
            h, tall = height(o), TALL[o.name]
            aside = (middle(o.box) - c) * WIDE / h * tall                    # metres to the side
            if o.box[2] - o.box[0] > 2.6 * h:                                # seen from the side: crossing or parked
                aside = np.sign(aside) * max(abs(aside), 2.5)
            seen.append((h / tall / FOCAL, aside, o, h))                     # the first is 1 / distance in metres
        path = sorted((v for v in seen if abs(v[1]) < LANE), key=lambda v: -v[0])
        side = [v for v in seen if LANE <= abs(v[1]) < 5]
        lead, closing, cut = path[0] if path else None, 0.0, False
        if lead and len(lead[2].history) > 10:
            old = lead[2].history[-11]
            closing = float(np.clip(lead[3] / max(old[3] - old[1], 1e-3) - 1, -0.5, 0.5))
        for _, aside, o, h in seen:
            if abs(aside) < 2.5 and len(o.history) > 10:
                cut |= abs(aside) < abs((middle(o.history[-11]) - c) * WIDE / h * 1.5) - 0.4
        people = [(o, height(o), abs((middle(o.box) - c) * WIDE / max(height(o), 0.02) * TALL["person"])) for o in objects if o.name == "person"]
        lights = [o for o in objects if o.name == "traffic light" and (o.box[1] + o.box[3]) / 2 < 0.6 and 0.2 <= middle(o.box) <= 0.8]
        red, big = [o for o in lights if o.color == "red"], lambda colour: float(any(o.color == colour and height(o) >= 0.02 for o in lights))
        return [lead[0] if lead else 0, lead[1] if lead else 0, len(path), path[1][0] if len(path) > 1 else 0, closing,
                max((v[0] for v in side), default=0), len(side), len(vehicles),
                max((h for _, h, a in people if a < LANE), default=0), max((h for _, h, a in people if LANE <= a < 4.5), default=0), len(people),
                float(any(moving_to_path(o) and h > 0.08 for o, h, _ in people)),
                big("red"), max(map(height, red), default=0), max((o.confidence for o in red), default=0), big("yellow"), big("green"), len(lights),
                float(np.log1p(brightness)), min(flow, 3.0), len(objects), float(cut)]

    def update(self, objects, brightness, flow):
        self.past.append(self.values(objects, brightness, flow))

    def averages(self):
        past = np.array(self.past, dtype=float)
        return np.concatenate([past[-w:].mean(axis=0) for w in WINDOWS])


class Picture:
    """768 numbers that describe the look of a frame."""

    def __init__(self, device="cuda"):
        import torch
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
        self.torch, self.device = torch, device
        self.net = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1).to(device).eval()
        self.net.classifier[2] = torch.nn.Identity()
        self.mean, self.std = (torch.from_numpy(v).to(device) for v in (MEAN, STD))
        self.half = device == "cuda"
        if self.half:
            self.net.half()

    def __call__(self, frames):
        small = np.stack([cv2.cvtColor(cv2.resize(f, (512, 288)), cv2.COLOR_BGR2RGB) for f in frames])
        x = (self.torch.from_numpy(small).to(self.device).float() / 255 - self.mean) / self.std
        x = x.permute(0, 3, 1, 2)
        with self.torch.no_grad():
            return self.net(x.half() if self.half else x).float().cpu().numpy()


def design(model, road, picture):
    """The numbers the logistic regression sees."""
    a = (road - model["road_mean"]) / model["road_scale"] / np.sqrt(len(model["road_mean"]))
    b = (picture - model["picture_mean"]) @ model["picture_axes"].T / model["picture_norm"]
    return np.concatenate([a, b], axis=-1)


def reason(action, v):
    """A measured fact that supports the advisory (`v`: the signals averaged over the last second)."""
    near = v["near"]
    if action == STOP:
        facts = [(v["red"] > 0.4, "red light ahead"), (v["person_lane"] > 0.12, "pedestrian in our path"), (near > 0.12, "vehicle right in front of us"),
                 (v["flow"] < 0.15 and near > 0.03, "standing behind a vehicle"), (v["flow"] < 0.07, "our car is standing still")]
    elif action == SLOW:
        facts = [(v["yellow"] > 0.3, "yellow light ahead"), (v["red"] > 0.4, "red light ahead"), (max(v["person_lane"], v["person_edge"]) > 0.10, "pedestrian near our path"),
                 (v["cut_in"] > 0.3, "vehicle moving into our path"), (v["closing"] > 0.08 and near > 0.02, "getting closer to the vehicle ahead"),
                 (near > 0.04, "vehicle ahead in our path"), (v["n_all"] >= 6, "busy road")]
    elif action == MAINTAIN:
        facts = [(near > 0.04, "following the vehicle ahead"), (near > 0, "traffic far ahead in our path"), (v["bright"] < 3.2, "road is hard to see")]
    else:
        facts = [(near < 0.03, "our path is clear")]
    return next((text for true, text in facts if true), "judged from the scene as a whole")


class SceneDecision:
    """Feed one frame at a time to `update`; it returns (latest decision, decision shown)."""

    def __init__(self, device="cuda", model=None, picture=None):
        self.model = model or dict(np.load(FILE))
        self.picture = picture or Picture(device)
        self.reset()

    def reset(self):
        self.signals, self.pictures, self.count = RoadSignals(), deque(maxlen=PICTURES), 0
        self.raw = self.shown = Decision(MAINTAIN, "starting")
        self.lead, self.run = None, 0

    def update(self, objects, brightness, motion, frame):
        self.signals.update(objects, brightness, motion)
        if self.count % EVERY == 0:
            self.pictures.append(self.picture([frame])[0])
            road = self.signals.averages()
            x = design(self.model, road, np.mean(self.pictures, axis=0))
            action = ORDER[int((x @ self.model["coef"].T + self.model["bias"]).argmax())]
            self.raw = Decision(action, reason(action, dict(zip(NAMES, road[len(NAMES):2 * len(NAMES)]))))
            self.run = self.run + 1 if action == self.lead else 1
            self.lead = action
            if action == self.shown.action or self.run >= HOLD[action] or self.shown.reason == "starting":
                self.shown = self.raw
        self.count += 1
        return self.raw, self.shown
