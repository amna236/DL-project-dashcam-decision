"""Numbers that describe the last few seconds of driving, for the learned decision model.

`FrameFeatures` turns one frame's tracked objects, brightness and motion into a
fixed list of numbers and keeps short running averages, using only the past, so
exactly the same code runs in training and live in the app.
"""
from collections import deque

import numpy as np

from rules import approaching_fast, moving_to_path, relevant_light
from zones import Zones

ROAD = ("person", "car", "truck")
BASE = ["path_height", "path_bottom", "path_growth", "path_count", "side_height", "side_count", "person_path", "person_side", "person_height",
        "person_to_path", "big", "in_view", "mean_height", "red", "yellow", "green", "brightness", "flow"]
WINDOWS = {"1s": 30, "3s": 90}
NAMES = [f"{b}_{w}" for w in WINDOWS for b in BASE] + ["path_change"]


def frame_values(objects, zones, brightness, flow):
    """The BASE numbers of one frame. Box sizes are fractions of the frame height."""
    objects = [o for o in objects if o.confidence >= 0.35 and len(o.history) >= 3]
    road = [(o, zones.locate(o.box), o.box[3] - o.box[1]) for o in objects if o.name in ROAD]
    path = [(o, h) for o, z, h in road if z == "path"]
    side = [(o, h) for o, z, h in road if z == "side"]
    lead = max((p for p in path if p[0].name != "person"), key=lambda p: p[1], default=None)
    people = [(o, z, h) for o, z, h in road if o.name == "person"]
    lights = [o.color for o in objects if o.name == "traffic light" and relevant_light(o)]
    growth = 0.0
    if lead and len(lead[0].history) > 10:
        old = lead[0].history[-11]
        growth = float(np.clip(lead[1] / max(old[3] - old[1], 1e-3) - 1, -0.5, 0.5))
    return [lead[1] if lead else 0.0, lead[0].box[3] if lead else 0.4, growth, len(path), max((h for _, h in side), default=0.0), len(side),
            max((h for _, z, h in people if z == "path"), default=0.0), max((h for _, z, h in people if z == "side"), default=0.0),
            max((h for *_, h in people), default=0.0), float(any(moving_to_path(o) and h > 0.08 for o, _, h in people)),
            sum(h > 0.12 for *_, h in road), len(road), float(np.mean([h for *_, h in road])) if road else 0.0,
            float("red" in lights), float("yellow" in lights), float("green" in lights),
            np.log1p(brightness), min(flow, 3.0)]


class FrameFeatures:
    def __init__(self, zones=None):
        self.zones = zones or Zones()
        self.past = deque(maxlen=max(WINDOWS.values()))

    def update(self, objects, brightness, flow):
        self.past.append(frame_values(objects, self.zones, brightness, flow))
        past = np.array(self.past)
        means = [past[-n:].mean(axis=0) for n in WINDOWS.values()]
        lead = past[:, BASE.index("path_height")]
        half = max(len(past) // 2, 1)
        return np.concatenate([*means, [lead[-half:].mean() - lead[:half].mean()]])
