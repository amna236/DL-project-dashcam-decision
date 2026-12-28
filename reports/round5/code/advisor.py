"""The full system for one video: detect, track, read lights, decide, smooth.

    python src/advisor.py input.mov output.mp4

For every frame the fine-tuned YOLOv8s finds objects, ByteTrack keeps the same
ID for an object from frame to frame, the light CNN reads each traffic light,
optical flow tells whether our own car is moving, and the rules of the labelling
guide (src/guide_rules.py) choose the advisory and keep it from flickering.
decision="scene" adds the look of the whole picture (src/scene_decision.py, round 5),
decision="rules" switches back to the first rules (rounds 1 and 2) and
decision="learned" to the small learned model of round 3.
"""
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision_model import DecisionModel  # noqa: E402
from ego_motion import EgoMotion  # noqa: E402
from guide_rules import GuideRules  # noqa: E402
from light_classifier import LightReader  # noqa: E402
from scene_decision import SceneDecision  # noqa: E402
from rules import Decision, TrackedObject, decide, distance  # noqa: E402
from smoothing import Smoother  # noqa: E402
from zones import Zones  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "yolov8s_bdd.pt"
CLASSES = ["person", "car", "truck", "traffic light"]
HISTORY = 30                     # boxes kept per track (1 second at 30 FPS)


@dataclass
class FrameResult:
    index: int
    shown: Decision              # after smoothing: what the driver sees
    raw: Decision                # before smoothing
    objects: list = field(default_factory=list)   # (track id, TrackedObject, zone, distance)
    brightness: float = 0.0
    motion: float = 0.0          # how much our own car is moving
    rules: Decision = None       # what the first, rule-based version shows (only with compare=True)
    guide: Decision = None       # what the round 4 version shows (only with compare=True and decision="scene")
    ms_model: float = 0.0        # detection and tracking
    ms_logic: float = 0.0        # light colour, rules and smoothing


class Advisor:
    def __init__(self, weights=WEIGHTS, zones=None, imgsz=640, conf=0.25, device=None, decision="guide", compare=False):
        from ultralytics import YOLO
        self.device = device or (0 if torch.cuda.is_available() else "cpu")
        self.model = YOLO(str(weights))
        self.lights = LightReader("cuda" if self.device == 0 else "cpu")
        self.zones = zones or Zones()
        self.imgsz, self.conf = imgsz, conf
        self.decision, self.compare = decision, compare
        self.model_decision = {"guide": lambda: GuideRules(self.zones), "rules": lambda: None, "learned": lambda: DecisionModel(self.zones),
                               "scene": lambda: SceneDecision("cuda" if self.device == 0 else "cpu")}[decision]()
        self.guide = GuideRules(self.zones) if compare and decision == "scene" else None
        self.reset()

    def reset(self):
        """Call before a new video: forget all tracks."""
        self.tracks = {}
        self.smoother = Smoother()
        if self.model_decision:
            self.model_decision.reset()
        if self.guide:
            self.guide.reset()
        self.ego = EgoMotion()
        self.frame_index = 0
        self.first = True

    def step(self, frame):
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        result = self.model.track(frame, persist=not self.first, tracker="bytetrack.yaml", imgsz=self.imgsz,
                                  conf=self.conf, device=self.device, half=self.device == 0, verbose=False)[0]
        self.first = False
        if self.device == 0:
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        boxes = result.boxes
        seen = []
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.int().cpu().tolist()
            cls = boxes.cls.int().cpu().tolist()
            confs = boxes.conf.cpu().tolist()
            light_idx = [i for i, c in enumerate(cls) if CLASSES[c] == "traffic light"]
            colors = dict(zip(light_idx, self.lights(frame, [xyxy[i] for i in light_idx])))
            for i, (tid, c, p) in enumerate(zip(ids, cls, confs)):
                x1, y1, x2, y2 = xyxy[i]
                box = (x1 / w, y1 / h, x2 / w, y2 / h)
                track = self.tracks.setdefault(tid, deque(maxlen=HISTORY))
                track.append(box)
                obj = TrackedObject(CLASSES[c], float(p), list(track), colors.get(i))
                zone = self.zones.locate(box) if obj.name != "traffic light" else None
                seen.append((tid, obj, zone, distance(obj) if obj.name != "traffic light" else None))
        for tid in set(self.tracks) - {s[0] for s in seen}:
            # A track that has not been seen for a while is forgotten
            self.tracks[tid].append(None)
            if sum(b is None for b in self.tracks[tid]) > 15:
                del self.tracks[tid]
        for tid, obj, _, _ in seen:
            obj.history = [b for b in obj.history if b is not None]

        brightness = float(cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).mean())
        motion = self.ego.update(frame)
        objects, by_rules = [s[1] for s in seen], None
        if self.decision == "rules" or self.compare:
            raw = decide(objects, self.zones, brightness, motion)
            shown = by_rules = self.smoother.update(raw)
        if self.decision != "rules":
            raw, shown = self.model_decision.update(objects, brightness, motion, *([frame] if self.decision == "scene" else []))
        t2 = time.perf_counter()
        by_guide = self.guide.update(objects, brightness, motion)[1] if self.guide else None
        out = FrameResult(self.frame_index, shown, raw, seen, brightness, motion, by_rules, by_guide, (t1 - t0) * 1000, (t2 - t1) * 1000)
        self.frame_index += 1
        return out


def frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame, fps
    finally:
        cap.release()


def run(video, output=None, advisor=None, progress=None, render=True):
    """Process a whole video. Returns one row per frame; writes the annotated video if output is given."""
    from render import VideoWriter, draw
    advisor = advisor or Advisor()
    advisor.reset()
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    writer, rows = None, []
    start = time.perf_counter()
    for frame, fps in frames(video):
        r = advisor.step(frame)
        if output and render:
            if writer is None:
                writer = VideoWriter(output, fps, frame.shape[1], frame.shape[0])
            writer.write(draw(frame, r, advisor.zones, fps=1000 / max(r.ms_model + r.ms_logic, 1e-3)))
        rows.append({"frame": r.index, "time_s": r.index / fps, "advisory": r.shown.action, "reason": r.shown.reason,
                     "raw": r.raw.action, "objects": len(r.objects), "brightness": round(r.brightness, 1), "motion": round(r.motion, 3),
                     "ms_model": round(r.ms_model, 2), "ms_logic": round(r.ms_logic, 2), **({"rules_advisory": r.rules.action} if r.rules else {}),
                     **({"guide_advisory": r.guide.action} if r.guide else {})})
        if progress:
            progress(r.index + 1, total)
    if writer:
        writer.close()
    wall = time.perf_counter() - start
    return rows, wall


if __name__ == "__main__":
    import pandas as pd
    rows, wall = run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    table = pd.DataFrame(rows)
    per_frame = table.ms_model + table.ms_logic
    print(table.advisory.value_counts().to_string())
    print(f"{len(table)} frames, system {1000 / per_frame.mean():.1f} FPS (median {1000 / per_frame.median():.1f}), "
          f"with video reading and drawing {len(table) / wall:.1f} FPS")
