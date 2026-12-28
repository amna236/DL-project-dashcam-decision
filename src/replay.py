"""Re-run only the rules and smoothing on the recorded detections of the labelled videos.

    python src/replay.py        # accuracy of the current rules on the round 1 labels

The round 1 labels are development data once rules are tuned on them. The fair
test of tuned rules is round 2, on new videos labelled after the rules are fixed.
"""
import pickle
import sys
from collections import deque
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules  # noqa: E402
from smoothing import Smoother  # noqa: E402
from zones import Zones  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs" / "video" / "cache"
R1 = ROOT / "data" / "labelling_round1"
ORDER = ["STOP", "SLOW DOWN", "MAINTAIN", "SPEED UP"]


def load():
    segments = pd.read_csv(R1 / "segments.csv")
    labels = pd.concat(pd.read_csv(f, keep_default_na=False) for f in sorted((R1 / "labels").glob("labels_*.csv")))
    segments = segments.merge(labels[["segment", "advisory"]], on="segment", validate="one_to_one")
    cache = {}
    for video in segments.video.unique():
        stem = Path(video).stem
        rows = pickle.loads((CACHE / f"{stem}.pkl").read_bytes())
        motion = pickle.loads((CACHE / f"{stem}.motion").read_bytes())
        cache[video] = [(t, b, seen, motion[i]) for i, (t, b, seen) in enumerate(rows)]
    return segments, cache


def run_video(rows, zones=None, smoother_args=None, decide=None):
    zones, decide = zones or Zones(), decide or rules.decide
    tracks, smoother, out = {}, Smoother(**(smoother_args or {})), []
    for time, brightness, seen, motion in rows:
        objects = []
        for tid, name, conf, box, color in seen:
            track = tracks.setdefault(tid, deque(maxlen=30))
            track.append(box)
            objects.append(rules.TrackedObject(name, conf, [b for b in track if b is not None], color))
        for tid in set(tracks) - {s[0] for s in seen}:
            tracks[tid].append(None)
            if sum(b is None for b in tracks[tid]) > 15:
                del tracks[tid]
        out.append((time, smoother.update(decide(objects, zones, brightness, motion)).action))
    return out


def predict(segments, cache, **kw):
    runs = {v: run_video(rows, **kw) for v, rows in cache.items()}
    result = []
    for s in segments.itertuples():
        actions = [a for t, a in runs[s.video] if s.start_s <= t < s.end_s]
        result.append(min(ORDER, key=lambda a: (-actions.count(a), ORDER.index(a))))
    return pd.Series(result, index=segments.index)


if __name__ == "__main__":
    segments, cache = load()
    pred = predict(segments, cache)
    print(f"accuracy {(pred == segments.advisory).mean():.3f}")
    print(pd.crosstab(segments.advisory, pred).reindex(index=ORDER, columns=ORDER, fill_value=0))
