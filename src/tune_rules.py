"""Tune the rule settings on the round 1 labels, with an honest estimate.

    python src/tune_rules.py

Coordinate search: one setting is changed at a time and kept if more segments
are right. The estimate comes from 5 folds split by video, so every segment is
scored with settings chosen without its video.
"""
import itertools
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay  # noqa: E402
import rules  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GRID = {"STOPPED": [0.0, 0.04, 0.06, 0.08, 0.1, 0.15], "NEAR_SLOWS": [False, True], "MID_SLOWS": [True, False],
        "BUSY": [99, 3, 5, 7, 9, 12], "SPEED_MAX": [99, -1, 0, 2, 4], "CROWD": [5, 3, 8], "GROWTH": [0.10, 0.2, 9.9],
        "NEAR_HEIGHT": [0.08, 0.12, 0.18], "MID_HEIGHT": [0.05, 0.08, 0.12], "MIN_CONFIDENCE": [0.4, 0.3, 0.55],
        "release_after": [12, 6, 24], "speed_after": [30, 90]}
SMOOTHER = ("release_after", "speed_after")
JOINT = {"STOPPED": [0.0, 0.04, 0.07, 0.1], "NEAR_SLOWS": [False, True], "BUSY": [99, 3, 5, 7], "MID_SLOWS": [True, False]}

segments, cache = replay.load()
memo = {}


def predict(config):
    key = json.dumps(config, sort_keys=True)
    if key not in memo:
        for name, value in config.items():
            if name not in SMOOTHER:
                setattr(rules, name, value)
        memo[key] = replay.predict(segments, cache, smoother_args={k: config[k] for k in SMOOTHER})
    return memo[key]


def search(index):
    score = lambda c: (predict(c)[index] == segments.advisory[index]).sum()
    # Settings that only help together are first searched jointly
    start = {k: v[0] for k, v in GRID.items()}
    joint = [{**start, **dict(zip(JOINT, values))} for values in itertools.product(*JOINT.values())]
    config = max(joint, key=score)          # the first of equal scores wins: the settings closest to round 1
    best = score(config)
    for _ in range(3):
        changed = False
        for name, values in GRID.items():
            for value in values:
                trial = {**config, name: value}
                got = score(trial)
                if got > best:
                    config, best, changed = trial, got, True
        if not changed:
            break
    return config


if __name__ == "__main__":
    videos = sorted(segments.video.unique())
    random.Random(42).shuffle(videos)
    held = pd.Series(index=segments.index, dtype=object)
    for k in range(5):
        test = segments.index[segments.video.isin(videos[k::5])]
        config = search(segments.index.difference(test))
        held[test] = predict(config)[test]
        print(f"fold {k + 1}: held-out {(held[test] == segments.advisory[test]).mean():.2f}", flush=True)
    print(f"cross-validated accuracy {(held == segments.advisory).mean():.3f}")
    config = search(segments.index)
    pred = predict(config)
    print(f"fitted on all 100: {(pred == segments.advisory).mean():.3f}")
    print(json.dumps(config))
    print(pd.crosstab(segments.advisory, pred))
    (ROOT / "reports" / "w4_rule_tuning.json").write_text(json.dumps(
        {"settings": config, "cross_validated_accuracy": float((held == segments.advisory).mean()),
         "fitted_accuracy": float((pred == segments.advisory).mean())}, indent=1))
