"""Train the learned decision step on the 200 labelled segments of rounds 1 and 2.

    python src/train_decision.py

Both rounds are development data now. Every score is from held-out videos (10 folds
split by video, repeated), and the final test is round 3, on new videos.
"""
import json
import pickle
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision_model import DecisionModel  # noqa: E402
from features import NAMES, FrameFeatures  # noqa: E402
from rules import TrackedObject  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs" / "video" / "cache"
ORDER = ["STOP", "SLOW DOWN", "MAINTAIN", "SPEED UP"]
STRENGTH = 0.03                    # regularisation of the logistic regression
BALANCE = 0.25                     # how much extra weight rare labels get (0 none, 1 fully balanced)
STEP = 10                          # one training sample every 10 frames


def labelled():
    parts = []
    for n, table, pattern in ((1, "labelling_round1/segments.csv", "labelling_round1/labels/labels_*.csv"),
                              (2, "videos/segments_round2.csv", "labelling_round2/labels/labels2_*.csv")):
        labels = pd.concat(pd.read_csv(f, keep_default_na=False) for f in sorted((ROOT / "data").glob(pattern)))
        parts.append(pd.read_csv(ROOT / "data" / table).merge(labels[["segment", "advisory"]], on="segment", validate="one_to_one").assign(round=n))
    return pd.concat(parts, ignore_index=True)


def video_objects(rows):
    """Rebuild the tracks frame by frame, exactly as advisor.py does."""
    tracks = {}
    for _, _, seen in rows:
        objects = []
        for tid, name, conf, box, color in seen:
            track = tracks.setdefault(tid, deque(maxlen=30))
            track.append(box)
            objects.append(TrackedObject(name, conf, [b for b in track if b is not None], color))
        for tid in set(tracks) - {s[0] for s in seen}:
            tracks[tid].append(None)
            if sum(b is None for b in tracks[tid]) > 15:
                del tracks[tid]
        yield objects


def recorded(segments):
    """Every recorded frame of every labelled video: (time, objects, brightness, motion)."""
    for video in segments.video.unique():
        rows, flow = (pickle.loads((CACHE / f"{Path(video).stem}{e}").read_bytes()) for e in (".pkl", ".motion"))
        yield video, [r[0] for r in rows], [(o, r[1], m) for o, r, m in zip(video_objects(rows), rows, flow)]


def folds(segments, seed, k=10):
    videos = np.array(sorted(segments.video.unique()))
    np.random.default_rng(seed).shuffle(videos)
    for i in range(k):
        yield segments.video.isin(videos[i::k]).to_numpy()


def fit(X, y, weight):
    """Standardised logistic regression as plain numbers, so the app does not need scikit-learn."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=STRENGTH, max_iter=3000).fit(scaler.transform(X), y, sample_weight=weight)
    coef, bias = np.full((4, X.shape[1]), 0.0), np.full(4, -1e9)
    coef[model.classes_], bias[model.classes_] = model.coef_, model.intercept_
    return {"features": NAMES, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "coef": coef.tolist(), "bias": bias.tolist()}


def replay(Z, weights):
    """Shown advisory of every frame, from the stored features of a whole video."""
    model = DecisionModel(weights=weights)
    model.reason = lambda action, z: ""
    feed = iter(Z)
    model.features.update = lambda *a: next(feed)
    return [model.update(None, None, None)[1].action for _ in Z]


def main():
    segments = labelled()
    file = CACHE / "frame_features.pkl"
    if not file.exists():
        data = {}
        for video, times, frames in recorded(segments):
            maker = FrameFeatures()
            data[video] = np.array(times), np.array([maker.update(*f) for f in frames])
        file.write_bytes(pickle.dumps(data))
    data = pickle.loads(file.read_bytes())

    X, seg = [], []
    for s in segments.itertuples():
        times, Z = data[s.video]
        part = Z[(times >= s.start_s) & (times < s.end_s)][::STEP]
        X.append(part); seg += [s.Index] * len(part)
    X, seg = np.concatenate(X), np.array(seg)
    y = segments.advisory.map(ORDER.index).to_numpy()
    count = np.bincount(y, minlength=4)
    rare = (count.max() / count) ** BALANCE
    rare[3] = rare[2]                      # only 4 SPEED UP segments: too few to weigh up further
    weight = rare[y[seg]] / np.bincount(seg)[seg]

    def advisories(weights, index):
        """What the live system would show for most of each segment, running from the start of the video."""
        out, runs = [], {}
        for s in segments.loc[index].itertuples():
            times, Z = data[s.video]
            shown = runs.setdefault(s.video, None) or runs.update({s.video: replay(Z, weights)}) or runs[s.video]
            part = [a for a, t in zip(shown, times) if s.start_s <= t < s.end_s]
            out.append(min(ORDER, key=lambda a: (-part.count(a), ORDER.index(a))))
        return out

    scores = []
    for seed in range(3):
        held = pd.Series(index=segments.index, dtype=object)
        for test in folds(segments, seed):
            train = ~test[seg]
            held[test] = advisories(fit(X[train], y[seg[train]], weight[train]), segments.index[test])
        right = held == segments.advisory
        scores.append([right.mean(), right[segments["round"] == 1].mean(), right[segments["round"] == 2].mean()])
        print(f"split {seed}: all {scores[-1][0]:.3f}  round 1 {scores[-1][1]:.2f}  round 2 {scores[-1][2]:.2f}", flush=True)
    print(pd.crosstab(segments.advisory, held).reindex(index=ORDER, columns=ORDER, fill_value=0))
    mean = np.mean(scores, axis=0)
    weights = fit(X, y[seg], weight)
    (ROOT / "models" / "decision_model.json").write_text(json.dumps(weights))
    out = ROOT / "reports" / "round3"
    out.mkdir(exist_ok=True)
    pd.DataFrame({"measure": ["held-out accuracy, all 200 segments", "held-out, round 1 part", "held-out, round 2 part"], "accuracy": mean.round(3)}).to_csv(out / "development.csv", index=False)
    print("held-out accuracy of the live system:", mean.round(3))


if __name__ == "__main__":
    main()
