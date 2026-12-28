"""Train the round 5 decision step on the 400 labelled segments of rounds 1 to 4.

    python src/cache_tracks.py            # and round2, round3, round4
    python src/train_scene.py

Rounds 3 and 4 count fully. Rounds 1 and 2 count 0.2, because open roads were labelled
differently then. Scores are from held-out videos, seeing only past frames as the live
system does. The final test is round 5, on new videos.
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from scene_decision import EVERY, FILE, HOLD, NAMES, ORDER, PICTURES, Picture, RoadSignals, design
from train_decision import CACHE, ROOT, folds, video_objects

ROUNDS = {1: ("labelling_round1/segments.csv", "labelling_round1/labels/labels_*.csv", "bdd_test"),
          2: ("videos/segments_round2.csv", "labelling_round2/labels/labels2_*.csv", "bdd_test2"),
          3: ("videos/segments_round3.csv", "labelling_round3/labels/labels3_*.csv", "bdd_test3"),
          4: ("videos/segments_round4.csv", "labelling_round4/labels/final4.csv", "bdd_test4")}
STRENGTH, AXES, OLD = 3.0, 40, 0.2
BEFORE = 6                     # seconds before a segment from which the advice is replayed


def labelled():
    parts = []
    for n, (table, pattern, folder) in ROUNDS.items():
        labels = pd.concat(pd.read_csv(f, keep_default_na=False) for f in sorted((ROOT / "data").glob(pattern)))
        parts.append(pd.read_csv(ROOT / "data" / table).merge(labels[["segment", "advisory"]], on="segment", validate="one_to_one").assign(round=n, folder=folder))
    return pd.concat(parts, ignore_index=True)


def road(video):
    """Road signals at every decision of a video: (times, frame numbers, values)."""
    stem = video.rsplit(".", 1)[0]
    rows, flow = (pickle.loads((CACHE / f"{stem}{e}").read_bytes()) for e in (".pkl", ".motion"))
    maker, out = RoadSignals(), []
    for i, (objects, r, m) in enumerate(zip(video_objects(rows), rows, flow)):
        maker.update(objects, r[1], m)
        if i % EVERY == 0:
            out.append((r[0], i, maker.averages()))
    return video, out


def stills(job):
    """The frames of one segment at the decision times, decoded in order as the live system does."""
    path, numbers = job
    cap, out = cv2.VideoCapture(str(path)), []
    cap.set(cv2.CAP_PROP_POS_FRAMES, numbers[0])
    for i in range(numbers[0], numbers[-1] + 1):
        cap.grab()
        if (i - numbers[0]) % EVERY == 0:
            out.append(cv2.resize(cap.retrieve()[1], (512, 288)))
    return out


def fit(R, P, y, w):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    scale = R.std(axis=0)
    pca = PCA(AXES, random_state=0, svd_solver="randomized").fit(P)
    m = {"road_mean": R.mean(axis=0), "road_scale": np.where(scale > 0, scale, 1), "picture_mean": pca.mean_, "picture_axes": pca.components_}
    m["picture_norm"] = np.sqrt((pca.transform(P) ** 2).sum(axis=1).mean())
    lr = LogisticRegression(C=STRENGTH, max_iter=2000).fit(design(m, R, P), y, sample_weight=w)
    return m | {"coef": lr.coef_, "bias": lr.intercept_}


def shown(raw):
    now, lead, run, out = raw[0], None, 0, []
    for a in raw:
        run = run + 1 if a == lead else 1
        lead = a
        if a == now or run >= HOLD[ORDER[a]]:
            now = a
        out.append(now)
    return np.array(out)


def prepare(s):
    file = CACHE / "scene_samples.pkl"
    if file.exists():
        return pickle.loads(file.read_bytes())
    with ProcessPoolExecutor(8) as pool:
        signals = dict(pool.map(road, s.video.unique(), chunksize=5))
    plan = [[x for x in signals[q.video] if q.start_s - BEFORE <= x[0] < q.end_s] for q in s.itertuples()]
    jobs = [(ROOT / "data" / "videos" / q.folder / q.video, [x[1] for x in p]) for q, p in zip(s.itertuples(), plan)]
    picture, data = Picture(), []
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(8) as pool:
        for a in range(0, len(jobs), 24):
            for p, q, frames in zip(plan[a:a + 24], s.iloc[a:a + 24].itertuples(), pool.map(stills, jobs[a:a + 24])):
                F, t = picture(frames), np.array([x[0] for x in p])
                data.append((np.array([x[2] for x in p]), np.array([F[max(i - PICTURES + 1, 0):i + 1].mean(axis=0) for i in range(len(F))]), t >= q.start_s))
            print(len(data), "segments", flush=True)
    file.write_bytes(pickle.dumps(data))
    return data


def main():
    s = labelled()
    data = prepare(s)
    y, r = s.advisory.map(ORDER.index).to_numpy(), s["round"].to_numpy()
    index = np.concatenate([[i] * int(d[2].sum()) for i, d in enumerate(data)])
    R, P = (np.concatenate([d[k][d[2]] for d in data]) for k in (0, 1))
    w = (np.where(r >= 3, 1.0, OLD) / np.bincount(index))[index]
    scores = []
    for seed in range(5):
        held = np.full(len(y), -1)
        for test in folds(s, seed):
            tr = ~test[index]
            m = fit(R[tr], P[tr], y[index[tr]], w[tr])
            for i in np.flatnonzero(test):
                out = shown((design(m, data[i][0], data[i][1]) @ m["coef"].T + m["bias"]).argmax(axis=1))[data[i][2]]
                held[i] = np.bincount(out, minlength=4).argmax()
        ok = held == y
        scores.append([ok[r >= 3].mean(), ok[r == 3].mean(), ok[r == 4].mean()])
    print(pd.crosstab(s.advisory[r >= 3], pd.Series([ORDER[i] for i in held])[r >= 3]).reindex(index=ORDER, columns=ORDER, fill_value=0))
    out = pd.DataFrame({"measure": ["held-out live accuracy, rounds 3 and 4", "round 3 part", "round 4 part"], "accuracy": np.mean(scores, axis=0).round(3)})
    print(out.to_string(index=False))
    (ROOT / "reports" / "round5").mkdir(exist_ok=True)
    out.to_csv(ROOT / "reports" / "round5" / "development.csv", index=False)
    np.savez(FILE, **{k: np.asarray(v, dtype=np.float32) for k, v in fit(R, P, y[index], w).items()})
    print("saved", FILE.name, round(FILE.stat().st_size / 1e3), "KB")


if __name__ == "__main__":
    main()
