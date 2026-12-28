"""The version in the app (the rules frozen before round 2) over all its tests on new videos.

    python src/rules_summary.py

Rounds 2 to 5 have 100 labelled segments each, from 200 videos that were not used to
choose the rules. Writes reports/rules_all_rounds.csv, _confusion.csv and _segments.csv.
"""
import sys
from math import sqrt
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_advisory import ORDER, most_shown  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
STOPPED = "car stopped: STOP, otherwise SLOW DOWN"


def main():
    parts, simple = [], {}
    for n in (2, 3, 4, 5):
        d = pd.read_csv(REPORTS / f"round{n}" / "w4_advisory_segments.csv")[["segment", "light", "advisory", "system"]]
        if n > 2:                              # rounds 3 to 5 tested another version, with these rules side by side
            frames = pd.read_csv(ROOT / "runs" / "video" / f"round{n}" / "frames.csv")
            s = pd.read_csv(ROOT / "data" / "videos" / f"segments_round{n}.csv").set_index("segment").loc[d.segment]
            d["system"] = [most_shown(frames[(frames.video == q.video) & (frames.time_s >= q.start_s) & (frames.time_s < q.end_s)].rules_advisory)
                           for q in s.itertuples()]
        parts.append(d.assign(round=n))
        simple[n] = pd.read_csv(REPORTS / f"round{n}" / "w4_baselines.csv").set_index("method").accuracy[STOPPED]
    d = pd.concat(parts, ignore_index=True)
    d["correct"] = d.system == d.advisory
    d.to_csv(REPORTS / "rules_all_rounds_segments.csv", index=False)
    pd.crosstab(d.advisory, d.system).reindex(index=ORDER, columns=ORDER, fill_value=0).rename_axis(index="label").to_csv(REPORTS / "rules_all_rounds_confusion.csv")
    rows = [[f"round {n}", len(g), g.correct.sum(), g.correct.mean(), simple[n]] for n, g in d.groupby("round")]
    rows.append(["all rounds", len(d), d.correct.sum(), d.correct.mean(), sum(simple.values()) / len(simple)])
    rows += [[f"{k} segments", len(g), g.correct.sum(), g.correct.mean(), None] for k, g in d.groupby("light")]
    rows += [[f"labelled {k}", len(g), g.correct.sum(), g.correct.mean(), None] for k, g in ((a, d[d.advisory == a]) for a in ORDER)]
    out = pd.DataFrame(rows, columns=["group", "segments", "correct", "accuracy", "stopped-or-moving check"]).round(3)
    out.to_csv(REPORTS / "rules_all_rounds.csv", index=False)
    print(out.to_string(index=False))
    print(pd.read_csv(REPORTS / "rules_all_rounds_confusion.csv").to_string(index=False))
    p, n, z = d.correct.mean(), len(d), 1.96
    mid, half = (p + z * z / 2 / n) / (1 + z * z / n), z * sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    print(f"95% interval {mid - half:.3f} to {mid + half:.3f}")


if __name__ == "__main__":
    main()
