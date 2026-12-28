"""Objective 3: advisory accuracy on the 100 labelled segments, and speed.

    python src/run_videos.py evaluation          # system output for the 50 evaluation videos
    python src/eval_advisory.py system           # the system's advisory for each segment
    python src/eval_advisory.py score            # after the four label files are in data/labelling/labels/

Add "round2" (the rules) or "round3" (the learned decision step) to score a later set
of 100 segments from new videos, or "round4" (the labelling guide as rules, two
labels per segment, see src/labels_round4.py) or "round5" (road signals and scene).

The system runs over each whole video, as it would in a car, and its advisory for
a segment is the one shown for most of the segment's frames. The members label
the same segments from the raw clips, without seeing the system's output.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules  # noqa: E402
ORDER = ["STOP", "SLOW DOWN", "MAINTAIN", "SPEED UP"]
SYSTEM = ROOT / "reports" / "w4_system_segments.csv"
RUN, SEGMENTS, LABELS, REPORTS, PREFIX = "evaluation", "segments.csv", "labelling/labels/labels_*.csv", ROOT / "reports", "w4_"
if "round2" in sys.argv:                       # the fair test: new videos, rules frozen beforehand
    RUN, SEGMENTS, LABELS = "round2", "segments_round2.csv", "labelling_round2/labels/labels2_*.csv"
    REPORTS = ROOT / "reports" / "round2"
    SYSTEM = REPORTS / "w4_system_segments.csv"


if "round3" in sys.argv:                       # new videos again, for the learned decision step
    RUN, SEGMENTS, LABELS = "round3", "segments_round3.csv", "labelling_round3/labels/labels3_*.csv"
    REPORTS = ROOT / "reports" / "round3"
    SYSTEM = REPORTS / "w4_system_segments.csv"

if "round4" in sys.argv:                       # new videos, a written guide and two labels per segment
    RUN, SEGMENTS, LABELS = "round4", "segments_round4.csv", "labelling_round4/labels/final4.csv"
    REPORTS = ROOT / "reports" / "round4"
    SYSTEM = REPORTS / "w4_system_segments.csv"

if "round5" in sys.argv:
    RUN, SEGMENTS, LABELS = "round5", "segments_round5.csv", "labelling_round5/labels/final5.csv"
    REPORTS = ROOT / "reports" / "round5"
    SYSTEM = REPORTS / "w4_system_segments.csv"


def most_shown(actions):
    """The advisory shown for most frames; a tie goes to the more careful one."""
    counts = actions.value_counts()
    return min(counts[counts == counts.max()].index, key=ORDER.index)


def system():
    frames = pd.read_csv(ROOT / "runs" / "video" / RUN / "frames.csv")
    segments = pd.read_csv(ROOT / "data" / "videos" / SEGMENTS)
    rows = []
    for s in segments.itertuples():
        part = frames[(frames.video == s.video) & (frames.time_s >= s.start_s) & (frames.time_s < s.end_s)]
        counts = part.advisory.value_counts()
        top = counts.max()
        # A tie goes to the more careful advisory
        advisory = min(counts[counts == top].index, key=ORDER.index)
        rows.append({"segment": s.segment, "member": s.member, "light": s.light, "system": advisory,
                     "share": round(top / len(part), 3), "frames": len(part),
                     "reason": part[part.advisory == advisory].reason.mode().iloc[0]})
    pd.DataFrame(rows).to_csv(SYSTEM, index=False)
    speed = (frames.ms_model + frames.ms_logic)
    print(pd.DataFrame(rows).system.value_counts().to_string())
    print(f"System speed: mean {1000 / speed.mean():.1f} FPS, 5th percentile {1000 / speed.quantile(0.95):.1f} FPS")


def score():
    labels = pd.concat([pd.read_csv(f, keep_default_na=False) for f in sorted((ROOT / "data").glob(LABELS))])
    missing = labels[~labels.advisory.isin(ORDER)]
    if len(missing):
        raise SystemExit(f"{len(missing)} segments have no label: {missing.segment.tolist()}")
    data = pd.read_csv(SYSTEM).merge(labels[["segment", "advisory", "note"]], on="segment", validate="one_to_one")
    assert len(data) == 100, len(data)
    data["correct"] = data.system == data.advisory
    data.to_csv(REPORTS / f"{PREFIX}advisory_segments.csv", index=False)

    frames = pd.read_csv(ROOT / "runs" / "video" / RUN / "frames.csv")
    ms = frames.ms_model + frames.ms_logic
    rows = [{"group": "all", "segments": len(data), "accuracy": data.correct.mean()}]
    rows += [{"group": k, "segments": len(g), "accuracy": g.correct.mean()} for k, g in data.groupby("light")]
    rows += [{"group": f"labelled {k}", "segments": len(g), "accuracy": g.correct.mean()} for k, g in data.groupby("advisory")]
    summary = pd.DataFrame(rows).round(3)
    summary.loc[len(summary)] = {"group": "system speed (FPS, mean)", "segments": len(frames), "accuracy": round(1000 / ms.mean(), 1)}
    summary.loc[len(summary)] = {"group": "system speed (FPS, slowest 5% of frames)", "segments": len(frames), "accuracy": round(1000 / ms.quantile(0.95), 1)}
    summary.to_csv(REPORTS / f"{PREFIX}advisory_summary.csv", index=False)
    confusion = pd.crosstab(data.advisory, data.system).reindex(index=ORDER, columns=ORDER, fill_value=0)
    confusion.index.name, confusion.columns.name = "label", "system"
    confusion.to_csv(REPORTS / f"{PREFIX}advisory_confusion.csv")
    print(summary.to_string(index=False)); print(confusion)
    if "motion" in frames:                     # two simple rules to compare the system with
        segments = pd.read_csv(ROOT / "data" / "videos" / SEGMENTS).set_index("segment")
        stopped = []
        for s in segments.loc[data.segment].itertuples():
            part = frames[(frames.video == s.video) & (frames.time_s >= s.start_s) & (frames.time_s < s.end_s)]
            stopped.append((part.motion < rules.STOPPED).mean() >= 0.5)
        simple = pd.Series(["STOP" if x else "SLOW DOWN" for x in stopped])
        baselines = pd.DataFrame({"method": ["full system", "car stopped: STOP, otherwise SLOW DOWN", "always SLOW DOWN"],
                                  "accuracy": [data.correct.mean(), (simple.values == data.advisory.values).mean(),
                                               (data.advisory == "SLOW DOWN").mean()]})
        for column, name in (("rules_advisory", "rule-based version (round 2 system)"), ("guide_advisory", "guide rules (round 4 system)")):
            if column in frames:               # earlier versions, on exactly the same clips
                old = [most_shown(frames[(frames.video == s.video) & (frames.time_s >= s.start_s) & (frames.time_s < s.end_s)][column])
                       for s in segments.loc[data.segment].itertuples()]
                baselines.loc[len(baselines)] = [name, (pd.Series(old).values == data.advisory.values).mean()]
        baselines.round(3).to_csv(REPORTS / f"{PREFIX}baselines.csv", index=False)
        print(baselines.to_string(index=False))


if __name__ == "__main__":
    {"system": system, "score": score}[sys.argv[1]]()
