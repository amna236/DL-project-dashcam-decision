"""Record what the detector, tracker and light CNN see in the labelled videos.

    python src/cache_tracks.py            # round 1
    python src/cache_tracks.py round2     # round 2 (also stores the motion score), round3 or round4

Rule changes can then be tried in seconds (src/replay.py) without running the
models again. Only the part of each video up to its last segment is needed.
"""
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from advisor import Advisor, frames  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "video" / "cache"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    later = next((a for a in sys.argv if a in ("round2", "round3", "round4")), None)
    folder = ROOT / "data" / "videos" / (f"bdd_test{later[-1]}" if later else "bdd_test")
    segments = pd.read_csv(ROOT / "data" / (f"videos/segments_{later}.csv" if later else "labelling_round1/segments.csv"))
    advisor = Advisor(decision="rules")
    for k, (video, group) in enumerate(segments.groupby("video"), 1):
        out = OUT / f"{Path(video).stem}.pkl"
        if out.exists():
            continue
        advisor.reset()
        rows, motion = [], []
        for frame, fps in frames(folder / video):
            r = advisor.step(frame)
            seen = [(tid, o.name, o.confidence, tuple(float(v) for v in o.history[-1]), o.color) for tid, o, _, _ in r.objects]
            rows.append((r.index / fps, r.brightness, seen))
            motion.append(r.motion)
            if r.index / fps >= group.end_s.max():
                break
        out.with_suffix(".motion").write_bytes(pickle.dumps(motion))
        out.write_bytes(pickle.dumps(rows))
        print(k, video, len(rows), flush=True)


if __name__ == "__main__":
    main()
