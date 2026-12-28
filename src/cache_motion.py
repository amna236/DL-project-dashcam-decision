"""Motion score of every cached frame of the labelled videos (CPU only)."""
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from advisor import frames  # noqa: E402
from ego_motion import EgoMotion  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "video" / "cache"

segments = pd.read_csv(ROOT / "data" / "labelling_round1" / "segments.csv")
for video, group in segments.groupby("video"):
    out = OUT / f"{Path(video).stem}.motion"
    if out.exists():
        continue
    ego, scores = EgoMotion(), []
    for i, (frame, fps) in enumerate(frames(ROOT / "data" / "videos" / "bdd_test" / video)):
        scores.append(ego.update(frame))
        if i / fps >= group.end_s.max():
            break
    out.write_bytes(pickle.dumps(scores))
    print(video, len(scores), flush=True)
