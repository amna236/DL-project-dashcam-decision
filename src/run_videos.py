"""Run the system over a set of videos and keep the per-frame advisories.

    python src/run_videos.py development      # rule checks, demos
    python src/run_videos.py evaluation       # the 50 evaluation videos (round 1)
    python src/run_videos.py round2           # the 50 new videos (round 2)
    python src/run_videos.py round3           # 50 more new videos, learned decision step and rules side by side
    python src/run_videos.py round4           # and 50 more, the labelling guide as rules, with the first rules side by side
    python src/run_videos.py round5           # and 50 more, road signals and the whole scene
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from advisor import Advisor, run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(use, render=False):
    if use in ("round2", "round3", "round4", "round5"):            # new videos for a fair test
        videos, folder = pd.read_csv(ROOT / "data" / "videos" / f"segments_{use}.csv").video.drop_duplicates(), f"bdd_test{use[-1]}"
    else:
        table = pd.read_csv(ROOT / "data" / "videos" / "video_split.csv")
        videos, folder = table[table.use == use].video, "bdd_test"
    out = ROOT / "runs" / "video" / use
    out.mkdir(parents=True, exist_ok=True)
    done = out / "per_video"
    done.mkdir(exist_ok=True)
    advisor = None
    for k, v in enumerate(videos, 1):
        part = done / f"{Path(v).stem}.csv"
        if part.exists():                      # resumable: a finished video is not run again
            continue
        advisor = advisor or Advisor(decision={"round3": "learned", "round4": "guide", "round5": "scene"}.get(use, "rules"), compare=use in ("round3", "round4", "round5"))
        rows, wall = run(ROOT / "data" / "videos" / folder / v, out / f"{Path(v).stem}.mp4" if render else None, advisor)
        pd.DataFrame(rows).assign(video=v).to_csv(part, index=False)
        print(f"{k} {v} {len(rows)} frames {len(rows) / wall:.1f} FPS", flush=True)
    pd.concat(pd.read_csv(done / f"{Path(v).stem}.csv") for v in videos).to_csv(out / "frames.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1], "--render" in sys.argv)
