"""Pick demo clips for showing the system: 20-second clips of unseen BDD100K test videos, day and night.

    python scripts/download_bdd_videos.py 40 44 demo_pool bdd_test2
    python scripts/make_demo_videos.py

The system runs on the first 20 seconds of every video in data/videos/demo_pool. Clips are ranked by how
many different advisories they show, then by how close the number of changes is to 6, so that
flickering clips do not win (no labels are used), and the best six day and six night clips go to
videos_to_test/, with the annotated output next to each. These are demo clips, not an evaluation.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from advisor import Advisor, run  # noqa: E402

POOL = ROOT / "data" / "videos" / "demo_pool"
OUT = ROOT / "videos_to_test"
WORK = ROOT / "runs" / "video" / "demo"
SECONDS, PER_GROUP = 20, 6


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    advisor, stats = Advisor(), []
    for k, v in enumerate(sorted(POOL.glob("*.mov")), 1):
        clip, annotated = WORK / f"{v.stem}.mp4", WORK / f"{v.stem}_annotated.mp4"
        if not clip.exists():
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(v), "-t", str(SECONDS),
                            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(clip)], check=True)
        if not annotated.exists():
            rows, _ = run(clip, annotated, advisor)
            t = pd.DataFrame(rows)
            t.to_csv(WORK / f"{v.stem}.csv", index=False)
        t = pd.read_csv(WORK / f"{v.stem}.csv")
        changes = int((t.advisory != t.advisory.shift()).sum() - 1)
        stats.append({"video": v.stem, "light": "night" if t.brightness.mean() < 60 else "day", "distinct": t.advisory.nunique(),
                      "changes": changes, "stop": (t.advisory == "STOP").mean(), "slow": (t.advisory == "SLOW DOWN").mean(),
                      "maintain": (t.advisory == "MAINTAIN").mean(), "speed_up": (t.advisory == "SPEED UP").mean()})
        print(k, v.stem, stats[-1]["light"], stats[-1]["distinct"], changes, flush=True)
    table = pd.DataFrame(stats)
    table.to_csv(WORK / "demo_stats.csv", index=False)

    if OUT.exists():
        shutil.rmtree(OUT)
    lines = ["Videos to test the Dashcam Driving Advisory", "",
             "How to use: run  streamlit run app/app.py  , choose 'Upload my own', pick a clip from day/ or night/ and press Analyse.",
             "The folder annotated/ holds what the system produced for each clip, in case the app is not available.", "",
             "These are 20-second clips from BDD100K test videos that were not used for training, tuning or the evaluation.",
             "They were picked because they show several different advisories without flickering, so they are demonstrations, not a measure of accuracy.",
             "The measured accuracy is 58% on 100 labelled segments (see the README).", ""]
    for light in ("day", "night"):
        pool = table[(table.light == light) & (table.changes <= 10)].assign(distance=lambda d: (d.changes - 6).abs())
        best = pool.sort_values(["distinct", "distance"], ascending=[False, True]).head(PER_GROUP)
        (OUT / light).mkdir(parents=True, exist_ok=True)
        (OUT / "annotated").mkdir(parents=True, exist_ok=True)
        lines.append(light.upper())
        for n, r in enumerate(best.itertuples(), 1):
            name = f"{light}_{n:02d}"
            shutil.copy(WORK / f"{r.video}.mp4", OUT / light / f"{name}.mp4")
            shutil.copy(WORK / f"{r.video}_annotated.mp4", OUT / "annotated" / f"{name}_annotated.mp4")
            lines.append(f"  {name}.mp4: STOP {r.stop:.0%}, SLOW DOWN {r.slow:.0%}, MAINTAIN {r.maintain:.0%}, SPEED UP {r.speed_up:.0%}; {r.changes} changes")
        lines.append("")
    (OUT / "README.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
