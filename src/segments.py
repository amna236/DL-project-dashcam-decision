"""Split the downloaded videos and cut the 100 evaluation segments.

    python src/segments.py

30 videos are for development (tuning the rules, demos) and 50 are kept apart
for evaluation. From each evaluation video two 4-second segments are cut at
random times, which gives 100 segments. They are shuffled and shared out:
Zoya 1-25, Ahlam 26-50, Amna 51-75, Fatir 76-100. The clips have no drawings,
so the labels are given before anyone sees the system's output.
"""
import json
import random
import shutil
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "data" / "videos" / "bdd_test"
OUT = ROOT / "data" / "videos" / "segments"
LABELS = ROOT / "data" / "labelling"
MEMBERS = ["Zoya", "Ahlam", "Amna", "Fatir"]
SEED, N_DEV, LENGTH, PER_VIDEO = 42, 30, 4.0, 2
MIN_START = 4.0      # the tracker gets at least 4 seconds of the video before a segment starts


def info(path):
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    values = []
    for i in range(0, n, max(n // 8, 1)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if ok:
            values.append(cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).mean())
    cap.release()
    return fps, n, sum(values) / max(len(values), 1)


def cut(video, start, length, out):
    """Copy a part of the video into an H.264 MP4 without any drawing."""
    import imageio_ffmpeg
    import subprocess
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(video),
                    "-t", f"{length:.3f}", "-an", "-c:v", "libx264", "-crf", "24", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)


def main():
    rng = random.Random(SEED)
    videos = sorted(VIDEOS.glob("*.mov"))
    rng.shuffle(videos)
    rows = []
    for i, v in enumerate(videos):
        fps, n, light = info(v)
        rows.append({"video": v.name, "use": "development" if i < N_DEV else "evaluation", "fps": round(fps, 2),
                     "frames": n, "seconds": round(n / fps, 1), "brightness": round(light, 1),
                     "light": "night" if light < 60 else "day"})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "data" / "videos" / "video_split.csv", index=False)
    print(table.groupby(["use", "light"]).size().to_string())

    segments = []
    for r in table[table.use == "evaluation"].itertuples():
        latest = r.seconds - LENGTH - 0.5
        starts = []
        while len(starts) < PER_VIDEO:              # two segments that do not overlap
            s = round(rng.uniform(MIN_START, latest), 2)
            if all(abs(s - t) >= LENGTH + 1 for t in starts):
                starts.append(s)
        for s in sorted(starts):
            segments.append({"video": r.video, "start_s": s, "end_s": round(s + LENGTH, 2), "light": r.light})
    rng.shuffle(segments)
    OUT.mkdir(parents=True, exist_ok=True)
    if LABELS.exists():
        shutil.rmtree(LABELS)
    for k, seg in enumerate(segments, 1):
        seg["segment"] = f"seg_{k:03d}"
        seg["member"] = MEMBERS[(k - 1) // 25]
        cut(VIDEOS / seg["video"], seg["start_s"], LENGTH, OUT / f"{seg['segment']}.mp4")
    seg_table = pd.DataFrame(segments)[["segment", "member", "video", "start_s", "end_s", "light"]]
    seg_table.to_csv(ROOT / "data" / "videos" / "segments.csv", index=False)
    print(seg_table.groupby(["member", "light"]).size().unstack().to_string())

    # One labelling folder per member: their clips and the labelling page
    page = (ROOT / "app" / "label_page.html").read_text(encoding="utf-8")
    for m in MEMBERS:
        folder = LABELS / m
        (folder / "clips").mkdir(parents=True)
        mine = seg_table[seg_table.member == m].segment.tolist()
        for s in mine:
            shutil.copy(OUT / f"{s}.mp4", folder / "clips" / f"{s}.mp4")
        (folder / "label.html").write_text(page.replace("__MEMBER__", m).replace("__SEGMENTS__", json.dumps(mine)), encoding="utf-8")
        shutil.make_archive(str(LABELS / f"{m}_labelling"), "zip", folder)


if __name__ == "__main__":
    main()
