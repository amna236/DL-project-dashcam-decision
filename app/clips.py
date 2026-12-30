"""Clips for the app: the library, trimming, thumbnails and running the advisory system on one clip."""
import base64
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from advisor import Advisor, run  # noqa: E402
from rules import MAINTAIN, SLOW, SPEED, STOP, STOPPED  # noqa: E402

ORDER = [STOP, SLOW, MAINTAIN, SPEED]
GPU = torch.cuda.is_available()     # False on the free web server: demo clips then show results saved on the laptop
SAVED = ROOT / "app" / "saved"      # made by scripts/save_demo_results.py
if not GPU:
    torch.set_num_threads(2)
    cv2.setNumThreads(2)


def library():
    """Clip id -> name, file and light. The videos_to_test folder is optional (it is not in the repository)."""
    found = {}
    for f in sorted((ROOT / "app" / "samples").glob("*.mp4")):
        found[f.stem] = {"name": f.stem.replace("_", " ").capitalize(), "file": f, "light": "Night" if "night" in f.stem else "Day"}
    for light in ("day", "night"):
        for f in sorted((ROOT / "videos_to_test" / light).glob("*.mp4")):
            found[f.stem] = {"name": f"{light.capitalize()} {int(f.stem.split('_')[-1])}", "file": f, "light": light.capitalize()}
    return found


@st.cache_data(show_spinner=False)
def poster(file):
    """Small thumbnail from the middle of the clip, as a data URL."""
    cap = cv2.VideoCapture(str(file))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return ""
    jpg = cv2.imencode(".jpg", cv2.resize(frame, (256, 144)), [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
    return "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()


@st.cache_data(show_spinner=False)
def trim(file, seconds):
    """First `seconds` of a video as an mp4 every browser can play."""
    import imageio_ffmpeg
    out = Path(tempfile.mkdtemp()) / "clip.mp4"
    size = [] if GPU else ["-vf", "scale='min(1280,iw)':-2"]      # large videos are too slow without a GPU
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(file), "-t", str(seconds), *size, "-an", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20", "-movflags", "+faststart", str(out)], check=True)
    return out


@st.cache_resource(show_spinner="Loading the models")
def load_advisor():
    advisor = Advisor()
    for _ in range(5):                       # warm up the GPU so the first clip is not timed during start-up
        advisor.step(np.zeros((720, 1280, 3), np.uint8))
    advisor.reset()
    return advisor


@st.cache_resource(show_spinner=False)
def one_at_a_time():
    """The models follow one video at a time, so a second visitor has to wait."""
    return threading.Lock()


class Recorder:
    """Passes every call to the advisor unchanged and keeps the objects of each frame, so the app can draw them."""

    def __init__(self, advisor):
        self.advisor, self.objects = advisor, []

    def __getattr__(self, name):
        return getattr(self.advisor, name)

    def step(self, frame):
        result = self.advisor.step(frame)
        self.objects.append([pack(*seen) for seen in result.objects])
        return result


def pack(track_id, obj, zone, dist):
    return [track_id, obj.name, *(round(float(v), 4) for v in obj.box), zone, dist, obj.color, round(obj.confidence, 2)]


def segments(actions, reasons, times, end):
    """Stretches of the clip with the same advice."""
    found = []
    for a, r, t in zip(actions, reasons, times):
        if not found or found[-1]["a"] != a:
            if found:
                found[-1]["e"] = t
            found.append({"a": a, "r": r, "s": t, "e": end})
    return found


def analyse(file, seconds, progress=None):
    """Run the unchanged system on a clip and collect everything the page shows."""
    clip = trim(file, seconds)
    out = Path(tempfile.mkdtemp()) / "annotated.mp4"
    recorder = Recorder(load_advisor())
    with one_at_a_time():
        rows, wall = run(clip, out, recorder, progress=progress)
    table = pd.DataFrame(rows)
    fps = (len(table) - 1) / table.time_s.iloc[-1]
    duration = len(table) / fps
    share = table.advisory.value_counts(normalize=True)
    return {"clip": clip, "annotated": out, "table": table, "panel": {
        "fps": fps, "duration": duration, "objects": recorder.objects, "motion": table.motion.tolist(), "stopped": STOPPED,
        "zones": recorder.zones.polygons(), "segments": segments(table.advisory, table.reason, table.time_s, duration),
        "share": [[a, float(share.get(a, 0))] for a in ORDER],
        "fpsSystem": round(1000 / (table.ms_model + table.ms_logic).mean()), "fpsWall": round(len(table) / wall)}}


@st.cache_data(show_spinner=False)
def saved(name):
    """Result of a demo clip that was computed earlier on the laptop, or None."""
    folder = SAVED / name
    if not (folder / "panel.json").exists():
        return None
    return {"clip": ROOT / "app" / "samples" / f"{name}.mp4", "annotated": folder / "annotated.mp4", "table": pd.read_csv(folder / "frames.csv"),
            "panel": json.loads((folder / "panel.json").read_text(encoding="utf-8"))}
