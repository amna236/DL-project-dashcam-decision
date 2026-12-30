"""Analyse the four demo clips on the laptop GPU and save the results for the web version, which has no GPU.

    python scripts/save_demo_results.py
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import clips  # noqa: E402

if not clips.GPU:
    sys.exit("Run this on a computer with a GPU.")
for file in sorted((ROOT / "app" / "samples").glob("*.mp4")):
    result, folder = clips.analyse(file, 20), clips.SAVED / file.stem
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(result["annotated"], folder / "annotated.mp4")
    result["table"].to_csv(folder / "frames.csv", index=False)
    (folder / "panel.json").write_text(json.dumps(result["panel"], separators=(",", ":")), encoding="utf-8")
    print(file.stem, len(result["table"]), "frames,", result["panel"]["fpsSystem"], "FPS,", [s["a"] for s in result["panel"]["segments"]])
