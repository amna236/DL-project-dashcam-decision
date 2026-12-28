"""Save one real frame and what every step made of it, for the "How it works" page.

    python scripts/make_walkthrough.py
"""
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "src")]
from advisor import Advisor, frames  # noqa: E402
from clips import pack, trim  # noqa: E402


def runs(actions):
    out = []
    for i, a in enumerate(actions):
        if out and out[-1][0] == a:
            out[-1][2] = i + 1
        else:
            out.append([a, i, i + 1])
    return out


def main():
    advisor, best, raw, shown = Advisor(), None, [], []
    for frame, _ in frames(trim(ROOT / "app" / "samples" / "night_drive.mp4", 20)):
        r = advisor.step(frame)
        raw.append(r.raw.action); shown.append(r.shown.action)
        objects = [pack(*s) for s in r.objects]
        # the clearest example: a traffic light that was read, objects in the path, and as many others as possible
        score = len(objects) + 5 * any(o[8] for o in objects) + 3 * any(o[6] == "path" for o in objects) + 8 * (r.shown.action == "STOP")
        if r.index > 15 and (best is None or score > best[0]):
            trails = [[[round(float(b[0] + b[2]) / 2, 4), round(float(b[1] + b[3]) / 2, 4)] for b in s[1].history] for s in r.objects]
            best = score, frame.copy(), objects, trails, r.shown
    _, frame, objects, trails, decision = best
    out = ROOT / "app" / "static"
    cv2.imwrite(str(out / "walkthrough.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    data = {"objects": objects, "trails": trails, "zones": advisor.zones.polygons(), "action": decision.action, "reason": decision.reason, "n": len(raw),
            "raw": runs(raw), "shown": runs(shown), "rawChanges": len(runs(raw)) - 1, "shownChanges": len(runs(shown)) - 1}
    (out / "walkthrough.json").write_text(json.dumps(data))
    print(decision, len(objects), "objects;", data["rawChanges"], "->", data["shownChanges"], "changes")


main()
