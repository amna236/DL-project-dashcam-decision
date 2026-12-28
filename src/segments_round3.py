"""Cut 100 new segments from 50 new videos, for the fair test of the improved decision step.

    python scripts/download_bdd_videos.py 50 45 bdd_test3 bdd_test,bdd_test2,demo_pool
    python src/segments_round3.py

Same method as round 1 (src/segments.py): two 4-second segments per video at
random times, shuffled and shared between the four members.
"""
import json
import random
import shutil

import pandas as pd

from segments import LENGTH, MEMBERS, MIN_START, PER_VIDEO, ROOT, cut, info

VIDEOS = ROOT / "data" / "videos" / "bdd_test3"
OUT = ROOT / "data" / "videos" / "segments_round3"
LABELS = ROOT / "data" / "labelling_round3"
SEED = 45


def main():
    if (LABELS / "labels").exists():
        raise SystemExit("round 3 labels already exist; not cutting again")
    rng = random.Random(SEED)
    segments = []
    for v in sorted(VIDEOS.glob("*.mov")):
        fps, n, light = info(v)
        starts, latest = [], n / fps - LENGTH - 0.5
        while len(starts) < PER_VIDEO:
            s = round(rng.uniform(MIN_START, latest), 2)
            if all(abs(s - t) >= LENGTH + 1 for t in starts):
                starts.append(s)
        segments += [{"video": v.name, "start_s": s, "end_s": round(s + LENGTH, 2),
                      "light": "night" if light < 60 else "day"} for s in sorted(starts)]
    assert len(segments) == 100, len(segments)
    rng.shuffle(segments)
    OUT.mkdir(parents=True, exist_ok=True)
    for k, seg in enumerate(segments, 201):
        seg["segment"], seg["member"] = f"seg_{k}", MEMBERS[(k - 201) // 25]
        cut(VIDEOS / seg["video"], seg["start_s"], LENGTH, OUT / f"{seg['segment']}.mp4")
    table = pd.DataFrame(segments)[["segment", "member", "video", "start_s", "end_s", "light"]]
    table.to_csv(ROOT / "data" / "videos" / "segments_round3.csv", index=False)

    page = (ROOT / "app" / "label_page.html").read_text(encoding="utf-8")
    page = page.replace('"labels_" + MEMBER', '"labels3_" + MEMBER').replace("`labels_${MEMBER}.csv`", "`labels3_${MEMBER}.csv`")
    for m in MEMBERS:
        folder = LABELS / m
        (folder / "clips").mkdir(parents=True, exist_ok=True)
        mine = table[table.member == m].segment.tolist()
        for s in mine:
            shutil.copy(OUT / f"{s}.mp4", folder / "clips" / f"{s}.mp4")
        (folder / "label.html").write_text(page.replace("__MEMBER__", m).replace("__SEGMENTS__", json.dumps(mine)), encoding="utf-8")
        shutil.make_archive(str(LABELS / f"{m}_round3"), "zip", folder)
    print(table.groupby(["member", "light"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
