"""Cut 100 segments from 50 new videos for round 4, each labelled by two members.

    python scripts/download_bdd_videos.py 50 46 bdd_test4 bdd_test,bdd_test2,bdd_test3,demo_pool
    python src/segments_round4.py
    python src/segments_round4.py 5       # round 5, same method, videos of seed 47

Segments are chosen as in the earlier rounds (two 4-second segments per video at
random times, shuffled). New in this round: a written guide for unclear cases, and
two separate labels per segment. Where the two differ, the pair agrees on one label
before anyone sees the system's output. The first answers are kept to measure agreement.
"""
import json
import random
import shutil
import sys
from itertools import combinations

import pandas as pd

from segments import LENGTH, MEMBERS, MIN_START, PER_VIDEO, ROOT, cut, info

ROUND = int(sys.argv[1]) if len(sys.argv) > 1 else 4
VIDEOS = ROOT / "data" / "videos" / f"bdd_test{ROUND}"
OUT = ROOT / "data" / "videos" / f"segments_round{ROUND}"
LABELS = ROOT / "data" / f"labelling_round{ROUND}"
SEED = 42 + ROUND
GUIDE = """<p style="margin:14px 0 6px"><strong>Unclear cases: go down this list and take the first line that fits</strong></p>
    <ol style="margin:0;padding-left:22px">
      <li>Red light for us, someone crossing in front of us, or a stopped vehicle right in front of us: <strong>STOP</strong>. This also counts when our car is already standing still.</li>
      <li>Yellow light, a vehicle ahead in our lane at medium distance or getting closer, a person near the road edge, or a crowded street: <strong>SLOW DOWN</strong>.</li>
      <li>Traffic far ahead in our lane, or a road that is hard to see (dark, rain, glare): <strong>MAINTAIN</strong>.</li>
      <li>Our lane is empty, the view is good and nothing needs care: <strong>SPEED UP</strong>.</li>
    </ol>
    <p class="muted">Parked cars and cars in other lanes do not count unless they are moving into our way. A green light alone is not a reason to choose SPEED UP. Judge what the car <strong>should</strong> do, not what it does in the clip. Please do not discuss clips with the others until everyone has sent their file.</p>
  </details>"""


def pairs(n):
    """Two members per segment, every pair equally often, the same number for each member."""
    six = list(combinations(MEMBERS, 2))
    out = [six[i % 6] for i in range(n - n % 6)]
    out += [(MEMBERS[0], MEMBERS[1]), (MEMBERS[2], MEMBERS[3]), (MEMBERS[0], MEMBERS[2]), (MEMBERS[1], MEMBERS[3])][:n % 6]
    return out


def main():
    if (LABELS / "labels").exists():
        raise SystemExit(f"round {ROUND} labels already exist; not cutting again")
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
    for k, (seg, (a, b)) in enumerate(zip(segments, pairs(len(segments))), 100 * ROUND - 99):
        seg["segment"], seg["member"], seg["second"] = f"seg_{k}", a, b
        out = OUT / f"seg_{k}.mp4"
        if not out.exists():
            cut(VIDEOS / seg["video"], seg["start_s"], LENGTH, out.with_suffix(".tmp.mp4"))
            out.with_suffix(".tmp.mp4").replace(out)
    table = pd.DataFrame(segments)[["segment", "member", "second", "video", "start_s", "end_s", "light"]]
    table.to_csv(ROOT / "data" / "videos" / f"segments_round{ROUND}.csv", index=False)

    page = (ROOT / "app" / "label_page.html").read_text(encoding="utf-8")
    for a, b in (('"labels_" + MEMBER', f'"labels{ROUND}_" + MEMBER'), ("`labels_${MEMBER}.csv`", f"`labels{ROUND}_${{MEMBER}}.csv`"), ("</details>", GUIDE)):
        assert page.count(a) == 1, a
        page = page.replace(a, b)
    for m in MEMBERS:
        folder = LABELS / m
        (folder / "clips").mkdir(parents=True, exist_ok=True)
        mine = table[(table.member == m) | (table.second == m)].segment.tolist()
        rng.shuffle(mine)                      # so partners do not see the clips in the same order
        assert len(mine) == 50, (m, len(mine))
        for s in mine:
            shutil.copy(OUT / f"{s}.mp4", folder / "clips" / f"{s}.mp4")
        (folder / "label.html").write_text(page.replace("__MEMBER__", m).replace("__SEGMENTS__", json.dumps(mine)), encoding="utf-8")
        shutil.make_archive(str(LABELS / f"{m}_round{ROUND}"), "zip", folder)
    print(table.light.value_counts().to_string())


if __name__ == "__main__":
    main()
