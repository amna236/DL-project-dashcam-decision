"""Download a random sample of BDD100K test videos from the official archive.

    python scripts/bdd_video_index.py data/videos/archive_index.json   # once
    python scripts/download_bdd_videos.py 80
    python scripts/download_bdd_videos.py 50 43 bdd_test2 bdd_test    # second evaluation round
    python scripts/download_bdd_videos.py 50 45 bdd_test3 bdd_test,bdd_test2,demo_pool    # third
    python scripts/download_bdd_videos.py 50 46 bdd_test4 bdd_test,bdd_test2,bdd_test3,demo_pool    # fourth

Only the chosen videos are downloaded (about 20 MB each), by asking the server
for their byte ranges. Test videos are used because our training images come
from the train and val folders, so no video was seen during training.
"""
import json, random, struct, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "http://128.32.162.150/bdd100k/bdd100k_videos.zip"
OUT = ROOT / "data" / "videos" / "bdd_test"


def get(start, end):
    for attempt in range(10):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            return urllib.request.urlopen(req, timeout=300).read()
        except Exception as e:
            print("retry", attempt, e); time.sleep(5)
    raise RuntimeError("download failed")


def main(n, seed=42, folder="bdd_test", skip=None):
    index = json.loads((ROOT / "data" / "videos" / "archive_index.json").read_text())
    test = sorted((r for r in index if "/test/" in r["name"] and r["name"].endswith(".mov")), key=lambda r: r["name"])
    used = set()
    for split in ("train", "val", "test"):
        used |= set((ROOT / "data" / "splits" / f"{split}.csv").read_text().split())
    if skip:                                   # leave out videos of an earlier round
        have = {p.name for f in skip.split(",") for p in (ROOT / "data" / "videos" / f).glob("*.mov")}
        test = [r for r in test if Path(r["name"]).name not in have]
    chosen = random.Random(seed).sample(test, n)
    OUT = ROOT / "data" / "videos" / folder
    OUT.mkdir(parents=True, exist_ok=True)
    def fetch(item):
        i, r = item
        name = Path(r["name"]).name
        assert name[:-4] not in used and r["compress"] == 0
        out = OUT / name
        if out.exists() and out.stat().st_size == r["size"]:
            return
        head = get(r["offset"], r["offset"] + 29)
        assert head[:4] == b"PK\x03\x04"
        n_len, x_len = struct.unpack("<HH", head[26:30])
        start = r["offset"] + 30 + n_len + x_len
        data = get(start, start + r["size"] - 1)
        assert len(data) == r["size"]
        out.with_suffix(".part").write_bytes(data)
        out.with_suffix(".part").replace(out)
        print(f"{i}/{n} {name} {r['size'] / 1e6:.1f} MB", flush=True)

    with ThreadPoolExecutor(8) as pool:      # the server is slow per connection
        list(pool.map(fetch, enumerate(chosen, 1)))
    print("done")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 80, *([int(a[1]), a[2], a[3]] if len(a) > 1 else []))
