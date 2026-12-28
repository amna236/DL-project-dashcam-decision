"""Build the portal upload: AI335L_<LeaderRegID>_Project.zip.

    python scripts/make_submission_zip.py REPORT.pdf [demo_video.mp4]

Run it AFTER the final push. It reads the commit that is checked out (the one that was pushed), takes a clean
snapshot of exactly that commit with `git archive`, writes GIT_LINK.txt with the repository URL and the commit ID,
and adds the report (and the optional demo video).
"""
import subprocess
import sys
import zipfile
from pathlib import Path

LEADER = "F2024AI002"
ROOT = Path(__file__).resolve().parents[1]


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()


def main():
    report = Path(sys.argv[1])
    video = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if git("status", "--porcelain"):
        sys.exit("There are uncommitted changes: commit and push first, the snapshot must equal the final commit.")
    commit, url = git("rev-parse", "HEAD"), git("remote", "get-url", "origin")
    if git("rev-parse", "origin/main") != commit:
        sys.exit("HEAD is not the pushed commit (origin/main differs): push, then run again.")
    snap = ROOT / "_snapshot.zip"
    subprocess.run(["git", "-C", str(ROOT), "archive", "--format=zip", "-o", str(snap), "HEAD"], check=True)
    out = ROOT.parent / f"AI335L_{LEADER}_Project.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("GIT_LINK.txt", f"Repository: {url}\nFinal commit ID: {commit}\n")
        with zipfile.ZipFile(snap) as s:
            for n in s.namelist():
                z.writestr(f"repository/{n}", s.read(n))
        z.write(report, f"report/{report.name}")
        if video:
            z.write(video, f"demo_video/{video.name}")
    snap.unlink()
    print("written", out, f"({out.stat().st_size / 1e6:.0f} MB), commit {commit}")


main()
