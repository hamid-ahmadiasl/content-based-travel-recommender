"""Download the cleaned Nevada subset from this repo's GitHub Release (tag data-v1).

Needs the GitHub CLI (gh) while the repository is private; once public, plain HTTPS works too.
"""
import argparse
import shutil
import subprocess
import urllib.request
from pathlib import Path

REPO = "hamid-ahmadiasl/content-based-travel-recommender"
TAG = "data-v1"
FILES = ["ratings.csv.gz", "items.csv.gz"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if shutil.which("gh"):
        subprocess.run(["gh", "release", "download", TAG, "-R", REPO, "-D", str(out), "--clobber",
                        *sum([["-p", f] for f in FILES], [])], check=True)
    else:
        for f in FILES:
            urllib.request.urlretrieve(f"https://github.com/{REPO}/releases/download/{TAG}/{f}", out / f)
    print("saved to", out)


if __name__ == "__main__":
    main()
