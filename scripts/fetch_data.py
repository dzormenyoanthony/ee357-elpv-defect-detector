"""Clone the ELPV dataset (pinned commit) into data/raw/elpv-dataset.

    python scripts/fetch_data.py
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elpv import config  # noqa: E402


def main():
    dest = config.ELPV_DIR
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", config.ELPV_REPO_URL, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", config.ELPV_COMMIT], check=True)
    n = len(list((config.ELPV_DATA_DIR / "images").glob("*.png")))
    print(f"ELPV at {dest} (commit {config.ELPV_COMMIT[:7]}): {n} images")


if __name__ == "__main__":
    main()
