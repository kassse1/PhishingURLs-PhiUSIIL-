"""Download PhiUSIIL (UCI id 967) to data/raw/ and verify its checksum.

    python scripts/download_data.py
    python scripts/download_data.py --csv /path/to/PhiUSIIL_Phishing_URL_Dataset.csv  # manual copy

Source: Prasad & Chandra (2024), "PhiUSIIL: A diverse security profile empowered phishing
URL detection framework based on similarity index and incremental learning",
Computers & Security 136. https://archive.ics.uci.edu/dataset/967
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
# SHA-256 of the CSV used to produce the committed reports (235,795 rows x 56 columns).
EXPECTED_SHA256 = "a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    print(f"downloading {UCI_ZIP} ...")
    with urllib.request.urlopen(UCI_ZIP, timeout=120) as r:
        payload = r.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        DEST.parent.mkdir(parents=True, exist_ok=True)
        with z.open(name) as src, open(DEST, "wb") as dst:
            shutil.copyfileobj(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="use an already downloaded CSV instead of UCI")
    a = ap.parse_args()
    if a.csv:
        DEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(a.csv, DEST)
    elif not DEST.exists():
        download()
    digest = sha256(DEST)
    if digest == EXPECTED_SHA256:
        print(f"OK {DEST} sha256={digest}")
    else:
        print(f"WARNING: sha256 {digest} differs from the version used for the reports "
              f"({EXPECTED_SHA256}). Schema is still validated at load time.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
