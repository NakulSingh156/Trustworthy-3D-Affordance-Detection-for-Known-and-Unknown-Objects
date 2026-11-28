"""Fetch the 13 ModelNet40 test meshes used as unknown objects in the demo and the report.

ModelNet40 (Wu et al., CVPR 2015) is not redistributed here. This script downloads the official
archive once (about 2 GB) into data/raw/modelnet40/ and extracts only the meshes we use.
scripts/22_modelnet_hard.py reads the other 72 meshes directly from the same archive.

    python scripts/get_modelnet_demo.py            # download if needed, then extract
    python scripts/get_modelnet_demo.py --no-download   # archive already in place
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw" / "modelnet40"
ZIP = DEST / "ModelNet40.zip"
URL = "http://modelnet.cs.princeton.edu/ModelNet40.zip"
DEMO = ["bench_0175", "cup_0091", "guitar_0176", "guitar_0224", "lamp_0139", "stool_0099", "toilet_0420"]
DEMO_EXTRA = ["bottle_0340", "bottle_0360", "bowl_0074", "cup_0099", "laptop_0168", "vase_0480"]


def download() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL} -> {ZIP} (about 2 GB)")

    def hook(blocks, size, total):
        if total > 0 and blocks % 2000 == 0:
            sys.stdout.write(f"\r  {min(blocks * size / total, 1):.0%}"); sys.stdout.flush()
    urllib.request.urlretrieve(URL, ZIP, hook)
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    if not ZIP.exists():
        if args.no_download:
            sys.exit(f"{ZIP} not found")
        download()
    with zipfile.ZipFile(ZIP) as z:
        for folder, names in (("demo", DEMO), ("demo_extra", DEMO_EXTRA)):
            out = DEST / folder
            out.mkdir(parents=True, exist_ok=True)
            for n in names:
                cls = n.rsplit("_", 1)[0]
                (out / f"{n}.off").write_bytes(z.read(f"ModelNet40/{cls}/test/{n}.off"))
                print(f"  {folder}/{n}.off")
    print("done")


if __name__ == "__main__":
    main()
