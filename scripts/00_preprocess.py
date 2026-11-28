"""Convert 3D AffordanceNet .pkl files into memory-mappable .npy arrays.

The raw pickles are 2.6 GB / 378 MB and expand further in RAM. Training against
them directly would eat most of a 16 GB machine, so we do this once:

    coords.npy   float32  [N, 2048, 3]
    labels.npy   float16  [N, 2048, 18]     soft scores in [0, 1]
    meta.json             shape ids, object category per shape, vocab order

float16 for labels is safe: they are soft scores in [0,1] where ~1e-3 precision
is far below annotation noise, and it halves a 2.5 GB array.

Usage:
    python scripts/00_preprocess.py --split train
    python scripts/00_preprocess.py --split val
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.constants import AFFORDANCES, NUM_AFFORDANCES, NUM_POINTS  # noqa: E402

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "AffordanceNet"
OUT = Path(__file__).resolve().parents[1] / "data" / "processed"

PKL = {
    "train": "full_shape_train_data.pkl",
    "val": "full_shape_val_data.pkl",
}

# The 2.5D split. Each shape carries 4 partial views (view_0 .. view_3), each a
# full 2048-point cloud of one side of the object with its own labels. These are
# REAL partial views, so they are the honest test set for the multi-view
# consistency work (I2) — synthetic camera views are for augmentation only.
PARTIAL_PKL = {
    "val": "partial_val_data.pkl",
    "train": "partial_train_data.pkl",   # 11 GB extracted — extract on demand
}
VIEWS_PER_SHAPE = 4


def preprocess(split: str) -> None:
    src = RAW / PKL[split]
    if not src.exists():
        raise FileNotFoundError(f"{src} not found — extract the zip first")

    print(f"[{split}] loading {src.name} ({src.stat().st_size / 1e9:.2f} GB) ...", flush=True)
    with open(src, "rb") as f:
        data = pickle.load(f)
    n = len(data)
    print(f"[{split}] {n} shapes", flush=True)

    dest = OUT / split
    dest.mkdir(parents=True, exist_ok=True)

    # Allocate on disk and fill incrementally so we never hold two copies.
    coords = np.lib.format.open_memmap(
        dest / "coords.npy", mode="w+", dtype=np.float32, shape=(n, NUM_POINTS, 3))
    labels = np.lib.format.open_memmap(
        dest / "labels.npy", mode="w+", dtype=np.float16, shape=(n, NUM_POINTS, NUM_AFFORDANCES))

    shape_ids: list[str] = []
    categories: list[str] = []

    for i, item in enumerate(data):
        shape_ids.append(item["shape_id"])
        categories.append(item["semantic class"])

        xyz = np.asarray(item["full_shape"]["coordinate"], dtype=np.float32)
        if xyz.shape != (NUM_POINTS, 3):
            raise ValueError(f"shape {i}: expected ({NUM_POINTS}, 3), got {xyz.shape}")
        coords[i] = xyz

        lab_dict = item["full_shape"]["label"]
        for c, aff in enumerate(AFFORDANCES):
            # (2048, 1) -> (2048,). Missing keys would be a dataset change; fail loudly.
            labels[i, :, c] = np.asarray(lab_dict[aff], dtype=np.float32).reshape(-1)

        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    coords.flush()
    labels.flush()
    del coords, labels, data

    meta = {
        "split": split,
        "num_shapes": n,
        "num_points": NUM_POINTS,
        "affordances": AFFORDANCES,
        "shape_ids": shape_ids,
        "categories": categories,
    }
    with open(dest / "meta.json", "w") as f:
        json.dump(meta, f)

    tot = sum(p.stat().st_size for p in dest.iterdir()) / 1e9
    print(f"[{split}] wrote {dest} ({tot:.2f} GB)\n", flush=True)


def preprocess_partial(split: str) -> None:
    """Flatten the 4 views per shape into a [N*4, 2048, ...] stack.

    `view_of` maps every row back to its source shape so multi-view variance
    can be computed per shape at eval time.
    """
    src = RAW / PARTIAL_PKL[split]
    if not src.exists():
        raise FileNotFoundError(
            f"{src} not found — extract it first:\n"
            f"    cd {RAW} && unzip -o partial.zip {PARTIAL_PKL[split]}")

    print(f"[partial/{split}] loading {src.name} ({src.stat().st_size / 1e9:.2f} GB) ...",
          flush=True)
    with open(src, "rb") as f:
        data = pickle.load(f)
    n_shapes = len(data)
    n_rows = n_shapes * VIEWS_PER_SHAPE
    print(f"[partial/{split}] {n_shapes} shapes x {VIEWS_PER_SHAPE} views = {n_rows} clouds",
          flush=True)

    dest = OUT / f"partial_{split}"
    dest.mkdir(parents=True, exist_ok=True)
    coords = np.lib.format.open_memmap(
        dest / "coords.npy", mode="w+", dtype=np.float32, shape=(n_rows, NUM_POINTS, 3))
    labels = np.lib.format.open_memmap(
        dest / "labels.npy", mode="w+", dtype=np.float16,
        shape=(n_rows, NUM_POINTS, NUM_AFFORDANCES))

    shape_ids: list[str] = []
    categories: list[str] = []
    view_of: list[int] = []     # row -> shape ordinal
    view_idx: list[int] = []    # row -> which view

    r = 0
    for si, item in enumerate(data):
        views = item["partial"]
        for vi in range(VIEWS_PER_SHAPE):
            v = views[f"view_{vi}"]
            xyz = np.asarray(v["coordinate"], dtype=np.float32)
            if xyz.shape != (NUM_POINTS, 3):
                raise ValueError(f"shape {si} view {vi}: got {xyz.shape}")
            coords[r] = xyz
            for c, aff in enumerate(AFFORDANCES):
                labels[r, :, c] = np.asarray(v["label"][aff], dtype=np.float32).reshape(-1)
            shape_ids.append(item["shape_id"])
            categories.append(item["semantic class"])
            view_of.append(si)
            view_idx.append(vi)
            r += 1
        if (si + 1) % 500 == 0:
            print(f"  {si + 1}/{n_shapes} shapes", flush=True)

    coords.flush(); labels.flush()
    del coords, labels, data

    meta = {
        "split": f"partial_{split}", "num_shapes": n_shapes, "num_rows": n_rows,
        "views_per_shape": VIEWS_PER_SHAPE, "num_points": NUM_POINTS,
        "affordances": AFFORDANCES, "shape_ids": shape_ids, "categories": categories,
        "view_of": view_of, "view_idx": view_idx,
    }
    with open(dest / "meta.json", "w") as f:
        json.dump(meta, f)
    tot = sum(p.stat().st_size for p in dest.iterdir()) / 1e9
    print(f"[partial/{split}] wrote {dest} ({tot:.2f} GB)\n", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "all"], default="all")
    ap.add_argument("--partial", action="store_true",
                    help="process the 2.5D partial-view split instead of full-shape")
    args = ap.parse_args()
    splits = ["train", "val"] if args.split == "all" else [args.split]
    for s in splits:
        (preprocess_partial if args.partial else preprocess)(s)
