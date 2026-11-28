"""Dataset statistics for 3D AffordanceNet.

This is not busywork — three decisions depend on these numbers:

  1. Which object categories can be held out for the few-shot stage.
     A category with 6 shapes cannot support a trustworthy test set.
  2. Class weighting for training. The affordance channels are wildly
     imbalanced and a plain BCE will just predict zeros.
  3. Which affordance/category pairs actually co-occur, which bounds what
     "unseen combination" can even mean.

Usage:
    python scripts/01_dataset_stats.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.constants import (  # noqa: E402
    AFFORDANCES, AFFORDANCE_DISPLAY, ACTIVE_THRESHOLD, SHAPE_ACTIVE_THRESHOLD,
)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUTD = ROOT / "outputs"


def load(split: str):
    d = PROC / split
    labels = np.load(d / "labels.npy", mmap_mode="r")
    meta = json.loads((d / "meta.json").read_text())
    return labels, meta


def analyse(split: str) -> dict:
    labels, meta = load(split)
    n = labels.shape[0]
    cats = meta["categories"]

    # Per-shape: which affordances carry any real mass, and how many points.
    shape_has = np.zeros((n, len(AFFORDANCES)), dtype=bool)
    point_frac = np.zeros((n, len(AFFORDANCES)), dtype=np.float32)

    CH = 512  # chunk so we never materialise the whole float16 array
    for s in range(0, n, CH):
        blk = np.asarray(labels[s:s + CH], dtype=np.float32)   # [b, 2048, 18]
        shape_has[s:s + CH] = (blk > SHAPE_ACTIVE_THRESHOLD).any(axis=1)
        point_frac[s:s + CH] = (blk > ACTIVE_THRESHOLD).mean(axis=1)

    cat_counts = Counter(cats)
    aff_shape_counts = shape_has.sum(axis=0)
    # Mean fraction of points carrying the affordance, over shapes that have it.
    aff_point_frac = np.array([
        point_frac[shape_has[:, c], c].mean() if shape_has[:, c].any() else 0.0
        for c in range(len(AFFORDANCES))
    ])
    affs_per_shape = shape_has.sum(axis=1)

    # affordance x category co-occurrence
    cooc = defaultdict(lambda: np.zeros(len(AFFORDANCES), dtype=int))
    for i, cat in enumerate(cats):
        cooc[cat] += shape_has[i]

    return dict(
        split=split, n=n, cat_counts=cat_counts, aff_shape_counts=aff_shape_counts,
        aff_point_frac=aff_point_frac, affs_per_shape=affs_per_shape, cooc=dict(cooc),
    )


def report(r: dict) -> list[str]:
    L: list[str] = []
    w = L.append
    n = r["n"]
    w(f"\n{'=' * 78}\n  SPLIT: {r['split']}   |   {n} shapes\n{'=' * 78}")

    w(f"\n--- affordances: how many shapes carry each (of {n}) ---")
    order = np.argsort(-r["aff_shape_counts"])
    for c in order:
        cnt = r["aff_shape_counts"][c]
        pct = 100 * cnt / n
        frac = 100 * r["aff_point_frac"][c]
        bar = "#" * int(pct / 2)
        w(f"  {AFFORDANCE_DISPLAY[AFFORDANCES[c]]:12s} {cnt:6d}  {pct:5.1f}%  "
          f"| avg {frac:4.1f}% of points  {bar}")

    w(f"\n--- affordances per shape ---")
    aps = r["affs_per_shape"]
    w(f"  mean {aps.mean():.2f}   median {np.median(aps):.0f}   "
      f"min {aps.min()}   max {aps.max()}")
    w(f"  shapes with 0 active affordances: {(aps == 0).sum()}")

    w(f"\n--- object categories ---")
    for cat, cnt in r["cat_counts"].most_common():
        pct = 100 * cnt / n
        flag = ""
        if cnt < 30:
            flag = "   <-- TOO SMALL to hold out as a test category"
        elif cnt < 80:
            flag = "   <-- small; wide error bars"
        w(f"  {cat:18s} {cnt:6d}  {pct:5.1f}%{flag}")

    return L


def main() -> None:
    OUTD.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    results = {}

    for split in ("train", "val"):
        if not (PROC / split / "labels.npy").exists():
            lines.append(f"\n[skip] {split}: not preprocessed yet")
            continue
        r = analyse(split)
        results[split] = r
        lines += report(r)

    # Cross-split verdict on which categories can be held out.
    if "train" in results and "val" in results:
        lines.append(f"\n{'=' * 78}\n  HELD-OUT CATEGORY SHORTLIST (few-shot stage)\n{'=' * 78}")
        tr, va = results["train"]["cat_counts"], results["val"]["cat_counts"]
        rows = []
        for cat in sorted(set(tr) | set(va)):
            rows.append((tr.get(cat, 0), va.get(cat, 0), cat))
        rows.sort(reverse=True)
        lines.append(f"  {'category':18s} {'train':>7s} {'val':>7s}   verdict")
        for t, v, cat in rows:
            if t >= 150 and v >= 40:
                verdict = "GOOD candidate — enough to learn from and test on"
            elif t >= 60 and v >= 15:
                verdict = "usable, report wide error bars"
            else:
                verdict = "too small — keep in base set"
            lines.append(f"  {cat:18s} {t:7d} {v:7d}   {verdict}")

    txt = "\n".join(lines)
    print(txt)
    (OUTD / "dataset_stats.txt").write_text(txt)
    print(f"\n[saved] {OUTD / 'dataset_stats.txt'}")

    # Machine-readable for later scripts.
    if results:
        js = {
            s: {
                "n": r["n"],
                "categories": dict(r["cat_counts"]),
                "affordance_shape_counts": {
                    AFFORDANCES[c]: int(r["aff_shape_counts"][c]) for c in range(len(AFFORDANCES))
                },
                "affordance_point_fraction": {
                    AFFORDANCES[c]: float(r["aff_point_frac"][c]) for c in range(len(AFFORDANCES))
                },
            }
            for s, r in results.items()
        }
        (OUTD / "dataset_stats.json").write_text(json.dumps(js, indent=2))
        print(f"[saved] {OUTD / 'dataset_stats.json'}")


if __name__ == "__main__":
    main()
