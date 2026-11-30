"""Render point clouds with their affordance regions coloured in.

Produces one PNG per requested object category: the shape seen from a fixed
viewpoint, one panel per active affordance, points coloured by soft score.

This is the sanity check that the preprocessing is correct — if the grasp
region on a mug does not land on the handle, something upstream is wrong.

Usage:
    python scripts/02_visualise.py --split val --categories Mug Knife Bottle
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.constants import AFFORDANCES, AFFORDANCE_DISPLAY, SHAPE_ACTIVE_THRESHOLD  # noqa: E402
from src.data.dataset import AffordanceDataset  # noqa: E402

OUTD = Path(__file__).resolve().parents[1] / "outputs" / "figures"


def project(xyz: np.ndarray, elev: float = 22.0, azim: float = 40.0) -> np.ndarray:
    """Simple orthographic projection to 2D so we don't need a 3D renderer."""
    e, a = np.deg2rad(elev), np.deg2rad(azim)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    p = xyz @ Rz.T @ Rx.T
    return p


def render(sample: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xyz = sample["xyz"].numpy()
    lab = sample["label"].numpy()                      # [2048, 18]
    active = [c for c in range(lab.shape[1]) if lab[:, c].max() > SHAPE_ACTIVE_THRESHOLD]
    if not active:
        return

    p = project(xyz)
    x, y, depth = p[:, 0], p[:, 2], p[:, 1]
    order = np.argsort(depth)                          # painter's algorithm

    n = len(active) + 1
    plt.rcParams.update({"font.family": "Times New Roman"})
    fig, axes = plt.subplots(1, n, figsize=(1.6 * n, 1.55))   # print size: fonts below are page sizes
    if n == 1:
        axes = [axes]

    axes[0].scatter(x[order], y[order], s=1.5, c="#b8c2cc", linewidths=0)
    axes[0].set_title(f"{sample['category']}\n(geometry)", fontsize=10)

    for ax, c in zip(axes[1:], active):
        s = lab[:, c]
        ax.scatter(x[order], y[order], s=1.5, c="#dfe4e8", linewidths=0)
        hot = s > 0.1
        if hot.any():
            oh = order[hot[order]]
            ax.scatter(x[oh], y[oh], s=3, c=s[oh], cmap="autumn_r", vmin=0, vmax=1, linewidths=0)
        ax.set_title(f"{AFFORDANCE_DISPLAY[AFFORDANCES[c]]}\n{100*(s>0.5).mean():.1f}% of points",
                     fontsize=10)

    for ax in axes:
        ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {out.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--categories", nargs="+", default=["Mug", "Knife", "Bottle", "Chair"])
    ap.add_argument("--per-category", type=int, default=1)
    args = ap.parse_args()

    OUTD.mkdir(parents=True, exist_ok=True)
    for cat in args.categories:
        ds = AffordanceDataset(args.split, include_categories=[cat])
        if len(ds) == 0:
            print(f"[warn] no shapes for category {cat}")
            continue
        print(f"{cat}: {len(ds)} shapes in {args.split}")
        for k in range(min(args.per_category, len(ds))):
            render(ds[k], OUTD / f"sample_{cat}_{k}.png")


if __name__ == "__main__":
    main()
