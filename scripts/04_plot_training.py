"""Plot the training curve from a run's history JSON.

Usage:
    python scripts/04_plot_training.py --tag baseline_1024
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline_1024")
    args = ap.parse_args()

    hist_path = OUT / "logs" / f"{args.tag}_history.json"
    if not hist_path.exists():
        raise SystemExit(f"no history at {hist_path} — has training written an epoch yet?")
    hist = json.loads(hist_path.read_text())
    if not hist:
        raise SystemExit("history is empty — first epoch still running")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in hist]
    panels = [
        ("train_loss", "training loss", "#AF2318", False),
        ("mIoU", "val mIoU", "#15703F", True),
        ("AUC", "val AUC", "#1B5C8A", True),
        ("ECE", "val ECE  (lower = better calibrated)", "#C46A00", False),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.4))
    for ax, (key, title, col, hi_good) in zip(axes, panels):
        y = [h[key] for h in hist]
        ax.plot(ep, y, color=col, lw=2.0, marker="o", ms=3)
        best = max(y) if hi_good else min(y)
        bx = ep[y.index(best)]
        ax.axhline(best, color=col, ls=":", lw=1.2, alpha=0.6)
        ax.annotate(f"{best:.4f} @ep{bx}", (bx, best), textcoords="offset points",
                    xytext=(0, 8), fontsize=9, color=col, ha="center")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("epoch", fontsize=9)
        ax.grid(alpha=0.25, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    secs = sum(h["secs"] for h in hist) / 60
    fig.suptitle(f"{args.tag}  —  {len(hist)} epochs, {secs:.0f} min elapsed",
                 fontsize=12, y=1.04)
    fig.tight_layout()
    dest = OUT / "figures" / f"training_{args.tag}.png"
    fig.savefig(dest, dpi=140, bbox_inches="tight")
    print(f"[saved] {dest}")

    last = hist[-1]
    print(f"\nlatest epoch {last['epoch']}: loss {last['train_loss']:.4f} | "
          f"mIoU {last['mIoU']:.4f} | AUC {last['AUC']:.4f} | ECE {last['ECE']:.4f}")


if __name__ == "__main__":
    main()
