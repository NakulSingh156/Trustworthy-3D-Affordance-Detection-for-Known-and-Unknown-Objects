"""2.5-D test: how much do the models lose on real single-camera partial views?

Every model here is trained on full shapes. 3D AffordanceNet ships 4 real
partial views per val shape (one side of the object only, 9,140 clouds) — this
is what a robot's depth camera actually sees. We report the same numbers as on
full shapes, before and after the closed-form prior-shift correction, so the
question "does over-confidence get worse when the model sees less?" has a
direct answer.

Usage:
    python scripts/11_eval_partial_views.py --models baseline_1024:baseline language_1024:language
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.constants import AFFORDANCES  # noqa: E402
from src.data.dataset import AffordanceDataset, collate  # noqa: E402
from src.models.load import load_model  # noqa: E402
from src.utils.metrics import summarise  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs"


@torch.no_grad()
def logits_on(model, split: str, num_points: int, limit: int, device: str):
    ds = AffordanceDataset(split, augment=False, num_points=num_points)
    if limit:  # stride, not prefix: the split is stored grouped by category
        keep = np.linspace(0, len(ds.index) - 1, limit).astype(int)
        ds.index = [ds.index[i] for i in keep]
        ds.categories = [ds.categories[i] for i in keep]
    L, G = [], []
    for b in DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate):
        o = model(b["xyz"].to(device))
        L.append((o["logit"] if isinstance(o, dict) else o).float().cpu().numpy())
        G.append(b["label"].numpy())
    return np.concatenate(L), np.concatenate(G)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="tag:kind ...")
    ap.add_argument("--splits", nargs="+", default=["val", "partial_val"])
    ap.add_argument("--num-points", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="0 = all clouds in the split")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    pf = np.load(OUT / "pos_fraction_train.npy")
    shift = np.log(np.clip((1 - pf) / np.maximum(pf, 1e-6), 1.0, 50.0)).reshape(1, 1, -1)
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))

    report = {}
    print(f"{'model':18s} {'split':12s} {'mIoU@0.5':>9s} {'mIoU@best':>10s} {'AUC':>7s} "
          f"{'ECE':>7s} {'ECE shifted':>12s}")
    for spec in args.models:
        tag, kind = spec.split(":")
        model, ep = load_model(tag, kind)
        model.to(args.device)
        report[tag] = {"epoch": ep}
        for split in args.splits:
            L, G = logits_on(model, split, args.num_points, args.limit, args.device)
            m = summarise(sig(L), G, AFFORDANCES)
            ms = summarise(sig(L - shift), G, AFFORDANCES)
            r = {"n": len(L), "mIoU": m["mIoU"], "mIoU_best_thr": m["mIoU_best_thr"],
                 "AUC": m["AUC"], "ECE": m["ECE"], "ECE_prior_shift": ms["ECE"],
                 "mIoU_best_thr_prior_shift": ms["mIoU_best_thr"]}
            report[tag][split] = r
            print(f"{tag:18s} {split:12s} {r['mIoU']:9.4f} {r['mIoU_best_thr']:10.4f} "
                  f"{r['AUC']:7.4f} {r['ECE']:7.4f} {r['ECE_prior_shift']:12.4f}", flush=True)
        del model

    print("\nfull -> partial (2.5-D) change:")
    for tag, r in report.items():
        if "val" in r and "partial_val" in r:
            a, b = r["val"], r["partial_val"]
            print(f"  {tag:18s} mIoU@best {a['mIoU_best_thr']:.4f} -> {b['mIoU_best_thr']:.4f}   "
                  f"ECE {a['ECE']:.4f} -> {b['ECE']:.4f}   "
                  f"ECE shifted {a['ECE_prior_shift']:.4f} -> {b['ECE_prior_shift']:.4f}")

    (OUT / "logs" / "partial_views.json").write_text(json.dumps(report, indent=2))
    print(f"\n[saved] {OUT/'logs'/'partial_views.json'}")


if __name__ == "__main__":
    main()
