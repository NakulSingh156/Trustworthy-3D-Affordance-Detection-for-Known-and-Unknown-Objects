"""Re-evaluate a saved checkpoint with a threshold sweep.

Why this exists: the baseline reports AUC 0.97 but mIoU 0.075 at a fixed 0.5
cut. That gap is miscalibration, not a bad model — pos_weight up to 50 inflates
every prediction. Published affordance numbers tune the threshold, so comparing
our IoU@0.5 against them would be unfair to us.

Runs on CPU by default so it does not contend with a training job on MPS.

Usage:
    python scripts/07_threshold_sweep.py --tag baseline_1024 --model baseline
    python scripts/07_threshold_sweep.py --tag twopath_1024  --model twopath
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
from src.data.constants import AFFORDANCES, AFFORDANCE_DISPLAY  # noqa: E402
from src.data.dataset import AffordanceDataset, collate  # noqa: E402
from src.utils.metrics import summarise, disagreement_error_auroc, risk_coverage  # noqa: E402

from src.models.load import load_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline_1024")
    ap.add_argument("--model", choices=["baseline", "twopath", "language", "vl"], default="baseline")
    ap.add_argument("--num-points", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="0 = full val")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, ep = load_model(args.tag, args.model)
    print(f"checkpoint: {args.tag} (epoch {ep})")
    model.to(device).eval()

    ds = AffordanceDataset("val", augment=False, num_points=args.num_points)
    if args.limit:
        ds.index = ds.index[:args.limit]
        ds.categories = ds.categories[:args.limit]
    ld = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    print(f"val shapes: {len(ds)} on {device}")

    preds, gts, dis = [], [], []
    with torch.no_grad():
        for i, b in enumerate(ld):
            o = model(b["xyz"].to(device))
            logit = o["logit"] if isinstance(o, dict) else o
            preds.append(torch.sigmoid(logit).cpu().numpy())
            if isinstance(o, dict):
                dis.append(model.disagreement(o["logit_a"], o["logit_b"]).cpu().numpy())
            gts.append(b["label"].numpy())
            if (i + 1) % 25 == 0:
                print(f"  {(i+1)*args.batch_size}/{len(ds)}", flush=True)

    P, G = np.concatenate(preds), np.concatenate(gts)
    m = summarise(P, G, AFFORDANCES)
    if dis:
        D = np.concatenate(dis)
        m["disagreement"] = float(D.mean())
        m["disagree_auroc"] = disagreement_error_auroc(P, G, D)
        m["risk_coverage"] = risk_coverage(P, G, 1.0 - D)
    (OUT / "logs" / f"{args.tag}_sweep.json").write_text(json.dumps(m, indent=2))

    print(f"\n  mIoU @0.5        {m['mIoU']:.4f}")
    print(f"  mIoU @best thr   {m['mIoU_best_thr']:.4f}   <-- comparable to published")
    print(f"  AUC              {m['AUC']:.4f}")
    print(f"  ECE              {m['ECE']:.4f}")
    gain = m["mIoU_best_thr"] / max(m["mIoU"], 1e-9)
    print(f"\n  threshold tuning alone multiplies mIoU by {gain:.1f}x — that gap IS the "
          f"miscalibration this project targets.")
    if dis:
        print(f"\n  mean disagreement   {m['disagreement']:.4f}")
        print(f"  DIS-AUROC           {m['disagree_auroc']:.4f}   "
              f"<-- does disagreement find the errors? (0.5 = noise)")
        rc = m["risk_coverage"]
        print("  risk-coverage (keep most-confident X%, error on that subset):")
        for cov, err in zip(rc["coverage"], rc["error"]):
            if abs(cov * 100 % 20) < 1e-6:
                print(f"    coverage {cov*100:5.0f}%   error {err:.4f}")
    print("\n  per-affordance:  IoU@0.5 -> IoU@best (at threshold)")
    for a in AFFORDANCES:
        pc = m["per_channel"][a]
        t = m["best_thresholds"][a]
        if pc["IoU"] is None or pc["IoU_best"] is None:
            continue   # channel absent from this val subset
        print(f"    {AFFORDANCE_DISPLAY[a]:12s} {pc['IoU']:.4f} -> {pc['IoU_best']:.4f} "
              f"(t={t:.2f})")


if __name__ == "__main__":
    main()
