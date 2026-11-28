"""Step 3 — post-hoc calibration: which correction actually fixes the model?

The models are systematically over-confident: every channel's optimal threshold
sits at 0.70-0.95, mIoU@0.5 is 2.7x below mIoU@best, and precision on proposed
actions is ~6%. Temperature scaling is the standard fix — divide the logits by
a scalar T fitted on held-out data. It cannot change the ranking (so AUC is
untouched by construction) but it can fix WHERE the probabilities sit.

Variants compared:
    temp-global   one T for all 18 affordances           z / T
    temp-channel  one T per affordance                    z / T_c
    prior-shift   CLOSED FORM, no fitting                 z - log(w_c)
    platt         per-affordance scale AND shift          a_c * z + b_c

Why prior-shift: training uses BCE with pos_weight w_c. The minimiser of
weighted BCE satisfies p/(1-p) = w_c * q/(1-q), i.e. the learned logit is the
calibrated logit SHIFTED UP by exactly log(w_c). Temperature only rescales —
it keeps the sign of every logit, so it cannot move a single point across the
0.5 line and mIoU@0.5 is unchanged by construction. If the miscalibration is
the predicted shift, subtracting log(w_c) should close the 0.5-vs-best gap
with zero data. (Logit adjustment, Menon et al., ICLR 2021, for classification.)

Protocol: the val set is stored grouped by category, so a first-half/second-
half split puts different objects on each side. We split by alternating shapes
(even -> fit, odd -> test) over the FULL val set, so both halves cover all 23
categories. Labels are binarised at 0.5 for fitting, matching how ECE scores.

Usage:
    python scripts/09_posthoc_calibration.py --tag baseline_1024 --model baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.constants import AFFORDANCES, AFFORDANCE_DISPLAY  # noqa: E402
from src.data.dataset import AffordanceDataset, collate  # noqa: E402
from src.utils.metrics import summarise  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


from src.models.load import load_model  # noqa: E402,F401


@torch.no_grad()
def collect_logits(model, limit: int, num_points: int, device: str = "cpu"):
    ds = AffordanceDataset("val", augment=False, num_points=num_points)
    if limit:
        ds.index = ds.index[:limit]
        ds.categories = ds.categories[:limit]
    L, G = [], []
    for b in DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate):
        o = model(b["xyz"].to(device))
        L.append((o["logit"] if isinstance(o, dict) else o).float().cpu().numpy())
        G.append(b["label"].numpy())
    return np.concatenate(L), np.concatenate(G)


def _fit(logits: np.ndarray, gt: np.ndarray, n_scale: int, n_shift: int,
         iters: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Fit z -> z * exp(s) + b by BCE on binarised labels. Returns (scale, shift)
    broadcast to [C]. exp(s) keeps the scale positive (ranking preserved)."""
    C = logits.shape[-1]
    x = torch.from_numpy(logits.reshape(-1, C)).float()
    y = (torch.from_numpy(gt.reshape(-1, C)) > 0.5).float()
    s = torch.zeros(n_scale, requires_grad=True)
    params = [s]
    b = torch.zeros(max(n_shift, 1), requires_grad=n_shift > 0)
    if n_shift:
        params.append(b)
    opt = torch.optim.LBFGS(params, lr=0.1, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x * s.exp() + b, y)
        loss.backward()
        return loss

    opt.step(closure)
    sc = np.broadcast_to(s.exp().detach().numpy(), (C,)).copy()
    sh = np.broadcast_to(b.detach().numpy(), (C,)).copy()
    return sc, sh


def pos_weight_from_train(cap: float) -> np.ndarray:
    pf = np.load(OUT / "pos_fraction_train.npy")
    return np.clip((1 - pf) / np.maximum(pf, 1e-6), 1.0, cap)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline_1024")
    ap.add_argument("--model", choices=["baseline", "twopath", "language", "vl"], default="baseline")
    ap.add_argument("--num-points", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="0 = full val set")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, ep = load_model(args.tag, args.model)
    print(f"{args.tag} (epoch {ep}) — collecting logits ...", flush=True)
    model.to(args.device)
    L, G = collect_logits(model, args.limit, args.num_points, args.device)

    Lc, Gc, Lt, Gt = L[0::2], G[0::2], L[1::2], G[1::2]
    print(f"fit {len(Lc)} shapes | test {len(Lt)} shapes (alternating, all categories)\n")

    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    keys = ("ECE", "mIoU", "mIoU_best_thr", "AUC")
    C = L.shape[-1]
    w = pos_weight_from_train(cap=50.0)

    variants = {"uncalibrated": (np.ones(C), np.zeros(C))}
    variants["temp-global"] = _fit(Lc, Gc, n_scale=1, n_shift=0)
    variants["temp-channel"] = _fit(Lc, Gc, n_scale=C, n_shift=0)
    variants["prior-shift"] = (np.ones(C), -np.log(w))
    variants["platt"] = _fit(Lc, Gc, n_scale=C, n_shift=C)

    results = {}
    for name, (sc, sh) in variants.items():
        m = summarise(sig(Lt * sc.reshape(1, 1, -1) + sh.reshape(1, 1, -1)), Gt, AFFORDANCES)
        results[name] = {k: m[k] for k in keys}
        results[name]["scale"] = dict(zip(AFFORDANCES, map(float, sc)))
        results[name]["shift"] = dict(zip(AFFORDANCES, map(float, sh)))
        results[name]["best_thresholds"] = m["best_thresholds"]

    print(f"{'variant':14s} {'ECE':>8s} {'mIoU@0.5':>9s} {'mIoU@best':>10s} {'AUC':>8s}")
    for k, r in results.items():
        print(f"{k:14s} {r['ECE']:8.4f} {r['mIoU']:9.4f} {r['mIoU_best_thr']:10.4f} "
              f"{r['AUC']:8.4f}")

    u, ps = results["uncalibrated"], results["prior-shift"]
    print(f"\n  0.5-vs-best gap: uncalibrated {u['mIoU_best_thr']/max(u['mIoU'],1e-9):.2f}x"
          f"  ->  prior-shift {ps['mIoU_best_thr']/max(ps['mIoU'],1e-9):.2f}x")
    print("  AUC is unchanged by construction — monotone maps cannot reorder points.")

    print(f"\n  {'affordance':12s} {'log w (predicted)':>18s} {'platt shift (fitted)':>21s}"
          f" {'platt scale':>12s} {'best thr after shift':>21s}")
    pl = results["platt"]
    for i, a in enumerate(AFFORDANCES):
        thr = ps["best_thresholds"][a]
        print(f"  {AFFORDANCE_DISPLAY[a]:12s} {np.log(w[i]):18.2f} {pl['shift'][a]:21.2f}"
              f" {pl['scale'][a]:12.2f} {'n/a' if thr is None else f'{thr:.2f}':>21s}")

    (OUT / "logs" / f"{args.tag}_calibration.json").write_text(json.dumps(results, indent=2))
    print(f"\n[saved] {OUT/'logs'/f'{args.tag}_calibration.json'}")


if __name__ == "__main__":
    main()
