"""Can trust on NEW objects be repaired by correcting action frequencies? (No.)

Hypothesis tested 14 Oct 2026: the offset fix is honest for the action
frequencies seen in training; new objects and single views have different
frequencies, so moving the scores to the target frequency (label-shift
correction) should restore trust. Two ways to get the target frequency:

  A. EM on the model's own unlabelled predictions, per cloud
     (Saerens et al., Neural Computation 2002)
  B. per-object frequency matching from k labelled examples: choose a bias per
     action so the model's mean score on the examples equals their real frequency

Both rest on one assumption: on a new object the model's scores are still
right for the training frequencies, and only the frequencies changed. The
diagnostic below checks that assumption directly — per action, the real
frequency on the new objects vs the model's mean calibrated score vs what EM
converges to. Then B is scored against the offset fix and Platt (fitted on
known objects) with the trust suite.

Base models only (k = 0 adaptation), so the k examples are genuinely unseen.

Usage:
    python scripts/15_label_shift_tests.py
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.data.constants import AFFORDANCES  # noqa: E402
from src.data.dataset import AffordanceDataset  # noqa: E402
from src.models.load import load_model  # noqa: E402
from src.utils.trust import (apply_affine, em_label_shift, fit_affine, offset_fix,  # noqa: E402
                             sigmoid, trust_report)

fs = importlib.import_module("13_few_shot")
OUT = ROOT / "outputs"
HELD = ["Knife", "Mug", "Bowl", "Bottle"]


def match_bias(L: np.ndarray, G: np.ndarray, w: np.ndarray, iters: int = 60) -> np.ndarray:
    """Per-action bias b with mean sigmoid(z - log w + b) over the examples equal
    to their real (add-one smoothed) frequency. Bisection."""
    z = L.reshape(-1, L.shape[-1]) - np.log(w)
    y = G.reshape(-1, G.shape[-1]) > 0.5
    target = (y.sum(0) + 1) / (y.shape[0] + 2)
    lo, hi = np.full(z.shape[1], -20.0), np.full(z.shape[1], 20.0)
    for _ in range(iters):
        mid = (lo + hi) / 2
        below = sigmoid(z + mid).mean(0) < target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return (lo + hi) / 2


def main() -> None:
    ap = argparse.ArgumentParser(description="Label-shift corrections vs trust on new objects (base models).")
    ap.add_argument("--device", default="mps" if __import__("torch").backends.mps.is_available() else "cpu")
    device = ap.parse_args().device
    pf = np.load(OUT / "pos_fraction_train.npy")
    w = np.clip((1 - pf) / np.maximum(pf, 1e-6), 1.0, 50.0)
    report: dict = {}
    for tag, kind in (("baseline_base", "baseline"), ("language_base", "language")):
        model, _ = load_model(tag, kind)
        model.to(device)
        test = {name: fs.logits_of(model, fs.materialise(AffordanceDataset(split, num_points=1024,
                                                                           include_categories=HELD)), device)
                for name, split in (("full_3d", "val"), ("single_view", "partial_val"))}
        known = AffordanceDataset("val", num_points=1024, exclude_categories=HELD)
        Lk, Gk, _ = fs.logits_of(model, fs.materialise(known, np.linspace(0, len(known) - 1, 300).astype(int)),
                                 device)
        pa, pb = fit_affine(Lk, Gk, per_channel_scale=True, shift=True)
        report[tag] = {"diagnostic": {}, "frequency_matching": {}}

        # --- A: does the label-shift assumption hold? (full 3D new objects)
        L, G, _ = test["full_3d"]
        off = offset_fix(L, w)
        _, pi = em_label_shift(off, pf, per_cloud=True)
        print(f"\n=== {kind}: real frequency vs model's mean calibrated score vs EM estimate (new objects)")
        for c, a in enumerate(AFFORDANCES):
            real = float((G[..., c] > 0.5).mean())
            if real < 1e-3:
                continue
            row = {"real": real, "mean_score": float(off[..., c].mean()), "em": float(pi[:, 0, c].mean())}
            report[tag]["diagnostic"][a] = row
            print(f"  {a:11s} real {row['real']:.4f}   model mean {row['mean_score']:.4f} "
                  f"({row['mean_score'] / row['real']:.1f}x)   EM {row['em']:.4f}")
        em_tr = trust_report(em_label_shift(off, pf, per_cloud=True)[0], G)
        report[tag]["em_cloud_full_3d"] = {k: em_tr[k] for k in ("ece", "nll", "promise_gap")}
        print(f"  EM per cloud: ECE {em_tr['ece']:.4f}  promise gap {em_tr['promise_gap']}")

        # --- B: frequency matching from k labelled examples
        print(f"=== {kind}: frequency matching from k examples (ECE / promise gap / NLL)")
        for k in (1, 5, 20):
            ex = AffordanceDataset("train", num_points=1024, include_categories=HELD, max_per_category=k, seed=0)
            Le, Ge, Ce = fs.logits_of(model, fs.materialise(ex), device)
            bias = {c: match_bias(Le[Ce == c], Ge[Ce == c], w) for c in HELD}
            for name, (L, G, C) in test.items():
                B = np.stack([bias[c] for c in C])[:, None, :]
                rows = {"offset_fix": trust_report(offset_fix(L, w), G),
                        "platt_known": trust_report(apply_affine(L, pa, pb), G),
                        "frequency_match_k": trust_report(sigmoid(L - np.log(w) + B), G)}
                report[tag]["frequency_matching"][f"k{k}_{name}"] = {
                    v: {m: r[m] for m in ("ece", "nll", "promise_gap")} for v, r in rows.items()}
                cells = "  ".join(f"{v} {r['ece']:.4f}/{(r['promise_gap'] or float('nan')):.3f}/{r['nll']:.4f}"
                                  for v, r in rows.items())
                print(f"  k={k:2d} {name:11s} {cells}")
        del model
    (OUT / "logs" / "label_shift_tests.json").write_text(json.dumps(report, indent=2))
    print(f"\n[saved] {OUT / 'logs' / 'label_shift_tests.json'}")


if __name__ == "__main__":
    main()
