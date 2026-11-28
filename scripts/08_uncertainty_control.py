"""PRIORITY 1 — the control experiment that decides whether this project stands.

Claim under test: path disagreement identifies the model's false positives.
We measured AUROC 0.81 on the action set. But a reviewer's first question is
the obvious one:

    "Does the model's OWN predicted probability do just as well?"

If plain confidence scores 0.80 too, the second path buys nothing and the whole
architecture is unnecessary. So we pit disagreement against every cheap
single-model uncertainty signal on exactly the same points:

    disagreement   |P_A - P_B|               (ours, two-path only)
    low-prob       1 - p                     (the obvious baseline)
    entropy        -p log p - (1-p) log(1-p)
    margin         -(p - threshold)          (how marginal the decision is)

All are scored as predictors of "this proposed action is a false positive",
restricted to points the model actually acts on (p > per-channel best
threshold). That restriction matters: globally the signal is confounded by the
99.8% negative rate — see metrics.disagreement_auroc_on_actions.

We also fit a logistic model on [disagreement, p] to ask whether disagreement
adds anything ON TOP of confidence, which is the fair version of the question.

Usage:
    python scripts/08_uncertainty_control.py --limit 800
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
from src.utils.metrics import _rank_auc, best_threshold_iou  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


from src.models.load import load_model  # noqa: E402,F401


@torch.no_grad()
def collect(model, kind: str, limit: int, num_points: int):
    ds = AffordanceDataset("val", augment=False, num_points=num_points)
    if limit:
        ds.index = ds.index[:limit]
        ds.categories = ds.categories[:limit]
    P, G, D = [], [], []
    for b in DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate):
        o = model(b["xyz"])
        logit = o["logit"] if isinstance(o, dict) else o
        P.append(torch.sigmoid(logit).numpy())
        G.append(b["label"].numpy())
        if kind == "twopath":
            D.append(model.disagreement(o["logit_a"], o["logit_b"]).numpy())
    return (np.concatenate(P), np.concatenate(G),
            np.concatenate(D) if D else None, len(ds))


def analyse(P: np.ndarray, G: np.ndarray, D: np.ndarray | None) -> dict:
    thr, _ = best_threshold_iou(P, G)
    thr = np.where(np.isnan(thr), 0.5, thr)

    p = P.reshape(-1, P.shape[-1])
    g = G.reshape(-1, G.shape[-1])
    t = np.broadcast_to(thr.reshape(1, -1), p.shape)

    acted = (p > t).reshape(-1)
    wrong = ((p > t) & (g <= 0.5)).reshape(-1)[acted]
    pv = p.reshape(-1)[acted]
    tv = t.reshape(-1)[acted]

    eps = 1e-7
    pc = np.clip(pv, eps, 1 - eps)
    signals = {
        "low-prob   (1-p)": 1.0 - pv,
        "entropy": -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc)),
        "margin     -(p-t)": -(pv - tv),
    }
    if D is not None:
        signals["disagreement"] = D.reshape(-1)[acted]

    res = {"n_actions": int(acted.sum()), "precision": float(1.0 - wrong.mean()),
           "auroc": {}}
    for name, s in signals.items():
        res["auroc"][name] = _rank_auc(s, wrong)

    # Does disagreement add anything ON TOP of confidence?
    if D is not None:
        from sklearn.linear_model import LogisticRegression
        rng = np.random.default_rng(0)
        n = len(wrong)
        sel = rng.choice(n, min(n, 300_000), replace=False)
        y = wrong[sel]
        feats = {
            "p only": np.c_[pv[sel]],
            "disagreement only": np.c_[signals["disagreement"][sel]],
            "p + disagreement": np.c_[pv[sel], signals["disagreement"][sel]],
        }
        half = len(sel) // 2
        res["combined"] = {}
        for name, X in feats.items():
            if y[:half].all() or not y[:half].any():
                continue
            lr = LogisticRegression(max_iter=1000).fit(X[:half], y[:half])
            res["combined"][name] = _rank_auc(lr.predict_proba(X[half:])[:, 1], y[half:])
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--num-points", type=int, default=1024)
    ap.add_argument("--models", nargs="+",
                    default=["baseline_1024:baseline", "twopath_1024:twopath"])
    args = ap.parse_args()

    report: dict = {}
    for spec in args.models:
        tag, kind = spec.split(":")
        ckpt = OUT / "checkpoints" / f"{tag}_best.pt"
        if not ckpt.exists():
            print(f"[skip] {tag}: no checkpoint yet")
            continue
        model, ep = load_model(tag, kind)
        P, G, D, n = collect(model, kind, args.limit, args.num_points)
        r = analyse(P, G, D)
        r["epoch"], r["kind"] = ep, kind
        report[tag] = r

        print(f"\n{'='*66}\n  {tag}   (epoch {ep}, {n} val shapes)\n{'='*66}")
        print(f"  proposed actions: {r['n_actions']:,}   precision: {r['precision']:.4f}")
        print("\n  AUROC for predicting a FALSE POSITIVE among proposed actions")
        print("  (0.5 = useless; higher = better at spotting the model's own errors)")
        for name, v in sorted(r["auroc"].items(), key=lambda kv: -kv[1]):
            star = "  <-- OURS" if "disagree" in name else ""
            print(f"    {name:20s} {v:.4f}{star}")
        if "combined" in r:
            print("\n  logistic probe (held-out half) — does disagreement ADD to confidence?")
            for name, v in r["combined"].items():
                print(f"    {name:20s} {v:.4f}")

    (OUT / "logs" / "uncertainty_control.json").write_text(json.dumps(report, indent=2))
    print(f"\n[saved] {OUT/'logs'/'uncertainty_control.json'}")

    if len(report) == 2 and "twopath_1024" in report:
        tp = report["twopath_1024"]
        dis = tp["auroc"].get("disagreement", float("nan"))
        best_single = max(v for k, v in tp["auroc"].items() if "disagree" not in k)
        print(f"\n{'='*66}\n  VERDICT\n{'='*66}")
        print(f"  disagreement            {dis:.4f}")
        print(f"  best single-model signal {best_single:.4f}")
        if dis > best_single + 0.02:
            print("  -> disagreement WINS. The second path earns its place.")
        elif dis > best_single - 0.02:
            print("  -> TIE. Confidence does the same job; the architecture needs")
            print("     a stronger justification than this metric alone.")
        else:
            print("  -> disagreement LOSES to plain confidence. Rethink the claim.")


if __name__ == "__main__":
    main()
