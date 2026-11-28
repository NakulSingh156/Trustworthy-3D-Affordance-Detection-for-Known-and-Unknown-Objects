"""The main results table: how trustworthy is each model, and what fixes it?

For every model, on full 3D shapes and on real 2.5-D single-camera views, the
full trust suite (src/utils/trust.py) for four versions of the scores:

    as_trained    the raw scores
    temperature   one global temperature, fitted on known data   (the field's default)
    platt         per-action scale + shift, fitted on known data  (data-hungry upper bound)
    offset_fix    subtract log(pos_weight) — closed form, no data, no training
    offset_em_set    offset fix, then the action frequencies re-estimated for the
                     whole test set by EM on the model's own predictions (no labels)
    offset_em_cloud  same, but one estimate per object / camera view
    platt_em_cloud   Platt, then per-cloud EM (bias-corrected calibration + EM)

Protocol. The val set is split by alternating shapes (it is stored grouped by
object type, so this puts every type on both sides). Temperature and Platt are
fitted on the full shapes of the fit half. Everything is scored on the other
half: its full shapes, and the real partial views of those same shapes — so the
2.5-D numbers also test whether a calibrator fitted on full shapes transfers to
what a depth camera sees.

Also writes the promise-curve figure: for each confidence level a robot could
act at, what the model claims vs how often it is right.

Usage:
    python scripts/14_trust_report.py --models baseline_fix:baseline language_fix:language vl_fix:vl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.constants import AFFORDANCES  # noqa: E402
from src.data.dataset import AffordanceDataset, collate  # noqa: E402
from src.models.load import load_model  # noqa: E402
from src.utils.metrics import summarise  # noqa: E402
from src.utils.trust import (apply_affine, em_label_shift, fit_affine, offset_fix,  # noqa: E402
                             sigmoid, summary_line, trust_report)

OUT = Path(__file__).resolve().parents[1] / "outputs"
NAMES = {"baseline": "Shape-only", "language": "Language", "vl": "Vision-language"}


@torch.no_grad()
def logits_on(model, ds, positions, device, batch=16):
    model.eval()
    L, G = [], []
    for i in range(0, len(positions), batch):
        b = collate([ds[int(j)] for j in positions[i:i + batch]])
        o = model(b["xyz"].to(device))
        L.append((o["logit"] if isinstance(o, dict) else o).float().cpu().numpy())
        G.append(b["label"].numpy())
    return np.concatenate(L), np.concatenate(G)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="tag:kind (tag@last for the final epoch)")
    ap.add_argument("--num-points", type=int, default=1024)
    ap.add_argument("--out", default="trust_report")
    ap.add_argument("--limit", type=int, default=0, help="shapes per half, strided (0 = all; for quick checks)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)

    pf = np.load(OUT / "pos_fraction_train.npy")      # training action frequencies (pi0)
    w = np.clip((1 - pf) / np.maximum(pf, 1e-6), 1.0, 50.0)

    full = AffordanceDataset("val", num_points=args.num_points)
    part = AffordanceDataset("partial_val", num_points=args.num_points)
    fit_pos = np.arange(0, len(full), 2)
    test_pos = np.arange(1, len(full), 2)
    if args.limit:
        fit_pos = fit_pos[np.linspace(0, len(fit_pos) - 1, args.limit).astype(int)]
        test_pos = test_pos[np.linspace(0, len(test_pos) - 1, args.limit).astype(int)]
    test_ids = {full.all_shape_ids[full.index[i]] for i in test_pos}
    part_pos = np.array([i for i in range(len(part)) if part.all_shape_ids[part.index[i]] in test_ids])
    print(f"fit {len(fit_pos)} shapes | test {len(test_pos)} shapes + {len(part_pos)} single-camera views\n")

    report = {}
    for spec in args.models:
        tag, kind = spec.split(":")
        model, ep = load_model(tag, kind)
        model.to(device)
        Lf, Gf = logits_on(model, full, fit_pos, device)
        ta, tb = fit_affine(Lf, Gf, per_channel_scale=False, shift=False)
        pa, pb = fit_affine(Lf, Gf, per_channel_scale=True, shift=True)
        report[tag] = {"kind": kind, "epoch": ep}
        print(f"=== {NAMES[kind]}  ({tag}, epoch {ep})")
        for cond, ds, pos in (("full_3d", full, test_pos), ("single_view_2p5d", part, part_pos)):
            L, G = logits_on(model, ds, pos, device)
            m = summarise(sigmoid(L), G, AFFORDANCES)
            off, pl = offset_fix(L, w), apply_affine(L, pa, pb)
            r = {"mIoU_best": m["mIoU_best_thr"], "AUC": m["AUC"], "trust": {
                "as_trained": trust_report(sigmoid(L), G),
                "temperature": trust_report(apply_affine(L, ta, tb), G),
                "platt": trust_report(pl, G),
                "offset_fix": trust_report(off, G),
                "offset_em_set": trust_report(em_label_shift(off, pf, per_cloud=False)[0], G),
                "offset_em_cloud": trust_report(em_label_shift(off, pf, per_cloud=True)[0], G),
                "platt_em_cloud": trust_report(em_label_shift(pl, pf, per_cloud=True)[0], G)}}
            del off, pl
            report[tag][cond] = r
            print(f"  {cond}: mIoU@best {r['mIoU_best']:.4f}  AUC {r['AUC']:.4f}")
            for v, t in r["trust"].items():
                print("    " + summary_line(v, t))
            (OUT / "logs" / f"{args.out}.json").write_text(json.dumps(report, indent=2))
        print()
        del model

    # ---- headline table: every variant, promise gap / ECE
    variants = ("as_trained", "temperature", "platt", "offset_fix", "offset_em_set", "offset_em_cloud",
                "platt_em_cloud")
    for key, title in (("promise_gap", "PROMISE GAP (claimed vs delivered; 0 = honest)"),
                       ("ece", "ECE"), ("nll", "NLL")):
        print(f"\n{title}")
        print(f"{'model':16s} {'condition':17s} " + " ".join(f"{v[:15]:>15s}" for v in variants))
        for tag, rep in report.items():
            for cond in ("full_3d", "single_view_2p5d"):
                vals = [rep[cond]["trust"][v][key] for v in variants]
                print(f"{NAMES[rep['kind']]:16s} {cond:17s} "
                      + " ".join(f"{'n/a':>15s}" if x is None else f"{x:15.4f}" for x in vals))

    # ---- promise-curve figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 14,
                         "axes.spines.top": False, "axes.spines.right": False})
    cols = {"as_trained": "#7D8894", "temperature": "#B23B3B", "platt": "#1B5C8A", "offset_fix": "#15703F",
            "offset_em_cloud": "#C46A00"}
    labels = {"as_trained": "as trained", "temperature": "standard fix (temperature)",
              "platt": "Platt (fitted on data)", "offset_fix": "our fix (no data)",
              "offset_em_cloud": "our fix + per-view frequency (no labels)"}
    tags = list(report)
    fig, axes = plt.subplots(2, len(tags), figsize=(4.6 * len(tags), 8.4), squeeze=False)
    for j, tag in enumerate(tags):
        for i, cond in enumerate(("full_3d", "single_view_2p5d")):
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], ls="--", color="#1F2933", lw=1)
            for v in ("as_trained", "temperature", "platt", "offset_fix", "offset_em_cloud"):
                pts = [(r["claimed"], r["delivered"]) for r in report[tag][cond]["trust"][v]["promise_curve"]
                       if r["n"] >= 200]
                if pts:
                    x, y = zip(*pts)
                    ax.plot(x, y, "o-", color=cols[v], lw=2, ms=4, label=labels[v])
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_title(f"{NAMES[report[tag]['kind']]} — {'full 3D' if i == 0 else 'single view (2.5-D)'}",
                         fontsize=14)
            if j == 0:
                ax.set_ylabel("how often it is right")
            if i == 1:
                ax.set_xlabel("what it claims (points scored ≥ t)")
    axes[0, 0].legend(frameon=False, fontsize=11, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / f"{args.out}_promise_curves.png", dpi=200)
    print(f"\n[saved] {OUT / 'logs' / (args.out + '.json')}  and  {OUT / 'figures' / (args.out + '_promise_curves.png')}")


if __name__ == "__main__":
    main()
