"""Fit and verify the action trust score on held-out data; write configs/trust_config.json.

What is fitted, and from what:
  * the four factor WEIGHTS — logistic regression of "was this candidate region
    correct?" on the four factor values, fitted on the FIT half of the validation
    set. Weights are the coefficients normalised to sum to 1, so the trust score
    is a rescaled version of the fitted model's logit: it ranks regions exactly as
    the fitted model would. A factor whose coefficient comes out <= 0 has no
    predictive value and is dropped (weight 0) — reported, not hidden.
  * the CONDITION RELIABILITY table — 1 - promise gap of each model in each viewing
    condition, measured on the fit half (src/utils/trust.py).
  * the VERDICT THRESHOLDS — the lowest score whose regions are correct at least
    `--trusted-target` of the time ("Trusted"), and the highest score below which
    they are correct at most `--reject-target` of the time ("Not Trusted").
  * the EMPIRICAL SUCCESS BANDS shown next to every score.

A candidate region is CORRECT when at least half of its points truly afford the
requested action (ground-truth label > 0.5). Requests are every action an object
truly affords, plus one it does not (so refusing is tested too).

Everything is then VERIFIED on the TEST half — never used for fitting — with
the real decision pipeline (src/decision/trust_score.evaluate_request).

Usage:
    python scripts/16_fit_trust_score.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.constants import AFFORDANCES  # noqa: E402
from src.data.dataset import AffordanceDataset, collate  # noqa: E402
from src.decision.config import DEFAULT_PATH, validate_config  # noqa: E402
from src.decision.evidence import Observation, knn_indices  # noqa: E402
from src.decision.trust_score import (FACTORS, candidate_regions, check_hazard,  # noqa: E402
                                      evaluate_request, factor_values)
from src.models.load import load_model  # noqa: E402
from src.utils.metrics import _rank_auc  # noqa: E402
from src.utils.trust import offset_fix, trust_report  # noqa: E402

OUT = ROOT / "outputs"
MODELS = {"baseline": "baseline_fix", "language": "language_fix"}   # kind -> checkpoint tag
REFERENCE = {"baseline": "language", "language": "baseline"}

# Fixed, documented settings (not fitted). See docs/TRUST_SCORE.md for the rationale.
BASE_CONFIG = {
    "version": 1,
    "calibration": {"method": "offset_fix", "detail": "subtract log(pos_weight) per action; "
                    "pos_weight from training-set positive rates, capped at 50 (src/utils/trust.py)"},
    "proposal": {"support_threshold": 0.3, "knn": 10, "min_region_points": 20},
    "rules": {
        "min_points_in_cloud": 256,
        "contact_actions": ["grasp", "wrap_grasp", "lift", "move", "pushable", "pull", "press", "openable"],
        "hazard_actions": ["cut", "stab"],
        "hazard_threshold": 0.3,
        "max_hazard_overlap": 0.05,
        "min_condition_reliability": 0.75,
        "cap_if_object_type_unknown": True,
        "cap_if_factor_missing": True,
    },
}


def load_clouds(positions_full, part_rows, full, part):
    clouds = []
    for ds, pos, view in ((full, positions_full, "full_3d"), (part, part_rows, "single_view")):
        for i in pos:
            it = ds[int(i)]
            clouds.append({"xyz": it["xyz"].numpy(), "gt": it["label"].numpy().astype(np.float16),
                           "category": it["category"], "view": view, "index": int(i)})
    return clouds


@torch.no_grad()
def calibrated_probs(tag, kind, clouds, device, w):
    model, _ = load_model(tag, kind)
    model.to(device).eval()
    out = []
    for i in range(0, len(clouds), 16):
        x = torch.from_numpy(np.stack([c["xyz"] for c in clouds[i:i + 16]])).to(device)
        out.append(offset_fix(model(x).float().cpu().numpy(), w).astype(np.float32))
    return np.concatenate(out)


def requested_actions(gt, rng):
    frac = (gt > 0.5).mean(0)
    present = [AFFORDANCES[c] for c in np.flatnonzero(frac >= 0.005)]
    absent = [AFFORDANCES[c] for c in np.flatnonzero(frac == 0)]
    return present, ([str(rng.choice(absent))] if absent else [])


def candidate_rows(clouds, probs, cfg, seed):
    """One row per candidate region: factor values, safety check, and correctness."""
    rows = []
    rng = np.random.default_rng(seed)
    for ci, c in enumerate(clouds):
        knn = knn_indices(c["xyz"], cfg["proposal"]["knn"])
        present, absent = requested_actions(c["gt"], rng)
        for kind in MODELS:
            obs = Observation(c["xyz"], probs[kind][ci], kind, c["view"], probs[REFERENCE[kind]][ci], REFERENCE[kind])
            for action, is_present in [(a, True) for a in present] + [(a, False) for a in absent]:
                a = AFFORDANCES.index(action)
                regions, _ = candidate_regions(obs, a, knn, cfg)
                for r, _origin in regions:
                    f = factor_values(obs, a, r, knn, cfg)
                    truth = c["gt"][r, a] > 0.5
                    rows.append({"cloud": ci, "model": kind, "view": c["view"], "action": action,
                                 "action_present": is_present,
                                 **{k: f[k]["value"] for k in FACTORS},
                                 "hazard_pass": check_hazard(obs, a, r, cfg)["result"] != "fail",
                                 "precision": float(truth.mean()), "correct": bool(truth.mean() >= 0.5)})
    return rows


def fit_weights(rows):
    from sklearn.linear_model import LogisticRegression
    X = np.array([[r[k] for k in FACTORS] for r in rows], dtype=float)
    y = np.array([r["correct"] for r in rows])
    active = list(range(len(FACTORS)))
    dropped = []
    while True:
        lr = LogisticRegression(C=1e4, max_iter=5000).fit(X[:, active], y)
        coef = lr.coef_[0]
        if (coef > 0).all():
            break
        worst = active[int(np.argmin(coef))]
        dropped.append({"factor": FACTORS[worst], "coefficient": float(coef.min())})
        active.remove(worst)
    w = np.zeros(len(FACTORS))
    w[active] = coef / coef.sum()
    return dict(zip(FACTORS, w.tolist())), {"coefficients": dict(zip([FACTORS[i] for i in active], coef.tolist())),
                                            "intercept": float(lr.intercept_[0]), "dropped": dropped}


def score_rows(rows, weights):
    return np.array([100 * sum(weights[k] * r[k] for k in FACTORS) for r in rows])


def thresholds(scores, correct, trusted_target, reject_target, min_n):
    grid = np.arange(0, 100.5, 0.5)
    trusted = next((float(s) for s in grid if (scores >= s).sum() >= min_n
                    and correct[scores >= s].mean() >= trusted_target), 100.0)
    rejects = [float(s) for s in grid if (scores < s).sum() >= min_n and correct[scores < s].mean() <= reject_target]
    reject = max(rejects) if rejects else 0.0
    return min(reject, trusted), trusted


def bands(scores, correct, edges=(0, 20, 40, 50, 60, 70, 80, 90, 100)):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (scores >= lo) & ((scores < hi) | ((hi == 100) & (scores <= 100)))
        out.append({"low": lo, "high": hi, "n": int(m.sum()),
                    "success_rate": float(correct[m].mean()) if m.any() else None})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trusted-target", type=float, default=0.80,
                    help="'Trusted' regions must be correct at least this often (fit half)")
    ap.add_argument("--reject-target", type=float, default=0.20,
                    help="regions below the rejection threshold are correct at most this often (fit half)")
    ap.add_argument("--min-n", type=int, default=100, help="minimum regions behind a threshold")
    ap.add_argument("--views-per-shape", type=int, default=2, help="single-camera views used per shape")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--config-out", default=str(DEFAULT_PATH))
    ap.add_argument("--limit", type=int, default=0, help="shapes per half, strided (0 = all; quick checks only)")
    args = ap.parse_args()
    t0 = time.time()

    pf = np.load(OUT / "pos_fraction_train.npy")
    w = np.clip((1 - pf) / np.maximum(pf, 1e-6), 1.0, 50.0)
    full = AffordanceDataset("val", num_points=1024)
    part = AffordanceDataset("partial_val", num_points=1024)
    pmeta = json.loads((ROOT / "data/processed/partial_val/meta.json").read_text())
    halves = {}
    for name, start in (("fit", 0), ("test", 1)):
        pos = np.arange(start, len(full), 2)
        if args.limit:
            pos = pos[np.linspace(0, len(pos) - 1, args.limit).astype(int)]
        ids = {full.all_shape_ids[full.index[i]] for i in pos}
        prow = [i for i in range(len(part)) if part.all_shape_ids[part.index[i]] in ids
                and pmeta["view_idx"][part.index[i]] < args.views_per_shape]
        halves[name] = load_clouds(pos, prow, full, part)
        print(f"{name} half: {len(pos)} full shapes + {len(prow)} single-camera views", flush=True)

    probs = {h: {k: calibrated_probs(t, k, clouds, args.device, w) for k, t in MODELS.items()}
             for h, clouds in halves.items()}
    print(f"model inference done ({time.time() - t0:.0f}s)", flush=True)

    # ---- condition reliability, measured on the fit half
    cfg = json.loads(json.dumps(BASE_CONFIG))
    cfg["reliability_table"] = {}
    for kind in MODELS:
        for view in ("full_3d", "single_view"):
            m = np.array([c["view"] == view for c in halves["fit"]])
            G = np.stack([c["gt"] for c, keep in zip(halves["fit"], m) if keep]).astype(np.float32)
            t = trust_report(probs["fit"][kind][m], G)
            cfg["reliability_table"][f"{kind}|{view}"] = {
                "value": round(1 - t["promise_gap"], 4),
                "source": f"1 - promise gap ({t['promise_gap']:.3f}) of the calibrated {kind} model on "
                          f"{view.replace('_', ' ')} objects, fit half of validation "
                          f"({int(m.sum())} clouds; scripts/16_fit_trust_score.py)"}
    # temporary equal weights so the factor code can run before fitting
    cfg["factors"] = {k: {"weight": 1 / len(FACTORS)} for k in FACTORS}
    cfg["verdict"] = {"not_trusted_below": 0, "trusted_at_least": 100}

    rows = {h: candidate_rows(halves[h], probs[h], cfg, seed=0 if h == "fit" else 1) for h in halves}
    print(f"candidate regions: fit {len(rows['fit'])}, test {len(rows['test'])} ({time.time() - t0:.0f}s)",
          flush=True)

    weights, fit_info = fit_weights(rows["fit"])
    descriptions = {
        "support": "mean calibrated probability of the region's points for the action",
        "coherence": "share of the region's nearest-neighbour links that stay inside the region",
        "corroboration": "share of the region's points an independently trained second model also supports",
        "condition_reliability": "1 - measured promise gap of this model in this viewing condition"}
    cfg["factors"] = {k: {"weight": round(weights[k], 6), "description": descriptions[k]} for k in FACTORS}
    drift = 1.0 - sum(f["weight"] for f in cfg["factors"].values())
    cfg["factors"][max(weights, key=weights.get)]["weight"] = round(
        cfg["factors"][max(weights, key=weights.get)]["weight"] + drift, 6)

    s_fit = score_rows(rows["fit"], weights)
    y_fit = np.array([r["correct"] for r in rows["fit"]])
    reject, trusted = thresholds(s_fit, y_fit, args.trusted_target, args.reject_target, args.min_n)
    cfg["verdict"] = {"not_trusted_below": reject, "trusted_at_least": trusted,
                      "success_definition": "a region is correct when >= 50% of its points truly afford the action",
                      "trusted_target": args.trusted_target, "reject_target": args.reject_target}
    cfg["empirical_success_by_band"] = [{**b, "source": "fit half of validation"} for b in bands(s_fit, y_fit)]
    validate_config(cfg)

    # ---- verification on the TEST half
    s_test = score_rows(rows["test"], weights)
    y_test = np.array([r["correct"] for r in rows["test"]])
    auroc = {"trust_score": _rank_auc(s_test, y_test)}
    for k in FACTORS:
        auroc[k] = _rank_auc(np.array([r[k] for r in rows["test"]]), y_test)
    test_bands = bands(s_test, y_test)

    verdicts = {}
    rng = np.random.default_rng(1)
    for ci, c in enumerate(halves["test"]):
        present, absent = requested_actions(c["gt"], rng)
        for kind in MODELS:
            obs = Observation(c["xyz"], probs["test"][kind][ci], kind, c["view"], probs["test"][REFERENCE[kind]][ci],
                              REFERENCE[kind], c["category"], True)
            for action, is_present in [(a, True) for a in present] + [(a, False) for a in absent]:
                rec = evaluate_request(obs, action, cfg)
                v = rec["decision"]["verdict"]
                sel = next((x for x in rec["candidates"] if x["id"] == rec["selected"]), None)
                ok = None
                if sel is not None:
                    a = AFFORDANCES.index(action)
                    ok = bool((c["gt"][sel["points"], a] > 0.5).mean() >= 0.5)
                key = (kind, c["view"], "present" if is_present else "absent", v)
                verdicts.setdefault(key, []).append(ok)

    cfg["provenance"] = {
        "written_by": "scripts/16_fit_trust_score.py", "date": str(date.today()),
        "models": MODELS, "reference_pairs": REFERENCE,
        "fit_data": f"validation fit half (even positions): {len(halves['fit'])} clouds, "
                    f"{len(rows['fit'])} candidate regions",
        "weights_method": "logistic regression of region correctness on the four factors; "
                          "coefficients normalised to sum to 1",
        "logistic_regression": fit_info,
        "test_auroc": auroc,
    }
    Path(args.config_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.config_out).write_text(json.dumps(cfg, indent=2))

    # ---- report
    print("\nWEIGHTS (fit half)")
    for k in FACTORS:
        print(f"  {k:22s} {cfg['factors'][k]['weight']:.3f}")
    if fit_info["dropped"]:
        print("  dropped (no predictive value):", fit_info["dropped"])
    print(f"\nTHRESHOLDS (fit half): Not Trusted < {reject}   Trusted >= {trusted}")
    print("\nCONDITION RELIABILITY (fit half)")
    for k, v in cfg["reliability_table"].items():
        print(f"  {k:22s} {v['value']:.3f}")
    print("\nTEST HALF — how well each signal predicts a correct region (AUROC; 0.5 = useless)")
    for k, v in auroc.items():
        print(f"  {k:22s} {v:.3f}")
    print("\nTEST HALF — success rate by score band (fit-half rate in brackets)")
    for b, fb in zip(test_bands, cfg["empirical_success_by_band"]):
        tr = "  n/a" if b["success_rate"] is None else f"{b['success_rate']:.2f}"
        fr = " n/a" if fb["success_rate"] is None else f"{fb['success_rate']:.2f}"
        print(f"  {b['low']:3.0f}-{b['high']:3.0f}: {tr} of {b['n']:5d}   [{fr}]")
    print("\nTEST HALF — end-to-end decisions (full pipeline)")
    print(f"  {'model':9s} {'view':12s} {'request':8s} {'verdict':22s} {'n':>6s}  selected region correct")
    summary = []
    for key in sorted(verdicts):
        oks = [o for o in verdicts[key] if o is not None]
        rate = f"{np.mean(oks):.2f}" if oks else "  —"
        print(f"  {key[0]:9s} {key[1]:12s} {key[2]:8s} {key[3]:22s} {len(verdicts[key]):6d}  {rate}")
        summary.append({"model": key[0], "view": key[1], "request": key[2], "verdict": key[3],
                        "n": len(verdicts[key]), "selected_correct_rate": float(np.mean(oks)) if oks else None})
    (OUT / "logs" / "trust_score_fit.json").write_text(json.dumps(
        {"config": cfg, "test_auroc": auroc, "test_bands": test_bands, "test_decisions": summary}, indent=2))
    print(f"\n[saved] {args.config_out}  and  {OUT / 'logs' / 'trust_score_fit.json'}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
