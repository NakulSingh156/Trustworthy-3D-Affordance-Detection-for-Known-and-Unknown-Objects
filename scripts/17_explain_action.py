"""End-to-end demonstration: input -> evidence -> trust calculation -> validation
-> final action -> explanation, on real validation objects and the real models.

For each request it prints the six stages, then writes to outputs/explanations/:
    <name>.json   the full decision record (every factor, check, candidate, hash)
    <name>.txt    the human-readable explanation (sections A-G)
    <name>.png    object with candidate regions, score breakdown, checks

Validation objects have ground-truth labels. They are NEVER given to the
decision system; after the decision is made, the script reports — separately and
clearly marked — how much of the selected region truly affords the action, so a
reviewer can check the decision against reality.

Usage:
    python scripts/17_explain_action.py --demo                     # the review set
    python scripts/17_explain_action.py --category Knife --action grasp --model language
    python scripts/17_explain_action.py --category Mug --action grasp --view single_view
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.constants import AFFORDANCES  # noqa: E402
from src.data.dataset import AffordanceDataset  # noqa: E402
from src.decision.config import load_config  # noqa: E402
from src.decision.evidence import Observation  # noqa: E402
from src.decision.explain import to_figure, to_text  # noqa: E402
from src.decision.trust_score import FACTORS, evaluate_request  # noqa: E402
from src.models.load import load_model  # noqa: E402
from src.utils.trust import offset_fix  # noqa: E402

OUT = ROOT / "outputs"
TAGS = {"baseline": "baseline_fix", "language": "language_fix", "vl": "vl_fix"}
REFERENCE = {"baseline": "language", "language": "baseline", "vl": "baseline"}
DEMO = [  # (category, action, view, model) — chosen to show each kind of outcome
    ("Knife", "grasp", "full_3d", "language"),
    ("Mug", "grasp", "full_3d", "language"),
    ("Mug", "grasp", "single_view", "language"),
    ("Chair", "cut", "full_3d", "language"),
]


@torch.no_grad()
def calibrated(kind: str, xyz: np.ndarray, w: np.ndarray, device: str) -> np.ndarray:
    model, _ = load_model(TAGS[kind], kind)
    model.to(device).eval()
    logits = model(torch.from_numpy(xyz[None]).to(device)).float().cpu().numpy()
    return offset_fix(logits, w)[0]


def pick(category: str, view: str, nth: int):
    """The nth test-half object of a category (odd positions = never used to fit the trust score)."""
    full = AffordanceDataset("val", num_points=1024)
    pos = [i for i in range(1, len(full), 2) if full.categories[i] == category]
    if not pos:
        raise SystemExit(f"no test-half object of type {category}")
    i = pos[nth % len(pos)]
    if view == "full_3d":
        it = full[i]
        return it, {"split": "val", "row": int(full.index[i]), "shape_id": full.all_shape_ids[full.index[i]]}
    part = AffordanceDataset("partial_val", num_points=1024)
    sid = full.all_shape_ids[full.index[i]]
    rows = [j for j in range(len(part)) if part.all_shape_ids[part.index[j]] == sid]
    it = part[rows[0]]
    return it, {"split": "partial_val", "row": int(part.index[rows[0]]), "shape_id": sid}


def run(category, action, view, kind, nth, cfg, w, device, out_dir) -> dict:
    it, meta = pick(category, view, nth)
    xyz = it["xyz"].numpy()
    print("\n" + "#" * 92)
    print(f"# REQUEST: '{action}' on a {category} ({view.replace('_', ' ')}), model: {kind}")
    print("#" * 92)
    print(f"[1] INPUT      {len(xyz)} points from {meta['split']} row {meta['row']} (shape {meta['shape_id'][:10]}…)")
    prob = calibrated(kind, xyz, w, device)
    ref = REFERENCE[kind]
    prob_ref = calibrated(ref, xyz, w, device)
    a = AFFORDANCES.index(action)
    print(f"[2] EVIDENCE   calibrated probabilities from {TAGS[kind]} (offset fix) and reference {TAGS[ref]}; "
          f"{int((prob[:, a] >= cfg['proposal']['support_threshold']).sum())} points support '{action}'")
    obs = Observation(xyz, prob, kind, view, prob_ref, ref, category, True,
                      meta={**meta, "checkpoints": {kind: TAGS[kind], ref: TAGS[ref]}})
    rec = evaluate_request(obs, action, cfg)
    sel = next((c for c in rec["candidates"] if c["id"] == rec["selected"]), None)
    focus = sel or (max(rec["candidates"], key=lambda c: c["trust_score"]) if rec["candidates"] else None)
    if focus:
        parts = " + ".join(f"{focus['factors'][f]['weight']:.3f}×{focus['factors'][f]['value'] or 0:.3f}"
                           for f in FACTORS)
        print(f"[3] TRUST      {len(rec['candidates'])} candidate region(s); region #{focus['id']}: "
              f"100 × ({parts}) = {focus['trust_score']:.1f}")
        checks = rec["request_checks"] + focus["checks"]
    else:
        print("[3] TRUST      no candidate region — nothing to score")
        checks = rec["request_checks"]
    print("[4] CHECKS     " + "  ".join(f"{c['id']}:{c['result']}" for c in checks))
    print(f"[5] DECISION   {rec['decision']['verdict']} → {rec['decision']['decision']}")
    print("[6] EXPLANATION (also saved as text)")
    text = to_text(rec)
    print(text)
    # ---- post-hoc check against ground truth (never seen by the decision system)
    gt = it["label"].numpy()[:, a] > 0.5
    if sel:
        prec = float(gt[sel["points"]].mean())
        verdict = "correct" if prec >= 0.5 else "NOT correct"
        post = (f"GROUND-TRUTH CHECK (after the decision; labels never used by the system): {prec:.0%} of the "
                f"selected points truly afford '{action}' → by our definition (>= 50%) the region is {verdict}. "
                f"The object has {int(gt.sum())} truly '{action}' points in total.")
    else:
        post = (f"GROUND-TRUTH CHECK (after the decision; labels never used by the system): no region selected; "
                f"the object has {int(gt.sum())} truly '{action}' points.")
    print("\n" + post)
    rec["ground_truth_check"] = post
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{category.lower()}_{action}_{view}_{kind}"
    (out_dir / f"{name}.json").write_text(json.dumps(rec, indent=2))
    (out_dir / f"{name}.txt").write_text(text + "\n\n" + post + "\n")
    to_figure(rec, xyz, out_dir / f"{name}.png")
    print(f"[saved] {out_dir / name}.json / .txt / .png")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="run the review set")
    ap.add_argument("--category", default="Knife")
    ap.add_argument("--action", default="grasp", choices=AFFORDANCES)
    ap.add_argument("--view", default="full_3d", choices=["full_3d", "single_view"])
    ap.add_argument("--model", default="language", choices=list(TAGS))
    ap.add_argument("--nth", type=int, default=0, help="which test-half object of the category")
    ap.add_argument("--config", default=str(ROOT / "configs" / "trust_config.json"))
    ap.add_argument("--out-dir", default=str(OUT / "explanations"))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pf = np.load(OUT / "pos_fraction_train.npy")
    w = np.clip((1 - pf) / np.maximum(pf, 1e-6), 1.0, 50.0)
    jobs = DEMO if args.demo else [(args.category, args.action, args.view, args.model)]
    for cat, act, view, kind in jobs:
        run(cat, act, view, kind, args.nth, cfg, w, args.device, Path(args.out_dir))


if __name__ == "__main__":
    main()
