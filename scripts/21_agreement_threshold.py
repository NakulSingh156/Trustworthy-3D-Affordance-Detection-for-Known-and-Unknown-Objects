"""How many 3D points must support an action before the 3D model approves it?
(final-review points 1 and 2: the agreement threshold, symmetry, and where it fails)

The 3D model "approves" an action proposed by the LLM only when the trust layer's
region proposal finds a supported part:
    a connected group of >= MIN_POINTS points (10-nearest-neighbour graph)
    whose calibrated probability for the action is >= SUPPORT_THRESHOLD,
    that also passes the mandatory hazard check C3 (hand-contact actions).
The configuration uses 0.3 and 20. This script

  1. sweeps both numbers on the unknown objects, re-using the cached LLM answers
     (nothing is re-asked), and reports what each setting would have given;
  2. explains every miss at the configured setting: did the LLM not propose the
     action, did the 3D model see nothing, were there too few connected points,
     or did the safety check block it;
  3. measures how rotationally symmetric each object is, and whether the system
     does worse on asymmetric objects.

Usage:
    python scripts/21_agreement_threshold.py                       # Knife/Mug/Bowl/Bottle, *_base
    python scripts/21_agreement_threshold.py --set asym            # Mug/Scissors/Faucet/Laptop/Display/Microwave, *_asym
    python scripts/21_agreement_threshold.py --known               # also: known objects, *_fix models
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.constants import AFFORDANCES  # noqa: E402
from src.data.dataset import AffordanceDataset  # noqa: E402
from src.decision.config import config_hash, load_config  # noqa: E402
from src.decision.evidence import Observation, knn_indices  # noqa: E402
from src.decision.trust_score import candidate_regions, check_hazard, evaluate_candidate  # noqa: E402
from src.models.load import load_model  # noqa: E402
from src.utils.trust import offset_fix  # noqa: E402

OUT = ROOT / "outputs"
SETS = {"base": (["Knife", "Mug", "Bowl", "Bottle"], "language_base", "baseline_base", ""),
        "asym": (["Mug", "Scissors", "Faucet", "Laptop", "Display", "Microwave"], "language_asym", "baseline_asym", "asym_")}
LLMS = [("Gemma 3 4B", "gemma3_4b"), ("Qwen2.5-VL 7B", "qwen2_5vl_7b")]
THRESHOLDS = [0.2, 0.25, 0.3, 0.35, 0.4]
MIN_POINTS = [5, 10, 20, 40, 80]
FAMILY = {"grasp": ("grasp", "wrap_grasp"), "wrap_grasp": ("wrap_grasp", "grasp")}
PRESENT = 0.005


# ------------------------------------------------------------------ symmetry
def asymmetry(xyz: np.ndarray) -> float:
    """How far the shape is from a solid of revolution: rotate it by 90/180/270 degrees
    about each principal axis, take the mean nearest-neighbour distance between the
    original and the rotated copy, keep the best (most symmetric) axis, divide by the
    object's size. ~0 for a bottle or bowl; large for a mug (handle) or a laptop."""
    x = xyz - xyz.mean(0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    size = np.linalg.norm(x.max(0) - x.min(0))
    best = np.inf
    for ax in vt:
        k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        ds = []
        for th in (np.pi / 2, np.pi, 3 * np.pi / 2):
            r = np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k
            y = x @ r.T
            d = ((x[:, None] - y[None]) ** 2).sum(-1)
            ds.append(0.5 * (np.sqrt(d.min(1)).mean() + np.sqrt(d.min(0)).mean()))
        best = min(best, float(np.mean(ds)))
    return best / size


# ------------------------------------------------------------------ 3D approval
def approve(obs: Observation, a: int, knn: np.ndarray, cfg: dict):
    """(approved?, selected region or None, diagnostics) for one action under cfg."""
    p = obs.prob[:, a]
    thr, mp = cfg["proposal"]["support_threshold"], cfg["proposal"]["min_region_points"]
    regions, fragments = candidate_regions(obs, a, knn, cfg)
    diag = {"n_supported": int((p >= thr).sum()),
            "largest_part": max([len(r) for r, _ in regions] + list(fragments) + [0]),
            "max_prob": float(p.max())}
    passing = [r for r, _ in regions if check_hazard(obs, a, r, cfg)["result"] != "fail"]
    if not regions:
        diag["why"] = "no point above threshold" if diag["n_supported"] == 0 else f"largest connected part < {mp} points"
        return False, None, diag
    if not passing:
        diag["why"] = "blocked by safety check C3"
        return False, None, diag
    best = max(passing, key=lambda r: evaluate_candidate(obs, a, r, knn, cfg, 0)["trust_score"])
    diag["why"] = "approved"
    return True, best, diag


def load_llm(slug: str, prefix: str) -> dict:
    p = OUT / "logs" / f"unknown_eval_{prefix}full_3d_{slug}_vocab.json"
    if not p.exists():
        return {}
    return {o["row"]: o for o in json.loads(p.read_text())["objects"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="base")
    ap.add_argument("--known", action="store_true", help="also sweep known objects with the *_fix models")
    ap.add_argument("--known-per-type", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    held, tag, ref_tag, prefix = SETS[args.set]
    cfg0 = load_config()
    pf = np.load(OUT / "pos_fraction_train.npy")
    w = np.clip((1 - pf) / np.maximum(pf, 1e-6), 1.0, 50.0)

    def models(t, r):
        m, _ = load_model(t, "language"); q, _ = load_model(r, "baseline")
        return m.to(args.device).eval(), q.to(args.device).eval()

    def probs(m, xyz):
        with torch.no_grad():
            return offset_fix(m(torch.from_numpy(xyz[None]).to(args.device)).float().cpu().numpy(), w)[0]

    ds = AffordanceDataset("val", num_points=1024, include_categories=held)
    lang, ref = models(tag, ref_tag)
    llm = {slug: load_llm(slug, prefix) for _, slug in LLMS}
    print(f"{len(ds)} unknown objects {held}; models {tag}/{ref_tag}; LLM answers: "
          + ", ".join(f"{s} {len(v)}" for s, v in llm.items()), flush=True)

    objs = []
    for i in range(len(ds)):
        it = ds[i]
        xyz, gt = it["xyz"].numpy(), it["label"].numpy() > 0.5
        row = f"val_{int(ds.index[i])}"
        obs = Observation(xyz, probs(lang, xyz), "language", "full_3d", probs(ref, xyz), "baseline",
                          it["category"], False, meta={"row": row})
        objs.append({"row": row, "cat": it["category"], "obs": obs, "gt": gt, "knn": knn_indices(xyz, cfg0["proposal"]["knn"]),
                     "truth": {a for c, a in enumerate(AFFORDANCES) if gt[:, c].mean() >= PRESENT},
                     "asym": asymmetry(xyz)})
    print("probabilities done", flush=True)

    # ---------------- 1. sweep
    sweep = []
    default_detail = {}
    for thr in THRESHOLDS:
        for mp in MIN_POINTS:
            cfg = copy.deepcopy(cfg0)
            cfg["proposal"]["support_threshold"], cfg["proposal"]["min_region_points"] = thr, mp
            per = []
            for o in objs:
                res = {a: approve(o["obs"], c, o["knn"], cfg) for c, a in enumerate(AFFORDANCES)}
                per.append(res)
                if (thr, mp) == (0.3, 20):
                    default_detail[o["row"]] = res
            row = {"support_threshold": thr, "min_points": mp}
            # scan alone (no LLM)
            row["scan"] = metrics([{a for a, r in res.items() if r[0]} for res in per], objs, per)
            for name, slug in LLMS:
                if not llm[slug]:
                    continue
                finals = []
                for o, res in zip(objs, per):
                    e = llm[slug].get(o["row"])
                    if not e or not e["llm_used"]:
                        finals.append(None); continue
                    f = set()
                    for a in e["llm_mapped"]:
                        fam = FAMILY.get(a, (a,))
                        m = next((x for x in fam if res[x][0]), None)
                        if m:
                            f.add(m)
                    finals.append(f)
                row[slug] = metrics(finals, objs, per)
            sweep.append(row)
            g = row.get("gemma3_4b", row["scan"])
            print(f"  thr {thr:.2f}  min {mp:3d}  gemma: precision {g['precision']:.2f} recall {g['recall']:.2f} "
                  f"maps {g['objects_with_map']}  region-correct {g['region_correct']:.2f}", flush=True)

    # sanity check: at the configured setting this must reproduce the evaluation's scan exactly
    ref_scan = next((v for v in llm.values() if v), {})
    same = [set(a for a, r in default_detail[o["row"]].items() if r[0]) == set(ref_scan[o["row"]]["scan"])
            for o in objs if o["row"] in ref_scan]
    if same:
        print(f"sanity: scan at 0.3/20 matches the evaluation on {sum(same)}/{len(same)} objects", flush=True)

    # ---------------- 2. why each true action was missed (configured 0.3 / 20)
    reasons = {slug: Counter() for _, slug in LLMS}
    by_action = {slug: defaultdict(Counter) for _, slug in LLMS}
    small = defaultdict(list)            # true actions lost because the part is too small
    for o in objs:
        res = default_detail[o["row"]]
        for a in o["truth"]:
            c = AFFORDANCES.index(a)
            if res[a][1] is None and res[a][2]["why"].startswith("largest"):
                small[f"{o['cat']}:{a}"].append((res[a][2]["largest_part"], int(o["gt"][:, c].sum())))
        for _, slug in LLMS:
            e = llm[slug].get(o["row"])
            if not e or not e["llm_used"]:
                continue
            proposed = set()
            for a in e["llm_mapped"]:
                proposed |= set(FAMILY.get(a, (a,)))
            for a in o["truth"]:
                fam = FAMILY.get(a, (a,))
                if a not in proposed:
                    why = "LLM did not propose it"
                elif any(res[x][0] for x in fam if x in proposed):
                    why = "found"
                else:
                    why = "3D: " + res[a][2]["why"]
                reasons[slug][why] += 1
                by_action[slug][f"{o['cat']}:{a}"][why] += 1

    # ---------------- 3. symmetry
    sym = {}
    for cat in held:
        cs = [o for o in objs if o["cat"] == cat]
        sym[cat] = {"n": len(cs), "asymmetry": float(np.mean([o["asym"] for o in cs]))}
        for _, slug in LLMS:
            ent = [(o, llm[slug].get(o["row"])) for o in cs]
            ent = [(o, e) for o, e in ent if e and e["llm_used"]]
            if not ent:
                continue
            rec = []
            for o, e in ent:
                res = default_detail[o["row"]]
                f = {next((x for x in FAMILY.get(a, (a,)) if res[x][0]), None) for a in e["llm_mapped"]} - {None}
                rec.append((len(f & o["truth"]) / len(o["truth"]) if o["truth"] else 1.0,
                            len(f & o["truth"]) / len(f) if f else None, bool(e["identified"])))
            sym[cat][slug] = {"identified": float(np.mean([r[2] for r in rec])),
                              "recall": float(np.mean([r[0] for r in rec])),
                              "precision": float(np.mean([r[1] for r in rec if r[1] is not None]))
                              if any(r[1] is not None for r in rec) else None,
                              "objects_with_map": sum(r[1] is not None for r in rec)}

    out = {"setup": {"held_out": held, "model": tag, "reference": ref_tag, "objects": len(objs),
                     "configured": {"support_threshold": cfg0["proposal"]["support_threshold"],
                                    "min_points": cfg0["proposal"]["min_region_points"], "knn": cfg0["proposal"]["knn"]},
                     "trust_config_hash": config_hash(cfg0)},
           "sweep": sweep,
           "miss_reasons": {s: dict(v) for s, v in reasons.items()},
           "miss_reasons_by_object_action": {s: {k: dict(c) for k, c in v.items()} for s, v in by_action.items()},
           "too_few_points": {k: {"cases": len(v), "median_largest_part": float(np.median([x[0] for x in v])),
                                  "median_true_points": float(np.median([x[1] for x in v]))} for k, v in small.items()},
           "symmetry": sym,
           "found_by_true_part_size": by_part_size(objs, [default_detail[o["row"]] for o in objs])}

    if args.known:
        out["known"] = known_sweep(args, cfg0, models, probs)
        print("known, found by true part size:", json.dumps(out["known"]["found_by_true_part_size"]))

    p = OUT / "logs" / f"agreement_threshold_{args.set}.json"
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("miss_reasons", "too_few_points", "symmetry", "found_by_true_part_size")}, indent=1))
    print(f"[saved] {p}")


def metrics(finals: list, objs: list, per: list) -> dict:
    used = [(f, o, r) for f, o, r in zip(finals, objs, per) if f is not None]
    rec = [len(f & o["truth"]) / len(o["truth"]) if o["truth"] else 1.0 for f, o, _ in used]
    prec = [len(f & o["truth"]) / len(f) for f, o, _ in used if f]
    regs = []
    for f, o, r in used:
        for a in f:
            pts = r[a][1]
            regs.append(float(o["gt"][pts, AFFORDANCES.index(a)].mean()) >= 0.5)
    return {"precision": float(np.mean(prec)) if prec else 0.0, "recall": float(np.mean(rec)),
            "objects_with_map": len(prec), "objects": len(used),
            "actions_per_object": float(np.mean([len(f) for f, _, _ in used])),
            "region_correct": float(np.mean(regs)) if regs else 0.0, "regions": len(regs)}


SIZE_BINS = [(0, 20), (20, 50), (50, 100), (100, 200), (200, 1025)]


def by_part_size(objs: list, per: list) -> dict:
    """Share of true actions the 3D model finds, by how many points the true part has."""
    rows = defaultdict(list)
    for o, res in zip(objs, per):
        for a in o["truth"]:
            n = int(o["gt"][:, AFFORDANCES.index(a)].sum())
            b = next(f"{lo}-{hi - 1}" if hi < 1025 else f"{lo}+" for lo, hi in SIZE_BINS if lo <= n < hi)
            rows[b].append(res[a][0])
    return {b: {"true_actions": len(v), "found": float(np.mean(v))} for b, v in rows.items()}


def known_sweep(args, cfg0, models, probs) -> dict:
    """Known objects (all 23 types, test half of validation, *_fix models): what each
    setting does to region correctness and coverage, and symmetry per type."""
    full = AffordanceDataset("val", num_points=1024)
    per_type = defaultdict(list)
    for i in range(1, len(full), 2):                         # odd = test half, never used for fitting
        if len(per_type[full.categories[i]]) < args.known_per_type:
            per_type[full.categories[i]].append(i)
    lang, ref = models("language_fix", "baseline_fix")
    objs = []
    for cat, idx in per_type.items():
        for i in idx:
            it = full[i]
            xyz, gt = it["xyz"].numpy(), it["label"].numpy() > 0.5
            obs = Observation(xyz, probs(lang, xyz), "language", "full_3d", probs(ref, xyz), "baseline", cat, True)
            objs.append({"cat": cat, "obs": obs, "gt": gt, "knn": knn_indices(xyz, cfg0["proposal"]["knn"]),
                         "truth": {a for c, a in enumerate(AFFORDANCES) if gt[:, c].mean() >= PRESENT},
                         "asym": asymmetry(xyz)})
    print(f"known: {len(objs)} objects", flush=True)
    sweep, default = [], None
    for thr in THRESHOLDS:
        for mp in MIN_POINTS:
            cfg = copy.deepcopy(cfg0)
            cfg["proposal"]["support_threshold"], cfg["proposal"]["min_region_points"] = thr, mp
            per = [{a: approve(o["obs"], c, o["knn"], cfg) for c, a in enumerate(AFFORDANCES)} for o in objs]
            m = metrics([{a for a, r in res.items() if r[0]} for res in per], objs, per)
            sweep.append({"support_threshold": thr, "min_points": mp, "scan": m})
            if (thr, mp) == (0.3, 20):
                default = per
            print(f"  known thr {thr:.2f} min {mp:3d}: precision {m['precision']:.2f} recall {m['recall']:.2f} "
                  f"region-correct {m['region_correct']:.2f}", flush=True)
    types = {}
    for cat in sorted({o["cat"] for o in objs}):
        sel = [(o, r) for o, r in zip(objs, default) if o["cat"] == cat]
        found = [{a for a, x in r.items() if x[0]} for _, r in sel]
        types[cat] = {"n": len(sel), "asymmetry": float(np.mean([o["asym"] for o, _ in sel])),
                      **{k: v for k, v in metrics(found, [o for o, _ in sel], [r for _, r in sel]).items()
                         if k in ("precision", "recall", "region_correct")}}
    a = np.array([[v["asymmetry"], v["recall"], v["region_correct"]] for v in types.values()])
    from scipy.stats import spearmanr
    corr = {"asymmetry_vs_recall": spearmanr(a[:, 0], a[:, 1]).correlation,
            "asymmetry_vs_region_correct": spearmanr(a[:, 0], a[:, 2]).correlation}
    return {"objects": len(objs), "sweep": sweep, "per_type": types, "spearman_over_types": corr,
            "found_by_true_part_size": by_part_size(objs, default)}


if __name__ == "__main__":
    main()
