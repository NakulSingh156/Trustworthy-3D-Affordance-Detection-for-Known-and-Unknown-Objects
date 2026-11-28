"""Evaluate the unknown-object module on objects the models have never seen.

The `*_base` models were trained with Knife, Mug, Bowl and Bottle held out
entirely, so every validation object of those four types is a genuinely
unknown object for them — and unlike a downloaded mesh, it has ground truth.
The four checks promised at Review 3:

  1. object identification  — does Gemini name the object correctly?
  2. affordance relevance   — are the actions it proposes the object's real ones?
                              (precision / recall against ground truth)
  3. region quality         — for each proposed action, does the pipeline find a
                              region whose points truly afford it?
  4. trust layer unchanged  — same decision code and config (hash recorded)

Each is compared with two references that need no LLM:
  scan     — try all 18 trained actions, keep those the model supports
  oracle   — a perfect LLM that proposes exactly the object's true actions

LLM answers are cached per model in outputs/unknown_eval/llm_cache/<model>/, so
each object is asked once. `--llm none` computes only the scan and oracle references.

Usage:
    python scripts/19_unknown_eval.py --llm ollama:qwen2.5vl:7b           # local, free
    python scripts/19_unknown_eval.py --llm gemini:gemini-3.8-flash       # needs GEMINI_API_KEY
    python scripts/19_unknown_eval.py --view single_view --limit-per-type 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.constants import AFFORDANCES  # noqa: E402
from src.data.dataset import AffordanceDataset  # noqa: E402
from src.decision.config import config_hash, load_config  # noqa: E402
from src.decision.discovery import discover, normalize_phrase, parse_llm  # noqa: E402
from src.decision.llm import LLM, cached_ask  # noqa: E402
from src.models.load import load_model  # noqa: E402
from src.models.open_vocab import OpenVocabEncoder, score_words  # noqa: E402
from src.utils.trust import offset_fix  # noqa: E402

OUT = ROOT / "outputs"
HELD = ["Knife", "Mug", "Bowl", "Bottle"]
SYNONYMS = {
    "Knife": ("knife", "blade", "dagger", "cleaver", "machete", "sword", "razor", "scalpel"),
    "Mug": ("mug", "cup", "teacup", "coffee cup", "tankard", "stein"),
    "Bowl": ("bowl", "basin", "dish"),
    "Bottle": ("bottle", "flask", "jug", "carafe", "vial", "decanter"),
    # asymmetric hold-out set (models *_asym, scripts/jobs/18_asymmetric_holdout.sh)
    "Scissors": ("scissors", "shears", "clippers", "snips"),
    "Faucet": ("faucet", "tap", "spigot", "spout", "mixer"),
    "Laptop": ("laptop", "notebook", "computer", "macbook", "netbook"),
    "Display": ("monitor", "display", "screen", "television", "tv", "computer"),
    "Microwave": ("microwave", "oven", "toaster oven"),
}
PRESENT = 0.005       # an action is part of an object's ground truth if >= 0.5% of its points afford it


def identified(category: str, llm_type: str | None) -> bool:
    t = normalize_phrase(llm_type or "")
    return any(normalize_phrase(s) in t for s in SYNONYMS[category])


def prf(pred: set, true: set) -> tuple[float, float]:
    p = len(pred & true) / len(pred) if pred else (1.0 if not true else 0.0)
    r = len(pred & true) / len(true) if true else 1.0
    return p, r


def region_precision(points: list, gt: np.ndarray, action: str) -> float | None:
    if not points or action not in AFFORDANCES:
        return None
    return float((gt[points, AFFORDANCES.index(action)] > 0.5).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", default="language_base")
    ap.add_argument("--reference-tag", default="baseline_base")
    ap.add_argument("--view", choices=["full_3d", "single_view"], default="full_3d")
    ap.add_argument("--limit-per-type", type=int, default=0, help="0 = every held-out validation object")
    ap.add_argument("--llm", default="ollama:qwen2.5vl:7b", help="ollama:<model>, gemini:<model>, or none")
    ap.add_argument("--prompt", choices=["vocab", "free"], default="vocab",
                    help="vocab: the prompt lists our 18 actions; free: the LLM uses its own words")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--held", nargs="*", default=None,
                    help="object types held out of the models' training (default: Knife Mug Bowl Bottle)")
    ap.add_argument("--no-grasp-family", action="store_true",
                    help="v1 behaviour: an LLM 'grasp' maps only to grasp, never to wrap grasp")
    args = ap.parse_args()
    t0 = time.time()
    global HELD
    HELD = args.held or HELD

    cfg = load_config()
    pf = np.load(OUT / "pos_fraction_train.npy")
    w = np.clip((1 - pf) / np.maximum(pf, 1e-6), 1.0, 50.0)
    llm = None if args.llm == "none" else LLM(args.llm, args.prompt)
    cache = OUT / "unknown_eval" / "llm_cache"
    print(f"LLM: {llm.name if llm else 'none — scan and oracle references only'}", flush=True)

    split = "val" if args.view == "full_3d" else "partial_val"
    ds = AffordanceDataset(split, num_points=1024, include_categories=HELD)
    dense = AffordanceDataset(split, num_points=None, include_categories=HELD)   # all 2,048 points, for the LLM's picture
    rows = list(range(len(ds)))
    if args.view == "single_view":                       # one camera view per object
        meta = json.loads((ROOT / "data/processed/partial_val/meta.json").read_text())
        rows = [i for i in rows if meta["view_idx"][ds.index[i]] == 0]
    if args.limit_per_type:
        per = defaultdict(list)
        for i in rows:
            per[ds.categories[i]].append(i)
        rows = sorted(i for c in per for i in per[c][:args.limit_per_type])
    print(f"{len(rows)} unknown objects ({args.view}): " + str(dict(Counter(ds.categories[i] for i in rows))), flush=True)

    lang, _ = load_model(args.model_tag, "language")
    ref, _ = load_model(args.reference_tag, "baseline")
    lang.to(args.device).eval(); ref.to(args.device).eval()
    enc = OpenVocabEncoder()
    assert enc.check_reproduces_training_vectors() > 0.9999, "open-vocabulary encoder does not reproduce training vectors"

    per_object, llm_failures = [], []
    for n, i in enumerate(rows):
        it = ds[i]
        xyz, gt, cat = it["xyz"].numpy(), it["label"].numpy(), it["category"]
        name = f"{split}_{int(ds.index[i])}"
        try:
            rec = cached_ask(dense[i]["xyz"].numpy(), cache, name, llm)
        except RuntimeError as e:          # LLM gave no usable answer even after retries: count it, go on
            print(f"  [llm failed on {name}] {str(e)[:200]}", flush=True)
            rec = None
            llm_failures.append(name)
        answer = rec["response"] if rec else None
        with torch.no_grad():
            x = torch.from_numpy(xyz[None]).to(args.device)
            p18 = offset_fix(lang(x).float().cpu().numpy(), w)[0]
            r18 = offset_fix(ref(x).float().cpu().numpy(), w)[0]
        words = [r["llm_action"] for r in parse_llm(answer)] if answer else []
        lw = score_words(lang, xyz, enc.encode(words), args.device) if words else None
        common = dict(model="language", ref_model="baseline", view=args.view,
                      object_type=(answer or {}).get("object_type"), seen_in_training=False,
                      meta={"row": name, "category": cat})
        res = discover(xyz, p18, r18, lw, answer, cfg, grasp_family=not args.no_grasp_family, **common)
        truth = {a for c, a in enumerate(AFFORDANCES) if (gt[:, c] > 0.5).mean() >= PRESENT}
        scan = set(res["scan_supported"])
        o = {"row": name, "category": cat, "truth": sorted(truth), "scan": sorted(scan),
             "llm_used": answer is not None, "llm_object": (answer or {}).get("object_type"),
             "identified": identified(cat, (answer or {}).get("object_type")) if answer else None,
             "llm_seconds": (rec or {}).get("seconds"),
             "llm_mapped": res["llm_mapped_actions"], "llm_unmapped": res["llm_unmapped_words"],
             "final": [f["action"] for f in res["final_map"]], "regions": {}, "open_vocab": []}
        # region quality: every action the model supports (scan), judged against ground truth
        for act in scan:
            sa = res["scan"][act]
            o["regions"][act] = {"trust": sa["trust_score"], "verdict": sa["verdict"],
                                 "precision": region_precision(sa["region_points"], gt, act), "in_truth": act in truth}
        # open vocabulary: the LLM's raw words scored directly
        for r in res["llm_actions"]:
            ov = r.get("open_vocab_result")
            if ov is None:
                continue
            entry = {"word": r["llm_action"], "mapped_to": r["mapped_to"], "supported": ov["supported"],
                     "trust": ov["trust_score"], "verdict": ov["verdict"]}
            if r["mapped_to"] and ov["supported"]:
                entry["precision_vs_mapped_truth"] = region_precision(ov["region_points"], gt, r["mapped_to"])
                mp = r.get("mapped_result")
                if mp and mp["supported"]:
                    a_, b_ = set(ov["region_points"]), set(mp["region_points"])
                    entry["iou_with_mapped_region"] = len(a_ & b_) / max(len(a_ | b_), 1)
            o["open_vocab"].append(entry)
        per_object.append(o)
        if (n + 1) % 10 == 0:
            print(f"  {n + 1}/{len(rows)} objects ({time.time() - t0:.0f}s)", flush=True)

    report = summarise(per_object, cfg)
    report["llm_model"] = llm.name if llm else None
    report["setup"] = {"view": args.view, "model": args.model_tag, "reference": args.reference_tag,
                       "llm_model": llm.name if llm else None, "prompt": args.prompt,
                       "trust_config_hash": config_hash(cfg), "objects": len(per_object),
                       "present_threshold": PRESENT, "llm_failures": llm_failures, "grasp_family": not args.no_grasp_family, "held_out": HELD, "date": time.strftime("%Y-%m-%d %H:%M")}
    out = Path(args.out or OUT / "logs" / f"unknown_eval_{args.view}_{llm.slug if llm else 'nollm'}.json")
    out.write_text(json.dumps({"report": report, "objects": per_object}, indent=2))
    print_report(report)
    print(f"\n[saved] {out}  ({time.time() - t0:.0f}s)")


def summarise(objs: list, cfg: dict) -> dict:
    rep = {}
    used = [o for o in objs if o["llm_used"]]
    if used:
        rep["identification"] = {c: float(np.mean([o["identified"] for o in used if o["category"] == c]))
                                 for c in HELD if any(o["category"] == c for o in used)}
        rep["identification"]["all"] = float(np.mean([o["identified"] for o in used]))
        rep["llm_object_names"] = {c: Counter(o["llm_object"] for o in used if o["category"] == c).most_common(5)
                                   for c in HELD}
    sets = {"scan (no LLM)": lambda o: set(o["scan"]),
            "oracle (perfect LLM) ∩ scan": lambda o: set(o["truth"]) & set(o["scan"])}
    if used:
        sets["LLM proposals"] = lambda o: set(o["llm_mapped"])
        sets["LLM ∩ scan (final map)"] = lambda o: set(o["final"])
    rel = {}
    for name, f in sets.items():
        pool = used if name.startswith("LLM") else objs
        ps, rs, ns = zip(*[(*prf(f(o), set(o["truth"])), len(f(o))) for o in pool])
        rel[name] = {"precision": float(np.mean(ps)), "recall": float(np.mean(rs)), "actions_per_object": float(np.mean(ns))}
    rep["affordance_relevance"] = rel
    reg = {}
    for name, pick in (("all supported regions (scan)", lambda o, a: True),
                       ("regions for true actions", lambda o, a: o["regions"][a]["in_truth"]),
                       ("regions for false actions", lambda o, a: not o["regions"][a]["in_truth"])):
        vals = [o["regions"][a] for o in objs for a in o["regions"] if pick(o, a)]
        if vals:
            prec = [v["precision"] for v in vals if v["precision"] is not None]
            reg[name] = {"n": len(vals), "mean_precision": float(np.mean(prec)),
                         "correct_rate": float(np.mean([p >= 0.5 for p in prec])),
                         "mean_trust": float(np.mean([v["trust"] for v in vals])),
                         "verdicts": dict(Counter(v["verdict"] for v in vals))}
    if used:
        vals = [o["regions"][a] for o in used for a in o["final"] if a in o["regions"]]
        if vals:
            prec = [v["precision"] for v in vals]
            reg["final map (LLM ∩ scan)"] = {"n": len(vals), "mean_precision": float(np.mean(prec)),
                                             "correct_rate": float(np.mean([p >= 0.5 for p in prec])),
                                             "mean_trust": float(np.mean([v["trust"] for v in vals])),
                                             "verdicts": dict(Counter(v["verdict"] for v in vals))}
        ov = [e for o in used for e in o["open_vocab"]]
        if ov:
            m = [e for e in ov if e["mapped_to"]]
            rep["open_vocabulary"] = {
                "llm_words": len(ov), "mapped_words": len(m), "unmapped_words": len(ov) - len(m),
                "supported_rate_mapped": float(np.mean([e["supported"] for e in m])) if m else None,
                "supported_rate_unmapped": float(np.mean([e["supported"] for e in ov if not e["mapped_to"]]))
                if len(ov) > len(m) else None,
                "mean_iou_with_mapped_region": float(np.mean([e["iou_with_mapped_region"] for e in m
                                                              if "iou_with_mapped_region" in e]))
                if any("iou_with_mapped_region" in e for e in m) else None,
                "precision_vs_truth": float(np.mean([e["precision_vs_mapped_truth"] for e in m
                                                     if e.get("precision_vs_mapped_truth") is not None]))
                if any(e.get("precision_vs_mapped_truth") is not None for e in m) else None}
    rep["region_quality"] = reg
    rep["trust_layer"] = {"config_hash": config_hash(cfg), "weights": {k: v["weight"] for k, v in cfg["factors"].items()},
                          "note": "decision code and configuration unchanged; unknown objects are marked unseen, "
                                  "so verdicts are capped at Conditionally Trusted (C5)"}
    return rep


def print_report(rep: dict) -> None:
    print("\n" + "=" * 90)
    if "identification" in rep:
        print(f"1. OBJECT IDENTIFICATION ({rep.get('llm_model', 'LLM')})")
        for c, v in rep["identification"].items():
            print(f"   {c:8s} {v:.0%}")
        for c, names in rep["llm_object_names"].items():
            print(f"   {c:8s} named as: {names}")
    print("2. AFFORDANCE RELEVANCE (vs ground-truth actions of each object)")
    for k, v in rep["affordance_relevance"].items():
        print(f"   {k:30s} precision {v['precision']:.2f}  recall {v['recall']:.2f}  "
              f"actions/object {v['actions_per_object']:.1f}")
    print("3. REGION QUALITY (region correct = >= 50% of its points truly afford the action)")
    for k, v in rep["region_quality"].items():
        print(f"   {k:30s} n {v['n']:4d}  mean precision {v['mean_precision']:.2f}  correct {v['correct_rate']:.0%}  "
              f"mean trust {v['mean_trust']:.1f}  {v['verdicts']}")
    if "open_vocabulary" in rep:
        print("   open vocabulary:", rep["open_vocabulary"])
    print(f"4. TRUST LAYER: config {rep['trust_layer']['config_hash']} — {rep['trust_layer']['note']}")


if __name__ == "__main__":
    main()
