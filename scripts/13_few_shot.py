"""Few-shot: add unseen object types from k examples — accuracy, trust, forgetting.

The base model was trained with whole object types held out
(`03_train.py --exclude-categories Knife Mug Bowl Bottle`): it has learned all 18
actions, but has never seen a knife, mug, bowl or bottle. Here we give it k
examples of each new object type and measure:

    accuracy   on the new objects — full 3D and real 2.5-D single-camera views
    trust      the full trust suite (src/utils/trust.py) on the new objects, for
               four versions of the scores: as trained; temperature and Platt
               scaling fitted on KNOWN-object data (all you have for an object
               you have just added); the closed-form offset fix, which needs
               no data at all; and the offset fix moved to the new object's own
               action frequencies — read from the k examples (offset_prior_k),
               or estimated per cloud by EM with no labels (offset_em_cloud)
    forgetting accuracy on the known objects after adding the new ones

Two ways to add the new objects ("learning space" = trainable parameters):
    head   backbone frozen (BatchNorm statistics too); only the scoring layers learn
    full   everything learns (upper bound, most parameters)
k = 0 is the base model as-is: how far the 18 learned actions transfer to
objects it has never seen.

Each adaptation run gets the same budget: a fixed number of steps, every batch
half new-object examples and half replay from a fixed pool of known-object
shapes (so the model is not simply overwritten). Every run starts from the same
base checkpoint and is scored on identical, pre-sampled test clouds.

Usage:
    python scripts/13_few_shot.py --base-tag baseline_base --model baseline
    python scripts/13_few_shot.py --base-tag language_base --model language
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.constants import AFFORDANCES  # noqa: E402
from src.data.dataset import AffordanceDataset, collate  # noqa: E402
from src.models.load import load_model  # noqa: E402
from src.utils.metrics import summarise  # noqa: E402
from src.utils.trust import (apply_affine, em_label_shift, fit_affine, frequencies_from_examples,  # noqa: E402
                             offset_fix, prior_shift, sigmoid, trust_report)

OUT = Path(__file__).resolve().parents[1] / "outputs"
HELD = ["Knife", "Mug", "Bowl", "Bottle"]
VARIANTS = ("as_trained", "temperature_known", "platt_known", "offset_fix",
            "offset_prior_k", "offset_em_cloud", "platt_known_em_cloud")


def materialise(ds: AffordanceDataset, positions=None) -> list[dict]:
    """Pre-sample a test set once, so every run is scored on identical clouds."""
    positions = range(len(ds)) if positions is None else positions
    items = [ds[int(i)] for i in positions]
    return [collate(items[i:i + 16]) for i in range(0, len(items), 16)]


@torch.no_grad()
def logits_of(model, batches, device):
    model.eval()
    L, G, C = [], [], []
    for b in batches:
        o = model(b["xyz"].to(device))
        L.append((o["logit"] if isinstance(o, dict) else o).float().cpu().numpy())
        G.append(b["label"].numpy())
        C.extend(b["category"])
    return np.concatenate(L), np.concatenate(G), np.array(C)


def evaluate(model, tests, device, w, pf, priors=None) -> dict:
    """Accuracy on the raw scores; the trust suite for every calibration variant.
    Temperature and Platt are fitted on known-object data only. `priors` maps a
    new object type to its action frequencies, read from its k examples."""
    Lk, Gk, _ = logits_of(model, tests["known_cal"], device)
    ta, tb = fit_affine(Lk, Gk, per_channel_scale=False, shift=False)
    pa, pb = fit_affine(Lk, Gk, per_channel_scale=True, shift=True)
    out = {}
    for name in ("new_full", "new_2p5d", "known_full"):
        L, G, C = logits_of(model, tests[name], device)
        m = summarise(sigmoid(L), G, AFFORDANCES)
        off, pl = offset_fix(L, w), apply_affine(L, pa, pb)
        trust = {"as_trained": trust_report(sigmoid(L), G),
                 "temperature_known": trust_report(apply_affine(L, ta, tb), G),
                 "platt_known": trust_report(pl, G),
                 "offset_fix": trust_report(off, G)}
        if name != "known_full":
            if priors:
                pi1 = np.stack([priors[c] for c in C])[:, None, :]          # [N, 1, C] per cloud
                trust["offset_prior_k"] = trust_report(prior_shift(off, pf, pi1), G)
            trust["offset_em_cloud"] = trust_report(em_label_shift(off, pf, per_cloud=True)[0], G)
            trust["platt_known_em_cloud"] = trust_report(em_label_shift(pl, pf, per_cloud=True)[0], G)
        r = {"mIoU_best": m["mIoU_best_thr"], "AUC": m["AUC"], "trust": trust}
        if name == "new_full":
            r["per_category_mIoU_best"] = {
                c: summarise(sigmoid(L[C == c]), G[C == c], AFFORDANCES)["mIoU_best_thr"]
                for c in sorted(set(C))}
        out[name] = r
    return out


def example_frequencies(novel: AffordanceDataset) -> dict:
    """Action frequencies per new object type, from its k labelled examples."""
    by_cat: dict[str, list] = {}
    for i in range(len(novel)):
        it = novel[i]
        by_cat.setdefault(it["category"], []).append(it["label"].numpy())
    return {c: frequencies_from_examples(np.stack(v)) for c, v in by_cat.items()}


def adapt(model, mode, novel, replay, pos_weight, args, device, seed) -> int:
    """Fine-tune in place. Returns the number of trainable parameters."""
    for p in model.parameters():
        p.requires_grad_(False)
    groups = [m for n, m in model.named_children() if n not in ("encoder", "clip")] \
        if mode == "head" else [m for n, m in model.named_children() if n != "clip"]
    params = [p for g in groups for p in g.parameters()]
    # the language models keep their scale and shared offset as bare parameters
    params += [p for _, p in model.named_parameters(recurse=False)]
    for p in params:
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in params)

    opt = torch.optim.AdamW(params, lr=args.lr_head if mode == "head" else args.lr_full,
                            weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    rng = np.random.default_rng(seed)
    half = args.batch_size // 2
    model.train()
    if mode == "head":
        model.encoder.eval()        # frozen backbone keeps its BatchNorm statistics
    for _ in range(args.steps):
        items = [novel[int(i)] for i in rng.integers(0, len(novel), half)] + \
                [replay[int(i)] for i in rng.choice(args.replay_pool, half, replace=False)]
        b = collate(items)
        loss = crit(model(b["xyz"].to(device)), b["label"].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
    return n_train


def _gap(r: dict, split: str, variant: str) -> float:
    if variant not in r[split]["trust"]:
        return float("nan")
    v = r[split]["trust"][variant]["promise_gap"]
    return float("nan") if v is None else v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-tag", required=True)
    ap.add_argument("--model", choices=["baseline", "language", "vl"], required=True)
    ap.add_argument("--held", nargs="+", default=HELD)
    ap.add_argument("--ks", nargs="+", type=int, default=[0, 1, 2, 5, 10, 20, 50])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--modes", nargs="+", default=["head", "full"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-full", type=float, default=1e-4)
    ap.add_argument("--replay-pool", type=int, default=200, help="known-object shapes for replay")
    ap.add_argument("--base-eval", type=int, default=300,
                    help="known-object val shapes for forgetting (and as many again for fitting calibrators)")
    ap.add_argument("--num-points", type=int, default=1024)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out-suffix", default="", help="results go to few_shot_<base-tag><suffix>.json")
    args = ap.parse_args()
    device = torch.device(args.device)
    held = args.held

    pf = np.load(OUT / "pos_fraction_train.npy")
    w = np.clip((1 - pf) / np.maximum(pf, 1e-6), 1.0, 50.0)
    pos_weight = torch.tensor(w, dtype=torch.float32, device=device)

    print("pre-sampling test sets ...", flush=True)
    known = AffordanceDataset("val", num_points=args.num_points, exclude_categories=held)
    pos = np.linspace(0, len(known) - 1, 2 * args.base_eval).astype(int)
    tests = {
        "new_full": materialise(AffordanceDataset("val", num_points=args.num_points, include_categories=held)),
        "new_2p5d": materialise(AffordanceDataset("partial_val", num_points=args.num_points,
                                                  include_categories=held)),
        "known_full": materialise(known, pos[0::2]),   # forgetting check
        "known_cal": materialise(known, pos[1::2]),    # where temperature / Platt are fitted
    }
    print({k: sum(len(b["category"]) for b in v) for k, v in tests.items()}, "clouds", flush=True)
    replay_ds = AffordanceDataset("train", augment=True, num_points=args.num_points,
                                  exclude_categories=held, seed=123)
    replay_ds.index = np.random.default_rng(123).choice(replay_ds.index, args.replay_pool, replace=False)
    replay_ds.categories = [replay_ds.all_categories[i] for i in replay_ds.index]

    out_path = OUT / "logs" / f"few_shot_{args.base_tag}{args.out_suffix}.json"
    rows = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {(r["mode"], r["k"], r["seed"]) for r in rows}

    plan = [("none", 0, 0)] if 0 in args.ks else []
    plan += [(m, k, s) for k in args.ks if k > 0 for m in args.modes for s in args.seeds]
    print(f"{len(plan)} runs ({len(done)} already done)\n", flush=True)
    print(f"{'mode':5s} {'k':>3s} {'seed':>4s} | {'new 3D':>7s} {'new 2.5D':>8s} | "
          f"{'ECE raw→fix':>15s} {'gap raw→fix':>13s} | {'known 3D':>8s} | {'params':>9s} {'secs':>5s}")

    for mode, k, seed in plan:
        if (mode, k, seed) in done:
            continue
        t0 = time.time()
        model, _ = load_model(args.base_tag, args.model)
        model.to(device)
        n_train, priors = 0, None
        if k > 0:
            novel = AffordanceDataset("train", augment=True, num_points=args.num_points,
                                      include_categories=held, max_per_category=k, seed=seed)
            priors = example_frequencies(novel)
            n_train = adapt(model, mode, novel, replay_ds, pos_weight, args, device, seed)
        r = {"mode": mode, "k": k, "seed": seed, "trainable_params": n_train,
             **evaluate(model, tests, device, w, pf, priors)}
        r["secs"] = time.time() - t0
        rows.append(r)
        out_path.write_text(json.dumps(rows, indent=2))
        tr = r["new_full"]["trust"]
        print(f"{mode:5s} {k:3d} {seed:4d} | {r['new_full']['mIoU_best']:7.4f} {r['new_2p5d']['mIoU_best']:8.4f} | "
              f"{tr['as_trained']['ece']:.4f}→{tr['offset_fix']['ece']:.4f} "
              f"{_gap(r, 'new_full', 'as_trained'):.3f}→{_gap(r, 'new_full', 'offset_fix'):.3f}"
              f"→{_gap(r, 'new_full', 'offset_prior_k'):.3f} | "
              f"{r['known_full']['mIoU_best']:8.4f} | {n_train:9,d} {r['secs']:5.0f}", flush=True)
        del model

    # summary: mean over seeds — accuracy, then trust on the new objects (full 3D, then 2.5-D)
    print(f"\nSUMMARY ({args.base_tag}) — accuracy, mean ± std over seeds")
    print(f"{'mode':5s} {'k':>3s} | {'new 3D':>13s} {'new 2.5D':>13s} | {'known 3D':>8s}")
    groups = [(mode, k) for mode in ["none"] + args.modes for k in args.ks]
    for mode, k in groups:
        rs = [r for r in rows if r["mode"] == mode and r["k"] == k]
        if rs:
            a_ = np.array([r["new_full"]["mIoU_best"] for r in rs])
            b_ = np.array([r["new_2p5d"]["mIoU_best"] for r in rs])
            print(f"{mode:5s} {k:3d} | {a_.mean():.4f}±{a_.std():.4f} {b_.mean():.4f}±{b_.std():.4f} | "
                  f"{np.mean([r['known_full']['mIoU_best'] for r in rs]):8.4f}")
    for split, title in (("new_full", "NEW objects, full 3D"), ("new_2p5d", "NEW objects, single view (2.5-D)")):
        print(f"\nTRUST on {title} — ECE / promise gap, mean over seeds")
        print(f"{'mode':5s} {'k':>3s} | " + "  ".join(f"{v[:14]:>14s}" for v in VARIANTS))
        for mode, k in groups:
            rs = [r for r in rows if r["mode"] == mode and r["k"] == k]
            if not rs:
                continue
            cells = []
            for v in VARIANTS:
                e = [r[split]["trust"][v]["ece"] for r in rs if v in r[split]["trust"]]
                g = [_gap(r, split, v) for r in rs]
                cells.append("n/a" if not e else f"{np.mean(e):.4f}/{np.nanmean(g):.3f}")
            print(f"{mode:5s} {k:3d} | " + "  ".join(f"{c:>14s}" for c in cells))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
