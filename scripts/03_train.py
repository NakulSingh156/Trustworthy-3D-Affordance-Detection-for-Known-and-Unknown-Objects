"""Train any of the three models on all 18 affordances: --model baseline | language | vl.

The shape-only baseline is the number the vision-language models must reach. Nothing clever on
purpose: shared DGCNN trunk, one 18-way per-point head, weighted BCE.

The one non-obvious choice is the loss. Only ~1% of (point, affordance)
pairs are positive, so plain BCE converges instantly to predicting zeros for
every channel and reports a beautiful loss. We use per-channel pos_weight
computed from the training set, capped so the rare channels (`lift`, 0.5% of
shapes) do not blow the gradients up.

Usage:
    python scripts/03_train.py --model baseline --epochs 25 --tag baseline_e25
    python scripts/03_train.py --model language --epochs 25 --tag language_e25
    python scripts/03_train.py --model vl --views 4 --epochs 25 --tag vl_e25
    python scripts/03_train.py --smoke        # 2 min sanity run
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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.constants import AFFORDANCES, AFFORDANCE_DISPLAY  # noqa: E402
from src.data.dataset import AffordanceDataset, collate  # noqa: E402
from src.models.dgcnn import BaselineAffordanceNet  # noqa: E402
from src.utils.metrics import summarise  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int | None = None) -> dict:
    model.eval()
    preds, gts = [], []
    for i, b in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        logits = model(b["xyz"].to(device))
        preds.append(torch.sigmoid(logits).float().cpu().numpy())
        gts.append(b["label"].numpy())
    return summarise(np.concatenate(preds), np.concatenate(gts), AFFORDANCES)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--num-points", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pos-weight-cap", type=float, default=50.0)
    ap.add_argument("--eval-batches", type=int, default=40,
                    help="val batches per epoch; full val only at the end")
    ap.add_argument("--smoke", action="store_true", help="tiny run to prove the loop works")
    ap.add_argument("--exclude-categories", nargs="*", default=[],
                    help="object types to hold out entirely, for the few-shot study (13_few_shot.py)")
    ap.add_argument("--view-aug", type=float, default=0.0,
                    help="probability a training cloud is cut to one random camera's view (synthetic 2.5-D)")
    ap.add_argument("--legacy-rotation", action="store_true",
                    help="reproduce pre-13-Oct runs (augmentation rotated about z, a horizontal axis)")
    ap.add_argument("--select", choices=["auc", "miou"], default="auc",
                    help="checkpoint selection; runs before 12 Oct 2026 used miou (mIoU@0.5)")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--model", choices=["baseline", "language", "vl"], default="baseline",
                    help="language = CLIP-text-grounded (src/models/language.py); "
                         "vl = + CLIP image features from rendered views (vision_language.py)")
    ap.add_argument("--views", type=int, default=6, help="--model vl: rendered views per shape")
    ap.add_argument("--render-res", type=int, default=320, help="--model vl: render size (px)")
    ap.add_argument("--text", default="affordance_text.npy",
                    help="frozen CLIP anchors for --model language")
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"device: {device}")

    held = args.exclude_categories or None
    train_ds = AffordanceDataset("train", augment=True, num_points=args.num_points,
                                 legacy_rotation=args.legacy_rotation, exclude_categories=held,
                                 view_aug=args.view_aug)
    val_ds = AffordanceDataset("val", augment=False, num_points=args.num_points,
                               exclude_categories=held)
    if held:
        print(f"held out (never seen in training or model selection): {', '.join(held)}")
    if args.smoke:
        train_ds.index = train_ds.index[:64]
        train_ds.categories = train_ds.categories[:64]
        val_ds.index = val_ds.index[:32]
        val_ds.categories = val_ds.categories[:32]
        args.epochs, args.eval_batches = 2, 2
    print(f"train {len(train_ds)} shapes | val {len(val_ds)} shapes | {args.num_points} pts")

    # MPS does not play well with multiple workers on some torch builds.
    workers = 0 if device.type == "mps" else args.workers
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=workers, collate_fn=collate, drop_last=True)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=workers, collate_fn=collate)

    # Per-epoch eval subset: STRIDED over val, because val is stored grouped by
    # category and the first few hundred shapes are almost all chairs.
    eval_ds = AffordanceDataset("val", augment=False, num_points=args.num_points)
    n_eval = min(len(val_ds.index), args.eval_batches * args.batch_size)
    keep = np.linspace(0, len(val_ds.index) - 1, n_eval).astype(int)
    eval_ds.index = [val_ds.index[i] for i in keep]
    eval_ds.categories = [val_ds.categories[i] for i in keep]
    eval_ld = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=workers, collate_fn=collate)

    # --- class weighting -------------------------------------------------
    cache = OUT / "pos_fraction_train.npy"
    if cache.exists():
        pos_frac = np.load(cache)
    else:
        print("computing per-channel positive fraction (once) ...")
        pos_frac = AffordanceDataset("train").positive_fraction()
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(cache, pos_frac)
    pw = np.clip((1 - pos_frac) / np.maximum(pos_frac, 1e-6), 1.0, args.pos_weight_cap)
    print("positive fraction / pos_weight per channel:")
    for c, a in enumerate(AFFORDANCES):
        print(f"  {AFFORDANCE_DISPLAY[a]:12s} {100*pos_frac[c]:6.3f}%   w={pw[c]:5.1f}")
    pos_weight = torch.tensor(pw, dtype=torch.float32, device=device)

    if args.model == "language":
        from src.models.language import LanguageAffordanceNet
        text = torch.from_numpy(np.load(OUT / "text" / args.text)).float()
        model = LanguageAffordanceNet(text, k=args.k).to(device)
    elif args.model == "vl":
        from src.models.vision_language import VisionLanguageAffordanceNet
        text = torch.from_numpy(np.load(OUT / "text" / args.text)).float()
        model = VisionLanguageAffordanceNet(text, k=args.k, n_views=args.views,
                                            render_res=args.render_res).to(device)
    else:
        model = BaselineAffordanceNet(num_affordances=len(AFFORDANCES), k=args.k).to(device)
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"model: {n_param:.2f}M trainable params")

    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    hist: list[dict] = []
    best = -1.0
    OUT.joinpath("checkpoints").mkdir(parents=True, exist_ok=True)
    OUT.joinpath("logs").mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for b in train_ld:
            xyz, lab = b["xyz"].to(device), b["label"].to(device)
            loss = crit(model(xyz), lab)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item(); nb += 1
            if nb % 50 == 0:
                print(f"  ep{ep} [{nb}/{len(train_ld)}] loss {tot/nb:.4f} "
                      f"({(time.time()-t0)/nb:.2f}s/it)", flush=True)
        sched.step()

        m = evaluate(model, eval_ld, device)
        row = {"epoch": ep, "train_loss": tot / max(nb, 1), "secs": time.time() - t0, **{
            k: m[k] for k in ("mIoU", "AUC", "SIM", "MAE", "ECE")}}
        hist.append(row)
        if args.model in ("language", "vl"):
            row["logit_scale"] = float(model.logit_scale.exp())
            row["bias"] = float(model.bias)
        print(f"[ep {ep:3d}] loss {row['train_loss']:.4f} | mIoU {m['mIoU']:.4f} "
              f"AUC {m['AUC']:.4f} SIM {m['SIM']:.4f} ECE {m['ECE']:.4f} "
              f"| {row['secs']:.0f}s", flush=True)

        (OUT / "logs" / f"{args.tag}_history.json").write_text(json.dumps(hist, indent=2))
        # Select on AUC: threshold-free, so not distorted by the over-confidence
        # that makes mIoU@0.5 swing between epochs. Last epoch is always kept too.
        torch.save({"model": model.state_dict(), "epoch": ep, "metrics": m,
                    "args": vars(args)}, OUT / "checkpoints" / f"{args.tag}_last.pt")
        score = m["AUC"] if args.select == "auc" else m["mIoU"]
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": ep, "metrics": m,
                        "args": vars(args)},
                       OUT / "checkpoints" / f"{args.tag}_best.pt")

    print("\nfull validation on the best checkpoint ...")
    ck = torch.load(OUT / "checkpoints" / f"{args.tag}_best.pt", map_location=device,
                    weights_only=False)
    model.load_state_dict(ck["model"])
    final = evaluate(model, val_ld, device)
    (OUT / "logs" / f"{args.tag}_final.json").write_text(json.dumps(final, indent=2))
    print(f"BEST (ep {ck['epoch']}): mIoU {final['mIoU']:.4f} AUC {final['AUC']:.4f} "
          f"SIM {final['SIM']:.4f} ECE {final['ECE']:.4f}")
    print("\nper-affordance IoU:")
    for a in AFFORDANCES:
        v = final["per_channel"][a]["IoU"]
        print(f"  {AFFORDANCE_DISPLAY[a]:12s} {'  n/a' if v is None else f'{v:6.4f}'}")


if __name__ == "__main__":
    main()
