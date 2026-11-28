"""Step 2 — train the two-path model (Path A semantic + Path B geometric).

Reports, every epoch, the three numbers that decide whether the idea works:

  mIoU          — must be at least as good as the single-path baseline
  disagreement  — mean |P_A - P_B|. If this collapses toward 0 the paths have
                  converged and the confidence signal is dead. THE number.
  ECE           — calibration; should improve over the baseline

Also reports mIoU for each path alone. If one path is near zero it has
collapsed and is contributing nothing, which the fused metric would hide.

Usage:
    python scripts/06_train_twopath.py --smoke
    python scripts/06_train_twopath.py --epochs 40 --num-points 1024 --tag twopath_1024
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.constants import AFFORDANCES, AFFORDANCE_DISPLAY  # noqa: E402
from src.data.dataset import AffordanceDataset, collate  # noqa: E402
from src.models.two_path import TwoPathAffordanceNet  # noqa: E402
from src.utils.losses import two_path_loss  # noqa: E402
from src.utils.metrics import summarise, disagreement_error_auroc, risk_coverage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def pick_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int | None = None) -> dict:
    model.eval()
    pf, pa, pb, gts, dis = [], [], [], [], []
    for i, b in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        o = model(b["xyz"].to(device))
        pf.append(torch.sigmoid(o["logit"]).float().cpu().numpy())
        pa.append(torch.sigmoid(o["logit_a"]).float().cpu().numpy())
        pb.append(torch.sigmoid(o["logit_b"]).float().cpu().numpy())
        dis.append(model.disagreement(o["logit_a"], o["logit_b"]).float().cpu().numpy())
        gts.append(b["label"].numpy())

    gt = np.concatenate(gts)
    m = summarise(np.concatenate(pf), gt, AFFORDANCES)
    m["mIoU_a"] = summarise(np.concatenate(pa), gt, AFFORDANCES)["mIoU"]
    m["mIoU_b"] = summarise(np.concatenate(pb), gt, AFFORDANCES)["mIoU"]
    pf_all, dis_all = np.concatenate(pf), np.concatenate(dis)
    m["disagreement"] = float(dis_all.mean())
    # The metric that actually tests the thesis: does disagreement find errors?
    m["disagree_auroc"] = disagreement_error_auroc(pf_all, gt, dis_all)
    m["risk_coverage"] = risk_coverage(pf_all, gt, 1.0 - dis_all)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--num-points", type=int, default=1024)
    ap.add_argument("--geom-dim", type=int, default=256)
    ap.add_argument("--wide-path-a", action="store_true",
                    help="deeper/wider Path A projection")
    ap.add_argument("--anchor-rank", type=int, default=0,
                    help="low-rank anchor adapter; 0 = anchors fully frozen")
    ap.add_argument("--per-channel-temp", action="store_true")
    ap.add_argument("--w-a", type=float, default=0.5, help="weight on Path A's own BCE")
    ap.add_argument("--w-b", type=float, default=0.5, help="weight on Path B's own BCE")
    ap.add_argument("--w-decorr", type=float, default=1.0,
                    help="raise this if disagreement collapses toward 0")
    ap.add_argument("--text", default="affordance_text.npy",
                    help="centred anchors; affordance_text_raw.npy for the ablation")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pos-weight-cap", type=float, default=50.0)
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="twopath")
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"device: {device}")

    text = np.load(OUT / "text" / args.text)
    print(f"text anchors: {args.text} {text.shape}")
    text_t = torch.from_numpy(text).float()

    train_ds = AffordanceDataset("train", augment=True, num_points=args.num_points)
    val_ds = AffordanceDataset("val", augment=False, num_points=args.num_points)
    if args.smoke:
        train_ds.index = train_ds.index[:64]; train_ds.categories = train_ds.categories[:64]
        val_ds.index = val_ds.index[:32]; val_ds.categories = val_ds.categories[:32]
        args.epochs, args.eval_batches = 2, 2
    print(f"train {len(train_ds)} | val {len(val_ds)} | {args.num_points} pts")

    workers = 0 if device.type == "mps" else 4
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=workers, collate_fn=collate, drop_last=True)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=workers, collate_fn=collate)

    cache = OUT / "pos_fraction_train.npy"
    pos_frac = np.load(cache) if cache.exists() else AffordanceDataset("train").positive_fraction()
    if not cache.exists():
        np.save(cache, pos_frac)
    pw = np.clip((1 - pos_frac) / np.maximum(pos_frac, 1e-6), 1.0, args.pos_weight_cap)
    pos_weight = torch.tensor(pw, dtype=torch.float32, device=device)

    model = TwoPathAffordanceNet(text_t, k=args.k, geom_dim=args.geom_dim,
                                 wide_path_a=args.wide_path_a,
                                 anchor_rank=args.anchor_rank,
                                 per_channel_temp=args.per_channel_temp).to(device)
    print(f"model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params "
          f"(text anchors frozen: {not model.text.requires_grad})")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    hist: list[dict] = []
    best = -1.0
    (OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        t0, agg, nb = time.time(), {}, 0
        for b in train_ld:
            xyz, lab = b["xyz"].to(device), b["label"].to(device)
            out = model(xyz)
            loss, parts = two_path_loss(out, lab, pos_weight,
                                        w_a=args.w_a, w_b=args.w_b, w_decorr=args.w_decorr)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            nb += 1
            if nb % 50 == 0:
                print(f"  ep{ep} [{nb}/{len(train_ld)}] loss {agg['loss']/nb:.4f} "
                      f"| disagree {agg['disagreement']/nb:.4f} "
                      f"| decorr {agg['l_decorr']/nb:.5f} "
                      f"({(time.time()-t0)/nb:.2f}s/it)", flush=True)
        sched.step()
        tr = {k: v / max(nb, 1) for k, v in agg.items()}

        m = evaluate(model, val_ld, device, max_batches=args.eval_batches)
        row = {"epoch": ep, "secs": time.time() - t0,
               **{f"train_{k}": v for k, v in tr.items()},
               **{k: m[k] for k in ("mIoU", "mIoU_a", "mIoU_b", "AUC", "SIM", "MAE",
                                    "ECE", "disagreement", "disagree_auroc")},
               "anchor_drift": model.anchor_drift()}
        hist.append(row)

        print(f"[ep {ep:3d}] mIoU {m['mIoU']:.4f} (A {m['mIoU_a']:.4f} / B {m['mIoU_b']:.4f}) "
              f"| AUC {m['AUC']:.4f} | ECE {m['ECE']:.4f} "
              f"| DIS {m['disagreement']:.4f} "
              f"| DIS-AUROC {m['disagree_auroc']:.4f} | {row['secs']:.0f}s", flush=True)
        if m["disagreement"] < 0.01:
            print("  !! disagreement has collapsed — raise --w-decorr", flush=True)

        (OUT / "logs" / f"{args.tag}_history.json").write_text(json.dumps(hist, indent=2))
        if m["mIoU"] > best:
            best = m["mIoU"]
            torch.save({"model": model.state_dict(), "epoch": ep, "metrics": m,
                        "args": vars(args)}, OUT / "checkpoints" / f"{args.tag}_best.pt")

    print("\nfull validation on the best checkpoint ...")
    ck = torch.load(OUT / "checkpoints" / f"{args.tag}_best.pt", map_location=device,
                    weights_only=False)
    model.load_state_dict(ck["model"])
    final = evaluate(model, val_ld, device)
    final["gate"] = {AFFORDANCES[i]: v for i, v in model.gate_report().items()}
    (OUT / "logs" / f"{args.tag}_final.json").write_text(json.dumps(final, indent=2))

    print(f"BEST (ep {ck['epoch']}): mIoU {final['mIoU']:.4f} "
          f"(A {final['mIoU_a']:.4f} / B {final['mIoU_b']:.4f}) "
          f"AUC {final['AUC']:.4f} ECE {final['ECE']:.4f} "
          f"disagree {final['disagreement']:.4f} "
          f"dis-auroc {final['disagree_auroc']:.4f} drift {model.anchor_drift():.4f}")
    print("\nfusion gate  (1.0 = relies on semantics, 0.0 = relies on geometry):")
    for a in AFFORDANCES:
        print(f"  {AFFORDANCE_DISPLAY[a]:12s} {final['gate'][a]:.3f}")


if __name__ == "__main__":
    main()
