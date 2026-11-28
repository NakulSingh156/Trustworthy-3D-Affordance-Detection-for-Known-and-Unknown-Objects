"""How much does CLIP's image encoder know about affordances — with no training?

Each point's CLIP image feature (rendered views, MaskCLIP dense tokens; see
src/models/clip_views.py) is compared with the CLIP text embedding of each
affordance. No 3D network, no labels, no training. The per-affordance AUC says
whether the frozen vision-language model already ranks e.g. handle points as
more "graspable" than the rest.

Reported for raw and mean-centred text anchors, on full shapes and on real
2.5-D partial views. 0.5 = no knowledge; the trained baseline is ~0.97.

Usage:
    python scripts/12_zero_shot_clip.py --limit 600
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
from src.data.constants import AFFORDANCES, AFFORDANCE_DISPLAY  # noqa: E402
from src.data.dataset import AffordanceDataset, collate  # noqa: E402
from src.models.clip_views import ClipPointFeaturizer  # noqa: E402
from src.utils.metrics import auc_per_channel  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs"


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "partial_val"])
    ap.add_argument("--limit", type=int, default=600, help="clouds per split, strided")
    ap.add_argument("--num-points", type=int, default=1024)
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--render-res", type=int, default=320)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    clip = ClipPointFeaturizer(n_views=args.views, res=args.render_res).to(args.device)
    anchors = {name: torch.from_numpy(np.load(OUT / "text" / f)).float().to(args.device)
               for name, f in (("raw", "affordance_text_raw.npy"),
                               ("centred", "affordance_text.npy"))}
    anchors = {k: v / v.norm(dim=-1, keepdim=True) for k, v in anchors.items()}

    report = {}
    for split in args.splits:
        ds = AffordanceDataset(split, augment=False, num_points=args.num_points)
        if args.limit:
            keep = np.linspace(0, len(ds.index) - 1, args.limit).astype(int)
            ds.index = [ds.index[i] for i in keep]
            ds.categories = [ds.categories[i] for i in keep]
        S = {k: [] for k in anchors}
        G = []
        for b in DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate):
            f = clip(b["xyz"].to(args.device))[:, :-1]          # [B, D, N]
            for k, a in anchors.items():
                S[k].append(torch.einsum("bdn,cd->bnc", f, a).float().cpu().numpy())
            G.append(b["label"].numpy())
        G = np.concatenate(G)
        report[split] = {}
        for k in anchors:
            auc = auc_per_channel(np.concatenate(S[k]), G)
            report[split][k] = {"mean_AUC": float(np.nanmean(auc)),
                                "per_affordance": {AFFORDANCES[i]: (None if np.isnan(v) else float(v))
                                                   for i, v in enumerate(auc)}}
        print(f"\n{split} ({len(ds)} clouds)   mean AUC  raw {report[split]['raw']['mean_AUC']:.4f}"
              f"   centred {report[split]['centred']['mean_AUC']:.4f}")
        for a in AFFORDANCES:
            r, c = (report[split][k]["per_affordance"][a] for k in ("raw", "centred"))
            fmt = lambda v: "  n/a" if v is None else f"{v:.3f}"
            print(f"  {AFFORDANCE_DISPLAY[a]:12s} raw {fmt(r)}   centred {fmt(c)}")

    (OUT / "logs" / "zero_shot_clip.json").write_text(json.dumps(report, indent=2))
    print(f"\n[saved] {OUT/'logs'/'zero_shot_clip.json'}")


if __name__ == "__main__":
    main()
