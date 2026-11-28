"""Did Path A stay semantic after its anchors were made trainable?

v2 added a low-rank adapter on the frozen CLIP anchors (text @ (I + U V^T)) so
Path A could catch up with Path B. It did catch up. This script checks what it
cost: if the adapter only rotated the anchors into reach, the pairwise
similarity structure between the 18 affordances is preserved (correlation
near 1, nearest neighbours unchanged). If the structure is gone, Path A is no
longer a language path — it is a second learned head, and the two-path model
is an ordinary two-head ensemble.

Why it has to go this way: for an orthogonal W,
    cos(f, a W) = cos(f W^T, a)
and proj_a ends in a linear layer, so it can absorb W^T exactly. Any
structure-preserving adapter is therefore already expressible without it.
An adapter that helps must change the relative geometry of the anchors.

Usage:
    python scripts/10_anchor_diagnostic.py --tag twopath_v2_1024
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.constants import AFFORDANCES, AFFORDANCE_DISPLAY  # noqa: E402
from src.models.two_path import TwoPathAffordanceNet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="twopath_v2_1024")
    args = ap.parse_args()

    ck = torch.load(OUT / "checkpoints" / f"{args.tag}_best.pt", map_location="cpu",
                    weights_only=False)
    a = ck["args"]
    text = np.load(OUT / "text" / a.get("text", "affordance_text.npy"))
    m = TwoPathAffordanceNet(torch.from_numpy(text).float(), k=a.get("k", 20),
                             geom_dim=a.get("geom_dim", 256),
                             wide_path_a=a.get("wide_path_a", False),
                             anchor_rank=a.get("anchor_rank", 0),
                             per_channel_temp=a.get("per_channel_temp", False))
    m.load_state_dict(ck["model"])
    m.eval()

    T0 = m.text.numpy()
    T1 = m.effective_anchors().detach().numpy()
    S0, S1 = T0 @ T0.T, T1 @ T1.T
    off = ~np.eye(len(AFFORDANCES), dtype=bool)
    r = float(np.corrcoef(S0[off], S1[off])[0, 1])

    print(f"{args.tag} (epoch {ck['epoch']})   anchor drift (cos to original): "
          f"{m.anchor_drift():.4f}\n")
    print(f"  corr(original similarity matrix, adapted) = {r:.4f}")
    print("    ~1  = semantics intact (anchors only rotated into reach)")
    print("    ~0  = anchors reshuffled; Path A is no longer semantic\n")
    print(f"  mean off-diagonal cosine: original {S0[off].mean():+.3f}   "
          f"adapted {S1[off].mean():+.3f}\n")

    print("  nearest neighbour, original -> adapted:")
    kept, rows = 0, []
    for i, aff in enumerate(AFFORDANCES):
        j0, j1 = int(np.argsort(-S0[i])[1]), int(np.argsort(-S1[i])[1])
        kept += j0 == j1
        rows.append({"affordance": aff, "original": AFFORDANCES[j0], "adapted": AFFORDANCES[j1]})
        print(f"    {AFFORDANCE_DISPLAY[aff]:12s} {AFFORDANCE_DISPLAY[AFFORDANCES[j0]]:12s} -> "
              f"{AFFORDANCE_DISPLAY[AFFORDANCES[j1]]:12s}{'' if j0 == j1 else '   CHANGED'}")
    print(f"\n  {kept}/{len(AFFORDANCES)} nearest neighbours unchanged")

    res = {"epoch": ck["epoch"], "anchor_drift": m.anchor_drift(),
           "structure_correlation": r, "neighbours_kept": int(kept), "neighbours": rows}
    (OUT / "logs" / f"{args.tag}_anchor_diagnostic.json").write_text(json.dumps(res, indent=2))
    print(f"\n[saved] {OUT/'logs'/f'{args.tag}_anchor_diagnostic.json'}")


if __name__ == "__main__":
    main()
