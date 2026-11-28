"""Rebuild any trained model from its checkpoint, for the analysis scripts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.data.constants import AFFORDANCES

OUT = Path(__file__).resolve().parents[2] / "outputs"
KINDS = ("baseline", "twopath", "language", "vl")


def load_model(tag: str, kind: str):
    """`tag` loads {tag}_best.pt; `tag@last` loads the final epoch, {tag}_last.pt
    (no checkpoint selection at all)."""
    name, _, which = tag.partition("@")
    ck = torch.load(OUT / "checkpoints" / f"{name}_{which or 'best'}.pt", map_location="cpu",
                    weights_only=False)
    a = ck["args"]
    if kind == "baseline":
        from src.models.dgcnn import BaselineAffordanceNet
        m = BaselineAffordanceNet(num_affordances=len(AFFORDANCES), k=a.get("k", 20))
    else:
        text = torch.from_numpy(np.load(OUT / "text" / a.get("text", "affordance_text.npy"))).float()
        if kind == "vl":
            from src.models.vision_language import VisionLanguageAffordanceNet
            m = VisionLanguageAffordanceNet(text, k=a.get("k", 20), n_views=a.get("views", 6),
                                            render_res=a.get("render_res", 320))
        elif kind == "language":
            from src.models.language import LanguageAffordanceNet
            m = LanguageAffordanceNet(text, k=a.get("k", 20))
        else:
            from src.models.two_path import TwoPathAffordanceNet
            m = TwoPathAffordanceNet(text, k=a.get("k", 20), geom_dim=a.get("geom_dim", 256),
                                     wide_path_a=a.get("wide_path_a", False),
                                     anchor_rank=a.get("anchor_rank", 0),
                                     per_channel_temp=a.get("per_channel_temp", False))
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck["epoch"]
