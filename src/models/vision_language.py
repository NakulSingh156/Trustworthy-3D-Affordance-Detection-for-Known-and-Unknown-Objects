"""Vision-language affordance model: point geometry + CLIP image features,
scored against CLIP text embeddings.

Extends the language-grounded model (language.py) by feeding each point's CLIP
image feature (clip_views.py) alongside its DGCNN geometry feature. The scoring
is unchanged — cosine to frozen CLIP text anchors plus ONE shared bias, with no
per-affordance learned weights — so new action names still work zero-shot.

CLIP's weights are frozen and are NOT saved in checkpoints (they come from
open_clip on load), which keeps checkpoints at a few MB.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .clip_views import ClipPointFeaturizer
from .language import LanguageAffordanceNet


class VisionLanguageAffordanceNet(LanguageAffordanceNet):
    def __init__(self, text_embeddings: torch.Tensor, k: int = 20, feat_dim: int = 512,
                 dropout: float = 0.3, init_bias: float = -2.0, n_views: int = 6,
                 render_res: int = 320) -> None:
        super().__init__(text_embeddings, k=k, feat_dim=feat_dim, dropout=dropout,
                         init_bias=init_bias)
        self.clip = ClipPointFeaturizer(n_views=n_views, res=render_res)
        text_dim = text_embeddings.shape[1]
        self.img_in = nn.Sequential(
            nn.Conv1d(self.clip.out_dim + 1, 256, 1, bias=False), nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
        )
        self.proj = nn.Sequential(
            nn.Conv1d(feat_dim + 256, 512, 1, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Conv1d(512, 512, 1, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Conv1d(512, text_dim, 1),
        )

    def point_embeddings(self, xyz: torch.Tensor) -> torch.Tensor:
        geo = self.encoder(xyz)                               # [B, 512, N]
        img = self.img_in(self.clip(xyz))                     # [B, 256, N]
        return F.normalize(self.proj(torch.cat([geo, img], 1)), dim=1)

    @torch.no_grad()
    def zero_shot_logits(self, xyz: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """CLIP alone, no training: cosine between each point's image feature
        and each text anchor. [B, N, C] (unscaled cosines)."""
        img = self.clip(xyz)[:, :-1]
        return torch.einsum("bdn,cd->bnc", img, F.normalize(text, dim=-1))

    # --- keep frozen CLIP out of checkpoints --------------------------------
    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        for key in [k for k in sd if k.startswith("clip.")]:
            del sd[key]
        return sd

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        res = super().load_state_dict(state_dict, strict=False, assign=assign)
        bad = [k for k in res.missing_keys if not k.startswith("clip.")] + list(res.unexpected_keys)
        if strict and bad:
            raise RuntimeError(f"state_dict mismatch: {bad[:10]}")
        return res
