"""Language-grounded affordance model — the VLM model this project studies.

Same design family as OpenAD (IROS 2023): per-point features are projected into
CLIP text space and scored by cosine similarity against frozen CLIP text
embeddings of the affordance names. The text side is the vision-language
model; nothing affordance-specific is learned on it.

Design rule: NO per-affordance learned parameters. Every learned weight is
shared across affordances, so an action name the model never trained on can be
scored by encoding it with CLIP and dropping it into `text` — zero-shot.

The shared bias is not optional. The anchors are mean-centred (raw CLIP
anchors are ~0.89 mutually similar and useless), and centred anchors nearly
cancel: no unit vector has a negative cosine with all 18 at once (best
achievable max cosine is +0.003). Without a bias, a point that affords nothing
— 99% of points — can at best score p = 0.5 on its likeliest channel. Path A
in the two-path model had exactly this flaw. One scalar bias, shared by every
affordance, lets "orthogonal to all anchors" mean "no".
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dgcnn import DGCNNEncoder


class LanguageAffordanceNet(nn.Module):
    def __init__(self, text_embeddings: torch.Tensor, k: int = 20, feat_dim: int = 512,
                 dropout: float = 0.3, init_bias: float = -2.0) -> None:
        super().__init__()
        text_dim = text_embeddings.shape[1]
        self.encoder = DGCNNEncoder(k=k, out_dim=feat_dim)
        self.proj = nn.Sequential(
            nn.Conv1d(feat_dim, 512, 1, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Conv1d(512, 512, 1, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Conv1d(512, text_dim, 1),
        )
        # Frozen: a buffer, not a Parameter. Swap rows to query new action names.
        self.register_buffer("text", F.normalize(text_embeddings, dim=-1))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.bias = nn.Parameter(torch.tensor(init_bias))

    def point_embeddings(self, xyz: torch.Tensor) -> torch.Tensor:
        """[B, N, 3] -> unit vectors in CLIP text space, [B, 512, N]."""
        return F.normalize(self.proj(self.encoder(xyz)), dim=1)

    def score(self, emb: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """Logits for any set of text anchors: [B, 512, N] x [C, 512] -> [B, N, C]."""
        s = self.logit_scale.exp().clamp(max=100.0)
        return s * torch.einsum("bdn,cd->bnc", emb, F.normalize(text, dim=-1)) + self.bias

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """xyz: [B, N, 3] -> logits [B, N, 18], same contract as the baseline."""
        return self.score(self.point_embeddings(xyz), self.text)
