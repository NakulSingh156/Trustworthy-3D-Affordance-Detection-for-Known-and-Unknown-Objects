"""Two-path affordance model — the core of the project.

Path A is SEMANTIC: point features are projected into frozen CLIP text space
and scored by cosine similarity against the 18 affordance anchors. It knows
what the words mean.

Path B is GEOMETRIC: point features are projected into a separate space and
scored against learnable prototypes. It has NO access to text — not as a loss
term, but architecturally: the text buffer is simply not reachable from Path B.
It knows what shapes look like.

The two fail differently. Path A fails on novel geometry (knows the word, not
the shape); Path B fails on novel semantics (knows the shape, not the name).
Where they disagree, the model should abstain.

Three things keep the disagreement meaningful:
  1. Path B never sees text (structural).
  2. A decorrelation penalty pushes their features apart (see utils/losses.py).
  3. BOTH paths are supervised individually. Without this, one path can go to
     zero while the other does all the work, and the disagreement signal dies
     while the headline metric looks fine.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dgcnn import DGCNNEncoder


class TwoPathAffordanceNet(nn.Module):
    def __init__(
        self,
        text_embeddings: torch.Tensor,   # [18, 512] frozen, L2-normalised
        k: int = 20,
        trunk_dim: int = 512,
        geom_dim: int = 256,
        dropout: float = 0.3,
        learn_text_scale: bool = True,
        wide_path_a: bool = False,
        anchor_rank: int = 0,
        per_channel_temp: bool = False,
    ) -> None:
        super().__init__()
        n_aff, text_dim = text_embeddings.shape
        self.n_aff = n_aff

        # --- shared trunk ---------------------------------------------------
        self.encoder = DGCNNEncoder(k=k, out_dim=trunk_dim)

        # --- Path A: semantic -------------------------------------------------
        # Frozen anchors. register_buffer (not Parameter) so they never receive
        # gradients and move with .to(device) / state_dict automatically.
        self.register_buffer("text", F.normalize(text_embeddings, dim=-1))

        # Anchor adapter. Path A's ceiling is not its mapping capacity — it is
        # that the 18 anchors are FIXED points in CLIP space and point features
        # may simply not be able to reach them. A shared low-rank map lets the
        # whole constellation rotate/scale into reach while preserving the
        # RELATIVE geometry between affordances (which is the semantic content).
        # U is zero-initialised so W = I and training starts exactly as before.
        # Shared across all 18 anchors on purpose: per-anchor deltas would let
        # them drift independently and destroy the semantics.
        self.anchor_rank = anchor_rank
        if anchor_rank > 0:
            self.anchor_u = nn.Parameter(torch.zeros(text_dim, anchor_rank))
            self.anchor_v = nn.Parameter(torch.randn(text_dim, anchor_rank) * 0.02)

        if wide_path_a:
            self.proj_a = nn.Sequential(
                nn.Conv1d(trunk_dim, 512, 1, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
                nn.Conv1d(512, 512, 1, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
                nn.Dropout(dropout),
                nn.Conv1d(512, text_dim, 1),
            )
        else:
            self.proj_a = nn.Sequential(
                nn.Conv1d(trunk_dim, 256, 1, bias=False), nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
                nn.Dropout(dropout),
                nn.Conv1d(256, text_dim, 1),
            )

        # CLIP-style learnable temperature, initialised at 1/0.07.
        init = torch.full((n_aff,), math.log(1 / 0.07)) if per_channel_temp \
            else torch.tensor(math.log(1 / 0.07))
        self.logit_scale_a = nn.Parameter(init, requires_grad=learn_text_scale)

        # --- Path B: geometric ------------------------------------------------
        # NOTE: nothing here touches self.text. That is the point.
        self.proj_b = nn.Sequential(
            nn.Conv1d(trunk_dim, 256, 1, bias=False), nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Conv1d(256, geom_dim, 1),
        )
        # Learnable prototypes, randomly initialised — NOT seeded from text,
        # or Path B would inherit Path A's semantics and they would agree.
        self.prototypes = nn.Parameter(torch.randn(n_aff, geom_dim) * 0.02)
        self.logit_scale_b = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

        # --- fusion -----------------------------------------------------------
        # Per-affordance blend weight. sigmoid(gate)=0.5 at init, so the model
        # starts by trusting both paths equally and learns per channel which to
        # lean on. Inspecting these at the end tells us which affordances are
        # semantic and which are geometric — a free interpretability result.
        self.gate = nn.Parameter(torch.zeros(n_aff))

    # ---------------------------------------------------------------------

    def effective_anchors(self) -> torch.Tensor:
        """The anchors Path A actually scores against: text @ (I + U V^T)."""
        if self.anchor_rank <= 0:
            return self.text
        w = torch.eye(self.text.shape[1], device=self.text.device) \
            + self.anchor_u @ self.anchor_v.T
        return F.normalize(self.text @ w, dim=-1)

    def anchor_drift(self) -> float:
        """Mean cosine between original and adapted anchors. 1.0 = untouched.
        If this falls far, Path A has stopped being semantic and the whole
        'frozen text' claim weakens — watch it."""
        if self.anchor_rank <= 0:
            return 1.0
        with torch.no_grad():
            return float((self.effective_anchors() * self.text).sum(-1).mean())

    def forward(self, xyz: torch.Tensor) -> dict[str, torch.Tensor]:
        """xyz: [B, N, 3] -> dict of [B, N, 18] logits plus the two feature maps."""
        feat = self.encoder(xyz)                                  # [B, D, N]

        fa = F.normalize(self.proj_a(feat), dim=1)                # [B, 512, N]
        fb = F.normalize(self.proj_b(feat), dim=1)                # [B, 256, N]

        sa = self.logit_scale_a.exp().clamp(max=100.0)        # scalar or [18]
        sb = self.logit_scale_b.exp().clamp(max=100.0)

        # cosine(point, anchor) -> [B, N, 18]
        logit_a = sa * torch.einsum("bdn,cd->bnc", fa, self.effective_anchors())
        protos = F.normalize(self.prototypes, dim=-1)
        logit_b = sb * torch.einsum("bdn,cd->bnc", fb, protos)

        w = torch.sigmoid(self.gate).view(1, 1, -1)               # [1, 1, 18]
        logit_fused = w * logit_a + (1.0 - w) * logit_b

        return {
            "logit_a": logit_a,
            "logit_b": logit_b,
            "logit": logit_fused,
            "feat_a": fa,
            "feat_b": fb,
        }

    # ---------------------------------------------------------------------

    @staticmethod
    def disagreement(logit_a: torch.Tensor, logit_b: torch.Tensor) -> torch.Tensor:
        """|P_A - P_B| in probability space, per point per affordance. [B, N, 18].

        This is the quantity the whole project rests on. If its mean collapses
        toward 0 during training, the two paths have converged and the
        confidence signal is dead — raise the decorrelation weight.
        """
        return (torch.sigmoid(logit_a) - torch.sigmoid(logit_b)).abs()

    @classmethod
    def confidence(cls, logit_a: torch.Tensor, logit_b: torch.Tensor) -> torch.Tensor:
        """1 - disagreement. High when both experts point to the same place."""
        return 1.0 - cls.disagreement(logit_a, logit_b)

    def gate_report(self) -> dict[int, float]:
        """sigmoid(gate) per affordance: 1.0 = fully semantic, 0.0 = fully geometric."""
        with torch.no_grad():
            w = torch.sigmoid(self.gate).cpu().tolist()
        return {i: float(v) for i, v in enumerate(w)}
