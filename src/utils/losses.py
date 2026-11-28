"""Losses for the two-path model.

The only non-standard piece is `decorrelation_loss`. Everything else is plain
weighted BCE, kept here so the training script stays readable.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def decorrelation_loss(fa: torch.Tensor, fb: torch.Tensor,
                       max_points: int = 8192, eps: float = 1e-5) -> torch.Tensor:
    """Push Path A and Path B features to be statistically independent.

    Barlow-Twins style, but with the opposite goal: Barlow Twins drives the
    cross-correlation of two views toward the IDENTITY (make them agree). Here
    we drive the cross-correlation between the two paths toward ZERO — every
    entry, diagonal included — because we want them to encode different things.

    Without this, both paths converge on the same solution, always agree, and
    the disagreement signal (the whole project) becomes a constant.

    fa: [B, Da, N]   fb: [B, Db, N]
    returns: scalar, mean squared cross-correlation
    """
    B, Da, N = fa.shape
    Db = fb.shape[1]

    a = fa.permute(0, 2, 1).reshape(-1, Da)      # [B*N, Da]
    b = fb.permute(0, 2, 1).reshape(-1, Db)      # [B*N, Db]

    # Subsample points: B*N can be 8*2048 = 16k and we only need a stable
    # estimate of the correlation matrix.
    if a.shape[0] > max_points:
        idx = torch.randperm(a.shape[0], device=a.device)[:max_points]
        a, b = a[idx], b[idx]

    # Standardise each feature dimension across the sampled points.
    a = (a - a.mean(0, keepdim=True)) / (a.std(0, keepdim=True) + eps)
    b = (b - b.mean(0, keepdim=True)) / (b.std(0, keepdim=True) + eps)

    c = (a.T @ b) / a.shape[0]                   # [Da, Db] cross-correlation
    return (c ** 2).mean()


def weighted_bce(logits: torch.Tensor, target: torch.Tensor,
                 pos_weight: torch.Tensor) -> torch.Tensor:
    """BCE over soft targets with a per-channel positive weight.

    Only ~0.2% of (point, affordance) pairs are positive, so an unweighted BCE
    converges to predicting zeros everywhere and reports a great loss.
    """
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)


def two_path_loss(out: dict[str, torch.Tensor], target: torch.Tensor,
                  pos_weight: torch.Tensor,
                  w_a: float = 0.5, w_b: float = 0.5,
                  w_decorr: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    """Total loss for the two-path model.

    Both paths are supervised individually on purpose. If only the fused output
    were supervised, the optimiser could drive one path to a constant and let
    the other do all the work — the headline metric would look fine while the
    disagreement signal silently died.
    """
    l_fused = weighted_bce(out["logit"], target, pos_weight)
    l_a = weighted_bce(out["logit_a"], target, pos_weight)
    l_b = weighted_bce(out["logit_b"], target, pos_weight)
    l_dec = decorrelation_loss(out["feat_a"], out["feat_b"])

    total = l_fused + w_a * l_a + w_b * l_b + w_decorr * l_dec

    with torch.no_grad():
        dis = (torch.sigmoid(out["logit_a"]) - torch.sigmoid(out["logit_b"])).abs().mean()

    return total, {
        "loss": float(total.detach()),
        "l_fused": float(l_fused.detach()),
        "l_a": float(l_a.detach()),
        "l_b": float(l_b.detach()),
        "l_decorr": float(l_dec.detach()),
        "disagreement": float(dis),      # <-- watch this one
    }
