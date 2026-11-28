"""DGCNN point encoder for per-point affordance segmentation.

DGCNN is one of the three backbones benchmarked in the original 3D AffordanceNet
paper, so it is a legitimate baseline rather than something we invented. It is
also pure PyTorch (kNN + gather + conv), which means it runs on Apple MPS
without custom CUDA kernels — PointNet++ needs ball-query/FPS ops that do not.

The encoder returns PER-POINT features. That matters for us: Path A and Path B
both consume the same per-point feature map, so the encoder must stay a shared
trunk and not collapse to a global descriptor.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """x: [B, C, N] -> indices of k nearest neighbours [B, N, k] (self included)."""
    inner = -2 * torch.matmul(x.transpose(2, 1), x)          # [B, N, N]
    xx = torch.sum(x ** 2, dim=1, keepdim=True)              # [B, 1, N]
    pairwise = -xx - inner - xx.transpose(2, 1)              # negative sq distance
    return pairwise.topk(k=k, dim=-1).indices


def edge_features(x: torch.Tensor, k: int, idx: torch.Tensor | None = None) -> torch.Tensor:
    """Build [B, 2C, N, k] edge features: (neighbour - centre, centre)."""
    B, C, N = x.shape
    if idx is None:
        idx = knn(x, k)
    base = torch.arange(0, B, device=x.device).view(-1, 1, 1) * N
    idx = (idx + base).view(-1)

    feat = x.transpose(2, 1).contiguous().view(B * N, C)[idx].view(B, N, k, C)
    centre = x.transpose(2, 1).view(B, N, 1, C).expand(-1, -1, k, -1)
    return torch.cat([feat - centre, centre], dim=3).permute(0, 3, 1, 2).contiguous()


class EdgeConv(nn.Module):
    def __init__(self, cin: int, cout: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.net = nn.Sequential(
            nn.Conv2d(2 * cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = edge_features(x, self.k)        # [B, 2C, N, k]
        return self.net(e).max(dim=-1).values  # [B, cout, N]


class DGCNNEncoder(nn.Module):
    """Shared trunk. Returns per-point features [B, out_dim, N]."""

    def __init__(self, k: int = 20, out_dim: int = 512, widths=(64, 64, 128)) -> None:
        super().__init__()
        self.k = k
        self.out_dim = out_dim

        cin = 3
        convs = []
        for w in widths:
            convs.append(EdgeConv(cin, w, k))
            cin = w
        self.convs = nn.ModuleList(convs)

        cat_dim = sum(widths)
        self.fuse = nn.Sequential(
            nn.Conv1d(cat_dim, 512, 1, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2))
        # global context concatenated back onto every point
        self.head = nn.Sequential(
            nn.Conv1d(512 + cat_dim, out_dim, 1, bias=False),
            nn.BatchNorm1d(out_dim), nn.LeakyReLU(0.2),
            nn.Conv1d(out_dim, out_dim, 1, bias=False),
            nn.BatchNorm1d(out_dim), nn.LeakyReLU(0.2),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """xyz: [B, N, 3] -> [B, out_dim, N]"""
        x = xyz.transpose(2, 1).contiguous()          # [B, 3, N]
        feats = []
        for conv in self.convs:
            x = conv(x)
            feats.append(x)
        cat = torch.cat(feats, dim=1)                  # [B, sum(widths), N]

        g = self.fuse(cat).max(dim=-1, keepdim=True).values      # [B, 512, 1]
        g = g.expand(-1, -1, cat.shape[-1])                      # broadcast to points
        return self.head(torch.cat([cat, g], dim=1))             # [B, out_dim, N]


class BaselineAffordanceNet(nn.Module):
    """Step-1 baseline: shared trunk + a plain per-point 18-way head.

    This is deliberately the *single-path* model. Step 2 replaces the head with
    Path A (text-aligned) and Path B (geometry-only), and the number this model
    produces is what they have to beat.
    """

    def __init__(self, num_affordances: int = 18, k: int = 20, feat_dim: int = 512,
                 dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder = DGCNNEncoder(k=k, out_dim=feat_dim)
        self.head = nn.Sequential(
            nn.Conv1d(feat_dim, 256, 1, bias=False), nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Conv1d(256, num_affordances, 1),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """xyz: [B, N, 3] -> logits [B, N, 18]"""
        f = self.encoder(xyz)                 # [B, D, N]
        return self.head(f).transpose(2, 1)   # [B, N, 18]
