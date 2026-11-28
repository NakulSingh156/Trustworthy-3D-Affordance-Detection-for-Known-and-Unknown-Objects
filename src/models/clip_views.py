"""CLIP image features for 3D points, via rendered views.

The point cloud is rendered from V cameras into depth-shaded images, each image
goes through CLIP's (frozen) image encoder, and every point reads the CLIP
feature at the pixel it lands on — averaged over the views it is visible in.

Dense features come from the MaskCLIP trick (Zhou et al., ECCV 2022): in the
last transformer block, skip the query-key attention and take the value
projection of every patch token straight through ln_post and the image
projection. Patch tokens then live in CLIP's joint image-text space, so a
point's image feature can be compared directly with the text embedding of an
affordance name — which is what makes the zero-shot measurement possible.

ViT-B/32 at 224 px gives a 7x7 patch grid, too coarse for parts. We run it at
320 px (10x10) with bicubically interpolated position embeddings.

Everything here is frozen and runs under no_grad.
"""
from __future__ import annotations

import math

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def view_rotations(n_views: int, elevation_deg: float = 30.0) -> torch.Tensor:
    """[V, 3, 3] world->camera rotations: cameras evenly spaced in azimuth,
    looking down at the object from `elevation_deg`. Camera looks along +z;
    the dataset's up axis (y) stays up on screen."""
    el = math.radians(elevation_deg)
    rots = []
    for i in range(n_views):
        az = 2 * math.pi * i / n_views
        ry = torch.tensor([[math.cos(az), 0, math.sin(az)],
                           [0, 1, 0],
                           [-math.sin(az), 0, math.cos(az)]])
        rx = torch.tensor([[1, 0, 0],
                           [0, math.cos(el), -math.sin(el)],
                           [0, math.sin(el), math.cos(el)]])
        rots.append(rx @ ry)
    return torch.stack(rots).float()


class ClipPointFeaturizer(nn.Module):
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k",
                 n_views: int = 6, res: int = 320, splat: int = 3,
                 vis_eps: float = 0.04) -> None:
        super().__init__()
        clip, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.visual = clip.visual.eval()
        for p in self.visual.parameters():
            p.requires_grad_(False)
        self.patch = self.visual.conv1.kernel_size[0]
        assert res % self.patch == 0, "render resolution must be a multiple of the patch size"
        self.res, self.grid = res, res // self.patch
        self.splat, self.vis_eps = splat, vis_eps
        self.out_dim = self.visual.proj.shape[1]

        self.register_buffer("rots", view_rotations(n_views), persistent=False)
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pos", self._interp_pos(), persistent=False)
        r = torch.arange(-splat, splat + 1)
        self.register_buffer("offs", torch.stack(torch.meshgrid(r, r, indexing="ij"), -1)
                             .view(-1, 2), persistent=False)

    def train(self, mode: bool = True):          # always frozen
        return super().train(False)

    def _interp_pos(self) -> torch.Tensor:
        pe = self.visual.positional_embedding.detach()
        cls, grid = pe[:1], pe[1:]
        g0 = int(math.sqrt(grid.shape[0]))
        grid = grid.reshape(1, g0, g0, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(self.grid, self.grid), mode="bicubic",
                             align_corners=False)
        return torch.cat([cls, grid.permute(0, 2, 3, 1).reshape(-1, pe.shape[1])], 0)

    # ------------------------------------------------------------------ render
    def render(self, xyz: torch.Tensor):
        """xyz [B, N, 3] (unit sphere) -> images [B*V, 3, R, R],
        pixel coords [B*V, N, 2] in [-1, 1], visibility [B*V, N]."""
        B, N, _ = xyz.shape
        V, R = self.rots.shape[0], self.res
        cam = torch.einsum("vij,bnj->bvni", self.rots, xyz).reshape(B * V, N, 3)
        uv = cam[..., :2] * 0.9                        # [-0.9, 0.9]: small margin
        uv = torch.stack([uv[..., 0], -uv[..., 1]], -1)  # image y points down
        depth = cam[..., 2]                            # larger = farther

        pix = ((uv + 1) * 0.5 * (R - 1)).round().long().clamp(0, R - 1)  # [BV, N, 2] (x, y)
        sp = (pix.unsqueeze(2) + self.offs.view(1, 1, -1, 2)).clamp(0, R - 1)  # [BV, N, S, 2]
        S = sp.shape[2]
        flat = (torch.arange(B * V, device=xyz.device).view(-1, 1, 1) * R * R
                + sp[..., 1] * R + sp[..., 0]).reshape(-1)
        d = depth.unsqueeze(-1).expand(-1, -1, S).reshape(-1)

        zbuf = torch.full((B * V * R * R,), float("inf"), device=xyz.device)
        zbuf = zbuf.scatter_reduce(0, flat, d, reduce="amin")
        zbuf = zbuf.view(B * V, R, R)
        centre = zbuf.view(B * V, -1).gather(1, pix[..., 1] * R + pix[..., 0])

        # Close the gaps between splats: empty pixels take the nearest-depth
        # neighbour within a 7x7 window (dilates the silhouette by 3 px).
        big = torch.where(torch.isfinite(zbuf), zbuf, torch.full_like(zbuf, 1e4))
        filled = -F.max_pool2d(-big.unsqueeze(1), 7, stride=1, padding=3).squeeze(1)
        zbuf = torch.where(filled < 1e3, filled, zbuf)

        hit = torch.isfinite(zbuf)
        zmin = torch.where(hit, zbuf, torch.full_like(zbuf, 9.0)).amin((1, 2), keepdim=True)
        zmax = torch.where(hit, zbuf, torch.full_like(zbuf, -9.0)).amax((1, 2), keepdim=True)
        shade = 0.15 + 0.6 * (zbuf - zmin) / (zmax - zmin + 1e-6)   # near = dark
        img = torch.where(hit, shade, torch.ones_like(zbuf))          # white background
        img = img.unsqueeze(1).expand(-1, 3, -1, -1)

        visible = depth <= centre + self.vis_eps
        return (img - self.mean) / self.std, uv, visible

    # ------------------------------------------------------------------ CLIP
    def dense_tokens(self, img: torch.Tensor) -> torch.Tensor:
        """[BV, 3, R, R] -> MaskCLIP patch features [BV, D, g, g] in joint space."""
        v = self.visual
        x = v.conv1(img).flatten(2).transpose(1, 2)
        cls = v.class_embedding.to(x.dtype).view(1, 1, -1).expand(x.shape[0], -1, -1)
        x = v.ln_pre(torch.cat([cls, x], 1) + self.pos.to(x.dtype))
        for blk in v.transformer.resblocks[:-1]:
            x = blk(x)
        last = v.transformer.resblocks[-1]
        attn, w = last.attn, last.attn.embed_dim
        val = F.linear(last.ln_1(x), attn.in_proj_weight[2 * w:], attn.in_proj_bias[2 * w:])
        tok = v.ln_post(attn.out_proj(val))[:, 1:] @ v.proj      # [BV, g*g, D]
        tok = F.normalize(tok, dim=-1)
        return tok.transpose(1, 2).reshape(tok.shape[0], -1, self.grid, self.grid)

    @torch.no_grad()
    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """xyz [B, N, 3] -> [B, D+1, N]: mean CLIP feature over the views where
        the point is visible (unit-normalised), plus the visible fraction."""
        B, N, _ = xyz.shape
        V = self.rots.shape[0]
        img, uv, vis = self.render(xyz)
        tok = self.dense_tokens(img)
        f = F.grid_sample(tok, uv.unsqueeze(2), mode="bilinear", align_corners=True)
        f = f.squeeze(-1).view(B, V, -1, N)                  # [B, V, D, N]
        w = vis.view(B, V, 1, N).float()
        feat = (f * w).sum(1) / w.sum(1).clamp(min=1.0)
        feat = F.normalize(feat, dim=1) * (w.sum(1) > 0)
        return torch.cat([feat, w.mean(1)], 1)
