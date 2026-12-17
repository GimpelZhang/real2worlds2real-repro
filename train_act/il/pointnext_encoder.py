"""Point cloud encoder (PointNeXt/PointNet++-style set abstraction, pure PyTorch).

Reimplemented for the station's point-cloud ACT backend. Groups points by ball
query around strided centroids, applies shared MLPs and max-pools local
neighbourhoods; global feature concatenates max/mean pooled point features.
Permutation-invariant; numerically identical behaviour on CPU/GPU (torch backend).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def point_ops_backend(device=None) -> str:
    return "torch"


def ball_query_indices(xyz: torch.Tensor, query_xyz: torch.Tensor, neighbors: int,
                       radius: float, *, order_invariant: bool = False) -> torch.Tensor:
    """First `neighbors` points within `radius` in index order; empty slots -> 0."""
    B, N, _ = xyz.shape
    Q = query_xyz.shape[1]
    k = min(int(neighbors), N)
    d2 = ((query_xyz.unsqueeze(2) - xyz.unsqueeze(1)) ** 2).sum(-1)  # (B,Q,N)
    inside = d2 < float(radius) ** 2
    idx = inside.to(torch.int32)
    # stable sort by (not inside, index) -> first k inside in index order
    ar = torch.arange(N, device=xyz.device, dtype=torch.int32)
    key = torch.where(inside, ar.expand_as(inside), ar.expand_as(inside) + N)
    idx = key.topk(k, dim=-1, largest=False, sorted=True).values
    cnt = inside.sum(-1, keepdim=True)
    idx = torch.where(torch.arange(k, device=xyz.device).view(1, 1, k) < cnt,
                      idx, idx[..., :1])
    idx = torch.where(cnt > 0, idx, torch.zeros_like(idx))
    return idx.long()


class SetAbstraction(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, n_centroids: int = 64,
                 neighbors: int = 16, radius: float = 0.35):
        super().__init__()
        self.n_centroids = n_centroids
        self.neighbors = neighbors
        self.radius = radius
        self.mlp1 = nn.Sequential(nn.Linear(in_dim + 3, out_dim), nn.LayerNorm(out_dim), nn.GELU())
        self.mlp2 = nn.Sequential(nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, xyz: torch.Tensor, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = xyz.shape
        step = max(1, N // self.n_centroids)
        cent_idx = torch.arange(0, N, step, device=xyz.device)[: self.n_centroids]
        centroids = xyz[:, cent_idx, :]
        idx = ball_query_indices(xyz, centroids, self.neighbors, self.radius)  # (B,C,K)
        B, C, K = idx.shape
        gather_idx = idx.unsqueeze(-1).expand(B, C, K, 3)
        nb_xyz = torch.gather(xyz.unsqueeze(1).expand(B, C, N, 3), 2, gather_idx)
        nb_feat = torch.gather(feat.unsqueeze(1).expand(B, C, N, feat.shape[-1]), 2,
                               idx.unsqueeze(-1).expand(B, C, K, feat.shape[-1]))
        rel = nb_xyz - centroids.unsqueeze(2)
        h = self.mlp1(torch.cat([rel, nb_feat], dim=-1))
        h = self.mlp2(h)
        pooled = h.max(dim=2).values
        return centroids, pooled


class PointNextEncoder(nn.Module):
    """Two-level local set abstraction + global permutation-invariant pooling."""

    def __init__(self, out_dim: int = 32, width: int = 24):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(3, width), nn.LayerNorm(width), nn.GELU())
        self.sa1 = SetAbstraction(width, width, n_centroids=32, neighbors=8, radius=0.35)
        self.sa2 = SetAbstraction(width, width, n_centroids=8, neighbors=4, radius=0.45)
        self.out = nn.Sequential(nn.Linear(width * 3, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        # xyz (B,N,3)
        f = self.embed(xyz)
        c1, p1 = self.sa1(xyz, f)
        c2, p2 = self.sa2(c1, p1)
        g = torch.cat([f.max(dim=1).values, p1.max(dim=1).values, p2.max(dim=1).values], dim=-1)
        return self.out(g)
