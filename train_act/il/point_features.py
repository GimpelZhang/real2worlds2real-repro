"""Observation point-cloud feature builder for the point-cloud ACT contract.

`build_point_features_torch` mirrors the station runtime call signature
(layout="metadata8", num_tactile_fingers=5, include_visual, include_tactile).
Point clouds are subsampled deterministically to MAX_POINTS for CPU efficiency.
"""
from __future__ import annotations

import torch

MAX_POINTS = 128


def build_point_features_torch(cloud: torch.Tensor, tactile: torch.Tensor | None = None, *,
                               layout: str = "metadata8", num_tactile_fingers: int = 5,
                               include_visual: bool = True, include_tactile: bool = False) -> dict:
    """cloud: (B,3,N) or (B,N,3) -> {"xyz": (B,N',3), "layout": ..., ...}."""
    if cloud.dim() != 3:
        raise ValueError(f"cloud rank must be 3, got {tuple(cloud.shape)}")
    if cloud.shape[1] == 3:
        xyz = cloud.transpose(1, 2).contiguous()
    else:
        xyz = cloud.contiguous()
    if xyz.shape[1] > MAX_POINTS:
        step = max(1, xyz.shape[1] // MAX_POINTS)
        xyz = xyz[:, ::step, :][:, :MAX_POINTS, :].contiguous()
    out = {"xyz": xyz, "layout": layout, "include_visual": bool(include_visual),
           "num_tactile_fingers": int(num_tactile_fingers)}
    if include_tactile and tactile is not None and tactile.numel() > 0:
        out["tactile"] = tactile
    return out
