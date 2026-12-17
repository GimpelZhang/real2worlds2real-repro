"""Checkpoint loading + normalization for point-cloud ACT (station runtime contract).

`load_point_act_cvae(path, device, allow_absolute=True)` returns
`(model, cfg, obs_normalizer, act_normalizer, metadata, extras)` as expected by
the upstream `policy_development/runtime/act_policy_station.py`.
"""
from __future__ import annotations

import json
import torch
import torch.nn as nn

try:
    from il.act_policy import ACTPolicy
except ImportError:  # when imported with pkg/il on sys.path
    from act_policy import ACTPolicy


class Normalizer:
    """Min-max normalisation to [-1,1] matching upstream act_prep.py spans."""

    def __init__(self, lo, hi):
        self.lo = torch.as_tensor(lo, dtype=torch.float32)
        self.hi = torch.as_tensor(hi, dtype=torch.float32)
        self.span = (self.hi - self.lo).clamp_min(1e-6)

    @classmethod
    def from_metadata(cls, meta: dict, prefix: str) -> "Normalizer":
        return cls(meta[f"{prefix}_min"], meta[f"{prefix}_max"])

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        lo = self.lo.to(x.device, x.dtype)
        hi = self.hi.to(x.device, x.dtype)
        return torch.clamp(2 * (x - lo) / (hi - lo) - 1, -1, 1)

    def unnormalize(self, y: torch.Tensor) -> torch.Tensor:
        lo = self.lo.to(y.device, y.dtype)
        hi = self.hi.to(y.device, y.dtype)
        return (torch.clamp(y, -1, 1) + 1) / 2 * (hi - lo) + lo


@torch.inference_mode()
def _noop(*a, **k):
    return None


def load_point_act_cvae(path: str, device: str = "cpu", allow_absolute: bool = True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = dict(ck.get("metadata") or {})
    cfg = dict(meta.get("cfg") or {})
    if not allow_absolute and meta.get("action_target") != "delta_to_measured_state":
        raise RuntimeError("absolute action target not allowed")
    model = ACTPolicy(state_dim=cfg.get("state_dim", 29), action_dim=cfg.get("action_dim", 29),
                      chunk_size=cfg.get("chunk_size", 32), hidden=cfg.get("hidden", 64),
                      nhead=cfg.get("nhead", 2), layers=cfg.get("layers", 2),
                      latent_dim=cfg.get("latent_dim", 8), point_dim=cfg.get("point_dim", 32),
                      kl_weight=cfg.get("kl_weight", 10.0))
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval().requires_grad_(False)
    on = Normalizer.from_metadata(meta, "obs")
    an = Normalizer.from_metadata(meta, "action")
    extras = {"raw_checkpoint_keys": sorted(ck.keys())}
    return model, cfg, on, an, meta, extras
