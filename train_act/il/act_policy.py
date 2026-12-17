"""Point-cloud ACT policy: CVAE + Transformer action-chunk decoder (chunk=32, 29-dim).

Faithful structure (Sec. 3.3 / standard ACT):
- observation token = point-cloud encoder feature + normalized 29-DOF state q29
- CVAE encoder (train only) maps observation + action chunk to latent z (KL to N(0,I))
- Transformer decoder queries (32 learned query tokens + z) -> action chunk via tanh (normalized [-1,1])
- loss = masked action L1 + KL weight * KL(q(z|obs,a)||N(0,I))
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .pointnext_encoder import PointNextEncoder
except ImportError:  # runtime exposes il/* on sys.path
    from pointnext_encoder import PointNextEncoder


class ACTPolicy(nn.Module):
    def __init__(self, *, state_dim: int = 29, action_dim: int = 29, chunk_size: int = 32,
                 hidden: int = 64, nhead: int = 2, layers: int = 2, latent_dim: int = 8,
                 point_dim: int = 32, kl_weight: float = 10.0):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.hidden = hidden
        self.latent_dim = latent_dim
        self.kl_weight = kl_weight
        self.point_encoder = PointNextEncoder(out_dim=point_dim, width=24)
        self.state_proj = nn.Linear(state_dim, hidden)
        self.point_proj = nn.Linear(point_dim, hidden)
        self.obs_norm = nn.LayerNorm(hidden)
        # CVAE encoder
        self.z_encoder = nn.Sequential(
            nn.Linear(hidden + action_dim * chunk_size, hidden * 2), nn.GELU(),
            nn.Linear(hidden * 2, latent_dim * 2))
        # decoder queries
        self.query_tokens = nn.Parameter(torch.randn(chunk_size, hidden) * 0.02)
        self.z_proj = nn.Linear(latent_dim, hidden)
        enc_layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=nhead, dim_feedforward=hidden * 2,
                                               dropout=0.0, activation="gelu", batch_first=True)
        self.decoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Linear(hidden, action_dim)

    def _obs_token(self, features: dict, q_norm: torch.Tensor) -> torch.Tensor:
        xyz = features["xyz"]
        p = self.point_encoder(xyz)
        h = self.obs_norm(self.state_proj(q_norm) + self.point_proj(p))
        return h.unsqueeze(1)  # (B,1,H)

    def predict(self, features: dict, q_norm: torch.Tensor) -> torch.Tensor:
        """Deterministic inference (z=0 prior). Returns normalized action chunk (B,32,29)."""
        B = q_norm.shape[0]
        obs = self._obs_token(features, q_norm)
        z = torch.zeros(B, self.latent_dim, device=q_norm.device, dtype=q_norm.dtype)
        return self._decode(obs, z)

    def _decode(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        queries = self.query_tokens.unsqueeze(0).expand(B, -1, -1)
        zt = self.z_proj(z).unsqueeze(1)
        tokens = torch.cat([obs + zt, queries + zt], dim=1)  # (B,1+chunk,H)
        h = self.decoder(tokens)
        return torch.tanh(self.head(h[:, 1:, :]))

    def forward_loss(self, features: dict, q_norm: torch.Tensor,
                     target_norm: torch.Tensor) -> tuple[torch.Tensor, dict]:
        B = q_norm.shape[0]
        obs = self._obs_token(features, q_norm)
        flat = target_norm.reshape(B, -1)
        stats = self.z_encoder(torch.cat([obs.squeeze(1), flat], dim=-1))
        mu, logvar = stats[:, : self.latent_dim], stats[:, self.latent_dim:]
        std = torch.exp(0.5 * logvar.clamp(-8, 8))
        z = mu + std * torch.randn_like(mu)
        pred = self._decode(obs, z)
        l1 = F.l1_loss(pred, target_norm)
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(dim=-1).mean() / self.latent_dim
        loss = l1 + self.kl_weight * 0.01 * kl
        return loss, {"l1": float(l1.detach()), "kl": float(kl.detach())}
