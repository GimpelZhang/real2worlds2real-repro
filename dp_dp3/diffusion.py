"""DP (2D image/state-conditioned) and DP3 (point-cloud-conditioned) diffusion policies.

Pure PyTorch implementation of the Diffusion Policy mechanism:
  * receding-horizon action diffusion (action horizon H)
  * DDPM training with epsilon-MSE noise-prediction loss
  * sinusoidal timestep embedding + MLP
  * modality condition encoders gated by a condition mask
  * DDIM deterministic sampling for evaluation

`kind="dp"` uses the 2D image encoder + state encoder (point encoder masked off);
`kind="dp3"` uses the point-cloud encoder + state encoder (image encoder masked off).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import task as T

ACTION_HORIZON = 4
DIFFUSION_STEPS = 20
COND_DIM = 64
HIDDEN = 64
DEFAULT_EPOCHS = 140
DEFAULT_BATCH = 128
DEFAULT_LR = 1e-3


def _sinusoidal(timesteps: torch.Tensor, dim: int = 32) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(torch.arange(half, dtype=torch.float32) *
                      (-math.log(10000.0) / max(1, half - 1)))
    args = timesteps.float()[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class DiffusionPolicy(nn.Module):
    def __init__(self, kind: str, state_dim: int = T.STATE_DIM,
                 action_dim: int = T.ACTION_DIM, horizon: int = ACTION_HORIZON,
                 diff_steps: int = DIFFUSION_STEPS, cond_dim: int = COND_DIM,
                 hidden: int = HIDDEN, n_points: int = T.N_POINTS):
        super().__init__()
        assert kind in ("dp", "dp3")
        self.kind = kind
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.diff_steps = diff_steps
        # modality mask: [image, pointcloud, state]
        mask = [1.0, 0.0, 1.0] if kind == "dp" else [0.0, 1.0, 1.0]
        self.register_buffer("cond_mask", torch.tensor(mask, dtype=torch.float32))
        self.register_buffer("cond_mask_last", torch.tensor(mask, dtype=torch.float32))

        # ---- 2D image encoder (small conv net over 32x32 RGB) ----
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=4, stride=4, padding=0), nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(16 * 4 * 4, 32), nn.ReLU(),
        )
        # ---- point cloud encoder (shared MLP + max pool) ----
        self.point_encoder = nn.Sequential(
            nn.Linear(3, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
        )
        self.point_proj = nn.Linear(32, 32)
        # ---- proprioceptive state encoder ----
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(32 + 32 + 64 + 3, cond_dim), nn.ReLU(),
            nn.Linear(cond_dim, cond_dim), nn.ReLU(),
        )
        # ---- timestep embedding ----
        self.time_mlp = nn.Sequential(
            nn.Linear(32, 48), nn.ReLU(),
            nn.Linear(48, 48), nn.ReLU(),
        )
        # ---- denoising network: per-step token + temporal conv over horizon ----
        self.in_proj = nn.Linear(action_dim + cond_dim + 48, hidden)
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.out_proj = nn.Linear(hidden, action_dim)

        # ---- cosine DDPM schedule (reaches alpha_bar ~ 0 at t = diff_steps-1) ----
        s = 0.008
        cs = torch.arange(diff_steps + 1, dtype=torch.float32) / float(diff_steps)
        f = torch.cos((cs + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
        ab_full = f / f[0]
        betas = (1.0 - ab_full[1:] / ab_full[:-1]).clamp(1e-4, 0.999)
        alpha_bar = ab_full[1:].clamp(min=1e-4)
        self.register_buffer("betas", betas)
        self.register_buffer("alpha_bar", alpha_bar)

    # ---------- condition encoding ----------
    def encode_condition(self, batch: Dict[str, torch.Tensor],
                         override_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if override_mask is None:
            mask = self.cond_mask.to(batch["state"].device)
        else:
            mask = override_mask.to(batch["state"].device)
        B = batch["state"].shape[0]
        if mask[0] > 0.5:
            img_emb = self.image_encoder(batch["image"])
        else:
            img_emb = torch.zeros((B, 32), dtype=batch["state"].dtype,
                                  device=batch["state"].device)
        if mask[1] > 0.5:
            pts = self.point_encoder(batch["pointcloud"])
            pt_emb = self.point_proj(pts.max(dim=1).values)
        else:
            pt_emb = torch.zeros((B, 32), dtype=batch["state"].dtype,
                                 device=batch["state"].device)
        if mask[2] > 0.5:
            st_emb = self.state_encoder(batch["state"])
        else:
            st_emb = torch.zeros((B, 64), dtype=batch["state"].dtype,
                                 device=batch["state"].device)
        m = mask[None, :].expand(B, 3)
        img_emb = img_emb * m[:, 0:1]
        pt_emb = pt_emb * m[:, 1:2]
        st_emb = st_emb * m[:, 2:3]
        cond = self.cond_proj(torch.cat([img_emb, pt_emb, st_emb, m], dim=-1))
        return cond

    def denoise(self, x_t: torch.Tensor, t: torch.Tensor,
                cond: torch.Tensor) -> torch.Tensor:
        """Predict epsilon. x_t: (B,H,A)."""
        B, H, A = x_t.shape
        te = self.time_mlp(_sinusoidal(t, 32))
        te = te[:, None, :].expand(B, H, 48)
        c = cond[:, None, :].expand(B, H, cond.shape[-1])
        h = F.relu(self.in_proj(torch.cat([x_t, c, te], dim=-1)))  # (B,H,hidden)
        h = h.transpose(1, 2)                                      # (B,hidden,H)
        h = F.relu(self.conv1(h))
        h = F.relu(self.conv2(h))
        h = h.transpose(1, 2)
        return self.out_proj(h)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bar[t][:, None, None]
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise

    # ---------- DDIM deterministic sampling ----------
    @torch.no_grad()
    def sample(self, batch: Dict[str, torch.Tensor], generator: torch.Generator,
               n_sample_steps: int = 10,
               override_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        self.eval()
        B = batch["state"].shape[0]
        cond = self.encode_condition(batch, override_mask=override_mask)
        x = torch.randn((B, self.horizon, self.action_dim), generator=generator)
        # evenly spaced descending timesteps
        ts = sorted(set(np.linspace(self.diff_steps - 1, 0, n_sample_steps).round().astype(int).tolist()),
                    reverse=True)
        for i, t_i in enumerate(ts):
            t = torch.full((B,), int(t_i), dtype=torch.long)
            eps = self.denoise(x, t, cond)
            ab = self.alpha_bar[int(t_i)]
            x0 = (x - (1.0 - ab).sqrt() * eps) / ab.sqrt()
            x0 = x0.clamp(-1.2, 1.2)
            if i + 1 < len(ts):
                ab_prev = self.alpha_bar[ts[i + 1]]
                x = ab_prev.sqrt() * x0 + (1.0 - ab_prev).sqrt() * eps
            else:
                x = x0
        return x


# ---------- dataset tensors ----------
@dataclass
class TrajData:
    images: List[np.ndarray]          # list of (H,W,3) float32 [0,1]
    states: List[np.ndarray]          # list of (9,) normalized
    points: List[np.ndarray]          # list of (P,3) normalized
    actions: np.ndarray               # (L, A) normalized
    meta: Dict = field(default_factory=dict)


def trajectories_to_tensors(trajs: Sequence[TrajData], horizon: int = ACTION_HORIZON):
    """Stack trajectories into frame-level tensors with action-chunk targets & masks."""
    imgs, states, clouds = [], [], []
    chunks, chunk_masks = [], []
    ep_ids = []
    for ei, tr in enumerate(trajs):
        L = len(tr.actions)
        for j in range(L):
            imgs.append(tr.images[j].transpose(2, 0, 1))
            states.append(tr.states[j])
            clouds.append(tr.points[j])
            act = np.zeros((horizon, T.ACTION_DIM), dtype=np.float32)
            msk = np.zeros(horizon, dtype=np.float32)
            for k in range(horizon):
                if j + k < L:
                    act[k] = tr.actions[j + k]
                    msk[k] = 1.0
            chunks.append(act)
            chunk_masks.append(msk)
            ep_ids.append(ei)
    data = {
        "image": torch.from_numpy(np.stack(imgs).astype(np.float32) * 2.0 - 1.0),
        "state": torch.from_numpy(np.stack(states).astype(np.float32)),
        "pointcloud": torch.from_numpy(np.stack(clouds).astype(np.float32)),
        "action_chunk": torch.from_numpy(np.stack(chunks).astype(np.float32)),
        "chunk_mask": torch.from_numpy(np.stack(chunk_masks).astype(np.float32)),
        "episode_id": torch.tensor(ep_ids, dtype=torch.long),
    }
    return data


def rollout_to_trajdata(rollout: Dict) -> TrajData:
    obs = rollout["observations"]
    return TrajData(
        images=[o["image"] for o in obs],
        states=[o["state"] for o in obs],
        points=[o["pointcloud"] for o in obs],
        actions=rollout["actions"].astype(np.float32),
        meta={"seed": rollout["seed"], "perturbed": rollout["perturbed"],
              "success": rollout.get("success", False)},
    )


def expert_trajs(seeds: Sequence[int], perturbed: bool = False) -> List[TrajData]:
    out = []
    for s in seeds:
        r = T.rollout_expert(int(s), perturbed=perturbed)
        out.append(rollout_to_trajdata(r))
    return out


def _batch_slice(data: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {
        "image": data["image"][idx],
        "state": data["state"][idx],
        "pointcloud": data["pointcloud"][idx],
        "action_chunk": data["action_chunk"][idx],
        "chunk_mask": data["chunk_mask"][idx],
    }


def train_policy(trajs: Sequence[TrajData], kind: str, epochs: int = DEFAULT_EPOCHS,
                 batch_size: int = DEFAULT_BATCH, lr: float = DEFAULT_LR,
                 seed: int = T.MODEL_INIT_SEED, log_every: int = 10,
                 horizon: int = ACTION_HORIZON) -> Dict:
    """Train DP or DP3 with epsilon-MSE DDPM objective. Returns model + history."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    data = trajectories_to_tensors(trajs, horizon=horizon)
    n = data["state"].shape[0]
    model = DiffusionPolicy(kind=kind, horizon=horizon)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(int(seed) + 17)
    history = []
    t0 = time.time()
    model.train()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, generator=gen)
        ep_losses = []
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            batch = _batch_slice(data, idx)
            B = idx.shape[0]
            x0 = batch["action_chunk"]
            mask = batch["chunk_mask"]
            cond = model.encode_condition(batch)
            t = torch.randint(0, model.diff_steps, (B,), generator=gen)
            noise = torch.randn(x0.shape, generator=gen)
            x_t = model.q_sample(x0, t, noise)
            eps_pred = model.denoise(x_t, t, cond)
            # masked epsilon-MSE over valid horizon timesteps and action dims
            m = mask[:, :, None].expand_as(eps_pred)
            loss = (((eps_pred - noise) ** 2) * m).sum() / m.sum().clamp_min(1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_losses.append(float(loss.detach()))
        mean_loss = float(np.mean(ep_losses))
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            history.append({"epoch": epoch, "eps_mse_loss": mean_loss,
                            "wallclock_s": round(time.time() - t0, 3)})
    wall = time.time() - t0
    summary = {
        "kind": kind,
        "epochs": epochs,
        "frames": int(n),
        "episodes": len(trajs),
        "batch_size": batch_size,
        "lr": lr,
        "horizon": horizon,
        "diffusion_steps": model.diff_steps,
        "cond_mask": model.cond_mask.tolist(),
        "final_eps_mse_loss": history[-1]["eps_mse_loss"] if history else None,
        "first_eps_mse_loss": history[0]["eps_mse_loss"] if history else None,
        "history": history,
        "train_wallclock_s": round(wall, 3),
        "train_seed": int(seed),
    }
    return {"model": model, "summary": summary}


def save_checkpoint(path, model: DiffusionPolicy, summary: Dict, extra: Optional[Dict] = None):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "simpraxis.s2r1.a32_checkpoint.v1",
        "kind": model.kind,
        "config": {
            "state_dim": model.state_dim, "action_dim": model.action_dim,
            "horizon": model.horizon, "diff_steps": model.diff_steps,
            "cond_mask": model.cond_mask.tolist(),
        },
        "state_dict": model.state_dict(),
        "summary": summary,
        "extra": extra or {},
    }
    torch.save(payload, path)
    return path


def make_policy_fn(model: DiffusionPolicy, kind: str, sample_seed: int = 12345,
                   override_mask: Optional[torch.Tensor] = None):
    """Return policy_fn(obs, t) -> action chunk (H,2) for rollout_policy."""
    mask = model.cond_mask.detach().clone() if override_mask is None else override_mask.detach().clone()

    def fn(obs: Dict[str, np.ndarray], t: int):
        batch = {
            "image": torch.from_numpy(obs["image"].transpose(2, 0, 1)[None].astype(np.float32) * 2.0 - 1.0),
            "state": torch.from_numpy(obs["state"][None].astype(np.float32)),
            "pointcloud": torch.from_numpy(obs["pointcloud"][None].astype(np.float32)),
        }
        gen = torch.Generator().manual_seed(int(sample_seed) + int(t))
        out = model.sample(batch, generator=gen, n_sample_steps=10, override_mask=mask)
        return out[0].cpu().numpy()
    return fn
