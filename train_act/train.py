#!/usr/bin/env python3
"""Point-cloud ACT trainer CLI (station train_act backend contract).

Usage (what train_act tool's `train` argv runs):
    python train.py {prep_dir} {out_dir} {seed} {epochs}

Reads `{prep}/train.npz`, `{prep}/dev.npz`, `{prep}/normalization.pth` produced by
the upstream `policy_development/runtime/act_prep.py`; writes
`{out}/policy_best.pt`, `{out}/policy_last.pt` (dict with `metadata`) and
`{out}/train_summary.json`. Action chunk = 32, delta-to-measured targets, 29-DOF.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "il"))
from il.act_policy import ACTPolicy  # noqa: E402
from il.point_features import build_point_features_torch  # noqa: E402

CFG = {"state_dim": 29, "action_dim": 29, "chunk_size": 32, "hidden": 64, "nhead": 2,
       "layers": 2, "latent_dim": 8, "point_dim": 32, "kl_weight": 10.0}
BATCH = 96


def _load_split(npz_path: Path, chunk: int):
    z = np.load(npz_path)
    lengths = z["traj_lengths"].astype(int)
    states = z["states"].astype(np.float32)        # (N,29) normalized [-1,1]
    actions = z["actions"].astype(np.float32)      # (N,29) normalized [-1,1]
    clouds = z["point_cloud"].astype(np.float32)   # (N,3,P)
    frames = int(lengths.sum())
    assert states.shape[0] == frames and actions.shape[0] == frames
    target = np.zeros((frames, chunk, actions.shape[1]), dtype=np.float32)
    off = 0
    for L in lengths:
        for t in range(L):
            idx = off + np.minimum(np.arange(t, t + chunk), L - 1)
            target[off + t] = actions[idx]
        off += L
    return {"states": torch.from_numpy(states), "clouds": torch.from_numpy(clouds),
            "target": torch.from_numpy(target), "frames": frames}


def _batch_loss(model, split, idx, *, train: bool):
    s = split["states"][idx]
    c = split["clouds"][idx]
    tgt = split["target"][idx]
    feats = build_point_features_torch(c)
    if train:
        loss, parts = model.forward_loss(feats, s, tgt)
        return loss, parts
    with torch.no_grad():
        pred = model.predict(feats, s)
        l1 = torch.nn.functional.l1_loss(pred, tgt)
    return l1, {"l1": float(l1)}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 4:
        print("usage: train.py PREP_DIR OUT_DIR SEED EPOCHS", file=sys.stderr)
        return 2
    prep, out = Path(argv[0]), Path(argv[1])
    seed, epochs = int(argv[2]), int(argv[3])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(min(16, os.cpu_count() or 4))
    norm = torch.load(prep / "normalization.pth", map_location="cpu", weights_only=False)
    tr = _load_split(prep / "train.npz", CFG["chunk_size"])
    dv = _load_split(prep / "dev.npz", CFG["chunk_size"])
    model = ACTPolicy(**CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    n = tr["frames"]
    rng = np.random.default_rng(seed)
    history = []
    best_dev, best_state, best_epoch = float("inf"), None, 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n)
        tr_loss = 0.0
        nb = 0
        for start in range(0, n, BATCH):
            idx = torch.from_numpy(order[start:start + BATCH])
            loss, _ = _batch_loss(model, tr, idx, train=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.detach())
            nb += 1
        model.eval()
        dev_loss, nb2 = 0.0, 0
        with torch.no_grad():
            for start in range(0, dv["frames"], BATCH):
                idx = torch.arange(start, min(start + BATCH, dv["frames"]))
                loss, _ = _batch_loss(model, dv, idx, train=False)
                dev_loss += float(loss)
                nb2 += 1
        tr_loss /= max(1, nb)
        dev_loss /= max(1, nb2)
        history.append({"epoch": ep, "train_loss": round(tr_loss, 6), "dev_loss": round(dev_loss, 6)})
        if dev_loss < best_dev:
            best_dev, best_epoch = dev_loss, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 20 == 0 or ep == epochs:
            print(f"epoch {ep}/{epochs} train_l1={tr_loss:.4f} dev_l1={dev_loss:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    meta_base = {
        "obs_min": norm["obs_min"].tolist(), "obs_max": norm["obs_max"].tolist(),
        "action_min": norm["action_min"].tolist(), "action_max": norm["action_max"].tolist(),
        "cfg": CFG, "point_ops_backend": "torch",
        "action_target": "delta_to_measured_state",
        "gear_input": {"arm": "measured", "hand": "zero"},
        "chunk_size": CFG["chunk_size"], "seed": seed, "epochs": epochs,
    }
    def save(path: Path, state, ep):
        torch.save({"model_state_dict": state,
                    "metadata": {**meta_base, "epoch": ep, "best_epoch": best_epoch}},
                   path)
    last_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        best_state = last_state
    save(out / "policy_best.pt", best_state, best_epoch or epochs)
    save(out / "policy_last.pt", last_state, epochs)
    summary = {
        "best_loss": round(best_dev, 6), "final_loss": history[-1]["dev_loss"],
        "best_epoch": best_epoch, "epochs": len(history),
        "num_trajs": int((np.load(prep / "train.npz")["traj_lengths"]).shape[0]),
        "train_frames": n, "dev_frames": dv["frames"],
        "point_ops_backend": "torch", "history": history,
        "wallclock_s": round(time.time() - t0, 2),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("TRAIN_DONE", json.dumps({k: summary[k] for k in ("best_loss", "best_epoch", "epochs", "wallclock_s")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
