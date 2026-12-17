#!/usr/bin/env python3
"""Hermetic contract checks for A3-1 point-cloud ACT reimplementation."""
from __future__ import annotations
import sys, tempfile
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "train_act"))
sys.path.insert(0, str(HERE / "train_act" / "il"))
from il.act_policy import ACTPolicy
from il.point_features import build_point_features_torch
from il.pointnext_encoder import point_ops_backend, PointNextEncoder
from point_act_cvae import load_point_act_cvae


def test_predict_shapes_and_feature_contract():
    torch.manual_seed(0)
    model = ACTPolicy(hidden=32, nhead=2, layers=1, latent_dim=4, point_dim=16)
    cloud = torch.randn(3, 3, 64)
    q = torch.randn(3, 29)
    feats = build_point_features_torch(cloud)
    assert feats["xyz"].shape == (3, 64, 3)
    out = model.predict(feats, q)
    assert out.shape == (3, 32, 29)
    assert float(out.abs().max()) <= 1.0 + 1e-6
    target = torch.randn(3, 32, 29)
    loss, parts = model.forward_loss(feats, q, target)
    assert loss.ndim == 0 and torch.isfinite(loss) and "l1" in parts and "kl" in parts
    assert point_ops_backend() == "torch"


def test_checkpoint_metadata_and_load_contract():
    torch.manual_seed(0)
    cfg = {"state_dim": 29, "action_dim": 29, "chunk_size": 32, "hidden": 32,
           "nhead": 2, "layers": 1, "latent_dim": 4, "point_dim": 16, "kl_weight": 10.0}
    model = ACTPolicy(**cfg)
    meta = {"obs_min": [-1.0] * 29, "obs_max": [1.0] * 29,
            "action_min": [-0.1] * 29, "action_max": [0.1] * 29,
            "cfg": cfg, "point_ops_backend": "torch",
            "action_target": "delta_to_measured_state",
            "gear_input": {"arm": "measured", "hand": "zero"}}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "policy_best.pt"
        torch.save({"model_state_dict": model.state_dict(), "metadata": meta}, p)
        m, c2, on, an, m2, extras = load_point_act_cvae(str(p), "cpu", allow_absolute=True)
        assert c2["chunk_size"] == 32 and m2["action_target"] == "delta_to_measured_state"
        assert m2["gear_input"]["hand"] == "zero"
        x = torch.zeros(1, 29)
        assert on.normalize(x).shape == (1, 29)
        assert an.unnormalize(torch.zeros(1, 29, 29)).shape == (1, 29, 29)
        out = m.predict(build_point_features_torch(torch.randn(1, 3, 16)), torch.zeros(1, 29))
        assert out.shape == (1, 32, 29)
