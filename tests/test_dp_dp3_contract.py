#!/usr/bin/env python3
"""Hermetic fast contract tests for the A3-2 DP/DP3 + DAgger implementation.

Run with the host interpreter:
    /mnt/venvs/rsi_s2r1_host/bin/python tests/test_dp_dp3_contract.py -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dp_dp3 import task as T  # noqa: E402
from dp_dp3 import diffusion as D  # noqa: E402
from dp_dp3 import dagger as G  # noqa: E402


class TaskAndExpertContract(unittest.TestCase):
    def test_deterministic_dynamics_and_layout(self):
        p, q, g = T.sample_start(11, False)
        p2, q2, g2 = T.sample_start(11, False)
        self.assertTrue(np.allclose(p, p2) and np.allclose(q, q2) and np.allclose(g, g2))
        # same layout paired between normal and perturbed conditions
        _, qp, gp = T.sample_start(11, True)
        self.assertTrue(np.allclose(q, qp) and np.allclose(g, gp))
        # determinism of env_step and push contact behavior
        p1, q1 = T.env_step(q - np.array([0.07, 0.0]), q, np.array([0.05, 0.0]))
        self.assertGreater(float(np.linalg.norm(q1 - q)), 1e-6)
        p1b, q1b = T.env_step(q - np.array([0.07, 0.0]), q, np.array([0.05, 0.0]))
        self.assertTrue(np.allclose(p1, p1b) and np.allclose(q1, q1b))
        # moving away does not push
        _, q_no = T.env_step(q - np.array([0.07, 0.0]), q, np.array([-0.05, 0.0]))
        self.assertTrue(np.allclose(q_no, q))

    def test_privileged_expert_reaches_goal_both_start_modes(self):
        for mode in (False, True):
            outcomes = [T.rollout_expert(s, perturbed=mode) for s in range(6)]
            self.assertTrue(all(r["success"] for r in outcomes),
                            msg=f"expert failed in perturbed={mode}: {[r['final_dist'] for r in outcomes]}")
            for r in outcomes:
                self.assertEqual(len(r["observations"]), T.EPISODE_STEPS)
                self.assertEqual(r["actions"].shape, (T.EPISODE_STEPS, T.ACTION_DIM))

    def test_observation_shapes_ranges_and_sensitivity(self):
        p, q, g = T.sample_start(3, False)
        obs = T.make_observation(p, q, g, 0)
        self.assertEqual(obs["image"].shape, (T.IMG_SIZE, T.IMG_SIZE, 3))
        self.assertGreaterEqual(float(obs["image"].min()), 0.0)
        self.assertLessEqual(float(obs["image"].max()), 1.0)
        self.assertEqual(obs["state"].shape, (T.STATE_DIM,))
        self.assertEqual(obs["pointcloud"].shape, (T.N_POINTS, 3))
        # image and cloud respond to object movement
        obs2 = T.make_observation(p, q + np.array([0.08, 0.03]), g, 0)
        self.assertGreater(float(np.abs(obs["image"] - obs2["image"]).mean()), 1e-4)
        self.assertGreater(float(np.abs(obs["pointcloud"] - obs2["pointcloud"]).mean()), 1e-4)

    def test_action_normalization_roundtrip(self):
        rng = np.random.default_rng(0)
        for _ in range(10):
            a = rng.uniform(-0.05, 0.05, size=2)
            n = T.normalize_action(a)
            self.assertTrue(np.all(np.abs(n) <= 1.0 + 1e-6))
            rec = T.unnormalize_action(n)
            self.assertTrue(np.allclose(a, rec, atol=1e-6))

    def test_seed_partitions_disjoint(self):
        eval_s = set(T.EVAL_SEEDS)
        self.assertEqual(sorted(eval_s), list(range(100)))
        self.assertEqual(len(T.TRAIN_SEEDS_LARGE), 200)
        self.assertEqual(len(T.TRAIN_SEEDS_SMALL), 50)
        self.assertTrue(eval_s.isdisjoint(set(T.TRAIN_SEEDS_LARGE)))
        self.assertTrue(eval_s.isdisjoint(set(T.TRAIN_SEEDS_SMALL)))
        for bundle in T.DAGGER_COLLECT_SEEDS:
            self.assertTrue(eval_s.isdisjoint(set(bundle)))
            self.assertTrue(set(bundle).isdisjoint(set(T.TRAIN_SEEDS_LARGE)))


class DiffusionPolicyContract(unittest.TestCase):
    def _batch(self, n=3):
        rng = np.random.default_rng(5)
        return {
            "image": torch.from_numpy(rng.uniform(-1, 1, size=(n, 3, 32, 32)).astype(np.float32)),
            "state": torch.from_numpy(rng.uniform(-1, 1, size=(n, T.STATE_DIM)).astype(np.float32)),
            "pointcloud": torch.from_numpy(rng.uniform(-1, 1, size=(n, T.N_POINTS, 3)).astype(np.float32)),
        }

    def test_condition_mask_and_denoiser_shapes(self):
        dp = D.DiffusionPolicy("dp")
        dp3 = D.DiffusionPolicy("dp3")
        self.assertEqual(dp.cond_mask.tolist(), [1.0, 0.0, 1.0])
        self.assertEqual(dp3.cond_mask.tolist(), [0.0, 1.0, 1.0])
        self.assertTrue(hasattr(dp, "image_encoder") and hasattr(dp, "state_encoder"))
        self.assertTrue(hasattr(dp3, "point_encoder") and hasattr(dp3, "time_mlp"))
        batch = self._batch()
        cond_dp = dp.encode_condition(batch)
        cond_dp3 = dp3.encode_condition(batch)
        self.assertEqual(cond_dp.shape, (3, D.COND_DIM))
        self.assertEqual(cond_dp3.shape, (3, D.COND_DIM))
        # active visual modality affects condition encoding
        with torch.no_grad():
            off = torch.tensor([0.0, 0.0, 1.0])
            self.assertGreater(float((cond_dp - dp.encode_condition(batch, override_mask=off)).abs().mean()), 1e-6)
            self.assertGreater(float((cond_dp3 - dp3.encode_condition(batch, override_mask=off)).abs().mean()), 1e-6)
            # denoiser predicts epsilon with action horizon H
            x = torch.randn(3, D.ACTION_HORIZON, T.ACTION_DIM)
            t = torch.zeros(3, dtype=torch.long)
            eps0 = dp.denoise(x, t, cond_dp)
            eps1 = dp.denoise(x, torch.full((3,), 15, dtype=torch.long), cond_dp)
            self.assertEqual(eps0.shape, (3, D.ACTION_HORIZON, T.ACTION_DIM))
            self.assertGreater(float((eps0 - eps1).abs().mean()), 1e-4)

    def test_ddim_sampling_deterministic_and_conditioned(self):
        torch.manual_seed(0)
        dp3 = D.DiffusionPolicy("dp3")
        dp3.eval()
        batch = self._batch(1)
        s1 = dp3.sample(batch, torch.Generator().manual_seed(9), n_sample_steps=5)
        s2 = dp3.sample(batch, torch.Generator().manual_seed(9), n_sample_steps=5)
        self.assertEqual(s1.shape, (1, D.ACTION_HORIZON, T.ACTION_DIM))
        self.assertTrue(torch.allclose(s1, s2))
        off = torch.tensor([0.0, 0.0, 1.0])
        s3 = dp3.sample(batch, torch.Generator().manual_seed(9), n_sample_steps=5,
                        override_mask=off)
        self.assertGreater(float((s1 - s3).abs().mean()), 1e-4)

    def test_eps_mse_loss_training_decreases_on_tiny_data(self):
        trajs = D.expert_trajs(range(1000, 1004))
        res = D.train_policy(trajs, kind="dp", epochs=12, batch_size=32, seed=7, log_every=1)
        hist = res["summary"]["history"]
        self.assertEqual(len(hist), 12)
        self.assertLess(hist[-1]["eps_mse_loss"], hist[0]["eps_mse_loss"])
        self.assertTrue(np.isfinite(hist[-1]["eps_mse_loss"]))
        self.assertEqual(res["summary"]["cond_mask"], [1.0, 0.0, 1.0])
        self.assertEqual(res["summary"]["horizon"], D.ACTION_HORIZON)
        self.assertEqual(res["summary"]["diffusion_steps"], D.DIFFUSION_STEPS)
        # chunk mask actually masks padded horizon steps: last frame has mask [1,0,0,0]
        tensors = D.trajectories_to_tensors(trajs)
        last_mask = tensors["chunk_mask"][T.EPISODE_STEPS - 1]
        self.assertEqual(last_mask.tolist(), [1.0, 0.0, 0.0, 0.0])

    def test_dp3_trains_and_uses_pointcloud(self):
        trajs = D.expert_trajs(range(1000, 1003))
        res = D.train_policy(trajs, kind="dp3", epochs=2, batch_size=32, seed=3, log_every=1)
        self.assertTrue(np.isfinite(res["summary"]["final_eps_mse_loss"]))
        model = res["model"]
        model.eval()
        batch = self._batch(1)
        cond = model.encode_condition(batch)
        self.assertTrue(torch.isfinite(cond).all())


class DaggerContract(unittest.TestCase):
    def test_failed_rollout_resampling_and_retrain_growth(self):
        calls = {"n": 0}

        def failing_policy(obs, t):
            calls["n"] += 1
            return np.zeros((D.ACTION_HORIZON, T.ACTION_DIM), dtype=np.float32)

        corrections, stats = G.collect_corrections(
            failing_policy, collect_seeds=[5000, 5001, 5002], round_idx=0,
            sample_seed=333, n_resample=2)
        self.assertEqual(stats["n_collect_episodes"], 3)
        self.assertEqual(stats["n_failed_episodes"], 3)
        self.assertEqual(stats["n_success_episodes"], 0)
        self.assertGreater(stats["n_correction_trajs"], 0)
        self.assertEqual(len(corrections), stats["n_correction_trajs"])
        for tr in corrections:
            self.assertEqual(tr.meta["source"], "dagger")
            self.assertEqual(tr.actions.shape[1], T.ACTION_DIM)
            self.assertEqual(len(tr.images), len(tr.states))
            self.assertEqual(len(tr.images), len(tr.points))
            self.assertEqual(len(tr.images), tr.actions.shape[0])
        # expert corrections from resampled states should mostly succeed
        self.assertGreaterEqual(stats["n_correction_success"], 1)

    def test_run_dagger_rounds_replaces_model_and_grows_dataset(self):
        base = D.expert_trajs(range(1000, 1003))
        init = D.DiffusionPolicy("dp")
        dr = G.run_dagger_rounds(
            base, init, collect_seeds_by_round=[[5000, 5001]], kind="dp",
            epochs=1, train_seed=5, sample_seed=333, n_resample=2)
        self.assertEqual(len(dr["rounds"]), 1)
        r = dr["rounds"][0]
        self.assertGreater(r["dataset_trajs_after"], 3)
        self.assertGreater(r["dataset_frames_after"], 3 * T.EPISODE_STEPS)
        self.assertIsNot(dr["model"], init)
        fn = D.make_policy_fn(dr["model"], "dp", sample_seed=1)
        roll = T.rollout_policy(fn, 5000, perturbed=True)
        self.assertEqual(roll["actions"].shape, (T.EPISODE_STEPS, T.ACTION_DIM))
        self.assertEqual(len(roll["states_visited"]), T.EPISODE_STEPS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
