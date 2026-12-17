"""Failure-driven DAgger refinement loop for the A3-2 diffusion policies.

Loop per round:
  1. Roll out the current policy on perturbed initial states (fixed perturbation,
     collection-only seeds disjoint from eval seeds).
  2. For every failed rollout, resample failure starting states from the
     trajectory (initial state + an intermediate visited state selected
     deterministically), and query the privileged scripted expert for corrective
     actions from those states (expert rollout to the end of the horizon).
  3. Merge corrective trajectories into the training set and retrain the policy
     from scratch (same architecture / seed).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from . import task as T
from . import diffusion as D


def _make_traj_from_expert(res: Dict, meta: Dict) -> D.TrajData:
    obs = res["observations"]
    return D.TrajData(
        images=[o["image"] for o in obs],
        states=[o["state"] for o in obs],
        points=[o["pointcloud"] for o in obs],
        actions=res["actions"].astype(np.float32),
        meta=meta,
    )


def collect_corrections(policy_fn, collect_seeds: Sequence[int], round_idx: int,
                        sample_seed: int = 333, n_resample: int = 3) -> Tuple[List[D.TrajData], Dict]:
    """Run policy rollouts on perturbed starts and gather expert corrections."""
    rng = np.random.default_rng(10000 + int(sample_seed) * 31 + int(round_idx))
    corrections: List[D.TrajData] = []
    stats = {
        "round": int(round_idx),
        "n_collect_episodes": 0,
        "n_failed_episodes": 0,
        "n_success_episodes": 0,
        "n_correction_trajs": 0,
        "n_correction_success": 0,
        "resampled_states": [],
    }
    for seed in collect_seeds:
        roll = T.rollout_policy(policy_fn, int(seed), perturbed=True)
        stats["n_collect_episodes"] += 1
        if roll["success"]:
            stats["n_success_episodes"] += 1
            continue
        stats["n_failed_episodes"] += 1
        visited = roll["states_visited"]
        # resample failure starting points from states visited by the failed rollout:
        # (a) the perturbed initial state, (b) intermediate states resampled from
        # the failed trajectory (toward the failure region, where expert recovers).
        starts = [0]
        for k in range(max(0, n_resample - 1)):
            lo = 1
            hi = max(2, len(visited) - 1)
            t_mid = int(rng.integers(lo, hi))
            if k == 0:
                t_mid = int(rng.integers(lo, max(lo + 1, len(visited) // 2) + 1))
            starts.append(t_mid)
        seen_starts = sorted(set(starts))
        for t_abs in seen_starts:
            if t_abs >= len(visited):
                continue
            p, q, g, t_rec = visited[t_abs]
            steps = T.EPISODE_STEPS - int(t_abs)
            if steps <= 0:
                continue
            exp = T.rollout_expert_from_state(p, q, g, int(t_abs), steps)
            meta = {
                "source": "dagger",
                "round": int(round_idx),
                "collect_seed": int(seed),
                "resampled_step": int(t_abs),
                "t_start": int(t_abs),
                "expert_success": bool(exp["success"]),
            }
            corrections.append(_make_traj_from_expert(exp, meta))
            stats["n_correction_trajs"] += 1
            stats["n_correction_success"] += int(bool(exp["success"]))
            stats["resampled_states"].append({
                "collect_seed": int(seed), "resampled_step": int(t_abs),
                "t_start": int(t_abs), "steps": int(steps),
                "expert_success": bool(exp["success"]),
                "p": [float(x) for x in p], "q": [float(x) for x in q],
                "g": [float(x) for x in g],
            })
    return corrections, stats


def run_dagger_rounds(base_trajs: Sequence[D.TrajData], initial_model,
                      collect_seeds_by_round: Sequence[Sequence[int]],
                      kind: str = "dp", epochs: int = 80,
                      train_seed: int = T.MODEL_INIT_SEED,
                      sample_seed: int = 333, n_resample: int = 3,
                      eval_fn=None, save_ckpt_fn=None) -> Dict:
    """Run DAgger rounds, retraining from scratch on base + accumulated corrections."""
    all_trajs = list(base_trajs)
    model = initial_model
    round_logs = []
    for r_idx, seeds in enumerate(collect_seeds_by_round):
        fn = D.make_policy_fn(model, kind, sample_seed=sample_seed + r_idx)
        corrections, stats = collect_corrections(fn, seeds, r_idx, sample_seed=sample_seed,
                                                 n_resample=n_resample)
        all_trajs.extend(corrections)
        train_res = D.train_policy(all_trajs, kind=kind, epochs=epochs,
                                   seed=train_seed + 1 + r_idx, log_every=20)
        model = train_res["model"]
        stats = {
            **stats,
            "dataset_trajs_after": len(all_trajs),
            "dataset_frames_after": int(train_res["summary"]["frames"]),
            "train_summary": train_res["summary"],
        }
        if eval_fn is not None:
            stats["perturbed_success_eval100"] = float(eval_fn(model))
        if save_ckpt_fn is not None:
            save_ckpt_fn(r_idx, model, train_res["summary"])
        round_logs.append(stats)
    return {
        "model": model,
        "trajs": all_trajs,
        "rounds": round_logs,
        "last_train_summary": round_logs[-1]["train_summary"] if round_logs else None,
    }
