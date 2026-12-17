"""Visualization helpers for A3-3 (matplotlib Agg, PNG)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_bodex_grasp(bodex_res: Dict[str, Any], out_png: Path, object_radius: float) -> None:
    geom = bodex_res.get("geometry", {})
    pts = np.asarray(geom.get("hand_sphere_centers", []), dtype=np.float64)
    radii = np.asarray(geom.get("hand_sphere_radii", []), dtype=np.float64)
    contacts = np.asarray(geom.get("contact_points_surface", []), dtype=np.float64)
    normals = np.asarray(geom.get("contact_normals_inward", []), dtype=np.float64)
    # sphere object surface point cloud
    rng = np.random.default_rng(0)
    u = rng.normal(size=(800, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    obj = u * object_radius

    fig = plt.figure(figsize=(12, 5.5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.scatter(obj[:, 0], obj[:, 1], obj[:, 2], s=2, c="lightgray", alpha=0.5, label="object sphere cloud")
    if pts.size:
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=radii * 1300,
                   c="tab:blue", alpha=0.35, label="hand collision spheres")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=4, c="tab:blue")
    if contacts.size:
        ax.scatter(contacts[:, 0], contacts[:, 1], contacts[:, 2], s=70,
                   c="tab:red", marker="x", label="contact points")
        for cp, n in zip(contacts, normals):
            ax.quiver(cp[0], cp[1], cp[2], -n[0] * 0.03, -n[1] * 0.03, -n[2] * 0.03,
                      color="tab:green", linewidth=1.2)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title(
        f"BODex bilevel grasp (seed {bodex_res.get('best_seed_index')})\n"
        f"feasible={bodex_res.get('feasible_grasps')}/{bodex_res.get('num_seeds')}, "
        f"grasp_err={bodex_res.get('best_seed', {}).get('grasp_error', float('nan')):.2e}, "
        f"dist_err={bodex_res.get('best_seed', {}).get('dist_error', float('nan')):.4f}"
    )
    ax.legend(loc="upper left", fontsize=7)
    try:
        ax.set_box_aspect([1, 1, 1])
    except Exception:
        pass

    ax2 = fig.add_subplot(1, 2, 2)
    seeds = bodex_res.get("seeds", [])
    if seeds:
        idx = [s["seed_index"] for s in seeds]
        gerr = [max(s["grasp_error"], 1e-12) for s in seeds]
        derr = [max(s["dist_error"], 1e-12) for s in seeds]
        colors = ["tab:green" if s["feasible"] else "tab:gray" for s in seeds]
        ax2.bar([i - 0.2 for i in idx], gerr, width=0.4, color=colors, label="grasp_error (QP, <=1e-3)")
        ax2.bar([i + 0.2 for i in idx], derr, width=0.4, color="tab:orange", alpha=0.6, label="dist_error (<=1e-2)")
        ax2.axhline(1e-3, color="tab:blue", linestyle="--", linewidth=0.8)
        ax2.axhline(1e-2, color="tab:orange", linestyle="--", linewidth=0.8)
        ax2.set_yscale("log")
        ax2.set_xlabel("BODex seed index")
        ax2.set_ylabel("error (log scale)")
        ax2.set_title("Per-seed BODex success predicate metrics")
        ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_curobo_trajectories(curobo_res: Dict[str, Any], out_png: Path) -> None:
    goals = curobo_res.get("goals", [])
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={"height_ratios": [2.2, 1]})
    ax = axes[0]
    n_ok = 0
    for g in goals:
        traj = g.get("trajectory")
        seed = g.get("goal_seed")
        if traj:
            arr = np.asarray(traj, dtype=np.float64)
            t = np.arange(arr.shape[0]) * 0.025
            # plot first three joints
            for j, color in [(0, "tab:blue"), (1, "tab:orange"), (2, "tab:green")]:
                ax.plot(t, arr[:, j], color=color, alpha=0.75,
                        label=f"seed{seed} j{j}" if j == 0 else None)
            n_ok += 1 if g.get("success") else 0
        else:
            ax.axhline(0, color="red", alpha=0.1)
    ax.set_xlabel("time (s, dt=0.025)")
    ax.set_ylabel("joint position (rad)")
    ax.set_title(
        f"cuRobo v2 MotionPlanner trajectories (franka.yml, collision_test.yml): "
        f"{curobo_res.get('plan_successes', 0)}/{len(goals)} successful"
    )
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=6, ncol=3)
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    seeds = [g.get("goal_seed") for g in goals]
    errs = [max(g.get("goal_err") if g.get("goal_err") is not None else np.nan, 1e-12) for g in goals]
    colors = ["tab:green" if g.get("success") else "tab:red" for g in goals]
    ax2.bar([str(s) for s in seeds], errs, color=colors)
    ax2.axhline(0.05, color="black", linestyle="--", linewidth=1.0, label="max allowed 0.05 m/rad")
    ax2.set_yscale("log")
    ax2.set_xlabel("goal_seed")
    ax2.set_ylabel("max(pos m, rot rad)")
    ax2.set_title("Goal pose error per target (green=success, red=fail)")
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
