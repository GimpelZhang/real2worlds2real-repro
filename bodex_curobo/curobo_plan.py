"""cuRobo v2 motion-planning leg for A3-3.

Uses the cuRobo v2 package installed in /mnt/venvs/isaac-arena (NVlabs/curobo
v2 clone at /mnt/assets/simpraxis/rsi_s2r1/curobo) with the public
`MotionPlanner` API: `MotionPlannerCfg.create(robot="franka.yml",
scene_model="collision_test.yml")` followed by `plan_pose`, which performs IK +
trajectory optimization with collision avoidance on GPU.  Five deterministic
target poses (goal_seeds 0..4) are planned; each result is checked for:
  * planner-reported success (IK + trajopt + constraints),
  * collision-free interpolated trajectory against the scene obstacle model
    using cuRobo's own SceneCollision sphere-distance query at activation
    distance 0 (zero cost means no penetration),
  * goal pose error from forward kinematics of the final trajectory waypoint,
    max(position error m, orientation geodesic error rad) <= 0.05.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _yaw_quat_wxyz(yaw: float) -> List[float]:
    return [float(np.cos(yaw / 2.0)), 0.0, 0.0, float(np.sin(yaw / 2.0))]


def generate_goal_poses(goal_seeds: List[int]) -> List[Dict[str, Any]]:
    """Deterministic target poses from goal_seeds (goal_seeds=0..4)."""
    base = np.array([0.50, 0.0, 0.30], dtype=np.float64)
    goals = []
    for seed in goal_seeds:
        rng = np.random.default_rng(20261218 + int(seed))
        dx = float(rng.uniform(0.00, 0.08))
        dy = float(rng.uniform(-0.10, 0.10))
        dz = float(rng.uniform(-0.05, 0.06))
        yaw = float(rng.uniform(-0.35, 0.35))
        pos = base + np.array([dx, dy, dz])
        goals.append(
            {
                "goal_seed": int(seed),
                "position": [float(x) for x in pos],
                "quaternion_wxyz": _yaw_quat_wxyz(yaw),
                "yaw_rad": yaw,
            }
        )
    return goals


def _quat_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    q1 = np.asarray(q1, dtype=np.float64).reshape(-1)[:4]
    q2 = np.asarray(q2, dtype=np.float64).reshape(-1)[:4]
    n1 = np.linalg.norm(q1)
    n2 = np.linalg.norm(q2)
    if n1 < 1e-12 or n2 < 1e-12:
        return float("nan")
    dot = abs(float(np.dot(q1 / n1, q2 / n2)))
    dot = min(1.0, max(-1.0, dot))
    return float(2.0 * np.arccos(dot))


class CuRoboPlanner:
    """Wrapper around cuRobo v2 MotionPlanner with collision verification."""

    def __init__(self, run_dir: Path, robot: str = "franka.yml",
                 scene_model: str = "collision_test.yml",
                 use_cuda_graph: bool = False):
        import torch
        import curobo.runtime as curobo_runtime
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

        self.torch = torch
        self.run_dir = Path(run_dir)
        cache = self.run_dir / "curobo_cache"
        cache.mkdir(parents=True, exist_ok=True)
        curobo_runtime.cache_dir = str(cache)
        self.robot = robot
        self.scene_model = scene_model
        self.config = MotionPlannerCfg.create(
            robot=robot,
            scene_model=scene_model,
            use_cuda_graph=use_cuda_graph,
        )
        self.planner = MotionPlanner(self.config)
        self.warmup_time_s = 0.0
        t0 = time.time()
        self.planner.warmup(enable_graph=False, num_warmup_iterations=1)
        self.warmup_time_s = time.time() - t0

    def plan_one(self, goal: Dict[str, Any]) -> Dict[str, Any]:
        torch = self.torch
        from curobo.types import GoalToolPose, JointState
        from curobo._src.geom.collision.buffer_collision import CollisionBuffer

        planner = self.planner
        ts = planner.trajopt_solver
        q_start = JointState.from_position(
            planner.default_joint_state.position.unsqueeze(0),
            joint_names=planner.joint_names,
        )
        pos = torch.tensor(
            [[[[goal["position"]]]]], device="cuda", dtype=torch.float32
        )
        quat = torch.tensor(
            [[[[goal["quaternion_wxyz"]]]]], device="cuda", dtype=torch.float32
        )
        goal_pose = GoalToolPose(
            tool_frames=planner.tool_frames, position=pos, quaternion=quat
        )
        t0 = time.time()
        res = None
        planner_error = None
        try:
            res = planner.plan_pose(
                goal_pose, q_start, max_attempts=3, enable_graph_attempt=99
            )
        except Exception as exc:  # record honestly, do not fake success
            planner_error = repr(exc)
        plan_time_s = time.time() - t0
        out: Dict[str, Any] = {
            "goal_seed": goal["goal_seed"],
            "target_position": goal["position"],
            "target_quaternion_wxyz": goal["quaternion_wxyz"],
            "planner_error": planner_error,
            "plan_time_s": float(plan_time_s),
            "planner_reported_success": False,
            "collision_free": False,
            "collision_max_cost": None,
            "world_collision_near_cost_1cm": None,
            "goal_pos_error_m": None,
            "goal_rot_error_rad": None,
            "goal_err": None,
            "success": False,
            "trajectory": None,
            "ee_positions": None,
        }
        if res is None or res.success is None:
            return out
        out["planner_reported_success"] = bool(res.success.any())
        out["planner_position_error"] = float(res.position_error.flatten()[0])
        out["planner_rotation_error"] = float(res.rotation_error.flatten()[0])
        out["planner_solve_time_s"] = float(res.solve_time)
        if not out["planner_reported_success"]:
            return out
        tr = res.get_interpolated_plan()  # full-dof JointState [1,1,T,9]
        active = ts.kinematics.get_active_js(tr)
        pos_traj = active.position[0, 0, :, :planner.action_dim].detach()  # [T,7]
        T = int(pos_traj.shape[0])
        # goal pose error via cuRobo FK at final waypoint
        js_last = JointState.from_position(
            pos_traj[-1:].clone(), joint_names=planner.joint_names
        )
        kin_last = ts.kinematics.compute_kinematics(js_last)
        tool_pose = kin_last.tool_poses.to_dict()[planner.tool_frames[0]]
        p_last = tool_pose.position.detach().cpu().numpy().reshape(-1)[:3]
        q_last = tool_pose.quaternion.detach().cpu().numpy().reshape(-1)[:4]
        pos_err = float(
            np.linalg.norm(p_last - np.asarray(goal["position"], dtype=np.float64))
        )
        rot_err = _quat_angle(q_last, goal["quaternion_wxyz"])
        goal_err = float(max(pos_err, rot_err))
        out["goal_pos_error_m"] = pos_err
        out["goal_rot_error_rad"] = rot_err
        out["goal_err"] = goal_err
        # collision check against scene obstacle model with cuRobo's
        # SceneCollision sphere-distance kernel at activation distance 0
        js_traj = JointState.from_position(
            pos_traj.unsqueeze(0).contiguous(), joint_names=planner.joint_names
        )
        kin_traj = ts.kinematics.compute_kinematics(js_traj)
        scene = ts.scene_collision_checker
        w = torch.ones(1, device="cuda", dtype=torch.float32)

        def _collision_cost(eta: float) -> float:
            buf = CollisionBuffer.from_shape(kin_traj.robot_spheres.shape, scene.device_cfg)
            eta_t = torch.tensor([eta], device="cuda", dtype=torch.float32)
            d = scene.get_sphere_distance(kin_traj, buf, w, eta_t)
            return float(d.max().detach().cpu())

        collision_max_cost = _collision_cost(0.0)
        near_cost = _collision_cost(0.01)
        out["collision_max_cost"] = collision_max_cost
        out["world_collision_near_cost_1cm"] = near_cost
        out["collision_free"] = bool(collision_max_cost <= 1e-7)
        out["collision_check"] = {
            "method": "curobo SceneCollision.get_sphere_distance (activation_distance=0; cost>0 = penetration)",
            "num_waypoints": T,
            "spheres_per_waypoint": int(kin_traj.robot_spheres.shape[-2]),
            "max_collision_cost_at_eta0": collision_max_cost,
            "max_collision_cost_at_eta0.01": near_cost,
        }
        # EE positions along trajectory for visualization
        try:
            kin_all = ts.kinematics.compute_kinematics(
                JointState.from_position(
                    pos_traj.unsqueeze(0).contiguous(),
                    joint_names=planner.joint_names,
                )
            )
            tp = kin_all.tool_poses.to_dict()[planner.tool_frames[0]]
            ee = tp.position.detach().cpu().numpy()
            if ee.ndim == 3:
                ee = ee[0]
            out["ee_positions"] = ee.tolist()
        except Exception:
            out["ee_positions"] = None
        out["trajectory"] = pos_traj.detach().cpu().numpy().tolist()
        out["num_waypoints"] = T
        out["success"] = bool(
            out["planner_reported_success"]
            and out["collision_free"]
            and goal_err <= 0.05
        )
        return out

    def close(self) -> None:
        try:
            self.planner.destroy()
        except Exception:
            pass


def run_curobo_planning(
    goal_seeds: List[int],
    run_dir: Path,
    max_goal_err: float = 0.05,
) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    import curobo
    import torch

    version = getattr(curobo, "__version__", "unknown")
    cuda_available = bool(torch.cuda.is_available())
    cuda_device = torch.cuda.get_device_name(0) if cuda_available else None
    goals = generate_goal_poses(goal_seeds)
    result: Dict[str, Any] = {
        "robot": "franka.yml",
        "scene_model": "collision_test.yml",
        "curobo_version": str(version),
        "curobo_package": str(Path(curobo.__file__).parent),
        "cuda_available": cuda_available,
        "cuda_device": cuda_device,
        "goal_seeds": list(goal_seeds),
        "max_goal_err_threshold": max_goal_err,
        "goals": [],
        "plan_successes": 0,
        "max_goal_err": None,
        "error": None,
    }
    try:
        t0 = time.time()
        planner = CuRoboPlanner(run_dir)
        result["init_warmup_s"] = time.time() - t0
        result["warmup_time_s"] = planner.warmup_time_s
        for goal in goals:
            gr = planner.plan_one(goal)
            result["goals"].append(gr)
        planner.close()
        result["total_plan_time_s"] = time.time() - t0
        succ = [g for g in result["goals"] if g["success"]]
        result["plan_successes"] = len(succ)
        errs = [g["goal_err"] for g in result["goals"] if g["goal_err"] is not None]
        result["max_goal_err"] = float(max(errs)) if errs else None
        # Also record the max goal error over successful plans (used for N10)
        succ_errs = [g["goal_err"] for g in succ]
        result["max_goal_err_successful"] = float(max(succ_errs)) if succ_errs else None
    except Exception as exc:
        result["error"] = repr(exc)
    return result
