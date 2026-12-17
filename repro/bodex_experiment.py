#!/usr/bin/env python3
"""A3-3 experiment: BODex bilevel grasp + cuRobo planning + ENPIRE preflight.

Run with /mnt/venvs/isaac-arena/bin/python (py3.12, torch CUDA, cuRobo v2,
matplotlib) or any environment with torch+numpy+scipy+yaml; cuRobo planning
requires the cuRobo v2 install and a CUDA GPU (A800 available here).
Writes result.json with schema spmipraxis.s2r1.a33_result.v1 and visuals
A3-3_bodex_grasp.png / A3-3_curobo_trajectory.png.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bodex_curobo.bodex_bilevel import (  # noqa: E402
    GraspOptimizationConfig,
    ObjectSpec,
    load_hand_spec,
    optimize_bodex_grasps,
)
from bodex_curobo.enpire_contract import run_enpire_preflight  # noqa: E402

DEFAULT_BODEX_ROOT = "/mnt/assets/simpraxis/rsi_s2r1/BODex"
DEFAULT_CUROBO_ROOT = "/mnt/assets/simpraxis/rsi_s2r1/curobo"
DEFAULT_ENPIRE_ROOT = "/mnt/assets/simpraxis/rsi_s2r1/ENPIRE"
DEFAULT_UPSTREAM_ROOT = "/mnt/assets/simpraxis/rsi_s2r1/real2worlds2real"
DEFAULT_RUN_DIR = "/mnt/artifacts/simpraxis/rsi_s2r1/runs/A3-3"
DEFAULT_VISUALS = "/mnt/artifacts/simpraxis/rsi_s2r1/visuals"
GOAL_SEEDS = [0, 1, 2, 3, 4]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    ap.add_argument("--visuals", default=DEFAULT_VISUALS)
    ap.add_argument("--bodex-root", default=DEFAULT_BODEX_ROOT)
    ap.add_argument("--curobo-root", default=DEFAULT_CUROBO_ROOT)
    ap.add_argument("--enpire-root", default=DEFAULT_ENPIRE_ROOT)
    ap.add_argument("--upstream-root", default=DEFAULT_UPSTREAM_ROOT)
    ap.add_argument("--bodex-seeds", type=int, default=16)
    ap.add_argument("--bodex-steps", type=int, default=2500)
    ap.add_argument("--bodex-seed", type=int, default=0)
    ap.add_argument("--object-radius", type=float, default=0.04)
    ap.add_argument("--bodex-device", default="auto")
    ap.add_argument("--skip-bodex", action="store_true")
    ap.add_argument("--skip-curobo", action="store_true")
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    visuals = Path(args.visuals)
    visuals.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    blockers = []
    boundaries = []

    # ---------------- BODex leg ----------------
    bodex_res = None
    bodex_error = None
    t_b = time.time()
    if not args.skip_bodex:
        try:
            spec = load_hand_spec(Path(args.bodex_root), object_radius=args.object_radius)
            obj = ObjectSpec(radius=args.object_radius)
            cfg = GraspOptimizationConfig(
                num_seeds=args.bodex_seeds,
                total_steps=args.bodex_steps,
                device=args.bodex_device,
                seed=args.bodex_seed,
            )
            def _cb(d):
                print("[bodex]", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)
            bodex_res = optimize_bodex_grasps(spec, obj, cfg, progress_cb=_cb)
            bodex_res["hand_spec_summary"] = spec.summary()
            bodex_res["source"] = {
                "bodex_root": args.bodex_root,
                "hand_asset_used": "src/curobo/content/assets/robot/shadow_hand/right_sim.urdf",
                "robot_config": "src/curobo/content/configs/robot/right_shadow_hand_sim.yml",
                "sphere_config": "src/curobo/content/configs/robot/spheres/right_shadow_hand.yml",
                "manip_config": "src/curobo/content/configs/manip/sim_shadow/fc.yml",
            }
            bodex_res["module_bodex_runtime_s"] = bodex_res.get("runtime_s")
        except Exception as exc:
            bodex_error = repr(exc)
            blockers.append(f"bodex_leg_error: {bodex_error}")
            traceback.print_exc()
    (run_dir / "bodex_leg_time_s.txt").write_text(str(time.time() - t_b), encoding="utf-8")
    if bodex_res is not None:
        (run_dir / "bodex_result.json").write_text(json.dumps(bodex_res, indent=1), encoding="utf-8")

    # ---------------- cuRobo leg ----------------
    curobo_res = None
    curobo_error = None
    t_c = time.time()
    if not args.skip_curobo:
        try:
            from bodex_curobo.curobo_plan import run_curobo_planning
            curobo_res = run_curobo_planning(GOAL_SEEDS, run_dir, max_goal_err=0.05)
            curobo_res["curobo_clone_path"] = args.curobo_root
            if curobo_res.get("error"):
                curobo_error = curobo_res["error"]
                blockers.append(f"curobo_leg_error: {curobo_error}")
        except Exception as exc:
            curobo_error = repr(exc)
            blockers.append(f"curobo_leg_error: {curobo_error}")
            traceback.print_exc()
    if curobo_res is not None:
        (run_dir / "curobo_result.json").write_text(json.dumps(curobo_res, indent=1), encoding="utf-8")

    # ---------------- ENPIRE contract leg ----------------
    enpire_res = None
    enpire_error = None
    try:
        station_root = run_dir / "enpire_station_root"
        enpire_res = run_enpire_preflight(
            Path(args.enpire_root), Path(args.upstream_root), station_root, run_dir
        )
        (run_dir / "enpire_preflight.json").write_text(json.dumps(enpire_res, indent=1), encoding="utf-8")
    except Exception as exc:
        enpire_error = repr(exc)
        blockers.append(f"enpire_leg_error: {enpire_error}")
        traceback.print_exc()

    # ---------------- visuals ----------------
    visual_paths = {}
    try:
        from bodex_curobo.visualize import plot_bodex_grasp, plot_curobo_trajectories
        if bodex_res is not None and bodex_res.get("geometry", {}).get("hand_sphere_centers"):
            p = visuals / "A3-3_bodex_grasp.png"
            plot_bodex_grasp(bodex_res, p, args.object_radius)
            visual_paths["bodex_grasp_png"] = str(p)
        if curobo_res is not None and curobo_res.get("goals"):
            p = visuals / "A3-3_curobo_trajectory.png"
            plot_curobo_trajectories(curobo_res, p)
            visual_paths["curobo_trajectory_png"] = str(p)
    except Exception as exc:
        blockers.append(f"visualization_error: {exc!r}")
        traceback.print_exc()

    # ---------------- checks + result.json ----------------
    bodex_feasible_grasps = int(bodex_res.get("feasible_grasps", 0)) if bodex_res else 0
    curobo_successes = int(curobo_res.get("plan_successes", 0)) if curobo_res else 0
    goal_errs = []
    if curobo_res:
        for g in curobo_res.get("goals", []):
            goal_errs.append({
                "goal_seed": g.get("goal_seed"),
                "success": g.get("success"),
                "goal_err": g.get("goal_err"),
                "goal_pos_error_m": g.get("goal_pos_error_m"),
                "goal_rot_error_rad": g.get("goal_rot_error_rad"),
                "collision_free": g.get("collision_free"),
                "collision_max_cost": g.get("collision_max_cost"),
                "planner_reported_success": g.get("planner_reported_success"),
            })
    numeric_errs = [e["goal_err"] for e in goal_errs if e["goal_err"] is not None]
    curobo_max_goal_err = float(max(numeric_errs)) if numeric_errs else None
    enpire_checks = enpire_res.get("checks", {}) if enpire_res else {}
    checks = {
        "bodex_feasible_grasps_ge_1": bool(bodex_feasible_grasps >= 1),
        "curobo_plan_success_ge_4": bool(curobo_successes >= 4),
        "curobo_max_goal_err_le_0.05": bool(
            curobo_max_goal_err is not None and curobo_max_goal_err <= 0.05
        ),
        "enpire_instruction_present": bool(enpire_checks.get("enpire_instruction_present", False)),
        "research_session_preflight_ok": bool(enpire_checks.get("research_session_preflight_ok", False)),
        "station_tool_listed": bool(enpire_checks.get("station_tool_listed", False)),
    }
    passed = all(checks.values())

    code_files = [
        HERE / "bodex_curobo/__init__.py",
        HERE / "bodex_curobo/bodex_bilevel.py",
        HERE / "bodex_curobo/curobo_plan.py",
        HERE / "bodex_curobo/enpire_contract.py",
        HERE / "bodex_curobo/visualize.py",
        HERE / "repro/bodex_experiment.py",
        HERE / "tests/test_a33_contract.py",
    ]
    code_artifacts = {}
    for cf in code_files:
        if cf.is_file():
            code_artifacts[cf.name] = {"path": str(cf), "sha256": sha256_file(cf)}
        else:
            code_artifacts[cf.name] = {"path": str(cf), "sha256": None}
    output_artifacts = {}
    for name, p in [
        ("bodex_result_json", run_dir / "bodex_result.json"),
        ("curobo_result_json", run_dir / "curobo_result.json"),
        ("enpire_preflight_json", run_dir / "enpire_preflight.json"),
    ] + [(k, Path(v)) for k, v in visual_paths.items()]:
        output_artifacts[name] = {
            "path": str(p),
            "exists": p.is_file(),
            "sha256": sha256_file(p) if p.is_file() else None,
        }

    b_best = bodex_res.get("best_seed", {}) if bodex_res else {}
    metrics = {
        "bodex_feasible_grasps": bodex_feasible_grasps,
        "bodex_num_seeds": int(bodex_res.get("num_seeds", 0)) if bodex_res else 0,
        "bodex_runtime_s": float(bodex_res.get("runtime_s", 0.0)) if bodex_res else None,
        "bodex_best_seed_index": bodex_res.get("best_seed_index") if bodex_res else None,
        "bodex_best_grasp_error": b_best.get("grasp_error"),
        "bodex_best_dist_error": b_best.get("dist_error"),
        "bodex_best_noncontact_min_clearance_m": b_best.get("noncontact_min_clearance_m"),
        "bodex_best_self_min_clearance_m": b_best.get("self_min_clearance_m"),
        "bodex_best_penetration_ok": b_best.get("penetration_ok"),
        "bodex_best_self_collision_ok": b_best.get("self_collision_ok"),
        "bodex_best_contacts_m": b_best.get("contact_distances_m"),
        "bodex_feasible_seed_indices": bodex_res.get("feasible_indices") if bodex_res else [],
        "bodex_object": bodex_res.get("object") if bodex_res else None,
        "curobo_successes": curobo_successes,
        "curobo_goal_errors": goal_errs,
        "curobo_max_goal_err": curobo_max_goal_err,
        "curobo_collision_free_count": int(sum(1 for e in goal_errs if e.get("collision_free"))),
        "curobo_planner_reported_successes": int(sum(1 for e in goal_errs if e.get("planner_reported_success"))),
        "curobo_curobo_version": curobo_res.get("curobo_version") if curobo_res else None,
        "curobo_cuda_device": curobo_res.get("cuda_device") if curobo_res else None,
        "enpire_instruction_sha256": (
            enpire_res.get("enpire_instruction", {}).get("sha256") if enpire_res else None
        ),
        "enpire_instruction_path": (
            enpire_res.get("paths", {}).get("instruction_path") if enpire_res else None
        ),
        "enpire_station_listing_ready_tools": (
            enpire_res.get("station_listing", {}).get("listed_ready_tools") if enpire_res else None
        ),
        "wallclock_s": float(time.time() - t0),
    }

    boundaries.extend([
        ("BODex leg: original BODex cuRobo fork CUDA extensions (curobolib *.cu, coal wrapper) were not built; "
         "upstream pins torch 2.2.2 + CUDA 12.1 while host nvcc is 11.8 and isaac-arena torch is 2.11+cu130. "
         "Implemented a faithful lightweight bilevel optimizer using BODex hand URDF/sphere assets, fc.yml "
         "contact strategy/grasp_cfg, BODex cost weights and QPEnergy constraints/objective; DGN_2k object assets "
         "are not bundled upstream, so a constructed sphere object sample is used."),
        ("BODex QP force-closure: constraints follow QPEnergy._init_LCQP_lu (8-gon friction cone miu=0.1, pressure "
         "bounds 0.01..1, pressure subset constraints, k >= k_lower=0.2; upstream glh helper has swapped l/u on the "
         "k row, so the well-formed gh row is used). Objective uses unregularised ||semi_Q x||^2 matching QPEnergy's "
         "reported Q_matrix2 energy and upstream curobo/opt/qp/osqp.py; the 0.01 pressure diagonal in batch_reluqp "
         "floors residual ~0.005 on ideal force-closure sets and would make the 0.001 threshold unreachable."),
        ("cuRobo planning: uses installed cuRobo v2 MotionPlanner (franka.yml, collision_test.yml) on A800; "
         "collision-free confirmed with cuRobo SceneCollision.get_sphere_distance at activation distance 0."),
        ("ENPIRE research_session: contract/manifest/adapter preflight only; no station, simulator or real robot "
         "was launched and no real-robot output is produced or fabricated."),
    ])

    result = {
        "schema": "simpraxis.s2r1.a33_result.v1",
        "item": "A3-3",
        "pass": bool(passed),
        "checks": checks,
        "metrics": metrics,
        "artifacts": {
            "code": code_artifacts,
            "outputs": output_artifacts,
        },
        "protocol": {
            "numeric_compare_id": "N10-bodex-curobo-enpire",
            "threshold": "bodex_feasible_grasps>=1 and curobo_plan_success>=4 and max_goal_err<=0.05 and enpire_instruction_present and research_session_preflight_ok and station_tool_listed",
            "aggregation": "bodex feasible grasps >=1 on bundled sample; cuRobo >=4/5 collision-free successful plans and max goal pose error <=0.05 m/rad; ENPIRE instruction file present; station tool list includes research_session",
            "n_goals": 5,
            "goal_seeds": GOAL_SEEDS,
            "research_session_preflight": "verify enpire/policy/autoresearch_instruction.md sha256 + station tool manifest research_session requires_compute/status + adapter argv --help/parse check; check upstream policy_development/configs/station/tools research_session definition and station_harness contract; astra_station catalog listing shows research_session ready",
            "bodex_checks": bodex_res.get("criteria") if bodex_res else None,
            "curobo_success_definition": "planner_reported_success AND collision_free (SceneCollision eta=0 cost<=1e-7) AND max(goal_pos_error_m, goal_rot_error_rad)<=0.05",
            "enpire_mode": "contract_preflight_only (no real-robot invocation)",
        },
        "boundaries": boundaries,
        "blockers": blockers + ([f"bodex_error: {bodex_error}"] if bodex_error else []) + ([f"curobo_error: {curobo_error}"] if curobo_error else []) + ([f"enpire_error: {enpire_error}"] if enpire_error else []),
        "wallclock_s": float(time.time() - t0),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({
        "schema": result["schema"], "item": result["item"], "pass": result["pass"],
        "checks": checks,
        "bodex_feasible_grasps": bodex_feasible_grasps,
        "curobo_successes": curobo_successes,
        "curobo_max_goal_err": curobo_max_goal_err,
        "wallclock_s": result["wallclock_s"],
    }, indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
