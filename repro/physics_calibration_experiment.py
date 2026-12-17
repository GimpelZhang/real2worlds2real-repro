#!/usr/bin/env python3
"""A1-2: video-physics calibration via upstream native Newton experiment interface.

Synthetic planar slide with known ground-truth kinetic friction mu*=0.35.
For each of 5 deterministic trials (seeds 0..4, varying release speed), generate an
analytic Coulomb observation track, then recover mu with upstream
`real2sim_harness.physics_inference.run_trial` + `NewtonExperimentRunner`
(Newton 1.6.1 + Warp 1.17, XPBD), bounded candidate search, and retained trial
evidence (request/rollout/receipt/report/states.npz).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

UP_SRC = "/mnt/assets/simpraxis/rsi_s2r1/real2worlds2real/real2sim/src"
if UP_SRC not in sys.path:
    sys.path.insert(0, UP_SRC)

MU_TRUE = 0.35
G = 9.81
SEEDS = [0, 1, 2, 3, 4]
V0_BY_SEED = {0: 1.2, 1: 1.35, 2: 1.5, 3: 1.65, 4: 1.8}
FRAMES, SUBSTEPS, SAMPLE_DT = 41, 6, 0.025
KE, KD, MASS = 1e7, 1e3, 0.5


def analytic_x(v0: float, mu: float, t: float) -> float:
    t_stop = v0 / (mu * G)
    if t >= t_stop:
        return v0 * v0 / (2 * mu * G)
    return v0 * t - 0.5 * mu * G * t * t


def make_observations(seed: int) -> dict:
    v0 = V0_BY_SEED[seed]
    times = [round(i * SAMPLE_DT, 6) for i in range(FRAMES)]
    xs = [[analytic_x(v0, MU_TRUE, t)] for t in times]
    return {
        "schema_version": 1,
        "clock_source": "synthetic analytic Coulomb sliding clock; release at t=0",
        "tracks": [{
            "id": "box.center", "units": "m", "frame": "world",
            "source": "analytic Coulomb sliding reference (mu*=0.35)",
            "observable": "body center",
            "residual_scale": 0.01,
            "time_s": times, "values": xs,
            "sample_state": ["observed"] * len(times),
        }],
        "events": {"stop": None},
    }


def make_experiment(seed: int, obs: dict) -> dict:
    return {
        "target_backend": "newton",
        "observations": obs,
        "initial_state": {"body": "box", "pose_xyz": [0.0, 0.0, 0.06], "velocity_x_m_s": V0_BY_SEED[seed],
                          "half_extents_m": [0.05, 0.05, 0.05], "mass_kg": MASS},
        "controls": {"release_time_s": 0.0, "external_contact": "none (free slide after release)"},
        "sources": {"geometry": "analytic box 0.10 m on ground plane",
                    "observations": {"seed": seed, "mu_true": MU_TRUE, "v0": V0_BY_SEED[seed]},
                    "solver_spec": "Newton 1.6.1 SolverXPBD iterations=10"},
        "solver": {"backend": "newton", "frames": FRAMES, "substeps": SUBSTEPS,
                   "sample_dt_s": SAMPLE_DT, "iterations": 10, "ke": KE, "kd": KD},
        "comparison": {"max_gap_s": 0.03, "time_offset_s": 0.0},
    }


def make_runner(experiment: dict):
    import newton
    import warp as wp
    from real2sim_harness.newton_experiments import NewtonExperimentRunner

    def build_model(exp, device):
        mu_init = 0.20  # overwritten by bind_coefficients before solver construction
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -G))
        cfg_ground = newton.ModelBuilder.ShapeConfig(mu=mu_init, ke=KE, kd=KD)
        builder.add_ground_plane(cfg=cfg_ground)
        cfg_box = newton.ModelBuilder.ShapeConfig(mu=mu_init, ke=KE, kd=KD, density=500.0)
        pose = exp["initial_state"]["pose_xyz"]
        body = builder.add_link(xform=wp.transform(p=wp.vec3(*pose), q=wp.quat_identity()),
                                mass=float(exp["initial_state"]["mass_kg"]), label="box")
        hx, hy, hz = exp["initial_state"]["half_extents_m"]
        builder.add_shape_box(body, hx=hx, hy=hy, hz=hz, cfg=cfg_box)
        builder.add_articulation([builder.add_joint_free(body)], label="box_free")
        return builder.finalize()

    def make_solver(model, settings):
        return newton.solvers.SolverXPBD(model, iterations=int(settings.get("iterations", 10)))

    def initialize(model, state, control, exp):
        qd = state.body_qd.numpy().copy()
        qd[0, 0] = float(exp["initial_state"]["velocity_x_m_s"])
        state.body_qd.assign(qd)

    def observe(model, state, time_s, exp):
        q = state.body_q.numpy().reshape(-1, 7)[0]
        return {"box.center": np.array([float(q[0])], dtype=float)}

    bindings = {"contact.dynamic_friction": [
        {"field": "shape_material_mu", "indices": [[0], [1]]}],
    }
    return NewtonExperimentRunner(build_model, make_solver, observe, bindings, device="cpu",
                                  initialize=initialize), bindings


def plot_fit(obs_x, sim_best, sim_init, out_png: Path):
    W, H, pad = 640, 360, 50
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    allv = obs_x + sim_best + sim_init
    xmin, xmax = min(allv), max(allv) * 1.05 or 1.0
    dr.rectangle([pad, pad, W - 20, H - pad], outline="black")
    def poly(vals, color):
        n = len(vals)
        pts = [(pad + i * (W - pad - 20) / max(1, n - 1),
                H - pad - (v - xmin) / max(1e-9, xmax - xmin) * (H - 2 * pad)) for i, v in enumerate(vals)]
        if len(pts) > 1:
            dr.line(pts, fill=color, width=2)
    poly(obs_x, (0, 0, 0))
    poly(sim_best, (30, 120, 220))
    poly(sim_init, (210, 60, 60))
    dr.text((pad, 18), "observed(black) best-mu(blue) initial-mu(red): box x(t)", fill="black")
    dr.text((pad, H - 30), f"t 0..{(FRAMES-1)*SAMPLE_DT:.2f}s; x range {xmin:.3f}..{xmax:.3f} m", fill="black")
    img.save(out_png)


def main():
    from real2sim_harness.physics_inference import run_trial

    run = Path("/mnt/artifacts/simpraxis/rsi_s2r1/runs/A1-2")
    visuals = Path("/mnt/artifacts/simpraxis/rsi_s2r1/visuals")
    run.mkdir(parents=True, exist_ok=True)
    visuals.mkdir(parents=True, exist_ok=True)
    for sub in ("trials", "search"):
        p = run / sub
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True)
    t0 = time.time()
    parameters = [{"name": "contact.dynamic_friction", "units": "1",
                   "target": "box/ground contact pair",
                   "bounds": [0.05, 0.9],
                   "rationale": "Coulomb kinetic friction from planar sliding free phase",
                   "log": False}]
    coarse = [0.12, 0.18, 0.24, 0.30, 0.36, 0.42, 0.48, 0.54, 0.60]
    results = []
    plot_data = {}
    for seed in SEEDS:
        obs = make_observations(seed)
        experiment = make_experiment(seed, obs)
        runner, bindings = make_runner(experiment)
        trials = []
        def trial(candidate, tag):
            out = run / "trials" / f"seed{seed}_{tag}"
            report = run_trial(experiment, parameters, candidate, runner, out)
            trials.append({"tag": tag, "candidate": candidate, "score": report.get("score"),
                           "complete": report.get("complete"), "dir": str(out),
                           "applied_parameters": report.get("applied_parameters")})
            return report
        scores = []
        for i, mu in enumerate(coarse):
            r = trial({"contact.dynamic_friction": float(mu)}, f"coarse{i:02d}_mu{mu:.2f}")
            scores.append((r.get("score") if r.get("score") is not None else 1e9, mu, r))
        score_init = scores[0][0] if scores else None
        best_score, best_mu, best_report = min(scores, key=lambda x: x[0])
        # local refinement ±0.03 around best coarse mu, 4 candidates
        local = [round(min(0.9, max(0.05, best_mu + d)), 4) for d in (-0.03, -0.015, 0.015, 0.03)]
        for i, mu in enumerate(local):
            r = trial({"contact.dynamic_friction": float(mu)}, f"refine{i:02d}_mu{mu:.3f}")
            sc = r.get("score") if r.get("score") is not None else 1e9
            if sc < best_score:
                best_score, best_mu, best_report = sc, mu, r
        rel_err = abs(best_mu - MU_TRUE) / MU_TRUE
        # initial-mu (first candidate) rollout for plotting
        init_dir = run / "trials" / f"seed{seed}_coarse00_mu{coarse[0]:.2f}"
        init_roll = json.loads((init_dir / "rollout.json").read_text())
        best_roll = json.loads((Path(trials[[t["candidate"]["contact.dynamic_friction"] for t in trials].index(best_mu)]["dir"]) / "rollout.json").read_text())
        obs_x = [v[0] for v in obs["tracks"][0]["values"]]
        sim_best = [v[0] for v in best_roll["tracks"][0]["values"]]
        sim_init = [v[0] for v in init_roll["tracks"][0]["values"]]
        plot_data[seed] = (obs_x, sim_best, sim_init)
        # receipt evidence from best trial
        best_dir = Path(trials[[t["candidate"]["contact.dynamic_friction"] for t in trials].index(best_mu)]["dir"])
        receipt = json.loads((best_dir / "receipt.json").read_text())
        report = json.loads((best_dir / "report.json").read_text())
        results.append({
            "seed": seed, "v0": V0_BY_SEED[seed], "mu_true": MU_TRUE,
            "mu_hat": best_mu, "rel_err": rel_err,
            "score_initial": score_init, "score_final": best_score,
            "score_ratio": (best_score / score_init) if score_init else None,
            "complete": bool(report.get("complete")), "ok": bool(report.get("ok")),
            "receipt_backend": receipt.get("backend"), "receipt_version": receipt.get("version"),
            "applied_parameters": receipt.get("applied_parameters"),
            "n_trials": len(trials), "best_trial_dir": str(best_dir),
            "trials": trials,
        })
        print(f"seed {seed}: mu_hat={best_mu:.4f} rel_err={rel_err:.4f} score_init={score_init:.4f} score_final={best_score:.6f}", flush=True)
    plot_fit(*plot_data[SEEDS[2]], visuals / "A1-2_physics_calibration_fit.png")
    rel_errs = [r["rel_err"] for r in results]
    median_rel = float(np.median(rel_errs))
    each_score_ok = all(r["score_ratio"] is not None and r["score_ratio"] <= 0.5 for r in results)
    each_complete = all(r["complete"] and r["ok"] for r in results)
    receipt_ok = all(r["receipt_backend"] == "newton" and r["receipt_version"] and r["applied_parameters"] for r in results)
    checks = {
        "native_experiment_trial_receipt": receipt_ok,
        "observation_compare_complete": each_complete,
        "median_friction_rel_err_le_0.15": median_rel <= 0.15,
        "each_trial_score_final_le_0.5_initial": each_score_ok,
    }
    out = {"schema": "simpraxis.s2r1.a12_result.v1", "item": "A1-2",
           "pass": all(checks.values()), "checks": checks,
           "metrics": {"mu_true": MU_TRUE, "mu_hat_per_seed": [r["mu_hat"] for r in results],
                       "rel_err_per_seed": rel_errs, "median_rel_err": median_rel,
                       "n_trials_per_seed": [r["n_trials"] for r in results]},
           "seeds": SEEDS, "trials": results,
           "upstream_interface": "real2sim_harness.physics_inference.run_trial + newton_experiments.NewtonExperimentRunner",
           "backend": "Newton 1.6.1 SolverXPBD (CPU) / Warp 1.17.0",
           "note": "A1-2 surrogate synthetic planar slide (D-07); not paper Table 3 seven-task video calibration",
           "artifacts": {"fit_png": str(visuals / "A1-2_physics_calibration_fit.png"),
                         "trials_root": str(run / "trials")},
           "wallclock_s": round(time.time() - t0, 2)}
    (run / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"pass": out["pass"], "checks": checks, "median_rel_err": median_rel}, ensure_ascii=False))
    return 0 if out["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
