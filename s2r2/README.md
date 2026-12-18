# RSI-S2-R2 (Q34) — Real Capture → Physical Twin & Fidelity Benchmark

Reproduction code for the RSI-S2-R2 campaign (track_2 Q34), continuing the Real2Worlds2Real
(arXiv:2611.31098v2) reproduction with the **R1** route from the Q33 reflection:
real public datasets → USD/USDZ physical twins → automatic render compare–correct loop →
digital cousins → Appendix D world-fidelity metrics & Table 2 deviation register.

- Campaign plan: `PLAN.md` (`~/文档/RSI_S2R2_Plan_detailed.md`)
- Acceptance baseline v2: `ACCEPTANCE_BASELINE_V2.md` (`~/文档/RSI_Q33_验收基准_v2.md`)
- Report: `REPORT.md` (four-section closeout report; verdicts `POINT1_NOT_ESTABLISHED`, `POINT8_PARTIAL`)
- Deviations: `deviations.md` (D-01..D-17) + SL-01 user-signed scope line (Table 3 physics calibration deferred to Q35=R2)

## Contents

| File | Role |
|---|---|
| `build_physics_twin.py` | Builds `twin.usda/.usdz` + `twin_meta.json` from a `calibrated_scene_reconstruction` session: reconstructed supports (scene-graph furniture boxes) + objects (MoGe/mask world-point robust boxes), plus a programmatic mechanism bench (`/World/mechanisms`: threaded cap revolute+limits+drive, gear pair revolute+limits+drive, drawer prismatic+limits+drive, cloth SimPraxisClothAPI/newton_vbd, fluid SimPraxisFluidMPMAPI/newton_implicit_mpm) |
| `isaac_twin_assert.py` | Clean Isaac Sim 6.2 open + schema assertions (collision convex/SDF, joints limits+drive, cloth/fluid schemas, articulation roots) |
| `isaac_twin_replay.py` | Clean Isaac Lab 3 physics replay (dt=1/240, 300 steps): finite states, bounded gravity settle, driven-joint tracking |
| `newton_cloth_fluid_replay.py` | Newton 1.6.1 / Warp 1.17.0 replay: SolverVBD cloth and SolverImplicitMPM fluid states finite & bounded |
| `blender_render_mask.py`, `compare_correct_loop.py` | Automatic render compare–correct loop: Blender 4.5.15 renders candidate silhouette/RGB from the calibrated reference camera; per-round mask IoU / PSNR / SSIM + upstream `object_refine.pieces(...,0.003)` local difference; automatic parameter update + accept/reject records |
| `cousins_check.py` | Digital-cousin structural/semantic variants validated by upstream `real2sim_harness.cousin_contract.compare_structure/validate_cousin` (upstream full generation chain not executed — see D-15) |
| `metrics_appendix_d.py` | Appendix D 11 metrics (Eq. S1–S9) + synthetic positive/negative self-checks (incl. PyBullet 300@240Hz controls) |
| `measure_twin.py` | Measures the 11 metrics on the delivered twin (Blender render, analytic twin depth, PyBullet stability/penetration, support recall, surface occupancy IoU) |
| `closure.py`, `env_check.py`, `compare_cold_run.py` | Closeout machine judge (E1–E5, POINT1/POINT8), environment evidence, cold-run failure-set diff |
| `spec.py`, `prereg.py`, `precheck_s2r2.py`, `lock_s2r2.py`, `record_lock_sign.py` | Engine-side stage-0 preregistration/instrument builders and LOCK tooling (host paths documented in the plan/ledger) |

## Environment / reproduction notes

- The reconstruction front-end uses the upstream `real2worlds2real` repository copy
  (`calibrated_scene_reconstruction`, real2sim-harness, setups `envs/recon`, `envs/da3`) and Blender 4.5.15,
  Isaac Sim/Lab 6.2/3, Newton 1.6.1, plus HF weights (SAM3, MoGe-2 vitl-normal, DA3NESTED-GIANT-LARGE-1.1, big-lama).
  Machine-specific paths default to the host layout (`/mnt/assets/simpraxis/rsi_s2r2/...`,
  `/mnt/venvs/...`); override where supported with env vars:
  `REAL2SIM_SCRIPTS` (upstream `real2sim/scripts`), `BLENDER`, `S2R2_EVIDENCE_ROOT`.
- Scripts that import `scripts.track.s2r2.*` fall back to sibling imports when run as plain files
  inside this directory.
- Evidence and run logs from the original campaign remain under `/mnt/artifacts/simpraxis/rsi_s2r2/`
  (not redistributed); `REPORT.md` records hashes and readings.
- License: MIT (repository `LICENSE`). Third-party libraries/assets retain their own licenses
  (`THIRD_PARTY_NOTICES.md`; new model licences: SAM 3 gated, MoGe-2 CC BY-NC-SA 4.0, DA3 CC BY-NC 4.0,
  LaMa Apache-2.0, ARKitScenes non-commercial research, HOPE-Video no LICENSE file in dataset).
