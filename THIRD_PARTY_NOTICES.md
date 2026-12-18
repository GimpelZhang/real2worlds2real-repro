# Third-party notices

This repository contains original reproduction code (MIT, see LICENSE) and
references/reads the following external open-source projects at runtime; their
own licenses and notices continue to apply to their assets and code:

- Real2Worlds2Real (github.com/real2worlds2real/real2worlds2real) — MIT License.
  Upstream harness/real2sim/station APIs, example USDZ scenes and contract docs
  are referenced read-only from a local clone; no upstream non-MIT assets are
  redistributed here.
- BODex (JYChen18/BODex) — NVIDIA License / upstream terms of the BODex
  repository; `bodex_curobo/bodex_bilevel.py` is a lightweight reimplementation
  reading local hand assets (`right_sim.urdf`, `right_shadow_hand_sim.yml`,
  `fc.yml`) at runtime; no BODex source or assets are redistributed here.
- cuRobo (NVlabs/curobo) — Apache License 2.0; used at runtime from an installed
  environment (`MotionPlanner`, `SceneCollision`); not vendored here.
- ENPIRE (NVlabs/ENPIRE) — Apache License 2.0; instruction/contract files are
  read at runtime from a local clone; not vendored here.
- LeRobot, Diffusion Policy, DP3, ACT — referenced method designs only; no
  third-party source files are vendored in this repository.
