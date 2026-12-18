# Deviations (append-only; authoritative copy: campaign closeout/deviation_registry.json)

- D-01: development/LLM-assisted stage uses deepseek-v4.1-flash instead of GPT-6 Astra (user-authorized 2026-12-17).
- D-02: runtime is Isaac Sim 6.2.0 / Isaac Lab 3 (isaaclab 28.0.0) / Newton 1.6.1 / Warp 1.17.0 instead of paper 5.1 / Lab 2.3 / Newton 1.7.0.
- D-03: real robot excluded per proposal conclusion 1 (Table 1(a)(b) not scored).
- D-04: paper Table 2/3/S1 evaluation slices, baselines, and task code are not released; kept as external anchors only.
- D-05: /mnt cleanup performed in three batches (archives docs/verdicts extracted before deleting data tarballs); weight copies deleted with per-file sha256 provenance.
- D-06: lightweight world-building route (Agent-Blender + mesh) chosen; SAM3D/SAM3/DA3/3DGRUT heavy stack not provisioned.
- D-06: A1-1 lightweight route (Agent-Blender + mesh); SAM3D/SAM3/DA3/VGGT/3DGRUT heavy stack not provisioned, Table 2 external anchor not scored.
- D-07: A1-2 native synthetic sliding trial replaces paper Table 3 seven-task video calibration (EV-RealPhys/IRIS/GAUGE slices & baselines not released).
- D-08: A3-2 self-built lightweight 2D/3D manipulation task replaces paper Stack Cups/Fold Cloth task definitions/data; N9 scores mechanism direction with conservative thresholds.
- D-09: A3-1 uses self-built synthetic cloud_q29 demonstrations (40 train / 10 held-out fixed seeds) instead of paper's 60 real-robot demos; N8 scores contract and learnability, not paper real-robot ACT accuracy.
- D-10: A3-3 uses open-source repo bundled samples/hand descriptors and synthetic goal poses; no real-robot hand calibration or deployment.
- D-05 recovery note: 15 OpenPI openpi_public_assets files lack HF revision; GCS bucket root HTTP 200 but object path HTTP 404. Recovery recipe: fetch official OpenPI `pi05_droid_jointpos` assets (openpi-assets bucket / DAVIAN-Robotics/pi05_droid_jointpos HF conversion repo per local README) and verify each file against prune_manifest.json sha256 entries.
- D-11: A1-1 reference image is a self-authored synthetic red mug (not upstream previews); cousins generated via same harness run_blender parameterized source (upstream cousins LLM agent stage not executed — no Codex/OpenAI auth).
- D-12: A1-4 station task/backend/scripted expert self-built (numpy state_vector); transport=command no paid LLM; e2e chain real2sim/station_task advance via minimal self-authored astra_twin_delivery_v1; socat absent -> Python UNIX-socket relay shim; tools listed only evaluate/synthesize_program for state_vector.
- D-13: A3-2 perturbation = fixed function shifting agent start orientation (100..178 deg); scaling large=200 demos shares DP-BC checkpoint/protocol.
- D-14: A3-3 BODex leg = faithful lightweight bilevel optimizer using upstream hand URDF/sphere/fc.yml assets and constructed sphere object sample (upstream BODex CUDA fork extensions not built; DGN_2k assets not bundled); cuRobo = installed v2 MotionPlanner on A800; ENPIRE = contract preflight only, no real-robot invocation.
