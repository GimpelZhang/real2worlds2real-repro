# RSI-S2-R2c (Q34c 平台期诊断+改进战役) 复现代码

- 计划：`PLAN.md`；验收基准：`ACCEPTANCE_BASELINE_V2.md`；结案报告：`REPORT.md`；偏差：`deviations.md`
- 账套 2929（0 付费网关行）；证据根 `/mnt/artifacts/simpraxis/rsi_s2r2c/`；工作资产 `/mnt/assets/simpraxis/rsi_s2r2c/`
- 判词：**Q34C_ESTABLISHED（在 SL-01 范围内）** / POINT1_ESTABLISHED / POINT8_PARTIAL；改进曲线 r0 24/25 e1_e4 22/23 → r1 25/25 e1_e4 23/23（FC-05 归零，FC-03 已知限制 2）；盲评 A/B 12/12×2；冷跑零新增红。
- 本目录文件：
  - 阶段0：spec.py / prereg.py / precheck_s2r2c.py / lock_s2r2c.py / record_lock_sign.py / eval_round.py / closure.py / watch_run.sh
  - 修复/证据模块：repair_mesh_cam.py（template fit mesh → objects/<obj>/mesh_cam.glb 变换与记录）、
    cousins_evidence.py（上游 scene.cousins.variants 输出 → canonical 指纹/diff + 上游 compare_structure/validate_cousin 证据写 cousins.json）
- 上游补丁 P-C01（materials 无墙观测回退）与资产预置/box_2 session kit 记录见证据根 `runs/patches/`、`runs/round_01/` 与 `~/文档/RSI_S2R2c_Plan_Complete.md`；孪生/断言/测量复用 `s2r2/`，闭环与 Q34b 机制复用 `s2r2b/`。
