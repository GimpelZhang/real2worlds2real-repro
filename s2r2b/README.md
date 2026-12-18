# RSI-S2-R2b (Q34b 改进战役) 复现代码

- 计划：`PLAN.md`；验收基准：`ACCEPTANCE_BASELINE_V2.md`；结案报告：`REPORT.md`；偏差：`deviations.md`
- 账套 2928（0 付费网关行）；证据根 `/mnt/artifacts/simpraxis/rsi_s2r2b/`；工作资产 `/mnt/assets/simpraxis/rsi_s2r2b/`
- 本目录文件：
  - 阶段0：spec.py / prereg.py / precheck_s2r2b.py / lock_s2r2b.py / record_lock_sign.py / eval_round.py / closure.py / watch_run.sh
  - 修复模块：loop_optimize.py（闭环 v3：valid-pixel clip + axis + 解析投影提案 + EEVEE 证据 + 颜色搜索）、
    blender_worker.py（常驻 EEVEE/Workbench 渲染 worker）、fix_world_frame_hope0001.py（RP-01a 数据集外参世界系回退）、
    fix_scene_graph_arkit40777079.py（RP-01b 支撑 slab 几何检测）
- 上游补丁 P-01（capture.py align keyframe_similarity_fallback）见证据根 `runs/patches/`；对象建模/孪生/断言/测量复用 `s2r2/` 目录脚本。
- 关键读法见 `REPORT.md` 四节与 `~/文档/RSI_S2R2b_Plan_Complete.md`（执行台账）。
