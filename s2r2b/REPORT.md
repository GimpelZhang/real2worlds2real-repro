# RSI-S2-R2b 结案报告（Q34b 改进战役：失败驱动迭代直到达标）

- 计划：`~/文档/RSI_S2R2b_Plan_detailed.md` v1.0；验收基准：`~/文档/RSI_Q33_验收基准_v2.md`（sha256 绑定于 LOCK rev4）
- 账套 2928（网关实呼 0 行）；分支 `rsi-s2r2b`；证据根 `/mnt/artifacts/simpraxis/rsi_s2r2b/`
- LOCK rev4（A/B/design 三签；lock_sha `7229c9b5…`，rules_sha `c58b7f47…`，engine_head `7929db6f`；
  verify_lock ok=true）；Q34 判词保留只读不翻案。

## 一、结论（判词）

| 轴 | 判词 | 依据 |
|---|---|---|
| 点 1（1-A/B/C/D） | **POINT1_NOT_ESTABLISHED** | E1 全过（5/5 场景孪生+碰撞/三型关节/布料/流体+Isaac 断言/回放）；E2 全过（闭环 v3：IoU 0.9642 ≥0.85、local 0.0069 ≤0.02、ΔIoU +0.188、PSNR 12.2867≥12.2856、SSIM 0.6441≥0.6439、accepted 8 轮）；**E3 未过**（上游 cousins 机制未执行，FC-05 阻塞于 deliver 资产缺失），无生效 scope line 覆盖 1-C → NOT_ESTABLISHED |
| 点 8（Appendix D + 测量） | **POINT8_PARTIAL** | E4 全过（11 指标+39 自检+孪生实测+Table 2 11 项偏差）；SL-01（Table 3 移 Q35）用户 Q34 签收沿用（生效 scope line → 最高 PARTIAL）；blind_review_pass 见 `review/blind_review_merged.json` |
| **Q34B 总判词** | **Q34B_PLATEAU** | 改进轮 round 1–4：e1_e4 20→21→22→22→22，失败类实例 7→5→3→3→3；round3 与 round4 连续两轮无改善（机算 plateau=true, min_improvement_rounds=3），按 LOCK 停止条件提前收；blind_review_pass=true |
| E5 成本 | 报告轴 | `closeout/cost_report.json` + `closeout/recursive_axis.json`（照报，不进判词） |

- 改进曲线（`runs/improvement_curve.json`，round0 = Q34 闭包 22/25；Q34b seed 根因 E5 报告轴未产出而 e1_e4 为 20/23）：
  - r0: e1_e4 20/23；failed checks=E1.recon_scenes_covered,E2.error_decreases_to_threshold,E3.upstream_cousins_mechanism_executed；FC 实例 7（FC-01:2,FC-02:1,FC-03:2,FC-04:1,FC-05:1）
  - r1 (FC-04+FC-01): e1_e4 21/23（+E2 闭环全过；-1 FC-04）；FC 实例 5
  - r2 (FC-02+FC-01): e1_e4 22/23（+E1.recon_scenes_covered 5/5）；FC 实例 3（FC-01/02/04 归零）
  - r3 (FC-03): 22/23（agent_blender 契约轮 local 0.109/0.098 未过阈值；template 后备拟合过但 deliver 阻塞于 polyhaven/SAM3D 缺失）
  - r4 (FC-05): 22/23（上游 cousins 变体因缺 can mesh_cam.glb 失败；harness 无已验收 twin_run）→ plateau 停
- 判词规则与机判：`closeout/closure_check.json`（problems=[]）；判词确定后不翻案。

## 二、证据

### 阶段 0（失败分析/修复提案/迭代协议/LOCK）
- `instruments/failure_analysis.json`（FC-01..05 根因取证自 Q34 结案材料）、`repair_proposals.json`（RP-01a/01b/02/03/04/05 + locked_measurement_protocol + FC03_CONTRACT）、`iteration_protocol.json`（max_rounds 5、min_improvement_rounds 3、plateau 定义、停止条件、evidence_tree_rule、check_to_criterion、cold_run_baseline）。
- LOCK rev1→rev4 双通道评审 A/B + design 终签（`review/lock_review_{A,B,design}.json`；rev1-3 归档 `prereg/superseded/`）；precheck ok=true（RAM 47G<64G 边界 warning）。

### 阶段 1（改进轮，工作副本 `/mnt/assets/simpraxis/rsi_s2r2b/upstream/real2worlds2real`）
- **Round1**：RP-04 闭环 v3（`scripts/track/s2r2b/loop_optimize.py`）— 候选掩码限定去畸变有效像素（upstream `undistorted_valid`；ref&~valid=0；未裁剪时恒有 ~280px 顶边块 share≈0.0325）；模型参数含朝向 axis；解析圆柱投影 Nelder-Mead 提案→fraction 序列 EEVEE 渲染对比接受/拒绝→局部抛光→material_rgb 联合搜索。`runs/stage2/hope_scene_0000/loop_rounds.json`（9 轮，final r5 IoU 0.9642/local 0.0069；r6-8 颜色 PSNR 12.2867/SSIM 0.6441）。RP-01a hope_scene_0001：数据集外参重力 up∩MoGe 桌面法向 1.67° + 桌高先验 0.75m → world_frame；autograph/poses 138/138/support_carve/twin/Isaac 断言+回放全过（`runs/stage1/hope_scene_0001/world_frame_derivation.json`）。
- **Round2**：ARKit dense COLMAP（132/424、77/186）+ 上游补丁 P-01（`runs/patches/registry.json`+patch 文件；align 尺度/层回退 keyframe_similarity_fallback）+ 40777079 reviewed scene_graph support_top cabinet_top_1 + support_masks.json prompts → support_carve/twin/Isaac 断言/回放两景全过。`runs/stage2/{arkit_40753679,arkit_40777079}/`。
- **Round3**：FC-03：agent_blender 契约真实补齐（`configs/<scene>/agent/objects/<obj>/model.py`+modeling_plan/mechanisms/physics_priors/object_understanding；validator 过；48 帧观测；200/80 evals：can IoU 0.8759/local 0.1091，pear IoU 0.8861/local 0.0978 → local≤0.02 未过）→ 显式 template 后备（cylinder kit; IoU 0.839/0.850），deliver 阻塞于缺失离线资产（polyhaven 纹理、SAM3D 网格）→ `runs/round_03/fc03_result.json`、`runs/stage1/{hope_scene_0000,fruits_00}/agent_contract.json`（resolved=false）。
- **Round4**：FC-05 上游 cousins（variants 缺 can mesh_cam.glb 失败；real2sim_harness 无已验收 twin_run）→ `runs/round_04/cousins_attempt.json`。
- recon_coverage 5/5 场景建成孪生（`runs/stage1/recon_coverage.json`）；inherited_from_q34.json v2 记录继承/修改。

### 阶段 2（终测/盲评/封板）
- 终测 25 checks（`closeout/closure_check.json` problems=[]）：24/25 通过；唯一失败 E3.upstream_cousins_mechanism_executed；E1 all_pass / E2 all_pass / E3 failed / E4 all_pass / E5 all_pass → point1 NOT_ESTABLISHED、point8 PARTIAL、q34b Q34B_PLATEAU（blind_review_pass=true）。
- 新盲评包 `review/blind_packet/`（中性路径，35 证据/代码件 + 42 日志 sha）；两通道独立盲评 12 项 → `review/blind_review_{A,B}.json` + `blind_review_merged.json`；原始 A 11/12、B 10/12；PS-3 分歧经 design 裁决判 0（齿轮无啮合/耦合约束，仅反向 drive 目标）→ 合并 A 10/12、B 10/12（均 0.833≥0.8，无未决 HIGH，e_pass=true；两项 0=PS-3 与 CO-1）。
- `closeout/stop_record.json`（plateau round4，绑定 improvement_curve sha）；`closeout/cost_report.json`、`recursive_axis.json`、`deviation_registry.json`（Q34B-D-01..10）、`scope_lines.json`（SL-01 逐字沿用 Q34 签收，inherited_from_sha256 a7acd5eb…）、`table2_deviations.json`（继承）。
- 三签 `closeout/signs.json` 绑终树 + closure sha；冷跑 `cold_run_current.log` 对基线 `cold_run_baseline.log`（Q34 6 既有红）→ `cold_run_compare.json zero_new_red`；环境 `env_check.json`（容器 0 / 显存≤200MiB / 账 2928 0 行 / 零推送）。
- 复现代码入 `real2worlds2real-repro` 仓 `s2r2b/`（与 Q34 `s2r2` 同仓；本地 commit，push 人工 STOP 门）。

## 三、边界与偏差

- 偏差 `closeout/deviation_registry.json` Q34B-D-01..10（复用 Q34 只读资产、P-01 补丁、数据集传感器信息使用、support_masks prompts、RP-04 实现说明 valid clip+axis、FC-03 契约失败→template 降级、round3 降级配置、几何质量 limitations、FC-05 尝试、继承 Q34 D-01..17）。
- 几何质量（design 2026-12-18 裁决：limitations，无需 scope line）：arkit_40753679 desk carve top_z=-0.002m；arkit_40777079 coverage 0% good、support 0.2×0.2m、100% 帧<5；影响点 8 保真度读数如实反映。
- FC-03 真阻塞：模型族（单圆柱/锥）多视角 local_difference 0.10–0.11 无法达 0.02；template 后备拟合过但 deliver 需 polyhaven 纹理与 SAM3D 网格（本副本/离线缺失）。
- FC-05 阻塞：上游 cousins 机制依赖已验收 deliver/twin_run 与资产库；本轮无法执行。
- 继承 Q34 边界：仅 1 个 HOPE 场景实测 Appendix D 11 指标（Table 2 外部锚）；SL-01（Table 3 物理校准→Q35=R2）；Fruits 1 段 capture（D-08）。

## 四、复现步骤（关键命令）

```bash
# 环境
source scripts/00_env.sh                      # 引擎环境
cd /mnt/assets/simpraxis/rsi_s2r2b/upstream/real2worlds2real/real2sim
source /mnt/assets/simpraxis/rsi_s2r2b/pipeline_env.sh
# round1: RP-01a + RP-04
envs/recon/bin/python -m scripts.track.s2r2b.fix_world_frame_hope0001 --session sessions/hope_scene_0001 \
  --dataset-scene-dir /mnt/assets/simpraxis/rsi_s2r2/datasets/hope_video/extracted/HOPE-Video/hope_video/scene_0001 --apply \
  --out-derivation /mnt/artifacts/simpraxis/rsi_s2r2b/runs/stage1/hope_scene_0001/world_frame_derivation.json
envs/recon/bin/python -m scripts.track.s2r2b.loop_optimize --session sessions/hope_scene_0000 \
  --twin-meta /mnt/artifacts/simpraxis/rsi_s2r2b/runs/stage2/hope_scene_0000/twin_meta.json \
  --out-dir /mnt/artifacts/simpraxis/rsi_s2r2b/runs/stage2/hope_scene_0000 \
  --camera-json configs/hope_scene_0000/camera.json
# round2: ARKit dense COLMAP + P-01 + support_masks
bash pipeline/run_session.sh arkit_40753679 --auto --robots vega_1p_sharpa_arm --from poses --to support
bash pipeline/run_session.sh arkit_40777079 --auto --robots vega_1p_sharpa_arm --from poses --to support
# 孪生 + Isaac 断言/回放（Q34 脚本复用）
python -m scripts.track.s2r2.build_physics_twin --name <scene> ... ; /mnt/venvs/isaac-arena/bin/python scripts/track/s2r2/isaac_twin_assert.py ...
# 每轮评估与终判（引擎仓）
python -m scripts.track.s2r2b.eval_round --round N --record --changes "..."
python -m scripts.track.s2r2b.closure
```

（详细日志与 sha 见本证据根 `runs/`、`closeout/`、`review/` 与 `~/文档/RSI_S2R2b_Plan_Complete.md`。）
