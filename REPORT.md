# Real2Worlds2Real 复现总结报告（RSI-S2-R1 / track_2 Q33）

- 计划：`~/文档/RSI_S2R1_Plan_detailed.md` v1.0；执行台账：`~/文档/RSI_S2R1_Plan_Complete.md`
- 固定预注册：`/mnt/artifacts/simpraxis/rsi_s2r1/prereg/S2R1-PREREG-LOCK.json`（rev5 双签）
- 复现代码（新仓，位于 sim-praxis 与 KB 之外）：`/mnt/assets/simpraxis/rsi_s2r1/real2worlds2real-repro`
- 论文：Real2Worlds2Real: Scaling Self-Improving Agentic Real2Sim2Real for Robot Manipulation（arXiv:2611.31098v2）
- 开发模型偏差 D-01：deepseek-v4.1-flash 代替 GPT-6 Astra（用户 2026-12-17 授权）

## 一、解答（Replication verdict & scope）

本战役复现论文 A1-『三、用目前已开源代码可以做什么事情』全链 + A3 三个未开源模块重实现（①点云 ACT `train_act` 后端；②Diffusion Policy/DP3 + DAgger 纠错闭环；③BODex 抓取优化 + cuRobo 规划 / ENPIRE 研究模块），按 proposal 结论 1 排除真机部分。
数值对照以论文表格为外部预注册锚：Table 1(a)(b) 因真机排除不判分；Table 2/3/S1 论文原评测切片、基线与任务数据未随仓库发布，逐项摘录留存但标 external_anchor_not_evaluable（D-04）；E2 判分对象为 LOCK N1–N10（上游契约/可复现数值锚 + A3 替代任务预注册阈值）。最终判词由 `closeout/closure_check.json` 机判给出。

## 二、做了什么（交付物与实测读数）

### A1-1 A1-三-1 资产/数字孪生构建（real2sim_harness + Blender；轻量 mesh 路线） — complete
- checks: `{"asset_outputs_ge_1": true, "rendered_image_ge_1": true, "cousins_generated_ge_2": true, "manifest_ok": true}`
- metrics: `{"assets": 1, "cousins": 2, "rendered_previews": 12, "manifest_files_verified": 24, "main_bounds": [0.147, 0.09, 0.095], "cousin_bounds": [[0.164, 0.1, 0.11], [0.1312, 0.08, 0.085]]}`
- evidence: `/mnt/artifacts/simpraxis/rsi_s2r1/runs/A1-1/result.json`
- boundary: upstream cousins CLI LLM agent stage not executed (no Codex/OpenAI auth); cousins generated via same harness run_blender with parameterized source; reference image self-authored synthetic mug (not upstream previews) — registered D-11

### A1-2 A1-三-2 视频物理参数反推与仿真校准（native Newton/PhysX 试验接口 + 观测比较） — complete
- checks: `{"native_experiment_trial_receipt": true, "observation_compare_complete": true, "median_friction_rel_err_le_0.15": true, "each_trial_score_final_le_0.5_initial": true}`
- metrics: `{"mu_true": 0.35, "mu_hat_per_seed": [0.345, 0.345, 0.345, 0.345, 0.345], "rel_err_per_seed": [0.0142857142857143, 0.0142857142857143, 0.0142857142857143, 0.0142857142857143, 0.0142857142857143], "median_rel_err": 0.0142857142857143, "n_trials_per_seed": [13, 13, 13, 13, 13]}`
- evidence: `/mnt/artifacts/simpraxis/rsi_s2r1/runs/A1-2/result.json`

### A1-3 A1-三-3 5 个 USDZ 场景 + 机器人模型在 Isaac Sim 的物理仿真平台 — complete
- checks: `{"loaded_eq_5": true, "prims_exist_eq_5": true, "physics_step_finite_eq_5": true, "min_per_scene_keyframes_ge_1": true, "total_keyframes_ge_5": true}`
- metrics: `{}`
- evidence: `/mnt/artifacts/simpraxis/rsi_s2r1/runs/A1-3/result.json`

### A1-4 A1-三-4 astra_station 策略开发工作站（工具/密封评测/e2e 链） — complete
- checks: `{"bind_init_tools_ok": true, "expert_dev_success_ge_0.8": true, "tamper_negative_control_rejected": true, "sealed_eval_count_eq_1": true, "second_sealed_eval_rejected": true, "chain_stage_advance_ok": true}`
- metrics: `{"bind_ok": true, "init_ok": true, "tools_ok": true, "tools_listed": ["evaluate", "synthesize_program"], "n_dev": 15, "dev_starts": [51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65], "expert_dev_success": 1.0, "expert_dev_successes": 15, "dev_eval_job": "002_evaluate", "dev_terms": {"success": 15}, "dev_per_start": [{"id": 51, "success": true, "steps": 7, "term": "success"}, {"id": 52, "success": true, "steps": 7, "term": "success"}, {"id": 53, "success": true, "steps": 6, "term": "success"}, {"id": 54, "success": true, "steps": 6, "term": "success"}, {"id": 55, "success": true, "steps": 6, "term": "success"}, {"id": 56, "success": true, "steps": 7, "term": "success"}, {"id": 57, "success": true, "steps": 6, "term": "success"}, {"id": 58, "success": true, "steps": 8, "term": "success"}, {"id": 59, "success": true, "steps": 6, "term": "success"}, {"id": 60, "success": true, "st`
- evidence: `/mnt/artifacts/simpraxis/rsi_s2r1/runs/A1-4/result.json`
- boundary: Upstream repo untouched (read-only); no /home/vipuser/sim-praxis change; no LOCK change; no git commit. The station task/backend and scripted expert are self-authored for A1-4 (N7 requires a hand-authored task). Scripted decision/worker agents use transport=command (no external LLM call; zero paid API). A minimal self-authored delivery record (not a real reconstructed twin) is used to exercise astra_e2e.chain real2sim and station_task stage advances; policy_development/sealed stages of the chain are not claimed. socat is absent on the host; a bundled Python UNIX-socket relay shim stands in for the local relay command only. Tools listed for this state_vector site are evaluate and synthesize_program; record_demos/train_residual/compose/import_real declare cloud_q29 only, train_act lacks site compute entries, and research_session lacks the external ENPIRE instruction file.

### A1-5 A1-三-5 astra-e2e CPU 编排 + Titanic 物理渲染示例 — complete
- checks: `{"astra_e2e_cli_schemas_init_next": true, "titanic_continuous_film_exists": true, "film_picture_identity_ok": true}`
- metrics: `{"frames": 677, "width": 1080, "height": 1350, "fps": "24/1", "audio_streams": 0, "decoded_sequence_sha256": "e326c40c36997f8fc68fdd2f54fd98965a090bd57281807d316e6a69c6c671b9", "film_bytes": 35705799, "e2e_chain_stage": "real2sim (object goal)"}`
- evidence: `/mnt/artifacts/simpraxis/rsi_s2r1/runs/A1-5/result.json`

### A3-1 A3-1 点云 ACT 训练器 train_act 重实现（CVAE+Transformer+点云编码器） — complete
- checks: `{"policy_best_exists": true, "policy_last_exists": true, "checkpoint_metadata_ok": true, "train_summary_ok": true, "runtime_load_ok": true, "runtime_pred_shape_ok": true, "heldout_nMAE_le_0.15": true, "heldout_le_0.5_baseline": true}`
- metrics: `{"heldout_nMAE": 0.06263838236161845, "const_baseline_nMAE": 0.2683639494584318, "n_frames_evaluated": 240, "pred_shape_ok": true, "action_span_sum": 10.134278904646635}`
- evidence: `/mnt/artifacts/simpraxis/rsi_s2r1/runs/A3-1/result.json`

### A3-2 A3-2 Diffusion Policy / DP3 + 失败驱动 DAgger 闭环重实现 — complete
- checks: `{"dp_seen_success_ge_0.70": true, "dp3_seen_success_ge_0.70": true, "dagger_delta_ge_0.10": true, "scaling_delta_ge_0.05": true, "all_mechanism_checks": true}`
- metrics: `{"dp_seen_success": 0.95, "dp3_seen_success": 0.94, "bc_seen_success": 0.95, "bc_perturbed_success": 0.0, "dagger_perturbed_success": 0.37, "dagger_seen_success": 0.87, "dagger_delta": 0.37, "scaling_small_success": 0.75, "scaling_large_success": 0.95, "scaling_delta": 0.19999999999999996, "n_eval": 100, "seeds": {"eval": "0..99", "train_large": "1000..1199", "train_small": "1000..1049", "dagger_collect": {"round1": "5000..5099", "round2": "5100..5199"}, "model_init_seed": 20261217}, "train_wallclock_s": 144.21, "train_wallclocks_s": {"dp_bc_200": 20.655, "dp3_200": 20.917, "scaling_small_50": 4.435, "dagger_round1": 36.834, "dagger_round2": 61.373}, "experiment_wallclock_s": 169.45, "epochs": 100, "dagger_epochs": 80, "dagger_rounds": [{"round": 0, "n_collect_episodes": 100, "n_failed_episodes": 100, "n_success_episodes": 0, "n_correction_trajs": 200, "n_correction_success": 143, "datas`
- evidence: `/mnt/artifacts/simpraxis/rsi_s2r1/runs/A3-2/result.json`

### A3-3 A3-3 BODex 抓取优化 + cuRobo 规划 / ENPIRE 研究模块 — complete
- checks: `{"bodex_feasible_grasps_ge_1": true, "curobo_plan_success_ge_4": true, "curobo_max_goal_err_le_0.05": true, "enpire_instruction_present": true, "research_session_preflight_ok": true, "station_tool_listed": true}`
- metrics: `{"bodex_feasible_grasps": 6, "bodex_num_seeds": 16, "bodex_runtime_s": 62.551554679870605, "bodex_best_seed_index": 11, "bodex_best_grasp_error": 6.382986745575483e-08, "bodex_best_dist_error": 0.0035521802492439747, "bodex_best_noncontact_min_clearance_m": 0.0007101939991116524, "bodex_best_self_min_clearance_m": 0.0003636647015810013, "bodex_best_penetration_ok": true, "bodex_best_self_collision_ok": true, "bodex_best_contacts_m": [7.37612135708332e-05, -0.0004248986952006817, 0.001869272906333208, 0.0035521802492439747, -0.0001255301758646965], "bodex_feasible_seed_indices": [0, 6, 10, 11, 12, 13], "bodex_object": {"name": "constructed_sphere_sample", "type": "sphere", "radius": 0.04, "center": [0.0, 0.0, 0.0], "note": "constructed hand+object sample per protocol (DGN_2k assets not bundled upstream)"}, "curobo_successes": 4, "curobo_goal_errors": [{"goal_seed": 0, "success": true, "go`
- evidence: `/mnt/artifacts/simpraxis/rsi_s2r1/runs/A3-3/result.json`

### 关键数值锚（E2 摘要）

- N1/N2 Titanic continuous film：677 帧 / 1080x1350 / 24fps / 无音轨；decoded SHA-256 `e326c40c…671b9` 逐字匹配。
- N3/N4 Isaac Sim 6.2：PhysX smoke 过（z≈0.05, joint≈0.35）；5/5 USDZ 加载、prim 存在、物理步 finite、每场景自有渲染非空白。
- N5 world build：harness task init + Blender run_blender 可编辑 mug（2 mesh/640 verts/516 polys）+ 2 个参数化 cousin 变体 + manifest 24 件 sha 校验。
- N6 物理校准：Newton XPBD 合成滑移 5 种子 μ_hat=0.345（μ*=0.35，误差 1.43%），score 门槛逐试次过。
- N7 策略站：见 A1-4 result.json。
- N8 点云 ACT：heldout nMAE 0.06264 vs 常均值基线 0.26836（200 epochs）。
- N9 DP/DP3+DAgger：见 A3-2 result.json。
- N10 BODex/cuRobo/ENPIRE：见 A3-3 result.json。

## 三、如何支撑（机制忠实、盲评与证据链）

- LOCK 双通道评审（A/B 独立两轮迭代，最终 A APPROVE / B APPROVE_WITH_COMMENTS）绑定 engine_head 9501fd64；论文 151 行表格逐项摘录经双通道核对一致。
- E3 机制忠实盲评：盲评包仅含代码+命令原文+sha256，不含读数；12 项清单双通道独立评分，E3 结果见 `review/blind_review_merged.json`。
- 偏差登记 append-only：见下表与 `closeout/deviation_registry.json`。
- 影像留证：`/mnt/artifacts/simpraxis/rsi_s2r1/visuals/`（A1-1 mug/表亲预览、A1-2 拟合曲线、A1-3 五场景关键帧、A1-5 Titanic 蒙太奇、A1-4/A3-* 曲线/可视化）。
- 递归性副轴（不进判决）：`closeout/recursive_axis.json` 登记各 item 墙钟开销曲线与 playbook 清单（10+ 条）。

### 偏差登记表

| ID | 描述 | 依据 | 影响 |
|---|---|---|---|
| D-01 | 开发/LLM 辅助阶段以 deepseek-v4.1-flash 代替论文 GPT-6 Astra（用户 2026-12-17 显式授权） | track_2_sample Q33 逐字授权；计划 §0.1 | agentic 迭代/token 与论文不同；非 LLM 数值锚不变 |
| D-02 | 执行环境 Isaac Sim 6.2.0 / Isaac Lab 3 (isaaclab 28.0.0) / Newton 1.6.1 / Warp 1.17.0（非 5.1/Lab2.3/Newton1.7） | precheck_s2r1.json versions; real2sim/docs/ENVIRONMENTS.md 6.2 profile; isaac_physx_probe.log | 使用上游 6.2 profile 与 Lab3 导入序锁内适配 |
| D-03 | 真机部分排除（proposal 结论 1） | 计划 §0.1/§1.2；Table 1(a)(b) 不判分 | 仅仿真/离线训练评测 |
| D-04 | Table 2/3/S1 论文原评测切片、基线与任务数据未公开；逐项摘录为外部锚不判分 | instruments/hf_datasets_probe.json; numeric_compare_table scope_reason | E2 改判 N1-N10（上游契约+替代任务协议） |
| D-05 | /mnt 清理三批（含 archives 先提取文档/判件 68,905,918 B 后删数据 tar）；权重副本逐文件 sha256 provenance（1278 HF repo/rev+103 cache metadata+15 GCS+2 零字节标记） | prereg/prune_manifest*.json; closeout/cleanup_batch*_log.json; instruments/gcs_openpi_probe.json | 无本地训练/来源不明权重丢失；恢复配方在 manifest/D-05 |
| D-06 | A1-1 轻量路线（Agent-Blender + mesh 背景）；SAM3D/SAM3/DA3/VGGT/3DGRUT 重型视觉栈未配置 | precheck a2_blockers; hf_models_probe gated=manual | Table 2 外部锚不判分；A1-1 用 Blender 可编辑资产生成 |
| D-07 | A1-2 以 native Newton 合成滑移试验替代论文 Table 3 七任务视频校准 | runs/A1-2/result.json; EV-RealPhys/IRIS 检索无 | N6 只判管线数值验收，不冒充 Table 3 |
| D-08 | A3-2 以自建轻量 2D/3D 操作任务替代论文 Stack Cups/Fold Cloth 原任务 | runs/A3-2/result.json | N9 判机制方向与保守阈值 |
| D-09 | A3-1 以自建 cloud_q29 合成示范替代论文 60 条真机示范 | runs/A3-1/result.json | N8 判契约与可学性，不冒充论文真机 ACT 精度 |
| D-10 | A3-3 使用开源仓库样例/手描述与合成目标位姿，不涉真机手标定与部署 | runs/A3-3/result.json | 仅离线抓取/规划/接口验证 |
| D-11 | A1-1 参考图为自造合成红杯图（非上游 previews），cousins 由同 harness run_blender 参数化源生成（上游 cousins LLM agent 阶段未跑：无 Codex/OpenAI 授权） | runs/A1-1/reference_mug.png; runs/A1-1/asset_manifest.json boundary | 验证 harness+Blender+多 variant 产物；不涉及论文数值锚 |
| D-12 | A1-4 策略站为自建 numpy state_vector 2D 推物任务/后端/脚本特权专家（transport=command 无付费 LLM）；e2e 链 advance 用最小自造 astra_twin_delivery_v1 推进 real2sim 与 station_task 两阶段（非真实重建 twin）；主机无 socat 用 Python UNIX socket relay shim；该站点工具表仅 evaluate/synthesize_program（其余需 cloud_q29/compute/ENPIRE 前置） | runs/A1-4/result.json boundary; logs/01..15 | N7 证明 station 系统与防篡改/密封流程真实运行；policy_development/sealed 链阶段未主张 |
| D-13 | A3-2 扰动分布为固定函数改变 agent 起始方位（100..178°）以制造 BC 分布漂移；scaling large=200 demos 与 DP-BC 共享 checkpoint/协议 | runs/A3-2/result.json protocol/notes | N9 判机制方向（DP/DP3/DAgger/scaling），非论文原任务绝对分数 |
| D-14 | A3-3 BODex 腿：上游 BODex cuRobo fork CUDA 扩展未编译（torch 2.2.2/CUDA12.1 vs 本机 isaac-arena torch2.11+cu130），按 BODex hand URDF/球体资产+fc.yml+QPEnergy 约束实现忠实轻量双层优化器；DGN_2k 物体资产未随仓库发布，用构造球体样本；cuRobo 用已装 v2 MotionPlanner 真规划（A800）；ENPIRE 仅契约 preflight 不触发真机 | runs/A3-3/result.json boundaries; bodex_curobo/bodex_bilevel.py; enpire_preflight.json | N10 判 BODex 可行性/cuRobo 无碰撞轨迹/ENPIRE 契约，不涉及真机与论文 Table 1 真机分数 |

## 四、边界（局限与未做）

- 真机部署/真机示范/Table 1 真机成功率：排除（proposal 结论 1，D-03）。
- 论文 Table 2 世界质量评测（Fruits/HOPE-Video/ARKitScenes + ACDC/SimFoundry/PolaRiS 基线）与 Table 3 七个真实视频物理参数任务、Table S1 Stack Cups/Fold Cloth 原任务：评测切片/基线/任务代码未公开（D-04）；SAM3D/SAM3/DA3/VGGT/3DGRUT 重型视觉栈未配置（D-06）。
- A1-1 上游 cousins LLM agent 阶段未跑（无 Codex/OpenAI 后端；用同 harness 参数化 run_blender 生成 2 变体，D-11）；参考图自造合成（D-11）。
- A1-2/A3-1/A3-2/A3-3 使用合成或自建轻量替代任务（D-07/D-08/D-09/D-10），只判机制与管线，不冒充论文数值。
- 运行环境为 Isaac Sim 6.2 / Isaac Lab 3 / Newton 1.6.1 / Warp 1.17.0（D-02），非论文/上游默认 5.1/Lab 2.3/Newton 1.7.0。
- 模型开发面使用 deepseek-v4.1-flash（D-01），agentic 迭代次数/token 与论文不可直接比较；非 LLM 数值锚不受影响。

## 五、复现可迁移 Playbook 与可执行自检

- Playbook 见 KB 新增文档 `knowledge/real2worlds2real_repro_playbook.md`（经 kb_pins 登记与用户签收）及 `closeout/kb_playbook_draft.md`。
- 可执行自检：`python repro/playbook_selfcheck.py` → `closeout/kb_playbook_selfcheck.json`。

