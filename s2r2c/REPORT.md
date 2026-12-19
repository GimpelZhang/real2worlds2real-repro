# RSI-S2-R2c 结案报告（Q34c 平台期诊断+改进战役）

- 计划：`~/文档/RSI_S2R2c_Plan_detailed.md` v1.0；验收基准：`~/文档/RSI_Q33_验收基准_v2.md`（sha 绑定 LOCK rev2）
- 账套 2929（网关实呼 0 行）；分支 `rsi-s2r2c`（自 main `86249b9`）；证据根 `/mnt/artifacts/simpraxis/rsi_s2r2c/`
- LOCK rev2（A/B/design 三签 APPROVE；lock_sha `a4f65f15…`，rules_sha `6c50c4c7…`，engine_head `ece4cec4`；
  verify_lock ok=true）；Q34/Q34b 判词只读不翻案。

## 一、结论（判词）

| 轴 | 判词 | 依据 |
|---|---|---|
| 诊断（E1） | **repairable** | 平台期根因：剩余失败（FC-03 观测掩码污染/边界偏差受限假设 + FC-05 上游 variants 契约缺件）属接口/契约+资产预置+观测策略可修，非机制根本不支持；平台期是「修复无效」（r3/r4 浅层尝试）而非提案穷尽；改进循环瓶颈=失败分析不够深/修复实现不完整/测试反馈较粗 |
| 点 1（1-A/B/C/D） | **POINT1_ESTABLISHED** | E1 11/11（5 场景孪生+碰撞/三型关节/布料/流体+Isaac 断言/回放）、E2 3/3（闭环 v3 全过）、**E3 3/3（上游 `scene.cousins.variants` 实跑 + 2 表亲结构/新颖性验证 + 功能结构保持）**；blind pass |
| 点 8（Appendix D + 测量） | **POINT8_PARTIAL** | E4 6/6（11 指标+39 自检+孪生实测+Table 2 11 项偏差）；SL-01（Table 3 移 Q35=R2）用户 Q34 签收逐字沿用（生效 scope line → 最高 PARTIAL） |
| **Q34C 总判词** | **Q34C_ESTABLISHED（在 SL-01 范围内）** | 点1 ESTABLISHED + E4 全过 + SL-01 生效 + blind pass（A/B 12/12）+ stop_record.stop_reason='met'；限定语机判 qualifier_present=true |
| E5 成本 | 报告轴 | `closeout/cost_report.json` + `closeout/recursive_axis.json`（照报，不进判词；gateway 0 实呼） |

- 改进曲线（`runs/improvement_curve.json`；round0 = Q34b 闭包 24/25）：
  - r0: 24/25；e1_e4 22/23；failed=[E3.upstream_cousins_mechanism_executed]；FC 实例 3（FC-03:2, FC-05:1）
  - **r1 (FC-05): 25/25；e1_e4 23/23；failed 0；FC 实例 2（FC-03:2, FC-05:0）**；newly_passed=[E3.upstream_cousins_mechanism_executed]；**达标（met）即停**（design 裁决不开 round2；FC-03 非判词门槛，记已知限制）
- 判词规则与机判：`closeout/closure_check.json`（problems=[]、gaps=[]）；判词确定后不翻案。

## 二、阶段 0：诊断结论与改进路径

- 证据（`diagnosis/`，17 件 sha 入 instruments/diagnosis_report.json）：
  - FC-03：48 帧观测缓存复算 median local 0.1061（Q34b fit 自报 0.1091），仅约 10/48 帧 local≤0.03；逐帧
    6-DOF+尺度自由拟合（8 代表帧：6 坏帧+2 好帧）把坏帧 0.140–0.188 降到 0.016–0.048（IoU 0.91–0.93）；
    单帧平移/缩放/倾角释放无效（12 坏帧 trans3 0.085–0.145、trans3+scale 0.076–0.125）。→ 残差与观测掩码
    污染/边界偏差及可能相机位姿误差一致的受限假设；上游提供 observation_domain / observation_exclusions /
    exclude_prompts / mask_component / object_label_union / part_label_review 合法策略，Q34b r3 未用。
  - FC-05：白名单确定性入口 `scene.cousins.variants` 输入契约静态盘点（`fc05_contract_probe.json`）：
    mesh_cam.glb（can+box_2）、albedo.png、scene/twin.json、Poly Haven index（hdris/models/meta rest_offset_m）
    或 YCB、themes；SAM3D 权重 HF gated(manual, resolve 401) 为边界（agent/template 路线绕开）；template 拟合
    网格→mesh_cam 变换静态探针往返误差 6.67e-16（`mesh_cam_glue_probe.json`）。
- 改进路径决策（入 LOCK）：可修 → 开改进轮；停止=达标或预算耗尽（平台期仅记录不停）；round1=FC-05/E3、
  round2=FC-03（round1 达标后按 design 裁决不开 round2）。
- LOCK rev1 双通道 REJECT（A 1 HIGH+6 MED+6 LOW；B 6 MED+4 LOW）→ rev2 全修（E3 收紧：shlex 精确 `-m`
  模块+validator tool/path/sha/ok+json ok+compare_structure+validate_cousin+逐表亲 compare/validate ok；
  plateau 白名单矛盾清除；closure 曲线逐轮重算/stop 绑定/PARTIAL 修复/instrument_status 机判/
  INSTRUMENT_DEFECT/INVALID_CONTAMINATED；冻结件 sha fail-closed；盲评 raw+merged 逐项重算；scope line 仅
  用户冻结 SL-01 生效；precheck 实测网络探针；cost/recursive Q34c schema+campaign；sign_history）→
  A/B 复评 APPROVE、design 终签；rev1 归档 prereg/superseded/rev1 与 review/superseded/rev1。

## 三、阶段 1：Round 1（FC-05 / E3）——达标

- 官方资产预置（Q34C-D-03/D-11）：Poly Haven 27 models / 55 textures / 15 HDRIs（`assets.polyhaven`+`assets.styles`）+
  YCB 官方 6 模型；Isaac 6.2 `tools/run_isaac.sh`：`apps/gltf_to_usd.py` 27/27 usd+meta（113.95s）、
  `apps/library_drop_test.py` 27/27 rest on visuals（`rest_offset_m`，67.9s）。
- 上游补丁 **P-C01**（`runs/patches/patch-C01-materials-wall-fallback.patch` sha `729a181f…`）：无结构墙被观测
  （四墙 observed_fraction=0）时以 `painted_plaster_wall` 纹理均值为先验回退（日志留痕）；`materials --auto-surfaces`
  写 `scene/twin.json`（room_overrides 6）。
- 修复 glue（Q34C-D-06）：box_2 上游 template fit（session kit `agent/kits/s2r2c_box.py` + object_understanding
  box_2 声明 + scene_graph 初始 fix(placement)；**IoU median 0.897 / 43 帧**，length 0.1937/depth 0.094/height 0.0254，
  xy[0.2122,0.3945]，yaw -24°）；`object_refine` 写 objects/task/box_2/mesh.glb；`repair_mesh_cam.py` 转
  can/box_2 `objects/<obj>/mesh_cam.glb`（roundtrip 6.66e-16）；`object_texture` 烘焙 can albedo（sha `4997837f…`）。
- 上游机制实跑：`envs/recon/bin/python -m calibrated_scene_reconstruction.scene.cousins.variants
  sessions/hope_scene_0000 --n 2 --seed 1000` rc=0 → cousin_00（farmhouse，can，ycb 014_lemon prop）与
  cousin_01（industrial，can_aug 非均匀形变+改色）；`cousins_evidence.py` 调上游 compare_structure/validate_cousin
  （4 份验证输出）写 `runs/stage2/hope_scene_0000/cousins.json`（指纹互异、all_pass=true、upstream_mechanism
  command/log sha/generated files/validator outputs 齐备）。

## 四、阶段 2：终测、盲评与封板

- 终测 closure：`closeout/closure_check.json`（sha `5348910687b76b70bac15206a9419d6f886ac5f6de491a101a4f8e370b39053b`）：25/25 checks，problems=[]、gaps=[]；
  verdicts POINT1_ESTABLISHED / POINT8_PARTIAL / Q34C_ESTABLISHED（在 SL-01 范围内）。
- 新盲评：`review/blind_packet/`（47 files + 20 logs 中性包）；两通道（s2r2c-blind-A/B）**12/12、12/12**，
  无分歧，pass_rates 1.0/1.0，e_pass=true（保留观察：PS-3 无显式齿比、PS-5 回放未反读 USD、CO-1 结构契约
  口径未做动态任务重仿真、MT-2 仅单孪生实测）。
- 冷跑：`closeout/cold_run_current.log` 对 `closeout/cold_run_compare.json`（基线 Q34b 终树 `86249b9`：6 failed
  ids）；冷跑（watch_run coldrun_final）6 failed / 5628 passed / 17 skipped / 102 deselected（24:28）；6 失败 id 与 Q34b 基线逐一相同（new_failures=[]、zero_new_red=true）；新增 milestoneS2R2c 14 项全过。
- 环境：`closeout/env_check.json`（HEAD 138c717（branch rsi-s2r2c，clean）；origin/main 86249b9 未动（零推送）；containers 0；gpu 36MiB；账 2929 0 行；stray 0；/mnt 188GiB 可用）。
- 三签：`closeout/signs.json`（executor praxis_14 / reviewer s2r2c-blind-A / verifier design，绑终树 + closure sha）。

## 五、边界与偏差

- `closeout/deviation_registry.json` Q34C-D-01..17（资产下载、P-C01、box_2 kit/fit、mesh_cam/albedo glue、
  variants 实跑、FC-03 已知限制、cost/recursive 替换）；继承 Q34/Q34b 相关偏差与 SL-01。
- 已知限制：FC-03 agent_blender 路线未达成（resolved=false；2 实例记入失败类计数；template 路线产出合格）；
  LOCK rev2 评审 LOW 尾债（A2-01/02 validator 非 JSON 静默放过与可执行程序未绑定、A2-03 曲线 plateau 比对、
  B-12 防御校验略宽、B-13 q2 措辞）与盲评保留观察（PS-3/PS-5/CO-1/MT-2）；SAM3D 权重 gated 不可得边界。
- 递归性副轴：`closeout/recursive_axis.json`（cost_curve + improvement_curve_summary + diagnosis_conclusion +
  5 条 playbook_increment；KB 未写——新增 md 须用户签收）。

## 六、复现步骤（关键命令）

```bash
# 环境
source /mnt/assets/simpraxis/rsi_s2r2c/pipeline_env.sh
cd /mnt/assets/simpraxis/rsi_s2r2c/upstream/real2worlds2real/real2sim
# 资产（官方公开）
envs/recon/bin/python -m calibrated_scene_reconstruction.assets.polyhaven
envs/recon/bin/python -m calibrated_scene_reconstruction.assets.styles
# YCB 6 模型下载解压到 assets_lib/ycb/models；Isaac 6.2：
tools/run_isaac.sh apps/gltf_to_usd.py && tools/run_isaac.sh apps/library_drop_test.py
# materials（已含 P-C01 补丁）
envs/recon/bin/python -m calibrated_scene_reconstruction.scene.background.materials sessions/hope_scene_0000 --auto-surfaces
# box_2 template fit + carve；can/box_2 mesh_cam glue；can albedo
envs/recon/bin/python -m calibrated_scene_reconstruction.scene.objects.object_fit sessions/hope_scene_0000 --from-config --apply --object-route template --only box_2
envs/recon/bin/python -m calibrated_scene_reconstruction.scene.objects.object_refine sessions/hope_scene_0000 run box_2 --apply
envs/recon/bin/python -m calibrated_scene_reconstruction.scene.objects.object_texture sessions/hope_scene_0000 --objects can
python -m scripts.track.s2r2c.repair_mesh_cam --session sessions/hope_scene_0000 --object can \
  --mesh-glb sessions/hope_scene_0000/objects/task/can/mesh.glb \
  --object-fit-json sessions/hope_scene_0000/splat/object_fit.json --pose-key can \
  --out sessions/hope_scene_0000/objects/can/mesh_cam.glb
# 上游 cousins 实跑 + 证据
envs/recon/bin/python -m calibrated_scene_reconstruction.scene.cousins.variants sessions/hope_scene_0000 --n 2 --seed 1000
python -m scripts.track.s2r2c.cousins_evidence --session ... --command ... --log ... --out runs/stage2/hope_scene_0000/cousins.json
# 评估 / closure（引擎仓）
/mnt/venvs/simpraxis/bin/python -m scripts.track.s2r2c.eval_round --round 1 --record --changes "..."
/mnt/venvs/simpraxis/bin/python -m scripts.track.s2r2c.closure
```

（详细日志/哈希见本证据根 `runs/`、`closeout/`、`review/`、`diagnosis/` 与 `~/文档/RSI_S2R2c_Plan_Complete.md`。）
