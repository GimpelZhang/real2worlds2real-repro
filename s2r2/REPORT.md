# RSI-S2-R2 结案报告（track_2 Q34：真实采集→物理孪生与保真度基准）

- 计划：`~/文档/RSI_S2R2_Plan_detailed.md` v1.0；验收基准：`~/文档/RSI_Q33_验收基准_v2.md`（sha256 绑定于 LOCK）
- 账套 2927（网关实呼 0 行）；分支 `rsi-s2r2`；证据根 `/mnt/artifacts/simpraxis/rsi_s2r2/`
- LOCK rev2（双签 A APPROVE / B APPROVE_WITH_COMMENTS，verify ok）：engine_head `32a93fd6`，
  rules_sha `391b0eb8…`，lock_sha `f217330a…`；SL-01 用户签收（quote「签收 SL-01（推荐）」，
  quote_sha256 `3c84f004…`，`closeout/scope_lines.json` sha `a7acd5eb…`）

## 一、结论（判词）

| 轴 | 判词 | 依据 |
|---|---|---|
| 点 1（1-A/B/C/D） | **POINT1_NOT_ESTABLISHED** | E1 failed（5 钉死场景仅 2 场景到 support carve 并建孪生，3 场景无 USDZ 交付：hope_scene_0001 采集无可见地面、ARKitScenes 两场景 COLMAP/支撑失败）；E2 failed（闭环 mask IoU 0.888≥0.85 且提升 0.12，但 local_difference 0.0997>0.02、PSNR/SSIM 未保持不退化）；E3 failed（上游完整 cousins 生成链路需已验收 twin_run 未走，仅上游 validator 校验通过）；失败项无生效 scope line 覆盖 |
| 点 8（Appendix D + 测量） | **POINT8_PARTIAL** | E4 全部 6 checks pass：11 指标实现、正负控自检 39/39、孪生实测 11 指标（PyBullet 300 步@240Hz）、Table 2 11 项偏差登记、SL-01 已用户签收（生效 scope line → 最高 PARTIAL）；blind_review_pass 见 `review/blind_review_merged.json` |
| E5 成本 | 报告轴（不进判词） | `closeout/cost_report.json`（5 阶段字段齐备）+ `closeout/recursive_axis.json` |

- 计划 §4 判词规则与 scope line 制度按 LOCK rev2 机判（`closeout/closure_check.json` problems=[]）。
- 判词一经确定不重跑不改阈翻案。

## 二、证据

### 阶段 0（前置探针/仪器/LOCK）
- `prereg/precheck_q34.json` ok=true：三数据集下载/哈希钉死（Fruits 1,733,022B、HOPE-Video 2,970,359,429B、
  ARKitScenes 2 场景 ×7 件）；六视觉权重探针（SAM3 gated token 可达 3.44GB、SAM3D 可达但 24GB 路线不启用、
  MoGe-2 CC BY-NC-SA 4.0（新仓 microsoft/moge-2-vitl-normal）、DA3 CC BY-NC 4.0 6.76GB、LaMa 381MB、3DGRUT 可达但 mesh 路线不启用）；
  A800 40GB、RAM 47GiB（<64GiB 边界 D-03）、磁盘可用 215GiB（硬停 20GiB）。
- 仪器 6 件 + paper 抽取源件入冻结树：`numeric_compare_table.json`（Table 2 66 行外部锚 + Appendix D 公式 + N1–N12 阈值与协议）、
  `acceptance_criteria.json`（E1 11 + E2 3 + E3 3 + E4 6 + E5 2 = 25 checks，判词与 scope line 机判语义）、`blind_review_checklist.json`（12 项）、
  `visual_spec.json`（V1–V6）、`citation_coverage_review.json`（SL-01 唯一缺口候选）、`smoke_criteria.json`。
- LOCK 双通道迭代 rev1（A/B 均 REJECT）→ rev2 修复全部 HIGH/MEDIUM → A APPROVE、B APPROVE_WITH_COMMENTS（8 LOW）。
- 偏差登记 `closeout/deviation_registry.json` D-01..D-17；scope line `closeout/scope_lines.json` SL-01 已签收。

### 阶段 1（三数据集真实场景重建前端）
5 钉死场景（D-08：Fruits 1 + HOPE-Video 2 + ARKitScenes 2）尝试记录在 `runs/stage1/recon_coverage.json`：
- **hope_scene_0000**：capture/calib（fx 612px，0.69px/183帧）/perceive（17 instances）/multiview（DA3 22 views）/graph/poses（154/154 帧，0.64px，19977 点）/support carve 成功；support table_1 box `[[-0.498,0.143,1.0175],[0.572,1.043,1.0575]]`；全交付阻塞于 agent_blender 对象建模（`qa/model_requests.json`：can/box_2 缺 model.py/mechanisms/object_understanding/native Isaac 证据）。
- **fruits_00**：capture/calib（fx 1113px，0.67px/151帧）/perceive/multiview/graph（2 slabs/6 dyn）/poses（188 帧）/support carve 成功；table_1/table_2 盒；全交付同样阻塞于对象建模。
- **hope_scene_0001**：capture/calib/perceive/multiview 成功，autograph 失败——HOPE-Video 桌面近景全部帧无可见地面，floor 掩码与 MoGe 有效区重叠 0，`floor_plane` LinAlgError；上游 draft_floor 需独立可见地面辅助视图（本场景无）。
- **arkit_40753679**：lowres/vga 均 floor 掩码无效；以观察到的辅助地面（view f0234 深色地毯，`qa/draft_floor/round_1`，review pass + activate，parallel 3.19°/residual 2.3mm）重跑 graph 成功（desk_1 support）；poses 失败于 COLMAP 弱配准（57/181 帧、1381 点、无初始对，planes() 空）。
- **arkit_40777079**：vga capture/calib/perceive/multiview/graph 成功（仅 cabinet_1，无 support slab、task {}），未进入 poses。
- 消融位（`runs/stage1/ablations.json`）：wo_agent = 默认固定流水线在 hope_scene_0000 帧 1 上 floor 有效重叠 0/autograph 失败（agent 选帧 17s 后 floor 59424/成功）；wo_adaptive_refinement = support_carve 修正前后支持盒读数（top 高度 1.14→1.0575，Δ0.0825m；footprint Δx 0.0629m/Δy 0.2233m）。

### 阶段 2（物理孪生 + 闭环 + 表亲）
- 孪生（`scripts/track/s2r2/build_physics_twin.py`）：`runs/stage2/hope_scene_0000/twin.{usda,usdz}`（sha256 见 `twin_meta.json`）与 `fruits_00/twin.usdz`。重建体：support 台面盒 + 从 MoGe/masks 世界点鲁棒包围盒得到的真实对象（hope: box_2/can/box；fruits: 6 动态 + 1 static + 2 台面）；机制台 `/World/mechanisms`（D-14）：螺纹瓶盖（revolute+limits±180°+angular drive）、双齿轮（revolute+limits+drive）、抽屉（prismatic 0–0.14m+linear drive）、布料（SimPraxisClothAPI/newton_vbd，9×9 网格 0.22m）、流体（SimPraxisFluidMPMAPI/newton_implicit_mpm，144 粒子 18mm）。
- 干净 Isaac Sim 6.2 打开断言（`twin_assertions.json`，两孪生均 all_pass=true）：8 checks 全过（碰撞 convexHull、三型关节 limits+drive、布料/流体 schema、articulation root）。
- 干净 Isaac Lab 3 物理回放（`physics_replay.json`，dt=1/240，300 步）：`replay_states_finite`、`gravity_settle_bounded`、`joint_track_ok` 全 true；最大关节跟踪误差 2.27e-5（cap 0.5236 rad 目标达 0.523576；gear_0/gear_1 ±45°；drawer 0.08m）。刚体最终速度 ~0（从 MoGe 包围盒初值落到台面）。
- Newton 1.6.1 回放（`physics_replay_newton.json`）：VBD 布料 81 粒子 60 步 finite、位移 0.219m 有界（落至 z≈0.002）；implicit MPM 144 粒子 20 步 finite、位移 0.371m 有界。
- 对比-修正闭环（`loop_rounds.json`，Blender 4.5.15 参考相机渲染 can 候选 vs SAM3 参考掩码）：5 轮，4 轮接受；mask IoU 0.7683→0.8882（≥0.85），local_difference 0.2339→0.0997（>0.02 未达标），PSNR 10.3549→10.3549（12.28 区域/全帧口径见 json），SSIM 0.604→0.603（未保持不退化）→ E2.error 未过。
- 表亲（`cousins.json`，D-15）：2 个表亲结构/材质语义变体经上游 `compare_structure`/`validate_cousin` 通过（功能保持/几何指纹不同/非均匀+拓扑+材质类变化），但 `upstream_generation_mechanism_executed=false`（缺上游 twin_run 链路）。

### 阶段 3（Appendix D 指标与测量）
- 指标实现 + 自检（`runs/stage3/metrics_selfcheck.json`）：11 指标按 Eq. S1–S9 实现；N1 7/7、N2 16/16、N3 8/8、N4 8/8，39 checks 全过；PyBullet 正控 disp 1.5e-5m/rot 0.004°→q1，负控 disp 0.526m/rot 28.6°→q0。
- 孪生实测（`runs/stage3/twin_measurements.json`，hope_scene_0000）：PSNR 10.355 dB、SSIM 0.604、LPIPS 0.793、Depth quality 0.00089、Object F1 0.75、Position quality 9e-5、Visible-surface F-score@1cm 0.0、Stability 1.0、Penetration quality 1.0、Support recall 1.0、Surface occupancy IoU 0.0（11/11 指标有读数；Stability/Penetration 用 PyBullet 300 步@240Hz）。
- Table 2 对照偏差（`closeout/table2_deviations.json`）：11 项逐一登记 measured vs Table 2 Ours 与偏差、局限（外部锚不作判分）。

## 三、边界与偏差

- 偏差：`closeout/deviation_registry.json` D-01..D-17（含 deepseek 替换 D-01、Isaac 6.2 适配 D-02、RAM 47G D-03、
  Table 2 外部锚 D-04、24GB 路线 D-05、许可 D-06、抽样场景 D-07/D-08、MoGe 仓库迁移 D-09、双签前准备 D-10、
  splat venv shim D-11、SKIP_ROBOT_ANCHOR D-12、ARKit vga 资产 D-13、程序化机制台 D-14、表亲契约脚本 D-15、
  指标测量替代 D-16、额外权重准备 D-17）。
- scope line：SL-01（点 8 Table 3 物理校准移 Q35=R2）已用户签收（quote_sha256 绑定），故点 8 最高 PARTIAL。
- 主要限制：仅 2/5 场景进入孪生；孪生为灰模盒体 + 程序化机制台（非 agent_blender 语义模型，无纹理/材质）；
  尺度用 prior（与 HOPE 数据集深度约 2× 偏移，未 post-hoc 对齐）；表亲非上游全链路生成；图表 2 对照仅 1 个 HOPE 场景；
  Fruits 公开仅 1 段 capture（D-08）；HOPE-Video 许可文件缺失（D-06）；ARKitScenes 许可非商业研究。

## 四、复现步骤（关键命令）

```bash
# 环境：upstream 副本 + recon/da3 venv + HF cache shim
R=/mnt/assets/simpraxis/rsi_s2r2/upstream/real2worlds2real/real2sim
# 阶段1（示例 hope_scene_0000）：capture→graph（photo-at 17），再 poses→support（SKIP_ROBOT_ANCHOR=1）
bash pipeline/twin.sh hope_scene_0000 <processed_videos>/hope_scene_0000.mp4 --photo-at 17 --to graph
bash pipeline/twin.sh hope_scene_0000 <processed_videos>/hope_scene_0000.mp4 --photo-at 17 --from poses --to support
# 阶段2
python -m scripts.track.s2r2.build_physics_twin --name hope_scene_0000 --session $R/sessions/hope_scene_0000 \
  --config-dir $R/configs/hope_scene_0000 --out-dir /mnt/artifacts/simpraxis/rsi_s2r2/runs/stage2/hope_scene_0000 \
  --scene-id hope_scene_0000 --dataset HOPE-Video --capture-sha256 6d5403b3...
/mnt/venvs/isaac-arena/bin/python scripts/track/s2r2/isaac_twin_assert.py --usdz .../twin.usdz --out .../twin_assertions.json
/mnt/venvs/isaac-arena/bin/python scripts/track/s2r2/isaac_twin_replay.py --usdz .../twin.usdz --meta .../twin_meta.json --out .../physics_replay.json
/mnt/venvs/isaac-arena/bin/python scripts/track/s2r2/newton_cloth_fluid_replay.py --out .../physics_replay_newton.json
# 阶段3
python -m scripts.track.s2r2.metrics_appendix_d --selfcheck --out runs/stage3/metrics_selfcheck.json
python -m scripts.track.s2r2.measure_twin --name hope_scene_0000 ...
python -m scripts.track.s2r2.closure --out closeout/closure_check.json
```

（详细命令与日志见 `~/文档/RSI_S2R2_Plan_Complete.md` 与本证据根 `runs/`、`closeout/`。）
