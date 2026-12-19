# Q34c deviations (Q34C-D-01..17)

- Q34C-D-01：复用 Q34/Q34b 只读资产与证据根；本战役工作副本 = Q34b 上游工作副本拷贝（upstream/real2worlds2real），envs/third_party 以 symlink 复用 Q34；不修改 Q34/Q34b 证据根。
- Q34C-D-02：上游补丁/glue 只在 s2r2c 工作副本或本战役资产目录落盘，登记脚本/补丁 sha256 与上游文件/行号；Q34 原副本只读。
- Q34C-D-03：官方公开资产（Poly Haven/YCB/ABO）经上游脚本下载至本战役资产目录（POLYHAVEN_DIR/YCB_ROOT/ABO_DIR 环境变量），属上游规定资产，非替代数据源；逐件登记 sha/index。
- Q34C-D-04：SAM3D Objects 权重 HF gated(manual) 不可得（无 token，resolve 401）；登记边界，不静默降格；走 agent/template 路线绕开 SAM3D 初始化。
- Q34C-D-05：E3 走白名单确定性入口 calibrated_scene_reconstruction.scene.cousins.variants（不碰 real2sim_harness LLM API 链）。
- Q34C-D-06：上游拟合网格→objects/<obj>/mesh_cam.glb 转换与 albedo.png 烘焙为修复 glue，登记脚本 sha 与每对象映射；template fit 用于未建模对象（box/box_2）时同样登记。
- Q34C-D-07：FC-03 契约沿用 Q34b FC03_CONTRACT；template 后备 resolved=false 如实记录（design 裁决 5）。
- Q34C-D-08：继承 Q34/Q34b 相关偏差（D-01 模型替换、D-07/D-08 场景钉死、SL-01 等）；Q34/Q34b 判词与证据只读不翻案。
- Q34C-D-09：非决策点不停止：长跑经工程内置看门狗 scripts/track/s2r2c/watch_run.sh 包裹；失败/重试记入 runs 日志。
- Q34C-D-10：0 付费网关实呼（gateway 0 行）；成本按会话/工具调用/墙钟/GPU 时/USD 照报。
- Q34C-D-11：round1 官方公开资产预置（Q34C-D-03 实施）：Poly Haven 27 models/55 textures/15 HDRIs（assets.polyhaven+assets.styles，落 /mnt/assets/simpraxis/rsi_s2r2c/assets_lib/polyhaven，index.json sha 576c8f12f49de16b…）；YCB 官方 6 模型（013_apple/014_lemon/017_orange/011_banana/016_pear/024_bowl）；Isaac 6.2 tools/run_isaac.sh apps/gltf_to_usd.py 27/27 usd+meta、apps/library_drop_test.py 27/27 rest（rest_offset_m）；日志 runs/round_01/logs/assets_*.log 与 watchdog runs
- Q34C-D-12：上游补丁 P-C01（runs/patches/patch-C01-materials-wall-fallback.patch sha 729a181f1322c30ea54a9fbf794a826202295a04b6ba92ca86a03077f7a729e1）：materials.py 在无结构墙被观测（observed_fraction=0）时以 painted_plaster_wall 纹理均值为先验回退并打印日志；不改阈值/不伪造观测
- Q34C-D-13：box_2 模板修复（Q34C-D-06）：新增 session kit configs/hope_scene_0000/agent/kits/s2r2c_box.py（复用 office_kits.cardboard_box；FIT length/depth/height）、agent/object_understanding.json 补 box_2 声明、scene_graph.json 初始化 box_2 fix(placement)；object_fit --object-route template --only box_2 → IoU median 0.897（43 帧；length 0.1937/depth 0.094/height 0.0254，xy[0.2122,0.3945]，yaw -24°）；object_refine 写 objects/task/box_2/mesh.glb（carved_share 0，local_carved 0.0942）
- Q34C-D-14：mesh_cam/albedo glue 记录（Q34C-D-06）：can/box_2 mesh_cam.glb 由 repair_mesh_cam.py 生成（记录 runs/round_01/{can,box_2}_mesh_cam_record.json；roundtrip 6.66e-16）；can albedo 由上游 object_texture 从帧烘焙（objects/can/look/albedo.png sha 4997837f… 复制 objects/can/albedo.png）；未改拟合几何
- Q34C-D-15：E3 上游机制实跑（Q34C-D-05）：scene.cousins.variants sessions/hope_scene_0000 --n 2 --seed 1000 rc=0（日志 runs/round_01/logs/cousins_variants.log）；farmhouse(cousin_00, can, ycb 014_lemon prop)/industrial(cousin_01, can_aug 非均匀变形)；cousins_evidence.py 调上游 compare_structure/validate_cousin 写 runs/stage2/hope_scene_0000/cousins.json（all_pass=true；指纹互异）；inherited_from_q34b.json 中 cousins.json 登记 modified=true
- Q34C-D-16：FC-03 已知限制：agent_blender 路线未达成（resolved=false 保持 Q34b；模板路线产出合格孪生与 E3 输入）；design 裁决 5：FC-03 非判词门槛，Q34C_ESTABLISHED 只看 25 checks+blind+SL-01；FC-03 2 实例记入失败类计数与报告已知限制
- Q34C-D-17：阶段 2 收尾将继承自 Q34b 的 closeout/{cost_report,recursive_axis}.json 替换为 Q34c schema+campaign 版本（inherited_from_q34b.json 登记 modified=true）；Q34b/Q34 判词与证据根只读未改
