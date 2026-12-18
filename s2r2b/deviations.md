# Q34b deviations (Q34B-D-01..10)

- Q34B-D-01：复用 Q34 只读资产（datasets/weights/upstream/venvs）；工作副本 /mnt/assets/simpraxis/rsi_s2r2b/upstream/real2worlds2real（envs/assets/third_party 为 Q34 只读 symlink；sessions/configs 本战役可写）
- Q34B-D-02：上游补丁 P-01（capture.py align: planes 缺失/比例不一致→keyframe_similarity_fallback scale=c0；top0 缺省=scene graph support 高度；floor 缺省 0），登记 runs/patches/registry.json + patch-01-capture-align-fallback.patch
- Q34B-D-03：数据集自带传感器信息使用（design 2026-12-18 裁决 3b）：HOPE-Video 帧 json 外参/E 列重力 up（与 MoGe 桌面法向夹角 1.67°）+ MoGe 桌面平面法向 + 桌高先验 0.75m（虚拟地面）；ARKitScenes 3dod_annotation 标签统计用于 scene_graph_review；dense COLMAP 配置 camera_reconstruction.json（step1/keep1.0/workers8/loop0.5）
- Q34B-D-04：support_masks.json 配置补 support/occluder prompts（arkit_40753679 occluders chair/trash bin/person；arkit_40777079 support cabinet, occluders chair/person）——默认空 prompts 导致 SAM3 tokenizer IndexError
- Q34B-D-05：RP-04 闭环 v3 实现说明（非协议变更）：候选掩码=cand&valid_mask（upstream undistorted_valid(camera.json)）；模型参数含朝向 axis=normalize([tx,ty,1])（Blender worker 按轴旋转）；解析圆柱投影 Nelder-Mead 提案 + fraction 轮次 + EEVEE 局部抛光 + material_rgb 联合搜索；阈值 N9 不变
- Q34B-D-06：FC-03 agent_blender 契约轮失败（hope can IoU 0.8759/local 0.1091；fruits pear IoU 0.8861/local 0.0978，阈值 local<=0.02 未过）→ 按 design 裁决 3c 启用显式 template 后备（fit.route=template, kit=cylinder; 拟合 IoU 0.839/0.850），登记为降级；task_zone→deliver 阻塞于缺失离线资产 polyhaven 纹理与 SAM3D 网格，未产出 deliver USDZ；agent_contract.json resolved=false 如实记录
- Q34B-D-07：round3 尝试中为越过 materials 写的 configs/<scene>/simulation.json（physics_hz120/friction patch/solver TGS）与 sessions/hope_scene_0000/scene/twin.json 最小占位为降级配置，未产生交付；配置改动清单见 runs/round_03/fc03_status.json（保留于工作副本，不改孪生证据）
- Q34B-D-08：几何质量边界（design 2026-12-18 裁决：登记 limitations，不需 scope line）：arkit_40753679 desk support_carve top_z=-0.002m（支撑盒近地）；arkit_40777079 coverage 0% good（unseen 52.7%/thin 41.2%）、support 0.2×0.2m、100% 帧 <5；上述影响点 8 保真度读数如实反映
- Q34B-D-09：FC-05 上游机制尝试（round4）：calibrated_scene_reconstruction.scene.cousins.variants 因缺 objects/can/mesh_cam.glb 失败；real2sim_harness.cousins 无已验收 twin_run；日志 runs/round_04/logs/；0 付费
- Q34B-D-10：继承 Q34 偏差集 D-01..D-17（/mnt/artifacts/simpraxis/rsi_s2r2/closeout/deviation_registry.json）；Q34 判词 POINT1_NOT_ESTABLISHED/POINT8_PARTIAL 只读不翻案
