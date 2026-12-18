# RSI-S2-R2 偏差登记（Q34）

来源：`/mnt/artifacts/simpraxis/rsi_s2r2/closeout/deviation_registry.json`；scope line：`closeout/scope_lines.json`（SL-01 用户签收）。

- D-01：开发/评审/agentic 建景的 LLM 辅助以 deepseek-v4.1-flash 替代论文 GPT-6 Astra（沿 S2-R1 用户 2026-12-17/18 授权）；非 LLM 面数值锚不变，数值偏差如实登记。
- D-02：执行环境为 Isaac Sim 6.2.0 / Isaac Lab 3（isaaclab 28.0.0）/ Newton 1.6.1 / Warp 1.17.0；上游文档默认 Isaac Sim 5.1/Lab 2.3，6.2 适配按 S2-R1 锁内适配登记（LD_LIBRARY_PATH 清空+延迟导入）
- D-03：本机 RAM 47GB < 基准 §3 建议 64GB；登记为边界（重建大场景降低帧数/并发）
- D-04：Table 2 论文原评测 captures 切片与基线系统未公开；以公开三数据集抽样自测并逐项登记偏差，不对论文原表数值做复现判分（外部锚）
- D-05：选 24GB 路线（不启用 SAM 3D Objects 与 3DGRUT；mesh 背景 + Agent-Blender 默认路径；A800 40GB 可容，符合计划 §3.0.1 二选一）
- D-06：许可登记与边界——SAM 3 gated（账号 token 已获访问）；SAM 3D Objects gated（token 可达但 24GB 路线不启用）；MoGe-2 CC BY-NC-SA 4.0；DA3 CC BY-NC 4.0；LaMa Apache-2.0；ARKitScenes Apple 非商业研究许可；HOPE-Video HF 数据集未附 LICENSE 文件（登记许可文本缺失边界）；Fruits 源为 NVlabs/SimFoundry Apache-2.0 示例视频
- D-07：评测场景为公开数据抽样共 5 景（Fruits 1 + HOPE-Video scene_0000/0001 + ARKitScenes 40753679/40777079），非论文原评测切片（后者未公开）；场景 ID 与文件 sha256 钉于 LOCK PINNED_SCENES
- D-08：Fruits 公开可得仅 SimFoundry 示例视频 Fruits.mp4 一段（15.07s/1280x720）；计划 §3.0.3「各抽 ≥2 场景」不可满；按 design 2026-12-18 裁决接受 5 场景原配比（1+2+2），不凑数/不换源/不拿合成冒充；Table 2 对照 Fruits 面 n=1 的统计局限写入判件 limitations；用户若提供其他 Fruits 公开采集源可补测（补测不改判）
- D-09：MoGe-2 上游代码硬编码仓库 id Ruicheng/moge-2-vitl-normal，该仓库 README 声明权重已迁移至 microsoft/moge-2-vitl-normal（旧仓权重移除）；采用新仓权重 + 本地缓存/兼容 shim（不改上游代码逻辑），权重 sha256 与来源登记于 precheck_q34/weights
- D-10：阶段 0 双签前已完成公开数据下载/解压与 Python/venv 准备（仅环境准备，无实验运行、无付费单元；账 2927 为 0 行；证据根 instruments/prereg 冻结面未受影响）；实验读数在双签后产生
- D-11：mesh 路线下 splat.capture --calibrate 仍走 tools/run_splat.sh（要求 envs/splat/3dgrut/.venv）；未建 3DGRUT 重型环境，以 symlink envs/splat/3dgrut/.venv->envs/recon 运行纯 pycolmap/OpenCV 自标定步骤（不启用 3DGRUT 训练/NuRec）。
- D-12：数据集为无机器人实拍场景（scale=prior）；上游 run_session.sh anchor 阶段无条件 robot_cloud/robot_carve，对无 robot 掩码场景失败。锁内适配环境变量 SKIP_ROBOT_ANCHOR=1 跳过 robot anchor/carve（有机器人场景保持上游行为）。
- D-13：ARKitScenes 重建输入使用同场景附加资产 vga_wide/vga_wide_intrinsics（640x480，来自同一 raw Training scene 40753679/40777079，逐件文件在 datasets/arkitscenes/<vid>/），因 lowres_wide 256x192 过小；LOCK PINNED_SCENES 记录的 lowres_wide_sha256 仍为场景 pid 锚，vga 资产 sha256 已落盘待登记。
- D-14：物理孪生机制台（螺纹瓶盖 revolute+limits+drive、双齿轮、抽屉 prismatic+limits+drive、布料、流体）为程序化补充实例（/World/mechanisms，置于重建体旁侧），非从捕获对象反演；上游 agent_blender 对象建模契约（mechanisms/physics_priors/object_understanding/native Isaac 证据）未完成（在 support carve 后阻塞）。
- D-15：数字表亲由契约脚本生成结构/语义变体记录并经上游 real2sim_harness.cousin_contract.validate_cousin/compare_structure 校验；上游完整 cousins 生成链路（需已验收 twin_run scene.blend/final.json 与 themes/YCB 资产库）未走。
- D-16：Appendix D 测量替代与限制：surface occupancy IoU 参考用 HOPE 深度反投影点云（非论文 ARKitScenes 参考网格）；视觉为 Blender EEVEE 灰模渲染；只测 1 个 HOPE 孪生；scale=prior 与数据集深度约 2x 偏移且未 post-hoc 对齐。
- D-17：视觉权重/数据集额外准备：MoGe-2 旧仓权重迁走（D-09）；LiMa TorchScript big-lama.pt 直接下载（LAMA_MODEL）；HOPE-Video 与 ARKitScenes 许可结论见 precheck。
