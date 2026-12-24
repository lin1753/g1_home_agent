# g1_home_agent — 基于大模型 Agent 的人形机器人 MuJoCo 居家仿真系统 (V5.3)

面向 **100.8 m² 六区全功能真实感家居公寓**（开放式厨房 / 餐厅 / 客厅 / 主卧 / 书房 / 玄关）的纯 MuJoCo 毕业设计仿真系统：以 **宇树 G1（29-DoF）+ 双因时 Inspire DFQ 五指灵巧手** 为本体，集成 50Hz 官方强化学习步态策略 `motion.pt`、双足静立与深蹲捡物、五次多项式最小急动度 + Catmull-Rom 连续样条自然动作、双肩人体工学左右手与门铰链顺手侧自动决策、16-DoF 胸前空中换手交接（`transfer_hand`）与纯物理水平双臂端持托盘（`Tray`）、**7 处纯被动零电机**（`nu=47`）房门/抽屉/柜门/家电门物理推拉、8 种交互光效电器、三层 Embodied Agent 记忆与上下文压缩、`/goal` 长程目标审计与 `/schedule` 定时自主巡检，以及 **V5.0–V5.3 真 RGB-D 视觉感知、感知-执行契约解耦与 Hybrid 快慢双系统**（本地 RTX 4060 `YOLOE-11s-seg` / `GroundingDINO-Tiny` / `hybrid` 混合路由 + 云端 `Agnes VLM` 全局单调 Set-of-Mark 闭环）。

> 代码审查指南：面向独立评审的完整清单见 [docs/REVIEW_CHECKLIST.md](docs/REVIEW_CHECKLIST.md)。

## 目录结构

| 目录 / 文件 | 用途 |
|---|---|
| `assets/` | 自包含静态资产（G1/Inspire STL、步态策略、LightWheel 物体、RoboCasa 电器与贴图；由 `scripts/stage_assets.py` 生成，不入 git） |
| `models/` | V4.2 六区大宅 MJCF 模型与场景元数据（`g1_29dof_inspire_dfq.xml`, `home_kitchen.xml`, `home_kitchen_meta.json`，`14` 物品、`18` 承载体/门、`8` 电器、`7` 纯被动门/抽屉） |
| `sim/` | 公共布局守卫、PiP 思维/实时视觉 HUD 渲染（`video_recorder.py` 支持同帧 `640×480` RGB 复用）、`head_cam` RGB-D 与 depth-only 渲染、Catmull-Rom 连续样条 5/16-DoF IK 与稳态步态/深蹲封装 |
| `vision/` | V5.0–V5.2 开放词汇视觉感知栈（7 文件）：`detector_client.py`、`detector_worker.py`（GroundingDINO-Tiny）、`yoloe_worker.py`（YOLOE-11s-seg）、`grounding_3d.py`（掩码级 3D 反投影）、`lexicon.py`、`som_annotator.py`、`vision_map.py`（四维语义 `VisionMap` + 动态雕刻 + 快慢双系统 `VisionPipeline`） |
| `skills/` | **13 项**以机器人本体为中心的技能原语 + `world_provider.py` 感知-执行契约解耦层（含房间过滤 `list_objects`、人体工学手别 `pickup`/`open_container`、`transfer_hand`、`inspect_view`、`scan_view`、`update_plan`、全局 `som_id` 绑定） |
| `agent/` | 三层 Embodied 记忆与滑动图像窗口压缩（`memory.py` + `GoalAuditor`）、定时例程与 `autonomous_tidy_patrol`（`scheduler.py`）、OpenAI/Anthropic/Mock 客户端（`llm_client.py`）、`/goal` & `react` & `vision` 主循环（`agent_loop.py`） |
| `eval/` | 29 任务 V4 基准（`C1–C11`）、双手人体工学消融（Ablation 1）、记忆/压缩/目标审计消融（Ablation 2）、V5 视觉消融入口（`--ablation-vision`）及图表分析脚本 |
| `docs/` | `experiment_report.md`（V1 96-Episode 基线，冻结）、`v3_experiment_report.md`（V3 80-Episode 消融，冻结）、`REVIEW_CHECKLIST.md`（V5.2 独立 Review 清单） |
| `demos/` | 自然语言交互与 `/goal`、`/schedule`、`/patrol`、`/memory`、`/transfer` REPL 演示入口 |
| `scripts/` | 场景构建、物理/动作验证（`verify_v2_realism.py`、`verify_v4_motion.py`）、技能/Agent 验证、双后端 13 视角审计（`verify_vision_perception.py`）、视觉闭环单测（`verify_vision_agent.py`）与视频录制（`generate_v4_showcase.py`、`generate_v5_vision_showcase.py`） |
| `outputs/` | 仿真截图、PiP 渲染视频、评测日志与图表（不入 git） |

## 双虚拟环境隔离

- **主仿真环境（保持只读未改）**：`/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python`（`mujoco==3.15.0`、`torch==2.14.1+cpu`，详见 `constraints.txt`）
- **独立 GPU 视觉 Worker 环境**：`/home/mikuhhn/project/g1_home_agent/.venv-vision/bin/python`（RTX 4060 CUDA FP16，`transformers`、`ultralytics`；权重缓存于 `.venv-vision/weights/`：`yoloe-11s-seg.pt`、`mobileclip_blt.ts`，不入 git），通过 JSON-Lines stdin/stdout IPC 与主进程解耦通信。

## 核心特性总览（V4.0 – V5.3）

1. **六区 `100.8 m²` 全景公寓 + 零穿模物理场景（V4.0–V4.2）**：涵盖厨房、餐厅、客厅、带全封闭门洞的主卧（`BedroomDoor` 阻塞自动恢复）、书房与玄关；14 个可交互物体、18 个承载体/门、7 处纯被动零电机关节、8 个可交互光效电器。
2. **双足静立、深蹲捡物与人体工学全身动作（V4.0–V4.2）**：双足静立支撑 + 呼吸微动、物理深蹲拾回地面掉落物体、纯物理水平双臂端持托盘（静态倾角 `1.83°`、双手高差 `0.0065 m`）、单手自然屈肘携带、跨体率由固定右手基线的 `100%` 降至 `0%`、胸前空中换手交接 `transfer_hand`。
3. **三层 Embodied 记忆 + `/goal` 目标审计 + `/schedule` 巡检（V4.0）**：[agent/memory.py](agent/memory.py) 实现不压缩工作记忆黑板（`WorkingBlackboard`）、保持工具配对与 2 帧图像窗口的滚动摘要压缩器（`RollingContextCompactor`）、跨日程持久化记忆（`PersistentHomeMemory`）与不偷窥 GT 的 `GoalAuditor`。
4. **零真值泄露 RGB-D + 开放词汇 3D 感知闭环（V5.0）**：视觉模式（`perception_mode="vision"`）下开局不提供任何可移动物体位置；机器人通过真实 3-DoF 腰部关节 `scan_view(mode='pan'|'look_down'|'full')` 采集 RGB-D，经本地 CUDA 检测与米制深度反投影建立 `VisionMap`，将带 `[k]` 编号的 Set-of-Mark 图发往 `Agnes VLM`（OpenAI `/v1/chat/completions` 网关），并支持 `som_id=k` 语义纠偏抓握。
5. **双后端实例掩码 3D 反投影与四维动态 `VisionMap`（V5.1）**：新增 `YOLOE-11s-seg` 后端并保留 `GroundingDINO-Tiny`；支持掩码级 3D 反投影、四维物体状态（`pose_state` / `expected_home` / `location_status` / `anomaly_reason`）、深度射线 **Free-space Carving**（空台面单帧 `depth_freed` 标 `stale`）、近距遮挡防误杀、跳变防误检（`OBJECT_MOVED_VISUAL`）、3D 空间互斥与多视角物体持久性门控；新增 `autonomous_tidy_patrol` 常驻整理巡检例程，并修复 `Fridge` `execute_put_down` 的 `open_dock_pose` 对位（误差 `<1 cm`）。
6. **快慢双系统持续监控与异常唤醒（V5.2）**：
   - **System 1（本地持续监控）**：`VideoRecorder` 同帧复用 `640×480` 头部 RGB 执行实时画框（`~6.7 Hz`，行走/开关门期间持续贴合跟踪），仅在有检出时按 `0.35 s` 间隔调用 `render_head_cam_depth_only` 做 3D 反投影；类别无关 `FLOOR_ANOMALY_GEO` 多帧防抖聚类 + `45 s / 60 s` 告警与 VLM 否决冷却 + `UnknownSurface` 高位背景误检过滤。
   - **System 2（安全节点与异常唤醒）**：在工具安全返回点注入 `system1_anomaly_alerts` + 抓拍 SoM 图（`v5_4` `hybrid` 实测仅 **`1.87%`** 观测帧调用云端 VLM：`15/803`），`GoalAuditor` 拦截未核实告警；VLM 通过 `som_id` 纠偏后锁定 3D 坐标并清除旧幽灵误标；右手持物拉右摆冰箱门时返回清晰 `HANDS_BUSY` 安全提示。

## 三后端 13 视角感知对比（RTX 4060 FP16）

数据来源：`outputs/v5_vision_audit/backend_comparison.json`（复现：`scripts/verify_vision_perception.py --compare`）

| 指标 | `GroundingDINO-Tiny` (`box_thr=0.25`) | `YOLOE-11s-seg` (`box_thr=0.14`, 35 类) | `hybrid` (YOLOE + GDINO 融合) |
| --- | :---: | :---: | :---: |
| Recall | 66.7% (18/27) | 44.4% (12/27) | **74.1%** (20/27) |
| Precision | 51.4% (FP=17) | **66.7%** (FP=6) | 60.6% (FP=13) |
| 单帧延迟 (avg / median) | 183.3 ms / 130.2 ms | **61.0 ms / 34.0 ms**（~3.0× 加速） | 199.0 ms / 150.8 ms |
| 显存 VRAM | 368.8 MB | **112.9 MB**（~3.3× 降低） | 481.7 MB (112.9+368.8) |
| 实例掩码比例 (`mask_ratio`) | 0.0 | **1.0** | 0.588 |
| 3D 误差 (all, mean / median) | 6.89 cm / 3.13 cm | **4.68 cm / 2.01 cm** | 5.01 cm / 2.93 cm |
| 3D 误差 (`<1.1 m`, mean / median) | **3.89 cm** / 3.02 cm | 4.73 cm / **2.01 cm** | 5.13 cm / 2.89 cm |

## 物理与感知简化边界（论文透明披露）

- **物理操作简化层**：五指接触包络后使用掌笼 `<weld>`（单手）或右手 `<weld>` + 左手 `<connect>`（双手大件）消除指间高频数值震颤，`_set_obj_collision` 仅在抓取接近/撤离阶段隔离手指防扫落；`put_down`/`drop` 严格零 `d.qpos` 瞬移。
- **感知边界**：视觉模式下通过 `VisionWorldProvider` 保证开局与技能层对物体位置、容器/房门 `is_open`、电器 `is_on`、闭门 `has_free_slot` 与非端持 `Tray` 乘客**零 GT 泄露**（三值信念 `True`/`False`/`"unknown"`）；同时透明披露：V5 `closed_containers` 用于过滤隔玻璃门透视检出，物理执行与 A* 导航底层仍复用仿真器的 `find_free_slot` 与 `open_states` 几何约束。

## 快速复现与验证

> 注意：请勿同时并行启动两个 MuJoCo EGL 进程。

```bash
PY=/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python

# 1. 场景构建与布局验证
$PY scripts/stage_assets.py
$PY scripts/build_home_scene.py
$PY scripts/verify_home_scene.py

# 2. V2 / V4.2 物理真实感与人体工学专项验证
$PY scripts/verify_v2_realism.py
$PY scripts/verify_v4_motion.py

# 3. 技能层与 V4 离线 Mock / 在线验证
$PY scripts/verify_skills.py
$PY scripts/verify_agent.py --mock

# 4. V5.0–V5.2 视觉感知对比与快慢双系统离线单测
$PY scripts/verify_vision_perception.py --compare
$PY scripts/verify_vision_agent.py

# 5. V5.0–V5.2 实机视觉闭环演示视频录制 (需 AGNES_API_KEY)
$PY scripts/generate_v5_vision_showcase.py --only v5_1_vision_kitchen_pick_place --backend yoloe_seg
$PY scripts/generate_v5_vision_showcase.py --only v5_4_autonomous_tidy_patrol --backend yoloe_seg

# 6. 评测基准预检 (正式 V4/V5 在线批量实验待下达指令后启动)
$PY eval/run_benchmark.py --verify-tasks --suite v4_new
$PY eval/run_benchmark.py --ablation-vision --mock
```

## 验证进度与历史冻结消融汇总（`agnes-2.5-flash`）

### V5.0–V5.2 实机视觉闭环演示汇总（`outputs/v5_showcase/showcase_summary.json`）

| 视频 ID | 后端 / 模式 | 结果 | 步数 | 近距 `<1 m` 3D 中位误差 | 本地延迟 / VLM 图像 | Token 总量 | 说明 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| `v5_1_vision_kitchen_pick_place` | `yoloe_seg` (V5.1 节点) | PASS | 11 | 4.43 cm | 83.0 ms / 4 张 | 143,320 | 含首帧预热；`som_id=2` 抓 `GlassCup` 放 `DiningTable` |
| `v5_2_vision_fridge_search_verify` | `grounding_dino` (V5.0 节点) | PASS | 14 | 6.58 cm | 336.1 ms / 3 张 | 159,196 | 自主开冰箱确认 `Juice` 并关门闭环 |
| `v5_3_vision_floor_drop_recover` | `grounding_dino` (V5.0 节点) | PASS | 11 | 6.21 cm | 258.4 ms / 5 张 | 140,955 | `look_down` 发现地面 `Kettle` 深蹲捡回台面 |
| `v5_4_autonomous_tidy_patrol` | `hybrid` (**V5.3 双系统**) | 3/5 谓词 | 30 | **1.70 cm** (`tp<1m` med) | 52.2 ms / 15 张 | 466,093 | `sys1_overlay=776`, `sys1_3d=278`, `alerts=7`, **`vlm_call_ratio=1.87%`**（去重口径 `15/803`）；`geo med=3.35 cm`, `semantic_mislabel_rate=18.04%`, `bg_fp_rate=10.82%`（历史 V5.2 `yoloe_seg` 24 步 4/5 谓词结果已被 V5.3 覆盖重录） |

### V4.0–V4.2 在线真机关键验证（正式 `outputs/eval_v4/` 消融待启动）

- `v4_1_ergo_door_bedroom`（9 步通过）、`v4_2_handover_and_oven`（9 步通过）、`v4_3_tray_combo_living`（17 步通过，托盘水平端送客厅）、`v4_4_goal_autonomy_perturb`（20 步通过，中途扰动自恢复）、`bedtime_patrol`（14 步通过）。
- V4.2 `verify_v4_motion.py` Checks 1–7 全部 PASS：托盘静态倾角 `1.83°`、双手高差 `0.0065 m`、深蹲捡水壶恢复 `0.02°`、接触间隙 `-3.5e-05 m`。

### V3 20 任务全能力消融（80 Episodes，已冻结 [docs/v3_experiment_report.md](docs/v3_experiment_report.md)）

| 组合 | error_detail | retry_limit | 任务成功率 | 自恢复率 | 平均步数 | 平均 Token | 人形稳定率 |
|---|---|---|---|---|---|---|---|
| D1R0 | ON | ∞ | 19/20 (95.0%) | 5/6 (83.3%) | 7.50 | 22765 | 20/20 (100.0%) |
| D1R2 | ON | 2 | 19/20 (95.0%) | 3/4 (75.0%) | 7.25 | 21860 | 20/20 (100.0%) |
| D0R0 | OFF | ∞ | 19/20 (95.0%) | 7/8 (87.5%) | 7.60 | 22707 | 20/20 (100.0%) |
| D0R2 | OFF | 2 | 18/20 (90.0%) | 5/7 (71.4%) | 7.35 | 21851 | 20/20 (100.0%) |

### V1 基线 Phase 4 消融对照（96 Episodes，已冻结 [docs/experiment_report.md](docs/experiment_report.md)）

| 组合 | error_detail | retry_limit | 任务成功率 | 平均步数 | 平均 Token | 人形稳定率 |
|---|---|---|---|---|---|---|
| D1R0 | ON | ∞ | 23/24 (95.8%) | 6.96 | 11273 | 24/24 (100.0%) |
| D1R2 | ON | 2 | 23/24 (95.8%) | 6.96 | 11361 | 24/24 (100.0%) |
| D0R0 | OFF | ∞ | 24/24 (100.0%) | 6.75 | 10768 | 24/24 (100.0%) |
| D0R2 | OFF | 2 | 22/24 (91.7%) | 7.25 | 11786 | 24/24 (100.0%) |

完整演进明细见 [SETUP_LOG.md](SETUP_LOG.md)。

## 交互式与 `/goal` / `/schedule` 演示入口

```bash
PY=/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python

# 1. V4 /goal 长程自主规划 + 思维 HUD 画中画录制
$PY demos/interactive_home_agent.py \
  --mode goal --camera pip \
  --instruction "打开主卧门并开床头灯，然后退出关门，最后把咖啡机打开。" \
  --record outputs/demo_v4_goal_pip.mp4

# 2. 运行 22:30 睡前安全巡检定时日程 (/schedule)
$PY demos/interactive_home_agent.py \
  --schedule bedtime_patrol --camera pip \
  --record outputs/demo_v4_patrol_pip.mp4

# 3. 交互式 REPL (支持 /goal、/schedule、/patrol、/memory、/transfer、/inspect、/list [room])
$PY demos/interactive_home_agent.py --camera pip
```

> 注：`demos/interactive_home_agent.py` 已支持 `--perception-mode` / `--vision-backend` / `--continuous-vision` CLI 参数；批量多场景视觉演示录制请使用 `scripts/generate_v5_vision_showcase.py`。
