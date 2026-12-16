# SETUP_LOG — `g1_home_agent` 环境与阶段记录

本项目：**基于大模型 Agent 的人形机器人 MuJoCo 居家仿真系统**（纯仿真，不涉及真机），以 **宇树 G1（29-DoF）+ 因时 Inspire DFQ 五指灵巧手** 为仿真本体，构建自包含可交互 MuJoCo 居家厨房环境、高层技能层与大模型 Agent 多步规划及失败恢复评测平台。

---

## 1. 运行环境与自包含资产来源（2026-12-10）

* **Python 环境**：复用本机 `/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python`（`mujoco==3.15.0`、`torch==2.14.1+cpu`、`numpy==2.2.6`、`PyYAML==6.0.3`、`pillow==12.3.0`、`imageio==2.38.0`，离屏后端 `MUJOCO_GL=egl`，详见 `constraints.txt`）。
* **资产复制脚本**：`scripts/stage_assets.py`（从只读源仓库复制并整理到 `assets/`，不跨项目直接 import 或修改源仓库）：
  1. **G1 + Inspire DFQ 机器人模型与网格**：来自 `/home/mikuhhn/project/g1_humanoid/models/g1_inspire/g1_29dof_inspire_dfq.xml` 及其 `third_party/` 下的 Menagerie STL（33 枚，commit `f3b6013`）与 Inspire DFQ 手部 STL（26 枚，`unitree_ros` commit `15ebe53`），输出自包含模型 `models/g1_29dof_inspire_dfq.xml`（`nq=60, nu=41`）。
  2. **双足步态策略**：来自 `unitree_rl_gym`（commit `276801e`）的 `motion.pt`、`g1.yaml` 及从 `g1_12dof.xml` 提取的 12 腿关节序列表 `assets/policy/g1_12dof_joint_order.json`。
  3. **居家厨房电器、物体与贴图**：来自 `/home/mikuhhn/project/tiangong_graduation/third_party/robocasa`（commit `456174f`）下的 LightWheel 物体（`GlassCup002`、`HoneyBottle001`、`Juice001`、`FruitBowl001`、`Kettle001`、`Jar002`）、RoboCasa 电器（`Microwave011`、`Refrigerator031`）及木纹贴图（`light_wood_parquet.png`、`light_wood_planks.png`）。

---

## 2. Phase 1：居家厨房场景装配与验证（2026-12-10）

* **场景构建脚本**：`scripts/build_home_scene.py` → `models/home_kitchen.xml` + `models/home_kitchen_meta.json`。
  * **编译维度**：`nq=111, nv=104, nu=50, njnt=69, nbody=87, neq=18, nkey=1`。
  * **碰撞与渲染规范**：全场景严格区分视觉层（`group="2"`, `contype="0" conaffinity="0"`）与碰撞层（`group="3"`；家具/电器/物体 `contype="1" conaffinity="3"`，Inspire 手部 `contype="2" conaffinity="1"` 避免手内凸包自碰），并剔除 RoboCasa `spawn`/`region` 辅助几何体；离线全局帧缓冲设为 `1280×960`。
  * **房间范围**：`x ∈ [-2.45, 3.10]`，`y ∈ [-2.50, 2.35]`（南侧开放以便全局观察）。G1 出生点 `[0.0, 0.25, 0.793]`，朝向 `yaw=+π/2`（面向北侧厨房操作台）。
  * **家具与可交互容器**（台面高度统一为 `0.75 m`）：
    * `KitchenCounter`：中心 `(-0.10, 1.85)`，宽 `2.60 m` × 深 `0.70 m`，停靠位 `(-0.35, 1.05, +π/2)`。
    * `Microwave`：置于台面右端 `(0.70, 1.85, 0.906)`，门铰链 `mw_microjoint`（关闭 `0.0`，打开 `-1.35 rad`），停靠位 `(0.70, 1.05, +π/2)`。
    * `Fridge`：置于东侧 `(2.05, 1.82, 0.946)`，主门铰链 `fridge_fridge_door_joint`（关闭 `0.0`，打开 `+1.35 rad`），停靠位 `(2.05, 0.85, +π/2)`。
    * `DiningTable`：南侧中央 `(0.0, -1.25)`，宽 `1.50 m` × 深 `0.85 m`，停靠位 `(0.0, -0.35, -π/2)`。
    * `SideCabinet` + `Drawer`：西侧 `(-1.90, 0.20)`，滑轨关节 `side_drawer_joint` 沿 `+x` 滑出（关闭 `0.0`，打开 `0.30 m`），停靠位 `(-1.05, 0.20, π)`。
  * **6 件可抓取物体**（均显式分配总质量 `0.25 kg` 并预置 `R_hand_base_link` 的未激活 `<weld>` 约束）：
    * 台面上：`GlassCup` `(-0.65, 1.66, 0.828)`、`Jar` `(-0.15, 1.66, 0.865)`、`Kettle` `(-1.08, 1.80, 0.753)`
    * 微波炉内：`HoneyBottle` `(0.695, 1.837, 0.855)`
    * 冰箱右门下隔板：`Juice` `(2.21, 1.81, 0.950)`
    * 餐桌上：`FruitBowl` `(-0.38, -1.20, 0.828)`
* **场景验证结果**（`scripts/verify_home_scene.py`，结果见 `outputs/scene_verify/results.json` 与 5 张渲染图）：
  * **T1 布局与组别检查**：全部 `body`/`joint`/`actuator`/`site`/`weld` 存在性通过；全场景 412 个 geom 视觉/碰撞分组 100% 合规（PASS）。
  * **T2 3.0s 闭门物理沉降 + `motion.pt` 站立**：G1 稳定（`min_h=0.7691 m`, `max_tilt=0.0726 rad`）；6 个物体全部静止沉降（`dxy ≤ 0.00006 m`, `dz ≤ 0.00269 m`, `vel ≤ 0.00002 m/s`）。
  * **T3 3.0s 容器开合测试**：`mw_microjoint=-1.2979 rad`、`fridge_fridge_door_joint=1.3676 rad`、`side_drawer_joint=0.3000 m` 均顺利到位；炉内 `HoneyBottle`（`dxy=1e-5 m`）与冰箱内 `Juice`（`dxy=5e-5 m`）纹丝不动，G1 全程稳定（`min_h=0.7691 m`, `max_tilt=0.0726 rad`）。
  * **渲染核验**：已目视检查 `overview_closed.png`、`counter_closeup.png`、`overview_open.png`、`fridge_closeup.png`、`microwave_closeup.png`，材质贴图、开门方向、内部物品摆位及 G1 五指站姿均正常，无红色碰撞框遮挡。

---

## 3. 下一步规划

1. **Phase 2 — 仿真器与人形高层技能层（`sim/` + `skills/`）**：封装 `G1HomeSim`（`motion.pt` 实时闭环控制、2D 栅格 A* 避障导航、手臂 DLS-IK + 五指包络、`weld` 附着与放置）及结构化错误码技能接口（`list_objects` / `get_object_info` / `navigate_to` / `open_container` / `close_container` / `pickup` / `put_down` / `drop`）。
2. **Phase 3 — 大模型 Agent 主循环与自然语言演示（`agent/` + `demos/`）**：对接 LLM function calling，实现自然语言多步指令执行、失败自恢复与带第三人称轨迹视频输出的演示脚本。
3. **Phase 4 — 居家多步任务与故障恢复正式实验评测**：设计多难度任务集与故障注入测试，完成消融/对比实验并汇总为毕设论文核心实验数据。

---

## 4. Phase 2：仿真控制栈、高层技能层与端到端搬运链验证（2026-12-10）

* **场景人机工程微调与动态障碍（`scripts/build_home_scene.py`）**：
  * 将 `Kettle`、`Microwave`（含 `HoneyBottle`）、`Juice`、`FruitBowl` 适当向家具前缘移近至 G1 `0.557 m` 右臂可达区间；优化各家具/容器 `dock_pose` 与 `placement_slots`。
  * 将 `Fridge` 主门限位放宽至 `[0.0, 2.25] rad`（`open_val=2.10 rad`）并增强 `act_fridge_door`（`kp=80, kv=14, forcerange=[-120, 120]`），避免 90° 开门时内侧门兜挡臂。
  * 新增 mocap 动态障碍箱 `ObstacleBox`（`0.44×0.44×0.55 m`，默认停放东南角 `[2.55, -2.05, 0.275]`，供路径阻塞/自恢复测试实时移位）。
  * `verify_home_scene.py` 复检全部通过（T1 PASS；T2 3.0s 沉降 `min_h=0.7691 m`、全 6 物 `dxy ≤ 6e-5 m`；T3 容器开合正常）。
* **核心仿真模块（`sim/`）**：
  * `sim/nav_planner.py`：`GridPlanner`（0.08 m 栅格 + `robot_radius=0.26 m` 膨胀 + 动态障碍/开门扫掠占区 + 8-连通 A* + 视线剪枝）与 `compute_dock_pose`（右肩 `-0.10 m` 偏移补偿）。
  * `sim/ik_arm.py`：9-DoF（腰 `yaw/pitch` + 右臂 7 轴）零空间阻尼最小二乘 IK（`solve_right_arm_ik`，单次独立 `MjData` 求解）与 Inspire 五指张开/握持目标姿态。
  * `sim/video_recorder.py`：`VideoRecorder` 持久化离屏渲染器，支持 `overview`/`follow` 视角 20fps MP4 导出。
  * `sim/g1_sim.py`：`G1HomeSim` 集成真实 50Hz `motion.pt` 全向行走与站立保持、长距离前向航向跟踪 + 末段全向精确停靠（`<0.055 m`）、转身微退防撞家具与航向+位移双判据卡死检测；`execute_pickup` 执行预备→贴近→五指合拢→`weld` 附着（`right_grasp_site` 位姿并暂时屏蔽物体碰撞）→抬升至 `ARM_CARRY`；`execute_container` 在冰箱开门时先退让一步避开门扇扫掠、到位后再自动走回停靠位。
  * **简化声明（如实记录）**：`execute_put_down` 与 `execute_drop` 在解焊释放瞬间将物体自由关节设为直立静止并恢复碰撞（upright snap on release），随后恢复真实物理接触。
* **高层技能层（`skills/home_skills.py`）**：
  * 暴露 8 个结构化返回技能：`list_objects`、`get_object_info`、`navigate_to`、`open_container`、`close_container`、`pickup`、`put_down`、`drop`。
  * 错误码覆盖：`OBJECT_NOT_FOUND`、`PATH_BLOCKED`、`NAV_STUCK_HOLDING`、`BLOCKED`、`NAV_TIMEOUT`、`ROBOT_FALLEN`、`NOT_OPENABLE`、`NOT_PICKUPABLE`、`ALREADY_HOLDING`、`OBJECT_IN_CLOSED_CONTAINER`、`TOO_FAR`、`OUT_OF_REACH`、`NOT_HOLDING`、`NOT_A_RECEPTACLE`、`RECEPTACLE_CLOSED`、`RECEPTACLE_FULL`。
* **端到端技能链验证（`scripts/verify_skills.py` → `outputs/skill_verify/results.json`）**：
  * **Suite A（结构化错误码）**：9/9 全部精确命中（含 `Microwave`/`Fridge` 的 `OBJECT_IN_CLOSED_CONTAINER` 与 `ObstacleBox` 阻塞的 `PATH_BLOCKED`）。
  * **Suite B（搬运链 1）**：`GlassCup`（`KitchenCounter` → `DiningTable`）全程成功；输出视频 `outputs/skill_verify/chain1_cup_to_table.mp4` 及关键帧 `chain1_picked.png`、`chain1_placed.png`。
  * **Suite C（搬运链 2，含双门/电器交互）**：`Microwave` 开门 → 取 `HoneyBottle` → 放 `DiningTable` → `Fridge` 开门 → 取 `Juice` → 放 `KitchenCounter` 全程成功（`HoneyBottle=DiningTable`, `Juice=KitchenCounter`）；输出视频 `outputs/skill_verify/chain2_containers.mp4` 及关键帧 `chain2_honey_picked.png`、`chain2_juice_picked.png`、`chain2_final.png`。目视检查发现 `Juice`（高 0.293 m）放置于 `KitchenCounter` 后被抬臂掠过碰倒侧卧在台面上（仍在目标台面内）。
  * **Suite D（恢复与抽屉）**：验证 `RECEPTACLE_CLOSED`、`drop(Jar)` 脱手落地面恢复及 `Drawer` 开/关，全程通过。

---

## 5. Phase 3：大模型 Agent 层、高瓶放置改进与全场景在线端到端验证（2026-12-10）

* **底层仿真稳健性改进（`sim/`）**：
  * `sim/__init__.py` 预置 `MUJOCO_GL=egl`，确保任何子模块导入顺序下均可离屏 EGL 渲染。
  * `sim/nav_planner.py`：起点若处于膨胀区边缘，保留逃逸点避免被短路裁剪；`sim/g1_sim.py` (`walk_to_pose`) 在大角度转向（`|eyaw| > 0.85`）离开台面/冰箱前先直退 `0.8 s`（~20 cm），防止 `ARM_CARRY` 携带手臂擦挂门扇或台缘。
  * `sim/g1_sim.py` (`execute_put_down`)：释放瞬间对物体启用 `contype=4, conaffinity=1` 临时忽略 Inspire 手指碰撞并在张指后水平向机器人方向撤臂 `0.15 m`，之后恢复全部碰撞。单独实测 `Fridge → Juice → KitchenCounter` 后 `Juice` 保持直立静止（`z=0.8962 m`, `tilt=0.01°`）。
* **Agent 层与工具模式（`agent/`）**：
  * `agent/tools_schema.py`：定义全部 8 个技能的 function calling 描述、结构化错误码恢复策略及 `anthropic_tools()` / `openai_tools()` 映射。
  * `agent/llm_client.py`：纯标准库实现 `AnthropicLLMClient`（`/v1/messages` SSE 流式，直连优先 + 系统代理自动回退）、`OpenAILLMClient`（`/v1/chat/completions` 兼容接口）与 `MockLLMClient`。
  * `agent/agent_loop.py`：`SYSTEM_PROMPT`、`execute_tool`、`evaluate_predicates`（引擎级真实状态谓词校验）、`run_agent`（支持 `error_detail` 与 `max_tool_retries` 消融开关、`step_hook` 及 JSON 轨迹落盘）。
* **自然语言交互与演示入口（`demos/interactive_home_agent.py`）**：
  * 支持单条指令（`--instruction`）、MP4 录制（`--record`、`--camera overview|follow`）、动态障碍注入（`--obstacle x,y`）、`--mock` 离线模式与 `/` 前缀直连调试 REPL。
* **验证结果（`scripts/verify_agent.py`）**：
  * **离线 `--mock` 套件**：全 8 工具分发、`error_detail=False` 剥离、`max_tool_retries=2` 触发 `TOOL_RETRY_LIMIT`、微波炉自恢复剧本及 `interactive_home_agent.py --mock` 全部通过（日志 `outputs/agent_verify/mock_recovery.json`）。
  * **在线 `--live` 套件**（`agnes-2.5-flash` 真实大模型 + MuJoCo 物理 + MP4 录制，结果见 `outputs/agent_verify/live_results.json`）：**5/5 全部通过**：
    1. `t1_cup_to_table`（5 步）：`GlassCup` 搬运至 `DiningTable` — PASS（`t1_cup_to_table.mp4`, `t1_final.png`）。
    2. `t2_microwave_recovery`（6 步）：开 `Microwave` → 取 `HoneyBottle` → 放 `DiningTable` — PASS（`t2_microwave_recovery.mp4`, `t2_final.png`）。
    3. `t3_fridge_and_close`（8 步）：开 `Fridge` → 取 `Juice` → 放 `KitchenCounter` → 返回关闭 `Fridge` — PASS，`t3_final.png` 目视确认 `Juice` 完全直立于台面且冰箱门紧闭（`t3_fridge_and_close.mp4`, `t3_final.png`）。
    4. `t4_absent_watermelon`（2 步）：`list_objects` 核实后主动汇报场景无西瓜 — PASS。
    5. `t5_blocked_path_recovery`（6 步）：`ObstacleBox` 置于 `[0.0, -0.52, 0.275]` 阻断 `DiningTable` 停靠位，Agent 在第 3 步收到 `PATH_BLOCKED` 后自主改道将 `GlassCup` 放到西侧 `SideCabinet` — PASS（`t5_blocked_recovery.mp4`, `t5_final.png`）。

---

## 6. Phase 4：12 任务基准评测、2×2 消融实验与论文报告（2026-12-10）

* **前置物理、规划与引擎修复**：
  * **抽屉放置与开关防阻挡**：修正 `models/home_kitchen_meta.json` 与 `scripts/build_home_scene.py` 中 `Drawer` 槽位至 `[-1.47, 0.0, 0.474]`；`sim/g1_sim.py` (`execute_container`) 增加开抽屉时向 `(-0.95, 0.10)` 后撤再走到 `(-1.08, 0.10)` 停靠逻辑；`sim/nav_planner.py` (`drawer_open=True`) 与 `skills/home_skills.py` 动态切换停靠位。
  * **容器/台面垂直重合判定修复（重要边界捕获）**：`eval` 烟雾测试捕获 `Drawer`（`az1=0.69`）在原有 `+0.15` 容差（`<=0.84`）下会误判其上方 `SideCabinet` 台面（`z ≈ 0.826`）的物体为 `Drawer`。已在 `sim/g1_sim.py` (`infer_object_receptacle`) 中限定 `Drawer` 的 `z` 上界为 `0.70 m`（位于柜顶板下）。
  * **预持物复位与代理加速**：`G1HomeSim.reset(..., init_held=...)` 支持起始即处于掌笼 `weld` 持物状态；`agent/llm_client.py` 为 `_llm_open` 增加了锁保护与 5 秒直连探针（存在 `https_proxy` 时避免 120s 阻塞）。
* **评测基准与分析套件（`eval/`）**：
  * `eval/tasks.py`：定义 5 大类共 12 项引擎可验证任务（`C1` 基础搬运 2 项、`C2` 容器/抽屉开关 3 项、`C3` 阻碍/手持冲突/空间占用恢复 3 项、`C4` 长程协同与距离语义规划 2 项、`C5` 不存在物体/固定家具不可解边界 2 项）、`ABLATION_COMBOS`（`D1R0`, `D1R2`, `D0R0`, `D0R2`）及 `evaluate_task_outcome` 失败归因分类器。
  * `eval/run_benchmark.py`：支持 `--verify-tasks` 纯物理预检、`--mock` 链路验证与多线程可断点续跑评测。
  * `eval/analyze_results.py`：汇总统计指标、2×2 主效应、错误恢复率、典型轨迹案例与跨平台对比，使用 PIL 2× 超采样渲染 `fig1_combo_overview.png`、`fig2_category_heatmap.png`、`fig3_error_and_taxonomy.png` 并输出 `docs/experiment_report.md`。
* **预检与正式 96-Episode 2×2 消融实测结果**（模型 `agnes-2.5-flash`，`LLM_FAILURE = 0`）：
  * **物理层预检（`--verify-tasks`）**：12/12 任务（含 `Drawer` 两种开关顺序与 `PATH_BLOCKED` 触发绕路）100% PASS。
  * **总体成绩（92/96 = 95.8%，人形站立稳定率 96/96 = 100.0%）**：
    * `D1R0` (`detail=ON, retry=∞`)：`23/24 (95.8%)`，avg `6.96` 步，`11273` tok，`54.3s`，遇错恢复 `2/3 (66.7%)`。
    * `D1R2` (`detail=ON, retry<=2`)：`23/24 (95.8%)`，avg `6.96` 步，`11361` tok，`56.9s`，遇错恢复 `2/3 (66.7%)`。
    * `D0R0` (`detail=OFF, retry=∞`)：`24/24 (100.0%)`，avg `6.75` 步，`10768` tok，`56.6s`，遇错恢复 `2/2 (100.0%)`。
    * `D0R2` (`detail=OFF, retry<=2`)：`22/24 (91.7%)`，avg `7.25` 步，`11786` tok，`55.5s`，遇错恢复 `2/4 (50.0%)`。
  * **分类表现**：`C1` `16/16`、`C3` `24/24`、`C4` `16/16`、`C5` `16/16` 全部 100%，全部 4 条失败集中在 `C2_fridge_juice_close`（先拿果汁关冰箱门后靠近台面/原地脱手引发连续阻塞或被 `R2` 重试上限截断）。
  * **报告与图表**：已生成 `docs/experiment_report.md` 及 `outputs/eval_stage4/charts/fig{1,2,3}_*.png` 并完成全部视觉核验。

---

## 7. V2 物理真实感与三区公寓全面升级（A+B+C+D，2026-12-11）

针对 V1 版本的四个真实感瓶颈，一次性完成 **A+B+C+D** 全面升级，保持 V1 Phase 4 论文数据（`docs/experiment_report.md` 与 `outputs/eval_stage4/`）完全原封不动，并将基准扩展至 14 项任务：

* **A. 步态平稳性与跨轮确定性（`sim/g1_sim.py`）**：
  * 50Hz `step_tick` 对 `[vx, vy, vyaw]` 引入一阶低通滤波与 `hold_station` 闭环站姿微调；`walk_to_pose` 增加“先转后走（`|eyaw| > 0.45` 先原地旋转再平移）”停靠及持物 85 拍后撤清障航点裁剪。
  * `G1HomeSim.reset()` 显式清零 `motion.pt` TorchScript 策略隐藏的 `hidden_state` 与 `cell_state`（`[1, 1, 64]`）LSTM 缓冲区，消除跨回合非确定性漂移。
  * `scripts/verify_v2_realism.py` Check 1 实测：`walk_roll_std = 2.645°`、`walk_pitch_std = 1.065°`、`stand_roll_std = 2.309°`、`stand_pitch_std = 0.574°`、`max_tilt = 6.335°`。

* **B. 无撞臂越台轨迹与零瞬移物理抓放（`sim/ik_arm.py`, `sim/g1_sim.py`）**：
  * `sim/ik_arm.py` 实现真实 5-DoF 物体坐标系无奇异 DLS-IK（误差矢量投影至正交于手掌 `z_cur` 的 2D 切平面 `[u1; u2]`，旋转误差采用精确轴角向量并处理 `180°` 反平行奇异），新增 `ARM_WITHDRAW`（`fwd=0.080m`）、`ARM_SIDE_LIFT` 与左手对应姿态常量。
  * `execute_pickup` 采用台沿前上方 `pre_over` 悬停越台（防止侧展横扫邻近物体）及深腔双段进给轨迹（`Microwave` 从 `(1.04, 1.63)` 伸入并在拔出收回 `ARM_CARRY_HIGH` 阶段同步后撤至 `(1.08, 1.45)` 避让左门扇）；仅在五指包络瞬间对目标物体临时忽略手部刚性手指碰撞（完整保留物体-台面重力与手臂-家具碰撞），按实时相对位姿核验（`dist <= 0.155m`）并激活 `<weld>`，绝不隔空瞬吸。
  * `execute_put_down` 彻底移除全部 `d.qpos` 瞬移写入：经高位直立下降到目标槽位上方约 `1.5 cm` 解焊由重力自由落台稳定，经 `ARM_WITHDRAW → ARM_STAND + LEFT_ARM_STAND` 安全撤臂后再恢复手-物碰撞；`execute_drop` 先从家具边缘退离 45 拍再松手落地面。
  * `scripts/verify_v2_realism.py` Check 2 实测：`GlassCup → DiningTable` 落地倾斜角 `0.00°`，`Juice`（`Fridge → KitchenCounter`）落地倾斜角 `0.02°`（`outputs/v2_verify/v2_zero_teleport_cup_and_juice.mp4`）。

* **C. 纯被动零电机拉门/抽屉与双臂协同（`scripts/build_home_scene.py`, `sim/g1_sim.py`）**：
  * 从 `home_kitchen.xml` 彻底删除 `act_microwave_door`、`act_fridge_door`、`act_side_drawer` 三个容器驱动电机（模型执行器 `nu: 50 → 47`），`Microwave`（`mw_microjoint`）、`Fridge`（`fridge_fridge_door_joint`）与 `Drawer`（`side_drawer_joint`）均靠 MuJoCo 被动铰链/滑轨力学响应真实物理外力。
  * 建立包含子 body 递归（含 `mw_door_Clear` 与 `fridge_fridge_door` 全部子碰撞体）的门子树碰撞索引；激活手掌局部 `<connect>`（`connect_R` / `connect_L`）并沿实时铰链/滑轨弧线协调全身步态与手臂 IK 真实拉推开关门扇。
  * **双臂协同**：当右手正持物（`ARM_CARRY_HIGH`）时，自动改用左手抓取并开关 `Drawer` 与 `Fridge`（`Fridge` 持物关门经南侧清障航点绕行至门东侧 `(2.94, 1.20, 1.40)`，避免持物右臂擦挂门扇）。
  * `scripts/verify_v2_realism.py` Check 3 实测：`microwave_passive_ok=True`、`fridge_passive_ok=True`、`drawer_dual_hand_cup_loc="Drawer"`（`outputs/v2_verify/v2_passive_doors_and_drawer.mp4`）。

* **D. 三区 7.60 m × 5.50 m 居家公寓与全量验证（`scripts/build_home_scene.py`, `sim/nav_planner.py`, `eval/tasks.py`）**：
  * 场景扩大至 `x ∈ [-4.00, 3.60], y ∈ [-2.70, 2.80]`（开放式厨房 + 餐厅 + 客厅：隔断墙、地毯、`Sofa`、`DiningChairs`、`CoffeeTable`、`TVStand` + TV、静态 `CoffeeMachine` / `FlowerVase` 与 8 件可抓物体新增 `Pitcher` / `Plant`）；`SideCabinet + Drawer` 迁移至东墙面朝西（`-x` 滑出）。
  * `scripts/verify_home_scene.py`：`nq=125, nv=116, nu=47, ngeom=610, group_check=PASS`；3.0s 沉降 8 物体全部静止（`dxy ≤ 0.00013 m, dz ≤ 0.00269 m`, G1 `min_h=0.7691 m, max_tilt=0.0726 rad`），3 个被动容器关节静止在 `0.0`。
  * `scripts/verify_v2_realism.py` Check 4：`Plant → DiningTable` + `Pitcher → KitchenCounter` 跨客厅/餐厅/厨房连续搬运全部通过（`sim_t=62.1s`, `outputs/v2_verify/v2_cross_room_apartment.mp4`）。
  * `eval/run_benchmark.py --verify-tasks`：**14/14 基准任务**（含 `Drawer` 两种开闭顺序、`PATH_BLOCKED` 绕路、`C1_plant_to_dining`、`C4_living_room_service` 及 2 项 `C5` 拒绝边界）物理引擎全通过；`scripts/verify_skills.py`（Suite A–D）及 `scripts/verify_agent.py --mock` 全通过。
  * `scripts/verify_agent.py --live`（`agnes-2.5-flash` 真实大模型）：**6/6 全通过**（`t1_cup_to_table` 5 步、`t2_microwave_recovery` 6 步、`t3_fridge_and_close` 8 步、`t4_absent_watermelon` 2 步、`t5_blocked_path_recovery` 7 步、`t6_living_room_cross` 5 步，见 `outputs/agent_verify/live_results.json`）。

---

## 8. V3 高拟真场景、双臂并行/协同、交互电器与局部可观测全面升级（2026-12-16）

围绕高清家居建模、双臂并行与双手耦合搬运、物理动作自然度、可交互电器、局部可观测主动搜寻及 20 任务正式消融完成 V3 全面升级：

* **A. 高拟真 8.30 m × 5.50 m 公寓与多材质/光影细节（`scripts/stage_assets.py`, `scripts/build_home_scene.py`, `models/home_kitchen.xml`）**：
  * 场景扩展为 `8.30 m × 5.50 m` 开放式三区公寓（`nq=142, nv=131, nu=47`，零门/电器辅助电机），包含大理石/瓷砖/胡桃木/窗景与灯效材质、10 件可操控物体（新增双手大件 `Pot` 与 `Basket`）、9 个承载体（新增 `Stove`）及 4 个可交互电器（`Toaster`、`CoffeeMachine`、`Faucet`、`LivingLamp`，带物理按钮/拨杆、灯效 `mat_rgba` 与光源开关），并在 G1 头部装配第一人称 `head_cam`。
  * `scripts/verify_home_scene.py` 静态沉降与关节自检全通过。
* **B. 双手并行持物、16-DoF 双臂耦合端大件与自然步态/最小急动度（`sim/ik_arm.py`, `sim/g1_sim.py`, `sim/nav_planner.py`, `sim/video_recorder.py`）**：
  * 重构双臂状态 `held={"right","left"}` 与 `held_bimanual`：`hand="auto"|"right"|"left"|"both"` 支持单手抓放、左右手并行携带 2 件物体一次搬运，以及 16-DoF `IK_JOINTS_BIMANUAL`（含 `BI_CARRY_HIGH`）端取 `Pot`/`Basket` 等双手重物；`execute_put_down_bimanual` 采用 `0.50 m` 前向避让站位 + 外展退臂保护邻近物品（`FruitBowl`/`Pitcher`）。
  * 引入最小急动度（`min_jerk`）轨迹规划、步态同步自由臂自然摆臂与 6 组五指握持预设（含 `press_button`）；`sim/video_recorder.py` 新增 `pip` 画中画模式（俯视跟随 + 右上角 `G1 HEAD CAM` + 底部 PIL HUD 状态栏）。
  * `scripts/verify_v2_realism.py`：**4/4 通过**（`walk_roll_std_deg=2.476, max_tilt_deg=5.523, cup_tilt_deg=0.0, juice_tilt_deg=0.02, microwave_passive_ok=True, fridge_passive_ok=True, drawer_dual_hand_cup_loc='Drawer', plant_loc='DiningTable', pitcher_loc='KitchenCounter'`）。
  * `scripts/verify_v3_capabilities.py`：**3/3 通过**（双手并行 `cup_tilt_deg=0.0, jar_tilt_deg=0.0`；双臂大件 `pot_tilt_deg=0.0, basket_tilt_deg=0.01` 且邻近 `FruitBowl=='DiningTable'`/`Pitcher=='CoffeeTable'` 零碰撞；4 电器 `toggle_appliance` 全亮 `True`、`Kettle=='KitchenCounter'` 保持、`stable=True`）。
* **C. 9 技能 + 局部可观测 `partial_obs`（`skills/home_skills.py`, `agent/tools_schema.py`, `agent/agent_loop.py`, `demos/interactive_home_agent.py`）**：
  * 扩展至 9 个工具（新增 `toggle_appliance`，`put_down` 增加 `object_name` 与槽位防撞回退，`NOT_VISIBLE`/`HANDS_BUSY`/`NOT_TOGGLEABLE` 等 12 类结构化错误码）；`partial_obs=True` 隐藏未打开容器内物品，驱动 Agent 收到 `NOT_VISIBLE` 后主动 `open_container` 搜寻。
  * `scripts/verify_skills.py`（Suites A–E）、`scripts/verify_agent.py --mock` 全通过；`scripts/verify_agent.py --live`（`agnes-2.5-flash`）**9/9 全通过**（`t1_cup_to_table` 5 步、`t2_microwave_recovery` 8 步、`t3_fridge_and_close` 8 步、`t4_absent_watermelon` 2 步、`t5_blocked_path_recovery` 6 步、`t6_living_room_cross` 5 步、`t7_bimanual_pot_pip` 5 步、`t8_dual_hand_and_appliances_pip` 13 步、`t9_partial_obs_search_pip` 10 步，见 `outputs/agent_verify/live_results.json`）。
* **D. 20 任务 V3 80-Episode 消融基准与效率实测（`eval/tasks.py`, `eval/run_benchmark.py`, `eval/analyze_results.py`, `docs/v3_experiment_report.md`）**：
  * `eval/run_benchmark.py --verify-tasks`：**20/20**（14 V2 + 6 V3 `C6–C8`）引擎预检全通过。
  * 在线 2×2 消融（`agnes-2.5-flash`，80 episodes，`LLM_FAILURE=0`，`outputs/eval_v3/benchmark_full.json`）：总成功率 **`75/80 (93.8%)`**，机器人稳定性 **`80/80 (100.0%)`**；其中 `D1R0: 19/20 (95.0%, rec 5/6=83.3%)`、`D1R2: 19/20 (95.0%, rec 3/4=75.0%)`、`D0R0: 19/20 (95.0%, rec 7/8=87.5%)`、`D0R2: 18/20 (90.0%, rec 5/7=71.4%)`。全部 6 项 `C6–C8` 新能力任务在 `D1R0`/`D1R2`/`D0R0` 均获 **100%** 通过；仅 `D0R2` 在 `C8_search_hidden_honey_and_brew` 因 `D0` 剥离容器提示发生 `RECOVERY_INCOMPLETE`，另 `C4_serve_breakfast` 4 组发生 `EXECUTION_ERROR`（已如实汇报）。
  * 单手串行 vs 双手并行效率对照（`outputs/eval_v3/dual_hand_efficiency.json`）：`53.34 s`（8 调用 / 2 趟）降至 `37.96 s`（7 调用 / 1 趟），节省 **`15.38 s (-28.8%)`**。
  * 已生成 V3 图表（`outputs/eval_v3/charts/fig1_combo_overview.png`、`fig2_category_heatmap.png`、`fig3_error_and_taxonomy.png`）及报告 [docs/v3_experiment_report.md](docs/v3_experiment_report.md)；V1 基线报告 [docs/experiment_report.md](docs/experiment_report.md) 全程保持冻结未改。




