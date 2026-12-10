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

