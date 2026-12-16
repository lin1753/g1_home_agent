# g1_home_agent — 基于大模型 Agent 的人形机器人 MuJoCo 居家仿真系统

面向高拟真开放式厨房 / 餐厅 / 客厅三区居家公寓（`8.30 m × 5.50 m`）的纯仿真毕业设计系统：以 **宇树 G1（29-DoF）+ 双因时 Inspire DFQ 五指灵巧手** 为本体，集成官方 12 关节双足步态策略 `motion.pt`、低通滤波稳态步态 + 步态同步摆臂与最小急动度（`min_jerk`）控制、双臂并行持物（右/左手同时携 2 物）与 16-DoF 双臂耦合端举大件（`Pot`/`Basket`）、零瞬移重力落台与五指抓握/按键动作、**纯被动零电机**可拉推铰链/滑轨容器（`Microwave`、`Fridge`、`Drawer`）、4 种可交互光源/灯效电器（`Toaster`、`CoffeeMachine`、`Faucet`、`LivingLamp`）、2D 栅格 A* 动态避障导航、局部可观测 `partial_obs` 主动开柜搜寻以及第一人称 `head_cam` + PiP 画中画视频输出。

## 目录结构

| 目录 | 用途 |
|---|---|
| `assets/` | 自包含静态资产（G1/Inspire STL、步态策略、LightWheel 物体、RoboCasa 电器与贴图；由 `scripts/stage_assets.py` 生成，不入 git） |
| `models/` | 装配完成的 MuJoCo MJCF 模型与 V3 三区公寓场景元数据（`g1_29dof_inspire_dfq.xml`, `home_kitchen.xml`, `home_kitchen_meta.json`，`nq=142, nv=131, nu=47` 无容器/电器电机） |
| `sim/` | 公共工具、布局守卫、PiP/第一人称离屏渲染、5/16-DoF IK 与稳态步态/物理封装 |
| `skills/` | 9 项人形机器人高层技能模块（导航、感知、双手/耦合抓放、被动容器开关、电器切换 `toggle_appliance`、地面脱手） |
| `agent/` | 大模型 Agent 主循环（支持 `partial_obs`）与 9 工具 function calling 模式 |
| `eval/` | 20 任务居家基准（`C1–C8`，含双臂/并行/电器/局部可观测）、并行可续跑 2×2 消融评测与图表/报告生成 |
| `docs/` | 实验报告：`docs/experiment_report.md`（V1 96-Episode 基线，冻结保留）与 `docs/v3_experiment_report.md`（V3 80-Episode 消融与效率分析） |
| `demos/` | 自然语言交互演示（支持 `--camera pip` 与 `--partial-obs`）与视频生成脚本 |
| `scripts/` | 资产准备、V3 场景构建、V2/V3 物理与双臂能力验证、技能/Agent 端到端验证脚本 |
| `outputs/` | 验证截图、PiP 渲染视频、图表与实验评测日志（不入 git） |

## 运行环境

复用本机已验证的 MuJoCo 3.15.0 环境（见 `constraints.txt`）：
`/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python`

## 快速复现

```bash
PY=/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python

# Phase 1: 资产整理与 V3 三区公寓构建
$PY scripts/stage_assets.py
$PY scripts/build_home_scene.py
$PY scripts/verify_home_scene.py

# V2 & V3 物理真实感与新能力专项验证 (步态/零瞬移/被动门 + 双手并行/16-DoF端大件/4电器)
$PY scripts/verify_v2_realism.py
$PY scripts/verify_v3_capabilities.py

# Phase 2: 9 技能层 (Suites A-E) 与搬运链验证
$PY scripts/verify_skills.py

# Phase 3: Agent 离线回归 & 在线 9 场景大模型端到端验证 (需设置 AGNES_API_KEY)
$PY scripts/verify_agent.py --mock
$PY scripts/verify_agent.py --live

# Phase 4: 20 任务全场景物理可行性预检、消融评测与 V3 报告生成
$PY eval/run_benchmark.py --verify-tasks
$PY eval/run_benchmark.py --mock --repeats 1 --out-dir outputs/eval_mock_smoke
$PY eval/analyze_results.py --v3 --in-dir outputs/eval_v3 --report-out docs/v3_experiment_report.md
```

## 实验消融汇总（`agnes-2.5-flash`）

### V3 20 任务全能力消融（80 Episodes，[docs/v3_experiment_report.md](docs/v3_experiment_report.md)）

| 组合 | error_detail | retry_limit | 任务成功率 | 自恢复率 | 平均步数 | 平均 Token | 人形稳定率 |
|---|---|---|---|---|---|---|---|
| D1R0 | ON | ∞ | 19/20 (95.0%) | 5/6 (83.3%) | 7.50 | 22765 | 20/20 (100.0%) |
| D1R2 | ON | 2 | 19/20 (95.0%) | 3/4 (75.0%) | 7.25 | 21860 | 20/20 (100.0%) |
| D0R0 | OFF | ∞ | 19/20 (95.0%) | 7/8 (87.5%) | 7.60 | 22707 | 20/20 (100.0%) |
| D0R2 | OFF | 2 | 18/20 (90.0%) | 5/7 (71.4%) | 7.35 | 21851 | 20/20 (100.0%) |

- 80/80 有效完成（总成功率 `75/80 = 93.8%`），双足稳定 `80/80 (100.0%)`，双手并行搬运相较单手串行节省仿真耗时 **`15.38 s`（`-28.8%`）**。

### V1 基线 Phase 4 消融对照（96 Episodes，[docs/experiment_report.md](docs/experiment_report.md)）

| 组合 | error_detail | retry_limit | 任务成功率 | 平均步数 | 平均 Token | 人形稳定率 |
|---|---|---|---|---|---|---|
| D1R0 | ON | ∞ | 23/24 (95.8%) | 6.96 | 11273 | 24/24 (100.0%) |
| D1R2 | ON | 2 | 23/24 (95.8%) | 6.96 | 11361 | 24/24 (100.0%) |
| D0R0 | OFF | ∞ | 24/24 (100.0%) | 6.75 | 10768 | 24/24 (100.0%) |
| D0R2 | OFF | 2 | 22/24 (91.7%) | 7.25 | 11786 | 24/24 (100.0%) |

完整 V2/V3 各阶段工程改造与验证明细见 [SETUP_LOG.md](SETUP_LOG.md)。

## 自然语言演示入口

```bash
PY=/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python

# 双手协同端锅 + PiP 第一人称画中画录制
$PY demos/interactive_home_agent.py \
  --camera pip \
  --instruction "请用双手把灶台上的汤锅（Pot）稳稳端到餐桌（DiningTable）上。" \
  --record outputs/demo_bimanual_pip.mp4

# 局部可观测主动开柜搜寻 + 电器开关演示
$PY demos/interactive_home_agent.py \
  --partial-obs --camera pip \
  --instruction "找找被藏起来的蜂蜜瓶（HoneyBottle）拿到餐桌上，并打开咖啡机。" \
  --record outputs/demo_partial_obs_pip.mp4

# 交互式 REPL (直接输入自然语言，或输入 /help、/toggle 查看调试命令)
$PY demos/interactive_home_agent.py --camera pip
```
