# g1_home_agent — 基于大模型 Agent 的人形机器人 MuJoCo 居家仿真系统

面向开放式厨房 / 餐厅 / 客厅三区居家公寓（`7.60 m × 5.50 m`）的纯仿真毕业设计系统：以 **宇树 G1（29-DoF）+ 因时 Inspire DFQ 五指灵巧手** 为本体，集成官方 12 关节双足步态策略 `motion.pt`、低通滤波稳态步态控制、真 5-DoF 无奇异手臂 IK 与零瞬移物理抓放（`execute_put_down` 无 `d.qpos` 写入）、**纯被动零电机**可拉推铰链/滑轨容器（`Microwave`、`Fridge`、`Drawer`，支持右手持物时左手双臂协同开关门/抽屉）、2D 栅格 A* 动态避障导航以及大模型 Agent 多步规划与结构化失败自恢复。

## 目录结构

| 目录 | 用途 |
|---|---|
| `assets/` | 自包含静态资产（G1/Inspire STL、步态策略、LightWheel 物体、RoboCasa 电器与贴图；由 `scripts/stage_assets.py` 生成，不入 git） |
| `models/` | 装配完成的 MuJoCo MJCF 模型与三区公寓场景元数据（`g1_29dof_inspire_dfq.xml`, `home_kitchen.xml`, `home_kitchen_meta.json`，`nu=47` 无容器电机） |
| `sim/` | 公共工具、布局守卫、离屏渲染、5-DoF IK 与稳态步态/物理封装 |
| `skills/` | 人形机器人高层技能模块（导航、感知、零瞬移抓放、被动容器开关、地面脱手） |
| `agent/` | 大模型 Agent 主循环与 function calling 工具模式 |
| `eval/` | 14 任务居家基准（含客厅跨区）、并行可续跑 2×2 消融评测与 PIL 图表/报告生成 |
| `docs/` | V1 论文级 96-Episode 实验报告（`docs/experiment_report.md`，保留作基线对照） |
| `demos/` | 自然语言交互演示与视频生成脚本 |
| `scripts/` | 资产准备、三区场景构建、V2 真实感验证与技能/Agent 验证脚本 |
| `outputs/` | 验证截图、渲染视频与实验评测日志（不入 git） |

## 运行环境

复用本机已验证的 MuJoCo 3.15.0 环境（见 `constraints.txt`）：
`/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python`

## 快速复现

```bash
PY=/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python

# Phase 1: 资产整理与 V2 三区公寓构建
$PY scripts/stage_assets.py
$PY scripts/build_home_scene.py
$PY scripts/verify_home_scene.py

# V2 物理真实感专项验证 (A稳态步态 / B零瞬移抓放 / C纯被动拉门+双臂协同 / D跨区搬运)
$PY scripts/verify_v2_realism.py

# Phase 2: 技能层与搬运链验证
$PY scripts/verify_skills.py

# Phase 3: Agent 离线回归 & 在线 6 场景大模型端到端验证 (需设置 AGNES_API_KEY)
$PY scripts/verify_agent.py --mock
$PY scripts/verify_agent.py --live

# Phase 4: 14 任务全场景物理可行性预检、消融评测与报告生成
$PY eval/run_benchmark.py --verify-tasks
$PY eval/run_benchmark.py --mock --repeats 1 --out-dir outputs/eval_mock_smoke
```

## V1 基线 Phase 4 消融实验汇总（96 Episodes，`agnes-2.5-flash`）

| 组合 | error_detail | retry_limit | 任务成功率 | 平均步数 | 平均 Token | 人形稳定率 |
|---|---|---|---|---|---|---|
| D1R0 | ON | ∞ | 23/24 (95.8%) | 6.96 | 11273 | 24/24 (100.0%) |
| D1R2 | ON | 2 | 23/24 (95.8%) | 6.96 | 11361 | 24/24 (100.0%) |
| D0R0 | OFF | ∞ | 24/24 (100.0%) | 6.75 | 10768 | 24/24 (100.0%) |
| D0R2 | OFF | 2 | 22/24 (91.7%) | 7.25 | 11786 | 24/24 (100.0%) |

完整 V1 基线分组数据、工具错误恢复统计与可视化图表见 [docs/experiment_report.md](docs/experiment_report.md)；V2（A+B+C+D）物理真实感与 14 任务 / 6 在线场景验证详录见 [SETUP_LOG.md](SETUP_LOG.md#7-v2-物理真实感与三区公寓全面升级abcd2026-12-11)。

## 自然语言演示入口

```bash
PY=/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python

# 单条自然语言指令 + 录制 MP4 视频
$PY demos/interactive_home_agent.py \
  --instruction "从冰箱里拿出果汁放到厨房操作台上，并把冰箱门关上。" \
  --record outputs/demo_fridge.mp4

# 障碍物阻塞恢复演示
$PY demos/interactive_home_agent.py \
  --obstacle 0.0,-0.52 \
  --instruction "把玻璃杯放到餐桌上；如果过不去就改放到西边边柜上。" \
  --record outputs/demo_blocked.mp4

# 交互式 REPL (直接输入自然语言，或输入 /help 查看调试命令)
$PY demos/interactive_home_agent.py
```
