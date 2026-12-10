# g1_home_agent — 基于大模型 Agent 的人形机器人 MuJoCo 居家仿真系统

面向居家厨房/客厅场景的纯仿真毕业设计系统：以 **宇树 G1（29-DoF）+ 因时 Inspire DFQ 五指灵巧手** 为本体，集成官方 12 关节双足步态策略 `motion.pt`、MuJoCo 可交互铰链/滑轨容器（`Microwave`、`Fridge`、`SideCabinet/Drawer`）与 LightWheel 居家日用物体，为后续技能层（导航 / IK 操作 / 容器开关 / 结构化错误码）与大模型 Agent 多步规划及失败恢复提供自包含仿真环境。

## 目录结构

| 目录 | 用途 |
|---|---|
| `assets/` | 自包含静态资产（G1/Inspire STL、步态策略、LightWheel 物体、RoboCasa 电器与贴图；由 `scripts/stage_assets.py` 生成，不入 git） |
| `models/` | 装配完成的 MuJoCo MJCF 模型与场景元数据（`g1_29dof_inspire_dfq.xml`, `home_kitchen.xml`, `home_kitchen_meta.json`） |
| `sim/` | 公共工具、布局守卫、离屏渲染与步态/物理封装 |
| `skills/` | 人形机器人高层技能模块（导航、感知、拾取/放置、开关容器） |
| `agent/` | 大模型 Agent 主循环与 function calling 工具模式 |
| `eval/` | Phase 4 12 任务基准、并行可续跑 2×2 消融评测与 PIL 图表/报告生成 |
| `docs/` | 论文级实验报告（`docs/experiment_report.md`） |
| `demos/` | 自然语言交互演示与视频生成脚本 |
| `scripts/` | 资产准备、场景构建与物理/视觉验证脚本 |
| `outputs/` | 验证截图、渲染视频与实验评测日志（不入 git） |

## 运行环境

复用本机已验证的 MuJoCo 3.15.0 环境（见 `constraints.txt`）：
`/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python`

## 快速复现

```bash
PY=/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python

# Phase 1: 资产整理与场景构建
$PY scripts/stage_assets.py
$PY scripts/build_home_scene.py
$PY scripts/verify_home_scene.py

# Phase 2: 技能层与搬运链验证
$PY scripts/verify_skills.py

# Phase 3: Agent 离线回归 & 在线大模型端到端验证 (需设置 AGNES_API_KEY)
$PY scripts/verify_agent.py --mock
$PY scripts/verify_agent.py --live

# Phase 4: 12 任务可行性预检、96-Episode 2×2 消融评测与实验报告生成
$PY eval/run_benchmark.py --verify-tasks
$PY eval/run_benchmark.py --mock --repeats 1 --out-dir outputs/eval_mock_smoke
$PY eval/run_benchmark.py --repeats 2 --workers 2 --out-dir outputs/eval_stage4
$PY eval/analyze_results.py --in-dir outputs/eval_stage4 --report-out docs/experiment_report.md
```

## Phase 4 消融实验汇总（96 Episodes，`agnes-2.5-flash`）

| 组合 | error_detail | retry_limit | 任务成功率 | 平均步数 | 平均 Token | 人形稳定率 |
|---|---|---|---|---|---|---|
| D1R0 | ON | ∞ | 23/24 (95.8%) | 6.96 | 11273 | 24/24 (100.0%) |
| D1R2 | ON | 2 | 23/24 (95.8%) | 6.96 | 11361 | 24/24 (100.0%) |
| D0R0 | OFF | ∞ | 24/24 (100.0%) | 6.75 | 10768 | 24/24 (100.0%) |
| D0R2 | OFF | 2 | 22/24 (91.7%) | 7.25 | 11786 | 24/24 (100.0%) |

完整分组数据、工具错误恢复统计与可视化图表见 [docs/experiment_report.md](docs/experiment_report.md)。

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
