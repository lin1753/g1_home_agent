# g1_home_agent — 基于大模型 Agent 的人形机器人 MuJoCo 居家仿真系统 (V4)

面向 **100.8 m² 六区全功能真实感家居公寓**（开放式厨房 / 餐厅 / 客厅 / 主卧 / 书房 / 玄关）的纯 MuJoCo 毕业设计仿真系统：以 **宇树 G1（29-DoF）+ 双因时 Inspire DFQ 五指灵巧手** 为本体，集成 50Hz 官方强化学习步态策略 `motion.pt`、五次多项式最小急动度 + Catmull-Rom 连续样条自然动作、双肩人体工学左右手与门铰链顺手侧自动决策、16-DoF 胸前空中换手交接（`transfer_hand`）与双臂端持托盘（`Tray`）多物组合搬运、**7 处纯被动零电机**（`nu=47`）房门/抽屉/柜门/家电门物理推拉、8 种交互光效电器、三层 Embodied Agent 记忆与上下文压缩、`/goal` 长程目标审计与 `/schedule` 定时自主巡检，以及含第一人称 `head_cam` 与思维状态栏的 PiP 画中画演示输出。

## 目录结构

| 目录 | 用途 |
|---|---|
| `assets/` | 自包含静态资产（G1/Inspire STL、步态策略、LightWheel 物体、RoboCasa 电器与贴图；由 `scripts/stage_assets.py` 生成，不入 git） |
| `models/` | V4 六区大宅 MJCF 模型与场景元数据（`g1_29dof_inspire_dfq.xml`, `home_kitchen.xml`, `home_kitchen_meta.json`，`14` 物品、`18` 承载体/门、`8` 电器、`7` 纯被动门/抽屉） |
| `sim/` | 公共布局守卫、PiP 思维 HUD 渲染、`head_cam` 离屏感知、Catmull-Rom 连续样条 5/16-DoF IK 与稳态步态封装 |
| `skills/` | 12 项以机器人本体为中心的技能原语（含房间过滤 `list_objects`、人体工学手别 `pickup`/`open_container`、`transfer_hand`、`inspect_view`、`update_plan`） |
| `agent/` | 三层 Embodied 记忆与上下文压缩（`memory.py` + `GoalAuditor`）、定时例程与安全巡检（`scheduler.py`）、`/goal` & `react` 双模式主循环 |
| `eval/` | 29 任务 V4 基准（`C1–C11`）、双手人体工学消融（Ablation 1）与记忆/压缩/目标审计消融（Ablation 2）、V4 图表与报告分析脚本 |
| `docs/` | 实验报告：`experiment_report.md`（V1 96-Episode 基线，冻结）、`v3_experiment_report.md`（V3 80-Episode 消融，冻结）、`v4_experiment_report.md`（V4 待正式跑实验生成） |
| `demos/` | 自然语言交互与 `/goal`、`/schedule`、`/patrol`、`/memory`、`/transfer` REPL 演示入口 |
| `scripts/` | V4 场景构建、V2/V4 物理真实感与人体工学验证、技能/Agent 端到端测试及 V4 展示图廊生成脚本 |
| `outputs/` | 仿真截图、PiP 渲染视频、评测日志与图表（不入 git） |

## 运行环境

复用本机已验证的 MuJoCo 3.15.0 环境（见 `constraints.txt`）：
`/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python`

## V4 核心特性总览

1. **六区 `100.8 m²` 全景公寓 + 房门阻塞自适应通行**：涵盖厨房、餐厅、客厅、带全封闭门洞的主卧（`BedroomDoor` 触发 `DOOR_CLOSED_ON_PATH` 后先开门再进屋）、书房与玄关；14 个可交互物体、18 个承载体/门、7 处纯被动零电机关节（`Fridge`、`Microwave`、`Oven`、`Drawer`、`BedroomDoor`、`Wardrobe`、`NightstandDrawer`）、8 个可交互电器（`Toaster`、`CoffeeMachine`、`Faucet`、`LivingLamp`、`Dishwasher`、`Stove`、`BedroomLamp`、`DeskLamp`）。
2. **样条连续自然运动 + 人体工学手别与门向决策**：单双臂采用 Catmull-Rom 连续样条与协同张指，告别机械顿挫；依据双肩相对方位自动选择左/右手抓取（跨体率由固定右手基线的 `100%` 降至 `0%`，手部急动度降幅 `~21.7%`）；依据铰链开门方向自动选取顺手手臂拉门（`Fridge` 左开、`Microwave` 右开、`BedroomDoor` 左推开/右拉关）。
3. **胸前空中换手交接 + 托盘组合端运**：支持 `transfer_hand(right <-> left)` 胸前双臂耦合换握与 `Tray` 托盘动态多物装载端送（已在真机 `v4_3_tray_combo_living` 验证：`SandwichBread` + `GlassCup` 装入 `Tray` 后双臂稳端至客厅 `CoffeeTable`）。
4. **三层 Embodied 记忆 + `/goal` 目标审计 + `/schedule` 定时自主巡检**：[memory.py](file:///home/mikuhhn/project/g1_home_agent/agent/memory.py) 实现不压缩工作记忆黑板（`WorkingBlackboard`）、严格保护工具调用配对的滚动摘要压缩器（`RollingContextCompactor`）、跨轮次持久化记忆（`PersistentHomeMemory`）以及不泄露 Benchmark 真值的安全闭环审计器（`GoalAuditor`）。

## 快速复现与验证

```bash
PY=/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python

# Phase 1: 资产整理、V4 六区大宅场景构建与布局验证
$PY scripts/stage_assets.py
$PY scripts/build_home_scene.py
$PY scripts/verify_home_scene.py

# V2 & V4 物理真实感与人体工学专项验证 (样条/人体工学/门向/换手/托盘/电器)
$PY scripts/verify_v2_realism.py
$PY scripts/verify_v4_motion.py

# Phase 2: 12 技能层 (Suites A-F) 与 V4 展示图廊生成
$PY scripts/verify_skills.py
$PY scripts/generate_v4_showcase.py

# Phase 3: V4 Offline Mock / Scheduler 与在线大模型验证 (需配置 AGNES_API_KEY)
$PY scripts/verify_agent.py --mock
$PY scripts/verify_agent.py --live --only v4_1_ergo_door_bedroom
$PY scripts/verify_agent.py --live --schedule-live

# Phase 4: V4 29 任务物理可行性预检 & 双消融基准（默认先跑离线预检）
$PY eval/run_benchmark.py --verify-tasks --suite v4_new
$PY eval/run_benchmark.py --suite v4_new --mock --repeats 1 --workers 1 --out-dir outputs/v4_verify/mock_eval_smoke/main
$PY eval/run_benchmark.py --ablation-hand --mock --repeats 1 --workers 1 --out-dir outputs/v4_verify/mock_eval_smoke/ablation_hand
$PY eval/run_benchmark.py --ablation-memory --mock --repeats 1 --workers 1 --out-dir outputs/v4_verify/mock_eval_smoke/ablation_memory
$PY eval/analyze_results.py --v4 --in-dir outputs/v4_verify/mock_eval_smoke --report-out outputs/v4_verify/mock_eval_smoke/mock_v4_report.md

# 正式 V4 全量在线实验（待下达实验指令后执行）
# $PY eval/run_benchmark.py --suite v4_new --repeats 2 --workers 2
# $PY eval/run_benchmark.py --ablation-hand --repeats 2 --workers 2
# $PY eval/run_benchmark.py --ablation-memory --repeats 2 --workers 2
# $PY eval/analyze_results.py --v4 --in-dir outputs/eval_v4 --report-out docs/v4_experiment_report.md
```

## V4 在线真机实测与历史冻结消融汇总（`agnes-2.5-flash`）

### V4 在线真机关键验证进展（Milestone 3 已验证通过，正式 `outputs/eval_v4/` 消融实验待启动）

- `v4_1_ergo_door_bedroom`（跨门洞阻塞恢复 + 主卧台灯 + 顺手开关门）：**9 步通过**（视频：`outputs/agent_verify/v4_1_ergo_door_bedroom.mp4`）。
- `v4_2_handover_and_oven`（右手抓杯 + 胸前空中换手至左手 + 餐桌放置 + 烤箱门开关）：**9 步通过**（视频：`outputs/agent_verify/v4_2_handover_and_oven.mp4`）。
- `v4_3_tray_combo_living`（双手取面包/水杯 + 装入托盘 + 双臂端送客厅茶几）：**17 步通过**（视频：`outputs/agent_verify/v4_3_tray_combo_living.mp4`）。
- `v4_4_goal_autonomy_perturb`（`/goal` 长程规划 + 中途扰动关闭冰箱/水龙头自恢复）：**20 步通过**（视频：`outputs/agent_verify/v4_4_goal_autonomy_perturb.mp4`）。
- `bedtime_patrol`（22:30 睡前巡检调度与持久化记忆落盘）：**14 步通过**。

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

完整 V2/V3 工程演进明细见 [SETUP_LOG.md](SETUP_LOG.md)。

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
