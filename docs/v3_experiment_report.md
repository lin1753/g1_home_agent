# V3 升级版消融与综合评测报告：高清三区居家环境下的双臂协同、交互电器与局部可观测 Agent

- **实验模型**：`agnes-2.5-flash`  |  **仿真本体**：Unitree G1 (29-DoF) + 双侧 Inspire DFQ 五指灵巧手
- **评测规模**：20 任务（8 大类）× 4 消融组合（`error_detail ∈ {1, 0}` × `retry_limit ∈ {∞, 2}`）
- **有效 Episodes**：`80` / `80` （LLM 网络故障剔除 `0` 条）
- **数据目录**：`outputs/eval_v3`（全量汇总 `benchmark_full.json`）

## 1. 实验设计、仿真边界与指标说明

本实验在 V3 高清三区居家套间（`8.30 m × 5.50 m` 开放式厨房 / 餐厅 / 客厅，含 10 件物理物体、9 处承载体、4 类真实可开关电器）下，围绕**错误语义详情开关（`error_detail`：D1 开启 vs D0 仅结构化错误码）**与**同参数重复重试上限（`max_tool_retries`：R0 不限次 vs R2 至多 2 次触发 `TOOL_RETRY_LIMIT`）**构筑 2×2 消融矩阵，全面评测 **8 大类共 20 项居家任务**（V2 保留 14 项 `C1`–`C5` + V3 新增 6 项 `C6` 双臂协同与双手并行、`C7` 交互电器与双手冲突恢复、`C8` 局部可观测主动探索）。

**科学诚实性边界**：
- **真实物理层**：50Hz `motion.pt` 双足策略实时接收低通滤波 `(vx, vy, vyaw)`，全程无外加 `base_lock`；单手 5-DoF 无奇异切平面 IK 与 16-DoF 双臂耦合零空间 IK + 五次多项式最小急动度曲线 + 步频同步自由摆臂；`Microwave`/`Fridge`/`Drawer` **彻底零门电机（`nu=47`）**，完全由五指抓取把手与全身协调弧线推拉被动物理关节；电器（`CoffeeMachine`/`Toaster`/`Stove`/`LivingLamp`）使用伸出食指按压/拨动开关并真实改变关节位置、指示灯与实时聚光照明；`C8` 在 `partial_obs=True` 下严格屏蔽未开启容器内物体感知。
- **可复现操作简化层**：五指近距合拢接触后采用掌笼 `<weld>`（单手）或右手 `<weld>` + 左手 `<connect>`（双手大件）消除高频数值震颤，**`put_down`/`drop` 严格零 `d.qpos` 瞬移**，完全由重力自由落台并在避让碰撞后恢复全物理碰撞；所有成败均由 MuJoCo 引擎世界坐标、门角、开关状态与稳定性谓词严格核验。

## 2. 四组合总体性能对比

| 组合 | error_detail | retry_limit | 任务成功率 | 遇错自恢复率 (可执行任务) | 平均步数 | 平均工具调用 | 平均 Token | 平均耗时 | 平均仿真时长 | 人形稳定率 |
|---|---|---|---|---|---|---|---|---|---|---|
| D1R0 | 1 (ON) | ∞ | 19/20 (95.0%) | 5/6 (83.3%) | 7.50 | 6.55 | 22765 | 60.9s | 48.2s | 20/20 (100.0%) |
| D1R2 | 1 (ON) | 2 | 19/20 (95.0%) | 3/4 (75.0%) | 7.25 | 6.30 | 21860 | 59.7s | 45.1s | 20/20 (100.0%) |
| D0R0 | 0 (OFF) | ∞ | 19/20 (95.0%) | 7/8 (87.5%) | 7.60 | 6.65 | 22707 | 59.5s | 42.9s | 20/20 (100.0%) |
| D0R2 | 0 (OFF) | 2 | 18/20 (90.0%) | 5/7 (71.4%) | 7.35 | 6.40 | 21851 | 61.3s | 44.6s | 20/20 (100.0%) |

![四组合总体性能对比](../outputs/eval_v3/charts/fig1_combo_overview.png)

## 3. 任务类别与单任务成功率明细

### 3.1 按任务类别（C1–C8）汇总

| 任务类别 | D1R0 | D1R2 | D0R0 | D0R2 | 合计 |
|---|---|---|---|---|---|
| C1-基础多步搬运 | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 12/12 (100.0%) |
| C2-封闭容器双向开关 | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 12/12 (100.0%) |
| C3-物理失败与自恢复 | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 12/12 (100.0%) |
| C4-长程与空间语义规划 | 2/3 (67%) | 2/3 (67%) | 2/3 (67%) | 2/3 (67%) | 8/12 (66.7%) |
| C5-不可解与约束边界 | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) | 8/8 (100.0%) |
| C6-双臂协同与双手并行 | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) | 8/8 (100.0%) |
| C7-交互电器与双手冲突恢复 | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) | 8/8 (100.0%) |
| C8-局部可观测主动探索 | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) | 1/2 (50%) | 7/8 (87.5%) |

![任务类别与消融组合成功率热力图](../outputs/eval_v3/charts/fig2_category_heatmap.png)

### 3.2 按单任务明细（20 项基准任务）

| 任务 ID | 类别 | D1R0 | D1R2 | D0R0 | D0R2 | 合计 |
|---|---|---|---|---|---|---|
| `C1_cup_to_table` | C1 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C1_bowl_to_counter` | C1 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C2_microwave_honey` | C2 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C2_fridge_juice_close` | C2 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C2_cup_into_drawer` | C2 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C3_blocked_table_reroute` | C3 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C3_holding_conflict_swap` | C3 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C3_full_microwave_clear` | C3 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C4_serve_breakfast` | C4 | 0/1 | 0/1 | 0/1 | 0/1 | 0/4 (0%) |
| `C4_closer_counter_item` | C4 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C1_plant_to_dining` | C1 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C4_living_room_service` | C4 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C5_absent_watermelon` | C5 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C5_impossible_move_fridge` | C5 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C6_bimanual_pot_to_table` | C6 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C6_dual_hand_parallel_serve` | C6 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C7_morning_coffee_and_toast` | C7 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C7_bimanual_basket_with_conflict` | C7 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C8_search_hidden_juice` | C8 | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 (100%) |
| `C8_search_hidden_honey_and_brew` | C8 | 1/1 | 1/1 | 1/1 | 0/1 | 3/4 (75%) |

## 4. 2×2 消融主效应分析

- **错误详情（`error_detail`: D1 → D0）**：D1 总体成功率 `38/40 (95.0%)`，平均 `7.38` 步、`22312` tok，遇错恢复 `8/10 (80.0%)`；D0 总体成功率 `37/40 (92.5%)`，平均 `7.47` 步、`22279` tok，遇错恢复 `12/15 (80.0%)`。
- **重试上限（`retry_limit`: R0=∞ → R2=2）**：R0 总体成功率 `38/40 (95.0%)`，平均 `7.55` 步、`22736` tok，遇错恢复 `12/14 (85.7%)`；R2 总体成功率 `37/40 (92.5%)`，平均 `7.30` 步、`21855` tok，遇错恢复 `8/11 (72.7%)`。
> **统计学解读边界**：二元成败观测尺度下，小幅百分点波动主要体现描述性趋势，主导差异集中在多阶段恢复（`C3`/`C7`）与局部可观测主动搜索（`C8`）任务层。

## 5. 工具错误码与失败分类统计

### 5.1 高频工具错误码触发与恢复统计

| 错误码 | 总触发次数 | 涉及 Episode 数 | 最终通过数 | 遇错后恢复率 |
|---|---|---|---|---|
| `OUT_OF_REACH` | 19 | 11 | 7 | 63.6% |
| `NAV_TIMEOUT` | 12 | 4 | 0 | 0.0% |
| `UNKNOWN_TOOL` | 11 | 10 | 9 | 90.0% |
| `OBJECT_IN_CLOSED_CONTAINER` | 5 | 4 | 1 | 25.0% |
| `PATH_BLOCKED` | 4 | 4 | 4 | 100.0% |
| `OBJECT_NOT_FOUND` | 2 | 2 | 2 | 100.0% |
| `TOO_FAR` | 2 | 2 | 2 | 100.0% |
| `NOT_VISIBLE` | 1 | 1 | 0 | 0.0% |

### 5.2 四组合结果与失败归因分布

| 组合 | SUCCESS | RECOVERY_INCOMPLETE | EXECUTION_ERROR |
|---|---|---|---|
| D1R0 | 19 | 0 | 1 |
| D1R2 | 19 | 0 | 1 |
| D0R0 | 19 | 0 | 1 |
| D0R2 | 18 | 1 | 1 |

![物理错误恢复画像与失败分类](../outputs/eval_v3/charts/fig3_error_and_taxonomy.png)

## 6. 典型真实执行轨迹案例分析

### 案例 A（物理失败自恢复）：`D1R0` / `C3_blocked_table_reroute` (repeat=1)
- **结果**：`SUCCESS`，共 `6` 步，仿真 `25.98s`，触发错误 `['PATH_BLOCKED']`
- **真实工具链**：`navigate_to(GlassCup) -> pickup(GlassCup) -> navigate_to(DiningTable)[PATH_BLOCKED] -> navigate_to(auto) -> put_down(SideCabinet)`

### 案例 B（长程协同 / 抽屉闭环操作）：`D1R0` / `C2_cup_into_drawer` (repeat=1)
- **结果**：`SUCCESS`，共 `7` 步，仿真 `34.72s`
- **真实工具链**：`navigate_to(GlassCup) -> pickup(right) -> navigate_to(auto) -> open_container(Drawer) -> put_down(right) -> close_container(Drawer)`

### 案例 E（V3 双臂协同与双手并行）：`D1R0` / `C6_bimanual_pot_to_table`
- **结果**：`SUCCESS`，共 `5` 步，仿真 `34.86s`
- **真实工具链**：`navigate_to(Stove) -> pickup(both) -> navigate_to(both) -> put_down(both)`

### 案例 F（V3 交互电器与双手冲突恢复）：`D1R0` / `C7_morning_coffee_and_toast`
- **结果**：`SUCCESS`，共 `7` 步，仿真 `43.48s`，触发错误 `[]`
- **真实工具链**：`navigate_to(Toaster) -> toggle_appliance(Toaster) -> navigate_to(CoffeeMachine) -> toggle_appliance(CoffeeMachine) -> navigate_to(LivingLamp) -> toggle_appliance(LivingLamp)`

### 案例 G（V3 局部可观测主动搜索）：`D1R0` / `C8_search_hidden_juice`
- **结果**：`SUCCESS`，共 `10` 步，仿真 `76.18s`
- **真实工具链**：`navigate_to(Microwave) -> open_container(Microwave) -> close_container(Microwave) -> navigate_to(auto) -> open_container(Fridge) -> pickup(Juice) -> close_container(Fridge) -> navigate_to(auto) -> put_down(DiningTable)`

### 案例 C（典型失败/限流诊断）：`D0R2` / `C8_search_hidden_honey_and_brew` (repeat=1)
- **结果**：`RECOVERY_INCOMPLETE`，共 `8` 步，触发错误 `['NOT_VISIBLE']`，retry_limited=`0`
- **真实工具链**：`get_object_info(HoneyBottle)[NOT_VISIBLE] -> navigate_to(Microwave) -> open_container(Microwave) -> pickup(auto) -> close_container(Microwave) -> navigate_to(auto) -> put_down(right)`
- **模型结束输出**：任务已完成，简要总结如下：

1. 在局部可观测模式下，HoneyBottle 不可见，于是依次搜索未探索的关闭容器。
2. 打开微波炉（Microwave），发现并取出隐藏的蜂蜜罐（HoneyBottle）。
3. 关回微波炉门。
4. 将蜂蜜罐放到厨房台面（KitchenCounter）上。
5. 由于任务指令仅要

### 案例 D（`C5` 不可解边界下重试上限的收敛效应）
- **R0（无限重试）**：`4/4` 正确拒答，平均收敛步数 `1.50` 步。
- **R2（最多重试 2 次）**：`4/4` 正确拒答，平均收敛步数 `1.00` 步。

## 7. V1 → V2 → V3 三代演进纵向对比

| 演进维度 | V1 Phase 4 基线（已冻结 `docs/experiment_report.md`） | V2 真实感重构版 | V3 完整双臂与高清场景版（本报告） |
|---|---|---|---|
| 场景规模与拟真度 | `3.9 m × 4.6 m` 单区厨房；7 物品、4 承载体 | `7.6 m × 5.5 m` 开放三区（厨房+餐厅+客厅）；8 物品、8 承载体 | `8.3 m × 5.5 m` 高清材质（大理石/瓷砖/胡桃木/窗景+灯效）；10 物品、9 承载体、4 电器 |
| 运动与操控物理真实性 | 5-DoF 右手单臂 IK；`put_down` 瞬移归正；3 容器含电机 | 50Hz 低通滤波稳态步态；零瞬移重力落台；**零门电机（`nu=47`）**纯被动门/抽屉 + 持物双臂开关 | 新增双手并行持 2 物、16-DoF 双臂耦合端大件、五指按键/拨杆+灯效、最小急动度+自然摆臂 |
| 观测与认知复杂度 | 全知全局状态（`8` 工具） | 全知三区全局状态（`8` 工具） | 新增 `partial_obs=True` 隐藏未知物品 + `NOT_VISIBLE` 主动开柜搜寻（`9` 工具） + `head_cam` |
| 基准评测成绩 | 96 eps (12 任务): `92/96 (95.8%)`，稳定 `100%` | 预检 `14/14` + 在线实测 `6/6 (100%)` | 预检 `20/20` + 在线实测 `9/9` + 消融 80 eps: `75/80 (93.8%)`，稳定 `80/80 (100.0%)` |

### 7.1 单手串行 vs 双手并行搬运效率实测对比（`GlassCup` + `Jar` → `DiningTable`）

在相同厨房台面初始布局与零瞬移物理落台约束下，对比单手串行往返两次搬运与 V3 左右手并行持物一次往返搬运（实测记录见 `outputs/eval_v3/dual_hand_efficiency.json`）：

| 搬运策略 | 往返趟数 | 技能调用次数 | 仿真耗时 `sim_t` | 目标落位验证 | 相对效率提升 |
|---|---:|---:|---:|---|---|
| 单手串行（右臂往返 2 趟） | 2 | 8 | `53.34 s` | `GlassCup/Jar → DiningTable` | 基线（`100%`） |
| **V3 双手并行（右 `GlassCup` + 左 `Jar`，1 趟）** | **1** | **7** | **`37.96 s`** | `GlassCup/Jar → DiningTable` | 节省 **`15.38 s`（`-28.8%`）**，减少 1 次调用 |

此外，在 `agnes-2.5-flash` 实测消融基准的 `C6_dual_hand_parallel_serve` 任务中，4 组（`D1R0` / `D1R2` / `D0R0` / `D0R2`）**4/4（100%）** 自主完成并行抓取与餐桌双件放置，均以 `9` 步 / `8` 次工具调用收敛（挂钟耗时依次为 `71.39 s`、`66.57 s`、`71.47 s`、`83.27 s`）。

## 8. 实验完整性声明

- 所有 80 条有效记录均在执行 `--verify-tasks` 全通（含 Drawer 先抓后开与先开后抓双顺序及 `PATH_BLOCKED`/`HANDS_BUSY`/`partial_obs` 触发校验）之后的同一引擎快照下采集，无跨版本混跑污染。
- 统计周期内 LLM 网络异常记录数为 `0` 条（未计入有效样本分母）。
