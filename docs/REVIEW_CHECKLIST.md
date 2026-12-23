# `g1_home_agent` V5.2 独立代码 Review 清单（面向 Neon Reviewer）

> 本清单用于协助另一位独立 Reviewer（Neon）对 `v5-vision` 分支当前完整实现（V4.2 基线 + V5.0/V5.1/V5.2 视觉闭环与快慢双系统）进行系统、严格、可复现的审查。请重点抓 **真实 Bug、科学诚实性/GT 泄露隐患、状态不一致边界与正式论文评测阻塞项**。

---

## 0. Review 范围、分支与环境约束

- **仓库路径**：`/home/mikuhhn/project/g1_home_agent`
- **目标分支**：`v5-vision`（远端：`origin/v5-vision`）
- **关键提交链路**：
  - `494c985`（V4.2 基线：纯物理水平托盘、自然屈肘、零穿模场景）
  - `55495bb`（V5.0：RGB-D + GroundingDINO-Tiny + Agnes VLM SoM 闭环）
  - `31deea0`（V5.1：YOLOE-11s-seg 掩码反投影、四维动态语义地图、自主巡检与冰箱放物对齐修复）
  - `d1da36a`（V5.2：快慢双系统持续监控与异常唤醒）
- **运行环境约束**：
  - 主仿真 venv（**严禁修改**）：`/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python`（`mujoco==3.15.0`, `torch==2.14.1+cpu`）
  - 独立视觉 GPU venv：`/home/mikuhhn/project/g1_home_agent/.venv-vision/bin/python`（RTX 4060 CUDA FP16，`yoloe-11s-seg.pt`、`mobileclip_blt.ts` 位于 `.venv-vision/weights/`）
  - **禁止同时启动两个 MuJoCo EGL 进程**（串行执行）。
  - 不要修改已冻结的历史实验报告：`docs/experiment_report.md`、`docs/v3_experiment_report.md`，也不要把本地 `docs/*.docx` 纳入 git。

---

## 1. [P0] 科学诚实性与零真值（GT）泄露审计

请逐项核查以下路径，确认 `perception_mode in ("vision", "vision_no_vlm")` 下没有任何可移动物体真值泄露给 Agent/VLM：

- [ ] **初始 Prompt 与工作记忆**：检查 [agent/agent_loop.py](file:///home/mikuhhn/project/g1_home_agent/agent/agent_loop.py)（`init_ctx` 构造）与 [agent/memory.py](file:///home/mikuhhn/project/g1_home_agent/agent/memory.py)（`WorkingBlackboard.init_from_sim`），确认视觉模式下不读取任何 `sim.object_pos()`、`sim.infer_object_receptacle()`、容器开关或电器真值；仅返回静态家具 AABB 先验（一次性 SLAM 建图等价物）。
- [ ] **技能层隔离**：检查 [skills/home_skills.py](file:///home/mikuhhn/project/g1_home_agent/skills/home_skills.py) 中 `list_objects`、`get_object_info`、`navigate_to`、`pickup`、`put_down`、`scan_view`、`inspect_view` 在 `_is_vision_mode(sim)` 分支下的全部返回字段与错误提示，确认无 `revealed_objects` / GT 坐标 / 未观测物体名泄露。
- [ ] **注意核查 `_toggle_container`**：确认 `open_container` 在 `already_open`（行 ~624–626）或 `vision` 模式下不会意外返回 GT `revealed_objects`！
- [ ] **遥测隔离**：检查 [vision/vision_map.py](file:///home/mikuhhn/project/g1_home_agent/vision/vision_map.py) 中 `eval_gt_provider` 是否严格只写入 `_eval_err_samples` 且绝不进入 `summary_list()`、`get_entry()`、`get_anomalies()` 或任何工具返回值。
- [ ] **MuJoCo 渲染隔离**：检查 [sim/g1_sim.py](file:///home/mikuhhn/project/g1_home_agent/sim/g1_sim.py) 的 `render_head_cam_rgbd()` 与 `render_head_cam_depth_only()`，确认仅输出 RGB + 米制 Float32 Depth + 内外参，绝不使用 segmentation mask。
- [ ] **物理简化透明度**：核对 `<weld>` 掌笼附着、`<connect>` 门把手拉动、抓取/放置期间临时碰撞屏蔽（`_set_obj_collision`）是否在文档与报告中如实披露，无 `base_lock` 固定底盘或物体瞬移（`d.qpos` teleport）。

---

## 2. [P0/P1] V5.0–V5.2 视觉感知与快慢双系统审查

- [ ] **IPC 子进程生命周期与图像通道**：审查 [vision/detector_client.py](file:///home/mikuhhn/project/g1_home_agent/vision/detector_client.py)、[vision/detector_worker.py](file:///home/mikuhhn/project/g1_home_agent/vision/detector_worker.py)、[vision/yoloe_worker.py](file:///home/mikuhhn/project/g1_home_agent/vision/yoloe_worker.py)：
  - 检查 RGB→BGR 转换（`yoloe_worker.py`）、`zlib+b64` 裁剪掩码编解码、异常退出兜底与 `close()` 清理。
  - 核查 `detector_client.py` 的 `PER_CLASS_MIN_SCORE` vs `YOLOE_PER_CLASS_MIN_SCORE` 和默认 `box_threshold`（`0.14` vs `0.22`）传参链路是否一致。
- [ ] **掩码级 3D 反投影与低 `z` 补偿**：审查 [vision/grounding_3d.py](file:///home/mikuhhn/project/g1_home_agent/vision/grounding_3d.py)：
  - `_erode_bool_1px` 是否可能在小掩码上丢弃过半像素或越界。
  - 地面/倒伏物体 `p_surf[2] < 0.16` 水平补偿与 `z >= 0.062` 钳制是否会对正常矮物（如 `SandwichBread` / `Tray`）产生偏差。
- [ ] **动态 `VisionMap` 状态不变量与边界**：审查 [vision/vision_map.py](file:///home/mikuhhn/project/g1_home_agent/vision/vision_map.py)：
  - Depth Ray Free-space Carving（`d_obs > zc + 0.16` 单帧 `depth_freed` 标 `stale`）与近距遮挡（`d_obs < zc - 0.16` 跳过）。
  - **重点审查 `vlm_rebound_from` 锁定边界**：如果 VLM 某次把背景误检或错误物体 `som_id=k` 错绑到 `Kettle`，它会被锁定（`obs_count=3` 且跳过 `jump > 0.32` 覆盖），请检查：当 `pickup` 连续失败 2 次 `OUT_OF_REACH` 或射线清空 `depth_freed` 时，该锁能否可靠解除？
  - `UnknownSurface` 过滤（`z > 1.55` 跳过、`location_status="normal"`）与 `tipped_over` 类别/距离限制是否合理。
  - 3D 空间互斥（VLM `0.18 m` / 普通 `0.14 m`）与多视角物体持久性门控（`obs_count >= 2`、`conf >= 0.50`）是否存在死锁或误压制真实近邻物体（如紧挨着的 `GlassCup` 和 `Jar`）。
- [ ] **System 1 实时回调与零冗余渲染**：审查 [sim/video_recorder.py](file:///home/mikuhhn/project/g1_home_agent/sim/video_recorder.py) 与 [sim/g1_sim.py](file:///home/mikuhhn/project/g1_home_agent/sim/g1_sim.py)：
  - `set_live_vision_callback` 在 `pip` 模式下切换绑定/解绑时是否正确释放并重建 `_head_renderer`。
  - `on_live_head_rgb` 先更新 overlay 再执行 `_compose_pip` 是否做到同帧零滞后；`head_rgb_raw` 缩放到 PiP 尺寸的开销与色彩是否正常。
  - 排查 `render_head_cam_depth_only` 与 `VideoRecorder._head_renderer` 共存时的 EGL 上下文稳定性。
  - 检查 `on_sim_tick_headless`（无录制器）下的频控与异常吞吐（`try/except` 是否掩盖了真实 bug）。
- [ ] **System 2 安全中断与 `som_id` 1-to-1 一致性**：审查 [agent/agent_loop.py](file:///home/mikuhhn/project/g1_home_agent/agent/agent_loop.py)：
  - 当 `execute_tool` 返回的 `result` 已带 `image_b64`（如 `scan_view`），同时又弹出 `P1_FLOOR_DROP` 的 `sys1_alerts` 时，`image_b64` 与 `sim.vision_map.set_last_som(top_al["detections_3d"])` 是否严格同步切换，确保发给 VLM 的图和 `last_som_detections` 一一对应。
  - 检查 `pop_pending_alerts()` 后若当步 `tool_name="update_plan"` 或触发 `TOOL_RETRY_LIMIT`，告警图像是否仍完整送达 VLM。
  - 检查 `out_of_reach` 自动否决冷却（`add_veto_spot(..., ttl_s=60.0)`）的计数逻辑（当前 `oor_cnt = 1 + sum(...)`，确认未把当前步重复计入或漏计）。
  - 检查 `SYSTEM_PROMPT_VISION` 中新增的外观速查表（`红黑锥形水壶=Kettle` 等）是否引入了任何不当位置先验。

---

## 3. [P1] 全身控制、人体工学与操作鲁棒性审查

- [ ] **冰箱相关修改**：审查 [sim/g1_sim.py](file:///home/mikuhhn/project/g1_home_agent/sim/g1_sim.py) 的：
  - `execute_put_down` 中 `Fridge.open_dock_pose` 对位 + `continuous=(not in_cavity)`；
  - `_execute_container_impl` 中 `Fridge` 开门前对正（`dock_pose`）与开门后持物绕门扇安全回位弧线 `[(2.70, 1.12), (2.32, 1.26), (dx_d, dy_d)]`。
- [ ] **技能层防卡死守卫**：审查 [skills/home_skills.py](file:///home/mikuhhn/project/g1_home_agent/skills/home_skills.py)：
  - 闭门态持物导航 `Fridge` 时 `gy = min(float(gy), 1.35)`；
  - 右手持物请求 `open_container('Fridge')` 返回 `HANDS_BUSY`（请核查如果 `sim.held['left']` 持物且右手空闲拉右摆门，或指定 `hand='left'`/`'right'` 时行为是否一致）。
  - `pickup` 地面物体近距平视未刷新时低头 `0.24 rad` 视觉伺服重瞄，确认 `finally` 必然回正腰部且保留另一手持物姿态。
  - `navigate_to(..., som_id=k)` 锁定后跳过 `_quick_vision_refresh` 并返回 `target_3d_locked=True`。
- [ ] **V4.2 核心无回归**：静立支撑、深蹲拾取、水平托盘端运、7 处被动零电机门/抽屉（`nu=47`）无退化。

---

## 4. [P1] Agent 记忆、压缩、审计与调度审查

- [ ] **`WorkingBlackboard`**：审查 [agent/memory.py](file:///home/mikuhhn/project/g1_home_agent/agent/memory.py) 中 `add_system1_alert`、`update_from_tool_step` 对 `OBJECT_MOVED_VISUAL`/`depth_freed`/`P2_MISPLACED` 的去重与 8 条上限截断策略。
- [ ] **`RollingContextCompactor`**：确认 `(assistant[tool_use], user[tool_result])` 成对边界在任何裁剪下不被破坏，且 `max_recent_images=2` 正确折叠旧图像同时保留文字。
- [ ] **`GoalAuditor`**：确认未偷窥 GT 谓词；核查在 `vision` 模式下 `pending_vlm_alerts` 阻塞退出是否可能导致无止境拦截（`max_rejections` 上限兜底）。
- [ ] **`HomeScheduler`**：审查 [agent/scheduler.py](file:///home/mikuhhn/project/g1_home_agent/agent/scheduler.py) 中 `drop_to_floor`、`AUTONOMOUS_TIDY_ROUTINE` 及 `continuous_vision` 透传。
- [ ] **Token 与错误统计**：审查 [agent/llm_client.py](file:///home/mikuhhn/project/g1_home_agent/agent/llm_client.py) 中 `OpenAILLMClient` 图像消息转换、`usage.image_tokens` 统计与超时/代理错误处理。

---

## 5. 已知薄弱点与正式实验前缺口（请 Reviewer 重点评估）

1. **`eval/run_benchmark.py` 尚未接通 V5.1/V5.2 消融**：
   - `--vision-backend` 目前 choices 仅含 `["grounding_dino", "mock"]`（缺少 `"yoloe_seg"`），且未支持 `--continuous-vision` 开关与 `V0_ORACLE` vs `V1_VISION_NO_VLM` vs `V2_VISION_NODE` vs `V3_FAST_SLOW_DUAL` 完整对照组合。
   - `eval/analyze_results.py` 需新增 V5.2 遥测列（`sys1_overlay_frames`、`sys1_3d_frames`、`sys1_alerts_triggered`、`vlm_call_ratio`、`avg_latency_ms`）。
2. **`VisionMap.eval_metrics()` 误差指标混淆语义错标与 3D 定位误差**：
   - 当前将跨类误标（如地面误标为 `SoapDispenser` 与台面真实 `SoapDispenser` 相距 `2.8 m`）直接计入 `mean_3d_err_cm` / `median_3d_err_cm`，导致 `v5_4` 出现 `near_1m_median_3d_err_cm=34.95 cm`。建议在正式论文评测中拆分：**TP 定位 3D 误差（cm）** 与 **语义错标率 / 误检率**。
3. **`demos/interactive_home_agent.py` CLI 缺口**：尚未暴露 `--perception-mode`、`--vision-backend`、`--continuous-vision` 参数。
4. **`v5_4_autonomous_tidy_patrol` 步数预算偏紧**：实机已做到 4/5 谓词通过并抵达餐桌 `Juice`，但 `max_steps=24` 在完成关冰箱门、捡回地面 `Kettle`、核查 `Microwave` 与放弃幽灵 `SoapDispenser` 后正好用尽。
5. **`on_sim_tick_headless()` 实测缺失**：无 `VideoRecorder` 批量评测模式下，每 `0.35 s` 触发一次完整 `render_head_cam_rgbd`（`~350 ms` EGL 渲染 + `~35 ms` YOLOE）的真实 wall-time 开销尚需基准压测评估。
6. **场景主视角相机偶发墙体/冰箱遮挡**：`v5_4_autonomous_tidy_patrol_k3.png` 等个别帧第三人称跟随相机略微掠过冰箱门外缘（不影响右上角 PiP 头部视野与物理控制）。
7. **历史 `outputs/eval_v4/` 与 `docs/v4_experiment_report.md` 尚未正式跑数**：按用户约定，等 Review 收敛并确认后再启动论文正式定量基准实验。

---

## 6. 建议 Reviewer 执行的复现命令与输出模板

### 复现验证命令（串行执行）

```bash
PY=/home/mikuhhn/project/g1_humanoid/.venv-g1/bin/python

# 1. 代码差异快速浏览
git -C /home/mikuhhn/project/g1_home_agent log --oneline 494c985..HEAD
git -C /home/mikuhhn/project/g1_home_agent diff --stat 494c985..HEAD

# 2. V5.0–V5.2 离线视觉闭环单测 (预期 11/11 PASS)
$PY /home/mikuhhn/project/g1_home_agent/scripts/verify_vision_agent.py

# 3. V4.2 核心回归 (预期 Mocks 1-5 PASS)
$PY /home/mikuhhn/project/g1_home_agent/scripts/verify_agent.py --mock

# 4. 可选：13 视角双后端复测 / V4.2 动作回归 (耗时较长)
$PY /home/mikuhhn/project/g1_home_agent/scripts/verify_vision_perception.py --compare
$PY /home/mikuhhn/project/g1_home_agent/scripts/verify_v4_motion.py

# 5. 可选：V5 视觉消融 Mock 冒烟
$PY /home/mikuhhn/project/g1_home_agent/eval/run_benchmark.py --ablation-vision --mock
```

### 建议 Review 结论输出模板

```markdown
## Review Verdict: [GO / GO WITH FIXES / NO-GO]

### P0 (阻塞正式实验 / GT 泄露 / 严重 Bug)
- [文件:行号] 问题描述 / 复现条件 / 建议修复

### P1 (可靠性 / 指标科学性 / 明显边界问题)
- [文件:行号] 问题描述 / 影响范围 / 建议修复

### P2 (工程整洁 / 文档 / 演示体验优化)
- [文件:行号] 建议内容

### Verified Checks
- 已执行的命令与退出码/关键输出摘要
```
