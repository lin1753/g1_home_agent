#!/usr/bin/env python
"""vision/vision_map.py — V5 跨帧持久 3D 语义地图 VisionMap 与统一 RGB-D 感知管道 VisionPipeline。"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from sim.nav_planner import get_room_name
from vision.detector_client import OpenVocabDetectorClient
from vision.grounding_3d import backproject_frame_detections
from vision.lexicon import (
    DEFAULT_OBJECT_HOMES,
    OBJECT_CN_NAME,
    OBJECT_UPRIGHT_HEIGHT_HINT,
)
from vision.som_annotator import annotate_som_image


class VisionMap:
    """跨帧持久 3D 语义物体地图（空间实例 Track 表 + 全局单调递增 som_id，严格只消费相机观测与固定家具 AABB 先验）。"""

    def __init__(
        self,
        meta: Dict[str, Any],
        home_memory: Optional[Any] = None,
        floor_min_score: float = 0.40,
        som_registry_cap: int = 64,
    ):
        self.meta = meta
        self.home_memory = home_memory
        self.floor_min_score = float(floor_min_score)
        self.som_registry_cap = max(16, int(som_registry_cap))
        self.objects: Dict[str, Dict[str, Any]] = {}
        self.tracks: Dict[str, Dict[str, Any]] = {}
        self._track_seq: int = 0
        self._pending_moves: Dict[str, Dict[str, Any]] = {}
        self.events: List[Dict[str, Any]] = []
        self.scanned_rooms: set = set()
        self.scanned_views: int = 0
        self._som_seq: int = 0
        self.som_registry: Dict[int, Dict[str, Any]] = {}
        self.last_som_detections: Dict[int, Dict[str, Any]] = {}
        # 仅用于离线评估报表的真值误差遥测（绝不返回给 Agent/Prompt！）
        self._eval_err_samples: List[Dict[str, Any]] = []
        self._eval_latencies_ms: List[float] = []
        self._eval_total_frames: int = 0
        self._eval_tool_frames: int = 0
        self._eval_vlm_images_sent: int = 0
        self._eval_sys1_overlay_frames: int = 0
        self._eval_sys1_3d_frames: int = 0
        self._eval_sys1_alerts_triggered: int = 0
        self._eval_sys1_errors: int = 0

    def reset(self) -> None:
        self.objects = {}
        self.tracks = {}
        self._track_seq = 0
        self._pending_moves = {}
        self.events = []
        self.scanned_rooms = set()
        self.scanned_views = 0
        self._som_seq = 0
        self.som_registry = {}
        self.last_som_detections = {}
        self._eval_err_samples = []
        self._eval_latencies_ms = []
        self._eval_total_frames = 0
        self._eval_tool_frames = 0
        self._eval_vlm_images_sent = 0
        self._eval_sys1_overlay_frames = 0
        self._eval_sys1_3d_frames = 0
        self._eval_sys1_alerts_triggered = 0
        self._eval_sys1_errors = 0

    def attach_home_memory(self, home_memory: Optional[Any]) -> None:
        self.home_memory = home_memory

    def _expected_homes(self, obj_name: str) -> List[str]:
        homes = list(DEFAULT_OBJECT_HOMES.get(obj_name, ["KitchenCounter"]))
        mem = self.home_memory
        if mem is not None and hasattr(mem, "data"):
            mem_loc = (mem.data.get("object_home_locations") or {}).get(obj_name)
            if isinstance(mem_loc, str) and mem_loc in self.meta.get("receptacles", {}):
                if mem_loc not in homes:
                    homes.insert(0, mem_loc)
        return homes

    def _compute_semantic_state(self, entry: Dict[str, Any]) -> Dict[str, str]:
        """计算四维物体语义状态：pose_state / expected_home / location_status / anomaly_reason。"""
        cn = str(entry["name"])
        rec = str(entry.get("est_receptacle") or "Floor")
        pos = np.asarray(entry["est_pos"], dtype=float)
        cn_lbl = OBJECT_CN_NAME.get(cn, cn)
        homes = self._expected_homes(cn)
        exp_home = homes[0]

        if rec == "HeldByRobot":
            return {
                "pose_state": "held",
                "expected_home": exp_home,
                "location_status": "held",
                "anomaly_reason": "",
            }

        rec_meta = self.meta.get("receptacles", {}).get(rec) or {}
        if rec == "Floor" and float(pos[2]) < 0.24:
            pose_state = "fallen_on_floor"
            return {
                "pose_state": pose_state,
                "expected_home": exp_home,
                "location_status": "anomaly_floor",
                "anomaly_reason": f"{cn_lbl}掉落在地面({entry.get('est_room')})，应捡起放回 {exp_home}",
            }

        if rec == "UnknownSurface":
            return {
                "pose_state": "upright",
                "expected_home": exp_home,
                "location_status": "normal",
                "anomaly_reason": "",
            }

        if rec_meta.get("openable"):
            pose_state = "inside_container"
        else:
            upright_h = float(OBJECT_UPRIGHT_HEIGHT_HINT.get(cn, 0.14))
            est_h = entry.get("est_height_m")
            est_span = entry.get("est_span_m") or entry.get("est_width_m")
            last_d = float(entry.get("last_dist_m", 9.9))
            if (
                cn in ("Kettle", "Juice", "HoneyBottle", "GlassCup", "Pitcher", "Jar")
                and last_d < 1.35
                and est_h is not None
                and upright_h >= 0.12
                and 0.01 < float(est_h) < 0.58 * upright_h
                and est_span is not None
                and float(est_span) > 1.35 * float(est_h)
            ):
                pose_state = "tipped_over"
            else:
                pose_state = "upright"

        if rec in homes:
            loc_status = "normal"
            reason = ""
        else:
            loc_status = "misplaced"
            reason = f"{cn_lbl}当前错放在 {rec}，按生活常识应归位至 {exp_home}"
        return {
            "pose_state": pose_state,
            "expected_home": exp_home,
            "location_status": loc_status,
            "anomaly_reason": reason,
        }

    def _refresh_state_fields(self, entry: Dict[str, Any]) -> None:
        entry.update(self._compute_semantic_state(entry))

    def get_anomalies(self) -> List[Dict[str, Any]]:
        """返回当前视觉地图中按优先级排序的物体异常（P1 地面跌落 > P2 错放归位）。"""
        items: List[Dict[str, Any]] = []
        for cn, e in self.objects.items():
            if e.get("stale") or e.get("est_receptacle") == "HeldByRobot":
                continue
            self._refresh_state_fields(e)
            ls = e.get("location_status")
            conf = float(e.get("confidence", 0.0))
            obs_n = int(e.get("obs_count", 0))
            if ls == "anomaly_floor":
                if self._inside_furniture_footprint(float(e["est_pos"][0]), float(e["est_pos"][1])):
                    continue
                floor_thr = min(float(self.floor_min_score), 0.45)
                if conf < floor_thr and obs_n < 2:
                    continue
                items.append({
                    "priority": "P1_FLOOR_DROP",
                    "object": cn,
                    "current_location": e.get("est_receptacle"),
                    "room": e.get("est_room"),
                    "pose_state": e.get("pose_state"),
                    "expected_home": e.get("expected_home"),
                    "reason": e.get("anomaly_reason"),
                })
            elif ls == "misplaced":
                if conf < 0.46:
                    continue
                items.append({
                    "priority": "P2_MISPLACED",
                    "object": cn,
                    "current_location": e.get("est_receptacle"),
                    "room": e.get("est_room"),
                    "pose_state": e.get("pose_state"),
                    "expected_home": e.get("expected_home"),
                    "reason": e.get("anomaly_reason"),
                })
        items.sort(key=lambda x: (0 if x["priority"] == "P1_FLOOR_DROP" else 1, x["object"]))
        return items

    def _find_or_create_track(
        self,
        pos_3d: np.ndarray,
        label: str = "",
        score: float = 0.0,
        step: int = 0,
        radius: float = 0.16,
    ) -> Dict[str, Any]:
        """底层类别无关空间实例 Track 聚类：将物理实体存在性与上层 YOLO 语义标签解耦。"""
        p = np.asarray(pos_3d, dtype=float)
        best_tr: Optional[Dict[str, Any]] = None
        best_d = float(radius)
        for tr in self.tracks.values():
            if tr.get("stale"):
                continue
            d = float(np.linalg.norm(p - np.asarray(tr["pos"], dtype=float)))
            if d <= best_d:
                best_d = d
                best_tr = tr
        if best_tr is None:
            self._track_seq += 1
            tid = f"trk_{self._track_seq}"
            best_tr = {
                "track_id": tid,
                "pos": p.copy(),
                "yolo_votes": {},
                "vlm_label": None,
                "last_seen_step": int(step),
                "stale": False,
            }
            self.tracks[tid] = best_tr
        else:
            best_tr["pos"] = 0.6 * np.asarray(best_tr["pos"], dtype=float) + 0.4 * p
            best_tr["last_seen_step"] = int(step)
            best_tr["stale"] = False
        if label:
            votes = best_tr["yolo_votes"]
            votes[label] = round(float(votes.get(label, 0.0)) + max(float(score), 0.05), 3)
        return best_tr

    def _clear_vlm_lock(self, entry: Dict[str, Any]) -> None:
        """原子清除条目及关联 Track 的 VLM 锁定标记，防止过期/拾起后永久毒化后续检测。"""
        entry.pop("vlm_rebound_from", None)
        entry.pop("vlm_confirmed", None)
        tid = entry.get("track_id")
        if tid and tid in self.tracks:
            if self.tracks[tid].get("vlm_label") == entry.get("name"):
                self.tracks[tid]["vlm_label"] = None

    def invalidate_object(self, obj_name: str, clear_lock: bool = True) -> Optional[Dict[str, Any]]:
        """将物体标记为过期并可选原子释放其 VLM 锁与 Track 占位（用于抓空/否决）。"""
        entry = self.objects.get(str(obj_name))
        if entry is None:
            return None
        entry["stale"] = True
        tid = entry.get("track_id")
        if clear_lock:
            self._clear_vlm_lock(entry)
        if tid and tid in self.tracks:
            still_bound = any(
                (k != str(obj_name)) and (not oe.get("stale")) and oe.get("track_id") == tid
                for k, oe in self.objects.items()
            )
            if not still_bound:
                self.tracks[tid]["stale"] = True
        return entry

    def register_som_frame(
        self,
        detections_3d: List[Dict[str, Any]],
        assign_new_ids: bool = True,
        step: int = 0,
        update_last_som: bool = True,
    ) -> List[Dict[str, Any]]:
        """为本帧检测分配单回合单调递增全局 som_id，关联空间 track_id 并写入环形 som_registry。"""
        cur_frame_map: Dict[int, Dict[str, Any]] = {}
        for det in detections_3d:
            if assign_new_ids or "som_id" not in det or det.get("som_id") is None:
                self._som_seq += 1
                sid = self._som_seq
                det["som_id"] = sid
            else:
                sid = int(det["som_id"])
                if sid > self._som_seq:
                    self._som_seq = sid
            if "pos_3d" in det and det["pos_3d"] is not None:
                tr = self._find_or_create_track(
                    np.asarray(det["pos_3d"], dtype=float),
                    label=str(det.get("canon_name") or det.get("label") or ""),
                    score=float(det.get("score", 0.0)),
                    step=step,
                    radius=0.16,
                )
                det["track_id"] = tr["track_id"]
            cp = dict(det)
            self.som_registry[sid] = cp
            cur_frame_map[sid] = cp
        while len(self.som_registry) > self.som_registry_cap:
            oldest_key = next(iter(self.som_registry))
            self.som_registry.pop(oldest_key, None)
        if update_last_som:
            self.last_som_detections = cur_frame_map
        return detections_3d

    def set_last_som(self, detections_3d: List[Dict[str, Any]]) -> None:
        """兼容接口：将发给 VLM 观看的最新 SoM 检测写入全局环形 som_registry 与 last_som_detections。"""
        self.register_som_frame(detections_3d, assign_new_ids=False)

    def _inside_furniture_footprint(self, x: float, y: float, margin: float = 0.03) -> bool:
        """判断水平点 (x, y) 是否落在固定家具/冰箱/橱柜的占地投影内（防低位隔板/橱柜脚误报掉地）。"""
        for rec in self.meta.get("receptacles", {}).values():
            if rec.get("is_room_door"):
                continue
            ax0, ax1, ay0, ay1, _, _ = [float(v) for v in rec["aabb"]]
            if (ax0 - margin) <= x <= (ax1 + margin) and (ay0 - margin) <= y <= (ay1 + margin):
                return True
        return False

    def bind_som_target(self, som_id: int, object_name: str, step: int = 0) -> Optional[Dict[str, Any]]:
        """供 Agnes VLM 通过全局 SoM 编号 [k] 纠正误分类标签，直接将该框的 RGB-D 3D 坐标与 Track 绑定至目标物体名。"""
        sid = int(som_id)
        det = self.som_registry.get(sid) or self.last_som_detections.get(sid)
        if det is None:
            return None
        pos_3d = np.asarray(det["pos_3d"], dtype=float)
        rec_new = self.infer_receptacle_from_pos(pos_3d)
        rm_new = get_room_name(self.meta, float(pos_3d[0]), float(pos_3d[1]))
        orig_lbl = str(det.get("canon_name") or det.get("label") or "")
        tr = self._find_or_create_track(pos_3d, label=orig_lbl, score=float(det.get("score", 0.5)), step=step, radius=0.18)
        tr["vlm_label"] = str(object_name)
        tr["stale"] = False
        # 若物体先前绑有旧锁，先清掉避免孤立旧 Track
        prev_self = self.objects.get(str(object_name))
        if prev_self is not None and prev_self.get("track_id") != tr["track_id"]:
            self._clear_vlm_lock(prev_self)
        entry = {
            "name": str(object_name),
            "track_id": tr["track_id"],
            "est_pos": pos_3d.copy(),
            "est_receptacle": rec_new,
            "est_room": rm_new,
            "est_height_m": det.get("est_height_m"),
            "est_span_m": det.get("est_span_m") or det.get("est_width_m"),
            "weight_sum": 4.0,
            "confidence": max(float(det.get("score", 0.5)), 0.75),
            "last_seen_step": int(step),
            "last_dist_m": float(det.get("dist_m", 0.8)),
            "min_obs_dist_m": float(det.get("dist_m", 0.8)),
            "obs_count": 3,
            "miss_count": 0,
            "stale": False,
            "ever_on_surface": (rec_new != "Floor"),
            "vlm_rebound_from": orig_lbl,
            "vlm_confirmed": True,
        }
        self._refresh_state_fields(entry)
        self.objects[str(object_name)] = entry
        self._pending_moves.pop(str(object_name), None)
        # VLM 语义重绑定具有最高权威：清理同 3D 空间 (<=0.18m) 内 YOLO 错标的幽灵旧条目
        for other_cn in list(self.objects.keys()):
            if other_cn == str(object_name):
                continue
            oe = self.objects[other_cn]
            if oe.get("est_receptacle") == "HeldByRobot":
                continue
            if float(np.linalg.norm(pos_3d - np.asarray(oe["est_pos"], dtype=float))) <= 0.18:
                self._clear_vlm_lock(oe)
                self.objects.pop(other_cn, None)
                self._pending_moves.pop(other_cn, None)
        return entry

    def infer_receptacle_from_pos(self, pos_3d: np.ndarray, tol_xy: float = 0.08) -> str:
        """依据静态家具先验 AABB（不含可移动物体真值）推断视觉 3D 坐标所在承载体或 Floor。"""
        x, y, z = float(pos_3d[0]), float(pos_3d[1]), float(pos_3d[2])
        # 优先匹配封闭容器腔体（如低位 Oven az0=0.11m），上界严格限定在顶板内 (az1 - 0.01) 防止误吞正上方台面物品 (如 GlassCup@KitchenCounter)
        best_cav = None
        best_cav_score = 1e9
        for rname, rec in self.meta.get("receptacles", {}).items():
            if rec.get("is_room_door") or not rec.get("openable"):
                continue
            ax0, ax1, ay0, ay1, az0, az1 = [float(v) for v in rec["aabb"]]
            if (ax0 - tol_xy) <= x <= (ax1 + tol_xy) and (ay0 - tol_xy) <= y <= (ay1 + tol_xy):
                if (az0 - 0.06) <= z <= (az1 - 0.01):
                    dz = abs(z - 0.5 * (az0 + az1))
                    if dz < best_cav_score:
                        best_cav_score = dz
                        best_cav = rname
        if best_cav is not None:
            return best_cav
        if z < 0.24:
            return "Floor"
        best_name = "UnknownSurface"
        best_rank = (2, 1e9)
        for rname, rec in self.meta.get("receptacles", {}).items():
            if rec.get("is_room_door") or rec.get("openable"):
                continue
            ax0, ax1, ay0, ay1, _, az1 = [float(v) for v in rec["aabb"]]
            if (ax0 - tol_xy) <= x <= (ax1 + tol_xy) and (ay0 - tol_xy) <= y <= (ay1 + tol_xy):
                dz = abs(z - az1)
                if -0.15 <= (z - az1) <= 0.35:
                    exact_hit = (ax0 <= x <= ax1) and (ay0 <= y <= ay1)
                    rank = (0 if exact_hit else 1, dz)
                    if rank < best_rank:
                        best_rank = rank
                        best_name = rname
        return best_name

    def update_from_frame(
        self,
        detections_3d: List[Dict[str, Any]],
        frame: Dict[str, Any],
        step: int = 0,
        latency_ms: float = 0.0,
        eval_gt_provider: Optional[Any] = None,
        eval_all_gt_provider: Optional[Callable[[], Dict[str, np.ndarray]]] = None,
    ) -> Dict[str, Any]:
        """用单帧 3D 检测结果更新语义地图，并触发消失/跌落视觉事件。"""
        self.scanned_views += 1
        self._eval_total_frames += 1
        self._eval_latencies_ms.append(float(latency_ms))
        cur_room = str(frame.get("room") or "Unknown")
        self.scanned_rooms.add(cur_room)
        held = set(frame.get("held_objects") or [])

        cam_pos = np.asarray(frame["cam_pos"], dtype=float)
        R_cam = np.asarray(frame["R_cam"], dtype=float)
        fovy_deg = float(frame["fovy_deg"])
        tan_y = math.tan(math.radians(fovy_deg * 0.5))
        tan_x = tan_y * (float(frame["width"]) / max(float(frame["height"]), 1.0))

        seen_this_frame: Dict[str, Dict[str, Any]] = {}
        # 同一帧同类别取最高权重（score / dist^2）观测
        for det in detections_3d:
            cn = str(det.get("canon_name") or "")
            if not cn or cn in held:
                continue
            d_m = max(float(det["dist_m"]), 0.25)
            w = float(det["score"]) / max(d_m * d_m, 0.25)
            prev = seen_this_frame.get(cn)
            if prev is None or w > prev["_w"]:
                seen_this_frame[cn] = {**det, "_w": w}

        new_events: List[Dict[str, Any]] = []
        for cn, det in seen_this_frame.items():
            pos_new = np.asarray(det["pos_3d"], dtype=float)
            rec_new = self.infer_receptacle_from_pos(pos_new)
            # 过滤高位背景误检（如油烟机/高柜门被误识为托盘并落入未知表面）
            if float(pos_new[2]) > 1.55 and rec_new == "UnknownSurface":
                continue
            # 物理遮挡过滤：若检测框 3D 坐标落在当前关闭容器的腔体内（如隔着微波炉玻璃门透视），不作为可直接抓握物体入图
            closed_check = frame.get("closed_containers")
            if closed_check and rec_new in closed_check:
                continue
            # 薄平物体（托盘/面包）前景手部/手持物遮挡防悬浮门控（仅用静态家具高度先验，零 GT 访问）
            if (
                float(OBJECT_UPRIGHT_HEIGHT_HINT.get(cn, 0.12)) <= 0.05
                and rec_new in self.meta.get("receptacles", {})
            ):
                rec_sz_chk = float(self.meta["receptacles"][rec_new]["surface_z"])
                if float(pos_new[2]) - rec_sz_chk > 0.09:
                    continue
            rm_new = get_room_name(self.meta, float(pos_new[0]), float(pos_new[1]))
            d_m = float(det["dist_m"])
            w_new = float(det["_w"])

            # 3D 空间互斥门控：VLM 重绑定标签拥有绝对权威（且刷新存活避免行进间误杀）；普通竞争收紧至 0.11m
            suppressed_by_other = False
            for other_cn, other_e in self.objects.items():
                if other_cn == cn or other_e.get("stale") or other_e.get("est_receptacle") == "HeldByRobot":
                    continue
                d_other = float(np.linalg.norm(pos_new - np.asarray(other_e["est_pos"], dtype=float)))
                if other_e.get("vlm_rebound_from") and d_other < 0.18:
                    other_e["miss_count"] = 0
                    other_e["last_seen_step"] = int(step)
                    suppressed_by_other = True
                    break
                if (cn == "Tray" or other_cn == "Tray") and not other_e.get("vlm_rebound_from"):
                    continue
                if d_other < 0.11 and float(other_e.get("confidence", 0.0)) >= float(det["score"]) + 0.04:
                    suppressed_by_other = True
                    break
            if suppressed_by_other:
                continue

            tr = self._find_or_create_track(pos_new, label=cn, score=float(det["score"]), step=step, radius=0.16)
            prev_e = self.objects.get(cn)
            if prev_e is None:
                new_entry = {
                    "name": cn,
                    "track_id": tr["track_id"],
                    "est_pos": pos_new.copy(),
                    "est_receptacle": rec_new,
                    "est_room": rm_new,
                    "est_height_m": det.get("est_height_m"),
                    "est_span_m": det.get("est_span_m") or det.get("est_width_m"),
                    "weight_sum": w_new,
                    "confidence": float(det["score"]),
                    "peak_conf": float(det["score"]),
                    "last_seen_step": int(step),
                    "last_dist_m": d_m,
                    "min_obs_dist_m": d_m,
                    "obs_count": 1,
                    "miss_count": 0,
                    "stale": False,
                    "ever_on_surface": (rec_new != "Floor"),
                }
                self._refresh_state_fields(new_entry)
                self.objects[cn] = new_entry
                if (
                    rec_new == "Floor"
                    and float(pos_new[2]) < 0.22
                    and float(det["score"]) >= self.floor_min_score
                    and (not self._inside_furniture_footprint(float(pos_new[0]), float(pos_new[1])))
                ):
                    ev = {
                        "type": "FLOOR_ANOMALY_VISUAL",
                        "object": cn,
                        "room": rm_new,
                        "est_pos": [round(float(v), 3) for v in pos_new],
                        "step": int(step),
                    }
                    new_events.append(ev)
                    self.events.append(ev)
            else:
                # 若检测到物体位置大幅跃迁 (>0.32m)，应用跳变防误检门控后再重置融合均值
                prev_pos = np.asarray(prev_e["est_pos"], dtype=float)
                prev_rec = prev_e.get("est_receptacle")
                was_stale = bool(prev_e.get("stale"))
                jump = float(np.linalg.norm(pos_new - prev_pos))
                if jump > 0.32 or was_stale or prev_rec == "HeldByRobot":
                    # VLM 语义重绑定锁定：在被抓起或深度射线清空过期前，严禁原始 YOLO 跳变覆盖其 3D 坐标
                    if (
                        prev_e.get("vlm_rebound_from")
                        and (not was_stale)
                        and prev_rec not in (None, "HeldByRobot")
                    ):
                        continue
                    # 从 stale / HeldByRobot 恢复时必须原子清除旧 VLM 锁，绝不继承旧锁定状态
                    if was_stale or prev_rec == "HeldByRobot":
                        self._clear_vlm_lock(prev_e)
                    # 多视角物体持久性门控：已被多帧稳定观测的在场物体，不能被另一载体上更弱的检测框凭空瞬移覆盖
                    prev_conf_gate = float(prev_e.get("peak_conf", prev_e.get("confidence", 0.0)))
                    if (
                        (not prev_e.get("stale"))
                        and prev_rec not in (None, "HeldByRobot", rec_new)
                        and int(prev_e.get("obs_count", 0)) >= 2
                        and prev_conf_gate >= 0.50
                        and float(det["score"]) < prev_conf_gate - 0.04
                    ):
                        continue
                    low_conf_far = (
                        (not prev_e.get("stale"))
                        and prev_rec != "HeldByRobot"
                        and prev_conf_gate >= 0.45
                        and float(det["score"]) < 0.42
                        and d_m > 1.35
                    )
                    if low_conf_far:
                        cand = self._pending_moves.get(cn)
                        if cand is not None and float(np.linalg.norm(pos_new - cand["pos"])) < 0.28:
                            self._pending_moves.pop(cn, None)
                        else:
                            self._pending_moves[cn] = {"pos": pos_new.copy(), "step": int(step)}
                            continue
                    else:
                        self._pending_moves.pop(cn, None)

                    fused_pos = pos_new.copy()
                    w_sum = w_new
                    skip_low_floor_move = (
                        prev_rec == "Floor"
                        and float(prev_e.get("confidence", 0.0)) < 0.45
                        and (not prev_e.get("vlm_rebound_from"))
                    )
                    if (
                        (not prev_e.get("stale"))
                        and prev_rec not in (None, "HeldByRobot", rec_new)
                        and (not skip_low_floor_move)
                    ):
                        mv_ev = {
                            "type": "OBJECT_MOVED_VISUAL",
                            "object": cn,
                            "prev_receptacle": prev_rec,
                            "new_receptacle": rec_new,
                            "est_pos": [round(float(v), 3) for v in pos_new],
                            "step": int(step),
                        }
                        new_events.append(mv_ev)
                        self.events.append(mv_ev)
                    if (
                        rec_new == "Floor"
                        and float(pos_new[2]) < 0.22
                        and float(det["score"]) >= self.floor_min_score
                        and (not self._inside_furniture_footprint(float(pos_new[0]), float(pos_new[1])))
                        and prev_rec not in ("Floor", "HeldByRobot")
                    ):
                        ev = {
                            "type": "FLOOR_ANOMALY_VISUAL",
                            "object": cn,
                            "room": rm_new,
                            "prev_receptacle": prev_rec,
                            "est_pos": [round(float(v), 3) for v in pos_new],
                            "step": int(step),
                        }
                        new_events.append(ev)
                        self.events.append(ev)
                else:
                    self._pending_moves.pop(cn, None)
                    # 近距离观测指数加权，越近越主导
                    w_old = min(float(prev_e["weight_sum"]), 2.5 * w_new)
                    w_sum = w_old + w_new
                    fused_pos = (w_old * prev_pos + w_new * pos_new) / max(w_sum, 1e-6)

                prev_e["track_id"] = tr["track_id"]
                prev_e["est_pos"] = fused_pos
                prev_e["est_receptacle"] = self.infer_receptacle_from_pos(fused_pos)
                prev_e["est_room"] = get_room_name(self.meta, float(fused_pos[0]), float(fused_pos[1]))
                if det.get("est_height_m") is not None:
                    prev_e["est_height_m"] = det.get("est_height_m")
                if det.get("est_span_m") is not None or det.get("est_width_m") is not None:
                    prev_e["est_span_m"] = det.get("est_span_m") or det.get("est_width_m")
                prev_e["weight_sum"] = min(w_sum, 20.0)
                if was_stale or prev_rec == "HeldByRobot":
                    prev_e["peak_conf"] = float(det["score"])
                else:
                    prev_e["peak_conf"] = max(float(prev_e.get("peak_conf", prev_e.get("confidence", 0.0))), float(det["score"]))
                prev_e["confidence"] = max(float(prev_e["confidence"]) * 0.85, float(det["score"]))
                prev_e["last_seen_step"] = int(step)
                prev_e["last_dist_m"] = d_m
                prev_e["min_obs_dist_m"] = min(float(prev_e["min_obs_dist_m"]), d_m)
                prev_e["obs_count"] = int(prev_e["obs_count"]) + 1
                prev_e["miss_count"] = 0
                prev_e["stale"] = False
                if prev_e["est_receptacle"] != "Floor":
                    prev_e["ever_on_surface"] = True
                self._refresh_state_fields(prev_e)

            # 离线真值误差遥测（仅供评测脚本读取汇总；拆分 TP 3D 定位误差 vs 语义错标 vs 背景误检）
            if eval_gt_provider is not None or eval_all_gt_provider is not None:
                try:
                    same_err_cm: Optional[float] = None
                    if eval_gt_provider is not None:
                        gt_pos = eval_gt_provider(cn)
                        if gt_pos is not None:
                            same_err_cm = float(np.linalg.norm(pos_new - np.asarray(gt_pos, dtype=float))) * 100.0
                    geo_err_cm: Optional[float] = same_err_cm
                    if eval_all_gt_provider is not None:
                        all_gt = eval_all_gt_provider() or {}
                        if all_gt:
                            geo_err_cm = min(
                                float(np.linalg.norm(pos_new - np.asarray(gp, dtype=float))) * 100.0
                                for gp in all_gt.values()
                            )
                    is_tp_3d = bool(same_err_cm is not None and same_err_cm <= 35.0)
                    is_mislabel = bool((not is_tp_3d) and geo_err_cm is not None and geo_err_cm <= 35.0)
                    is_bg_fp = bool((not is_tp_3d) and (not is_mislabel))
                    if same_err_cm is not None or geo_err_cm is not None:
                        self._eval_err_samples.append({
                            "object": cn,
                            "dist_m": round(d_m, 3),
                            "err_cm": round(float(same_err_cm if same_err_cm is not None else geo_err_cm), 2),
                            "geo_err_cm": (round(float(geo_err_cm), 2) if geo_err_cm is not None else None),
                            "is_tp_3d": is_tp_3d,
                            "is_semantic_mislabel": is_mislabel,
                            "is_bg_fp": is_bg_fp,
                            "score": round(float(det["score"]), 3),
                            "step": int(step),
                        })
                except Exception:
                    pass

        # 消失检测：结合深度射线 Free-space Carving（真实遮挡 vs 看穿空台面立即判定搬走）
        depth_map = frame.get("depth")
        fx = float(frame.get("fx") or 0.0)
        fy = float(frame.get("fy") or 0.0)
        cx_p = float(frame.get("cx") or float(frame["width"]) * 0.5)
        cy_p = float(frame.get("cy") or float(frame["height"]) * 0.5)
        fw, fh = int(frame["width"]), int(frame["height"])
        for cn, entry in self.objects.items():
            if cn in seen_this_frame or cn in held or entry.get("est_receptacle") == "HeldByRobot":
                continue
            pos = np.asarray(entry["est_pos"], dtype=float)
            rel = pos - cam_pos
            xc = float(np.dot(rel, R_cam[:, 0]))
            yc = float(np.dot(rel, R_cam[:, 1]))
            zc = float(-np.dot(rel, R_cam[:, 2]))
            if not (0.35 <= zc <= 2.35 and abs(xc) <= 0.68 * zc * tan_x and abs(yc) <= 0.68 * zc * tan_y):
                continue

            carved_reason = ""
            if depth_map is not None and fx > 1.0 and fy > 1.0:
                ui = int(round(cx_p + fx * (xc / zc)))
                vi = int(round(cy_p - fy * (yc / zc)))
                if 2 <= ui < fw - 2 and 2 <= vi < fh - 2:
                    d_patch = np.asarray(depth_map[vi - 2 : vi + 3, ui - 2 : ui + 3], dtype=np.float32)
                    d_valid = d_patch[np.isfinite(d_patch) & (d_patch > 0.12)]
                    if d_valid.size > 0:
                        d_obs = float(np.median(d_valid))
                        if d_obs < zc - 0.16:
                            # 被近处障碍物/门板/手臂真实遮挡，跳过不误杀
                            continue
                        if d_obs > zc + 0.16:
                            # 射线直接“看穿”旧位置打到后方更远空台面/墙壁，单帧即可确信已被搬走
                            carved_reason = "depth_freed"

            if carved_reason:
                entry["miss_count"] = 3
                if not entry.get("stale"):
                    self.invalidate_object(cn, clear_lock=True)
                    ev = {
                        "type": "MISSING_FROM_PREV_SPOT",
                        "object": cn,
                        "prev_receptacle": entry.get("est_receptacle"),
                        "reason": carved_reason,
                        "step": int(step),
                    }
                    new_events.append(ev)
                    self.events.append(ev)
            else:
                # 空间实体仍被深度证实占据且经 VLM 确认时，跳过 repeated_miss 防止 YOLO 标签跳变行进间误杀
                if entry.get("vlm_rebound_from") or entry.get("vlm_confirmed"):
                    continue
                entry["miss_count"] = int(entry.get("miss_count", 0)) + 1
                if entry["miss_count"] >= 3 and not entry.get("stale"):
                    self.invalidate_object(cn, clear_lock=True)
                    ev = {
                        "type": "MISSING_FROM_PREV_SPOT",
                        "object": cn,
                        "prev_receptacle": entry.get("est_receptacle"),
                        "reason": "repeated_miss",
                        "step": int(step),
                    }
                    new_events.append(ev)
                    self.events.append(ev)

        return {"seen": sorted(seen_this_frame.keys()), "events": new_events}

    def mark_held(self, obj_name: str, room_name: str) -> None:
        if obj_name in self.objects:
            e = self.objects[obj_name]
            self._clear_vlm_lock(e)
            tid = e.get("track_id")
            if tid and tid in self.tracks:
                self.tracks[tid]["stale"] = True
            e["est_receptacle"] = "HeldByRobot"
            e["est_room"] = room_name
            e["stale"] = False
            e["miss_count"] = 0
            self._refresh_state_fields(e)

    def mark_dropped(self, obj_name: str, est_pos: np.ndarray, room_name: str, step: int = 0) -> None:
        """视觉模式下主动 drop 后同步更新估计地面位置、释放 VLM 锁并置 stale 待复视确认。"""
        prev = self.objects.get(obj_name)
        if prev is not None:
            self._clear_vlm_lock(prev)
            tid = prev.get("track_id")
            if tid and tid in self.tracks:
                self.tracks[tid]["stale"] = True
        entry = {
            "name": obj_name,
            "est_pos": np.asarray(est_pos, dtype=float).copy(),
            "est_receptacle": "Floor",
            "est_room": str(room_name),
            "weight_sum": 0.5,
            "confidence": 0.50,
            "last_seen_step": int(step),
            "last_dist_m": 0.40,
            "min_obs_dist_m": 0.40,
            "obs_count": int((prev or {}).get("obs_count", 0)),
            "miss_count": 0,
            "stale": True,
            "ever_on_surface": False,
        }
        self._refresh_state_fields(entry)
        self.objects[obj_name] = entry

    def mark_placed(self, obj_name: str, rec_name: str, pos_est: np.ndarray, room_name: str, step: int = 0) -> None:
        prev = self.objects.get(obj_name)
        if prev is not None:
            self._clear_vlm_lock(prev)
            tid = prev.get("track_id")
            if tid and tid in self.tracks:
                self.tracks[tid]["stale"] = True
        tr = self._find_or_create_track(np.asarray(pos_est, dtype=float), label=obj_name, score=0.90, step=step, radius=0.16)
        entry = {
            "name": obj_name,
            "track_id": tr["track_id"],
            "est_pos": np.asarray(pos_est, dtype=float).copy(),
            "est_receptacle": str(rec_name),
            "est_room": str(room_name),
            "weight_sum": 1.0,
            "confidence": 0.90,
            "last_seen_step": int(step),
            "last_dist_m": 0.65,
            "min_obs_dist_m": 0.65,
            "obs_count": int((prev or {}).get("obs_count", 0)) + 1,
            "miss_count": 0,
            "stale": False,
            "ever_on_surface": (str(rec_name) != "Floor"),
        }
        self._refresh_state_fields(entry)
        self.objects[obj_name] = entry

    def has_object(self, obj_name: str, allow_stale: bool = False) -> bool:
        e = self.objects.get(obj_name)
        if e is None:
            return False
        if not allow_stale and e.get("stale"):
            return False
        return True

    def get_entry(self, obj_name: str, allow_stale: bool = False) -> Optional[Dict[str, Any]]:
        if not self.has_object(obj_name, allow_stale=allow_stale):
            return None
        return self.objects[obj_name]

    def summary_list(self) -> List[Dict[str, Any]]:
        out = []
        for cn, e in sorted(self.objects.items()):
            self._refresh_state_fields(e)
            out.append({
                "name": cn,
                "est_receptacle": e["est_receptacle"],
                "est_room": e["est_room"],
                "est_pos": [round(float(v), 3) for v in e["est_pos"]],
                "pose_state": e.get("pose_state", "upright"),
                "expected_home": e.get("expected_home"),
                "location_status": e.get("location_status", "normal"),
                "anomaly_reason": e.get("anomaly_reason", ""),
                "confidence": round(float(e["confidence"]), 3),
                "min_obs_dist_m": round(float(e["min_obs_dist_m"]), 3),
                "obs_count": int(e["obs_count"]),
                "stale": bool(e.get("stale", False)),
            })
        return out

    def eval_metrics(self) -> Dict[str, Any]:
        samples = self._eval_err_samples
        errs = [s["err_cm"] for s in samples]
        near_errs = [s["err_cm"] for s in samples if float(s["dist_m"]) < 1.0]
        tp_samples = [s for s in samples if s.get("is_tp_3d", s["err_cm"] <= 35.0)]
        tp_errs = [s["err_cm"] for s in tp_samples]
        tp_near_errs = [s["err_cm"] for s in tp_samples if float(s["dist_m"]) < 1.0]
        geo_errs = [
            float(s["geo_err_cm"]) for s in samples
            if s.get("geo_err_cm") is not None
        ] or list(errs)
        n_tot = len(samples)
        mislabel_n = sum(1 for s in samples if s.get("is_semantic_mislabel"))
        bg_fp_n = sum(1 for s in samples if s.get("is_bg_fp"))
        lats = self._eval_latencies_ms
        # 修复重复计数 Bug：sys1_3d_frames 既计入 _eval_sys1_overlay_frames 又计入 _eval_total_frames，严格去重！
        if self._eval_tool_frames > 0:
            tool_frames = int(self._eval_tool_frames)
            total_obs_frames = tool_frames + int(self._eval_sys1_overlay_frames)
        else:
            tool_frames = max(int(self._eval_total_frames) - int(self._eval_sys1_3d_frames), 0)
            total_obs_frames = tool_frames + int(self._eval_sys1_overlay_frames)
        return {
            "total_frames": int(self._eval_total_frames),
            "tool_frames": tool_frames,
            "total_obs_frames": int(total_obs_frames),
            "vlm_images_sent": int(self._eval_vlm_images_sent),
            "sys1_overlay_frames": int(self._eval_sys1_overlay_frames),
            "sys1_3d_frames": int(self._eval_sys1_3d_frames),
            "sys1_alerts_triggered": int(self._eval_sys1_alerts_triggered),
            "sys1_errors": int(self._eval_sys1_errors),
            "vlm_call_ratio": round(float(self._eval_vlm_images_sent) / max(total_obs_frames, 1), 4),
            "unique_objects_observed": len(self.objects),
            "avg_latency_ms": round(float(np.mean(lats)), 1) if lats else None,
            "n_3d_samples": len(errs),
            "mean_3d_err_cm": round(float(np.mean(errs)), 2) if errs else None,
            "median_3d_err_cm": round(float(np.median(errs)), 2) if errs else None,
            "near_1m_samples": len(near_errs),
            "near_1m_mean_3d_err_cm": round(float(np.mean(near_errs)), 2) if near_errs else None,
            "near_1m_median_3d_err_cm": round(float(np.median(near_errs)), 2) if near_errs else None,
            "tp_3d_samples": len(tp_errs),
            "tp_mean_3d_err_cm": round(float(np.mean(tp_errs)), 2) if tp_errs else None,
            "tp_median_3d_err_cm": round(float(np.median(tp_errs)), 2) if tp_errs else None,
            "tp_p90_3d_err_cm": round(float(np.percentile(tp_errs, 90)), 2) if tp_errs else None,
            "tp_near_1m_samples": len(tp_near_errs),
            "tp_near_1m_mean_3d_err_cm": round(float(np.mean(tp_near_errs)), 2) if tp_near_errs else None,
            "tp_near_1m_median_3d_err_cm": round(float(np.median(tp_near_errs)), 2) if tp_near_errs else None,
            "geo_3d_samples": len(geo_errs),
            "geo_mean_3d_err_cm": round(float(np.mean(geo_errs)), 2) if geo_errs else None,
            "geo_median_3d_err_cm": round(float(np.median(geo_errs)), 2) if geo_errs else None,
            "semantic_mislabel_rate": round(mislabel_n / float(n_tot), 4) if n_tot else None,
            "background_fp_rate": round(bg_fp_n / float(n_tot), 4) if n_tot else None,
        }


class VisionPipeline:
    """整合 RGB-D 渲染、开放词汇检测、3D 反投影、SoM 标注、VisionMap 与 V5.2 快慢双系统持续监控。"""

    def __init__(
        self,
        sim: Any,
        backend: str = "grounding_dino",
        box_threshold: Optional[float] = None,
        text_threshold: float = 0.20,
        continuous_monitor: bool = False,
        overlay_interval_s: float = 0.15,
        grounding_interval_s: float = 0.35,
    ):
        self.sim = sim
        self.detector = OpenVocabDetectorClient(
            backend=backend,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )
        floor_thr = 0.22 if backend in ("yoloe_seg", "hybrid") else 0.40
        self.vision_map = VisionMap(sim.meta, floor_min_score=floor_thr)
        self.continuous_monitor = bool(continuous_monitor)
        self.overlay_interval_s = float(overlay_interval_s)
        self.grounding_interval_s = float(grounding_interval_s)
        self._last_overlay_t: float = -1e9
        self._last_grounding_t: float = -1e9
        self._last_carve_t: float = -1e9
        self._last_headless_pose: Optional[Tuple[float, float, float]] = None
        self._alert_flash_until_t: float = -1e9
        self._anomaly_tracks: List[Dict[str, Any]] = []
        self._alerted_spots: List[Tuple[np.ndarray, float]] = []
        self._vetoed_spots: List[Tuple[np.ndarray, float]] = []
        self.pending_vlm_alerts: List[Dict[str, Any]] = []
        self._alert_seq: int = 0
        sim.vision_pipeline = self
        sim.vision_map = self.vision_map
        if hasattr(sim, "_sync_recorder_live_vision"):
            sim._sync_recorder_live_vision()

    def reset_monitor(self) -> None:
        self._last_overlay_t = -1e9
        self._last_grounding_t = -1e9
        self._last_carve_t = -1e9
        self._last_headless_pose = None
        self._alert_flash_until_t = -1e9
        self._anomaly_tracks = []
        self._alerted_spots = []
        self._vetoed_spots = []
        self.pending_vlm_alerts = []
        self._alert_seq = 0

    def set_continuous_monitor(self, enabled: bool) -> None:
        self.continuous_monitor = bool(enabled)
        if hasattr(self.sim, "_sync_recorder_live_vision"):
            self.sim._sync_recorder_live_vision()

    def add_veto_spot(self, pos_3d: Any, sim_t: float, ttl_s: float = 60.0) -> None:
        p = np.asarray(pos_3d, dtype=float).copy()
        self._vetoed_spots.append((p, float(sim_t) + float(ttl_s)))
        self.clear_spot_around(p, radius=0.25, clear_alerted=False)

    def clear_spot_around(self, pos_3d: Any, radius: float = 0.25, clear_alerted: bool = True) -> None:
        p = np.asarray(pos_3d, dtype=float)
        r = float(radius)
        self._anomaly_tracks = [
            tr for tr in self._anomaly_tracks
            if float(np.linalg.norm(tr["pos"] - p)) > r
        ]
        if clear_alerted:
            self._alerted_spots = [
                (sp, exp) for sp, exp in self._alerted_spots
                if float(np.linalg.norm(sp - p)) > r
            ]
        self.pending_vlm_alerts = [
            al for al in self.pending_vlm_alerts
            if float(np.linalg.norm(np.asarray(al["est_pos"], dtype=float) - p)) > r
        ]

    def pop_pending_alerts(self) -> List[Dict[str, Any]]:
        if not self.pending_vlm_alerts:
            return []
        alerts = list(self.pending_vlm_alerts)
        self.pending_vlm_alerts = []
        alerts.sort(key=lambda a: (0 if a.get("priority") == "P1_FLOOR_DROP" else 1, -float(a.get("score", 0.0))))
        return alerts

    def pop_next_alert(self, allow_p2: bool = True) -> Optional[Dict[str, Any]]:
        """每次最多弹出 1 条最高优先级告警（保证 1-to-1 som_id 与附图对应，其余保留排队）。"""
        if not self.pending_vlm_alerts:
            return None
        self.pending_vlm_alerts.sort(
            key=lambda a: (0 if a.get("priority") == "P1_FLOOR_DROP" else 1, -float(a.get("score", 0.0)))
        )
        for idx, al in enumerate(self.pending_vlm_alerts):
            if allow_p2 or al.get("priority") == "P1_FLOOR_DROP":
                return self.pending_vlm_alerts.pop(idx)
        return None

    def _is_spot_suppressed(self, pos_3d: np.ndarray, sim_t: float) -> bool:
        self._vetoed_spots = [(sp, exp) for sp, exp in self._vetoed_spots if exp > sim_t]
        self._alerted_spots = [(sp, exp) for sp, exp in self._alerted_spots if exp > sim_t]
        for sp, _ in self._vetoed_spots:
            if float(np.linalg.norm(pos_3d - sp)) <= 0.25:
                return True
        for sp, _ in self._alerted_spots:
            if float(np.linalg.norm(pos_3d - sp)) <= 0.25:
                return True
        for oe in self.vision_map.objects.values():
            if oe.get("stale") or oe.get("est_receptacle") == "HeldByRobot":
                continue
            if oe.get("vlm_rebound_from") and float(np.linalg.norm(pos_3d - np.asarray(oe["est_pos"], dtype=float))) <= 0.25:
                return True
        return False

    def _process_geometric_anomalies(
        self,
        dets_3d: List[Dict[str, Any]],
        frame: Dict[str, Any],
        sim_t: float,
    ) -> List[Dict[str, Any]]:
        """System 1 类别无关几何异常检测 + 多帧时空防抖 + 触发带 SoM 快照的 System 2 告警。"""
        held = set(frame.get("held_objects") or [])
        closed_c = set(frame.get("closed_containers") or [])
        self._anomaly_tracks = [tr for tr in self._anomaly_tracks if (sim_t - float(tr["last_t"])) <= 4.0]
        promoted: List[Dict[str, Any]] = []

        for det in dets_3d:
            cn = str(det.get("canon_name") or "")
            if not cn or cn in held:
                continue
            pos = np.asarray(det["pos_3d"], dtype=float)
            rec = self.vision_map.infer_receptacle_from_pos(pos)
            if closed_c and rec in closed_c:
                continue
            sc = float(det.get("score", 0.0))
            dm = float(det.get("dist_m", 9.9))

            atype = ""
            prio = ""
            if (
                rec == "Floor"
                and 0.02 <= float(pos[2]) < 0.22
                and (not self.vision_map._inside_furniture_footprint(float(pos[0]), float(pos[1]), margin=0.05))
                and 0.35 <= dm <= 2.40
                and sc >= float(self.vision_map.floor_min_score)
            ):
                atype = "FLOOR_ANOMALY_GEO"
                prio = "P1_FLOOR_DROP"
            else:
                ent = self.vision_map.get_entry(cn, allow_stale=False)
                if (
                    ent is not None
                    and ent.get("location_status") == "misplaced"
                    and rec not in ("UnknownSurface", "Stove")
                    and rec not in self.vision_map._expected_homes(cn)
                    and sc >= 0.55
                    and dm <= 2.80
                ):
                    atype = "MISPLACED_ANOMALY_GEO"
                    prio = "P2_MISPLACED"

            if not atype:
                continue
            det["is_anomaly"] = True
            if self._is_spot_suppressed(pos, sim_t):
                continue

            # 严格类别无关空间聚类（合并同一位置上的跳变标签，避免跨类重复告警）
            matched = None
            for tr in self._anomaly_tracks:
                if tr["type"] != atype:
                    continue
                if float(np.linalg.norm(tr["pos"] - pos)) < 0.22:
                    matched = tr
                    break

            if matched is None:
                matched = {
                    "type": atype,
                    "priority": prio,
                    "yolo_label": cn,
                    "pos": pos.copy(),
                    "hits": 1,
                    "last_t": float(sim_t),
                    "best_score": sc,
                    "best_dist": dm,
                    "best_det": dict(det),
                    "best_rec": rec,
                    "best_frame": frame,
                    "best_dets_3d": [dict(d) for d in dets_3d],
                    "promoted": False,
                }
                self._anomaly_tracks.append(matched)
            else:
                matched["hits"] = int(matched["hits"]) + 1
                matched["last_t"] = float(sim_t)
                matched["pos"] = 0.5 * matched["pos"] + 0.5 * pos
                if sc > float(matched["best_score"]) or (abs(sc - float(matched["best_score"])) < 0.05 and dm < float(matched["best_dist"])):
                    matched["yolo_label"] = cn
                    matched["best_score"] = sc
                    matched["best_dist"] = dm
                    matched["best_det"] = dict(det)
                    matched["best_rec"] = rec
                    matched["best_frame"] = frame
                    matched["best_dets_3d"] = [dict(d) for d in dets_3d]

            should_promote = (not matched["promoted"]) and (int(matched["hits"]) >= 2)
            if should_promote:
                b_lbl = str(matched["yolo_label"])
                b_rec = str(matched["best_rec"])
                if atype == "MISPLACED_ANOMALY_GEO":
                    live_ent = self.vision_map.get_entry(b_lbl, allow_stale=False)
                    if (
                        b_rec in ("UnknownSurface", "Stove")
                        or b_rec in self.vision_map._expected_homes(b_lbl)
                        or live_ent is None
                        or live_ent.get("location_status") != "misplaced"
                    ):
                        if matched in self._anomaly_tracks:
                            self._anomaly_tracks.remove(matched)
                        continue
                matched["promoted"] = True
                self._alert_seq += 1
                b_det = matched["best_det"]
                b_pos = np.asarray(b_det["pos_3d"], dtype=float)
                b_fr = matched["best_frame"]
                b_d3 = [dict(d) for d in matched["best_dets_3d"]]
                # 分配单回合单调递增全局 som_id 与 track_id，但不覆盖当前 VLM 正在使用的 last_som_detections
                self.vision_map.register_som_frame(b_d3, assign_new_ids=True, update_last_som=False)
                matched_det = min(
                    b_d3,
                    key=lambda x: float(np.linalg.norm(np.asarray(x["pos_3d"], dtype=float) - b_pos)),
                )
                b_som_id = int(matched_det["som_id"])
                b_track_id = matched_det.get("track_id")
                b_room = get_room_name(self.vision_map.meta, float(b_pos[0]), float(b_pos[1]))
                if atype == "FLOOR_ANOMALY_GEO":
                    reason = (
                        f"System 1 实时检测到地面掉落物 [som_id={b_som_id}] (距离 {float(matched['best_dist']):.2f}m；"
                        f"YOLO 对倒地物体极易标错为 {b_lbl}，切勿盲信该暂标，请严格按截图颜色与外形辨认真实英文名如红黑水壶=Kettle，"
                        f"然后用 som_id={b_som_id} 立即导航并直接 pickup 归位)"
                    )
                else:
                    exp_home = (self.vision_map.get_entry(b_lbl, allow_stale=True) or {}).get("expected_home") or "合理位置"
                    reason = (
                        f"System 1 实时检测到疑似错放物品 [som_id={b_som_id}] {b_lbl} 位于 {b_rec}，"
                        f"按生活常识应归位至 {exp_home}"
                    )
                _, img_b64 = annotate_som_image(
                    b_fr["rgb"],
                    b_d3,
                    title_tag=f"SYS1-ALERT:{atype}",
                )
                al = {
                    "alert_id": f"sys1_{self._alert_seq}",
                    "track_id": b_track_id,
                    "priority": prio,
                    "type": atype,
                    "yolo_label": b_lbl,
                    "som_id": b_som_id,
                    "est_pos": [round(float(v), 3) for v in b_pos],
                    "est_receptacle": b_rec,
                    "room": b_room,
                    "score": round(float(matched["best_score"]), 3),
                    "dist_m": round(float(matched["best_dist"]), 2),
                    "hits": int(matched["hits"]),
                    "reason": reason,
                    "som_image_b64": img_b64,
                    "detections_3d": b_d3,
                }
                self.pending_vlm_alerts.append(al)
                promoted.append(al)
                self._alerted_spots.append((b_pos.copy(), float(sim_t) + 45.0))
                self._alert_flash_until_t = float(sim_t) + 2.0
                self.vision_map._eval_sys1_alerts_triggered += 1

        return promoted

    def _all_gt_eval_map(self) -> Dict[str, np.ndarray]:
        return {
            nm: self.sim.object_pos(nm)
            for nm in self.sim.meta["objects"]
            if not self.sim.is_holding(nm)
        }

    def on_live_head_rgb(self, rgb: np.ndarray, sim_t: float) -> None:
        """供 VideoRecorder 复用同一帧 head_cam RGB 执行实时 System 1 检测与异步 3D 异常监控。"""
        if not self.continuous_monitor or self.detector.backend == "mock":
            return
        if (sim_t - self._last_overlay_t) < self.overlay_interval_s - 1e-6:
            return
        self._last_overlay_t = float(sim_t)
        h, w = rgb.shape[:2]
        dets_2d, lat_ms = self.detector.detect_rgb(rgb, high_recall=False)
        self.vision_map._eval_sys1_overlay_frames += 1

        overlay_dets: List[Dict[str, Any]] = dets_2d
        need_carve = bool(self.vision_map.objects) and (sim_t - self._last_carve_t) >= 1.50
        if (dets_2d or need_carve) and (sim_t - self._last_grounding_t) >= self.grounding_interval_s - 1e-6:
            self._last_grounding_t = float(sim_t)
            self._last_carve_t = float(sim_t)
            frame = self.sim.render_head_cam_depth_only(width=w, height=h, rgb=rgb)
            frame["view_tag"] = "sys1_live"
            dets_3d = backproject_frame_detections(dets_2d, frame) if dets_2d else []
            self.vision_map.update_from_frame(
                dets_3d,
                frame,
                latency_ms=lat_ms,
                eval_gt_provider=(lambda nm: self.sim.object_pos(nm) if nm in self.sim.meta["objects"] else None),
                eval_all_gt_provider=self._all_gt_eval_map,
            )
            self.vision_map._eval_sys1_3d_frames += 1
            if dets_3d:
                self._process_geometric_anomalies(dets_3d, frame, float(sim_t))
                overlay_dets = dets_3d

        banner = "ALERT->VLM" if sim_t <= self._alert_flash_until_t else ""
        self.sim.set_vision_overlay(overlay_dets, src_size=(w, h), alert_banner=banner)

    def on_sim_tick_headless(self, sim_t: float) -> None:
        """无 VideoRecorder 双阶段自适应监控：阶段 1 仅渲染 RGB 跑 YOLOE，仅非空或定时 Carving 时渲染 Depth。"""
        if not self.continuous_monitor or self.detector.backend == "mock":
            return
        px, py, _, pyaw = self.sim.robot_pose()
        interval = self.grounding_interval_s
        if self._last_headless_pose is not None:
            lpx, lpy, lyaw = self._last_headless_pose
            dyaw = abs(((pyaw - lyaw + math.pi) % (2.0 * math.pi)) - math.pi)
            if math.hypot(px - lpx, py - lpy) < 0.02 and dyaw < 0.03:
                interval = max(self.grounding_interval_s, 0.70)
        if (sim_t - self._last_grounding_t) < interval - 1e-6:
            return
        self._last_grounding_t = float(sim_t)
        self._last_headless_pose = (float(px), float(py), float(pyaw))

        # 阶段 1：仅渲染 RGB 执行快检测
        rgb = self.sim.render_head_cam_rgb_only(width=640, height=480)
        dets_2d, lat_ms = self.detector.detect_rgb(rgb, high_recall=False)
        self.vision_map._eval_sys1_overlay_frames += 1

        # 阶段 2：仅在检出非空或周期性 Free-space Carving 到期时按需渲染 Depth
        need_carve = bool(self.vision_map.objects) and (sim_t - self._last_carve_t) >= 1.50
        if not dets_2d and not need_carve:
            return
        self._last_carve_t = float(sim_t)
        frame = self.sim.render_head_cam_depth_only(width=640, height=480, rgb=rgb)
        frame["view_tag"] = "sys1_live"
        dets_3d = backproject_frame_detections(dets_2d, frame) if dets_2d else []
        self.vision_map.update_from_frame(
            dets_3d,
            frame,
            latency_ms=lat_ms,
            eval_gt_provider=(lambda nm: self.sim.object_pos(nm) if nm in self.sim.meta["objects"] else None),
            eval_all_gt_provider=self._all_gt_eval_map,
        )
        self.vision_map._eval_sys1_3d_frames += 1
        if dets_3d:
            self._process_geometric_anomalies(dets_3d, frame, float(sim_t))

    def perceive_frame(
        self,
        frame: Dict[str, Any],
        step: int = 0,
        annotate: bool = True,
        update_overlay: bool = True,
        high_recall: bool = False,
    ) -> Dict[str, Any]:
        """对已采集的一帧 RGB-D 执行检测 + 3D 反投影 + 地图更新 + 可选全局 SoM 标注。"""
        dets_2d, lat_ms = self.detector.detect_rgb(
            frame["rgb"],
            sim_for_mock=self.sim,
            frame_for_mock=frame,
            high_recall=high_recall,
        )
        dets_3d = backproject_frame_detections(dets_2d, frame)
        map_res = self.vision_map.update_from_frame(
            dets_3d,
            frame,
            step=step,
            latency_ms=lat_ms,
            eval_gt_provider=(lambda nm: self.sim.object_pos(nm) if nm in self.sim.meta["objects"] else None),
            eval_all_gt_provider=self._all_gt_eval_map,
        )
        self.vision_map._eval_tool_frames += 1
        if update_overlay:
            self.sim.set_vision_overlay(
                dets_3d,
                src_size=(int(frame["width"]), int(frame["height"])),
            )
        img_b64 = None
        if annotate:
            self.vision_map.register_som_frame(dets_3d, assign_new_ids=True, step=step)
            _, img_b64 = annotate_som_image(
                frame["rgb"],
                dets_3d,
                title_tag=str(frame.get("view_tag") or "front"),
            )
        items_out = [
            {
                "som_id": (int(d["som_id"]) if annotate and "som_id" in d else None),
                "name": d["canon_name"],
                "score": round(float(d["score"]), 3),
                "dist_m": d["dist_m"],
                "cam_side": d["cam_side"],
                "est_pos": [round(float(v), 3) for v in d["pos_3d"]],
                "est_receptacle": self.vision_map.infer_receptacle_from_pos(np.asarray(d["pos_3d"], dtype=float)),
            }
            for d in dets_3d
        ]
        return {
            "view_tag": str(frame.get("view_tag") or "front"),
            "detections": items_out,
            "detections_raw": dets_3d,
            "latency_ms": lat_ms,
            "events": map_res["events"],
            "som_image_b64": img_b64,
        }

    def perceive_current_view(
        self,
        step: int = 0,
        annotate: bool = True,
        width: int = 640,
        height: int = 480,
        high_recall: bool = False,
    ) -> Dict[str, Any]:
        frame = self.sim.render_head_cam_rgbd(width=width, height=height)
        frame["view_tag"] = "front"
        return self.perceive_frame(
            frame,
            step=step,
            annotate=annotate,
            update_overlay=True,
            high_recall=high_recall,
        )

    def perceive_frames(
        self,
        frames: List[Dict[str, Any]],
        step: int = 0,
        annotate_best: bool = True,
    ) -> Dict[str, Any]:
        """批量处理 scan_view 采集的多帧 RGB-D（Hybrid 模式下自动唤醒高召回路由），仅对选中帧分配全局 som_id。"""
        per_view = []
        raw_per_view: List[List[Dict[str, Any]]] = []
        all_events: List[Dict[str, Any]] = []
        for fr in frames:
            res = self.perceive_frame(fr, step=step, annotate=False, update_overlay=True, high_recall=True)
            per_view.append({
                "view_tag": res["view_tag"],
                "detections": res["detections"],
                "latency_ms": res["latency_ms"],
            })
            raw_per_view.append(res["detections_raw"])
            all_events.extend(res["events"])
        chosen_img_b64 = None
        som_view_tag = ""
        if annotate_best and frames:
            floor_tags = {ev.get("object") for ev in all_events if ev.get("type") == "FLOOR_ANOMALY_VISUAL"}
            best_score = (-1, -1)
            pick_idx = len(frames) - 1
            for idx, pv in enumerate(per_view):
                has_fl = 1 if any(d["name"] in floor_tags or d.get("est_receptacle") == "Floor" for d in pv["detections"]) else 0
                sc = (has_fl, len(pv["detections"]))
                if sc > best_score:
                    best_score = sc
                    pick_idx = idx
            pick_fr = frames[pick_idx]
            pick_raw = raw_per_view[pick_idx]
            som_view_tag = str(pick_fr.get("view_tag") or "scan")
            self.vision_map.register_som_frame(pick_raw, assign_new_ids=True, step=step)
            # 仅让选中帧的 detections 携带与附图 1-to-1 对应的全局 som_id，消除多帧 ID 撞车
            for d_out, d_raw in zip(per_view[pick_idx]["detections"], pick_raw):
                d_out["som_id"] = int(d_raw["som_id"])
            per_view[pick_idx]["is_som_view"] = True
            _, chosen_img_b64 = annotate_som_image(
                pick_fr["rgb"],
                pick_raw,
                title_tag=som_view_tag,
            )
            self.sim.set_vision_overlay(
                pick_raw,
                src_size=(int(pick_fr["width"]), int(pick_fr["height"])),
            )
        return {
            "views": per_view,
            "events": all_events,
            "vision_map_objects": self.vision_map.summary_list(),
            "som_view_tag": som_view_tag,
            "som_image_b64": chosen_img_b64,
        }

    def close(self) -> None:
        self.detector.close()
