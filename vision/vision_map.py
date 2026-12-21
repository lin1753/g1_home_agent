#!/usr/bin/env python
"""vision/vision_map.py — V5 跨帧持久 3D 语义地图 VisionMap 与统一 RGB-D 感知管道 VisionPipeline。"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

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
    """跨帧持久 3D 语义物体地图（严格只消费相机观测与固定家具 AABB 先验，严禁向 Agent 泄露真值）。"""

    def __init__(self, meta: Dict[str, Any], home_memory: Optional[Any] = None):
        self.meta = meta
        self.home_memory = home_memory
        self.objects: Dict[str, Dict[str, Any]] = {}
        self._pending_moves: Dict[str, Dict[str, Any]] = {}
        self.events: List[Dict[str, Any]] = []
        self.scanned_rooms: set = set()
        self.scanned_views: int = 0
        self.last_som_detections: Dict[int, Dict[str, Any]] = {}
        # 仅用于离线评估报表的真值误差遥测（绝不返回给 Agent/Prompt！）
        self._eval_err_samples: List[Dict[str, Any]] = []
        self._eval_latencies_ms: List[float] = []
        self._eval_total_frames: int = 0
        self._eval_vlm_images_sent: int = 0

    def reset(self) -> None:
        self.objects = {}
        self._pending_moves = {}
        self.events = []
        self.scanned_rooms = set()
        self.scanned_views = 0
        self.last_som_detections = {}
        self._eval_err_samples = []
        self._eval_latencies_ms = []
        self._eval_total_frames = 0
        self._eval_vlm_images_sent = 0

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

        if rec_meta.get("openable"):
            pose_state = "inside_container"
        else:
            upright_h = float(OBJECT_UPRIGHT_HEIGHT_HINT.get(cn, 0.14))
            est_h = entry.get("est_height_m")
            est_span = entry.get("est_span_m") or entry.get("est_width_m")
            if (
                est_h is not None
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
                if conf < 0.45 and obs_n < 2:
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

    def set_last_som(self, detections_3d: List[Dict[str, Any]]) -> None:
        """严格记录发给 VLM 观看的最新一张 SoM 标注图中的 som_id -> det 映射。"""
        self.last_som_detections = {int(d["som_id"]): dict(d) for d in detections_3d if "som_id" in d}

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
        """供 Agnes VLM 通过 SoM 编号 [k] 纠正误分类标签，直接将该框的 RGB-D 3D 坐标绑定至目标物体名。"""
        det = self.last_som_detections.get(int(som_id))
        if det is None:
            return None
        pos_3d = np.asarray(det["pos_3d"], dtype=float)
        rec_new = self.infer_receptacle_from_pos(pos_3d)
        rm_new = get_room_name(self.meta, float(pos_3d[0]), float(pos_3d[1]))
        entry = {
            "name": str(object_name),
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
            "obs_count": 1,
            "miss_count": 0,
            "stale": False,
            "ever_on_surface": (rec_new != "Floor"),
            "vlm_rebound_from": str(det.get("canon_name") or det.get("label") or ""),
        }
        self._refresh_state_fields(entry)
        self.objects[str(object_name)] = entry
        self._pending_moves.pop(str(object_name), None)
        return entry

    def infer_receptacle_from_pos(self, pos_3d: np.ndarray, tol_xy: float = 0.08) -> str:
        """依据静态家具先验 AABB（不含可移动物体真值）推断视觉 3D 坐标所在承载体或 Floor。"""
        x, y, z = float(pos_3d[0]), float(pos_3d[1]), float(pos_3d[2])
        if z < 0.24:
            return "Floor"
        best_name = "Floor"
        best_score = 1e9
        for rname, rec in self.meta.get("receptacles", {}).items():
            if rec.get("is_room_door"):
                continue
            ax0, ax1, ay0, ay1, az0, az1 = [float(v) for v in rec["aabb"]]
            if (ax0 - tol_xy) <= x <= (ax1 + tol_xy) and (ay0 - tol_xy) <= y <= (ay1 + tol_xy):
                # 腔体容器（如 Fridge / Microwave / Oven）允许内部高度区间
                if rec.get("openable"):
                    if (az0 - 0.12) <= z <= (az1 + 0.12):
                        dz = abs(z - 0.5 * (az0 + az1))
                        if dz < best_score:
                            best_score = dz
                            best_name = rname
                else:
                    dz = abs(z - az1)
                    if -0.15 <= (z - az1) <= 0.35 and dz < best_score:
                        best_score = dz
                        best_name = rname
        return best_name

    def update_from_frame(
        self,
        detections_3d: List[Dict[str, Any]],
        frame: Dict[str, Any],
        step: int = 0,
        latency_ms: float = 0.0,
        eval_gt_provider: Optional[Any] = None,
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
            # 物理遮挡过滤：若检测框 3D 坐标落在当前关闭容器的腔体内（如隔着微波炉玻璃门透视），不作为可直接抓握物体入图
            closed_check = frame.get("closed_containers")
            if closed_check and rec_new in closed_check:
                continue
            rm_new = get_room_name(self.meta, float(pos_new[0]), float(pos_new[1]))
            d_m = float(det["dist_m"])
            w_new = float(det["_w"])

            # 3D 空间互斥门控：若同一 3D 体积内已存在更强非过期物体标签，压制较弱竞争标签
            suppressed_by_other = False
            for other_cn, other_e in self.objects.items():
                if other_cn == cn or other_e.get("stale") or other_e.get("est_receptacle") == "HeldByRobot":
                    continue
                if float(np.linalg.norm(pos_new - np.asarray(other_e["est_pos"], dtype=float))) < 0.14:
                    if float(other_e.get("confidence", 0.0)) >= float(det["score"]) + 0.04:
                        suppressed_by_other = True
                        break
            if suppressed_by_other:
                continue

            prev_e = self.objects.get(cn)
            if prev_e is None:
                new_entry = {
                    "name": cn,
                    "est_pos": pos_new.copy(),
                    "est_receptacle": rec_new,
                    "est_room": rm_new,
                    "est_height_m": det.get("est_height_m"),
                    "est_span_m": det.get("est_span_m") or det.get("est_width_m"),
                    "weight_sum": w_new,
                    "confidence": float(det["score"]),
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
                    and float(det["score"]) >= 0.40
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
                jump = float(np.linalg.norm(pos_new - prev_pos))
                if jump > 0.32 or prev_e.get("stale") or prev_rec == "HeldByRobot":
                    # 多视角物体持久性门控：已被多帧稳定观测的在场物体，不能被另一载体上更弱的检测框凭空瞬移覆盖
                    if (
                        (not prev_e.get("stale"))
                        and prev_rec not in (None, "HeldByRobot", rec_new)
                        and int(prev_e.get("obs_count", 0)) >= 2
                        and float(prev_e.get("confidence", 0.0)) >= 0.50
                        and float(det["score"]) < float(prev_e.get("confidence", 0.0)) - 0.04
                    ):
                        continue
                    low_conf_far = (
                        (not prev_e.get("stale"))
                        and prev_rec != "HeldByRobot"
                        and float(prev_e.get("confidence", 0.0)) >= 0.45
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
                    if (
                        (not prev_e.get("stale"))
                        and prev_rec not in (None, "HeldByRobot", rec_new)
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
                        and float(det["score"]) >= 0.40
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

                prev_e["est_pos"] = fused_pos
                prev_e["est_receptacle"] = self.infer_receptacle_from_pos(fused_pos)
                prev_e["est_room"] = get_room_name(self.meta, float(fused_pos[0]), float(fused_pos[1]))
                if det.get("est_height_m") is not None:
                    prev_e["est_height_m"] = det.get("est_height_m")
                if det.get("est_span_m") is not None or det.get("est_width_m") is not None:
                    prev_e["est_span_m"] = det.get("est_span_m") or det.get("est_width_m")
                prev_e["weight_sum"] = min(w_sum, 20.0)
                prev_e["confidence"] = max(float(prev_e["confidence"]) * 0.6, float(det["score"]))
                prev_e["last_seen_step"] = int(step)
                prev_e["last_dist_m"] = d_m
                prev_e["min_obs_dist_m"] = min(float(prev_e["min_obs_dist_m"]), d_m)
                prev_e["obs_count"] = int(prev_e["obs_count"]) + 1
                prev_e["miss_count"] = 0
                prev_e["stale"] = False
                if prev_e["est_receptacle"] != "Floor":
                    prev_e["ever_on_surface"] = True
                self._refresh_state_fields(prev_e)

            # 离线真值误差遥测（仅供评测脚本读取汇总）
            if eval_gt_provider is not None:
                try:
                    gt_pos = eval_gt_provider(cn)
                    if gt_pos is not None:
                        err_cm = float(np.linalg.norm(pos_new - np.asarray(gt_pos, dtype=float))) * 100.0
                        self._eval_err_samples.append({
                            "object": cn,
                            "dist_m": round(d_m, 3),
                            "err_cm": round(err_cm, 2),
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
                    entry["stale"] = True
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
                entry["miss_count"] = int(entry.get("miss_count", 0)) + 1
                if entry["miss_count"] >= 3 and not entry.get("stale"):
                    entry["stale"] = True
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
            self.objects[obj_name]["est_receptacle"] = "HeldByRobot"
            self.objects[obj_name]["est_room"] = room_name
            self.objects[obj_name]["stale"] = False
            self.objects[obj_name]["miss_count"] = 0
            self._refresh_state_fields(self.objects[obj_name])

    def mark_placed(self, obj_name: str, rec_name: str, pos_est: np.ndarray, room_name: str, step: int = 0) -> None:
        entry = {
            "name": obj_name,
            "est_pos": np.asarray(pos_est, dtype=float).copy(),
            "est_receptacle": str(rec_name),
            "est_room": str(room_name),
            "weight_sum": 1.0,
            "confidence": 0.90,
            "last_seen_step": int(step),
            "last_dist_m": 0.65,
            "min_obs_dist_m": 0.65,
            "obs_count": int(self.objects.get(obj_name, {}).get("obs_count", 0)) + 1,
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
        errs = [s["err_cm"] for s in self._eval_err_samples]
        near_errs = [s["err_cm"] for s in self._eval_err_samples if float(s["dist_m"]) < 1.0]
        lats = self._eval_latencies_ms
        return {
            "total_frames": int(self._eval_total_frames),
            "vlm_images_sent": int(self._eval_vlm_images_sent),
            "unique_objects_observed": len(self.objects),
            "avg_latency_ms": round(float(np.mean(lats)), 1) if lats else None,
            "n_3d_samples": len(errs),
            "mean_3d_err_cm": round(float(np.mean(errs)), 2) if errs else None,
            "median_3d_err_cm": round(float(np.median(errs)), 2) if errs else None,
            "near_1m_samples": len(near_errs),
            "near_1m_mean_3d_err_cm": round(float(np.mean(near_errs)), 2) if near_errs else None,
            "near_1m_median_3d_err_cm": round(float(np.median(near_errs)), 2) if near_errs else None,
        }


class VisionPipeline:
    """整合 RGB-D 渲染、开放词汇检测、3D 反投影、SoM 标注与 VisionMap 更新的统一入口。"""

    def __init__(
        self,
        sim: Any,
        backend: str = "grounding_dino",
        box_threshold: Optional[float] = None,
        text_threshold: float = 0.20,
    ):
        self.sim = sim
        self.detector = OpenVocabDetectorClient(
            backend=backend,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )
        self.vision_map = VisionMap(sim.meta)
        sim.vision_pipeline = self
        sim.vision_map = self.vision_map

    def perceive_frame(
        self,
        frame: Dict[str, Any],
        step: int = 0,
        annotate: bool = True,
        update_overlay: bool = True,
    ) -> Dict[str, Any]:
        """对已采集的一帧 RGB-D 执行检测 + 3D 反投影 + 地图更新 + 可选 SoM 标注。"""
        dets_2d, lat_ms = self.detector.detect_rgb(
            frame["rgb"],
            sim_for_mock=self.sim,
            frame_for_mock=frame,
        )
        dets_3d = backproject_frame_detections(dets_2d, frame)
        map_res = self.vision_map.update_from_frame(
            dets_3d,
            frame,
            step=step,
            latency_ms=lat_ms,
            eval_gt_provider=(lambda nm: self.sim.object_pos(nm) if nm in self.sim.meta["objects"] else None),
        )
        if update_overlay:
            self.sim.set_vision_overlay(
                dets_3d,
                src_size=(int(frame["width"]), int(frame["height"])),
            )
        img_b64 = None
        if annotate:
            self.vision_map.set_last_som(dets_3d)
            _, img_b64 = annotate_som_image(
                frame["rgb"],
                dets_3d,
                title_tag=str(frame.get("view_tag") or "front"),
            )
        items_out = [
            {
                "som_id": int(d["som_id"]),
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
    ) -> Dict[str, Any]:
        frame = self.sim.render_head_cam_rgbd(width=width, height=height)
        frame["view_tag"] = "front"
        return self.perceive_frame(frame, step=step, annotate=annotate, update_overlay=True)

    def perceive_frames(
        self,
        frames: List[Dict[str, Any]],
        step: int = 0,
        annotate_best: bool = True,
    ) -> Dict[str, Any]:
        """批量处理 scan_view 采集的多帧 RGB-D，并返回汇总列表与最具信息量的一帧 SoM 图像。"""
        per_view = []
        raw_per_view: List[List[Dict[str, Any]]] = []
        all_events: List[Dict[str, Any]] = []
        for fr in frames:
            res = self.perceive_frame(fr, step=step, annotate=False, update_overlay=True)
            per_view.append({
                "view_tag": res["view_tag"],
                "detections": res["detections"],
                "latency_ms": res["latency_ms"],
            })
            raw_per_view.append(res["detections_raw"])
            all_events.extend(res["events"])
        # 选出检测物体最多的一帧渲染 SoM 标注图（优先 look_down 帧若有地板发现）
        chosen_img_b64 = None
        som_view_tag = ""
        if annotate_best and frames:
            floor_tags = {ev.get("object") for ev in all_events if ev.get("type") == "FLOOR_ANOMALY_VISUAL"}
            best_score = (-1, -1)
            pick_idx = len(frames) - 1
            for idx, pv in enumerate(per_view):
                has_fl = 1 if any(d["name"] in floor_tags for d in pv["detections"]) else 0
                sc = (has_fl, len(pv["detections"]))
                if sc > best_score:
                    best_score = sc
                    pick_idx = idx
            pick_fr = frames[pick_idx]
            pick_raw = raw_per_view[pick_idx]
            som_view_tag = str(pick_fr.get("view_tag") or "scan")
            self.vision_map.set_last_som(pick_raw)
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
