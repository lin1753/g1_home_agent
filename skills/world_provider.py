#!/usr/bin/env python
"""skills/world_provider.py — 感知-执行契约解耦层（OracleWorldProvider vs VisionWorldProvider）。

确保视觉模式下技能层与工作记忆严格仅读取 VisionMap、本体感觉与三值信念（True / False / "unknown"），
严禁未授权读取全屋物体真值坐标、容器/门开关真值、电器开关真值、托盘乘客或占槽真值。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List, Optional

import numpy as np


class WorldObservationProvider(ABC):
    """高层技能与工作记忆读取世界状态的统一契约接口。"""

    is_vision: bool = False

    def __init__(self, sim: Any, blackboard: Optional[Any] = None):
        self.sim = sim
        self.blackboard = blackboard

    @abstractmethod
    def container_open_belief(self, rname: str) -> Any:
        """返回容器/房门是否开启：oracle 返回 bool，vision 返回 True / False / 'unknown'。"""

    @abstractmethod
    def appliance_on_belief(self, aname: str) -> Any:
        """返回电器/水龙头是否开启：oracle 返回 bool，vision 返回 True / False / 'unknown'。"""

    @abstractmethod
    def has_free_slot(self, canon: str) -> Optional[bool]:
        """返回承载体是否有空闲放置槽位：vision 模式返回 None（避免偷窥闭门容器内占用）。"""

    @abstractmethod
    def tray_passengers(self) -> List[str]:
        """返回托盘上的乘客列表：vision 模式仅在双手端持 Tray 时返回本体附着乘客。"""

    @abstractmethod
    def unexplored_containers(self) -> List[str]:
        """返回尚未打开探索的封闭容器列表。"""

    @abstractmethod
    def closed_room_doors(self) -> List[str]:
        """返回已知关闭的室内房门列表。"""

    def held_object_proprio_pos(self, canon: str) -> np.ndarray:
        """根据机器人本体抓握站点估算手持物体 3D 位姿，严禁读取 sim.object_pos(canon)。"""
        sim = self.sim
        if getattr(sim, "held_bimanual", None) == canon:
            r_pos = np.asarray(sim.d.site_xpos[sim._grasp_site_id("right")], dtype=float)
            l_pos = np.asarray(sim.d.site_xpos[sim._grasp_site_id("left")], dtype=float)
            return 0.5 * (r_pos + l_pos)
        side = sim.hand_holding(canon)
        if side in ("right", "left"):
            return np.asarray(sim.d.site_xpos[sim._grasp_site_id(side)], dtype=float).copy()
        px, py, pz, _ = sim.robot_pose()
        return np.array([float(px), float(py), float(pz)], dtype=float)


class OracleWorldProvider(WorldObservationProvider):
    """Oracle 模式：直接查询仿真器真实状态（供 V4.2 回归与上界基线 V0_ORACLE 使用）。"""

    is_vision = False

    def container_open_belief(self, rname: str) -> Any:
        return self.sim.is_container_open(rname)

    def appliance_on_belief(self, aname: str) -> Any:
        return self.sim.is_appliance_on(aname)

    def has_free_slot(self, canon: str) -> Optional[bool]:
        return self.sim.find_free_slot(canon) is not None

    def tray_passengers(self) -> List[str]:
        return list(self.sim.objects_on_tray())

    def unexplored_containers(self) -> List[str]:
        sim = self.sim
        return [
            r
            for r, rec in sim.meta["receptacles"].items()
            if rec.get("openable")
            and (not rec.get("is_room_door", False))
            and (not sim.is_container_open(r))
            and (r not in sim.discovered_containers)
        ]

    def closed_room_doors(self) -> List[str]:
        sim = self.sim
        return [
            r
            for r, rec in sim.meta["receptacles"].items()
            if rec.get("is_room_door", False) and (not sim.is_container_open(r))
        ]


class VisionWorldProvider(WorldObservationProvider):
    """视觉模式：严格零 GT 泄露，仅消费 WorkingBlackboard 三值信念与本体感觉。"""

    is_vision = True

    def container_open_belief(self, rname: str) -> Any:
        rec = self.sim.meta.get("receptacles", {}).get(rname) or {}
        if not rec.get("openable"):
            return None
        if self.blackboard is not None:
            cat = "room_doors" if rec.get("is_room_door") else "containers"
            info = (self.blackboard.spatial_belief.get(cat) or {}).get(rname)
            if isinstance(info, dict) and isinstance(info.get("is_open"), bool):
                return bool(info["is_open"])
        return "unknown"

    def appliance_on_belief(self, aname: str) -> Any:
        if self.blackboard is not None:
            info = (self.blackboard.spatial_belief.get("appliances") or {}).get(aname)
            if isinstance(info, dict) and isinstance(info.get("is_on"), bool):
                return bool(info["is_on"])
        return "unknown"

    def has_free_slot(self, canon: str) -> Optional[bool]:
        return None

    def tray_passengers(self) -> List[str]:
        if getattr(self.sim, "held_bimanual", None) == "Tray":
            return list(self.sim.objects_on_tray())
        return []

    def unexplored_containers(self) -> List[str]:
        sim = self.sim
        return [
            r
            for r, rec in sim.meta["receptacles"].items()
            if rec.get("openable")
            and (not rec.get("is_room_door", False))
            and (r not in sim.discovered_containers)
            and (self.container_open_belief(r) is not True)
        ]

    def closed_room_doors(self) -> List[str]:
        sim = self.sim
        return [
            r
            for r, rec in sim.meta["receptacles"].items()
            if rec.get("is_room_door", False) and (self.container_open_belief(r) is False)
        ]


def get_world_provider(sim: Any, blackboard: Optional[Any] = None) -> WorldObservationProvider:
    """根据当前 sim.perception_mode 返回对应的 WorldObservationProvider。"""
    bb = blackboard if blackboard is not None else getattr(sim, "_active_blackboard", None)
    if getattr(sim, "perception_mode", "oracle") != "oracle":
        return VisionWorldProvider(sim, blackboard=bb)
    return OracleWorldProvider(sim, blackboard=bb)
