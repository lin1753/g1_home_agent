#!/usr/bin/env python
"""build_home_scene.py — 将宇树 G1 Inspire 五指模型与居家厨房/电器/物体合并为 MuJoCo 场景。

产出:
  - models/home_kitchen.xml
  - models/home_kitchen_meta.json

场景布局(单位: m):
  - 地面: [-2.45, 3.10] x [-2.50, 2.35], 木地板贴图
  - 墙体: 北 y=2.35, 西 x=-2.45, 东 x=3.10 (南侧留空便于第三人称全局观察)
  - KitchenCounter (北侧中左): center=(-0.10, 1.85), 2.60 x 0.70 x 0.75
  - Microwave (台面右端): pos=(0.70, 1.85, 0.906), 门朝 -y, 铰链 mw_microjoint
  - Fridge (北侧东段): pos=(2.05, 1.82, 0.946), 门朝 -y, 主门 fridge_fridge_door_joint
  - DiningTable (南侧中央): center=(0.00, -1.25), 1.50 x 0.85 x 0.75
  - SideCabinet + Drawer (西侧): center=(-1.90, 0.20), 0.60 x 1.00 x 0.75, 抽屉滑轨 side_drawer_joint (+x)
  - 6 个可抓取 LightWheel 物体 (每件 0.25kg 显式分配 + 预置非激活 weld):
      GlassCup, Jar, Kettle (台面), HoneyBottle (微波炉内), Juice (冰箱内), FruitBowl (餐桌)
"""
import copy
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.common import ASSETS, MODELS  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROBOT_XML = os.path.join(MODELS, "g1_29dof_inspire_dfq.xml")
OUT_XML = os.path.join(MODELS, "home_kitchen.xml")
OUT_META = os.path.join(MODELS, "home_kitchen_meta.json")

ROBOT_SPAWN_POS = [0.0, 0.25, 0.793]
ROBOT_SPAWN_YAW = math.pi / 2.0  # 面向 +y (厨房操作台)


def yaw_to_quat_str(yaw):
    return f"{math.cos(yaw / 2.0):.8f} 0 0 {math.sin(yaw / 2.0):.8f}"


def _rewrite_asset_file(rel_dir, file_path):
    """把子模型里的相对路径改写为相对于 assets/ 的路径。"""
    return f"{rel_dir}/{file_path}".replace("\\", "/")


def merge_submodel(
    scene_asset_el,
    parent_body_el,
    model_rel_dir,
    prefix,
    pos,
    quat="1 0 0 0",
    body_name=None,
    is_pickupable=False,
    total_mass=0.25,
    extra_weld_list=None,
    extra_joints_out=None,
):
    """合并一个 LightWheel 物体或 RoboCasa 电器 XML 到目标父 body 下，全程加前缀隔离命名空间。"""
    xml_path = os.path.join(ASSETS, model_rel_dir, "model.xml")
    sub_root = ET.parse(xml_path).getroot()

    # 1. 解析原 default class 的属性作为回退(仅 visual material / friction / solref)
    mesh_map = {}
    tex_map = {}
    mat_map = {}

    sub_asset = sub_root.find("asset")
    if sub_asset is not None:
        for ch in sub_asset:
            tag = ch.tag
            attrib = dict(ch.attrib)
            if tag == "mesh":
                old_name = attrib.get("name") or os.path.splitext(os.path.basename(attrib["file"]))[0]
                new_name = f"{prefix}{old_name}"
                mesh_map[old_name] = new_name
                attrib["name"] = new_name
                attrib["file"] = _rewrite_asset_file(model_rel_dir, attrib["file"])
                ET.SubElement(scene_asset_el, "mesh", attrib)
            elif tag == "texture":
                old_name = attrib["name"]
                new_name = f"{prefix}{old_name}"
                tex_map[old_name] = new_name
                attrib["name"] = new_name
                if "file" in attrib:
                    attrib["file"] = _rewrite_asset_file(model_rel_dir, attrib["file"])
                ET.SubElement(scene_asset_el, "texture", attrib)
            elif tag == "material":
                old_name = attrib["name"]
                new_name = f"{prefix}{old_name}"
                mat_map[old_name] = new_name
                attrib["name"] = new_name
                if "texture" in attrib and attrib["texture"] in tex_map:
                    attrib["texture"] = tex_map[attrib["texture"]]
                ET.SubElement(scene_asset_el, "material", attrib)

    # 2. 提取 worldbody/body/body[@name='object'] (或顶层 body)
    wb = sub_root.find("worldbody")
    assert wb is not None
    outer = wb.find("body")
    assert outer is not None
    inner = outer.find("body[@name='object']")
    root_body = copy.deepcopy(inner if inner is not None else outer)

    top_name = body_name or f"{prefix}root"
    root_body.set("name", top_name)
    root_body.set("pos", " ".join(f"{v:g}" for v in pos))
    if quat != "1 0 0 0":
        root_body.set("quat", quat)

    # 如果是可抓取物体，插入 freejoint 并在最后添加 weld 声明
    if is_pickupable:
        fj_name = f"jnt_{top_name}"
        fj = ET.Element("freejoint", {"name": fj_name})
        root_body.insert(0, fj)
        if extra_weld_list is not None:
            extra_weld_list.append((f"weld_{top_name}", top_name))

    # 3. 递归清理所有子节点 (geom / body / joint / site)
    col_geoms = []

    def _walk(elem, is_top=False):
        for ch in list(elem):
            if ch.tag == "geom":
                gclass = ch.attrib.get("class", "")
                if gclass in ("spawn", "region"):
                    elem.remove(ch)
                    continue
                if "name" in ch.attrib:
                    ch.set("name", f"{prefix}{ch.attrib['name']}")
                if gclass == "visual" or (ch.attrib.get("contype") == "0" and ch.attrib.get("conaffinity") == "0"):
                    # 保留 mesh / pos / quat / type / material, 强制 group="2" contype="0" conaffinity="0"
                    keep = {}
                    for k in ("name", "pos", "quat", "size", "type", "mesh", "rgba"):
                        if k in ch.attrib:
                            keep[k] = ch.attrib[k]
                    if "type" not in keep and "mesh" in keep:
                        keep["type"] = "mesh"
                    if "mesh" in ch.attrib and ch.attrib["mesh"] in mesh_map:
                        keep["mesh"] = mesh_map[ch.attrib["mesh"]]
                    if "material" in ch.attrib and ch.attrib["material"] in mat_map:
                        keep["material"] = mat_map[ch.attrib["material"]]
                    keep["group"] = "2"
                    keep["contype"] = "0"
                    keep["conaffinity"] = "0"
                    keep["density"] = "0"
                    ch.attrib.clear()
                    ch.attrib.update(keep)
                else:
                    # 碰撞 geom -> group="3" contype="1" conaffinity="3"
                    keep = {}
                    for k in ("name", "pos", "quat", "size", "type", "mesh"):
                        if k in ch.attrib:
                            keep[k] = ch.attrib[k]
                    if "type" not in keep and "mesh" in keep:
                        keep["type"] = "mesh"
                    if "mesh" in ch.attrib and ch.attrib["mesh"] in mesh_map:
                        keep["mesh"] = mesh_map[ch.attrib["mesh"]]
                    keep["group"] = "3"
                    keep["contype"] = "1"
                    keep["conaffinity"] = "3"
                    keep["friction"] = "0.8 0.01 0.002"
                    keep["solref"] = "0.005 1"
                    keep["solimp"] = "0.95 0.99 0.001"
                    ch.attrib.clear()
                    ch.attrib.update(keep)
                    col_geoms.append(ch)
            elif ch.tag == "joint":
                old_jn = ch.attrib["name"]
                new_jn = f"{prefix}{old_jn}"
                ch.set("name", new_jn)
                if extra_joints_out is not None:
                    extra_joints_out.append(new_jn)
            elif ch.tag == "site":
                if "name" in ch.attrib:
                    ch.set("name", f"{prefix}{ch.attrib['name']}")
                ch.set("group", "4")
            elif ch.tag == "body":
                if "name" in ch.attrib:
                    ch.set("name", f"{prefix}{ch.attrib['name']}")
                _walk(ch, is_top=False)

    _walk(root_body, is_top=True)

    # 4. 为可抓取物体显式均匀分配总质量 (避免 density=1.0 导致 0.5g 抖动)
    if is_pickupable:
        assert len(col_geoms) > 0, f"{top_name} 缺少碰撞 geom"
        per_mass = total_mass / len(col_geoms)
        for cg in col_geoms:
            cg.set("mass", f"{per_mass:.6f}")

    parent_body_el.append(root_body)
    return root_body


def add_box_geom(parent, name, pos, size, material=None, rgba=None, is_visual=True, is_collision=True):
    """向 body 添加配对的 group=2 视觉与 group=3 碰撞 box geom。"""
    pos_s = " ".join(f"{v:g}" for v in pos)
    size_s = " ".join(f"{v:g}" for v in size)
    if is_visual:
        va = {
            "name": f"{name}_vis",
            "type": "box",
            "pos": pos_s,
            "size": size_s,
            "group": "2",
            "contype": "0",
            "conaffinity": "0",
            "density": "0",
        }
        if material:
            va["material"] = material
        elif rgba:
            va["rgba"] = rgba
        ET.SubElement(parent, "geom", va)
    if is_collision:
        ET.SubElement(parent, "geom", {
            "name": f"{name}_col",
            "type": "box",
            "pos": pos_s,
            "size": size_s,
            "group": "3",
            "contype": "1",
            "conaffinity": "3",
        })


def build_furniture(worldbody, asset_el, actuator_el):
    """构建房间墙面/地板、KitchenCounter、DiningTable、SideCabinet(含滑动 Drawer)。"""
    # 材质与贴图
    ET.SubElement(asset_el, "texture", {
        "name": "tex_floor",
        "type": "2d",
        "file": "textures/light_wood_parquet.png",
    })
    ET.SubElement(asset_el, "material", {
        "name": "mat_floor",
        "texture": "tex_floor",
        "texrepeat": "8 8",
        "specular": "0.15",
        "shininess": "0.1",
    })
    ET.SubElement(asset_el, "texture", {
        "name": "tex_wood_table",
        "type": "2d",
        "file": "textures/light_wood_planks.png",
    })
    ET.SubElement(asset_el, "material", {
        "name": "mat_wood_table",
        "texture": "tex_wood_table",
        "texrepeat": "2 2",
        "specular": "0.2",
        "shininess": "0.2",
    })
    ET.SubElement(asset_el, "material", {
        "name": "mat_wall",
        "rgba": "0.92 0.90 0.86 1",
        "specular": "0.05",
    })
    ET.SubElement(asset_el, "material", {
        "name": "mat_counter_base",
        "rgba": "0.32 0.36 0.40 1",
        "specular": "0.2",
    })
    ET.SubElement(asset_el, "material", {
        "name": "mat_counter_top",
        "rgba": "0.86 0.85 0.82 1",
        "specular": "0.3",
        "shininess": "0.3",
    })
    ET.SubElement(asset_el, "material", {
        "name": "mat_dark_metal",
        "rgba": "0.18 0.19 0.21 1",
        "specular": "0.5",
    })
    ET.SubElement(asset_el, "material", {
        "name": "mat_drawer_wood",
        "rgba": "0.68 0.52 0.36 1",
        "specular": "0.2",
    })

    # 地板 (视觉 group=2 + 碰撞 group=3)
    ET.SubElement(worldbody, "geom", {
        "name": "floor_vis",
        "type": "plane",
        "pos": "0.325 -0.075 0",
        "size": "4.0 4.0 0.05",
        "group": "2",
        "contype": "0",
        "conaffinity": "0",
        "material": "mat_floor",
    })
    ET.SubElement(worldbody, "geom", {
        "name": "floor_col",
        "type": "plane",
        "pos": "0.325 -0.075 0",
        "size": "4.0 4.0 0.05",
        "group": "3",
        "contype": "1",
        "conaffinity": "3",
        "friction": "0.8 0.01 0.002",
    })

    # 房间墙体 (北 y=2.35, 西 x=-2.45, 东 x=3.10; 南侧留空)
    room_body = ET.SubElement(worldbody, "body", {"name": "room_walls"})
    add_box_geom(room_body, "wall_north", [0.325, 2.40, 1.30], [2.825, 0.05, 1.30], material="mat_wall")
    add_box_geom(room_body, "wall_west", [-2.50, -0.075, 1.30], [0.05, 2.475, 1.30], material="mat_wall")
    add_box_geom(room_body, "wall_east", [3.15, -0.075, 1.30], [0.05, 2.475, 1.30], material="mat_wall")

    # 1. KitchenCounter (center x=-0.10, y=1.85; width=2.60 -> [-1.40, 1.20], depth=0.70 -> [1.50, 2.20], h=0.75)
    counter = ET.SubElement(worldbody, "body", {"name": "KitchenCounter"})
    add_box_geom(counter, "counter_base", [-0.10, 1.86, 0.355], [1.28, 0.33, 0.355], material="mat_counter_base")
    add_box_geom(counter, "counter_top", [-0.10, 1.85, 0.730], [1.30, 0.35, 0.020], material="mat_counter_top")

    # 2. DiningTable (center x=0.0, y=-1.25; width=1.50 -> [-0.75, 0.75], depth=0.85 -> [-1.675, -0.825], h=0.75)
    table = ET.SubElement(worldbody, "body", {"name": "DiningTable"})
    add_box_geom(table, "table_top", [0.0, -1.25, 0.730], [0.75, 0.425, 0.020], material="mat_wood_table")
    for idx, (lx, ly) in enumerate([(-0.67, -1.595), (0.67, -1.595), (-0.67, -0.905), (0.67, -0.905)]):
        add_box_geom(table, f"table_leg_{idx}", [lx, ly, 0.355], [0.03, 0.03, 0.355], material="mat_dark_metal")

    # 3. SideCabinet (center x=-1.90, y=0.20; x in [-2.20, -1.60], y in [-0.30, 0.70], h=0.75, 开口朝 +x)
    cab = ET.SubElement(worldbody, "body", {"name": "SideCabinet"})
    # 底板、背板、两侧板、顶板 (留出中部抽屉腔 x in [-2.14, -1.60], y in [-0.24, 0.24], z in [0.44, 0.69])
    add_box_geom(cab, "cab_top", [-1.90, 0.20, 0.730], [0.30, 0.50, 0.020], material="mat_counter_top")
    add_box_geom(cab, "cab_bottom", [-1.90, 0.20, 0.215], [0.29, 0.49, 0.215], material="mat_counter_base")
    add_box_geom(cab, "cab_back", [-2.17, 0.20, 0.570], [0.03, 0.50, 0.140], material="mat_counter_base")
    add_box_geom(cab, "cab_side_s", [-1.90, -0.27, 0.570], [0.30, 0.03, 0.140], material="mat_counter_base")
    add_box_geom(cab, "cab_side_n", [-1.90, 0.47, 0.570], [0.30, 0.23, 0.140], material="mat_counter_base")

    # 抽屉滑轨子体 (中心 y=0.0, z=0.565, 沿 +x 滑出 0..0.34m)
    drawer = ET.SubElement(cab, "body", {"name": "side_drawer", "pos": "-1.87 0.0 0.565"})
    ET.SubElement(drawer, "inertial", {
        "pos": "0 0 0",
        "mass": "1.8",
        "diaginertia": "0.04 0.04 0.04",
    })
    ET.SubElement(drawer, "joint", {
        "name": "side_drawer_joint",
        "type": "slide",
        "axis": "1 0 0",
        "range": "0 0.34",
        "damping": "5",
    })
    # 抽屉底板、前挡板、后挡板、左右侧板、把手 (局部系)
    add_box_geom(drawer, "drw_bot", [0.0, 0.0, -0.105], [0.24, 0.21, 0.012], material="mat_drawer_wood")
    add_box_geom(drawer, "drw_front", [0.255, 0.0, 0.0], [0.015, 0.235, 0.115], material="mat_drawer_wood")
    add_box_geom(drawer, "drw_back", [-0.235, 0.0, -0.01], [0.012, 0.21, 0.095], material="mat_drawer_wood")
    add_box_geom(drawer, "drw_l", [0.0, 0.20, -0.01], [0.24, 0.012, 0.095], material="mat_drawer_wood")
    add_box_geom(drawer, "drw_r", [0.0, -0.20, -0.01], [0.24, 0.012, 0.095], material="mat_drawer_wood")
    add_box_geom(drawer, "drw_handle", [0.285, 0.0, 0.02], [0.015, 0.08, 0.012], material="mat_dark_metal")

    ET.SubElement(actuator_el, "position", {
        "name": "act_side_drawer",
        "joint": "side_drawer_joint",
        "kp": "60",
        "kv": "12",
        "forcerange": "-40 40",
    })


def build_scene():
    tree = ET.parse(ROBOT_XML)
    root = tree.getroot()
    root.set("model", "g1_home_kitchen")

    # 1. compiler + option + visual
    compiler = root.find("compiler")
    assert compiler is not None
    compiler.set("angle", "radian")
    compiler.set("meshdir", "../assets")
    compiler.set("texturedir", "../assets")

    opt = root.find("option")
    if opt is None:
        opt = ET.Element("option")
        root.insert(1, opt)
    opt.set("integrator", "implicitfast")
    opt.set("timestep", "0.002")

    vis_el = root.find("visual")
    if vis_el is None:
        vis_el = ET.Element("visual")
        root.insert(2, vis_el)
    glob_el = vis_el.find("global")
    if glob_el is None:
        glob_el = ET.SubElement(vis_el, "global")
    glob_el.set("offwidth", "1280")
    glob_el.set("offheight", "960")

    # 2. 给 G1 机器人 mesh 路径加 g1/ 前缀
    asset_el = root.find("asset")
    assert asset_el is not None
    for ch in asset_el.findall("mesh"):
        ch.set("file", f"g1/{ch.attrib['file']}")

    # 3. 调整机器人出生位姿 (面向 +y 厨房台面) & 添加室内灯光
    worldbody = root.find("worldbody")
    assert worldbody is not None
    # 删除原单灯并补充均匀室内主灯 + 补光
    for l in list(worldbody.findall("light")):
        worldbody.remove(l)
    ET.SubElement(worldbody, "light", {
        "name": "light_main",
        "pos": "0.3 0.2 3.2",
        "dir": "0 0 -1",
        "directional": "true",
        "diffuse": "0.85 0.85 0.82",
        "specular": "0.25 0.25 0.25",
    })
    ET.SubElement(worldbody, "light", {
        "name": "light_north_fill",
        "pos": "0.4 -0.8 2.2",
        "dir": "0 0.85 -0.52",
        "directional": "true",
        "diffuse": "0.55 0.55 0.55",
        "castshadow": "false",
    })
    ET.SubElement(worldbody, "light", {
        "name": "light_south_fill",
        "pos": "0.0 1.0 2.2",
        "dir": "0 -0.85 -0.52",
        "directional": "true",
        "diffuse": "0.35 0.35 0.35",
        "castshadow": "false",
    })

    pelvis = worldbody.find("body[@name='pelvis']")
    assert pelvis is not None
    pelvis.set("pos", " ".join(f"{v:g}" for v in ROBOT_SPAWN_POS))
    pelvis.set("quat", yaw_to_quat_str(ROBOT_SPAWN_YAW))

    actuator_el = root.find("actuator")
    assert actuator_el is not None
    eq_el = root.find("equality")
    assert eq_el is not None

    # 4. 房间与固定家具 + 滑轨抽屉
    build_furniture(worldbody, asset_el, actuator_el)

    # 5. 合并 Microwave011 与 Refrigerator031
    mw_joints = []
    merge_submodel(
        asset_el, worldbody, "fixtures/Microwave011", "mw_",
        pos=[0.70, 1.77, 0.906], body_name="Microwave",
        is_pickupable=False, extra_joints_out=mw_joints,
    )
    assert "mw_microjoint" in mw_joints and "mw_Disc001_joint" in mw_joints
    ET.SubElement(actuator_el, "position", {
        "name": "act_mw_door",
        "joint": "mw_microjoint",
        "kp": "20",
        "kv": "4",
        "forcerange": "-30 30",
    })
    ET.SubElement(actuator_el, "position", {
        "name": "act_mw_disc",
        "joint": "mw_Disc001_joint",
        "kp": "20",
        "kv": "4",
        "forcerange": "-20 20",
    })

    fridge_joints = []
    fridge_body = merge_submodel(
        asset_el, worldbody, "fixtures/Refrigerator031", "fridge_",
        pos=[2.05, 1.82, 0.946], body_name="Fridge",
        is_pickupable=False, extra_joints_out=fridge_joints,
    )
    assert "fridge_fridge_door_joint" in fridge_joints
    for j_el in fridge_body.findall(".//joint"):
        if j_el.attrib.get("name") == "fridge_fridge_door_joint":
            j_el.set("range", "0.0 2.25")
    for fj in fridge_joints:
        if fj == "fridge_fridge_door_joint":
            ET.SubElement(actuator_el, "position", {
                "name": "act_fridge_door",
                "joint": fj,
                "kp": "80",
                "kv": "14",
                "forcerange": "-120 120",
            })
        else:
            ET.SubElement(actuator_el, "position", {
                "name": f"act_{fj}",
                "joint": fj,
                "kp": "40",
                "kv": "8",
                "forcerange": "-60 60",
            })

    # 6. 合并 6 个 LightWheel 可抓取物体 (均设 total_mass=0.25kg)
    object_specs = [
        ("GlassCup", "objects/GlassCup002", "cup_", [-0.65, 1.66, 0.828], 0.076, "KitchenCounter"),
        ("Jar", "objects/Jar002", "jar_", [-0.15, 1.66, 0.865], 0.113, "KitchenCounter"),
        ("Kettle", "objects/Kettle001", "kettle_", [-1.08, 1.68, 0.753], 0.001, "KitchenCounter"),
        ("HoneyBottle", "objects/HoneyBottle001", "honey_", [0.695, 1.757, 0.855], 0.066, "Microwave"),
        ("Juice", "objects/Juice001", "juice_", [2.21, 1.65, 0.950], 0.146, "Fridge"),
        ("FruitBowl", "objects/FruitBowl001", "bowl_", [-0.38, -1.02, 0.828], 0.076, "DiningTable"),
    ]
    weld_pairs = []
    for name, rel, prefix, pos, bottom_offset, init_rec in object_specs:
        merge_submodel(
            asset_el, worldbody, rel, prefix, pos=pos, body_name=f"obj_{name}",
            is_pickupable=True, total_mass=0.25, extra_weld_list=weld_pairs,
        )

    # 动态木箱障碍物 (mocap, 默认停在东南角落, 供路径阻塞恢复实验使用)
    obs_body = ET.SubElement(worldbody, "body", {
        "name": "ObstacleBox",
        "mocap": "true",
        "pos": "2.55 -2.05 0.275",
    })
    add_box_geom(obs_body, "obstacle_crate", [0.0, 0.0, 0.0], [0.22, 0.22, 0.275], material="mat_drawer_wood")

    for wname, bname in weld_pairs:
        ET.SubElement(eq_el, "weld", {
            "name": wname,
            "body1": "R_hand_base_link",
            "body2": bname,
            "active": "false",
            "solref": "0.01 1",
            "solimp": "0.95 0.99 0.001",
        })

    # 7. 先去掉旧 keyframe 写出并编译, 再按名生成精确全场景 init keyframe
    old_kf = root.find("keyframe")
    if old_kf is not None:
        root.remove(old_kf)

    os.makedirs(MODELS, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(OUT_XML, encoding="utf-8", xml_declaration=False)

    m_tmp = mujoco.MjModel.from_xml_path(OUT_XML)
    qpos_init = np.zeros(m_tmp.nq, dtype=float)
    base_adr = int(m_tmp.joint("floating_base_joint").qposadr[0])
    qpos_init[base_adr:base_adr + 3] = ROBOT_SPAWN_POS
    qpos_init[base_adr + 3:base_adr + 7] = [
        math.cos(ROBOT_SPAWN_YAW / 2.0), 0.0, 0.0, math.sin(ROBOT_SPAWN_YAW / 2.0),
    ]
    robot_joint_init = {
        "left_shoulder_pitch_joint": 0.2,
        "left_shoulder_roll_joint": 0.2,
        "left_elbow_joint": 1.28,
        "right_shoulder_pitch_joint": 0.2,
        "right_shoulder_roll_joint": -0.2,
        "right_elbow_joint": 1.28,
    }
    for jn, val in robot_joint_init.items():
        qpos_init[int(m_tmp.joint(jn).qposadr[0])] = val

    for name, _, _, pos, _, _ in object_specs:
        jadr = int(m_tmp.joint(f"jnt_obj_{name}").qposadr[0])
        qpos_init[jadr:jadr + 3] = pos
        qpos_init[jadr + 3:jadr + 7] = [1.0, 0.0, 0.0, 0.0]

    ctrl_init = np.zeros(m_tmp.nu, dtype=float)
    for i in range(m_tmp.nu):
        j_id = int(m_tmp.actuator_trnid[i, 0])
        jname = mujoco.mj_id2name(m_tmp, mujoco.mjtObj.mjOBJ_JOINT, j_id)
        if jname in robot_joint_init:
            ctrl_init[i] = robot_joint_init[jname]

    def _fmt(arr):
        return " ".join(f"{x:g}" for x in arr)

    kf_el = ET.SubElement(root, "keyframe")
    ET.SubElement(kf_el, "key", {
        "name": "init",
        "qpos": _fmt(qpos_init),
        "ctrl": _fmt(ctrl_init),
    })

    ET.indent(tree, space="  ")
    tree.write(OUT_XML, encoding="utf-8", xml_declaration=False)
    with open(OUT_XML, "a", encoding="utf-8") as f:
        f.write("\n")

    # 8. 最终编译校验
    m = mujoco.MjModel.from_xml_path(OUT_XML)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    print(f"[build_home_scene] compiled OK: {OUT_XML}")
    print(f"  nq={m.nq}, nv={m.nv}, nu={m.nu}, njnt={m.njnt}, nbody={m.nbody}, neq={m.neq}, nkey={m.nkey}")

    # 9. 输出结构化场景元数据 home_kitchen_meta.json
    meta = {
        "scene_xml": "models/home_kitchen.xml",
        "room_bounds": [-2.45, 3.10, -2.50, 2.35],
        "robot_spawn": {"pos": ROBOT_SPAWN_POS, "yaw": ROBOT_SPAWN_YAW},
        "receptacles": {
            "KitchenCounter": {
                "body": "KitchenCounter",
                "aabb": [-1.40, 1.20, 1.50, 2.20, 0.0, 0.75],
                "surface_z": 0.75,
                "dock_pose": [-0.35, 1.18, math.pi / 2.0],
                "placement_slots": [
                    [-0.90, 1.66, 0.752],
                    [-0.40, 1.66, 0.752],
                    [0.10, 1.66, 0.752],
                ],
                "openable": False,
                "container_joint": None,
                "container_actuator": None,
                "open_val": None,
                "closed_val": None,
            },
            "DiningTable": {
                "body": "DiningTable",
                "aabb": [-0.75, 0.75, -1.675, -0.825, 0.0, 0.75],
                "surface_z": 0.75,
                "dock_pose": [0.0, -0.52, -math.pi / 2.0],
                "placement_slots": [
                    [-0.05, -1.00, 0.752],
                    [0.28, -1.00, 0.752],
                    [0.55, -1.00, 0.752],
                ],
                "openable": False,
                "container_joint": None,
                "container_actuator": None,
                "open_val": None,
                "closed_val": None,
            },
            "SideCabinet": {
                "body": "SideCabinet",
                "aabb": [-2.20, -1.60, -0.30, 0.70, 0.0, 0.75],
                "surface_z": 0.75,
                "dock_pose": [-1.28, 0.10, math.pi],
                "placement_slots": [
                    [-1.85, 0.35, 0.752],
                    [-1.85, -0.05, 0.752],
                ],
                "openable": False,
                "container_joint": None,
                "container_actuator": None,
                "open_val": None,
                "closed_val": None,
            },
            "Microwave": {
                "body": "Microwave",
                "aabb": [0.415, 0.985, 1.52, 2.02, 0.75, 1.062],
                "surface_z": 0.7866,
                "dock_pose": [0.76, 1.17, math.pi / 2.0],
                "placement_slots": [
                    [0.695, 1.757, 0.788],
                ],
                "openable": True,
                "container_joint": "mw_microjoint",
                "container_actuator": "act_mw_door",
                "open_val": -1.35,
                "closed_val": 0.0,
            },
            "Fridge": {
                "body": "Fridge",
                "aabb": [1.59, 2.51, 1.39, 2.25, 0.0, 1.892],
                "surface_z": 0.802,
                "dock_pose": [2.02, 1.09, math.pi / 2.0],
                "placement_slots": [
                    [2.21, 1.65, 0.804],
                ],
                "openable": True,
                "container_joint": "fridge_fridge_door_joint",
                "container_actuator": "act_fridge_door",
                "open_val": 2.10,
                "closed_val": 0.0,
            },
            "Drawer": {
                "body": "side_drawer",
                "aabb": [-2.20, -1.60, -0.24, 0.24, 0.44, 0.69],
                "surface_z": 0.472,
                "dock_pose": [-1.28, 0.10, math.pi],
                "placement_slots": [
                    [-1.60, 0.0, 0.474],
                ],
                "openable": True,
                "container_joint": "side_drawer_joint",
                "container_actuator": "act_side_drawer",
                "open_val": 0.30,
                "closed_val": 0.0,
            },
        },
        "obstacle_box": {
            "body": "ObstacleBox",
            "half_size": [0.22, 0.22, 0.275],
            "default_pos": [2.55, -2.05, 0.275],
        },
        "objects": {
            name: {
                "body": f"obj_{name}",
                "joint": f"jnt_obj_{name}",
                "weld": f"weld_obj_{name}",
                "bottom_offset": bottom_offset,
                "spawn_pos": pos,
                "initial_receptacle": init_rec,
                "pickupable": True,
            }
            for name, _, _, pos, bottom_offset, init_rec in object_specs
        },
    }
    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[build_home_scene] wrote metadata: {OUT_META}")


if __name__ == "__main__":
    build_scene()
