#!/usr/bin/env python
"""build_home_scene.py — 将宇树 G1 Inspire 五指模型与三区居家套间/纯被动容器/物体合并为 MuJoCo 场景。

V2 场景布局 (7.60m x 5.50m, room_bounds=[-4.00, 3.60, -2.70, 2.80]):
  - 厨房北侧: KitchenCounter + 静态 CoffeeMachine036 + 被动铰链 Microwave + 被动铰链 Fridge
  - 厨房东墙: SideCabinet + 纯被动滑轨 Drawer (朝 -x 抽出)
  - 餐厅南中: DiningTable + 装饰餐椅
  - 客厅西/北: 半隔断墙 (partition_wall) 分隔, 客厅地毯 + Sofa + CoffeeTable + TVStand (含 TV 与静态 FlowerVase001)
  - 8 个可抓取 LightWheel 物体 (每件 0.25kg + 非激活 weld):
      GlassCup, Jar, Kettle (KitchenCounter), HoneyBottle (Microwave), Juice (Fridge),
      FruitBowl (DiningTable), Pitcher (CoffeeTable), Plant (TVStand)
  - 6 个门/抽屉把手 <connect> 临时抓握约束 (左右手各 3 个, 完全取代旧电动马达)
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

ROBOT_SPAWN_POS = [0.0, 0.35, 0.793]
ROBOT_SPAWN_YAW = math.pi / 2.0  # 面向 +y (厨房操作台)


def yaw_to_quat_str(yaw):
    return f"{math.cos(yaw / 2.0):.8f} 0 0 {math.sin(yaw / 2.0):.8f}"


def _rewrite_asset_file(rel_dir, file_path):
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
    strip_joints=False,
):
    """合并一个 LightWheel 物体或 RoboCasa 电器 XML 到目标父 body 下，全程加前缀隔离命名空间。"""
    xml_path = os.path.join(ASSETS, model_rel_dir, "model.xml")
    sub_root = ET.parse(xml_path).getroot()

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

    if is_pickupable:
        fj_name = f"jnt_{top_name}"
        fj = ET.Element("freejoint", {"name": fj_name})
        root_body.insert(0, fj)
        if extra_weld_list is not None:
            extra_weld_list.append((f"weld_{top_name}", top_name))

    col_geoms = []

    def _walk(elem):
        for ch in list(elem):
            if ch.tag == "geom":
                gclass = ch.attrib.get("class", "")
                if gclass in ("spawn", "region"):
                    elem.remove(ch)
                    continue
                if "name" in ch.attrib:
                    ch.set("name", f"{prefix}{ch.attrib['name']}")
                if gclass == "visual" or (ch.attrib.get("contype") == "0" and ch.attrib.get("conaffinity") == "0"):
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
                if strip_joints:
                    elem.remove(ch)
                    continue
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
                _walk(ch)

    _walk(root_body)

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


def build_furniture(worldbody, asset_el):
    """构建三区房间墙面/地板、KitchenCounter、DiningTable、东墙 SideCabinet+被动 Drawer、CoffeeTable、TVStand、Sofa 与餐椅。"""
    ET.SubElement(asset_el, "texture", {
        "name": "tex_floor",
        "type": "2d",
        "file": "textures/light_wood_parquet.png",
    })
    ET.SubElement(asset_el, "material", {
        "name": "mat_floor",
        "texture": "tex_floor",
        "texrepeat": "10 10",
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
    ET.SubElement(asset_el, "material", {"name": "mat_wall", "rgba": "0.92 0.90 0.86 1", "specular": "0.05"})
    ET.SubElement(asset_el, "material", {"name": "mat_counter_base", "rgba": "0.32 0.36 0.40 1", "specular": "0.2"})
    ET.SubElement(asset_el, "material", {"name": "mat_counter_top", "rgba": "0.86 0.85 0.82 1", "specular": "0.3", "shininess": "0.3"})
    ET.SubElement(asset_el, "material", {"name": "mat_dark_metal", "rgba": "0.18 0.19 0.21 1", "specular": "0.5"})
    ET.SubElement(asset_el, "material", {"name": "mat_drawer_wood", "rgba": "0.68 0.52 0.36 1", "specular": "0.2"})
    ET.SubElement(asset_el, "material", {"name": "mat_sofa_fabric", "rgba": "0.35 0.44 0.52 1", "specular": "0.08"})
    ET.SubElement(asset_el, "material", {"name": "mat_rug", "rgba": "0.78 0.74 0.68 1", "specular": "0.04"})

    # 地板 ([-4.00, 3.60] x [-2.70, 2.80], 中心 (-0.20, 0.05))
    ET.SubElement(worldbody, "geom", {
        "name": "floor_vis", "type": "plane", "pos": "-0.20 0.05 0", "size": "6.0 6.0 0.05",
        "group": "2", "contype": "0", "conaffinity": "0", "material": "mat_floor",
    })
    ET.SubElement(worldbody, "geom", {
        "name": "floor_col", "type": "plane", "pos": "-0.20 0.05 0", "size": "6.0 6.0 0.05",
        "group": "3", "contype": "1", "conaffinity": "3", "friction": "0.8 0.01 0.002",
    })
    # 客厅地毯 (仅视觉 group=2)
    ET.SubElement(worldbody, "geom", {
        "name": "living_rug_vis", "type": "box", "pos": "-2.75 -0.35 0.002", "size": "1.00 1.40 0.002",
        "group": "2", "contype": "0", "conaffinity": "0", "density": "0", "material": "mat_rug",
    })

    # 外墙与客厅/厨房半隔断墙 (北 y=2.80, 西 x=-4.00, 东 x=3.60; 隔断 x in [-1.55, -1.45], y in [1.20, 2.80])
    room_body = ET.SubElement(worldbody, "body", {"name": "room_walls"})
    add_box_geom(room_body, "wall_north", [-0.20, 2.85, 1.30], [3.90, 0.05, 1.30], material="mat_wall")
    add_box_geom(room_body, "wall_west", [-4.05, 0.05, 1.30], [0.05, 2.85, 1.30], material="mat_wall")
    add_box_geom(room_body, "wall_east", [3.65, 0.05, 1.30], [0.05, 2.85, 1.30], material="mat_wall")
    add_box_geom(room_body, "partition_wall", [-1.50, 2.00, 1.30], [0.05, 0.80, 1.30], material="mat_wall")

    # 1. KitchenCounter (x in [-1.25, 1.45], y in [1.95, 2.65], h=0.75)
    counter = ET.SubElement(worldbody, "body", {"name": "KitchenCounter"})
    add_box_geom(counter, "counter_base", [0.10, 2.31, 0.355], [1.33, 0.33, 0.355], material="mat_counter_base")
    add_box_geom(counter, "counter_top", [0.10, 2.30, 0.730], [1.35, 0.35, 0.020], material="mat_counter_top")

    # 2. DiningTable (x in [-0.65, 0.85], y in [-2.00, -1.15], h=0.75) + 南侧 2 把餐椅
    table = ET.SubElement(worldbody, "body", {"name": "DiningTable"})
    add_box_geom(table, "table_top", [0.10, -1.575, 0.730], [0.75, 0.425, 0.020], material="mat_wood_table")
    for idx, (lx, ly) in enumerate([(-0.57, -1.92), (0.77, -1.92), (-0.57, -1.23), (0.77, -1.23)]):
        add_box_geom(table, f"table_leg_{idx}", [lx, ly, 0.355], [0.03, 0.03, 0.355], material="mat_dark_metal")
    chairs = ET.SubElement(worldbody, "body", {"name": "DiningChairs"})
    for idx, cx in enumerate((-0.25, 0.45)):
        add_box_geom(chairs, f"chair_{idx}_seat", [cx, -2.24, 0.43], [0.21, 0.21, 0.025], material="mat_drawer_wood")
        add_box_geom(chairs, f"chair_{idx}_back", [cx, -2.42, 0.68], [0.21, 0.025, 0.25], material="mat_drawer_wood")
        for lidx, (dx, dy) in enumerate([(-0.17, -0.17), (0.17, -0.17), (-0.17, 0.17), (0.17, 0.17)]):
            add_box_geom(chairs, f"chair_{idx}_leg_{lidx}", [cx + dx, -2.24 + dy, 0.20], [0.022, 0.022, 0.20], material="mat_dark_metal")

    # 3. 东墙 SideCabinet (x in [2.95, 3.55], y in [-0.65, 0.35], h=0.75, 抽屉朝 -x 滑出)
    cab = ET.SubElement(worldbody, "body", {"name": "SideCabinet"})
    add_box_geom(cab, "cab_top", [3.25, -0.15, 0.730], [0.30, 0.50, 0.020], material="mat_counter_top")
    add_box_geom(cab, "cab_bottom", [3.25, -0.15, 0.215], [0.29, 0.49, 0.215], material="mat_counter_base")
    add_box_geom(cab, "cab_back", [3.52, -0.15, 0.570], [0.03, 0.50, 0.140], material="mat_counter_base")
    add_box_geom(cab, "cab_side_s", [3.25, -0.525, 0.570], [0.30, 0.125, 0.140], material="mat_counter_base")
    add_box_geom(cab, "cab_side_n", [3.25, 0.215, 0.570], [0.30, 0.135, 0.140], material="mat_counter_base")

    # 纯被动抽屉滑轨 (中心 y=-0.16, z=0.565, 沿 -x 滑出 0..0.34m, 无驱动器)
    drawer = ET.SubElement(cab, "body", {"name": "side_drawer", "pos": "3.22 -0.16 0.565"})
    ET.SubElement(drawer, "inertial", {"pos": "0 0 0", "mass": "1.6", "diaginertia": "0.04 0.04 0.04"})
    ET.SubElement(drawer, "joint", {
        "name": "side_drawer_joint",
        "type": "slide",
        "axis": "-1 0 0",
        "range": "0 0.34",
        "damping": "1.2",
        "frictionloss": "0.15",
    })
    add_box_geom(drawer, "drw_bot", [0.0, 0.0, -0.105], [0.24, 0.21, 0.012], material="mat_drawer_wood")
    add_box_geom(drawer, "drw_front", [-0.255, 0.0, 0.0], [0.015, 0.235, 0.115], material="mat_drawer_wood")
    add_box_geom(drawer, "drw_back", [0.235, 0.0, -0.01], [0.012, 0.21, 0.095], material="mat_drawer_wood")
    add_box_geom(drawer, "drw_l", [0.0, 0.20, -0.01], [0.24, 0.012, 0.095], material="mat_drawer_wood")
    add_box_geom(drawer, "drw_r", [0.0, -0.20, -0.01], [0.24, 0.012, 0.095], material="mat_drawer_wood")
    add_box_geom(drawer, "drw_handle", [-0.285, 0.0, 0.02], [0.015, 0.08, 0.012], material="mat_dark_metal")

    # 4. 客厅 CoffeeTable (x in [-3.05, -2.15], y in [-1.15, -0.15], h=0.68) & Sofa
    ctable = ET.SubElement(worldbody, "body", {"name": "CoffeeTable"})
    add_box_geom(ctable, "ctable_top", [-2.60, -0.65, 0.660], [0.45, 0.50, 0.020], material="mat_wood_table")
    for idx, (lx, ly) in enumerate([(-2.98, -1.08), (-2.22, -1.08), (-2.98, -0.22), (-2.22, -0.22)]):
        add_box_geom(ctable, f"ctable_leg_{idx}", [lx, ly, 0.320], [0.03, 0.03, 0.320], material="mat_dark_metal")

    sofa = ET.SubElement(worldbody, "body", {"name": "Sofa"})
    add_box_geom(sofa, "sofa_seat", [-3.58, -0.65, 0.22], [0.35, 0.85, 0.22], material="mat_sofa_fabric")
    add_box_geom(sofa, "sofa_back", [-3.84, -0.65, 0.56], [0.10, 0.85, 0.34], material="mat_sofa_fabric")
    add_box_geom(sofa, "sofa_arm_s", [-3.58, -1.42, 0.42], [0.35, 0.08, 0.20], material="mat_sofa_fabric")
    add_box_geom(sofa, "sofa_arm_n", [-3.58, 0.12, 0.42], [0.35, 0.08, 0.20], material="mat_sofa_fabric")

    # 5. 客厅 TVStand (x in [-3.55, -2.05], y in [2.10, 2.65], h=0.72) & 壁挂电视
    tvs = ET.SubElement(worldbody, "body", {"name": "TVStand"})
    add_box_geom(tvs, "tvs_base", [-2.80, 2.38, 0.340], [0.73, 0.26, 0.340], material="mat_counter_base")
    add_box_geom(tvs, "tvs_top", [-2.80, 2.375, 0.700], [0.75, 0.275, 0.020], material="mat_wood_table")
    add_box_geom(tvs, "tv_screen", [-2.80, 2.74, 1.32], [0.55, 0.025, 0.32], material="mat_dark_metal")


def build_scene():
    # 先用机器人模型查询精准 grasp_site 在左右掌根坐标系下的局部坐标
    m_rob = mujoco.MjModel.from_xml_path(ROBOT_XML)
    d_rob = mujoco.MjData(m_rob)
    mujoco.mj_forward(m_rob, d_rob)
    anchors = {}
    for side, bname, sname in [
        ("R", "R_hand_base_link", "right_grasp_site"),
        ("L", "L_hand_base_link", "left_grasp_site"),
    ]:
        bid = m_rob.body(bname).id
        sid = m_rob.site(sname).id
        Rm = d_rob.xmat[bid].reshape(3, 3)
        p_loc = Rm.T @ (d_rob.site_xpos[sid] - d_rob.xpos[bid])
        anchors[side] = " ".join(f"{float(v):.6f}" for v in p_loc)

    tree = ET.parse(ROBOT_XML)
    root = tree.getroot()
    root.set("model", "g1_home_apartment_v2")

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

    asset_el = root.find("asset")
    assert asset_el is not None
    for ch in asset_el.findall("mesh"):
        ch.set("file", f"g1/{ch.attrib['file']}")

    worldbody = root.find("worldbody")
    assert worldbody is not None
    for l in list(worldbody.findall("light")):
        worldbody.remove(l)
    ET.SubElement(worldbody, "light", {
        "name": "light_main", "pos": "-0.2 0.2 3.5", "dir": "0 0 -1",
        "directional": "true", "diffuse": "0.85 0.85 0.82", "specular": "0.25 0.25 0.25",
    })
    ET.SubElement(worldbody, "light", {
        "name": "light_north_fill", "pos": "-0.2 -1.0 2.4", "dir": "0 0.85 -0.52",
        "directional": "true", "diffuse": "0.55 0.55 0.55", "castshadow": "false",
    })
    ET.SubElement(worldbody, "light", {
        "name": "light_south_fill", "pos": "-0.2 1.2 2.4", "dir": "0 -0.85 -0.52",
        "directional": "true", "diffuse": "0.35 0.35 0.35", "castshadow": "false",
    })

    pelvis = worldbody.find("body[@name='pelvis']")
    assert pelvis is not None
    pelvis.set("pos", " ".join(f"{v:g}" for v in ROBOT_SPAWN_POS))
    pelvis.set("quat", yaw_to_quat_str(ROBOT_SPAWN_YAW))

    actuator_el = root.find("actuator")
    assert actuator_el is not None
    eq_el = root.find("equality")
    assert eq_el is not None

    # 1. 建筑、固定家具与纯被动抽屉
    build_furniture(worldbody, asset_el)

    # 2. 合并静态装饰电器/花瓶: CoffeeMachine036 (台面左后) + FlowerVase001 (电视柜左端)
    merge_submodel(
        asset_el, worldbody, "fixtures/CoffeeMachine036", "cm_",
        pos=[-1.12, 2.40, 0.939], body_name="CoffeeMachine",
        is_pickupable=False, strip_joints=True,
    )
    merge_submodel(
        asset_el, worldbody, "objects/FlowerVase001", "fvase_",
        pos=[-3.28, 2.38, 0.916], body_name="FlowerVase",
        is_pickupable=False, strip_joints=True,
    )

    # 3. 合并 Microwave011 (纯被动门铰链 mw_microjoint，不添加 act_mw_door)
    mw_joints = []
    mw_body = merge_submodel(
        asset_el, worldbody, "fixtures/Microwave011", "mw_",
        pos=[0.95, 2.22, 0.906], body_name="Microwave",
        is_pickupable=False, extra_joints_out=mw_joints,
    )
    assert "mw_microjoint" in mw_joints and "mw_Disc001_joint" in mw_joints
    for j_el in mw_body.findall(".//joint"):
        if j_el.attrib.get("name") == "mw_microjoint":
            j_el.set("damping", "0.5")
            j_el.set("frictionloss", "0.15")
    ET.SubElement(actuator_el, "position", {
        "name": "act_mw_disc", "joint": "mw_Disc001_joint", "kp": "20", "kv": "4", "forcerange": "-20 20",
    })

    # 4. 合并 Refrigerator031 (纯被动主门 fridge_fridge_door_joint，不添加 act_fridge_door)
    fridge_joints = []
    fridge_body = merge_submodel(
        asset_el, worldbody, "fixtures/Refrigerator031", "fridge_",
        pos=[2.35, 2.27, 0.946], body_name="Fridge",
        is_pickupable=False, extra_joints_out=fridge_joints,
    )
    assert "fridge_fridge_door_joint" in fridge_joints
    for j_el in fridge_body.findall(".//joint"):
        if j_el.attrib.get("name") == "fridge_fridge_door_joint":
            j_el.set("range", "0.0 2.25")
            j_el.set("damping", "0.8")
            j_el.set("frictionloss", "0.20")
    for fj in fridge_joints:
        if fj != "fridge_fridge_door_joint":
            ET.SubElement(actuator_el, "position", {
                "name": f"act_{fj}", "joint": fj, "kp": "40", "kv": "8", "forcerange": "-60 60",
            })

    # 5. 合并 8 个可抓取 LightWheel 物体 (每件 0.25kg + 非激活 weld)
    object_specs = [
        ("GlassCup", "objects/GlassCup002", "cup_", [-0.55, 2.11, 0.828], 0.076, "KitchenCounter"),
        ("Jar", "objects/Jar002", "jar_", [-0.05, 2.11, 0.865], 0.113, "KitchenCounter"),
        ("Kettle", "objects/Kettle001", "kettle_", [-0.88, 2.10, 0.753], 0.001, "KitchenCounter"),
        ("HoneyBottle", "objects/HoneyBottle001", "honey_", [0.945, 2.207, 0.855], 0.066, "Microwave"),
        ("Juice", "objects/Juice001", "juice_", [2.51, 2.10, 0.950], 0.146, "Fridge"),
        ("FruitBowl", "objects/FruitBowl001", "bowl_", [-0.28, -1.35, 0.828], 0.076, "DiningTable"),
        ("Pitcher", "objects/Pitcher001", "pitcher_", [-2.30, -0.80, 0.796], 0.114, "CoffeeTable"),
        ("Plant", "objects/Plant002", "plant_", [-2.45, 2.25, 0.822], 0.100, "TVStand"),
    ]
    weld_pairs = []
    for name, rel, prefix, pos, bottom_offset, init_rec in object_specs:
        merge_submodel(
            asset_el, worldbody, rel, prefix, pos=pos, body_name=f"obj_{name}",
            is_pickupable=True, total_mass=0.25, extra_weld_list=weld_pairs,
        )

    # 动态木箱障碍物 (默认停靠东南角)
    obs_body = ET.SubElement(worldbody, "body", {
        "name": "ObstacleBox", "mocap": "true", "pos": "3.05 -2.20 0.275",
    })
    add_box_geom(obs_body, "obstacle_crate", [0.0, 0.0, 0.0], [0.22, 0.22, 0.275], material="mat_drawer_wood")

    for wname, bname in weld_pairs:
        ET.SubElement(eq_el, "weld", {
            "name": wname, "body1": "R_hand_base_link", "body2": bname,
            "active": "false", "solref": "0.01 1", "solimp": "0.95 0.99 0.001",
        })

    # 6. 新增 6 个把手 <connect> 约束 (供纯被动门/抽屉物理拉动)
    handle_connects = [
        ("conn_R_drawer", "R_hand_base_link", "side_drawer", anchors["R"]),
        ("conn_L_drawer", "L_hand_base_link", "side_drawer", anchors["L"]),
        ("conn_R_mw", "R_hand_base_link", "mw_door", anchors["R"]),
        ("conn_L_mw", "L_hand_base_link", "mw_door", anchors["L"]),
        ("conn_R_fridge", "R_hand_base_link", "fridge_fridge_door", anchors["R"]),
        ("conn_L_fridge", "L_hand_base_link", "fridge_fridge_door", anchors["L"]),
    ]
    for cname, b1, b2, anc in handle_connects:
        ET.SubElement(eq_el, "connect", {
            "name": cname, "body1": b1, "body2": b2, "anchor": anc,
            "active": "false", "solref": "0.015 1", "solimp": "0.95 0.99 0.001",
        })

    # 7. 重新生成全场景 init keyframe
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
        "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.2, "left_elbow_joint": 1.28,
        "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": -0.2, "right_elbow_joint": 1.28,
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

    kf_el = ET.SubElement(root, "keyframe")
    ET.SubElement(kf_el, "key", {
        "name": "init",
        "qpos": " ".join(f"{x:g}" for x in qpos_init),
        "ctrl": " ".join(f"{x:g}" for x in ctrl_init),
    })

    ET.indent(tree, space="  ")
    tree.write(OUT_XML, encoding="utf-8", xml_declaration=False)
    with open(OUT_XML, "a", encoding="utf-8") as f:
        f.write("\n")

    m = mujoco.MjModel.from_xml_path(OUT_XML)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    print(f"[build_home_scene] V2 compiled OK: {OUT_XML}")
    print(f"  nq={m.nq}, nv={m.nv}, nu={m.nu}, njnt={m.njnt}, nbody={m.nbody}, neq={m.neq}, nkey={m.nkey}")

    meta = {
        "scene_xml": "models/home_kitchen.xml",
        "room_bounds": [-4.00, 3.60, -2.70, 2.80],
        "partition_wall": [-1.55, -1.45, 1.20, 2.80],
        "static_obstacles": [
            {"name": "Sofa", "aabb": [-3.95, -3.25, -1.50, 0.20, 0.0, 0.90]},
            {"name": "DiningChairs", "aabb": [-0.50, 0.70, -2.50, -2.02, 0.0, 0.95]},
        ],
        "robot_spawn": {"pos": ROBOT_SPAWN_POS, "yaw": ROBOT_SPAWN_YAW},
        "hand_anchors": anchors,
        "receptacles": {
            "KitchenCounter": {
                "body": "KitchenCounter",
                "aabb": [-1.25, 1.45, 1.95, 2.65, 0.0, 0.75],
                "surface_z": 0.75,
                "dock_pose": [-0.25, 1.65, math.pi / 2.0],
                "placement_slots": [
                    [-0.75, 2.11, 0.752],
                    [-0.30, 2.11, 0.752],
                    [0.20, 2.11, 0.752],
                ],
                "openable": False,
                "container_joint": None,
                "container_actuator": None,
                "open_val": None,
                "closed_val": None,
            },
            "DiningTable": {
                "body": "DiningTable",
                "aabb": [-0.65, 0.85, -2.00, -1.15, 0.0, 0.75],
                "surface_z": 0.75,
                "dock_pose": [0.10, -0.85, -math.pi / 2.0],
                "placement_slots": [
                    [0.05, -1.33, 0.752],
                    [0.38, -1.33, 0.752],
                    [0.65, -1.33, 0.752],
                ],
                "openable": False,
                "container_joint": None,
                "container_actuator": None,
                "open_val": None,
                "closed_val": None,
            },
            "SideCabinet": {
                "body": "SideCabinet",
                "aabb": [2.95, 3.55, -0.65, 0.35, 0.0, 0.75],
                "surface_z": 0.75,
                "dock_pose": [2.65, -0.06, 0.0],
                "placement_slots": [
                    [3.20, 0.15, 0.752],
                    [3.20, -0.35, 0.752],
                ],
                "openable": False,
                "container_joint": None,
                "container_actuator": None,
                "open_val": None,
                "closed_val": None,
            },
            "CoffeeTable": {
                "body": "CoffeeTable",
                "aabb": [-3.05, -2.15, -1.15, -0.15, 0.0, 0.68],
                "surface_z": 0.68,
                "dock_pose": [-1.84, -0.65, math.pi],
                "placement_slots": [
                    [-2.30, -0.35, 0.682],
                    [-2.30, -0.80, 0.682],
                ],
                "openable": False,
                "container_joint": None,
                "container_actuator": None,
                "open_val": None,
                "closed_val": None,
            },
            "TVStand": {
                "body": "TVStand",
                "aabb": [-3.55, -2.05, 2.10, 2.65, 0.0, 0.72],
                "surface_z": 0.72,
                "dock_pose": [-2.65, 1.80, math.pi / 2.0],
                "placement_slots": [
                    [-2.85, 2.25, 0.722],
                    [-2.45, 2.25, 0.722],
                ],
                "openable": False,
                "container_joint": None,
                "container_actuator": None,
                "open_val": None,
                "closed_val": None,
            },
            "Microwave": {
                "body": "Microwave",
                "aabb": [0.665, 1.235, 1.97, 2.47, 0.75, 1.062],
                "surface_z": 0.7866,
                "dock_pose": [1.01, 1.60, math.pi / 2.0],
                "open_dock_pose": [1.01, 1.60, math.pi / 2.0],
                "placement_slots": [[0.945, 2.12, 0.788]],
                "openable": True,
                "container_joint": "mw_microjoint",
                "container_actuator": None,
                "door_body": "mw_door",
                "handle_geom": "mw_door_handle_main",
                "hinge_axis": "z",
                "connect_R": "conn_R_mw",
                "connect_L": "conn_L_mw",
                "open_val": -1.35,
                "closed_val": 0.0,
            },
            "Fridge": {
                "body": "Fridge",
                "aabb": [1.89, 2.81, 1.84, 2.70, 0.0, 1.892],
                "surface_z": 0.802,
                "dock_pose": [2.30, 1.50, math.pi / 2.0],
                "open_dock_pose": [2.41, 1.62, math.pi / 2.0],
                "placement_slots": [[2.51, 2.10, 0.804]],
                "openable": True,
                "container_joint": "fridge_fridge_door_joint",
                "container_actuator": None,
                "door_body": "fridge_fridge_door",
                "handle_geom": "fridge_fridge_door_handle_main",
                "hinge_axis": "z",
                "connect_R": "conn_R_fridge",
                "connect_L": "conn_L_fridge",
                "open_val": 2.10,
                "closed_val": 0.0,
            },
            "Drawer": {
                "body": "side_drawer",
                "aabb": [2.95, 3.55, -0.40, 0.08, 0.44, 0.69],
                "surface_z": 0.472,
                "dock_pose": [2.65, -0.06, 0.0],
                "open_dock_pose": [2.38, -0.06, 0.0],
                "placement_slots": [[2.76, -0.16, 0.474]],
                "openable": True,
                "container_joint": "side_drawer_joint",
                "container_actuator": None,
                "door_body": "side_drawer",
                "handle_geom": "drw_handle_col",
                "hinge_axis": "-x",
                "connect_R": "conn_R_drawer",
                "connect_L": "conn_L_drawer",
                "open_val": 0.30,
                "closed_val": 0.0,
            },
        },
        "obstacle_box": {
            "body": "ObstacleBox",
            "half_size": [0.22, 0.22, 0.275],
            "default_pos": [3.05, -2.20, 0.275],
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
