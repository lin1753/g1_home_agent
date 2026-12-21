#!/usr/bin/env python
"""build_home_scene.py — 将宇树 G1 Inspire 五指模型与 V4 ~100m² 六区真实两室一厅家居场景合并为 MuJoCo 场景。

V4 场景布局 (12.60m x 8.00m = 100.8 m², room_bounds=[-6.40, 6.20, -5.20, 2.80]):
  1. Kitchen (北中): SinkCounter + Sink001 + Dishwasher034 + Stove003 + RangeHood002 +
     KitchenCounter (内置纯被动下拉门 Oven031 + CoffeeMachine036 + Toaster001 +
     KnifeBlock001 + MugTree001 + PaperTowelHolder001) + Microwave011 + Refrigerator031
  2. DiningRoom (中部): DiningTable (4 把胡桃木餐椅 + 2 餐垫) + 东侧 SideCabinet (含纯被动滑轨 Drawer)
  3. LivingRoom (西北): 隔断墙 + 窗帘风景窗 + 地毯 + Sofa (含抱枕) + CoffeeTable +
     TVStand (壁挂电视 + FlowerVase) + 交互落地灯 LivingLamp
  4. Master Bedroom (东侧独立房间, 经纯被动双向把手 BedroomDoor 进入):
     双人床 Bed + Nightstand (含纯被动 NightstandDrawer + 交互 BedroomLamp) +
     Wardrobe (纯被动铰链柜门) + 风景窗与地毯
  5. Study (西南区): 拱门连通 + StudyDesk (显示器/键盘 + 交互 DeskLamp) + StudyChair + Bookshelf + 窗景
  6. Entryway (东南玄关): 入户大门外观 + 迎宾地垫 + EntryConsole + CoatRack + TrashBin

物理与资产纪律:
  - 全场景 7 个可开合容器/房门均为纯被动关节（ZERO 门/抽屉驱动器），双侧预设 <connect> 把手约束；
  - 14 个可抓取 LightWheel 物体（含 Tray 托盘、Pot 汤锅、Basket 收纳篮等）全部预置左右手 weld 与双手助持 connect；
  - 所有装饰件与地板叠层均为 group=2 零碰撞，碰撞体全部为 group=3。
"""
import copy
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from typing import Optional, Set

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.common import ASSETS, MODELS  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROBOT_XML = os.path.join(MODELS, "g1_29dof_inspire_dfq.xml")
OUT_XML = os.path.join(MODELS, "home_kitchen.xml")
OUT_META = os.path.join(MODELS, "home_kitchen_meta.json")

ROBOT_SPAWN_POS = [0.0, 0.35, 0.793]
ROBOT_SPAWN_YAW = math.pi / 2.0  # 面向 +y (厨房操作区)


def yaw_to_quat_str(yaw: float) -> str:
    return f"{math.cos(yaw / 2.0):.8f} 0 0 {math.sin(yaw / 2.0):.8f}"


def _ensure_procedural_textures() -> None:
    """在 assets/textures/ 下确定性生成可无缝平铺的布艺、地毯与哑光烤漆程序化纹理。"""
    from PIL import Image

    tex_dir = os.path.join(ASSETS, "textures")
    os.makedirs(tex_dir, exist_ok=True)
    n = 512
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:n, 0:n]

    def _save_tile(fname: str, arr: np.ndarray) -> None:
        path = os.path.join(tex_dir, fname)
        if os.path.exists(path):
            return
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        img.save(path, optimize=True)

    # 1) 蓝灰亚麻织物 (Sofa / Bed duvet / StudyChair)
    weave_b = (
        6.5 * np.sin(2.0 * math.pi * xx / 4.0)
        + 6.5 * np.sin(2.0 * math.pi * yy / 4.0)
        + 3.5 * np.sin(2.0 * math.pi * (xx + yy) / 8.0)
        + rng.normal(0.0, 4.0, (n, n))
    )
    base_b = np.array([92.0, 114.0, 134.0], dtype=np.float32)[None, None, :]
    _save_tile("fabric_linen_blue.png", base_b + weave_b[:, :, None])

    # 2) 暖米白粗亚麻布 (Cushions / Bed sheet / Curtains)
    weave_c = (
        4.5 * np.sin(2.0 * math.pi * xx / 4.0)
        + 4.5 * np.sin(2.0 * math.pi * yy / 4.0)
        + rng.normal(0.0, 3.0, (n, n))
    )
    base_c = np.array([224.0, 212.0, 194.0], dtype=np.float32)[None, None, :]
    _save_tile("fabric_cream_weave.png", base_c + weave_c[:, :, None])

    # 3) 暖调圈绒编织地毯 (Living/Bedroom/Study rugs)
    knot = (
        7.5 * np.cos(2.0 * math.pi * xx / 6.0) * np.cos(2.0 * math.pi * yy / 6.0)
        + 4.0 * np.sin(2.0 * math.pi * yy / 12.0)
        + rng.normal(0.0, 5.5, (n, n))
    )
    base_r = np.array([205.0, 196.0, 181.0], dtype=np.float32)[None, None, :]
    _save_tile("rug_woven.png", base_r + knot[:, :, None])

    # 4) 哑光深岩灰烤漆橱柜门纹 (KitchenCounter / SideCabinet / EntryConsole)
    grain_m = (
        2.2 * np.sin(2.0 * math.pi * xx / 16.0)
        + rng.normal(0.0, 2.2, (n, n))
    )
    base_m = np.array([68.0, 81.0, 94.0], dtype=np.float32)[None, None, :]
    _save_tile("cabinet_matte_slate.png", base_m + grain_m[:, :, None])


def _rewrite_asset_file(rel_dir: str, file_path: str) -> str:
    return f"{rel_dir}/{file_path}".replace("\\", "/")


def merge_submodel(
    scene_asset_el,
    parent_body_el,
    model_rel_dir: str,
    prefix: str,
    pos,
    quat: str = "1 0 0 0",
    body_name: Optional[str] = None,
    is_pickupable: bool = False,
    total_mass: float = 0.25,
    extra_weld_list=None,
    extra_joints_out=None,
    strip_joints: bool = False,
    keep_joints: Optional[Set[str]] = None,
    strip_collision: bool = False,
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
                is_vis = gclass == "visual" or (
                    ch.attrib.get("contype") == "0" and ch.attrib.get("conaffinity") == "0"
                )
                if strip_collision and not is_vis:
                    elem.remove(ch)
                    continue
                if "name" in ch.attrib:
                    ch.set("name", f"{prefix}{ch.attrib['name']}")
                if is_vis:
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
                    keep["contype"] = "4" if is_pickupable else "1"
                    keep["conaffinity"] = "15"
                    keep["condim"] = "4"
                    keep["friction"] = "1.80 0.040 0.010" if top_name == "obj_Tray" else "0.90 0.015 0.003"
                    keep["solref"] = "0.010 1.2" if top_name == "obj_Tray" else "0.006 1"
                    keep["solimp"] = "0.95 0.99 0.001"
                    ch.attrib.clear()
                    ch.attrib.update(keep)
                    col_geoms.append(ch)
            elif ch.tag == "joint":
                old_jn = ch.attrib["name"]
                if strip_joints or (keep_joints is not None and old_jn not in keep_joints):
                    elem.remove(ch)
                    continue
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

    if top_name == "obj_Tray":
        rim_specs = [
            ("tray_rim_y_pos", "0.0 0.105 0.034", "0.194 0.005 0.014"),
            ("tray_rim_y_neg", "0.0 -0.105 0.034", "0.194 0.005 0.014"),
            ("tray_rim_x_pos", "0.194 0.0 0.034", "0.005 0.105 0.014"),
            ("tray_rim_x_neg", "-0.194 0.0 0.034", "0.005 0.105 0.014"),
        ]
        for rname, rpos, rsize in rim_specs:
            rgeom = ET.Element(
                "geom",
                {
                    "name": rname,
                    "type": "box",
                    "pos": rpos,
                    "size": rsize,
                    "group": "3",
                    "contype": "4",
                    "conaffinity": "15",
                    "condim": "4",
                    "friction": "1.80 0.040 0.010",
                    "solref": "0.010 1.2",
                    "solimp": "0.95 0.99 0.001",
                },
            )
            root_body.append(rgeom)
            col_geoms.append(rgeom)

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
            "conaffinity": "15",
            "condim": "4",
            "friction": "0.90 0.015 0.003",
            "solref": "0.006 1",
            "solimp": "0.95 0.99 0.001",
        })


def _add_wall_box(parent, walls_meta, name, x0, x1, y0, y1, z0=0.0, z1=2.70, material="mat_wall"):
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    hx, hy, hz = 0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)
    add_box_geom(parent, name, [cx, cy, cz], [hx, hy, hz], material=material)
    walls_meta.append([round(x0, 3), round(x1, 3), round(y0, 3), round(y1, 3)])


def _add_window_with_curtains(parent, name, x_wall, y_mid, z_mid, face_dir_x, material_view):
    """在西墙或东墙添加带窗框、窗台与两侧织物窗帘的纯视觉风景窗。"""
    sx = 1.0 if face_dir_x > 0 else -1.0  # +1 表示朝室内方向 (+x), -1 表示 (-x)
    add_box_geom(parent, f"{name}_pane", [x_wall + sx * 0.004, y_mid, z_mid], [0.004, 0.78, 0.52], material=material_view, is_collision=False)
    add_box_geom(parent, f"{name}_top", [x_wall + sx * 0.015, y_mid, z_mid + 0.545], [0.014, 0.84, 0.030], material="mat_walnut", is_collision=False)
    add_box_geom(parent, f"{name}_bot", [x_wall + sx * 0.024, y_mid, z_mid - 0.545], [0.025, 0.86, 0.030], material="mat_walnut", is_collision=False)
    add_box_geom(parent, f"{name}_n", [x_wall + sx * 0.015, y_mid + 0.81, z_mid], [0.014, 0.030, 0.55], material="mat_walnut", is_collision=False)
    add_box_geom(parent, f"{name}_s", [x_wall + sx * 0.015, y_mid - 0.81, z_mid], [0.014, 0.030, 0.55], material="mat_walnut", is_collision=False)
    add_box_geom(parent, f"{name}_mul", [x_wall + sx * 0.010, y_mid, z_mid], [0.008, 0.015, 0.52], material="mat_walnut", is_collision=False)
    # 两侧布艺窗帘
    add_box_geom(parent, f"{name}_curt_n", [x_wall + sx * 0.035, y_mid + 0.96, z_mid - 0.12], [0.028, 0.16, 0.82], material="mat_curtain", is_collision=False)
    add_box_geom(parent, f"{name}_curt_s", [x_wall + sx * 0.035, y_mid - 0.96, z_mid - 0.12], [0.028, 0.16, 0.82], material="mat_curtain", is_collision=False)


def build_furniture(worldbody, asset_el):
    """构建 V4 12.60m×8.00m 写实两室一厅六区公寓建筑、固定家具与纯被动门/抽屉。"""
    _ensure_procedural_textures()
    ET.SubElement(asset_el, "texture", {
        "name": "tex_skybox", "type": "skybox", "builtin": "gradient",
        "rgb1": "0.86 0.89 0.92", "rgb2": "0.64 0.69 0.74",
        "width": "256", "height": "256",
    })
    tex_defs = [
        ("tex_floor", "textures/light_wood_parquet.png"),
        ("tex_wood_table", "textures/light_wood_planks.png"),
        ("tex_warm_wood", "textures/warm_wood_parquet.png"),
        ("tex_dark_parquet", "textures/dark_wood_parquet.png"),
        ("tex_wall", "textures/cream-plaster.png"),
        ("tex_marble_top", "textures/marble_2.png"),
        ("tex_backsplash", "textures/marble_tiles.png"),
        ("tex_granite", "textures/granite.png"),
        ("tex_walnut", "textures/walnut_wood_grain.png"),
        ("tex_dark_wood", "textures/dark_wood_planks.png"),
        ("tex_window_1", "textures/window_bkg1.png"),
        ("tex_window_2", "textures/window_bkg2.png"),
        ("tex_window_3", "textures/window_bkg3.png"),
        ("tex_fabric_blue", "textures/fabric_linen_blue.png"),
        ("tex_fabric_cream", "textures/fabric_cream_weave.png"),
        ("tex_rug_woven", "textures/rug_woven.png"),
        ("tex_cabinet_slate", "textures/cabinet_matte_slate.png"),
    ]
    for tname, tfile in tex_defs:
        ET.SubElement(asset_el, "texture", {"name": tname, "type": "2d", "file": tfile})

    mat_defs = [
        {"name": "mat_floor", "texture": "tex_floor", "texrepeat": "16 11", "specular": "0.18", "shininess": "0.15"},
        {"name": "mat_floor_kitchen", "texture": "tex_granite", "texrepeat": "7 3", "specular": "0.26", "shininess": "0.25"},
        {"name": "mat_floor_bedroom", "texture": "tex_warm_wood", "texrepeat": "4 6", "specular": "0.18", "shininess": "0.15"},
        {"name": "mat_floor_study", "texture": "tex_dark_parquet", "texrepeat": "6 4", "specular": "0.16", "shininess": "0.15"},
        {"name": "mat_wood_table", "texture": "tex_wood_table", "texrepeat": "2 2", "specular": "0.22", "shininess": "0.20"},
        {"name": "mat_wall", "texture": "tex_wall", "texrepeat": "10 3", "specular": "0.06"},
        {"name": "mat_counter_top", "texture": "tex_marble_top", "texrepeat": "3 1", "specular": "0.35", "shininess": "0.35"},
        {"name": "mat_backsplash", "texture": "tex_backsplash", "texrepeat": "14 3", "specular": "0.35", "shininess": "0.30"},
        {"name": "mat_walnut", "texture": "tex_walnut", "texrepeat": "2 2", "specular": "0.20", "shininess": "0.22"},
        {"name": "mat_dark_wood", "texture": "tex_dark_wood", "texrepeat": "2 2", "specular": "0.18", "shininess": "0.20"},
        {"name": "mat_window_1", "texture": "tex_window_1", "texrepeat": "1 1", "emission": "0.35", "specular": "0.10"},
        {"name": "mat_window_2", "texture": "tex_window_2", "texrepeat": "1 1", "emission": "0.35", "specular": "0.10"},
        {"name": "mat_window_3", "texture": "tex_window_3", "texrepeat": "1 1", "emission": "0.35", "specular": "0.10"},
        {"name": "mat_counter_base", "texture": "tex_cabinet_slate", "texrepeat": "2 2", "rgba": "0.86 0.90 0.94 1", "specular": "0.22", "shininess": "0.22"},
        {"name": "mat_counter_door", "texture": "tex_cabinet_slate", "texrepeat": "1 1", "rgba": "0.96 0.98 1.0 1", "specular": "0.26", "shininess": "0.28"},
        {"name": "mat_dark_metal", "rgba": "0.18 0.19 0.21 1", "specular": "0.52", "shininess": "0.45"},
        {"name": "mat_drawer_wood", "texture": "tex_walnut", "texrepeat": "1 1", "rgba": "0.95 0.85 0.72 1", "specular": "0.20"},
        {"name": "mat_sofa_fabric", "texture": "tex_fabric_blue", "texrepeat": "3 2", "rgba": "0.92 0.96 1.0 1", "specular": "0.06"},
        {"name": "mat_bed_sheet", "texture": "tex_fabric_cream", "texrepeat": "3 3", "rgba": "0.98 0.97 0.95 1", "specular": "0.04"},
        {"name": "mat_bed_duvet", "texture": "tex_fabric_blue", "texrepeat": "2 2", "rgba": "0.96 0.98 1.0 1", "specular": "0.05"},
        {"name": "mat_cushion", "texture": "tex_fabric_cream", "texrepeat": "1 1", "rgba": "0.96 0.88 0.76 1", "specular": "0.05"},
        {"name": "mat_curtain", "texture": "tex_fabric_cream", "texrepeat": "2 4", "rgba": "0.82 0.78 0.72 1", "specular": "0.04"},
        {"name": "mat_rug", "texture": "tex_rug_woven", "texrepeat": "4 4", "rgba": "0.98 0.95 0.90 1", "specular": "0.03"},
        {"name": "mat_rug_border", "texture": "tex_rug_woven", "texrepeat": "4 4", "rgba": "0.72 0.66 0.58 1", "specular": "0.03"},
        {"name": "mat_rug_bed", "texture": "tex_rug_woven", "texrepeat": "4 4", "rgba": "0.90 0.87 0.82 1", "specular": "0.03"},
        {"name": "mat_mat_entry", "texture": "tex_rug_woven", "texrepeat": "3 2", "rgba": "0.52 0.45 0.39 1", "specular": "0.03"},
        {"name": "mat_door_wood", "texture": "tex_wood_table", "texrepeat": "1 2", "rgba": "0.90 0.78 0.66 1", "specular": "0.18"},
        {"name": "mat_wardrobe", "texture": "tex_fabric_cream", "texrepeat": "2 3", "rgba": "0.96 0.95 0.92 1", "specular": "0.16"},
        {"name": "mat_brass", "rgba": "0.78 0.66 0.36 1", "specular": "0.70", "shininess": "0.60"},
        {"name": "mat_steel", "rgba": "0.75 0.77 0.79 1", "specular": "0.65", "shininess": "0.50"},
        {"name": "mat_monitor_screen", "rgba": "0.12 0.17 0.24 1", "specular": "0.45", "emission": "0.08"},
        {"name": "mat_book_red", "rgba": "0.68 0.24 0.22 1", "specular": "0.08"},
        {"name": "mat_book_blue", "rgba": "0.22 0.38 0.58 1", "specular": "0.08"},
        {"name": "mat_book_green", "rgba": "0.26 0.48 0.34 1", "specular": "0.08"},
    ]
    for md in mat_defs:
        ET.SubElement(asset_el, "material", md)

    # 地板 (x in [-6.40, 6.20], y in [-5.20, 2.80], center (-0.10, -1.20))
    ET.SubElement(worldbody, "geom", {
        "name": "floor_vis", "type": "plane", "pos": "-0.10 -1.20 0", "size": "8.0 6.5 0.05",
        "group": "2", "contype": "0", "conaffinity": "0", "material": "mat_floor",
    })
    ET.SubElement(worldbody, "geom", {
        "name": "floor_col", "type": "plane", "pos": "-0.10 -1.20 0", "size": "8.0 6.5 0.05",
        "group": "3", "contype": "1", "conaffinity": "15", "condim": "4",
        "friction": "0.90 0.015 0.003", "solref": "0.006 1", "solimp": "0.95 0.99 0.001",
    })

    # 各功能区地面拼花/地毯叠层 (纯视觉 group=2)
    floor_overlays = [
        ("floor_kitchen_vis", [-0.10, 1.72, 0.0012], [3.62, 1.07, 0.0010], "mat_floor_kitchen"),
        ("floor_bedroom_vis", [4.88, 0.10, 0.0014], [1.30, 2.68, 0.0010], "mat_floor_bedroom"),
        ("floor_study_vis", [-4.00, -3.92, 0.0014], [2.35, 1.25, 0.0010], "mat_floor_study"),
        ("living_rug_border_vis", [-5.00, -0.62, 0.0020], [1.05, 1.42, 0.0012], "mat_rug_border"),
        ("living_rug_vis", [-5.00, -0.62, 0.0028], [0.99, 1.36, 0.0012], "mat_rug"),
        ("bedroom_rug_vis", [4.95, 0.45, 0.0025], [0.92, 1.18, 0.0012], "mat_rug_bed"),
        ("study_rug_vis", [-4.65, -4.15, 0.0024], [1.10, 0.85, 0.0012], "mat_rug"),
        ("entry_mat_vis", [0.80, -4.82, 0.0028], [0.58, 0.30, 0.0018], "mat_mat_entry"),
    ]
    for nm, p, sz, mat in floor_overlays:
        add_box_geom(worldbody, nm.replace("_vis", ""), p, sz, material=mat, is_collision=False)

    # 墙体 (记录至 walls_meta 供 GridPlanner 使用)
    walls_meta = []
    room_body = ET.SubElement(worldbody, "body", {"name": "room_walls"})
    _add_wall_box(room_body, walls_meta, "wall_north", -6.45, 6.25, 2.80, 2.90)
    # 南侧外墙采用 0.28m 剖面矮墙（物理碰撞与 GridPlanner 边界仍完整封闭，但俯瞰镜头无遮挡）
    _add_wall_box(room_body, walls_meta, "wall_south", -6.45, 6.25, -5.30, -5.20, z0=0.0, z1=0.28)
    _add_wall_box(room_body, walls_meta, "wall_west", -6.50, -6.40, -5.30, 2.90)
    _add_wall_box(room_body, walls_meta, "wall_east", 6.20, 6.30, -5.30, 2.90)

    # 室内隔断墙:
    # 1) 客厅/厨房半隔断
    _add_wall_box(room_body, walls_meta, "partition_kitchen_living", -3.80, -3.70, 1.00, 2.80)
    # 2) 主卧西墙 (留 y in [-2.10, -0.95] 1.15m 门洞供纯被动 BedroomDoor 开关通行)
    _add_wall_box(room_body, walls_meta, "wall_bedroom_west_n", 3.50, 3.60, -0.95, 2.80)
    _add_wall_box(room_body, walls_meta, "wall_bedroom_west_s", 3.50, 3.60, -2.65, -2.10)
    # 3) 主卧南墙 (分隔卧室与玄关)
    _add_wall_box(room_body, walls_meta, "wall_bedroom_south", 3.50, 6.20, -2.65, -2.55)
    # 4) 客厅与书房半隔断 (留 x in [-3.50, -1.60] 宽敞拱廊连通)
    _add_wall_box(room_body, walls_meta, "partition_living_study", -6.40, -3.50, -2.65, -2.55)

    # 卧室门框过梁与门套 (纯视觉 z > 2.08，不挡机器人和门)
    add_box_geom(room_body, "bdoor_lintel", [3.55, -1.525, 2.40], [0.06, 0.59, 0.30], material="mat_wall", is_collision=False)
    add_box_geom(room_body, "bdoor_jamb_n", [3.55, -0.955, 1.05], [0.065, 0.02, 1.05], material="mat_walnut", is_collision=False)
    add_box_geom(room_body, "bdoor_jamb_s", [3.55, -2.095, 1.05], [0.065, 0.02, 1.05], material="mat_walnut", is_collision=False)

    # 踢脚线 (纯视觉: 四周外墙 + 室内隔断墙)
    baseboards = [
        ([0.0, 2.796, 0.045], [6.20, 0.004, 0.045]),
        ([0.0, -5.196, 0.045], [6.20, 0.004, 0.045]),
        ([-6.396, -1.20, 0.045], [0.004, 3.98, 0.045]),
        ([6.196, -1.20, 0.045], [0.004, 3.98, 0.045]),
        ([3.496, 0.92, 0.045], [0.004, 1.85, 0.045]),
        ([3.604, 0.92, 0.045], [0.004, 1.85, 0.045]),
        ([-3.696, 1.90, 0.045], [0.004, 0.88, 0.045]),
        ([-4.95, -2.546, 0.045], [1.42, 0.004, 0.045]),
    ]
    for idx, (bp, bs) in enumerate(baseboards):
        add_box_geom(room_body, f"baseboard_{idx}", bp, bs, material="mat_walnut", is_collision=False)

    # 厨房大理石瓷砖防溅墙 (x in [-3.68, 1.84], y=2.795)
    add_box_geom(room_body, "kitchen_backsplash", [-0.92, 2.795, 1.185], [2.76, 0.004, 0.435], material="mat_backsplash", is_collision=False)

    # 厨房上吊柜 (高悬 z in [1.72, 2.38], 纯视觉)
    for idx, (cx, hw) in enumerate([(-3.20, 0.45), (-0.71, 0.51), (0.685, 0.665)]):
        add_box_geom(room_body, f"upper_cab_{idx}", [cx, 2.625, 2.05], [hw, 0.165, 0.33], material="mat_walnut", is_collision=False)
        add_box_geom(room_body, f"upper_cab_{idx}_trim", [cx, 2.456, 2.05], [hw - 0.03, 0.005, 0.30], material="mat_dark_wood", is_collision=False)
        add_box_geom(room_body, f"upper_cab_{idx}_hdl", [cx, 2.444, 1.86], [0.10, 0.008, 0.012], material="mat_steel", is_collision=False)

    # 三扇带窗帘的风景窗 (客厅西墙、书房西墙、主卧东墙)
    _add_window_with_curtains(room_body, "win_living", -6.40, 0.70, 1.48, +1.0, "mat_window_2")
    _add_window_with_curtains(room_body, "win_study", -6.40, -3.95, 1.48, +1.0, "mat_window_3")
    _add_window_with_curtains(room_body, "win_bedroom", 6.20, 1.15, 1.48, -1.0, "mat_window_1")

    # 南侧玄关入户门槛与门套底座 (贴合剖面矮墙)
    add_box_geom(room_body, "front_door_sill", [0.80, -5.192, 0.145], [0.52, 0.025, 0.145], material="mat_door_wood", is_collision=False)
    add_box_geom(room_body, "front_door_trim", [0.80, -5.165, 0.275], [0.56, 0.015, 0.015], material="mat_brass", is_collision=False)

    # 挂画 (餐厅东侧与玄关墙面)
    add_box_geom(room_body, "art_frame_dining", [3.490, -0.15, 1.55], [0.010, 0.42, 0.30], material="mat_walnut", is_collision=False)
    add_box_geom(room_body, "art_canvas_dining", [3.484, -0.15, 1.55], [0.006, 0.36, 0.24], material="mat_cushion", is_collision=False)
    add_box_geom(room_body, "art_frame_bedroom", [5.35, 2.790, 1.58], [0.44, 0.010, 0.30], material="mat_walnut", is_collision=False)
    add_box_geom(room_body, "art_canvas_bedroom", [5.35, 2.784, 1.58], [0.38, 0.006, 0.24], material="mat_sofa_fabric", is_collision=False)

    # =========================================================================
    # 1. 厨房 SinkCounter (x in [-3.70, -2.75], y in [1.95, 2.65], h=0.75) 围绕 Sink001 开孔
    # =========================================================================
    sink_cab = ET.SubElement(worldbody, "body", {"name": "SinkCounter"})
    add_box_geom(sink_cab, "sc_base", [-3.225, 2.31, 0.260], [0.465, 0.33, 0.260], material="mat_counter_base")
    add_box_geom(sink_cab, "sc_apron_front", [-3.225, 1.985, 0.480], [0.465, 0.018, 0.230], material="mat_counter_base")
    add_box_geom(sink_cab, "sc_apron_right", [-2.830, 2.31, 0.615], [0.075, 0.33, 0.095], material="mat_counter_base")
    add_box_geom(sink_cab, "sc_top_back", [-3.225, 2.525, 0.730], [0.475, 0.125, 0.020], material="mat_counter_top")
    add_box_geom(sink_cab, "sc_top_front", [-3.225, 1.960, 0.730], [0.475, 0.015, 0.020], material="mat_counter_top")
    add_box_geom(sink_cab, "sc_top_right", [-2.830, 2.185, 0.730], [0.080, 0.215, 0.020], material="mat_counter_top")
    add_box_geom(sink_cab, "sc_panel_0", [-3.44, 1.964, 0.375], [0.20, 0.006, 0.30], material="mat_counter_door", is_collision=False)
    add_box_geom(sink_cab, "sc_panel_1", [-3.01, 1.964, 0.375], [0.20, 0.006, 0.30], material="mat_counter_door", is_collision=False)

    # =========================================================================
    # 2. 厨房主台面 KitchenCounter (x in [-1.25, 1.45], y in [1.95, 2.65], h=0.75) + 下嵌烤箱空腔
    # =========================================================================
    counter = ET.SubElement(worldbody, "body", {"name": "KitchenCounter"})
    add_box_geom(counter, "counter_base_l", [-0.945, 2.31, 0.355], [0.285, 0.33, 0.355], material="mat_counter_base")
    add_box_geom(counter, "counter_base_r", [0.695, 2.31, 0.355], [0.735, 0.33, 0.355], material="mat_counter_base")
    add_box_geom(counter, "counter_oven_plinth", [-0.35, 2.31, 0.055], [0.31, 0.33, 0.055], material="mat_counter_base")
    add_box_geom(counter, "counter_top", [0.10, 2.30, 0.730], [1.35, 0.35, 0.020], material="mat_counter_top")
    for idx, px in enumerate([-0.945, 0.30, 0.99]):
        add_box_geom(counter, f"counter_panel_{idx}", [px, 1.976, 0.375], [0.25, 0.006, 0.30], material="mat_counter_door", is_collision=False)
        add_box_geom(counter, f"counter_hdl_{idx}", [px + 0.14, 1.964, 0.55], [0.010, 0.010, 0.07], material="mat_steel", is_collision=False)

    # =========================================================================
    # 3. DiningTable (x in [-0.65, 0.85], y in [-2.00, -1.15], h=0.75) + 4 把胡桃木餐椅
    # =========================================================================
    table = ET.SubElement(worldbody, "body", {"name": "DiningTable"})
    add_box_geom(table, "table_top", [0.10, -1.575, 0.730], [0.75, 0.425, 0.020], material="mat_wood_table")
    add_box_geom(table, "table_apron_n", [0.10, -1.22, 0.685], [0.68, 0.014, 0.028], material="mat_walnut", is_collision=False)
    add_box_geom(table, "table_apron_s", [0.10, -1.93, 0.685], [0.68, 0.014, 0.028], material="mat_walnut", is_collision=False)
    for idx, (lx, ly) in enumerate([(-0.57, -1.92), (0.77, -1.92), (-0.57, -1.23), (0.77, -1.23)]):
        add_box_geom(table, f"table_leg_{idx}", [lx, ly, 0.355], [0.03, 0.03, 0.355], material="mat_dark_metal")

    chairs = ET.SubElement(worldbody, "body", {"name": "DiningChairs"})
    # 南侧 2 把 + 西侧 1 把 + 东侧 1 把 (北侧保持畅通对接停靠)
    chair_specs = [
        (-0.25, -2.24, 0.0, -0.18),
        (0.45, -2.24, 0.0, -0.18),
        (-0.92, -1.58, -0.18, 0.0),
        (1.12, -1.58, 0.18, 0.0),
    ]
    for idx, (cx, cy, bx_off, by_off) in enumerate(chair_specs):
        add_box_geom(chairs, f"chair_{idx}_seat", [cx, cy, 0.43], [0.20, 0.20, 0.025], material="mat_walnut")
        add_box_geom(chairs, f"chair_{idx}_pad", [cx, cy, 0.460], [0.16, 0.16, 0.008], material="mat_cushion", is_collision=False)
        if abs(by_off) > abs(bx_off):
            add_box_geom(chairs, f"chair_{idx}_back", [cx, cy + by_off, 0.68], [0.20, 0.025, 0.25], material="mat_walnut")
        else:
            add_box_geom(chairs, f"chair_{idx}_back", [cx + bx_off, cy, 0.68], [0.025, 0.20, 0.25], material="mat_walnut")
        for lidx, (dx, dy) in enumerate([(-0.16, -0.16), (0.16, -0.16), (-0.16, 0.16), (0.16, 0.16)]):
            add_box_geom(chairs, f"chair_{idx}_leg_{lidx}", [cx + dx, cy + dy, 0.20], [0.022, 0.022, 0.20], material="mat_dark_metal")

    # =========================================================================
    # 4. 东侧 SideCabinet + 纯被动 Drawer (紧贴 wall_bedroom_west_n 西面 x=3.50)
    # =========================================================================
    cab = ET.SubElement(worldbody, "body", {"name": "SideCabinet"})
    add_box_geom(cab, "cab_top", [3.20, -0.15, 0.730], [0.30, 0.50, 0.020], material="mat_counter_top")
    add_box_geom(cab, "cab_bottom", [3.20, -0.15, 0.215], [0.29, 0.49, 0.215], material="mat_counter_base")
    add_box_geom(cab, "cab_back", [3.47, -0.15, 0.570], [0.03, 0.50, 0.140], material="mat_counter_base")
    add_box_geom(cab, "cab_side_s", [3.20, -0.525, 0.570], [0.30, 0.125, 0.140], material="mat_counter_base")
    add_box_geom(cab, "cab_side_n", [3.20, 0.215, 0.570], [0.30, 0.135, 0.140], material="mat_counter_base")
    add_box_geom(cab, "cab_lower_panel", [2.906, -0.15, 0.22], [0.005, 0.43, 0.18], material="mat_counter_door", is_collision=False)

    drawer = ET.SubElement(cab, "body", {"name": "side_drawer", "pos": "3.17 -0.16 0.565"})
    ET.SubElement(drawer, "inertial", {"pos": "0 0 0", "mass": "1.6", "diaginertia": "0.04 0.04 0.04"})
    ET.SubElement(drawer, "joint", {
        "name": "side_drawer_joint", "type": "slide", "axis": "-1 0 0",
        "range": "0 0.34", "damping": "1.2", "frictionloss": "0.15",
    })
    add_box_geom(drawer, "drw_bot", [0.0, 0.0, -0.105], [0.24, 0.21, 0.012], material="mat_walnut")
    add_box_geom(drawer, "drw_front", [-0.255, 0.0, 0.0], [0.015, 0.235, 0.115], material="mat_walnut")
    add_box_geom(drawer, "drw_back", [0.235, 0.0, -0.01], [0.012, 0.21, 0.095], material="mat_walnut")
    add_box_geom(drawer, "drw_l", [0.0, 0.20, -0.01], [0.24, 0.012, 0.095], material="mat_walnut")
    add_box_geom(drawer, "drw_r", [0.0, -0.20, -0.01], [0.24, 0.012, 0.095], material="mat_walnut")
    add_box_geom(drawer, "drw_handle", [-0.285, 0.0, 0.02], [0.015, 0.08, 0.012], material="mat_steel")

    # =========================================================================
    # 5. 客厅西翼: CoffeeTable + Sofa + TVStand + LivingLamp
    # =========================================================================
    ctable = ET.SubElement(worldbody, "body", {"name": "CoffeeTable"})
    add_box_geom(ctable, "ctable_top", [-4.85, -0.65, 0.660], [0.45, 0.50, 0.020], material="mat_wood_table")
    add_box_geom(ctable, "ctable_apron", [-4.85, -0.65, 0.625], [0.40, 0.45, 0.018], material="mat_walnut", is_collision=False)
    for idx, (lx, ly) in enumerate([(-5.23, -1.08), (-4.47, -1.08), (-5.23, -0.22), (-4.47, -0.22)]):
        add_box_geom(ctable, f"ctable_leg_{idx}", [lx, ly, 0.320], [0.03, 0.03, 0.320], material="mat_dark_metal")

    sofa = ET.SubElement(worldbody, "body", {"name": "Sofa"})
    add_box_geom(sofa, "sofa_seat", [-5.93, -0.65, 0.22], [0.35, 0.88, 0.22], material="mat_sofa_fabric")
    add_box_geom(sofa, "sofa_pad_n", [-5.88, -0.23, 0.445], [0.28, 0.36, 0.022], material="mat_sofa_fabric", is_collision=False)
    add_box_geom(sofa, "sofa_pad_s", [-5.88, -1.07, 0.445], [0.28, 0.36, 0.022], material="mat_sofa_fabric", is_collision=False)
    add_box_geom(sofa, "sofa_back", [-6.19, -0.65, 0.56], [0.10, 0.88, 0.34], material="mat_sofa_fabric")
    add_box_geom(sofa, "sofa_arm_s", [-5.93, -1.45, 0.42], [0.35, 0.08, 0.20], material="mat_sofa_fabric")
    add_box_geom(sofa, "sofa_arm_n", [-5.93, 0.15, 0.42], [0.35, 0.08, 0.20], material="mat_sofa_fabric")
    add_box_geom(sofa, "sofa_cushion_1", [-6.01, -1.10, 0.56], [0.08, 0.16, 0.15], material="mat_cushion", is_collision=False)
    add_box_geom(sofa, "sofa_cushion_2", [-6.01, -0.20, 0.56], [0.08, 0.16, 0.15], material="mat_cushion", is_collision=False)

    tvs = ET.SubElement(worldbody, "body", {"name": "TVStand"})
    add_box_geom(tvs, "tvs_base", [-5.05, 2.38, 0.340], [0.73, 0.26, 0.340], material="mat_counter_base")
    add_box_geom(tvs, "tvs_top", [-5.05, 2.375, 0.700], [0.75, 0.275, 0.020], material="mat_walnut")
    add_box_geom(tvs, "tv_screen", [-5.05, 2.74, 1.34], [0.60, 0.022, 0.34], material="mat_dark_metal")

    lamp = ET.SubElement(worldbody, "body", {"name": "LivingLamp"})
    add_box_geom(lamp, "lamp_base", [-5.88, -2.10, 0.02], [0.16, 0.16, 0.02], material="mat_brass")
    add_box_geom(lamp, "lamp_pole", [-5.88, -2.10, 0.72], [0.025, 0.025, 0.70], material="mat_brass")
    add_box_geom(lamp, "lamp_switch", [-5.75, -2.10, 1.05], [0.025, 0.025, 0.025], material="mat_steel")
    ET.SubElement(lamp, "geom", {
        "name": "lamp_shade_vis", "type": "cylinder", "pos": "-5.88 -2.10 1.44", "size": "0.18 0.16",
        "group": "2", "contype": "0", "conaffinity": "0", "density": "0", "rgba": "0.55 0.53 0.50 1.0",
    })
    ET.SubElement(worldbody, "light", {
        "name": "light_living_lamp", "pos": "-5.88 -2.10 1.38", "directional": "false",
        "diffuse": "0.0 0.0 0.0", "specular": "0.0 0.0 0.0", "attenuation": "1.0 0.28 0.08",
        "castshadow": "false",
    })

    # =========================================================================
    # 6. 主卧室 Master Bedroom (x in [3.60, 6.20], y in [-2.55, 2.80])
    # =========================================================================
    # 6.1 纯被动室内房门 BedroomDoor (绕南侧门柱 (3.55, -2.08) 顺时针朝室内 -z 摆开 -1.75..0 rad，贴西南角不挡卧室内通道)
    bdoor = ET.SubElement(worldbody, "body", {"name": "BedroomDoor", "pos": "3.55 -2.08 0.0"})
    ET.SubElement(bdoor, "inertial", {"pos": "0 0.54 1.04", "mass": "4.5", "diaginertia": "1.6 1.6 0.45"})
    ET.SubElement(bdoor, "joint", {
        "name": "bedroom_door_joint", "type": "hinge", "axis": "0 0 1",
        "range": "-1.75 0", "damping": "1.1", "frictionloss": "0.18",
    })
    add_box_geom(bdoor, "bdoor_leaf", [0.0, 0.55, 1.04], [0.020, 0.53, 1.02], material="mat_door_wood")
    add_box_geom(bdoor, "bdoor_trim_in", [0.0, 0.55, 1.35], [0.022, 0.36, 0.45], material="mat_walnut", is_collision=False)
    add_box_geom(bdoor, "bdoor_handle_w", [-0.055, 0.92, 0.96], [0.028, 0.060, 0.015], material="mat_brass")
    add_box_geom(bdoor, "bdoor_handle_e", [0.055, 0.92, 0.96], [0.028, 0.060, 0.015], material="mat_brass")

    # 6.2 双人床 Bed (x in [4.65, 6.15], y in [-0.05, 1.35], 与北侧 Wardrobe 及南侧 Nightstand 保留充裕通行通道)
    bed = ET.SubElement(worldbody, "body", {"name": "Bed"})
    add_box_geom(bed, "bed_frame", [5.40, 0.65, 0.16], [0.75, 0.70, 0.16], material="mat_walnut")
    add_box_geom(bed, "bed_headboard", [6.10, 0.65, 0.58], [0.05, 0.72, 0.56], material="mat_dark_wood")
    add_box_geom(bed, "bed_mattress", [5.37, 0.65, 0.38], [0.71, 0.66, 0.08], material="mat_bed_sheet")
    add_box_geom(bed, "bed_duvet", [5.20, 0.65, 0.47], [0.50, 0.67, 0.035], material="mat_bed_duvet", is_collision=False)
    add_box_geom(bed, "bed_pillow_n", [5.90, 0.96, 0.50], [0.15, 0.24, 0.06], material="mat_cushion", is_collision=False)
    add_box_geom(bed, "bed_pillow_s", [5.90, 0.34, 0.50], [0.15, 0.24, 0.06], material="mat_cushion", is_collision=False)

    # 6.3 床头柜 Nightstand (y in [-0.75, -0.15]) + 纯被动抽屉 NightstandDrawer + 台灯 BedroomLamp
    ns = ET.SubElement(worldbody, "body", {"name": "Nightstand"})
    add_box_geom(ns, "ns_top", [5.82, -0.45, 0.700], [0.30, 0.30, 0.020], material="mat_walnut")
    add_box_geom(ns, "ns_bot", [5.82, -0.45, 0.210], [0.29, 0.29, 0.210], material="mat_dark_wood")
    add_box_geom(ns, "ns_back", [6.09, -0.45, 0.550], [0.03, 0.30, 0.130], material="mat_dark_wood")
    add_box_geom(ns, "ns_side_s", [5.82, -0.72, 0.550], [0.30, 0.03, 0.130], material="mat_dark_wood")
    add_box_geom(ns, "ns_side_n", [5.82, -0.18, 0.550], [0.30, 0.03, 0.130], material="mat_dark_wood")

    ns_drw = ET.SubElement(ns, "body", {"name": "ns_drawer", "pos": "5.80 -0.45 0.570"})
    ET.SubElement(ns_drw, "inertial", {"pos": "0 0 0", "mass": "1.2", "diaginertia": "0.03 0.03 0.03"})
    ET.SubElement(ns_drw, "joint", {
        "name": "ns_drawer_joint", "type": "slide", "axis": "-1 0 0",
        "range": "0 0.28", "damping": "1.0", "frictionloss": "0.12",
    })
    add_box_geom(ns_drw, "nsd_bot", [0.0, 0.0, -0.085], [0.22, 0.22, 0.010], material="mat_walnut")
    add_box_geom(ns_drw, "nsd_front", [-0.235, 0.0, 0.0], [0.014, 0.24, 0.105], material="mat_walnut")
    add_box_geom(ns_drw, "nsd_back", [0.215, 0.0, -0.01], [0.010, 0.22, 0.080], material="mat_walnut")
    add_box_geom(ns_drw, "nsd_l", [0.0, 0.21, -0.01], [0.22, 0.010, 0.080], material="mat_walnut")
    add_box_geom(ns_drw, "nsd_r", [0.0, -0.21, -0.01], [0.22, 0.010, 0.080], material="mat_walnut")
    add_box_geom(ns_drw, "nsd_handle", [-0.265, 0.0, 0.01], [0.015, 0.06, 0.012], material="mat_brass")

    blamp = ET.SubElement(worldbody, "body", {"name": "BedroomLamp"})
    add_box_geom(blamp, "blamp_base", [5.95, -0.62, 0.74], [0.08, 0.08, 0.02], material="mat_brass")
    add_box_geom(blamp, "blamp_stem", [5.95, -0.62, 0.87], [0.018, 0.018, 0.12], material="mat_brass")
    add_box_geom(blamp, "blamp_switch", [5.83, -0.62, 0.78], [0.022, 0.022, 0.022], material="mat_steel")
    ET.SubElement(blamp, "geom", {
        "name": "blamp_shade_vis", "type": "cylinder", "pos": "5.95 -0.62 1.04", "size": "0.11 0.10",
        "group": "2", "contype": "0", "conaffinity": "0", "density": "0", "rgba": "0.58 0.54 0.48 1.0",
    })
    ET.SubElement(worldbody, "light", {
        "name": "light_bedroom_lamp", "pos": "5.95 -0.62 1.00", "directional": "false",
        "diffuse": "0.0 0.0 0.0", "specular": "0.0 0.0 0.0", "attenuation": "1.0 0.35 0.10",
        "castshadow": "false",
    })

    # 6.4 双门衣柜 Wardrobe (x in [3.68, 4.68], y in [2.15, 2.75], 右侧固定闭门 + 左侧纯被动 0.48m 柜门)
    wdr = ET.SubElement(worldbody, "body", {"name": "Wardrobe"})
    add_box_geom(wdr, "wdr_bot", [4.18, 2.45, 0.370], [0.49, 0.29, 0.370], material="mat_wardrobe")
    add_box_geom(wdr, "wdr_shelf", [4.18, 2.45, 0.760], [0.48, 0.28, 0.020], material="mat_walnut")
    add_box_geom(wdr, "wdr_back", [4.18, 2.73, 1.40], [0.50, 0.02, 0.64], material="mat_wardrobe")
    add_box_geom(wdr, "wdr_side_w", [3.70, 2.45, 1.40], [0.02, 0.30, 0.64], material="mat_wardrobe")
    add_box_geom(wdr, "wdr_side_e", [4.66, 2.45, 1.40], [0.02, 0.30, 0.64], material="mat_wardrobe")
    add_box_geom(wdr, "wdr_top", [4.18, 2.45, 2.02], [0.50, 0.30, 0.03], material="mat_wardrobe")
    add_box_geom(wdr, "wdr_door_r_leaf", [4.43, 2.135, 1.02], [0.23, 0.015, 0.98], material="mat_wardrobe")
    add_box_geom(wdr, "wdr_door_r_trim", [4.43, 2.118, 1.02], [0.18, 0.004, 0.90], material="mat_door_wood", is_collision=False)
    add_box_geom(wdr, "wdr_door_r_hdl", [4.25, 2.095, 1.00], [0.014, 0.026, 0.09], material="mat_brass", is_collision=False)

    wdoor = ET.SubElement(wdr, "body", {"name": "wardrobe_door", "pos": "3.70 2.15 0.0"})
    ET.SubElement(wdoor, "inertial", {"pos": "0.24 0.0 1.02", "mass": "1.5", "diaginertia": "0.3 0.3 0.1"})
    ET.SubElement(wdoor, "joint", {
        "name": "wardrobe_door_joint", "type": "hinge", "axis": "0 0 1",
        "range": "-1.60 0", "damping": "0.8", "frictionloss": "0.15",
    })
    add_box_geom(wdoor, "wdr_door_leaf", [0.24, -0.015, 1.02], [0.23, 0.015, 0.98], material="mat_wardrobe")
    add_box_geom(wdoor, "wdr_door_trim", [0.24, -0.032, 1.02], [0.18, 0.004, 0.90], material="mat_door_wood", is_collision=False)
    add_box_geom(wdoor, "wdr_door_hdl", [0.42, -0.055, 1.00], [0.014, 0.026, 0.09], material="mat_brass")

    # =========================================================================
    # 7. 书房 Study (x in [-6.40, -1.60], y in [-5.20, -2.65])
    # =========================================================================
    sdesk = ET.SubElement(worldbody, "body", {"name": "StudyDesk"})
    add_box_geom(sdesk, "sdesk_top", [-4.85, -4.75, 0.730], [0.75, 0.35, 0.020], material="mat_walnut")
    add_box_geom(sdesk, "sdesk_pedestal_w", [-5.38, -4.75, 0.355], [0.20, 0.32, 0.355], material="mat_dark_wood")
    add_box_geom(sdesk, "sdesk_leg_ne", [-4.16, -4.46, 0.355], [0.03, 0.03, 0.355], material="mat_dark_metal")
    add_box_geom(sdesk, "sdesk_leg_se", [-4.16, -5.04, 0.355], [0.03, 0.03, 0.355], material="mat_dark_metal")
    # 显示器与键盘 (纯视觉)
    add_box_geom(sdesk, "monitor_stand", [-4.85, -4.96, 0.82], [0.06, 0.04, 0.07], material="mat_dark_metal", is_collision=False)
    add_box_geom(sdesk, "monitor_panel", [-4.85, -4.94, 1.02], [0.28, 0.015, 0.17], material="mat_monitor_screen", is_collision=False)
    add_box_geom(sdesk, "keyboard_vis", [-4.85, -4.72, 0.758], [0.16, 0.065, 0.008], material="mat_dark_metal", is_collision=False)

    schair = ET.SubElement(worldbody, "body", {"name": "StudyChair"})
    add_box_geom(schair, "schair_seat", [-3.72, -4.22, 0.44], [0.21, 0.21, 0.025], material="mat_sofa_fabric")
    add_box_geom(schair, "schair_back", [-3.54, -4.22, 0.72], [0.025, 0.21, 0.26], material="mat_sofa_fabric")
    add_box_geom(schair, "schair_stem", [-3.72, -4.22, 0.22], [0.035, 0.035, 0.21], material="mat_dark_metal")

    dlamp = ET.SubElement(worldbody, "body", {"name": "DeskLamp"})
    add_box_geom(dlamp, "dlamp_base", [-4.30, -4.88, 0.77], [0.075, 0.075, 0.02], material="mat_dark_metal")
    add_box_geom(dlamp, "dlamp_arm", [-4.30, -4.88, 0.93], [0.016, 0.016, 0.14], material="mat_brass")
    add_box_geom(dlamp, "dlamp_switch", [-4.30, -4.72, 0.80], [0.024, 0.024, 0.024], material="mat_steel")
    ET.SubElement(dlamp, "geom", {
        "name": "dlamp_shade_vis", "type": "cylinder", "pos": "-4.30 -4.83 1.09", "size": "0.095 0.075",
        "group": "2", "contype": "0", "conaffinity": "0", "density": "0", "rgba": "0.52 0.52 0.50 1.0",
    })
    ET.SubElement(worldbody, "light", {
        "name": "light_desk_lamp", "pos": "-4.30 -4.83 1.05", "directional": "false",
        "diffuse": "0.0 0.0 0.0", "specular": "0.0 0.0 0.0", "attenuation": "1.0 0.35 0.10",
        "castshadow": "false",
    })

    shelf = ET.SubElement(worldbody, "body", {"name": "Bookshelf"})
    add_box_geom(shelf, "bs_frame", [-6.14, -3.60, 0.90], [0.22, 0.65, 0.90], material="mat_walnut")
    for tier_z in (0.35, 0.78, 1.21):
        for b_idx, (by, bmat, bh) in enumerate([(-4.02, "mat_book_red", 0.14), (-3.84, "mat_book_blue", 0.16), (-3.45, "mat_book_green", 0.15), (-3.22, "mat_book_red", 0.13)]):
            add_box_geom(shelf, f"book_{tier_z:.2f}_{b_idx}", [-5.90, by, tier_z + bh], [0.07, 0.035, bh], material=bmat, is_collision=False)

    # =========================================================================
    # 8. 玄关 Entryway (x in [-1.60, 6.20], y in [-5.20, -2.65])
    # =========================================================================
    econsole = ET.SubElement(worldbody, "body", {"name": "EntryConsole"})
    add_box_geom(econsole, "ec_top", [4.80, -4.82, 0.760], [0.60, 0.28, 0.020], material="mat_walnut")
    add_box_geom(econsole, "ec_base", [4.80, -4.82, 0.370], [0.56, 0.25, 0.370], material="mat_counter_base")

    tbin = ET.SubElement(worldbody, "body", {"name": "TrashBin"})
    add_box_geom(tbin, "trash_body", [3.75, -4.85, 0.225], [0.16, 0.16, 0.225], material="mat_dark_metal")

    crack = ET.SubElement(worldbody, "body", {"name": "CoatRack"})
    add_box_geom(crack, "coat_base", [5.85, -4.85, 0.025], [0.18, 0.18, 0.025], material="mat_dark_metal")
    add_box_geom(crack, "coat_pole", [5.85, -4.85, 0.88], [0.025, 0.025, 0.85], material="mat_walnut")

    return walls_meta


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
    root.set("model", "g1_home_apartment_v4")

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
    opt.set("iterations", "80")
    opt.set("noslip_iterations", "3")

    vis_el = root.find("visual")
    if vis_el is None:
        vis_el = ET.Element("visual")
        root.insert(2, vis_el)
    glob_el = vis_el.find("global")
    if glob_el is None:
        glob_el = ET.SubElement(vis_el, "global")
    glob_el.set("offwidth", "1280")
    glob_el.set("offheight", "960")
    qual_el = vis_el.find("quality")
    if qual_el is None:
        qual_el = ET.SubElement(vis_el, "quality")
    qual_el.set("shadowsize", "8192")
    qual_el.set("offsamples", "4")
    hl_el = vis_el.find("headlight")
    if hl_el is None:
        hl_el = ET.SubElement(vis_el, "headlight")
    hl_el.set("ambient", "0.22 0.22 0.21")
    hl_el.set("diffuse", "0.32 0.31 0.29")
    hl_el.set("specular", "0.12 0.12 0.12")

    asset_el = root.find("asset")
    assert asset_el is not None
    for ch in asset_el.findall("mesh"):
        ch.set("file", f"g1/{ch.attrib['file']}")

    worldbody = root.find("worldbody")
    assert worldbody is not None
    for l in list(worldbody.findall("light")):
        worldbody.remove(l)
    ET.SubElement(worldbody, "light", {
        "name": "light_main", "pos": "-0.20 -1.00 4.6", "dir": "0 0 -1",
        "directional": "true", "diffuse": "0.84 0.82 0.78", "specular": "0.24 0.24 0.24",
    })
    ET.SubElement(worldbody, "light", {
        "name": "light_north_fill", "pos": "-0.50 -2.0 2.9", "dir": "0 0.80 -0.60",
        "directional": "true", "diffuse": "0.42 0.41 0.40", "castshadow": "false",
    })
    ET.SubElement(worldbody, "light", {
        "name": "light_south_fill", "pos": "0.50 1.0 2.9", "dir": "0 -0.80 -0.60",
        "directional": "true", "diffuse": "0.32 0.32 0.31", "castshadow": "false",
    })
    ET.SubElement(worldbody, "light", {
        "name": "light_living_fill", "pos": "-4.80 -0.60 2.6", "directional": "false",
        "diffuse": "0.30 0.29 0.27", "specular": "0.08 0.08 0.08",
        "attenuation": "1.0 0.10 0.02", "castshadow": "false",
    })
    ET.SubElement(worldbody, "light", {
        "name": "light_bedroom_fill", "pos": "4.90 0.20 2.6", "directional": "false",
        "diffuse": "0.28 0.27 0.25", "specular": "0.08 0.08 0.08",
        "attenuation": "1.0 0.12 0.02", "castshadow": "false",
    })

    pelvis = worldbody.find("body[@name='pelvis']")
    assert pelvis is not None
    pelvis.set("pos", " ".join(f"{v:g}" for v in ROBOT_SPAWN_POS))
    pelvis.set("quat", yaw_to_quat_str(ROBOT_SPAWN_YAW))

    # G1 第一人称视角相机 (位于头盔前缘 +2cm 处朝前下方 26° 注视台面、双手与地面)
    torso_el = worldbody.find(".//body[@name='torso_link']")
    assert torso_el is not None, "未找到 torso_link 挂载 head_cam"
    ET.SubElement(torso_el, "camera", {
        "name": "head_cam", "pos": "0.095 0 0.415",
        "xyaxes": "0 -1 0 0.4384 0 0.8988", "fovy": "70",
    })

    actuator_el = root.find("actuator")
    assert actuator_el is not None
    eq_el = root.find("equality")
    assert eq_el is not None

    # 1. 建筑、固定家具与纯被动抽屉/房门/衣柜
    walls_meta = build_furniture(worldbody, asset_el)

    # 2. 合并厨房设备与生活陈设
    # 2a. Sink001 (保留单手龙头开关 handle_joint)
    sink_joints = []
    sink_body = merge_submodel(
        asset_el, worldbody, "fixtures/Sink001", "sink_",
        pos=[-3.30, 2.14, 0.745], body_name="Sink",
        is_pickupable=False, extra_joints_out=sink_joints,
        keep_joints={"handle_joint"},
    )
    assert "sink_handle_joint" in sink_joints
    for j_el in sink_body.findall(".//joint"):
        if j_el.attrib.get("name") == "sink_handle_joint":
            j_el.set("damping", "1.2")
            j_el.set("frictionloss", "0.15")
    ET.SubElement(worldbody, "geom", {
        "name": "sink_water_vis", "type": "cylinder", "pos": "-3.39 2.18 0.74",
        "size": "0.011 0.17", "group": "2", "contype": "0", "conaffinity": "0",
        "density": "0", "rgba": "0.35 0.72 0.96 0.0",
    })

    # 2b. Dishwasher034 (独立摆放在 SinkCounter 与 Stove 之间, 保留电源键 button_power_joint)
    dw_joints = []
    dw_body = merge_submodel(
        asset_el, worldbody, "fixtures/Dishwasher034", "dw_",
        pos=[-2.445, 2.28, 0.406], body_name="Dishwasher",
        is_pickupable=False, extra_joints_out=dw_joints,
        keep_joints={"button_power_joint"},
    )
    assert "dw_button_power_joint" in dw_joints
    for j_el in dw_body.findall(".//joint"):
        if j_el.attrib.get("name") == "dw_button_power_joint":
            j_el.set("damping", "1.2")
            j_el.set("frictionloss", "0.15")
    ET.SubElement(worldbody, "geom", {
        "name": "dw_led_vis", "type": "sphere", "pos": "-2.71 1.98 0.76",
        "size": "0.012", "group": "2", "contype": "0", "conaffinity": "0",
        "density": "0", "rgba": "0.25 0.22 0.20 1.0",
    })

    # 2c. Stove003 + RangeHood002
    stove_joints = []
    stove_body = merge_submodel(
        asset_el, worldbody, "fixtures/Stove003", "stove_",
        pos=[-1.72, 2.33, 0.466], body_name="Stove",
        is_pickupable=False, extra_joints_out=stove_joints,
        keep_joints={"knob_front_right_joint"},
    )
    assert "stove_knob_front_right_joint" in stove_joints
    for j_el in stove_body.findall(".//joint"):
        if j_el.attrib.get("name") == "stove_knob_front_right_joint":
            j_el.set("damping", "1.2")
            j_el.set("frictionloss", "0.15")
    ET.SubElement(worldbody, "geom", {
        "name": "stove_burner_glow_vis", "type": "cylinder", "pos": "-1.52 2.20 0.935",
        "size": "0.095 0.003", "group": "2", "contype": "0", "conaffinity": "0",
        "density": "0", "rgba": "0.15 0.15 0.16 0.0",
    })

    merge_submodel(
        asset_el, worldbody, "fixtures/RangeHood002", "hood_",
        pos=[-1.72, 2.65, 2.04], body_name="RangeHood",
        is_pickupable=False, strip_joints=True, strip_collision=True,
    )

    # 2d. 下嵌纯被动下拉门烤箱 Oven031 (嵌入 KitchenCounter 中部空腔)
    oven_joints = []
    oven_body = merge_submodel(
        asset_el, worldbody, "fixtures/Oven031", "oven_",
        pos=[-0.35, 2.25, 0.415], body_name="Oven",
        is_pickupable=False, extra_joints_out=oven_joints,
        keep_joints={"door_joint"},
    )
    assert "oven_door_joint" in oven_joints
    for j_el in oven_body.findall(".//joint"):
        if j_el.attrib.get("name") == "oven_door_joint":
            j_el.set("range", "0 0.62")
            j_el.set("damping", "1.8")
            j_el.set("frictionloss", "1.8")
            j_el.set("stiffness", "5.5")

    # 2e. CoffeeMachine036 & Toaster001
    cm_joints = []
    cm_body = merge_submodel(
        asset_el, worldbody, "fixtures/CoffeeMachine036", "cm_",
        pos=[-1.12, 2.40, 0.939], body_name="CoffeeMachine",
        is_pickupable=False, extra_joints_out=cm_joints,
        keep_joints={"Button001_joint"},
    )
    assert "cm_Button001_joint" in cm_joints
    for j_el in cm_body.findall(".//joint"):
        if j_el.attrib.get("name") == "cm_Button001_joint":
            j_el.set("damping", "1.5")
            j_el.set("frictionloss", "0.15")
    ET.SubElement(worldbody, "geom", {
        "name": "cm_led_vis", "type": "sphere", "pos": "-1.12 2.21 1.08",
        "size": "0.012", "group": "2", "contype": "0", "conaffinity": "0",
        "density": "0", "rgba": "0.35 0.12 0.12 1.0",
    })

    toast_joints = []
    toast_body = merge_submodel(
        asset_el, worldbody, "fixtures/Toaster001", "toast_",
        pos=[0.38, 2.40, 0.870], body_name="Toaster",
        is_pickupable=False, extra_joints_out=toast_joints,
        keep_joints={"lever_joint"},
    )
    assert "toast_lever_joint" in toast_joints
    for j_el in toast_body.findall(".//joint"):
        if j_el.attrib.get("name") == "toast_lever_joint":
            j_el.set("damping", "1.5")
            j_el.set("frictionloss", "0.20")
    ET.SubElement(worldbody, "geom", {
        "name": "toast_led_vis", "type": "sphere", "pos": "0.38 2.20 0.89",
        "size": "0.011", "group": "2", "contype": "0", "conaffinity": "0",
        "density": "0", "rgba": "0.25 0.20 0.18 1.0",
    })

    # 静态生活陈设
    static_props = [
        ("objects/KnifeBlock001", "kblock_", [-0.82, 2.50, 0.870], "KnifeBlock", False),
        ("objects/MugTree001", "mugt_", [-0.58, 2.52, 0.752], "MugTree", False),
        ("objects/PaperTowelHolder001", "ptowel_", [-0.30, 2.52, 0.909], "PaperTowelHolder", False),
        ("objects/MugTree001", "study_mugt_", [-5.40, -4.65, 0.752], "StudyMugTree", False),
        ("objects/FlowerVase001", "fvase_", [-5.55, 2.38, 0.916], "FlowerVase", False),
        ("objects/Placemat001", "pm1_", [-0.28, -1.35, 0.751], "Placemat1", True),
        ("objects/Placemat001", "pm2_", [0.42, -1.42, 0.751], "Placemat2", True),
    ]
    for rel, pfx, p, bn, sc in static_props:
        merge_submodel(
            asset_el, worldbody, rel, pfx, pos=p, body_name=bn,
            is_pickupable=False, strip_joints=True, strip_collision=sc,
        )

    # 3. Microwave011 (纯被动门)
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

    # 4. Refrigerator031 (纯被动主门)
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

    # 5. 14 个可抓取 LightWheel 物体 (每件预置右手 weld、左手 weld 与左手双臂辅助 connect)
    object_specs = [
        {"name": "GlassCup", "rel": "objects/GlassCup002", "prefix": "cup_", "pos": [-0.55, 2.11, 0.828],
         "bottom_offset": 0.076, "init_rec": "KitchenCounter", "mass": 0.25, "grasp_type": "cylindrical_side",
         "requires_bimanual": False, "bimanual_half_width": 0.04, "bimanual_grasp_dz": 0.0, "is_tray": False},
        {"name": "Jar", "rel": "objects/Jar002", "prefix": "jar_", "pos": [-0.05, 2.11, 0.865],
         "bottom_offset": 0.113, "init_rec": "KitchenCounter", "mass": 0.25, "grasp_type": "top_pinch",
         "requires_bimanual": False, "bimanual_half_width": 0.05, "bimanual_grasp_dz": 0.0, "is_tray": False},
        {"name": "Kettle", "rel": "objects/Kettle001", "prefix": "kettle_", "pos": [-0.88, 2.10, 0.753],
         "bottom_offset": 0.001, "init_rec": "KitchenCounter", "mass": 0.25, "grasp_type": "handle_pinch",
         "requires_bimanual": False, "bimanual_half_width": 0.08, "bimanual_grasp_dz": 0.09, "is_tray": False},
        {"name": "HoneyBottle", "rel": "objects/HoneyBottle001", "prefix": "honey_", "pos": [0.945, 2.207, 0.855],
         "bottom_offset": 0.066, "init_rec": "Microwave", "mass": 0.25, "grasp_type": "cylindrical_side",
         "requires_bimanual": False, "bimanual_half_width": 0.04, "bimanual_grasp_dz": 0.0, "is_tray": False},
        {"name": "Juice", "rel": "objects/Juice001", "prefix": "juice_", "pos": [2.51, 2.10, 0.950],
         "bottom_offset": 0.146, "init_rec": "Fridge", "mass": 0.25, "grasp_type": "cylindrical_side",
         "requires_bimanual": False, "bimanual_half_width": 0.04, "bimanual_grasp_dz": 0.0, "is_tray": False},
        {"name": "FruitBowl", "rel": "objects/FruitBowl001", "prefix": "bowl_", "pos": [-0.28, -1.35, 0.828],
         "bottom_offset": 0.076, "init_rec": "DiningTable", "mass": 0.25, "grasp_type": "bimanual_or_rim",
         "requires_bimanual": False, "bimanual_half_width": 0.145, "bimanual_grasp_dz": 0.05, "is_tray": False},
        {"name": "Pitcher", "rel": "objects/Pitcher001", "prefix": "pitcher_", "pos": [-4.68, -0.98, 0.796],
         "bottom_offset": 0.114, "init_rec": "CoffeeTable", "mass": 0.25, "grasp_type": "handle_pinch",
         "requires_bimanual": False, "bimanual_half_width": 0.07, "bimanual_grasp_dz": 0.0, "is_tray": False},
        {"name": "Plant", "rel": "objects/Plant002", "prefix": "plant_", "pos": [-4.70, 2.25, 0.822],
         "bottom_offset": 0.100, "init_rec": "TVStand", "mass": 0.25, "grasp_type": "cylindrical_side",
         "requires_bimanual": False, "bimanual_half_width": 0.06, "bimanual_grasp_dz": 0.0, "is_tray": False},
        {"name": "Pot", "rel": "objects/Pot052", "prefix": "pot_", "pos": [-1.72, 2.22, 0.934],
         "bottom_offset": 0.002, "init_rec": "Stove", "mass": 0.60, "grasp_type": "bimanual_handles",
         "requires_bimanual": True, "bimanual_half_width": 0.185, "bimanual_grasp_dz": 0.065, "is_tray": False},
        {"name": "Basket", "rel": "objects/Basket026", "prefix": "basket_", "pos": [3.14, 0.13, 0.752],
         "bottom_offset": 0.002, "init_rec": "SideCabinet", "mass": 0.50, "grasp_type": "bimanual_handles",
         "requires_bimanual": True, "bimanual_half_width": 0.185, "bimanual_grasp_dz": 0.110, "is_tray": False},
        {"name": "Tray", "rel": "objects/Tray001", "prefix": "tray_", "pos": [0.55, -1.42, 0.754],
         "bottom_offset": 0.002, "init_rec": "DiningTable", "mass": 0.40, "grasp_type": "bimanual_handles",
         "requires_bimanual": True, "bimanual_half_width": 0.195, "bimanual_grasp_dz": 0.015, "is_tray": True},
        {"name": "SandwichBread", "rel": "objects/SandwichBread001", "prefix": "bread_", "pos": [0.22, 2.11, 0.764],
         "bottom_offset": 0.012, "init_rec": "KitchenCounter", "mass": 0.15, "grasp_type": "top_pinch",
         "requires_bimanual": False, "bimanual_half_width": 0.05, "bimanual_grasp_dz": 0.0, "is_tray": False},
        {"name": "SoapDispenser", "rel": "objects/SoapDispenser001", "prefix": "soap_", "pos": [-2.82, 2.12, 0.852],
         "bottom_offset": 0.100, "init_rec": "SinkCounter", "mass": 0.25, "grasp_type": "cylindrical_side",
         "requires_bimanual": False, "bimanual_half_width": 0.04, "bimanual_grasp_dz": 0.0, "is_tray": False},
        {"name": "Tupperware", "rel": "objects/Tupperware028", "prefix": "tupp_", "pos": [5.74, -0.34, 0.750],
         "bottom_offset": 0.028, "init_rec": "Nightstand", "mass": 0.25, "grasp_type": "top_pinch",
         "requires_bimanual": False, "bimanual_half_width": 0.07, "bimanual_grasp_dz": 0.0, "is_tray": False},
    ]
    weld_pairs = []
    for sp in object_specs:
        merge_submodel(
            asset_el, worldbody, sp["rel"], sp["prefix"], pos=sp["pos"], body_name=f"obj_{sp['name']}",
            is_pickupable=True, total_mass=sp["mass"], extra_weld_list=weld_pairs,
        )

    # 动态木箱障碍物 (默认停靠东南玄关角落，不挡主干道与入户门)
    obs_body = ET.SubElement(worldbody, "body", {
        "name": "ObstacleBox", "mocap": "true", "pos": "2.40 -4.85 0.275",
    })
    add_box_geom(obs_body, "obstacle_crate", [0.0, 0.0, 0.0], [0.22, 0.22, 0.275], material="mat_drawer_wood")

    for sp in object_specs:
        oname = sp["name"]
        bname = f"obj_{oname}"
        ET.SubElement(eq_el, "weld", {
            "name": f"weld_{bname}", "body1": "R_hand_base_link", "body2": bname,
            "active": "false", "solref": "0.01 1", "solimp": "0.95 0.99 0.001",
        })
        ET.SubElement(eq_el, "weld", {
            "name": f"weld_L_{bname}", "body1": "L_hand_base_link", "body2": bname,
            "active": "false", "solref": "0.01 1", "solimp": "0.95 0.99 0.001",
        })
        ET.SubElement(eq_el, "connect", {
            "name": f"conn_L_{bname}", "body1": "L_hand_base_link", "body2": bname,
            "anchor": anchors["L"], "active": "false", "solref": "0.015 1", "solimp": "0.95 0.99 0.001",
        })

    # 6. 为全场景 7 个纯被动容器/房门/衣柜/抽屉预置左右手把手 <connect> 约束
    handle_connects = [
        ("conn_R_drawer", "R_hand_base_link", "side_drawer", anchors["R"]),
        ("conn_L_drawer", "L_hand_base_link", "side_drawer", anchors["L"]),
        ("conn_R_mw", "R_hand_base_link", "mw_door", anchors["R"]),
        ("conn_L_mw", "L_hand_base_link", "mw_door", anchors["L"]),
        ("conn_R_fridge", "R_hand_base_link", "fridge_fridge_door", anchors["R"]),
        ("conn_L_fridge", "L_hand_base_link", "fridge_fridge_door", anchors["L"]),
        ("conn_R_oven", "R_hand_base_link", "oven_door", anchors["R"]),
        ("conn_L_oven", "L_hand_base_link", "oven_door", anchors["L"]),
        ("conn_R_bdoor", "R_hand_base_link", "BedroomDoor", anchors["R"]),
        ("conn_L_bdoor", "L_hand_base_link", "BedroomDoor", anchors["L"]),
        ("conn_R_nsdrw", "R_hand_base_link", "ns_drawer", anchors["R"]),
        ("conn_L_nsdrw", "L_hand_base_link", "ns_drawer", anchors["L"]),
        ("conn_R_wardrobe", "R_hand_base_link", "wardrobe_door", anchors["R"]),
        ("conn_L_wardrobe", "L_hand_base_link", "wardrobe_door", anchors["L"]),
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
    for sp in object_specs:
        jadr = int(m_tmp.joint(f"jnt_obj_{sp['name']}").qposadr[0])
        qpos_init[jadr:jadr + 3] = sp["pos"]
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
    print(f"[build_home_scene] V4 compiled OK: {OUT_XML}")
    print(f"  nq={m.nq}, nv={m.nv}, nu={m.nu}, njnt={m.njnt}, nbody={m.nbody}, neq={m.neq}, nkey={m.nkey}")

    meta = {
        "scene_xml": "models/home_kitchen.xml",
        "version": "v4",
        "room_bounds": [-6.40, 6.20, -5.20, 2.80],
        "walls": walls_meta,
        "rooms": {
            "Kitchen": {"bounds": [-3.70, 3.50, 0.65, 2.80], "label": "厨房"},
            "DiningRoom": {"bounds": [-3.70, 3.50, -2.60, 0.65], "label": "餐厅"},
            "LivingRoom": {"bounds": [-6.40, -3.70, -2.60, 2.80], "label": "客厅"},
            "Bedroom": {"bounds": [3.55, 6.20, -2.60, 2.80], "label": "主卧"},
            "Study": {"bounds": [-6.40, -1.60, -5.20, -2.60], "label": "书房"},
            "Entryway": {"bounds": [-1.60, 6.20, -5.20, -2.60], "label": "玄关"},
        },
        "static_obstacles": [
            {"name": "Sofa", "aabb": [-6.32, -5.56, -1.55, 0.25, 0.0, 0.90]},
            {"name": "DiningChairs", "aabb": [-0.50, 0.70, -2.48, -2.02, 0.0, 0.95]},
            {"name": "DiningChairW", "aabb": [-1.15, -0.70, -1.80, -1.36, 0.0, 0.95]},
            {"name": "DiningChairE", "aabb": [0.90, 1.35, -1.80, -1.36, 0.0, 0.95]},
            {"name": "LivingLamp", "aabb": [-6.06, -5.70, -2.28, -1.92, 0.0, 1.65]},
            {"name": "Bed", "aabb": [4.64, 6.16, -0.06, 1.36, 0.0, 1.15]},
            {"name": "StudyChair", "aabb": [-3.95, -3.50, -4.45, -3.98, 0.0, 1.00]},
            {"name": "Bookshelf", "aabb": [-6.36, -5.90, -4.28, -2.92, 0.0, 1.82]},
            {"name": "TrashBin", "aabb": [3.57, 3.93, -5.03, -4.67, 0.0, 0.48]},
            {"name": "CoatRack", "aabb": [5.65, 6.05, -5.05, -4.65, 0.0, 1.78]},
        ],
        "robot_spawn": {"pos": ROBOT_SPAWN_POS, "yaw": ROBOT_SPAWN_YAW},
        "hand_anchors": anchors,
        "receptacles": {
            "SinkCounter": {
                "body": "SinkCounter",
                "room": "Kitchen",
                "aabb": [-3.70, -2.75, 1.96, 2.66, 0.0, 0.75],
                "surface_z": 0.75,
                "dock_pose": [-3.24, 1.65, math.pi / 2.0],
                "dock_x_range": [-3.50, -2.85],
                "placement_slots": [
                    [-2.82, 2.12, 0.752],
                    [-2.82, 2.38, 0.752],
                ],
                "openable": False, "container_joint": None, "container_actuator": None,
                "open_val": None, "closed_val": None,
            },
            "Dishwasher": {
                "body": "Dishwasher",
                "room": "Kitchen",
                "aabb": [-2.75, -2.14, 1.94, 2.60, 0.0, 0.812],
                "surface_z": 0.812,
                "dock_pose": [-2.45, 1.62, math.pi / 2.0],
                "placement_slots": [
                    [-2.45, 2.25, 0.814],
                ],
                "openable": False, "container_joint": None, "container_actuator": None,
                "open_val": None, "closed_val": None,
            },
            "Stove": {
                "body": "Stove",
                "room": "Kitchen",
                "aabb": [-2.14, -1.30, 1.93, 2.73, 0.0, 0.932],
                "surface_z": 0.932,
                "dock_pose": [-1.72, 1.62, math.pi / 2.0],
                "dock_x_range": [-1.95, -1.45],
                "placement_slots": [
                    [-1.72, 2.22, 0.934],
                ],
                "openable": False, "container_joint": None, "container_actuator": None,
                "open_val": None, "closed_val": None,
            },
            "KitchenCounter": {
                "body": "KitchenCounter",
                "room": "Kitchen",
                "aabb": [-1.25, 1.45, 1.95, 2.65, 0.0, 0.75],
                "surface_z": 0.75,
                "dock_pose": [-0.25, 1.65, math.pi / 2.0],
                "dock_x_range": [-1.05, 0.65],
                "placement_slots": [
                    [-0.75, 2.11, 0.752],
                    [-0.30, 2.11, 0.752],
                    [0.20, 2.11, 0.752],
                    [0.52, 2.11, 0.752],
                ],
                "openable": False, "container_joint": None, "container_actuator": None,
                "open_val": None, "closed_val": None,
            },
            "DiningTable": {
                "body": "DiningTable",
                "room": "DiningRoom",
                "aabb": [-0.65, 0.85, -2.00, -1.15, 0.0, 0.75],
                "surface_z": 0.75,
                "dock_pose": [0.10, -0.85, -math.pi / 2.0],
                "dock_x_range": [-0.55, 0.75],
                "placement_slots": [
                    [0.00, -1.33, 0.752],
                    [0.20, -1.33, 0.752],
                    [0.55, -1.33, 0.752],
                ],
                "openable": False, "container_joint": None, "container_actuator": None,
                "open_val": None, "closed_val": None,
            },
            "SideCabinet": {
                "body": "SideCabinet",
                "room": "DiningRoom",
                "aabb": [2.90, 3.50, -0.65, 0.35, 0.0, 0.75],
                "surface_z": 0.75,
                "dock_pose": [2.60, -0.06, 0.0],
                "dock_y_range": [-0.50, 0.25],
                "placement_slots": [
                    [3.15, -0.35, 0.752],
                    [3.15, 0.13, 0.752],
                ],
                "openable": False, "container_joint": None, "container_actuator": None,
                "open_val": None, "closed_val": None,
            },
            "CoffeeTable": {
                "body": "CoffeeTable",
                "room": "LivingRoom",
                "aabb": [-5.30, -4.40, -1.15, -0.15, 0.0, 0.68],
                "surface_z": 0.68,
                "dock_pose": [-4.04, -0.65, math.pi],
                "dock_y_range": [-1.05, -0.25],
                "placement_slots": [
                    [-4.66, -0.34, 0.682],
                    [-4.68, -0.98, 0.682],
                ],
                "openable": False, "container_joint": None, "container_actuator": None,
                "open_val": None, "closed_val": None,
            },
            "TVStand": {
                "body": "TVStand",
                "room": "LivingRoom",
                "aabb": [-5.80, -4.30, 2.10, 2.65, 0.0, 0.72],
                "surface_z": 0.72,
                "dock_pose": [-4.90, 1.80, math.pi / 2.0],
                "dock_x_range": [-5.55, -4.50],
                "placement_slots": [
                    [-5.10, 2.25, 0.722],
                    [-4.70, 2.25, 0.722],
                ],
                "openable": False, "container_joint": None, "container_actuator": None,
                "open_val": None, "closed_val": None,
            },
            "Nightstand": {
                "body": "Nightstand",
                "room": "Bedroom",
                "aabb": [5.52, 6.12, -0.75, -0.15, 0.0, 0.72],
                "surface_z": 0.72,
                "dock_pose": [5.18, -0.38, 0.0],
                "dock_y_range": [-0.60, -0.20],
                "placement_slots": [
                    [5.74, -0.34, 0.722],
                ],
                "openable": False, "container_joint": None, "container_actuator": None,
                "open_val": None, "closed_val": None,
            },
            "StudyDesk": {
                "body": "StudyDesk",
                "room": "Study",
                "aabb": [-5.60, -4.10, -5.10, -4.40, 0.0, 0.75],
                "surface_z": 0.75,
                "dock_pose": [-4.85, -4.08, -math.pi / 2.0],
                "dock_x_range": [-5.40, -4.35],
                "placement_slots": [
                    [-4.55, -4.58, 0.752],
                    [-5.15, -4.58, 0.752],
                ],
                "openable": False, "container_joint": None, "container_actuator": None,
                "open_val": None, "closed_val": None,
            },
            "EntryConsole": {
                "body": "EntryConsole",
                "room": "Entryway",
                "aabb": [4.20, 5.40, -5.10, -4.54, 0.0, 0.78],
                "surface_z": 0.78,
                "dock_pose": [4.80, -4.22, -math.pi / 2.0],
                "dock_x_range": [4.35, 5.25],
                "placement_slots": [
                    [4.55, -4.78, 0.782],
                    [5.05, -4.78, 0.782],
                ],
                "openable": False, "container_joint": None, "container_actuator": None,
                "open_val": None, "closed_val": None,
            },
            # 7 个纯被动可开合容器 / 抽屉 / 房门
            "Microwave": {
                "body": "Microwave",
                "room": "Kitchen",
                "nested_in_parent": True,
                "aabb": [0.665, 1.235, 1.97, 2.47, 0.75, 1.062],
                "surface_z": 0.7866,
                "dock_pose": [1.01, 1.60, math.pi / 2.0],
                "open_dock_pose": [1.01, 1.60, math.pi / 2.0],
                "placement_slots": [[0.945, 2.12, 0.788]],
                "openable": True, "is_room_door": False,
                "container_joint": "mw_microjoint", "container_actuator": None,
                "door_body": "mw_door", "handle_geom": "mw_door_handle_main", "hinge_axis": "z",
                "hinge_side": "left", "open_swing_dir": "left",
                "ergonomic_open_hand": "right", "ergonomic_close_hand": "left",
                "door_sweep_open_aabb": [0.66, 0.79, 1.48, 2.01],
                "connect_R": "conn_R_mw", "connect_L": "conn_L_mw", "open_val": -1.35, "closed_val": 0.0,
            },
            "Fridge": {
                "body": "Fridge",
                "room": "Kitchen",
                "nested_in_parent": False,
                "aabb": [1.89, 2.81, 1.84, 2.70, 0.0, 1.892],
                "surface_z": 0.802,
                "dock_pose": [2.36, 1.50, math.pi / 2.0],
                "open_dock_pose": [2.41, 1.62, math.pi / 2.0],
                "placement_slots": [[2.51, 2.10, 0.804]],
                "openable": True, "is_room_door": False,
                "container_joint": "fridge_fridge_door_joint", "container_actuator": None,
                "door_body": "fridge_fridge_door", "handle_geom": "fridge_fridge_door_handle_main", "hinge_axis": "z",
                "hinge_side": "right", "open_swing_dir": "right",
                "ergonomic_open_hand": "left", "ergonomic_close_hand": "right",
                "door_sweep_open_aabb": [2.66, 3.15, 1.45, 2.00],
                "connect_R": "conn_R_fridge", "connect_L": "conn_L_fridge", "open_val": 2.10, "closed_val": 0.0,
            },
            "Drawer": {
                "body": "side_drawer",
                "room": "DiningRoom",
                "nested_in_parent": True,
                "aabb": [2.90, 3.50, -0.40, 0.08, 0.44, 0.69],
                "surface_z": 0.472,
                "dock_pose": [2.60, -0.06, 0.0],
                "open_dock_pose": [2.33, -0.06, 0.0],
                "placement_slots": [[2.71, -0.16, 0.474]],
                "openable": True, "is_room_door": False,
                "container_joint": "side_drawer_joint", "container_actuator": None,
                "door_body": "side_drawer", "handle_geom": "drw_handle_col", "hinge_axis": "-x",
                "hinge_side": "slide", "open_swing_dir": "pull",
                "ergonomic_open_hand": "nearest", "ergonomic_close_hand": "nearest",
                "door_sweep_open_aabb": [2.61, 2.93, -0.40, 0.08],
                "connect_R": "conn_R_drawer", "connect_L": "conn_L_drawer", "open_val": 0.30, "closed_val": 0.0,
            },
            "Oven": {
                "body": "Oven",
                "room": "Kitchen",
                "nested_in_parent": True,
                "aabb": [-0.66, -0.04, 1.98, 2.52, 0.11, 0.72],
                "surface_z": 0.25,
                "dock_pose": [-0.42, 1.65, math.pi / 2.0],
                "open_dock_pose": [-0.42, 1.46, math.pi / 2.0],
                "placement_slots": [[-0.35, 2.18, 0.255]],
                "openable": True, "is_room_door": False,
                "container_joint": "oven_door_joint", "container_actuator": None,
                "door_body": "oven_door", "handle_geom": "oven_door_handle_main", "hinge_axis": "x",
                "hinge_side": "bottom", "open_swing_dir": "down",
                "ergonomic_open_hand": "right", "ergonomic_close_hand": "right",
                "door_sweep_open_aabb": [-0.66, -0.04, 1.68, 2.00],
                "connect_R": "conn_R_oven", "connect_L": "conn_L_oven", "open_val": 0.60, "closed_val": 0.0,
            },
            "BedroomDoor": {
                "body": "BedroomDoor",
                "room": "Bedroom",
                "nested_in_parent": False,
                "aabb": [3.50, 3.60, -2.10, -0.95, 0.0, 2.10],
                "surface_z": 0.0,
                "dock_pose": [3.10, -1.42, 0.0],
                "open_dock_pose": [3.10, -1.42, 0.0],
                "dock_pose_west": [3.10, -1.42, 0.0],
                "dock_pose_east": [4.08, -1.42, math.pi],
                "placement_slots": [],
                "openable": True, "is_room_door": True,
                "container_joint": "bedroom_door_joint", "container_actuator": None,
                "door_body": "BedroomDoor", "handle_geom": "bdoor_handle_w_col",
                "handle_geom_alt": "bdoor_handle_e_col", "hinge_axis": "z",
                "hinge_side": "right", "open_swing_dir": "right",
                "ergonomic_open_hand": "left", "ergonomic_close_hand": "right",
                "door_closed_block_aabb": [3.46, 3.64, -2.12, -0.95],
                "door_sweep_open_aabb": [3.52, 4.65, -2.25, -1.98],
                "connect_R": "conn_R_bdoor", "connect_L": "conn_L_bdoor", "open_val": -1.55, "closed_val": 0.0,
            },
            "NightstandDrawer": {
                "body": "ns_drawer",
                "room": "Bedroom",
                "nested_in_parent": True,
                "aabb": [5.52, 6.12, -0.70, -0.20, 0.46, 0.68],
                "surface_z": 0.495,
                "dock_pose": [5.16, -0.45, 0.0],
                "open_dock_pose": [4.90, -0.45, 0.0],
                "placement_slots": [[5.45, -0.45, 0.500]],
                "openable": True, "is_room_door": False,
                "container_joint": "ns_drawer_joint", "container_actuator": None,
                "door_body": "ns_drawer", "handle_geom": "nsd_handle_col", "hinge_axis": "-x",
                "hinge_side": "slide", "open_swing_dir": "pull",
                "ergonomic_open_hand": "nearest", "ergonomic_close_hand": "nearest",
                "door_sweep_open_aabb": [5.22, 5.54, -0.70, -0.20],
                "connect_R": "conn_R_nsdrw", "connect_L": "conn_L_nsdrw", "open_val": 0.25, "closed_val": 0.0,
            },
            "Wardrobe": {
                "body": "wardrobe_door",
                "room": "Bedroom",
                "nested_in_parent": False,
                "aabb": [3.68, 4.68, 2.15, 2.75, 0.0, 2.05],
                "surface_z": 0.78,
                "dock_pose": [4.14, 1.66, math.pi / 2.0],
                "open_dock_pose": [3.98, 1.44, math.pi / 2.0],
                "placement_slots": [[4.18, 2.40, 0.785]],
                "openable": True, "is_room_door": False,
                "container_joint": "wardrobe_door_joint", "container_actuator": None,
                "door_body": "wardrobe_door", "handle_geom": "wdr_door_hdl_col", "hinge_axis": "z",
                "hinge_side": "left", "open_swing_dir": "left",
                "ergonomic_open_hand": "right", "ergonomic_close_hand": "left",
                "door_sweep_open_aabb": [3.60, 3.85, 1.65, 2.15],
                "connect_R": "conn_R_wardrobe", "connect_L": "conn_L_wardrobe", "open_val": -1.40, "closed_val": 0.0,
            },
        },
        "appliances": {
            "Faucet": {
                "body": "Sink",
                "room": "Kitchen",
                "joint": "sink_handle_joint",
                "on_val": 0.45,
                "off_val": 0.0,
                "switch_pos": [-3.287, 2.250, 0.830],
                "dock_pose": [-3.16, 1.65, math.pi / 2.0],
                "indicator_geom": "sink_water_vis",
                "on_rgba": [0.35, 0.72, 0.96, 0.82],
                "off_rgba": [0.35, 0.72, 0.96, 0.0],
            },
            "Dishwasher": {
                "body": "Dishwasher",
                "room": "Kitchen",
                "joint": "dw_button_power_joint",
                "on_val": 0.002,
                "off_val": 0.0,
                "switch_pos": [-2.708, 2.004, 0.742],
                "dock_pose": [-2.68, 1.62, math.pi / 2.0],
                "indicator_geom": "dw_led_vis",
                "on_rgba": [0.15, 0.92, 0.45, 1.0],
                "off_rgba": [0.25, 0.22, 0.20, 1.0],
            },
            "CoffeeMachine": {
                "body": "CoffeeMachine",
                "room": "Kitchen",
                "joint": "cm_Button001_joint",
                "on_val": 0.002,
                "off_val": 0.0,
                "switch_pos": [-1.12, 2.218, 1.072],
                "dock_pose": [-1.20, 1.65, math.pi / 2.0],
                "indicator_geom": "cm_led_vis",
                "on_rgba": [0.15, 0.95, 0.35, 1.0],
                "off_rgba": [0.35, 0.12, 0.12, 1.0],
            },
            "Toaster": {
                "body": "Toaster",
                "room": "Kitchen",
                "joint": "toast_lever_joint",
                "on_val": 0.045,
                "off_val": 0.0,
                "switch_pos": [0.38, 2.232, 0.921],
                "dock_pose": [0.28, 1.65, math.pi / 2.0],
                "indicator_geom": "toast_led_vis",
                "on_rgba": [0.98, 0.42, 0.12, 1.0],
                "off_rgba": [0.25, 0.20, 0.18, 1.0],
            },
            "Stove": {
                "body": "Stove",
                "room": "Kitchen",
                "joint": "stove_knob_front_right_joint",
                "on_val": 1.60,
                "off_val": 0.0,
                "switch_pos": [-1.421, 2.016, 0.793],
                "dock_pose": [-1.54, 1.56, math.pi / 2.0],
                "indicator_geom": "stove_burner_glow_vis",
                "on_rgba": [0.96, 0.26, 0.08, 0.95],
                "off_rgba": [0.15, 0.15, 0.16, 0.0],
            },
            "LivingLamp": {
                "body": "LivingLamp",
                "room": "LivingRoom",
                "joint": None,
                "on_val": 1.0,
                "off_val": 0.0,
                "switch_pos": [-5.75, -2.10, 1.05],
                "dock_pose": [-5.25, -2.10, math.pi],
                "indicator_geom": "lamp_shade_vis",
                "on_rgba": [0.98, 0.92, 0.74, 1.0],
                "off_rgba": [0.55, 0.53, 0.50, 1.0],
                "light_name": "light_living_lamp",
                "on_diffuse": [0.95, 0.85, 0.65],
                "off_diffuse": [0.0, 0.0, 0.0],
            },
            "BedroomLamp": {
                "body": "BedroomLamp",
                "room": "Bedroom",
                "joint": None,
                "on_val": 1.0,
                "off_val": 0.0,
                "switch_pos": [5.83, -0.62, 0.78],
                "dock_pose": [5.22, -0.62, 0.0],
                "indicator_geom": "blamp_shade_vis",
                "on_rgba": [0.98, 0.92, 0.74, 1.0],
                "off_rgba": [0.58, 0.54, 0.48, 1.0],
                "light_name": "light_bedroom_lamp",
                "on_diffuse": [0.92, 0.82, 0.62],
                "off_diffuse": [0.0, 0.0, 0.0],
            },
            "DeskLamp": {
                "body": "DeskLamp",
                "room": "Study",
                "joint": None,
                "on_val": 1.0,
                "off_val": 0.0,
                "switch_pos": [-4.30, -4.72, 0.80],
                "dock_pose": [-4.30, -4.08, -math.pi / 2.0],
                "indicator_geom": "dlamp_shade_vis",
                "on_rgba": [0.98, 0.92, 0.74, 1.0],
                "off_rgba": [0.52, 0.52, 0.50, 1.0],
                "light_name": "light_desk_lamp",
                "on_diffuse": [0.92, 0.84, 0.66],
                "off_diffuse": [0.0, 0.0, 0.0],
            },
        },
        "obstacle_box": {
            "body": "ObstacleBox",
            "half_size": [0.22, 0.22, 0.275],
            "default_pos": [2.40, -4.85, 0.275],
        },
        "objects": {
            sp["name"]: {
                "body": f"obj_{sp['name']}",
                "joint": f"jnt_obj_{sp['name']}",
                "weld": f"weld_obj_{sp['name']}",
                "weld_R": f"weld_obj_{sp['name']}",
                "weld_L": f"weld_L_obj_{sp['name']}",
                "connect_L": f"conn_L_obj_{sp['name']}",
                "bottom_offset": sp["bottom_offset"],
                "spawn_pos": sp["pos"],
                "initial_receptacle": sp["init_rec"],
                "pickupable": True,
                "grasp_type": sp["grasp_type"],
                "requires_bimanual": sp["requires_bimanual"],
                "bimanual_half_width": sp["bimanual_half_width"],
                "bimanual_grasp_dz": sp["bimanual_grasp_dz"],
                "is_tray": sp["is_tray"],
            }
            for sp in object_specs
        },
    }
    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[build_home_scene] wrote metadata: {OUT_META}")


if __name__ == "__main__":
    build_scene()
