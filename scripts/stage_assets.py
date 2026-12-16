#!/usr/bin/env python
"""stage_assets.py — 从只读源仓库复制并整理自包含资产到 g1_home_agent/assets 与 models/。

只读源(绝不修改):
  - /home/mikuhhn/project/g1_humanoid
  - /home/mikuhhn/project/tiangong_graduation
"""
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.common import ASSETS, MODELS, REPO  # noqa: E402

import mujoco  # noqa: E402

SRC_G1 = "/home/mikuhhn/project/g1_humanoid"
SRC_TG = "/home/mikuhhn/project/tiangong_graduation"

SRC_ROBOT_XML = os.path.join(SRC_G1, "models/g1_inspire/g1_29dof_inspire_dfq.xml")
SRC_MENAGERIE_ASSETS = os.path.join(SRC_G1, "third_party/mujoco_menagerie/unitree_g1/assets")
SRC_INSPIRE_MESHES = os.path.join(SRC_G1, "third_party/unitree_ros/robots/g1_description/meshes")
SRC_POLICY_PT = os.path.join(SRC_G1, "third_party/unitree_rl_gym/deploy/pre_train/g1/motion.pt")
SRC_POLICY_YAML = os.path.join(SRC_G1, "third_party/unitree_rl_gym/deploy/deploy_mujoco/configs/g1.yaml")
SRC_G1_12DOF = os.path.join(SRC_G1, "third_party/unitree_rl_gym/resources/robots/g1_description/g1_12dof.xml")

SRC_RC_ASSETS = os.path.join(SRC_TG, "third_party/robocasa/robocasa/models/assets")

OBJECT_DIRS = {
    "GlassCup002": "objects/lightwheel/glass_cup/GlassCup002",
    "HoneyBottle001": "objects/lightwheel/honey_bottle/HoneyBottle001",
    "Juice001": "objects/lightwheel/juice/Juice001",
    "FruitBowl001": "objects/lightwheel/fruit_bowl/FruitBowl001",
    "Kettle001": "objects/lightwheel/kettle/Kettle001",
    "Jar002": "objects/lightwheel/jar/Jar002",
    "Pitcher001": "objects/lightwheel/pitcher/Pitcher001",
    "Plant002": "objects/lightwheel/plant/Plant002",
    "FlowerVase001": "objects/lightwheel/flower_vase/FlowerVase001",
    "Pot052": "objects/lightwheel/pot/Pot052",
    "Basket026": "objects/lightwheel/basket/Basket026",
    "KnifeBlock001": "objects/lightwheel/knife_block/KnifeBlock001",
    "PaperTowelHolder001": "objects/lightwheel/paper_towel_holder/PaperTowelHolder001",
    "Placemat001": "objects/lightwheel/placemat/Placemat001",
    "Tray001": "objects/lightwheel/tray/Tray001",
    "SandwichBread001": "objects/lightwheel/sandwich_bread/SandwichBread001",
    "SoapDispenser001": "objects/lightwheel/soap_dispenser/SoapDispenser001",
    "Tupperware028": "objects/lightwheel/tupperware/Tupperware028",
    "MugTree001": "objects/lightwheel/mug_tree/MugTree001",
    "DishRack001": "objects/lightwheel/dish_rack/DishRack001",
}

FIXTURE_DIRS = {
    "Microwave011": "fixtures/microwaves/Microwave011",
    "Refrigerator031": "fixtures/fridges/Refrigerator031",
    "CoffeeMachine036": "fixtures/coffee_machines/CoffeeMachine036",
    "Stove003": "fixtures/stoves/Stove003",
    "RangeHood002": "fixtures/hoods/RangeHood002",
    "Toaster001": "fixtures/toasters/Toaster001",
    "Sink001": "fixtures/sinks/Sink001",
    "Oven031": "fixtures/ovens/Oven031",
    "Dishwasher034": "fixtures/dishwashers/Dishwasher034",
}

TEXTURES = {
    "light_wood_parquet.png": "textures/wood/light_wood_parquet.png",
    "light_wood_planks.png": "textures/wood/light_wood_planks.png",
    "warm_wood_parquet.png": "textures/wood/warm_wood_parquet.png",
    "dark_wood_parquet.png": "textures/wood/dark_wood_parquet.png",
    "marble_2.png": "textures/marble/marble_2.png",
    "marble_tiles.png": "textures/tiles/marble_tiles.png",
    "granite.png": "textures/marble/granite.png",
    "cream-plaster.png": "textures/cream-plaster.png",
    "walnut_wood_grain.png": "textures/wood/walnut_wood_grain.png",
    "dark_wood_planks.png": "textures/wood/dark_wood_planks.png",
    "window_bkg1.png": "textures/window_bkgs/bkg1.png",
    "window_bkg2.png": "textures/window_bkgs/bkg2.png",
    "window_bkg3.png": "textures/window_bkgs/bkg3.png",
}


def copy_file(src, dst):
    assert os.path.exists(src), f"源文件不存在: {src}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree_clean(src, dst):
    assert os.path.isdir(src), f"源目录不存在: {src}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def stage_robot_and_meshes():
    tree = ET.parse(SRC_ROBOT_XML)
    root = tree.getroot()
    comp = root.find("compiler")
    assert comp is not None
    comp.set("meshdir", "../assets/g1")

    men_count = 0
    ins_count = 0
    asset_el = root.find("asset")
    assert asset_el is not None
    for ch in asset_el.findall("mesh"):
        fn = ch.attrib["file"]
        if fn.startswith("mujoco_menagerie/unitree_g1/assets/"):
            rel = fn.split("mujoco_menagerie/unitree_g1/assets/", 1)[1]
            copy_file(
                os.path.join(SRC_MENAGERIE_ASSETS, rel),
                os.path.join(ASSETS, "g1/menagerie", rel),
            )
            ch.set("file", f"menagerie/{rel}")
            men_count += 1
        elif fn.startswith("unitree_ros/robots/g1_description/meshes/"):
            rel = fn.split("unitree_ros/robots/g1_description/meshes/", 1)[1]
            copy_file(
                os.path.join(SRC_INSPIRE_MESHES, rel),
                os.path.join(ASSETS, "g1/inspire_dfq", rel),
            )
            ch.set("file", f"inspire_dfq/{rel}")
            ins_count += 1
        else:
            raise ValueError(f"未预期的 mesh 路径: {fn}")

    os.makedirs(MODELS, exist_ok=True)
    dst_xml = os.path.join(MODELS, "g1_29dof_inspire_dfq.xml")
    ET.indent(tree, space="  ")
    tree.write(dst_xml, encoding="utf-8", xml_declaration=False)
    with open(dst_xml, "a", encoding="utf-8") as f:
        f.write("\n")

    m = mujoco.MjModel.from_xml_path(dst_xml)
    print(f"[stage] robot XML compiled OK: {dst_xml} (nq={m.nq}, nu={m.nu}, "
          f"menagerie_stl={men_count}, inspire_stl={ins_count})")


def stage_policy():
    policy_dir = os.path.join(ASSETS, "policy")
    copy_file(SRC_POLICY_PT, os.path.join(policy_dir, "motion.pt"))
    copy_file(SRC_POLICY_YAML, os.path.join(policy_dir, "g1.yaml"))

    m12 = mujoco.MjModel.from_xml_path(SRC_G1_12DOF)
    leg_names = [
        mujoco.mj_id2name(m12, mujoco.mjtObj.mjOBJ_JOINT, i)
        for i in range(m12.njnt)
        if m12.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
    ]
    assert len(leg_names) == 12, f"期望 12 个腿关节, 实得 {len(leg_names)}"
    order_path = os.path.join(policy_dir, "g1_12dof_joint_order.json")
    with open(order_path, "w", encoding="utf-8") as f:
        json.dump(leg_names, f, indent=2)
    print(f"[stage] policy staged OK: motion.pt, g1.yaml, 12dof order={leg_names}")


def stage_robocasa_assets():
    for name, rel in OBJECT_DIRS.items():
        copy_tree_clean(os.path.join(SRC_RC_ASSETS, rel), os.path.join(ASSETS, "objects", name))
    for name, rel in FIXTURE_DIRS.items():
        copy_tree_clean(os.path.join(SRC_RC_ASSETS, rel), os.path.join(ASSETS, "fixtures", name))
    for name, rel in TEXTURES.items():
        copy_file(os.path.join(SRC_RC_ASSETS, rel), os.path.join(ASSETS, "textures", name))
    print(f"[stage] objects={len(OBJECT_DIRS)}, fixtures={len(FIXTURE_DIRS)}, "
          f"textures={len(TEXTURES)} staged OK")


def main():
    assert os.path.isdir(REPO)
    stage_robot_and_meshes()
    stage_policy()
    stage_robocasa_assets()
    print("[stage] ALL ASSETS STAGED SUCCESSFULLY")


if __name__ == "__main__":
    main()
