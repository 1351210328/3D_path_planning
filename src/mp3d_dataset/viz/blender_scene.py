"""
MP3D-Synth v4 Blender 5.2.6 LTS 真实工业 CAD 场景构建、动画关键帧与 Cycles GPU 多视角渲染内核。

v4 核心升级：
1. 真实 Isaac Sim 6.0 工业 CAD 机器人多连杆直载渲染（link_0.obj .. link_6.obj + 品牌金属烤漆 + 真实工业钢制增高底座）；
2. 真实 涂装工站 F2 细长点胶枪 CAD（nio_f2_gun.obj）或精细实体鹅颈/直杆工具枪精准螺栓固连于 J6 法兰；
3. 100~220 条全表面六分区 6-DoF 目标路径按语义区鲜明着色（内天花板品红 / 内侧板霓虹青 / 内前后板橙红 / 内底角金黄 / 外天花板柠绿 / 简单外路径冰蓝），
   配以 7.5mm 纤细自发光管状曲线与 16% 透光 X-Ray 透视材质，全景洞察百路径空间覆盖密度！
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import bpy
import numpy as np
from mathutils import Quaternion, Vector


ROBOT_COLORS_RGBA = [
    (0.92, 0.34, 0.06, 1.0),  # Robot 0: KUKA/ABB 工业橙
    (0.08, 0.42, 0.85, 1.0),  # Robot 1: Yaskawa 工业钴蓝
    (0.92, 0.72, 0.04, 1.0),  # Robot 2: Fanuc 工业黄
    (0.05, 0.62, 0.46, 1.0),  # Robot 3: 工业翡翠绿
    (0.78, 0.14, 0.32, 1.0),  # Robot 4: Comau 工业红
    (0.52, 0.24, 0.86, 1.0),  # Robot 5: 工业紫罗兰（支持 6 臂高对比区分）
]

# v4 六大语义表面区鲜明配色（让主人一眼验证全表面六区均匀覆盖！）
ZONE_COLORS_RGBA = {
    "interior_ceiling": (0.96, 0.16, 0.90, 1.0),         # 内表面天花板：亮紫品红
    "interior_side_wall": (0.00, 0.88, 1.00, 1.0),       # 内表面侧板：霓虹青
    "interior_front_rear": (1.00, 0.28, 0.04, 1.0),      # 内表面前后板：炽橙红
    "interior_floor_corner": (1.00, 0.78, 0.05, 1.0),    # 内表面底板折角：明金黄
    "exterior_ceiling_crease": (0.42, 0.94, 0.10, 1.0),  # 外表面天花板折槽：亮柠绿
    "simple_accessible_seam": (0.55, 0.78, 1.00, 1.0),   # <=10% 简单外路径：浅冰蓝
}


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=str, required=True)
    parser.add_argument("--blend_out", type=str, required=True)
    parser.add_argument("--views_dir", type=str, required=True)
    parser.add_argument("--proj_root", type=str, default="")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--res_x", type=int, default=960)
    parser.add_argument("--res_y", type=int, default=640)
    parser.add_argument("--detail_closeup", action="store_true")
    return parser.parse_args(argv)


def _configure_cycles(samples: int, res_x: int, res_y: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transparent_max_bounces = 14
    scene.cycles.transmission_bounces = 6

    try:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass

    gpu_enabled = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                devs = [d for d in prefs.devices if d.type == backend]
                if devs:
                    for d in prefs.devices:
                        d.use = d.type == backend
                    scene.cycles.device = "GPU"
                    gpu_enabled = True
                    print(f"[Blender] Cycles GPU 已激活: {backend} x {len(devs)}", flush=True)
                    break
            except Exception:
                continue
    except Exception:
        pass
    if not gpu_enabled:
        scene.cycles.device = "CPU"
        print("[Blender] 未检测到可用 Cycles GPU，使用 CPU 渲染", flush=True)

    scene.render.resolution_x = int(res_x)
    scene.render.resolution_y = int(res_y)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        try:
            scene.view_settings.view_transform = "Filmic"
        except Exception:
            pass
    scene.view_settings.exposure = -0.15


def _make_pbr_material(
    name: str,
    rgba: Tuple[float, float, float, float],
    metallic: float = 0.25,
    roughness: float = 0.35,
    emission_strength: float = 0.0,
    alpha: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    # 同步写入 Viewport Solid 模式显示色，让用户在 Blender 默认实体视图中打开 .blend 立刻呈现全彩！
    mat.diffuse_color = (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(alpha))
    mat.metallic = float(metallic)
    mat.roughness = float(roughness)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha
    if emission_strength > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _setup_studio_world_and_floor(wp_center: np.ndarray, wp_radius: float) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("MP3D_Studio_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        # 深蓝灰工业展厅环境光（高对比凸显银灰汽车白车身、各色真实工业机器人与百条霓虹路径！）
        bg.inputs[0].default_value = (0.10, 0.13, 0.18, 1.0)
        bg.inputs[1].default_value = 0.55

    floor_size = max(24.0, wp_radius * 9.0)
    bpy.ops.mesh.primitive_plane_add(size=floor_size, location=(float(wp_center[0]), float(wp_center[1]), 0.0))
    floor_obj = bpy.context.active_object
    floor_obj.name = "Workshop_Floor"

    mat = bpy.data.materials.new("Mat_Workshop_Floor")
    mat.diffuse_color = (0.15, 0.18, 0.23, 1.0)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.82
    bsdf.inputs["Metallic"].default_value = 0.06

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Brick Width"].default_value = 1.0
    brick.inputs["Row Height"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = 0.022
    brick.inputs["Mortar Smooth"].default_value = 0.05
    brick.inputs["Color1"].default_value = (0.15, 0.18, 0.23, 1.0)
    brick.inputs["Color2"].default_value = (0.13, 0.16, 0.21, 1.0)
    brick.inputs["Mortar"].default_value = (0.28, 0.35, 0.46, 1.0)

    nt.links.new(tex_coord.outputs["Object"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    floor_obj.data.materials.append(mat)

    lights = [
        ("Key_Light", (wp_center[0] + 5.8, wp_center[1] - 6.0, 6.8), 1550.0, 4.5, (1.0, 0.97, 0.94)),
        ("Fill_Light", (wp_center[0] - 6.0, wp_center[1] - 4.8, 5.2), 620.0, 5.5, (0.86, 0.92, 1.0)),
        ("Rim_Light", (wp_center[0] - 2.6, wp_center[1] + 6.5, 5.8), 1100.0, 4.2, (0.92, 0.96, 1.0)),
        ("Top_Cavity_Light", (wp_center[0], wp_center[1], wp_center[2] + 5.0), 480.0, 3.2, (1.0, 1.0, 1.0)),
    ]
    target = Vector((float(wp_center[0]), float(wp_center[1]), float(wp_center[2])))
    for name, pos, energy, size, color in lights:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = Vector(pos)
        direction = target - lobj.location
        lobj.rotation_mode = "QUATERNION"
        lobj.rotation_quaternion = direction.to_track_quat("-Z", "Y")


def _build_workpiece(
    verts: np.ndarray,
    faces: np.ndarray,
    topology_family: str,
    is_v5_smooth_sculpted: bool = False,
) -> Tuple[bpy.types.Object, bpy.types.Material, bpy.types.Material]:
    mesh = bpy.data.meshes.new("Workpiece_Mesh")
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    obj = bpy.data.objects.new("Workpiece_Shell", mesh)
    bpy.context.collection.objects.link(obj)

    # 真实薄壁白车身或旧版硬棱网格保留 EdgeSplit；v5 光滑 C2 雕塑壳体启用纯 Smooth 着色以丝滑呈现圆角与微细节！
    if (not is_v5_smooth_sculpted) and topology_family != "exotic_topology":
        mod = obj.modifiers.new(name="EdgeSplit", type="EDGE_SPLIT")
        mod.split_angle = math.radians(32.0)

    if topology_family == "automotive_biw":
        base_col = (0.68, 0.72, 0.78, 1.0)  # 缎面镀锌汽车白车身亮银灰（深蓝展厅下层次分明，凸显微细节高光！）
    elif topology_family == "industrial_csg":
        base_col = (0.56, 0.62, 0.69, 1.0)
    else:
        base_col = (0.60, 0.57, 0.72, 1.0)

    mat_opaque = _make_pbr_material(
        "Mat_Workpiece_Solid",
        base_col,
        metallic=0.46 if is_v5_smooth_sculpted else 0.35,
        roughness=0.31 if is_v5_smooth_sculpted else 0.40,
        alpha=1.0,
    )
    if is_v5_smooth_sculpted:
        bsdf = mat_opaque.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None and "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.25
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = 0.16
    mat_xray = _make_pbr_material(
        "Mat_Workpiece_XRay", (0.24, 0.44, 0.72, 1.0), metallic=0.04, roughness=0.36, alpha=0.14
    )
    obj.data.materials.append(mat_opaque)
    obj.data.materials.append(mat_xray)
    return obj, mat_opaque, mat_xray


def _load_obj_mesh_raw(obj_path: Path, name: str) -> bpy.types.Mesh | None:
    """无状态极速解析纯几何 .obj 文件为 Blender Mesh（不修改当前坐标系，严格保持局部 link 坐标系 1:1！）。"""
    if not obj_path.exists():
        return None
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, ...]] = []
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                toks = line.split()
                if len(toks) >= 4:
                    verts.append((float(toks[1]), float(toks[2]), float(toks[3])))
            elif line.startswith("f "):
                toks = line.split()[1:]
                idx = []
                for t in toks:
                    v_i = int(t.split("/")[0])
                    idx.append(v_i - 1 if v_i > 0 else len(verts) + v_i)
                if len(idx) >= 3:
                    faces.append(tuple(idx))
    if len(verts) < 3 or len(faces) < 1:
        return None
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    return mesh


def _create_capsule_mesh(name: str, length: float, radius: float, segs: int = 18) -> bpy.types.Mesh:
    length = max(1e-4, float(length))
    radius = max(1e-3, float(radius))
    rings = 5
    verts: List[Tuple[float, float, float]] = [(0.0, 0.0, -0.5 * length - radius)]
    faces: List[Tuple[int, ...]] = []
    half_l = 0.5 * length
    for r_i in range(1, rings + 1):
        phi = -0.5 * math.pi + (0.5 * math.pi) * (r_i / rings)
        z = -half_l + radius * math.sin(phi)
        rad = radius * math.cos(phi)
        for s_i in range(segs):
            th = 2.0 * math.pi * s_i / segs
            verts.append((rad * math.cos(th), rad * math.sin(th), z))
    for r_i in range(0, rings):
        phi = (0.5 * math.pi) * (r_i / rings)
        z = half_l + radius * math.sin(phi)
        rad = radius * math.cos(phi)
        for s_i in range(segs):
            th = 2.0 * math.pi * s_i / segs
            verts.append((rad * math.cos(th), rad * math.sin(th), z))
    top_idx = len(verts)
    verts.append((0.0, 0.0, half_l + radius))
    for s_i in range(segs):
        sn = (s_i + 1) % segs
        faces.append((0, 1 + sn, 1 + s_i))
    total_rings = 2 * rings
    for r_i in range(total_rings - 1):
        row0 = 1 + r_i * segs
        row1 = 1 + (r_i + 1) * segs
        for s_i in range(segs):
            sn = (s_i + 1) % segs
            faces.append((row0 + s_i, row0 + sn, row1 + sn, row1 + s_i))
    last_row = 1 + (total_rings - 1) * segs
    for s_i in range(segs):
        sn = (s_i + 1) % segs
        faces.append((last_row + s_i, last_row + sn, top_idx))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    return mesh


def _create_cone_mesh(name: str, length: float, base_radius: float, segs: int = 24, smooth: bool = True) -> bpy.types.Mesh:
    """构造底面在 z=-length/2、尖端 Apex 在 z=+length/2 的精确圆锥（segs=24）或正三角锥（segs=3）网格。"""
    length = max(1e-4, float(length))
    base_radius = max(1e-3, float(base_radius))
    hl = 0.5 * length
    verts: List[Tuple[float, float, float]] = []
    for s in range(segs):
        th = 2.0 * math.pi * s / segs
        verts.append((base_radius * math.cos(th), base_radius * math.sin(th), -hl))
    base_c_idx = segs
    apex_idx = segs + 1
    verts.append((0.0, 0.0, -hl))
    verts.append((0.0, 0.0, hl))
    faces: List[Tuple[int, ...]] = []
    for s in range(segs):
        sn = (s + 1) % segs
        faces.append((s, sn, apex_idx))
        faces.append((sn, s, base_c_idx))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", [bool(smooth)] * len(mesh.polygons))
    return mesh


def _create_cylinder_mesh(name: str, length: float, radius: float, segs: int = 24) -> bpy.types.Mesh:
    length = max(1e-4, float(length))
    radius = max(1e-3, float(radius))
    hl = 0.5 * length
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, ...]] = []
    for z in (-hl, hl):
        for s in range(segs):
            th = 2.0 * math.pi * s / segs
            verts.append((radius * math.cos(th), radius * math.sin(th), z))
    for s in range(segs):
        sn = (s + 1) % segs
        faces.append((s, sn, segs + sn, segs + s))
    faces.append(tuple(range(segs - 1, -1, -1)))
    faces.append(tuple(range(segs, 2 * segs)))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    return mesh


def _quat_align_z_to_vec(v: np.ndarray) -> Quaternion:
    vec = Vector((float(v[0]), float(v[1]), float(v[2])))
    if vec.length < 1e-8:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    return Vector((0.0, 0.0, 1.0)).rotation_difference(vec.normalized())


def _build_pedestal_riser(
    r_idx: int,
    base_pos: np.ndarray,
    pedestal_height: float,
    base_radius: float,
    mount_type: str,
    r_coll: bpy.types.Collection,
    mat_steel: bpy.types.Material,
    mat_dark: bpy.types.Material,
) -> None:
    """构建落地式工业重型钢结构增高底座（Pedestal Riser，直接对标 涂装工站 底座钢立柱！）。"""
    if mount_type != "floor":
        return
    z_top = float(base_pos[2])
    if z_top < 0.04:
        # 地面直接安装：加装方形地脚法兰盘
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        fl = bpy.context.active_object
        fl.name = f"R{r_idx}_FloorFlange"
        fw = base_radius * 2.5
        fl.scale = (fw, fw, 0.05)
        fl.location = (float(base_pos[0]), float(base_pos[1]), 0.025)
        fl.data.materials.append(mat_dark)
        bpy.context.scene.collection.objects.unlink(fl)
        r_coll.objects.link(fl)
        return

    # 底部地脚钢板（贴地 z=0）+ 中间工业方/圆立柱 + 顶部安装法兰盘（齐平 base_pos[2]）
    ped_w = float(max(0.38, min(0.56, base_radius * 2.15)))
    flange_w = ped_w * 1.28

    for tag, sx, sy, sz, zc, mat in [
        ("PedBottomPlate", flange_w, flange_w, 0.045, 0.0225, mat_dark),
        ("PedColumn", ped_w, ped_w, max(0.06, z_top - 0.085), 0.045 + 0.5 * max(0.06, z_top - 0.085), mat_steel),
        ("PedTopPlate", flange_w * 0.92, flange_w * 0.92, 0.04, z_top - 0.02, mat_dark),
    ]:
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = bpy.context.active_object
        obj.name = f"R{r_idx}_{tag}"
        obj.scale = (sx, sy, sz)
        obj.location = (float(base_pos[0]), float(base_pos[1]), float(zc))
        obj.data.materials.append(mat)
        mod_b = obj.modifiers.new("Bevel", "BEVEL")
        mod_b.width = 0.01
        bpy.context.scene.collection.objects.unlink(obj)
        r_coll.objects.link(obj)


def _build_animated_robots(payload: dict, proj_root: Path) -> None:
    """构建 2~5 台真实 Isaac Sim CAD 工业机械臂或参数化 6R 工业机械臂 + 30fps 平滑关键帧动画。"""
    num_robots = int(payload["num_robots"])
    num_frames = int(payload["num_frames"])
    meta_robots = json.loads(str(payload["robots_meta_json"].item()))

    mat_cast_iron = _make_pbr_material("Mat_Robot_CastIron", (0.14, 0.16, 0.19, 1.0), metallic=0.82, roughness=0.38)
    mat_ped_steel = _make_pbr_material("Mat_Pedestal_Steel", (0.26, 0.29, 0.34, 1.0), metallic=0.72, roughness=0.42)
    mat_chrome = _make_pbr_material("Mat_Robot_Chrome", (0.78, 0.81, 0.85, 1.0), metallic=0.92, roughness=0.22)
    mat_tcp_glow = _make_pbr_material("Mat_TCP_Glow", (1.0, 0.92, 0.25, 1.0), metallic=0.1, roughness=0.2, emission_strength=2.5)

    used_rgba_list: List[Tuple[float, float, float, float]] = []
    for r_idx in range(num_robots):
        r_spec = meta_robots[r_idx]
        model_key = str(r_spec.get("asset_model_key", ""))
        cad_rel = str(r_spec.get("cad_mesh_dir", ""))
        col_name = f"Robot_{r_idx}_{model_key}" if model_key else f"Robot_{r_idx}_Parametric"
        r_coll = bpy.data.collections.new(col_name)
        bpy.context.scene.collection.children.link(r_coll)

        # 首台保留真实品牌原厂漆，同场景若出现相近色系则自动切分高区分度工业烤漆确保每台臂一眼可辨！
        p_col = r_spec.get("paint_rgba")
        rgba = None
        if p_col and len(p_col) == 4:
            cand_c = (float(p_col[0]), float(p_col[1]), float(p_col[2]), float(p_col[3]))
            if all(sum((cand_c[k] - prev[k]) ** 2 for k in range(3)) > 0.12 for prev in used_rgba_list):
                rgba = cand_c
        if rgba is None:
            for pal in ROBOT_COLORS_RGBA:
                if all(sum((pal[k] - prev[k]) ** 2 for k in range(3)) > 0.12 for prev in used_rgba_list):
                    rgba = pal
                    break
        if rgba is None:
            rgba = ROBOT_COLORS_RGBA[r_idx % len(ROBOT_COLORS_RGBA)]
        used_rgba_list.append(rgba)
        mat_paint = _make_pbr_material(f"Mat_Robot_{r_idx}_Paint", rgba, metallic=0.32, roughness=0.28)
        mat_accent = _make_pbr_material(
            f"Mat_Robot_{r_idx}_Dark",
            (max(0.08, rgba[0] * 0.35), max(0.08, rgba[1] * 0.35), max(0.08, rgba[2] * 0.35), 1.0),
            metallic=0.62,
            roughness=0.34,
        )

        # 1. 落地工业增高钢底座（Pedestal Riser，杜绝悬空！）
        _build_pedestal_riser(
            r_idx=r_idx,
            base_pos=np.asarray(r_spec["base_position"], dtype=np.float64),
            pedestal_height=float(r_spec.get("pedestal_height", 0.0)),
            base_radius=float(r_spec.get("base_radius", 0.18)),
            mount_type=str(r_spec.get("mount_type", "floor")),
            r_coll=r_coll,
            mat_steel=mat_ped_steel,
            mat_dark=mat_cast_iron,
        )

        cap_p0 = payload[f"r{r_idx}_cap_p0"]
        cap_p1 = payload[f"r{r_idx}_cap_p1"]
        cap_r = payload[f"r{r_idx}_cap_r"]
        cap_jids = payload[f"r{r_idx}_cap_jids"]
        cap_gtypes = payload[f"r{r_idx}_cap_gtypes"] if f"r{r_idx}_cap_gtypes" in payload else None
        cap_quat_wxyz = payload[f"r{r_idx}_cap_quat_wxyz"] if f"r{r_idx}_cap_quat_wxyz" in payload else None
        j_pos = payload[f"r{r_idx}_joint_pos"]
        j_axis = payload[f"r{r_idx}_joint_axis"]
        tcp_pos = payload[f"r{r_idx}_tcp_pos"]
        tip_apex_pos = payload[f"r{r_idx}_tip_apex_pos"] if f"r{r_idx}_tip_apex_pos" in payload else None

        # 2. 若存在真实 Isaac Sim CAD 多连杆网格，直接以 7 个真实机械臂铸件连杆动画渲染！
        cad_dir = (proj_root / cad_rel) if (cad_rel and str(proj_root)) else Path("")
        has_link_tfs = (f"r{r_idx}_link_pos" in payload) and (f"r{r_idx}_link_quat_wxyz" in payload)
        used_real_cad = False

        if model_key and has_link_tfs and cad_dir.exists():
            link_pos = payload[f"r{r_idx}_link_pos"]         # (F, 7, 3)
            link_quat = payload[f"r{r_idx}_link_quat_wxyz"]  # (F, 7, 4) [w, x, y, z]
            loaded_links = 0
            for lk in range(7):
                m_cad = _load_obj_mesh_raw(cad_dir / f"link_{lk}.obj", f"R{r_idx}_{model_key}_L{lk}")
                if m_cad is None:
                    continue
                loaded_links += 1
                obj = bpy.data.objects.new(f"R{r_idx}_{model_key}_Link{lk}", m_cad)
                r_coll.objects.link(obj)
                obj.data.materials.append(mat_cast_iron if lk == 0 else (mat_paint if lk in (1, 2, 3, 4) else mat_accent))
                es = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
                es.split_angle = math.radians(36.0)
                obj.rotation_mode = "QUATERNION"
                frames_to_key = [0] if lk == 0 else list(range(num_frames))
                for f_i in frames_to_key:
                    p = link_pos[f_i, lk]
                    qw, qx, qy, qz = link_quat[f_i, lk]
                    obj.location = Vector((float(p[0]), float(p[1]), float(p[2])))
                    obj.rotation_quaternion = Quaternion((float(qw), float(qx), float(qy), float(qz)))
                    if len(frames_to_key) > 1:
                        obj.keyframe_insert(data_path="location", frame=f_i + 1)
                        obj.keyframe_insert(data_path="rotation_quaternion", frame=f_i + 1)
            if loaded_links >= 6:
                used_real_cad = True

        # 3. 参数化 6R 连杆（或 CAD 回退）：绘制与碰撞体积严格 1:1 的实体连杆 + 伺服关节圆筒
        n_caps = len(cap_r)
        for c_idx in range(n_caps):
            jid = int(cap_jids[c_idx])
            if used_real_cad and jid != 7:
                continue  # 真实 CAD 已绘制 link_0..link_6，仅额外绘制末端工具枪 (jid==7)！
            if jid == 0 and float(r_spec.get("pedestal_height", 0.0)) > 0.12 and c_idx > 0:
                continue  # 增高钢柱已由 _build_pedestal_riser 精细构建
            seg_len = float(np.linalg.norm(cap_p1[0, c_idx] - cap_p0[0, c_idx]))
            rad = float(cap_r[c_idx])
            gtype = str(cap_gtypes[c_idx]) if cap_gtypes is not None else "capsule"
            use_exact_quat = False
            if jid == 0:
                mesh = _create_cylinder_mesh(f"R{r_idx}_BaseColMesh", seg_len + 2.0 * rad, rad, segs=26)
                mat = mat_cast_iron
            elif jid == 7 and gtype in ("cone", "tri_pyramid"):
                mesh = _create_cone_mesh(
                    f"R{r_idx}_ToolTip_{gtype}_{c_idx}Mesh",
                    seg_len,
                    rad,
                    segs=(3 if gtype == "tri_pyramid" else 24),
                    smooth=(gtype == "cone"),
                )
                mat = mat_chrome
                use_exact_quat = cap_quat_wxyz is not None
            elif jid == 7:
                mesh = _create_capsule_mesh(f"R{r_idx}_ToolCap{c_idx}Mesh", seg_len, rad, segs=16)
                mat = mat_chrome if c_idx == n_caps - 1 else mat_cast_iron
            else:
                mesh = _create_capsule_mesh(f"R{r_idx}_Link{jid}Cap{c_idx}Mesh", seg_len, rad, segs=20)
                mat = mat_paint if jid in (1, 2, 3, 4) else mat_accent

            obj = bpy.data.objects.new(f"R{r_idx}_Link{jid}_Part{c_idx}", mesh)
            r_coll.objects.link(obj)
            obj.data.materials.append(mat)
            if jid == 7 and gtype == "cone":
                es_c = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
                es_c.split_angle = math.radians(40.0)
            obj.rotation_mode = "QUATERNION"
            frames_to_key = [0] if jid == 0 else list(range(num_frames))
            for f_i in frames_to_key:
                a = cap_p0[f_i, c_idx]
                b = cap_p1[f_i, c_idx]
                mid = 0.5 * (a + b)
                obj.location = Vector((float(mid[0]), float(mid[1]), float(mid[2])))
                if use_exact_quat:
                    qw, qx, qy, qz = cap_quat_wxyz[f_i, c_idx]
                    obj.rotation_quaternion = Quaternion((float(qw), float(qx), float(qy), float(qz)))
                else:
                    obj.rotation_quaternion = _quat_align_z_to_vec(b - a)
                if len(frames_to_key) > 1:
                    obj.keyframe_insert(data_path="location", frame=f_i + 1)
                    obj.keyframe_insert(data_path="rotation_quaternion", frame=f_i + 1)

        if not used_real_cad:
            link_radii = r_spec["link_radii"]
            for j_i in range(6):
                j_rad = float(link_radii[min(j_i + 1, 6)]) * 1.12
                j_width = j_rad * 2.15
                mesh = _create_cylinder_mesh(f"R{r_idx}_JointDrum{j_i}", j_width, j_rad, segs=22)
                drum = bpy.data.objects.new(f"R{r_idx}_JointServo_{j_i+1}", mesh)
                r_coll.objects.link(drum)
                drum.data.materials.append(mat_cast_iron if j_i in (0, 1, 2, 4) else mat_chrome)
                drum.rotation_mode = "QUATERNION"
                for f_i in range(num_frames):
                    p = j_pos[f_i, j_i]
                    ax = j_axis[f_i, j_i]
                    drum.location = Vector((float(p[0]), float(p[1]), float(p[2])))
                    drum.rotation_quaternion = _quat_align_z_to_vec(ax)
                    drum.keyframe_insert(data_path="location", frame=f_i + 1)
                    drum.keyframe_insert(data_path="rotation_quaternion", frame=f_i + 1)

        # 4. 末端 TCP 发光指示小球（5mm 纤巧指示点）+ 锥尖到 TCP 的 5~10mm 发光激光外延指示线！
        bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=0.0048)
        tcp_obj = bpy.context.active_object
        tcp_obj.name = f"R{r_idx}_TCP_Tip"
        tcp_obj.data.materials.append(mat_tcp_glow)
        bpy.context.scene.collection.objects.unlink(tcp_obj)
        r_coll.objects.link(tcp_obj)
        for f_i in range(num_frames):
            tp = tcp_pos[f_i]
            tcp_obj.location = Vector((float(tp[0]), float(tp[1]), float(tp[2])))
            tcp_obj.keyframe_insert(data_path="location", frame=f_i + 1)

        if tip_apex_pos is not None:
            ext_len0 = float(np.linalg.norm(tcp_pos[0] - tip_apex_pos[0]))
            if ext_len0 >= 0.003:
                pin_mesh = _create_cylinder_mesh(f"R{r_idx}_TCP_ExtPinMesh", ext_len0, 0.0018, segs=10)
                pin_obj = bpy.data.objects.new(f"R{r_idx}_TCP_ExtensionBeam", pin_mesh)
                r_coll.objects.link(pin_obj)
                pin_obj.data.materials.append(mat_tcp_glow)
                pin_obj.rotation_mode = "QUATERNION"
                for f_i in range(num_frames):
                    a_p = tip_apex_pos[f_i]
                    b_p = tcp_pos[f_i]
                    mid_p = 0.5 * (a_p + b_p)
                    pin_obj.location = Vector((float(mid_p[0]), float(mid_p[1]), float(mid_p[2])))
                    pin_obj.rotation_quaternion = _quat_align_z_to_vec(b_p - a_p)
                    pin_obj.keyframe_insert(data_path="location", frame=f_i + 1)
                    pin_obj.keyframe_insert(data_path="rotation_quaternion", frame=f_i + 1)


def _build_target_paths(payload: dict) -> None:
    """
    将全部 6-DoF 目标加工路径分为两个清晰 Outliner 图层构建：
    1. `Mandatory_Concave_Seams`（v5.1 翡翠绿加粗高亮）：Phase-0 强制优先生成的内凹直角/锐角接缝；
    2. `Target_Paths`：其余按六大语义表面区 + L4 骨干长缝着色的常规路径。
    """
    mand_coll = bpy.data.collections.new("Mandatory_Concave_Seams")
    bpy.context.scene.collection.children.link(mand_coll)
    paths_coll = bpy.data.collections.new("Target_Paths")
    bpy.context.scene.collection.children.link(paths_coll)

    # Phase-0 强制内凹接缝专属亮翡翠绿材质（直观呼应用户手绘绿色接缝标注！）
    mand_rgba = (0.02, 0.96, 0.36, 1.0)
    mat_mand_std = _make_pbr_material(
        "Mat_Mandatory_Concave_Std", mand_rgba, metallic=0.04, roughness=0.14, emission_strength=5.6
    )
    mat_mand_l4 = _make_pbr_material(
        "Mat_Mandatory_Concave_L4", mand_rgba, metallic=0.04, roughness=0.10, emission_strength=7.2
    )
    cd_mand_std = bpy.data.curves.new(name="Mandatory_Concave_Standard", type="CURVE")
    cd_mand_std.dimensions = "3D"
    cd_mand_std.bevel_depth = 0.0056
    cd_mand_std.bevel_resolution = 3
    cd_mand_l4 = bpy.data.curves.new(name="Mandatory_Concave_L4Backbone", type="CURVE")
    cd_mand_l4.dimensions = "3D"
    cd_mand_l4.bevel_depth = 0.0072
    cd_mand_l4.bevel_resolution = 3

    mats: Dict[str, bpy.types.Material] = {}
    curves_by_key: Dict[Tuple[str, bool], bpy.types.Curve] = {}
    for zname, rgba in ZONE_COLORS_RGBA.items():
        mats[zname] = _make_pbr_material(
            f"Mat_Zone_{zname}", rgba, metallic=0.05, roughness=0.18, emission_strength=4.2
        )
        mats[f"{zname}_L4"] = _make_pbr_material(
            f"Mat_Zone_{zname}_L4", rgba, metallic=0.05, roughness=0.12, emission_strength=6.0
        )
        for is_l4, rad in ((False, 0.0044), (True, 0.0068)):
            tag = "L4Backbone" if is_l4 else "Standard"
            cd = bpy.data.curves.new(name=f"Paths_{zname}_{tag}", type="CURVE")
            cd.dimensions = "3D"
            cd.bevel_depth = rad  # v5.2 纤细管径适配 5~15mm 极紧贴面路径，杜绝视觉穿墙感！
            cd.bevel_resolution = 3
            curves_by_key[(zname, is_l4)] = cd

    paths_meta = json.loads(str(payload["paths_meta_json"].item()))
    for pmeta in paths_meta:
        pid = int(pmeta["path_id"])
        zname = str(pmeta.get("surface_zone", "interior_side_wall"))
        if zname not in ZONE_COLORS_RGBA:
            zname = "interior_side_wall"
        is_l4 = (str(pmeta.get("length_tier", "")) == "L4_backbone") or (float(pmeta.get("total_length_m", 0.0)) >= 0.98)
        is_mand = bool(pmeta.get("is_mandatory_concave_seam", False))
        pts = payload[f"path_{pid}_pos"]
        if len(pts) < 2:
            continue
        target_cd = (cd_mand_l4 if is_l4 else cd_mand_std) if is_mand else curves_by_key[(zname, is_l4)]
        spline = target_cd.splines.new("POLY")
        spline.points.add(len(pts) - 1)
        for k, pt in enumerate(pts):
            spline.points[k].co = (float(pt[0]), float(pt[1]), float(pt[2]), 1.0)

    if len(cd_mand_std.splines) > 0:
        obj_ms = bpy.data.objects.new("MandatoryConcave_Standard", cd_mand_std)
        mand_coll.objects.link(obj_ms)
        obj_ms.data.materials.append(mat_mand_std)
    if len(cd_mand_l4.splines) > 0:
        obj_ml = bpy.data.objects.new("MandatoryConcave_L4", cd_mand_l4)
        mand_coll.objects.link(obj_ml)
        obj_ml.data.materials.append(mat_mand_l4)

    for (zname, is_l4), cd in curves_by_key.items():
        if len(cd.splines) == 0:
            continue
        suffix = "_L4" if is_l4 else ""
        obj = bpy.data.objects.new(f"ZonePaths_{zname}{suffix}", cd)
        paths_coll.objects.link(obj)
        obj.data.materials.append(mats[f"{zname}{suffix}"])


def _create_camera(name: str, cam_pos: Tuple[float, float, float], target: Tuple[float, float, float], lens: float = 36.0) -> bpy.types.Object:
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens
    cdata.clip_start = 0.05
    cdata.clip_end = 120.0
    cobj = bpy.data.objects.new(name, cdata)
    bpy.context.collection.objects.link(cobj)
    cobj.location = Vector(cam_pos)
    direction = Vector(target) - cobj.location
    cobj.rotation_mode = "QUATERNION"
    cobj.rotation_quaternion = direction.to_track_quat("-Z", "Y")
    return cobj


def main() -> None:
    args = _parse_args()
    payload = dict(np.load(args.payload, allow_pickle=False))
    proj_root = Path(args.proj_root) if args.proj_root else Path(__file__).resolve().parents[3]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _configure_cycles(args.samples, args.res_x, args.res_y)

    scene = bpy.context.scene
    num_frames = int(payload["num_frames"])
    hero_frame = int(payload["hero_frame"]) + 1
    closeup_frame = int(payload["closeup_frame"]) + 1 if "closeup_frame" in payload else hero_frame
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = num_frames

    verts = payload["wp_verts"]
    faces = payload["wp_faces"]
    topology_family = str(payload["topology_family"].item())
    is_v5_smooth = bool(int(payload["is_v5_smooth_sculpted"].item())) if "is_v5_smooth_sculpted" in payload else False
    all_pts_min = payload["scene_bbox_min"]
    all_pts_max = payload["scene_bbox_max"]
    wp_min = verts.min(axis=0)
    wp_max = verts.max(axis=0)
    wp_center = 0.5 * (wp_min + wp_max)
    wp_ext = wp_max - wp_min
    scene_center = 0.5 * (all_pts_min + all_pts_max)
    scene_span = float(np.linalg.norm(all_pts_max - all_pts_min))
    wp_radius = 0.5 * float(np.linalg.norm(wp_ext))

    _setup_studio_world_and_floor(wp_center, wp_radius)
    wp_obj, mat_opaque, mat_xray = _build_workpiece(verts, faces, topology_family, is_v5_smooth_sculpted=is_v5_smooth)
    _build_animated_robots(payload, proj_root)
    _build_target_paths(payload)

    dist = max(4.1, scene_span * 0.78)
    t_main = (float(scene_center[0]), float(scene_center[1]), float(max(0.85, wp_center[2] * 0.98)))
    cam_iso1 = _create_camera(
        "Cam_Iso_FrontRight",
        (t_main[0] + dist * 0.72, t_main[1] - dist * 0.74, t_main[2] + dist * 0.50),
        t_main,
        lens=36.0,
    )
    cam_iso2 = _create_camera(
        "Cam_Iso_RearLeft",
        (t_main[0] - dist * 0.74, t_main[1] + dist * 0.72, t_main[2] + dist * 0.48),
        t_main,
        lens=36.0,
    )
    cam_xray = _create_camera(
        "Cam_XRay_High",
        (t_main[0] + dist * 0.52, t_main[1] - dist * 0.62, t_main[2] + dist * 0.66),
        (float(wp_center[0]), float(wp_center[1]), float(wp_center[2])),
        lens=38.0,
    )

    cu_target = payload["closeup_target"]
    cu_cam = payload["closeup_cam"]
    cam_closeup = _create_camera(
        "Cam_Portal_Closeup",
        (float(cu_cam[0]), float(cu_cam[1]), float(cu_cam[2])),
        (float(cu_target[0]), float(cu_target[1]), float(cu_target[2])),
        lens=35.0,
    )

    views_dir = Path(args.views_dir)
    views_dir.mkdir(parents=True, exist_ok=True)
    scene.frame_set(hero_frame)

    wp_obj.data.materials[0] = mat_opaque
    scene.camera = cam_iso1
    scene.render.filepath = str(views_dir / "view1_iso_front.png")
    bpy.ops.render.render(write_still=True)

    scene.camera = cam_iso2
    scene.render.filepath = str(views_dir / "view2_iso_rear.png")
    bpy.ops.render.render(write_still=True)

    wp_obj.data.materials[0] = mat_xray
    scene.camera = cam_xray
    scene.render.filepath = str(views_dir / "view3_xray_cavity.png")
    bpy.ops.render.render(write_still=True)

    scene.frame_set(closeup_frame)
    wp_obj.data.materials[0] = mat_opaque
    scene.camera = cam_closeup
    scene.render.filepath = str(views_dir / "view4_portal_closeup.png")
    bpy.ops.render.render(write_still=True)

    # 可选 v5/v5.1 专属无遮挡金属掠射光微细节特写四连图（隐藏机械臂与路径，专门检视 C2 包边/端凹/内腔高频锐角微细节！）
    if args.detail_closeup:
        hidden_colls = []
        for coll in bpy.data.collections:
            if coll.name.startswith("Robot_") or coll.name in ("Target_Paths", "Mandatory_Concave_Seams"):
                coll.hide_render = True
                hidden_colls.append(coll)

        # 增设低角度硬质金属掠射高光灯（Raking Grazing Light），让 10~25mm 冲压微细节纤毫毕现！
        rake_lights = [
            ("Rake_Key_Low", (wp_center[0] + wp_ext[0] * 0.95, wp_center[1] - wp_ext[1] * 1.45, wp_center[2] + 0.65), 1100.0, 1.4, (1.0, 0.95, 0.88)),
            ("Rake_Rim_Side", (wp_center[0] - wp_ext[0] * 0.90, wp_center[1] - wp_ext[1] * 1.55, wp_center[2] + 1.80), 950.0, 1.2, (0.84, 0.92, 1.0)),
        ]
        rake_objs = []
        t_wp_v = Vector((float(wp_center[0]), float(wp_center[1]), float(wp_center[2])))
        for lname, lpos, energy, lsize, lcol in rake_lights:
            ld = bpy.data.lights.new(name=lname, type="AREA")
            ld.energy = energy
            ld.size = lsize
            ld.color = lcol
            lo = bpy.data.objects.new(name=lname, object_data=ld)
            bpy.context.collection.objects.link(lo)
            lo.location = Vector(lpos)
            lo.rotation_mode = "QUATERNION"
            lo.rotation_quaternion = (t_wp_v - lo.location).to_track_quat("-Z", "Y")
            rake_objs.append(lo)

        wp_obj.data.materials[0] = mat_opaque
        d_wp = max(3.2, wp_radius * 2.15)
        hx_w = 0.5 * float(wp_ext[0])
        hy_w = 0.5 * float(wp_ext[1])
        hz_w = 0.5 * float(wp_ext[2])

        # Detail 1: 纯工件 3/4 完整轮廓与轮拱/机舱全景
        c_d1 = _create_camera(
            "Cam_Detail_BareOverview",
            (float(wp_center[0] + d_wp * 0.72), float(wp_center[1] - d_wp * 0.78), float(wp_center[2] + d_wp * 0.42)),
            (float(wp_center[0]), float(wp_center[1]), float(wp_center[2] - 0.05)),
            lens=42.0,
        )
        # Detail 2: 侧门/圆孔包边卷唇 + 收尾内凹特写（低掠射视角近距放大）
        hem_tgt = payload["detail_hem_target"] if "detail_hem_target" in payload else np.array([wp_center[0] + 0.15 * hx_w, wp_min[1] + 0.08, wp_center[2] + 0.06])
        hem_cam = payload["detail_hem_cam"] if "detail_hem_cam" in payload else np.array([hem_tgt[0] + 0.85, wp_min[1] - 1.25, hem_tgt[2] + 0.42])
        c_d2 = _create_camera(
            "Cam_Detail_HemmingMacro",
            (float(hem_cam[0]), float(hem_cam[1]), float(hem_cam[2])),
            (float(hem_tgt[0]), float(hem_tgt[1]), float(hem_tgt[2])),
            lens=52.0,
        )
        # Detail 3: 内腔底板座椅滑轨凹槽 / 奇异体内腔高频锐折肋特写
        if "detail_cav_target" in payload and "detail_cav_cam" in payload:
            flr_tgt = tuple(float(v) for v in payload["detail_cav_target"])
            flr_cam = tuple(float(v) for v in payload["detail_cav_cam"])
            c_d3 = _create_camera("Cam_Detail_FloorChannel", flr_cam, flr_tgt, lens=42.0)
        else:
            flr_tgt = (float(wp_center[0]), float(wp_center[1] - 0.12 * hy_w), float(wp_min[2] + 0.36 * wp_ext[2]))
            c_d3 = _create_camera(
                "Cam_Detail_FloorChannel",
                (float(wp_center[0] + 0.48 * hx_w), float(wp_min[1] - 0.85), float(wp_max[2] + 1.28)),
                flr_tgt,
                lens=46.0,
            )
        # Detail 4: 侧围腰线/轮拱/凸台压窝掠射光微起伏特写
        flank_tgt = (float(wp_center[0] - 0.18 * hx_w), float(wp_min[1] + 0.05), float(wp_center[2] + 0.02 * hz_w))
        c_d4 = _create_camera(
            "Cam_Detail_FlankRaking",
            (float(wp_center[0] - 0.95 * hx_w), float(wp_min[1] - 1.18), float(wp_center[2] + 0.38)),
            flank_tgt,
            lens=50.0,
        )

        for cname, cam_o in [
            ("detail1_bare_overview.png", c_d1),
            ("detail2_hemming_macro.png", c_d2),
            ("detail3_floor_channel.png", c_d3),
            ("detail4_flank_raking.png", c_d4),
        ]:
            scene.camera = cam_o
            scene.render.filepath = str(views_dir / cname)
            bpy.ops.render.render(write_still=True)

        # 还原 .blend 中机械臂与路径的正常可见性并移除临时特写灯
        for coll in hidden_colls:
            coll.hide_render = False
        for lo in rake_objs:
            bpy.data.objects.remove(lo, do_unlink=True)

    scene.camera = cam_iso1
    scene.frame_set(hero_frame)
    blend_path = Path(args.blend_out)
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=True)
    print(f"[Blender] 已导出 v5 .blend 与多视角 Cycles 渲染图 -> {blend_path}", flush=True)


if __name__ == "__main__":
    main()
