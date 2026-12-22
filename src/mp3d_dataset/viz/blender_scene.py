"""
Blender 5.2.6 LTS 实体工业 3D 场景构建、动画关键帧与 Cycles GPU 多视角渲染内核。

运行环境：Blender 5.2.6 LTS 内置 Python（仅依赖 bpy / mathutils / numpy / 标准库）。
由 `scripts/export_blender.py` 传入预计算好的 Pinocchio 精确运动学世界坐标数据包（.npz），
构建：
1. 巨型封闭多腔带孔工件实体（带精细金属拉丝材质与 X-Ray 透视材质）；
2. 2~5 台粗壮实体 6 轴工业机械臂（底座法兰 + 铸铁回转塔 + 横置伺服减速机关节圆筒 + 粗壮实体大臂/前臂/手腕 + 折角工具枪）；
3. 语义着色的 3D 实体管状 6-DoF 目标加工路径（深腔青色 / 孔缘亮黄 / 跨洞品红）；
4. 完整 30 fps 关键帧动画，导出自包含 `.blend` 场景文件（Windows Blender 5.2.6 LTS 双击即播）；
5. 驱动 NVIDIA RTX A6000 Cycles GPU 渲染 4 张高分辨率工业视角大图（含近距钻洞特写镜头）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import List, Tuple

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector


ROBOT_COLORS_RGBA = [
    (0.92, 0.32, 0.06, 1.0),  # Robot 0: ABB 工业橙
    (0.08, 0.42, 0.85, 1.0),  # Robot 1: 工业钴蓝
    (0.88, 0.66, 0.04, 1.0),  # Robot 2: Fanuc 工业黄
    (0.05, 0.62, 0.46, 1.0),  # Robot 3: 工业翡翠绿
    (0.76, 0.14, 0.40, 1.0),  # Robot 4: 工业洋红
]

PATH_COLORS_RGBA = {
    "cross_body_corner_seam": (1.00, 0.20, 0.02, 1.0),         # 对侧跨窗深角：亮红橙（一眼定位高难王牌！）
    "deep_corner_pocket_seam": (0.00, 0.88, 1.00, 1.0),        # 深腔隐蔽折角：霓虹青
    "interior_surface_handoff_seam": (1.00, 0.16, 0.54, 1.0),  # 腔内跨洞换臂：艳品红
    "tight_crease_exterior_seam": (0.72, 0.94, 0.05, 1.0),     # 外部深折槽角：亮柠黄
    "simple_accessible_seam": (0.52, 0.78, 1.00, 1.0),         # 10% 常规简单：浅冰蓝
    # 兼容 v2 路径类别名
    "portal_interior_seam": (0.00, 0.88, 1.00, 1.0),
    "portal_rim_seam": (0.72, 0.94, 0.05, 1.0),
    "cross_portal_handoff_seam": (1.00, 0.18, 0.52, 1.0),
    "exterior_surface_seam": (0.98, 0.58, 0.12, 1.0),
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
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--res_x", type=int, default=960)
    parser.add_argument("--res_y", type=int, default=640)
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
    scene.cycles.transparent_max_bounces = 12
    scene.cycles.transmission_bounces = 6

    try:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass

    # 自动启用服务器 RTX A6000 GPU（OPTIX 优先，CUDA 次之，无 GPU 自动退回 CPU）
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
    scene.view_settings.exposure = 0.05


def _make_pbr_material(
    name: str,
    rgba: Tuple[float, float, float, float],
    metallic: float = 0.25,
    roughness: float = 0.35,
    emission_strength: float = 0.0,
    alpha: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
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
    # 明亮柔和工业影棚环境光（避免封闭孔洞内部漆黑看不清）
    world = bpy.data.worlds.new("MP3D_Studio_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.86, 0.89, 0.94, 1.0)
        bg.inputs[1].default_value = 0.72

    # 1m 工业标尺网格地板（直观体现 3m 级巨型工件与 2m 级机械臂真实物理尺度）
    floor_size = max(18.0, wp_radius * 8.0)
    bpy.ops.mesh.primitive_plane_add(size=floor_size, location=(float(wp_center[0]), float(wp_center[1]), 0.0))
    floor_obj = bpy.context.active_object
    floor_obj.name = "Workshop_Floor"

    mat = bpy.data.materials.new("Mat_Workshop_Floor")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.78
    bsdf.inputs["Metallic"].default_value = 0.05

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Brick Width"].default_value = 1.0
    brick.inputs["Row Height"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = 0.018
    brick.inputs["Mortar Smooth"].default_value = 0.05
    brick.inputs["Color1"].default_value = (0.86, 0.88, 0.91, 1.0)
    brick.inputs["Color2"].default_value = (0.84, 0.86, 0.89, 1.0)
    brick.inputs["Mortar"].default_value = (0.60, 0.65, 0.72, 1.0)

    nt.links.new(tex_coord.outputs["Object"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    floor_obj.data.materials.append(mat)

    # 三点工业影棚面光源（主光 + 冷色补光 + 轮廓背光 + 顶部洞内柔和补光）
    lights = [
        ("Key_Light", (wp_center[0] + 5.2, wp_center[1] - 5.5, 6.2), 1450.0, 4.5, (1.0, 0.97, 0.92)),
        ("Fill_Light", (wp_center[0] - 5.5, wp_center[1] - 4.2, 4.5), 750.0, 5.5, (0.86, 0.92, 1.0)),
        ("Rim_Light", (wp_center[0] - 2.5, wp_center[1] + 6.2, 5.2), 950.0, 4.0, (0.94, 0.96, 1.0)),
        ("Top_Cavity_Light", (wp_center[0], wp_center[1], wp_center[2] + 4.8), 420.0, 3.0, (1.0, 1.0, 1.0)),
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
) -> Tuple[bpy.types.Object, bpy.types.Material, bpy.types.Material]:
    mesh = bpy.data.meshes.new("Workpiece_Mesh")
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    obj = bpy.data.objects.new("Workpiece_Shell", mesh)
    bpy.context.collection.objects.link(obj)

    # 汽车白模与工业 CSG 采用锐边法向切分，奇异 SDF 保持有机平滑曲面
    if topology_family != "exotic_topology":
        mod = obj.modifiers.new(name="EdgeSplit", type="EDGE_SPLIT")
        mod.split_angle = math.radians(32.0)

    # 依据家族微调高级工业金属漆色调，保证与鲜艳机械臂、霓虹路径高对比度
    if topology_family == "automotive_biw":
        base_col = (0.52, 0.58, 0.66, 1.0)  # 镀锌汽车白车身冷银钢蓝
    elif topology_family == "industrial_csg":
        base_col = (0.48, 0.53, 0.58, 1.0)  # 航空/重工喷砂钛灰
    else:
        base_col = (0.50, 0.46, 0.62, 1.0)  # 奇异雕塑阳极紫银

    mat_opaque = _make_pbr_material(
        "Mat_Workpiece_Solid", base_col, metallic=0.58, roughness=0.34, alpha=1.0
    )
    mat_xray = _make_pbr_material(
        "Mat_Workpiece_XRay", (0.32, 0.50, 0.72, 1.0), metallic=0.02, roughness=0.42, alpha=0.22
    )
    obj.data.materials.append(mat_opaque)
    obj.data.materials.append(mat_xray)
    return obj, mat_opaque, mat_xray


def _create_capsule_mesh(name: str, length: float, radius: float, segs: int = 20) -> bpy.types.Mesh:
    """沿局部 +Z 构造中心在原点、两端带光滑半球端盖的工业实体胶囊体网格（与 coal.Capsule 1:1 匹配）。"""
    length = max(1e-4, float(length))
    radius = max(1e-3, float(radius))
    rings = 6
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, ...]] = []

    half_l = 0.5 * length
    # 底部极点
    verts.append((0.0, 0.0, -half_l - radius))
    # 下半球纬圈
    for r_i in range(1, rings + 1):
        phi = -0.5 * math.pi + (0.5 * math.pi) * (r_i / rings)
        z = -half_l + radius * math.sin(phi)
        rad = radius * math.cos(phi)
        for s_i in range(segs):
            th = 2.0 * math.pi * s_i / segs
            verts.append((rad * math.cos(th), rad * math.sin(th), z))
    # 上半球纬圈
    for r_i in range(0, rings):
        phi = (0.5 * math.pi) * (r_i / rings)
        z = half_l + radius * math.sin(phi)
        rad = radius * math.cos(phi)
        for s_i in range(segs):
            th = 2.0 * math.pi * s_i / segs
            verts.append((rad * math.cos(th), rad * math.sin(th), z))
    # 顶部极点
    top_idx = len(verts)
    verts.append((0.0, 0.0, half_l + radius))

    # 底部极帽扇形
    for s_i in range(segs):
        s_next = (s_i + 1) % segs
        faces.append((0, 1 + s_next, 1 + s_i))
    # 中间所有纬带（含下球、圆柱体、上球）
    total_rings = 2 * rings
    for r_i in range(total_rings - 1):
        row0 = 1 + r_i * segs
        row1 = 1 + (r_i + 1) * segs
        for s_i in range(segs):
            s_next = (s_i + 1) % segs
            faces.append((row0 + s_i, row0 + s_next, row1 + s_next, row1 + s_i))
    # 顶部极帽扇形
    last_row = 1 + (total_rings - 1) * segs
    for s_i in range(segs):
        s_next = (s_i + 1) % segs
        faces.append((last_row + s_i, last_row + s_next, top_idx))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    return mesh


def _create_cylinder_mesh(name: str, length: float, radius: float, segs: int = 24) -> bpy.types.Mesh:
    """沿局部 +Z 构造中心在原点的平端工业减速机/法兰实心圆柱网格。"""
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
    """返回将局部 +Z 对齐到三维方向向量 v 的 Blender 四元数 (w, x, y, z)。"""
    vec = Vector((float(v[0]), float(v[1]), float(v[2])))
    if vec.length < 1e-8:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    return Vector((0.0, 0.0, 1.0)).rotation_difference(vec.normalized())


def _build_animated_robots(payload: dict) -> None:
    """构建 2~5 台粗壮实体工业 6R 机械臂，并写入 30 fps 全程平滑关键帧动画。"""
    num_robots = int(payload["num_robots"])
    num_frames = int(payload["num_frames"])
    meta_robots = json.loads(str(payload["robots_meta_json"].item()))

    mat_cast_iron = _make_pbr_material(
        "Mat_Robot_CastIron", (0.14, 0.16, 0.19, 1.0), metallic=0.82, roughness=0.38
    )
    mat_chrome = _make_pbr_material(
        "Mat_Robot_Chrome", (0.78, 0.80, 0.84, 1.0), metallic=0.92, roughness=0.22
    )
    mat_tcp_glow = _make_pbr_material(
        "Mat_TCP_Glow", (1.0, 0.92, 0.25, 1.0), metallic=0.1, roughness=0.2, emission_strength=2.5
    )

    for r_idx in range(num_robots):
        col_name = f"Robot_{r_idx}"
        r_coll = bpy.data.collections.new(col_name)
        bpy.context.scene.collection.children.link(r_coll)

        rgba = ROBOT_COLORS_RGBA[r_idx % len(ROBOT_COLORS_RGBA)]
        mat_paint = _make_pbr_material(
            f"Mat_Robot_{r_idx}_Paint", rgba, metallic=0.32, roughness=0.28
        )
        mat_accent = _make_pbr_material(
            f"Mat_Robot_{r_idx}_Dark",
            (rgba[0] * 0.45, rgba[1] * 0.45, rgba[2] * 0.45, 1.0),
            metallic=0.55,
            roughness=0.35,
        )

        # 读取预计算的世界系连杆端点与关节轴线数组
        # cap_p0/cap_p1: (F, C, 3), cap_r: (C,), cap_jids: (C,)
        cap_p0 = payload[f"r{r_idx}_cap_p0"]
        cap_p1 = payload[f"r{r_idx}_cap_p1"]
        cap_r = payload[f"r{r_idx}_cap_r"]
        cap_jids = payload[f"r{r_idx}_cap_jids"]
        # joint_pos/joint_axis: (F, 6, 3)
        j_pos = payload[f"r{r_idx}_joint_pos"]
        j_axis = payload[f"r{r_idx}_joint_axis"]
        tcp_pos = payload[f"r{r_idx}_tcp_pos"]
        r_spec = meta_robots[r_idx]

        # 1. 重型方形法兰地脚底板（严丝合缝坐落于底座底面）
        base_a = cap_p0[0, 0]
        base_b = cap_p1[0, 0]
        base_rad = float(cap_r[0])
        base_dir = base_b - base_a
        base_axis = Vector(base_dir.tolist()).normalized() if np.linalg.norm(base_dir) > 1e-6 else Vector((0.0, 0.0, 1.0))
        base_bottom = Vector(base_a.tolist()) - base_axis * base_rad
        flange_w = base_rad * 2.55
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        flange = bpy.context.active_object
        flange.name = f"R{r_idx}_BaseFlange"
        flange.scale = (flange_w, flange_w, 0.065)
        flange.location = base_bottom + base_axis * 0.032
        flange.rotation_mode = "QUATERNION"
        flange.rotation_quaternion = _quat_align_z_to_vec(base_dir)
        flange.data.materials.append(mat_cast_iron)
        mod_b = flange.modifiers.new("Bevel", "BEVEL")
        mod_b.width = 0.012
        bpy.context.scene.collection.objects.unlink(flange)
        r_coll.objects.link(flange)

        # 2. 全部实体连杆与工具几何体（精确 1:1 匹配碰撞体积半径！）
        n_caps = len(cap_r)
        for c_idx in range(n_caps):
            jid = int(cap_jids[c_idx])
            seg_len = float(np.linalg.norm(cap_p1[0, c_idx] - cap_p0[0, c_idx]))
            rad = float(cap_r[c_idx])

            if jid == 0:
                # 底座主柱采用含两端胶囊总高度的实心平端铸铁柱（精准覆盖 [0, base_height]）
                mesh = _create_cylinder_mesh(f"R{r_idx}_BaseColMesh", seg_len + 2.0 * rad, rad, segs=28)
                mat = mat_cast_iron
            elif jid == 7:
                mesh = _create_capsule_mesh(f"R{r_idx}_ToolCap{c_idx}Mesh", seg_len, rad, segs=16)
                mat = mat_chrome if c_idx == n_caps - 1 else mat_cast_iron
            else:
                mesh = _create_capsule_mesh(f"R{r_idx}_Link{jid}Cap{c_idx}Mesh", seg_len, rad, segs=20)
                mat = mat_paint if jid in (1, 2, 3, 4) else mat_accent

            obj = bpy.data.objects.new(f"R{r_idx}_Link{jid}_Part{c_idx}", mesh)
            r_coll.objects.link(obj)
            obj.data.materials.append(mat)
            if jid == 0:
                es = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
                es.split_angle = math.radians(35.0)
            obj.rotation_mode = "QUATERNION"

            # 静态底座仅设首帧，运动连杆写入全部关键帧
            frames_to_key = [0] if jid == 0 else list(range(num_frames))
            for f_i in frames_to_key:
                a = cap_p0[f_i, c_idx]
                b = cap_p1[f_i, c_idx]
                mid = 0.5 * (a + b)
                obj.location = Vector((float(mid[0]), float(mid[1]), float(mid[2])))
                obj.rotation_quaternion = _quat_align_z_to_vec(b - a)
                if len(frames_to_key) > 1:
                    obj.keyframe_insert(data_path="location", frame=f_i + 1)
                    obj.keyframe_insert(data_path="rotation_quaternion", frame=f_i + 1)

        # 3. 6 个横置工业伺服电机/谐波减速机关节圆筒（赋予真实工业机器人机械质感！）
        link_radii = r_spec["link_radii"]
        for j_i in range(6):
            j_rad = float(link_radii[min(j_i + 1, 6)]) * 1.12
            j_width = j_rad * 2.15
            mesh = _create_cylinder_mesh(f"R{r_idx}_JointDrum{j_i}", j_width, j_rad, segs=24)
            drum = bpy.data.objects.new(f"R{r_idx}_JointServo_{j_i+1}", mesh)
            r_coll.objects.link(drum)
            drum.data.materials.append(mat_cast_iron if j_i in (0, 1, 2, 4) else mat_chrome)
            es = drum.modifiers.new("EdgeSplit", "EDGE_SPLIT")
            es.split_angle = math.radians(35.0)
            drum.rotation_mode = "QUATERNION"

            for f_i in range(num_frames):
                p = j_pos[f_i, j_i]
                ax = j_axis[f_i, j_i]
                drum.location = Vector((float(p[0]), float(p[1]), float(p[2])))
                drum.rotation_quaternion = _quat_align_z_to_vec(ax)
                drum.keyframe_insert(data_path="location", frame=f_i + 1)
                drum.keyframe_insert(data_path="rotation_quaternion", frame=f_i + 1)

        # 4. 末端 TCP 发光指示小球（清晰标示焊嘴/胶枪加工尖端）
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.022)
        tcp_obj = bpy.context.active_object
        tcp_obj.name = f"R{r_idx}_TCP_Tip"
        tcp_obj.data.materials.append(mat_tcp_glow)
        bpy.context.scene.collection.objects.unlink(tcp_obj)
        r_coll.objects.link(tcp_obj)
        for f_i in range(num_frames):
            tp = tcp_pos[f_i]
            tcp_obj.location = Vector((float(tp[0]), float(tp[1]), float(tp[2])))
            tcp_obj.keyframe_insert(data_path="location", frame=f_i + 1)


def _build_target_paths(payload: dict) -> None:
    """将全部 6-DoF 目标加工路径构建为平滑自发光 3D 实体管状曲线。"""
    paths_coll = bpy.data.collections.new("Target_Paths")
    bpy.context.scene.collection.children.link(paths_coll)

    mats = {}
    for ptype, rgba in PATH_COLORS_RGBA.items():
        mats[ptype] = _make_pbr_material(
            f"Mat_Path_{ptype}", rgba, metallic=0.05, roughness=0.22, emission_strength=2.8
        )

    paths_meta = json.loads(str(payload["paths_meta_json"].item()))
    for pmeta in paths_meta:
        pid = int(pmeta["path_id"])
        ptype = str(pmeta["path_type"])
        pts = payload[f"path_{pid}_pos"]
        if len(pts) < 2:
            continue

        curve_data = bpy.data.curves.new(name=f"PathCurve_{pid}", type="CURVE")
        curve_data.dimensions = "3D"
        curve_data.bevel_depth = 0.0115
        curve_data.bevel_resolution = 4
        spline = curve_data.splines.new("POLY")
        spline.points.add(len(pts) - 1)
        for k, pt in enumerate(pts):
            spline.points[k].co = (float(pt[0]), float(pt[1]), float(pt[2]), 1.0)

        obj = bpy.data.objects.new(f"TargetPath_{pid:02d}_{ptype}", curve_data)
        paths_coll.objects.link(obj)
        obj.data.materials.append(mats.get(ptype, mats["deep_corner_pocket_seam"]))


def _create_camera(name: str, cam_pos: Tuple[float, float, float], target: Tuple[float, float, float], lens: float = 36.0) -> bpy.types.Object:
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens
    cdata.clip_start = 0.05
    cdata.clip_end = 100.0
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

    # 重置为空白场景
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _configure_cycles(args.samples, args.res_x, args.res_y)

    scene = bpy.context.scene
    num_frames = int(payload["num_frames"])
    hero_frame = int(payload["hero_frame"]) + 1  # Blender 帧号从 1 开始
    closeup_frame = int(payload["closeup_frame"]) + 1 if "closeup_frame" in payload else hero_frame
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = num_frames

    verts = payload["wp_verts"]
    faces = payload["wp_faces"]
    topology_family = str(payload["topology_family"].item())
    all_pts_min = payload["scene_bbox_min"]
    all_pts_max = payload["scene_bbox_max"]
    wp_center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    scene_center = 0.5 * (all_pts_min + all_pts_max)
    scene_span = float(np.linalg.norm(all_pts_max - all_pts_min))
    wp_radius = 0.5 * float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))

    _setup_studio_world_and_floor(wp_center, wp_radius)
    wp_obj, mat_opaque, mat_xray = _build_workpiece(verts, faces, topology_family)
    _build_animated_robots(payload)
    _build_target_paths(payload)

    # 设置 4 个专业工业审图机位
    dist = max(4.8, scene_span * 1.05)
    t_main = (float(scene_center[0]), float(scene_center[1]), float(max(0.75, wp_center[2] * 0.92)))
    cam_iso1 = _create_camera(
        "Cam_Iso_FrontRight",
        (t_main[0] + dist * 0.72, t_main[1] - dist * 0.74, t_main[2] + dist * 0.52),
        t_main,
        lens=36.0,
    )
    cam_iso2 = _create_camera(
        "Cam_Iso_RearLeft",
        (t_main[0] - dist * 0.74, t_main[1] + dist * 0.72, t_main[2] + dist * 0.50),
        t_main,
        lens=36.0,
    )
    cam_xray = _create_camera(
        "Cam_XRay_High",
        (t_main[0] + dist * 0.55, t_main[1] - dist * 0.62, t_main[2] + dist * 0.72),
        (float(wp_center[0]), float(wp_center[1]), float(wp_center[2])),
        lens=38.0,
    )

    # 近距钻洞特写机位（直接对准最精彩的穿洞加工孔口！）
    cu_target = payload["closeup_target"]
    cu_cam = payload["closeup_cam"]
    cam_closeup = _create_camera(
        "Cam_Portal_Closeup",
        (float(cu_cam[0]), float(cu_cam[1]), float(cu_cam[2])),
        (float(cu_target[0]), float(cu_target[1]), float(cu_target[2])),
        lens=42.0,
    )

    views_dir = Path(args.views_dir)
    views_dir.mkdir(parents=True, exist_ok=True)

    # 定位至高光工作帧渲染 4 个视角
    scene.frame_set(hero_frame)

    # View 1: 主 3/4 工业全景（实体不透明）
    wp_obj.data.materials[0] = mat_opaque
    scene.camera = cam_iso1
    scene.render.filepath = str(views_dir / "view1_iso_front.png")
    bpy.ops.render.render(write_still=True)

    # View 2: 对向 3/4 背侧全景（实体不透明）
    scene.camera = cam_iso2
    scene.render.filepath = str(views_dir / "view2_iso_rear.png")
    bpy.ops.render.render(write_still=True)

    # View 3: 半透明 X-Ray 透视全景（清晰洞察深腔内部钻洞轨迹与所有内壁目标路径！）
    wp_obj.data.materials[0] = mat_xray
    scene.camera = cam_xray
    scene.render.filepath = str(views_dir / "view3_xray_cavity.png")
    bpy.ops.render.render(write_still=True)

    # View 4: 孔洞穿插近距特写（跳转至专属近距钻洞高光帧 closeup_frame，100% 拍到粗壮机械臂正在紧致孔洞中作业！）
    scene.frame_set(closeup_frame)
    wp_obj.data.materials[0] = mat_opaque
    scene.camera = cam_closeup
    scene.render.filepath = str(views_dir / "view4_portal_closeup.png")
    bpy.ops.render.render(write_still=True)

    # 恢复主视角并保存自包含压缩 .blend 工程文件（供 Windows Blender 5.2.6 LTS 直接双击查看与播放）
    scene.camera = cam_iso1
    scene.frame_set(hero_frame)
    blend_path = Path(args.blend_out)
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=True)
    print(f"[Blender] 已导出 .blend 与 4 视角 Cycles 渲染图 -> {blend_path}", flush=True)


if __name__ == "__main__":
    main()
