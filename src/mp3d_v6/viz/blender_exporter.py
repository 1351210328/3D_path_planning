"""
MP3D-Synth v6.0 独立 Blender 5.2.6 LTS 场景构建与 Cycles GPU 多视角渲染脚本（Zero-Legacy）。

原生兼容：
- 压缩 `.glb` 工件网格（经轻量 `.npz` 载荷直送 Blender，无任何坐标轴偏差）；
- 真实 Isaac Sim CAD 6 轴机器人 + 落地钢底座 + 圆锥/正三角锥枪尖与 5–10 mm 发光外延 TCP；
- 默认 Solid 实体视图全彩着色（`mat.diffuse_color` + Principled BSDF 同步设置）。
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
    (0.92, 0.34, 0.06, 1.0),
    (0.08, 0.42, 0.85, 1.0),
    (0.92, 0.72, 0.04, 1.0),
    (0.05, 0.62, 0.46, 1.0),
    (0.78, 0.14, 0.32, 1.0),
    (0.52, 0.24, 0.86, 1.0),
]

ZONE_COLORS_RGBA = {
    "interior_ceiling": (0.96, 0.16, 0.90, 1.0),
    "interior_side_wall": (0.00, 0.88, 1.00, 1.0),
    "interior_front_rear": (1.00, 0.28, 0.04, 1.0),
    "interior_floor_corner": (1.00, 0.78, 0.05, 1.0),
    "exterior_ceiling_crease": (0.42, 0.94, 0.10, 1.0),
    "simple_accessible_seam": (0.55, 0.78, 1.00, 1.0),
}


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--payload", type=str, required=True)
    p.add_argument("--blend_out", type=str, required=True)
    p.add_argument("--views_dir", type=str, required=True)
    p.add_argument("--proj_root", type=str, default="")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--res_x", type=int, default=960)
    p.add_argument("--res_y", type=int, default=640)
    return p.parse_args(argv)


def _configure_cycles(samples: int, res_x: int, res_y: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.max_bounces = 8
    scene.cycles.transparent_max_bounces = 14
    try:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    gpu_ok = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for bk in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = bk
                prefs.get_devices()
                devs = [d for d in prefs.devices if d.type == bk]
                if devs:
                    for d in prefs.devices:
                        d.use = d.type == bk
                    scene.cycles.device = "GPU"
                    gpu_ok = True
                    break
            except Exception:
                continue
    except Exception:
        pass
    if not gpu_ok:
        scene.cycles.device = "CPU"
    scene.render.resolution_x = int(res_x)
    scene.render.resolution_y = int(res_y)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        pass
    scene.view_settings.exposure = -0.15


def _make_mat(name: str, rgba: Tuple[float, float, float, float], metallic: float = 0.25, roughness: float = 0.35, emission: float = 0.0, alpha: float = 1.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.diffuse_color = (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(alpha))
    mat.metallic = float(metallic)
    mat.roughness = float(roughness)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF") or mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha
    if emission > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def _setup_studio(wp_center: np.ndarray, wp_radius: float) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("MP3D_v6_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.10, 0.13, 0.18, 1.0)
        bg.inputs[1].default_value = 0.55

    bpy.ops.mesh.primitive_plane_add(size=max(24.0, wp_radius * 9.0), location=(float(wp_center[0]), float(wp_center[1]), 0.0))
    fl = bpy.context.active_object
    fl.name = "Workshop_Floor"
    mat = _make_mat("Mat_Floor", (0.14, 0.17, 0.22, 1.0), metallic=0.06, roughness=0.82)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    br = nt.nodes.new("ShaderNodeTexBrick")
    br.offset = 0.0; br.inputs["Scale"].default_value = 1.0
    br.inputs["Brick Width"].default_value = 1.0; br.inputs["Row Height"].default_value = 1.0
    br.inputs["Mortar Size"].default_value = 0.022
    br.inputs["Color1"].default_value = (0.15, 0.18, 0.23, 1.0)
    br.inputs["Color2"].default_value = (0.13, 0.16, 0.21, 1.0)
    br.inputs["Mortar"].default_value = (0.28, 0.35, 0.46, 1.0)
    nt.links.new(tc.outputs["Object"], br.inputs["Vector"])
    nt.links.new(br.outputs["Color"], bsdf.inputs["Base Color"])
    fl.data.materials.append(mat)

    target = Vector((float(wp_center[0]), float(wp_center[1]), float(wp_center[2])))
    for name, pos, eng, sz, col in [
        ("Key", (wp_center[0] + 5.8, wp_center[1] - 6.0, 6.8), 1550.0, 4.5, (1.0, 0.97, 0.94)),
        ("Fill", (wp_center[0] - 6.0, wp_center[1] - 4.8, 5.2), 620.0, 5.5, (0.86, 0.92, 1.0)),
        ("Rim", (wp_center[0] - 2.6, wp_center[1] + 6.5, 5.8), 1100.0, 4.2, (0.92, 0.96, 1.0)),
        ("Top", (wp_center[0], wp_center[1], wp_center[2] + 5.0), 480.0, 3.2, (1.0, 1.0, 1.0)),
    ]:
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy, ld.size, ld.color = eng, sz, col
        lo = bpy.data.objects.new(name=name, object_data=ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(pos)
        lo.rotation_mode = "QUATERNION"
        lo.rotation_quaternion = (target - lo.location).to_track_quat("-Z", "Y")


def _load_obj_raw(path: Path, name: str):
    if not path.exists():
        return None
    verts, faces = [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                t = line.split()
                if len(t) >= 4:
                    verts.append((float(t[1]), float(t[2]), float(t[3])))
            elif line.startswith("f "):
                idx = [int(tk.split("/")[0]) - 1 for tk in line.split()[1:]]
                if len(idx) >= 3:
                    faces.append(tuple(idx))
    if len(verts) < 3 or not faces:
        return None
    m = bpy.data.meshes.new(name)
    m.from_pydata(verts, [], faces)
    m.update()
    m.polygons.foreach_set("use_smooth", [True] * len(m.polygons))
    return m


def _create_cap_mesh(name: str, length: float, radius: float, segs: int = 16):
    length, radius = max(1e-4, float(length)), max(1e-3, float(radius))
    hl = 0.5 * length
    verts = [(0.0, 0.0, -hl - radius)]
    faces = []
    rings = 4
    for ri in range(1, rings + 1):
        ph = -0.5 * math.pi + 0.5 * math.pi * (ri / rings)
        z, rad = -hl + radius * math.sin(ph), radius * math.cos(ph)
        for si in range(segs):
            th = 2.0 * math.pi * si / segs
            verts.append((rad * math.cos(th), rad * math.sin(th), z))
    for ri in range(rings):
        ph = 0.5 * math.pi * (ri / rings)
        z, rad = hl + radius * math.sin(ph), radius * math.cos(ph)
        for si in range(segs):
            th = 2.0 * math.pi * si / segs
            verts.append((rad * math.cos(th), rad * math.sin(th), z))
    top = len(verts); verts.append((0.0, 0.0, hl + radius))
    for si in range(segs):
        sn = (si + 1) % segs
        faces.append((0, 1 + sn, 1 + si))
    for ri in range(2 * rings - 1):
        r0, r1 = 1 + ri * segs, 1 + (ri + 1) * segs
        for si in range(segs):
            sn = (si + 1) % segs
            faces.append((r0 + si, r0 + sn, r1 + sn, r1 + si))
    lr = 1 + (2 * rings - 1) * segs
    for si in range(segs):
        sn = (si + 1) % segs
        faces.append((lr + si, lr + sn, top))
    m = bpy.data.meshes.new(name)
    m.from_pydata(verts, [], faces); m.update()
    m.polygons.foreach_set("use_smooth", [True] * len(m.polygons))
    return m


def _create_cone_mesh(name: str, length: float, base_radius: float, segs: int = 24, smooth: bool = True):
    hl = 0.5 * max(1e-4, float(length))
    br = max(1e-3, float(base_radius))
    verts = [(br * math.cos(2.0 * math.pi * s / segs), br * math.sin(2.0 * math.pi * s / segs), -hl) for s in range(segs)]
    bc, ap = segs, segs + 1
    verts.extend([(0.0, 0.0, -hl), (0.0, 0.0, hl)])
    faces = []
    for s in range(segs):
        sn = (s + 1) % segs
        faces.append((s, sn, ap)); faces.append((sn, s, bc))
    m = bpy.data.meshes.new(name)
    m.from_pydata(verts, [], faces); m.update()
    m.polygons.foreach_set("use_smooth", [bool(smooth)] * len(m.polygons))
    return m


def _create_cyl_mesh(name: str, length: float, radius: float, segs: int = 20):
    hl, r = 0.5 * max(1e-4, float(length)), max(1e-3, float(radius))
    verts = [(r * math.cos(2.0 * math.pi * s / segs), r * math.sin(2.0 * math.pi * s / segs), z) for z in (-hl, hl) for s in range(segs)]
    faces = [(s, (s + 1) % segs, segs + (s + 1) % segs, segs + s) for s in range(segs)]
    faces.extend([tuple(range(segs - 1, -1, -1)), tuple(range(segs, 2 * segs))])
    m = bpy.data.meshes.new(name)
    m.from_pydata(verts, [], faces); m.update()
    m.polygons.foreach_set("use_smooth", [True] * len(m.polygons))
    return m


def _quat_z_to(v: np.ndarray) -> Quaternion:
    vec = Vector((float(v[0]), float(v[1]), float(v[2])))
    return Quaternion((1.0, 0.0, 0.0, 0.0)) if vec.length < 1e-8 else Vector((0.0, 0.0, 1.0)).rotation_difference(vec.normalized())


def _build_robots(payload: dict, proj_root: Path) -> None:
    num_robots = int(payload["num_robots"])
    num_frames = int(payload["num_frames"])
    meta_robots = json.loads(str(payload["robots_meta_json"].item()))
    mat_iron = _make_mat("Mat_Iron", (0.14, 0.16, 0.19, 1.0), 0.82, 0.38)
    mat_ped = _make_mat("Mat_Ped", (0.26, 0.29, 0.34, 1.0), 0.72, 0.42)
    mat_chr = _make_mat("Mat_Chrome", (0.78, 0.81, 0.85, 1.0), 0.92, 0.22)
    mat_glow = _make_mat("Mat_TCP", (1.0, 0.92, 0.25, 1.0), 0.1, 0.2, emission=2.5)
    used_cols = []

    for r_i in range(num_robots):
        rs = meta_robots[r_i]
        mkey = str(rs.get("asset_model_key", ""))
        cad_rel = str(rs.get("cad_mesh_dir", ""))
        r_coll = bpy.data.collections.new(f"Robot_{r_i}_{mkey or 'Param'}")
        bpy.context.scene.collection.children.link(r_coll)

        rgba = None
        pc = rs.get("paint_rgba")
        if pc and len(pc) == 4:
            cand = tuple(float(v) for v in pc)
            if all(sum((cand[k] - prev[k]) ** 2 for k in range(3)) > 0.12 for prev in used_cols):
                rgba = cand
        if rgba is None:
            rgba = next((p for p in ROBOT_COLORS_RGBA if all(sum((p[k] - prev[k]) ** 2 for k in range(3)) > 0.12 for prev in used_cols)), ROBOT_COLORS_RGBA[r_i % 6])
        used_cols.append(rgba)
        mat_p = _make_mat(f"Mat_R{r_i}", rgba, 0.32, 0.28)
        mat_a = _make_mat(f"Mat_R{r_i}_D", (max(0.08, rgba[0] * 0.35), max(0.08, rgba[1] * 0.35), max(0.08, rgba[2] * 0.35), 1.0), 0.62, 0.34)

        bp = np.asarray(rs["base_position"], dtype=np.float64)
        if str(rs.get("mount_type", "floor")) == "floor" and bp[2] > 0.04:
            pw = max(0.38, min(0.56, float(rs.get("base_radius", 0.18)) * 2.15))
            for tag, sx, sy, sz, zc, mt in [
                ("Bot", pw * 1.28, pw * 1.28, 0.045, 0.0225, mat_iron),
                ("Col", pw, pw, max(0.06, bp[2] - 0.085), 0.045 + 0.5 * max(0.06, bp[2] - 0.085), mat_ped),
                ("Top", pw * 1.18, pw * 1.18, 0.04, bp[2] - 0.02, mat_iron),
            ]:
                bpy.ops.mesh.primitive_cube_add(size=1.0)
                o = bpy.context.active_object
                o.name = f"R{r_i}_Ped_{tag}"
                o.scale = (sx, sy, sz); o.location = (float(bp[0]), float(bp[1]), float(zc))
                o.data.materials.append(mt)
                bpy.context.scene.collection.objects.unlink(o); r_coll.objects.link(o)

        cap_p0, cap_p1, cap_r, cap_jids = payload[f"r{r_i}_cap_p0"], payload[f"r{r_i}_cap_p1"], payload[f"r{r_i}_cap_r"], payload[f"r{r_i}_cap_jids"]
        cap_gt, cap_q = payload[f"r{r_i}_cap_gtypes"], payload[f"r{r_i}_cap_quat_wxyz"]
        tcp_pos, tip_ap = payload[f"r{r_i}_tcp_pos"], payload[f"r{r_i}_tip_apex_pos"]
        cad_dir = (proj_root / cad_rel) if (cad_rel and str(proj_root)) else Path("")
        used_cad = False
        if mkey and cad_dir.exists() and f"r{r_i}_link_pos" in payload:
            lp, lq = payload[f"r{r_i}_link_pos"], payload[f"r{r_i}_link_quat_wxyz"]
            loaded = 0
            for lk in range(7):
                mc = _load_obj_raw(cad_dir / f"link_{lk}.obj", f"R{r_i}_L{lk}")
                if mc is None:
                    continue
                loaded += 1
                ob = bpy.data.objects.new(f"R{r_i}_{mkey}_L{lk}", mc)
                r_coll.objects.link(ob)
                ob.data.materials.append(mat_iron if lk == 0 else (mat_p if lk in (1, 2, 3, 4) else mat_a))
                ob.rotation_mode = "QUATERNION"
                fks = [0] if lk == 0 else list(range(num_frames))
                for fi in fks:
                    ob.location = Vector((float(lp[fi, lk, 0]), float(lp[fi, lk, 1]), float(lp[fi, lk, 2])))
                    ob.rotation_quaternion = Quaternion((float(lq[fi, lk, 0]), float(lq[fi, lk, 1]), float(lq[fi, lk, 2]), float(lq[fi, lk, 3])))
                    if len(fks) > 1:
                        ob.keyframe_insert("location", frame=fi + 1)
                        ob.keyframe_insert("rotation_quaternion", frame=fi + 1)
            used_cad = loaded >= 6

        for ci in range(len(cap_r)):
            jid = int(cap_jids[ci])
            if used_cad and jid != 7:
                continue
            if jid == 0 and float(rs.get("pedestal_height", 0.0)) > 0.12 and ci > 0:
                continue
            sl, rad, gt = float(np.linalg.norm(cap_p1[0, ci] - cap_p0[0, ci])), float(cap_r[ci]), str(cap_gt[ci])
            use_eq = False
            if jid == 0:
                mesh, mat = _create_cyl_mesh(f"R{r_i}_B{ci}", sl + 2 * rad, rad), mat_iron
            elif jid == 7 and gt in ("cone", "tri_pyramid"):
                mesh, mat = _create_cone_mesh(f"R{r_i}_Tip{ci}", sl, rad, 3 if gt == "tri_pyramid" else 24, gt == "cone"), mat_chr
                use_eq = True
            elif jid == 7:
                mesh, mat = _create_cap_mesh(f"R{r_i}_T{ci}", sl, rad), mat_chr if ci == len(cap_r) - 1 else mat_iron
            else:
                mesh, mat = _create_cap_mesh(f"R{r_i}_C{ci}", sl, rad), mat_p if jid in (1, 2, 3, 4) else mat_a
            ob = bpy.data.objects.new(f"R{r_i}_J{jid}_P{ci}", mesh)
            r_coll.objects.link(ob); ob.data.materials.append(mat); ob.rotation_mode = "QUATERNION"
            fks = [0] if jid == 0 else list(range(num_frames))
            for fi in fks:
                mid = 0.5 * (cap_p0[fi, ci] + cap_p1[fi, ci])
                ob.location = Vector((float(mid[0]), float(mid[1]), float(mid[2])))
                ob.rotation_quaternion = Quaternion(tuple(float(v) for v in cap_q[fi, ci])) if use_eq else _quat_z_to(cap_p1[fi, ci] - cap_p0[fi, ci])
                if len(fks) > 1:
                    ob.keyframe_insert("location", frame=fi + 1)
                    ob.keyframe_insert("rotation_quaternion", frame=fi + 1)

        bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=0.0048)
        to = bpy.context.active_object; to.name = f"R{r_i}_TCP"; to.data.materials.append(mat_glow)
        bpy.context.scene.collection.objects.unlink(to); r_coll.objects.link(to)
        for fi in range(num_frames):
            to.location = Vector((float(tcp_pos[fi, 0]), float(tcp_pos[fi, 1]), float(tcp_pos[fi, 2])))
            to.keyframe_insert("location", frame=fi + 1)
        el = float(np.linalg.norm(tcp_pos[0] - tip_ap[0]))
        if el >= 0.003:
            pm = _create_cyl_mesh(f"R{r_i}_Pin", el, 0.0018, 10)
            po = bpy.data.objects.new(f"R{r_i}_PinObj", pm)
            r_coll.objects.link(po); po.data.materials.append(mat_glow); po.rotation_mode = "QUATERNION"
            for fi in range(num_frames):
                mp_v = 0.5 * (tip_ap[fi] + tcp_pos[fi])
                po.location = Vector((float(mp_v[0]), float(mp_v[1]), float(mp_v[2])))
                po.rotation_quaternion = _quat_z_to(tcp_pos[fi] - tip_ap[fi])
                po.keyframe_insert("location", frame=fi + 1); po.keyframe_insert("rotation_quaternion", frame=fi + 1)


def _build_paths(payload: dict) -> None:
    mc = bpy.data.collections.new("Mandatory_Concave_Seams"); bpy.context.scene.collection.children.link(mc)
    pc = bpy.data.collections.new("Target_Paths"); bpy.context.scene.collection.children.link(pc)
    mat_ms = _make_mat("Mat_Mand_Std", (0.02, 0.96, 0.36, 1.0), 0.04, 0.14, emission=5.6)
    mat_ml = _make_mat("Mat_Mand_L4", (0.02, 0.96, 0.36, 1.0), 0.04, 0.10, emission=7.2)
    cd_ms = bpy.data.curves.new("Mand_Std", "CURVE"); cd_ms.dimensions = "3D"; cd_ms.bevel_depth = 0.0052; cd_ms.bevel_resolution = 2
    cd_ml = bpy.data.curves.new("Mand_L4", "CURVE"); cd_ml.dimensions = "3D"; cd_ml.bevel_depth = 0.0068; cd_ml.bevel_resolution = 2
    mats, cds = {}, {}
    for zn, rgba in ZONE_COLORS_RGBA.items():
        mats[zn] = _make_mat(f"Mat_{zn}", rgba, 0.05, 0.18, emission=4.2)
        mats[f"{zn}_L4"] = _make_mat(f"Mat_{zn}_L4", rgba, 0.05, 0.12, emission=6.0)
        for is_l4, rad in ((False, 0.0040), (True, 0.0062)):
            cd = bpy.data.curves.new(f"P_{zn}_{is_l4}", "CURVE"); cd.dimensions = "3D"; cd.bevel_depth = rad; cd.bevel_resolution = 2
            cds[(zn, is_l4)] = cd
    for pm in json.loads(str(payload["paths_meta_json"].item())):
        pid = int(pm["path_id"])
        zn = str(pm.get("surface_zone", "interior_side_wall"))
        if zn not in ZONE_COLORS_RGBA:
            zn = "interior_side_wall"
        is_l4 = str(pm.get("length_tier", "")) == "L4_backbone" or float(pm.get("total_length_m", 0.0)) >= 0.95
        pts = payload[f"path_{pid}_pos"]
        if len(pts) < 2:
            continue
        tcd = (cd_ml if is_l4 else cd_ms) if bool(pm.get("is_mandatory_concave_seam", False)) else cds[(zn, is_l4)]
        sp = tcd.splines.new("POLY"); sp.points.add(len(pts) - 1)
        for k, pt in enumerate(pts):
            sp.points[k].co = (float(pt[0]), float(pt[1]), float(pt[2]), 1.0)
    if len(cd_ms.splines) > 0:
        o = bpy.data.objects.new("Mand_Std_Obj", cd_ms); mc.objects.link(o); o.data.materials.append(mat_ms)
    if len(cd_ml.splines) > 0:
        o = bpy.data.objects.new("Mand_L4_Obj", cd_ml); mc.objects.link(o); o.data.materials.append(mat_ml)
    for (zn, is_l4), cd in cds.items():
        if len(cd.splines) > 0:
            o = bpy.data.objects.new(f"Paths_{zn}_{'L4' if is_l4 else 'Std'}", cd)
            pc.objects.link(o); o.data.materials.append(mats[f"{zn}_L4" if is_l4 else zn])


def _make_cam(name: str, pos, tgt, lens: float = 36.0):
    cd = bpy.data.cameras.new(name); cd.lens = lens; cd.clip_start = 0.05; cd.clip_end = 120.0
    co = bpy.data.objects.new(name, cd); bpy.context.collection.objects.link(co)
    co.location = Vector(tuple(float(v) for v in pos))
    co.rotation_mode = "QUATERNION"
    co.rotation_quaternion = (Vector(tuple(float(v) for v in tgt)) - co.location).to_track_quat("-Z", "Y")
    return co


def main() -> None:
    args = _parse_args()
    payload = dict(np.load(args.payload, allow_pickle=False))
    proj_root = Path(args.proj_root) if args.proj_root else Path(__file__).resolve().parents[3]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _configure_cycles(args.samples, args.res_x, args.res_y)
    scene = bpy.context.scene
    scene.render.fps = 30; scene.frame_start = 1; scene.frame_end = int(payload["num_frames"])
    hero_f = int(payload["hero_frame"]) + 1
    cu_f = int(payload["closeup_frame"]) + 1

    verts, faces = payload["wp_verts"], payload["wp_faces"]
    fam = str(payload["topology_family"].item())
    is_sm = bool(int(payload["is_v5_smooth_sculpted"].item()))
    wp_min, wp_max = verts.min(axis=0), verts.max(axis=0)
    wp_c = 0.5 * (wp_min + wp_max)
    wp_r = 0.5 * float(np.linalg.norm(wp_max - wp_min))
    sc_min, sc_max = payload["scene_bbox_min"], payload["scene_bbox_max"]
    sc_c = 0.5 * (sc_min + sc_max)
    sc_span = float(np.linalg.norm(sc_max - sc_min))

    _setup_studio(wp_c, wp_r)
    mesh = bpy.data.meshes.new("Workpiece_Mesh")
    mesh.from_pydata(verts.tolist(), [], faces.tolist()); mesh.update()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    wp_obj = bpy.data.objects.new("Workpiece_Shell", mesh); bpy.context.collection.objects.link(wp_obj)
    if (not is_sm) and fam != "exotic_topology":
        mod = wp_obj.modifiers.new("EdgeSplit", "EDGE_SPLIT"); mod.split_angle = math.radians(32.0)
    col_wp = (0.68, 0.72, 0.78, 1.0) if fam == "automotive_biw" else ((0.56, 0.62, 0.69, 1.0) if fam == "industrial_csg" else (0.60, 0.57, 0.72, 1.0))
    mat_op = _make_mat("Mat_WP_Solid", col_wp, 0.46 if is_sm else 0.35, 0.31 if is_sm else 0.40, alpha=1.0)
    mat_xr = _make_mat("Mat_WP_XRay", (0.24, 0.44, 0.72, 1.0), 0.04, 0.36, alpha=0.14)
    wp_obj.data.materials.append(mat_op); wp_obj.data.materials.append(mat_xr)

    _build_robots(payload, proj_root)
    _build_paths(payload)

    dist = max(4.1, sc_span * 0.78)
    tm = (float(sc_c[0]), float(sc_c[1]), float(max(0.85, wp_c[2] * 0.98)))
    c1 = _make_cam("Cam_Iso1", (tm[0] + dist * 0.72, tm[1] - dist * 0.74, tm[2] + dist * 0.50), tm, 36.0)
    c2 = _make_cam("Cam_Iso2", (tm[0] - dist * 0.74, tm[1] + dist * 0.72, tm[2] + dist * 0.48), tm, 36.0)
    c3 = _make_cam("Cam_XRay", (tm[0] + dist * 0.52, tm[1] - dist * 0.62, tm[2] + dist * 0.66), wp_c, 38.0)
    c4 = _make_cam("Cam_CU", payload["closeup_cam"], payload["closeup_target"], 35.0)

    vdir = Path(args.views_dir); vdir.mkdir(parents=True, exist_ok=True)
    scene.frame_set(hero_f); wp_obj.data.materials[0] = mat_op
    scene.camera = c1; scene.render.filepath = str(vdir / "view1_iso_front.png"); bpy.ops.render.render(write_still=True)
    scene.camera = c2; scene.render.filepath = str(vdir / "view2_iso_rear.png"); bpy.ops.render.render(write_still=True)
    wp_obj.data.materials[0] = mat_xr
    scene.camera = c3; scene.render.filepath = str(vdir / "view3_xray_cavity.png"); bpy.ops.render.render(write_still=True)
    scene.frame_set(cu_f); wp_obj.data.materials[0] = mat_op
    scene.camera = c4; scene.render.filepath = str(vdir / "view4_portal_closeup.png"); bpy.ops.render.render(write_still=True)

    scene.camera = c1; scene.frame_set(hero_f)
    bp = Path(args.blend_out); bp.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(bp), compress=True)


if __name__ == "__main__":
    main()
