#!/usr/bin/env python3
"""
MP3D-Synth v2 Blender 5.2.6 LTS 实体 3D 场景与 Cycles GPU 多视角渲染导出脚本。

功能：
1. 使用项目专属 Conda 环境中的 Pinocchio 精确计算全部机械臂连杆与关节轴线的 30 fps 世界变换；
2. 自动识别最多机械臂正深入孔洞加工的“高光工作帧（hero_frame）”与最佳近距钻洞特写机位；
3. 调用服务器本地 Blender 5.2.6 LTS（隔离 HOME/TMPDIR 至项目 .cache/ 内）构建实体场景，
   保存自包含 `.blend` 工程文件并利用 RTX A6000 Cycles GPU 渲染 4 视角高清图；
4. 自动拼接为带中文信息头栏与图例说明的 2×2 高分辨率审图大图（PNG）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pinocchio as pin
from PIL import Image, ImageDraw, ImageFont

from mp3d_dataset.pipeline.loader import load_scene_from_dir


def _find_blender_bin(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    # 优先使用服务器项目目录内置便携版 Blender 5.2.6 LTS
    proj_root = Path(__file__).resolve().parents[1]
    local_bin = proj_root / ".tools" / "blender-5.2.6" / "blender"
    if local_bin.exists():
        return local_bin
    sys_bin = shutil.which("blender")
    if sys_bin:
        return Path(sys_bin)
    raise FileNotFoundError("未找到 Blender 可执行文件，请通过 --blender_bin 指定路径。")


def _select_hero_frame_and_closeup(
    scene,
    kins,
    frame_indices: np.ndarray,
) -> Tuple[int, int, np.ndarray, np.ndarray]:
    """
    分别自动挑选：
    1. hero_sub_idx（全景高光帧）：最多机械臂同时处于活跃加工（尤其深腔作业）的帧；
    2. closeup_sub_idx（近距穿洞特写帧）：存在粗壮机械臂前臂真正深入某紧致孔洞中央加工的帧，
       并智能计算侧向避开大臂遮挡的绝佳近距特写相机位姿！
    返回: (hero_sub_idx, closeup_sub_idx, closeup_target, closeup_cam)
    """
    assignments = scene.witness_assignments or []
    path_by_id = {p.meta.path_id: p for p in scene.paths}
    portal_by_id = {p.portal_id: p for p in scene.portals}

    best_hero_idx = len(frame_indices) // 2
    best_hero_score = -1.0

    best_cu_idx = best_hero_idx
    best_cu_score = -1.0
    best_cu_info = None  # (portal_spec, tcp_pos, base_pos)

    for sub_i, orig_f in enumerate(frame_indices):
        hero_score = 0.0
        for a in assignments:
            if a.start_frame_idx <= orig_f <= a.end_frame_idx:
                p = path_by_id.get(a.path_id)
                if p is not None and p.meta.is_interior:
                    hero_score += (5.0 if a.is_cross_body else 3.2)
                    use_pid = a.entry_portal_id if a.entry_portal_id >= 0 else p.meta.portal_id
                    portal = portal_by_id.get(use_pid)
                    if portal is not None:
                        q_f = scene.witness_joint_trajs[a.robot_id, orig_f]
                        tcp_p, _ = kins[a.robot_id].fk_tcp(q_f)
                        p_c = np.asarray(portal.center, dtype=np.float64)
                        p_n = np.asarray(portal.entry_normal, dtype=np.float64)
                        depth_in = float(np.dot(p_c - tcp_p, p_n))
                        # 最优先抓拍对侧跨窗深角（is_cross_body=True）穿洞精彩瞬间！
                        cu_score = (
                            (6.0 if a.is_cross_body else 1.5)
                            + (2.0 if abs(p_n[2]) < 0.5 else 0.6)
                            + max(0.0, min(1.0, depth_in)) * 2.5
                        )
                        if cu_score > best_cu_score:
                            best_cu_score = cu_score
                            best_cu_idx = sub_i
                            best_cu_info = (portal, tcp_p, np.asarray(scene.robots[a.robot_id].base_position, dtype=np.float64))
                else:
                    hero_score += 1.0
        if hero_score > best_hero_score:
            best_hero_score = hero_score
            best_hero_idx = sub_i

    wp_center = 0.5 * (scene.visual_mesh.bounds[0] + scene.visual_mesh.bounds[1])
    if best_cu_info is not None:
        portal, tcp_p, base_p = best_cu_info
        p_c = np.asarray(portal.center, dtype=np.float64)
        p_n = np.asarray(portal.entry_normal, dtype=np.float64)
        p_u = np.asarray(portal.tangent_u, dtype=np.float64)
        p_v = np.asarray(portal.tangent_v, dtype=np.float64)
        target = 0.58 * p_c + 0.42 * tcp_p
        # 智能选择位于机械臂底座相反侧切向且略高远的偏角机位，绝不让底座/大臂挡住穿洞特写画面！
        side_u = -1.0 if float(np.dot(base_p - p_c, p_u)) >= 0.0 else 1.0
        cam_pos = p_c + p_n * 2.05 + (side_u * 1.15) * p_u + 0.72 * p_v
        cam_pos[2] = max(0.55, float(cam_pos[2]))
        return best_hero_idx, best_cu_idx, target, cam_pos

    if scene.portals:
        portal = scene.portals[0]
        p_c = np.asarray(portal.center, dtype=np.float64)
        p_n = np.asarray(portal.entry_normal, dtype=np.float64)
        p_u = np.asarray(portal.tangent_u, dtype=np.float64)
        cam_pos = p_c + p_n * 1.55 + p_u * 0.55 + np.array([0.0, 0.0, 0.35])
        return best_hero_idx, best_hero_idx, p_c, cam_pos

    return best_hero_idx, best_hero_idx, wp_center, wp_center + np.array([1.6, -1.6, 0.9])


def _build_payload(scene_dir: Path, payload_path: Path, max_frames: int = 100) -> Dict[str, Any]:
    """在 Conda 环境内提取 Pinocchio 精确运动学世界坐标并打包为轻量 .npz 供 Blender 使用。"""
    scene = load_scene_from_dir(scene_dir, include_witness=True)
    kins = scene.build_kinematics()
    N, T, _ = scene.witness_joint_trajs.shape

    n_sub = min(max_frames, T)
    frame_indices = np.unique(np.linspace(0, T - 1, n_sub, dtype=int))
    F = len(frame_indices)

    hero_sub_idx, closeup_sub_idx, cu_target, cu_cam = _select_hero_frame_and_closeup(scene, kins, frame_indices)

    is_v5_smooth = (
        str(getattr(scene.metadata, "workpiece_source", "procedural")) == "procedural"
        and str(getattr(scene.metadata, "schema_version", "4.2")) >= "5.0"
    )
    # 挑选最佳左侧（-Y）门窗/圆孔中心用于 v5 包边卷唇+收尾内凹微距特写机位
    wp_min_v = scene.visual_mesh.bounds[0]
    wp_max_v = scene.visual_mesh.bounds[1]
    wp_cen_v = 0.5 * (wp_min_v + wp_max_v)
    left_side_p = [p for p in scene.portals if float(p.entry_normal[1]) < -0.5]
    if left_side_p:
        p_h = left_side_p[0]
        hem_tgt = np.asarray(p_h.center, dtype=np.float64) + 0.42 * p_h.width * np.asarray(p_h.tangent_u, dtype=np.float64)
        hem_cam = hem_tgt + np.array([0.82, -1.22, 0.36], dtype=np.float64)
    else:
        hem_tgt = np.array([wp_cen_v[0] + 0.15, wp_min_v[1] + 0.10, wp_cen_v[2] + 0.05], dtype=np.float64)
        hem_cam = hem_tgt + np.array([0.85, -1.25, 0.40], dtype=np.float64)

    # 奇异体专用第 3 视角：直视主洞口内部的高频锐折肋与内腔 V 型折槽
    extra_cav_cams: Dict[str, Any] = {}
    if scene.metadata.topology_family == "exotic_topology" and scene.portals:
        p_big = max(scene.portals, key=lambda pp: pp.width * pp.height)
        pc_b = np.asarray(p_big.center, dtype=np.float64)
        pn_b = np.asarray(p_big.entry_normal, dtype=np.float64)
        extra_cav_cams["detail_cav_target"] = pc_b - 0.55 * pn_b
        extra_cav_cams["detail_cav_cam"] = pc_b + 0.92 * pn_b + np.array([0.08, 0.0, 0.10], dtype=np.float64)

    arrays: Dict[str, Any] = {
        "num_robots": np.array(N, dtype=np.int32),
        "num_frames": np.array(F, dtype=np.int32),
        "hero_frame": np.array(hero_sub_idx, dtype=np.int32),
        "closeup_frame": np.array(closeup_sub_idx, dtype=np.int32),
        "topology_family": np.array(scene.metadata.topology_family),
        "is_v5_smooth_sculpted": np.array(1 if is_v5_smooth else 0, dtype=np.int32),
        "wp_verts": np.asarray(scene.visual_mesh.vertices, dtype=np.float32),
        "wp_faces": np.asarray(scene.visual_mesh.faces, dtype=np.int32),
        "closeup_target": np.asarray(cu_target, dtype=np.float64),
        "closeup_cam": np.asarray(cu_cam, dtype=np.float64),
        "detail_hem_target": hem_tgt,
        "detail_hem_cam": hem_cam,
        **extra_cav_cams,
        "robots_meta_json": np.array(json.dumps([asdict(r) for r in scene.robots], ensure_ascii=False)),
        "paths_meta_json": np.array(json.dumps([asdict(p.meta) for p in scene.paths], ensure_ascii=False)),
    }

    bbox_min = scene.visual_mesh.bounds[0].copy()
    bbox_max = scene.visual_mesh.bounds[1].copy()

    for r_idx, kin in enumerate(kins):
        n_caps = len(kin.capsules_local)
        cap_p0 = np.zeros((F, n_caps, 3), dtype=np.float32)
        cap_p1 = np.zeros((F, n_caps, 3), dtype=np.float32)
        cap_r = np.array([float(c.radius) for c in kin.capsules_local], dtype=np.float32)
        cap_jids = np.array([int(c.parent_joint_idx) for c in kin.capsules_local], dtype=np.int32)
        cap_gtypes = np.array([str(getattr(c, "geom_type", "capsule")) for c in kin.capsules_local])
        cap_quat_wxyz = np.zeros((F, n_caps, 4), dtype=np.float32)
        j_pos = np.zeros((F, 6, 3), dtype=np.float32)
        j_axis = np.zeros((F, 6, 3), dtype=np.float32)
        tcp_pos = np.zeros((F, 3), dtype=np.float32)
        tip_apex_pos = np.zeros((F, 3), dtype=np.float32)
        # v4 新增：导出 7 个连杆（base_link, link_1..link_6）的精确 Pinocchio 世界位姿供真实 Isaac CAD 网格渲染！
        link_pos = np.zeros((F, 7, 3), dtype=np.float32)
        link_quat_wxyz = np.zeros((F, 7, 4), dtype=np.float32)

        link_fids = [kin.model.getFrameId("base_link")] + [kin.model.getFrameId(f"link_{k + 1}") for k in range(6)]
        joint_fids = link_fids[1:]
        joint_local_axes = [np.asarray(ax, dtype=np.float64) for ax in kin.spec.joint_axes]

        from scipy.spatial.transform import Rotation as _Rot

        for fi, orig_f in enumerate(frame_indices):
            q = scene.witness_joint_trajs[r_idx, orig_f]
            pin.forwardKinematics(kin.model, kin.data, q)
            pin.updateFramePlacements(kin.model, kin.data)
            for ci, fid in enumerate(kin.capsule_frame_ids):
                M = kin.data.oMf[fid]
                p0_w = M.rotation @ kin._cap_p0[ci] + M.translation
                p1_w = M.rotation @ kin._cap_p1[ci] + M.translation
                cap_p0[fi, ci] = p0_w
                cap_p1[fi, ci] = p1_w
                if kin._cap_local_R[ci] is not None:
                    Rw = M.rotation @ kin._cap_local_R[ci]
                    qw_xyzw = _Rot.from_matrix(Rw).as_quat()
                    cap_quat_wxyz[fi, ci] = [qw_xyzw[3], qw_xyzw[0], qw_xyzw[1], qw_xyzw[2]]
                    if int(cap_jids[ci]) == 7:
                        tip_apex_pos[fi] = p1_w
                else:
                    cap_quat_wxyz[fi, ci] = [1.0, 0.0, 0.0, 0.0]
            for lk, lfid in enumerate(link_fids):
                Ml = kin.data.oMf[lfid]
                link_pos[fi, lk] = Ml.translation
                qxyzw = _Rot.from_matrix(Ml.rotation).as_quat()
                link_quat_wxyz[fi, lk] = [qxyzw[3], qxyzw[0], qxyzw[1], qxyzw[2]]
            for ji in range(6):
                Mj = kin.data.oMf[joint_fids[ji]]
                j_pos[fi, ji] = Mj.translation
                j_axis[fi, ji] = Mj.rotation @ joint_local_axes[ji]
            tcp_pos[fi] = kin.data.oMf[kin.tcp_frame_id].translation
            if float(np.linalg.norm(tip_apex_pos[fi])) < 1e-6:
                tip_apex_pos[fi] = cap_p1[fi, n_caps - 1]

        bbox_min = np.minimum(bbox_min, cap_p0.reshape(-1, 3).min(axis=0) - 0.15)
        bbox_max = np.maximum(bbox_max, cap_p1.reshape(-1, 3).max(axis=0) + 0.15)
        arrays[f"r{r_idx}_cap_p0"] = cap_p0
        arrays[f"r{r_idx}_cap_p1"] = cap_p1
        arrays[f"r{r_idx}_cap_r"] = cap_r
        arrays[f"r{r_idx}_cap_jids"] = cap_jids
        arrays[f"r{r_idx}_cap_gtypes"] = cap_gtypes
        arrays[f"r{r_idx}_cap_quat_wxyz"] = cap_quat_wxyz
        arrays[f"r{r_idx}_joint_pos"] = j_pos
        arrays[f"r{r_idx}_joint_axis"] = j_axis
        arrays[f"r{r_idx}_tcp_pos"] = tcp_pos
        arrays[f"r{r_idx}_tip_apex_pos"] = tip_apex_pos
        arrays[f"r{r_idx}_link_pos"] = link_pos
        arrays[f"r{r_idx}_link_quat_wxyz"] = link_quat_wxyz

    for p in scene.paths:
        arrays[f"path_{p.meta.path_id}_pos"] = np.asarray(p.positions, dtype=np.float32)

    arrays["scene_bbox_min"] = np.asarray(bbox_min, dtype=np.float64)
    arrays["scene_bbox_max"] = np.asarray(bbox_max, dtype=np.float64)

    payload_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(payload_path, **arrays)
    return asdict(scene.metadata)


def _load_font(size: int) -> ImageFont.ImageFont:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(cand).exists():
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()


def _compose_4view_sheet(views_dir: Path, out_png: Path, meta: Dict[str, Any]) -> None:
    """将 4 张 Blender Cycles 视角渲染图拼接为带清晰工程指标标题栏的 2×2 大图。"""
    files = [
        ("1. Isometric Overview (Solid Steel)", views_dir / "view1_iso_front.png"),
        ("2. Opposite Rear-Side Overview", views_dir / "view2_iso_rear.png"),
        ("3. X-Ray Translucent Cavity View", views_dir / "view3_xray_cavity.png"),
        ("4. Close-Up Portal Threading View", views_dir / "view4_portal_closeup.png"),
    ]
    imgs = [Image.open(p).convert("RGB") for _, p in files]
    w, h = imgs[0].size
    header_h = 92
    gap = 10
    canvas = Image.new("RGB", (w * 2 + gap * 3, h * 2 + header_h + gap * 3), (244, 246, 249))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(17)
    f_sub = _load_font(13)
    f_badge = _load_font(16)

    ext = meta.get("workpiece_extents_m", [0.0, 0.0, 0.0])
    ver = meta.get("verification") or {}
    min_cl_mm = float(ver.get("min_workpiece_clearance_m", 0.0)) * 1000.0
    j123_deg = float(np.rad2deg(meta.get("avg_j123_work_range_rad", ver.get("avg_j123_work_range_rad", 0.0))))
    conflicts = int(meta.get("inter_robot_conflict_frames", ver.get("inter_robot_collisions", 0)))
    surf_mm = float(meta.get("avg_path_surface_dist_mm", ver.get("avg_path_surface_dist_mm", 0.0)))
    n_real = int(meta.get("real_cad_robot_count", meta.get("num_real_cad_robots", 0)))
    zc = meta.get("zone_path_counts") or {}
    min_gap_cm = float(meta.get("min_portal_wall_gap_m", 0.0)) * 100.0
    int_pct = 100.0 * meta.get("num_interior_paths", 0) / max(1, meta.get("num_paths", 1))

    tot_len = float(meta.get("total_path_length_m", 0.0))
    n_l4 = int(meta.get("num_long_backbone_paths", 0))
    n_l4_int = int(meta.get("num_interior_long_backbone_paths", 0))
    l4_int_pct = float(meta.get("interior_l4_ratio", ver.get("interior_l4_ratio", 0.0))) * 100.0
    l3_int_pct = float(meta.get("interior_l3_ratio", ver.get("interior_l3_ratio", 0.0))) * 100.0
    l4_pct = float(meta.get("long_backbone_length_ratio", 0.0)) * 100.0
    ns_pct = float(meta.get("non_straight_length_ratio", 0.0)) * 100.0
    cr_pct = float(meta.get("crease_seam_ratio", 0.0)) * 100.0
    n_ho = int(meta.get("num_handoff_paths", 0))

    sch_v = str(meta.get("schema_version", "5.1"))
    d_rms = float(meta.get("detail_displacement_rms_mm", 0.0))
    n_mfg = int(meta.get("num_mfg_features", 0))
    n_faces = int(meta.get("workpiece_num_faces", 0))
    ext_sh_pct = float(meta.get("exterior_sharp_edge_ratio", meta.get("sharp_edge_ratio", 0.0))) * 100.0
    int_sh_pct = float(meta.get("interior_sharp_edge_ratio", 0.0)) * 100.0
    n_mand = int(meta.get("num_mandatory_concave_paths", 0))

    line1 = (
        f"MP3D-Synth v{sch_v} | {meta['scene_id']} [{meta['topology_family']} / {meta['topology_subtype']}]  "
        f"Size: {ext[0]:.2f}x{ext[1]:.2f}x{ext[2]:.2f}m | Faces:{n_faces//1000}k | "
        f"Robots:{meta['num_robots']}(CAD:{n_real}) | Len:{tot_len:.1f}m | MandConcave:{n_mand}"
    )
    line2 = (
        f"Paths:{meta['num_paths']} (Int:{int_pct:.0f}% L4:{n_l4}[Int:{l4_int_pct:.0f}%] L3Int:{l3_int_pct:.0f}% Crease:{cr_pct:.0f}% NonStr:{ns_pct:.0f}% HO:{n_ho}) | "
        f"Surf:{surf_mm:.1f}mm Clr:{min_cl_mm:.1f}mm | RMS:{d_rms:.1f}mm ExtShp:{ext_sh_pct:.1f}% IntShp:{int_sh_pct:.1f}%"
    )
    draw.text((16, 15), line1, fill=(22, 28, 38), font=f_title)
    draw.text((16, 52), line2, fill=(52, 62, 78), font=f_sub)

    positions = [
        (gap, header_h + gap),
        (w + gap * 2, header_h + gap),
        (gap, header_h + h + gap * 2),
        (w + gap * 2, header_h + h + gap * 2),
    ]
    for (label, _), im, (px, py) in zip(files, imgs, positions):
        canvas.paste(im, (px, py))
        # 半透明感深色标签角标
        draw.rectangle([px + 10, py + 10, px + 390, py + 42], fill=(20, 26, 36))
        draw.text((px + 20, py + 16), label, fill=(242, 246, 252), font=f_badge)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, optimize=True)


def _compose_detail_closeup_sheet(views_dir: Path, out_png: Path, meta: Dict[str, Any]) -> None:
    """将 4 张纯工件无遮挡金属掠射光微细节特写渲染图拼接为 2×2 工艺审计大图。"""
    files = [
        ("1. Bare Workpiece 3/4 Silhouette (No Occlusion)", views_dir / "detail1_bare_overview.png"),
        ("2. Hemming Bead & End-Recess Macro Close-Up", views_dir / "detail2_hemming_macro.png"),
        ("3. Interior Floorpan Seat-Rail / Channel Close-Up", views_dir / "detail3_floor_channel.png"),
        ("4. Raking-Light Swage, Boss & Micro-Undulation", views_dir / "detail4_flank_raking.png"),
    ]
    if not all(p.exists() for _, p in files):
        return
    imgs = [Image.open(p).convert("RGB") for _, p in files]
    w, h = imgs[0].size
    header_h = 84
    gap = 10
    canvas = Image.new("RGB", (w * 2 + gap * 3, h * 2 + header_h + gap * 3), (242, 245, 249))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(17)
    f_sub = _load_font(13)
    f_badge = _load_font(15)

    ext = meta.get("workpiece_extents_m", [0.0, 0.0, 0.0])
    sch_v = str(meta.get("schema_version", "5.1"))
    d_rms = float(meta.get("detail_displacement_rms_mm", 0.0))
    n_mfg = int(meta.get("num_mfg_features", 0))
    ext_sh = float(meta.get("exterior_sharp_edge_ratio", meta.get("sharp_edge_ratio", 0.0))) * 100.0
    int_sh = float(meta.get("interior_sharp_edge_ratio", 0.0)) * 100.0
    curv90 = float(meta.get("mean_curvature_p90", 0.0))
    n_faces = int(meta.get("workpiece_num_faces", 0))
    n_mand = int(meta.get("num_mandatory_concave_paths", 0))

    draw.text(
        (16, 14),
        f"MP3D-Synth v{sch_v} Micro-Detail & Sharp-Interior Audit | {meta['scene_id']} [{meta['topology_family']} / {meta['topology_subtype']}]",
        fill=(22, 28, 38),
        font=f_title,
    )
    draw.text(
        (16, 48),
        f"Size: {ext[0]:.2f}x{ext[1]:.2f}x{ext[2]:.2f}m | Faces: {n_faces:,} | Feats(F1-F8): {n_mfg} | MandConcave: {n_mand} | "
        f"RMS: {d_rms:.2f}mm | ExtSharp: {ext_sh:.2f}% | IntSharp: {int_sh:.2f}% | CurvP90: {curv90:.2f}/m",
        fill=(50, 60, 76),
        font=f_sub,
    )
    positions = [
        (gap, header_h + gap),
        (w + gap * 2, header_h + gap),
        (gap, header_h + h + gap * 2),
        (w + gap * 2, header_h + h + gap * 2),
    ]
    for (label, _), im, (px, py) in zip(files, imgs, positions):
        canvas.paste(im, (px, py))
        draw.rectangle([px + 10, py + 10, px + 465, py + 40], fill=(20, 26, 36))
        draw.text((px + 18, py + 15), label, fill=(242, 246, 252), font=f_badge)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, optimize=True)


def render_single_scene(
    scene_dir: Path,
    out_dir: Path,
    blender_bin: Path,
    samples: int = 48,
    res_x: int = 960,
    res_y: int = 640,
    max_frames: int = 96,
    detail_closeup: bool = False,
) -> Tuple[Path, Path]:
    """导出单个场景的 .blend 文件与 2×2 Cycles GPU 渲染合图。"""
    proj_root = Path(__file__).resolve().parents[1]
    cache_tmp = proj_root / ".cache" / "tmp" / f"blender_{scene_dir.name}"
    cache_home = proj_root / ".cache" / "home"
    cache_tmp.mkdir(parents=True, exist_ok=True)
    cache_home.mkdir(parents=True, exist_ok=True)

    payload_path = cache_tmp / "payload.npz"
    views_dir = cache_tmp / "views"
    meta = _build_payload(scene_dir, payload_path, max_frames=max_frames)

    tag = f"{meta['scene_id']}_{meta['topology_family']}_{meta['topology_subtype']}"
    blend_out = out_dir / f"{tag}.blend"
    png_out = out_dir / f"{tag}_cycles4view.png"

    blender_script = proj_root / "src" / "mp3d_dataset" / "viz" / "blender_scene.py"
    env = os.environ.copy()
    env["HOME"] = str(cache_home)
    env["TMPDIR"] = str(cache_tmp)
    env["XDG_CACHE_HOME"] = str(proj_root / ".cache" / "xdg_cache")
    env["XDG_CONFIG_HOME"] = str(proj_root / ".cache" / "xdg_config")

    want_detail = bool(detail_closeup) and (str(meta.get("workpiece_source", "procedural")) == "procedural")
    cmd = [
        str(blender_bin),
        "--background",
        "--factory-startup",
        "--python",
        str(blender_script),
        "--",
        "--payload",
        str(payload_path),
        "--blend_out",
        str(blend_out),
        "--views_dir",
        str(views_dir),
        "--proj_root",
        str(proj_root),
        "--samples",
        str(samples),
        "--res_x",
        str(res_x),
        "--res_y",
        str(res_y),
    ]
    if want_detail:
        cmd.append("--detail_closeup")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-2000:])
        print(res.stderr[-2000:])
        raise RuntimeError(f"Blender 渲染失败 ({scene_dir.name}), exit={res.returncode}")

    _compose_4view_sheet(views_dir, png_out, meta)
    if want_detail:
        detail_png = out_dir / f"{tag}_detail_closeup.png"
        _compose_detail_closeup_sheet(views_dir, detail_png, meta)
    shutil.rmtree(cache_tmp, ignore_errors=True)
    print(f"[ExportBlender] 完成: {blend_out.name} & {png_out.name}" + (" (+detail_closeup)" if want_detail else ""), flush=True)
    return blend_out, png_out


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 Blender 5.2.6 LTS 导出实体 .blend 场景与 Cycles 多视角审图")
    parser.add_argument("--dataset_dir", type=str, required=True, help="数据集根目录")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录（保存 .blend 与 .png）")
    parser.add_argument("--blender_bin", type=str, default=None, help="可选 Blender 可执行文件路径")
    parser.add_argument("--max_scenes", type=int, default=12, help="最多导出场景数（默认覆盖全部 12 种子类型）")
    parser.add_argument("--all_scenes", action="store_true", help="导出数据集内全部场景")
    parser.add_argument("--scene_ids", type=str, default="", help="可选逗号分隔的指定场景 ID 列表")
    parser.add_argument("--workers", type=int, default=1, help="并行渲染进程数")
    parser.add_argument("--samples", type=int, default=48, help="Cycles 采样数")
    parser.add_argument("--res_x", type=int, default=960, help="单视角宽度")
    parser.add_argument("--res_y", type=int, default=640, help="单视角高度")
    parser.add_argument("--detail_closeup", action="store_true", help="为全部程序化工件额外输出 2x2 无遮挡金属掠射光微细节特写大图")
    args = parser.parse_args()

    ds_dir = Path(args.dataset_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blender_bin = _find_blender_bin(args.blender_bin)

    with open(ds_dir / "dataset_index.json", "r", encoding="utf-8") as f:
        index = json.load(f)

    scenes = index["scenes"]
    if args.scene_ids.strip():
        want_ids = {x.strip() for x in args.scene_ids.split(",") if x.strip()}
        selected = [s for s in scenes if s["scene_id"] in want_ids]
    elif args.all_scenes:
        selected = scenes
    else:
        # 优先按不同 topology_subtype 各挑 1 个代表场景，展示完整多样性
        seen_subtypes: set = set()
        selected = []
        for s in scenes:
            st = s["topology_subtype"]
            if st not in seen_subtypes:
                selected.append(s)
                seen_subtypes.add(st)
                if len(selected) >= args.max_scenes:
                    break
        if len(selected) < min(args.max_scenes, len(scenes)):
            picked_ids = {s["scene_id"] for s in selected}
            for s in scenes:
                if s["scene_id"] not in picked_ids:
                    selected.append(s)
                    if len(selected) >= args.max_scenes:
                        break

    print(f"[ExportBlender] 共导出 {len(selected)} 个场景 -> {out_dir} (workers={args.workers}, Blender={blender_bin})", flush=True)
    if args.workers <= 1 or len(selected) <= 1:
        for s in selected:
            sdir = ds_dir / s["split"] / s["scene_id"]
            render_single_scene(
                sdir,
                out_dir,
                blender_bin,
                samples=args.samples,
                res_x=args.res_x,
                res_y=args.res_y,
                detail_closeup=args.detail_closeup,
            )
    else:
        from concurrent.futures import ThreadPoolExecutor

        def _job(s_item):
            sdir = ds_dir / s_item["split"] / s_item["scene_id"]
            return render_single_scene(
                sdir,
                out_dir,
                blender_bin,
                samples=args.samples,
                res_x=args.res_x,
                res_y=args.res_y,
                detail_closeup=args.detail_closeup,
            )

        with ThreadPoolExecutor(max_workers=int(args.workers)) as ex:
            list(ex.map(_job, selected))


if __name__ == "__main__":
    main()
