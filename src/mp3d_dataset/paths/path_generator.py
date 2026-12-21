"""
6-DoF 目标加工路径生成器（6-DoF Bidirectional Splittable Target Path Generator）。

生成三类按弧长均匀重采样、姿态采用平行移动标架（Parallel Transport Frame）与 SLERP
平滑构造的完整 6-DoF 位姿目标路径：
1. surface_seam: 沿虚拟引导面/棱边外侧工艺离缝（Standoff）分布的加工路径；
2. free_space_curve: 位于公共可达自由空间或空腔内的 3D B 样条路径；
3. long_handoff_seam: 跨度覆盖多台机械臂工作空间边界的长路径，用于显式构造换臂分段协同任务。
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from ..schema import ManipulatorSpec, TargetPath, TargetPathMeta
from .guide_manifolds import GuideWorkspace


def _resample_curve_by_arclength(
    raw_pts: np.ndarray,
    raw_normals: np.ndarray,
    step_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将三维折线与对应目标法向按弧长等间距平滑重采样。"""
    diffs = np.diff(raw_pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], seg_lens > 1e-6])
    pts = raw_pts[keep]
    norms = raw_normals[keep]
    if len(pts) < 2:
        raise ValueError("原始曲线退化为单点")

    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    total_len = float(arc[-1])
    n_samples = max(4, int(np.ceil(total_len / step_m)) + 1)
    s_new = np.linspace(0.0, total_len, n_samples)

    if len(pts) >= 4:
        cs_p = CubicSpline(arc, pts, axis=0, bc_type="not-a-knot")
        cs_n = CubicSpline(arc, norms, axis=0, bc_type="not-a-knot")
        p_new = cs_p(s_new)
        n_new = cs_n(s_new)
    else:
        p_new = np.column_stack([np.interp(s_new, arc, pts[:, d]) for d in range(3)])
        n_new = np.column_stack([np.interp(s_new, arc, norms[:, d]) for d in range(3)])

    # 重新精确计算重采样后曲线弧长，并单位化法向
    n_len = np.linalg.norm(n_new, axis=1, keepdims=True)
    n_new = n_new / np.maximum(n_len, 1e-8)
    arc_exact = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p_new, axis=0), axis=1))])
    return p_new, n_new, arc_exact


def _build_smooth_quaternions(
    positions: np.ndarray,
    tool_z_dirs: np.ndarray,
    roll_offset_rad: float = 0.0,
) -> np.ndarray:
    """
    基于路径切向与工具主轴方向（TCP +Z）构造无符号跳变的平滑 6-DoF 单位四元数序列。

    约定：TCP +Z 对齐 tool_z_dirs（表面路径时指向内法向，即指向待加工表面），
    TCP +X 尽量对齐路径切向在垂直于 +Z 平面上的投影，并通过相邻帧连续性消除四元数双重覆盖翻转。
    """
    L = len(positions)
    tangents = np.gradient(positions, axis=0)
    t_norm = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(t_norm, 1e-8)

    quats = np.zeros((L, 4), dtype=np.float64)
    prev_x: np.ndarray | None = None

    for i in range(L):
        z_ax = tool_z_dirs[i] / max(1e-8, float(np.linalg.norm(tool_z_dirs[i])))
        # 将切向投影到垂直于 z_ax 的平面，保证正交且平滑
        t_proj = tangents[i] - float(np.dot(tangents[i], z_ax)) * z_ax
        if float(np.linalg.norm(t_proj)) < 1e-4:
            ref = prev_x if prev_x is not None else np.array([1.0, 0.0, 0.0])
            t_proj = ref - float(np.dot(ref, z_ax)) * z_ax
            if float(np.linalg.norm(t_proj)) < 1e-4:
                ref = np.array([0.0, 1.0, 0.0])
                t_proj = ref - float(np.dot(ref, z_ax)) * z_ax
        x_ax = t_proj / float(np.linalg.norm(t_proj))
        if prev_x is not None and float(np.dot(x_ax, prev_x)) < 0.0:
            x_ax = -x_ax
        prev_x = x_ax
        y_ax = np.cross(z_ax, x_ax)
        y_ax /= max(1e-8, float(np.linalg.norm(y_ax)))
        x_ax = np.cross(y_ax, z_ax)

        R = np.column_stack([x_ax, y_ax, z_ax])
        if abs(roll_offset_rad) > 1e-6:
            R = R @ Rotation.from_euler("z", roll_offset_rad).as_matrix()
        q = Rotation.from_matrix(R).as_quat()
        if i > 0 and float(np.dot(q, quats[i - 1])) < 0.0:
            q = -q
        elif i == 0 and q[3] < 0.0:
            q = -q
        quats[i] = q

    return quats


def _sample_surface_seam_raw(
    guide: GuideWorkspace,
    rng: np.random.Generator,
    standoff_m: float,
    is_long_handoff: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """在虚拟引导壳体的某个侧壁/顶盖/底框/棱边外侧离缝处采样一条光滑加工曲线与内法向。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z

    if is_long_handoff:
        # 跨臂展长路径：横跨整个 X 或 Y 方向，或沿车顶/侧围/U 型门框跨越两台以上机械臂工作区
        pattern = str(rng.choice(["long_x_side", "long_y_arch", "long_roof_rail", "long_diagonal_shell"]))
        n_ctrl = 6
        u = np.linspace(0.0, 1.0, n_ctrl)
        if pattern == "long_x_side":
            side = float(rng.choice([-1.0, 1.0]))
            span = float(rng.uniform(0.75, 1.05))
            xs = np.linspace(-hx * span, hx * span, n_ctrl)
            ys = np.full(n_ctrl, side * (hy + standoff_m)) + rng.uniform(-0.06, 0.06, n_ctrl)
            z_base = cz + float(rng.uniform(-hz * 0.45, hz * 0.55))
            zs = z_base + float(rng.uniform(0.08, 0.22)) * np.sin(np.pi * u + rng.uniform(-0.4, 0.4))
            # 工具 +Z 指向工件内部（-side * Y 方向叠加小幅俯仰）
            normals = np.tile(np.array([0.0, -side, -0.25]), (n_ctrl, 1))
        elif pattern == "long_y_arch":
            # 横跨左右两侧的拱形路径（极佳的双侧换臂分段场景！）
            x_base = float(rng.uniform(-hx * 0.65, hx * 0.65))
            xs = x_base + float(rng.uniform(-0.14, 0.14)) * np.sin(np.pi * u)
            ys = np.linspace(-(hy + standoff_m), hy + standoff_m, n_ctrl)
            zs = cz + hz * 0.45 + (hz * 0.55 + standoff_m) * np.sin(np.pi * u)
            normals = np.column_stack([
                np.zeros(n_ctrl),
                -0.65 * np.cos(np.pi * u),
                -0.85 * np.sin(np.pi * u) - 0.15,
            ])
        elif pattern == "long_roof_rail":
            side = float(rng.choice([-1.0, 1.0]))
            xs = np.linspace(-hx * 0.88, hx * 0.88, n_ctrl)
            ys = side * (hy * rng.uniform(0.55, 0.88)) + 0.08 * np.sin(2.0 * np.pi * u)
            zs = cz + hz + standoff_m + 0.06 * np.sin(np.pi * u)
            normals = np.tile(np.array([0.0, -0.35 * side, -0.94]), (n_ctrl, 1))
        else:
            # 沿引导壳体斜对角缠绕跨越
            angle0 = float(rng.uniform(0.0, 2.0 * np.pi))
            angles = np.linspace(angle0, angle0 + float(rng.uniform(1.5, 2.3)), n_ctrl)
            xs = (hx + standoff_m) * 0.92 * np.cos(angles)
            ys = (hy + standoff_m) * 0.92 * np.sin(angles)
            zs = cz + np.linspace(-hz * 0.55, hz * 0.65, n_ctrl)
            normals = np.column_stack([-np.cos(angles), -np.sin(angles), np.full(n_ctrl, -0.20)])
    else:
        # 常规表面离缝路径（分布在顶面、左右侧壁、前后端面或内部腔壁边缘）
        face = str(rng.choice(["side_pos_y", "side_neg_y", "top", "front_back", "inner_cavity"]))
        n_ctrl = 4
        seg_len = float(rng.uniform(0.18, 0.58))
        u = np.linspace(-0.5, 0.5, n_ctrl)

        if face in ("side_pos_y", "side_neg_y"):
            side = 1.0 if face == "side_pos_y" else -1.0
            cx = float(rng.uniform(-hx * 0.78, hx * 0.78))
            cz_p = cz + float(rng.uniform(-hz * 0.60, hz * 0.68))
            theta = float(rng.uniform(0.0, np.pi))
            xs = cx + seg_len * u * np.cos(theta)
            zs = cz_p + seg_len * u * np.sin(theta) + float(rng.uniform(-0.05, 0.05)) * (1.0 - 4.0 * u * u)
            ys = np.full(n_ctrl, side * (hy + standoff_m)) + rng.uniform(-0.03, 0.03, n_ctrl)
            tilt_z = float(rng.uniform(-0.45, 0.20))
            normals = np.tile(np.array([float(rng.uniform(-0.2, 0.2)), -side, tilt_z]), (n_ctrl, 1))
        elif face == "top":
            cx = float(rng.uniform(-hx * 0.75, hx * 0.75))
            cy = float(rng.uniform(-hy * 0.75, hy * 0.75))
            theta = float(rng.uniform(0.0, np.pi))
            xs = cx + seg_len * u * np.cos(theta)
            ys = cy + seg_len * u * np.sin(theta)
            zs = np.full(n_ctrl, cz + hz + standoff_m) + float(rng.uniform(-0.04, 0.06)) * np.cos(np.pi * u)
            normals = np.tile(
                np.array([float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.25, 0.25)), -1.0]),
                (n_ctrl, 1),
            )
        elif face == "front_back":
            end_sign = float(rng.choice([-1.0, 1.0]))
            cy = float(rng.uniform(-hy * 0.72, hy * 0.72))
            cz_p = cz + float(rng.uniform(-hz * 0.50, hz * 0.62))
            theta = float(rng.uniform(0.0, np.pi))
            ys = cy + seg_len * u * np.cos(theta)
            zs = cz_p + seg_len * u * np.sin(theta)
            xs = np.full(n_ctrl, end_sign * (hx + standoff_m)) + rng.uniform(-0.03, 0.03, n_ctrl)
            normals = np.tile(np.array([-end_sign, float(rng.uniform(-0.25, 0.25)), -0.25]), (n_ctrl, 1))
        else:
            # inner_cavity: 伸入引导壳内部腔室的路径（模拟白车身车厢内部/空腔作业）
            cx = float(rng.uniform(-hx * 0.55, hx * 0.55))
            cy = float(rng.uniform(-hy * 0.50, hy * 0.50))
            cz_p = cz + float(rng.uniform(-hz * 0.35, hz * 0.45))
            d = rng.normal(size=3)
            d /= max(1e-6, float(np.linalg.norm(d)))
            xs = cx + seg_len * u * d[0]
            ys = cy + seg_len * u * d[1]
            zs = cz_p + seg_len * u * d[2]
            # 指向内部地板或侧壁方向
            n_dir = np.array([float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.5, 0.5)), -0.85])
            normals = np.tile(n_dir, (n_ctrl, 1))

    pts = np.column_stack([xs, ys, zs])
    # 保证路径不低于地面安全高度 0.20m
    pts[:, 2] = np.maximum(pts[:, 2], 0.20)
    return pts, normals


def _sample_free_space_curve_raw(
    guide: GuideWorkspace,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """在工件周围与空腔内的 3D 自由空间生成一条光滑 B 样条曲线及平滑变化姿态方向。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    n_ctrl = 4
    seg_len = float(rng.uniform(0.22, 0.65))

    p_center = np.array(
        [
            float(rng.uniform(-hx * 0.95, hx * 0.95)),
            float(rng.uniform(-hy * 0.95, hy * 0.95)),
            float(max(0.26, cz + rng.uniform(-hz * 0.55, hz * 0.95))),
        ],
        dtype=np.float64,
    )
    axis1 = rng.normal(size=3)
    axis1 /= max(1e-6, float(np.linalg.norm(axis1)))
    axis2 = rng.normal(size=3)
    axis2 -= float(np.dot(axis2, axis1)) * axis1
    axis2 /= max(1e-6, float(np.linalg.norm(axis2)))

    u = np.linspace(-0.5, 0.5, n_ctrl)
    bend = float(rng.uniform(0.05, 0.18))
    pts = (
        p_center[None, :]
        + (seg_len * u)[:, None] * axis1[None, :]
        + (bend * np.cos(np.pi * u))[:, None] * axis2[None, :]
    )
    pts[:, 2] = np.maximum(pts[:, 2], 0.22)

    # 工具 +Z 方向沿曲线平缓摆动（偏向指向核心区内部，利于多臂自然伸入）
    to_center = np.array([0.0, 0.0, cz]) - pts
    to_center[:, 2] -= 0.25
    norms = to_center / np.maximum(np.linalg.norm(to_center, axis=1, keepdims=True), 1e-6)
    jitter = rng.uniform(-0.22, 0.22, size=(1, 3))
    norms = norms + jitter
    norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-6)
    return pts, norms


def generate_candidate_paths(
    target_num_paths: int,
    guide: GuideWorkspace,
    robots: List[ManipulatorSpec],
    handoff_ratio: float,
    free_space_ratio: float,
    multi_mode_ratio: float,
    step_m: float,
    rng: np.random.Generator,
    oversample_factor: float = 1.6,
) -> List[TargetPath]:
    """
    批量生成候选 6-DoF 目标路径池（含表面离缝、自由空间与跨臂展长路径）。

    生成数量略多于 target_num_paths，以便在见证解求解阶段剔除极端不可达候选后，
    仍能稳定保留足额且高质量的目标路径。
    """
    base_positions = np.array([r.base_position for r in robots], dtype=np.float64)
    total_candidates = max(target_num_paths + 6, int(np.ceil(target_num_paths * oversample_factor)))

    n_handoff = max(1, int(round(total_candidates * handoff_ratio)))
    n_free = max(1, int(round(total_candidates * free_space_ratio)))
    n_surface = max(1, total_candidates - n_handoff - n_free)

    plan_types = (
        ["long_handoff_seam"] * n_handoff
        + ["free_space_curve"] * n_free
        + ["surface_seam"] * n_surface
    )
    rng.shuffle(plan_types)

    paths: List[TargetPath] = []
    next_id = 0

    for ptype in plan_types:
        for _ in range(15):
            try:
                if ptype == "free_space_curve":
                    standoff = 0.0
                    raw_pts, raw_norms = _sample_free_space_curve_raw(guide, rng)
                elif ptype == "long_handoff_seam":
                    standoff = float(rng.uniform(0.025, 0.065))
                    raw_pts, raw_norms = _sample_surface_seam_raw(guide, rng, standoff, is_long_handoff=True)
                else:
                    standoff = float(rng.uniform(0.025, 0.070))
                    raw_pts, raw_norms = _sample_surface_seam_raw(guide, rng, standoff, is_long_handoff=False)

                # 确保曲线各点距离任意机械臂底座足够远（>= 0.36m）
                dists_to_bases = np.linalg.norm(
                    raw_pts[:, None, :] - base_positions[None, :, :], axis=2
                )
                if float(np.min(dists_to_bases)) < 0.36:
                    continue

                pts, norms, arc = _resample_curve_by_arclength(raw_pts, raw_norms, step_m=step_m)
                if float(arc[-1]) < 0.10:
                    continue

                roll_off = float(rng.uniform(-np.pi, np.pi))
                quats = _build_smooth_quaternions(pts, norms, roll_offset_rad=roll_off)
                rmode = "multi_mode" if (rng.random() < multi_mode_ratio) else "narrow_mode"
                meta = TargetPathMeta(
                    path_id=next_id,
                    path_type=ptype,
                    reachability_mode=rmode,
                    num_waypoints=len(pts),
                    total_length_m=float(arc[-1]),
                    standoff_m=float(standoff),
                    max_feed_speed_mps=float(rng.uniform(0.18, 0.42)),
                    bidirectional=True,
                    splittable=True,
                )
                paths.append(TargetPath(meta=meta, positions=pts, quaternions_xyzw=quats, arc_lengths=arc))
                next_id += 1
                break
            except Exception:
                continue

    return paths
