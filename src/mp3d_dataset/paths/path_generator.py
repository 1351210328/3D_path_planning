"""
v2 深腔穿洞 6-DoF 目标加工路径生成器（Portal-Guided Deep-Cavity 6-DoF Path Generator）。

依托真实封闭带孔主壳体的 PortalSpec 列表，生成三类紧贴真实工业高难任务的 6-DoF 目标路径：
1. portal_interior_seam（核心高难，~52%）：真正位于封闭腔室内部、需要机械臂穿过紧致孔洞探入加工的
   6-DoF 曲线（控制单段长度与姿态变化以适配低前三轴摆幅加工）；
2. portal_rim_seam（~23%）：紧贴门窗洞/圆孔边缘内侧或外侧绕行的涂胶/滚边/焊缝轨迹；
3. cross_portal_handoff_seam（~25%）：跨越不同孔洞或巨型车体长跨度的协同长路径，支持两台以上机械臂分段接力。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from ..schema import ManipulatorSpec, PortalSpec, TargetPath, TargetPathMeta
from ..witness.collision import WorkpieceCoalCollider
from .guide_manifolds import GuideWorkspace


def _resample_curve_by_arclength(
    raw_pts: np.ndarray,
    raw_normals: np.ndarray,
    step_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按弧长等间距平滑重采样曲线与目标工具指向。"""
    diffs = np.diff(raw_pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], seg_lens > 1e-6])
    pts = raw_pts[keep]
    norms = raw_normals[keep]
    if len(pts) < 2:
        raise ValueError("退化曲线")

    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    total_len = float(arc[-1])
    n_samples = max(4, int(np.ceil(total_len / step_m)) + 1)
    s_new = np.linspace(0.0, total_len, n_samples)

    if len(pts) >= 4:
        p_new = CubicSpline(arc, pts, axis=0, bc_type="not-a-knot")(s_new)
        n_new = CubicSpline(arc, norms, axis=0, bc_type="not-a-knot")(s_new)
    else:
        p_new = np.column_stack([np.interp(s_new, arc, pts[:, d]) for d in range(3)])
        n_new = np.column_stack([np.interp(s_new, arc, norms[:, d]) for d in range(3)])

    n_new = n_new / np.maximum(np.linalg.norm(n_new, axis=1, keepdims=True), 1e-8)
    arc_exact = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p_new, axis=0), axis=1))])
    return p_new, n_new, arc_exact


def _build_smooth_quaternions(
    positions: np.ndarray,
    tool_z_dirs: np.ndarray,
    roll_offset_rad: float = 0.0,
) -> np.ndarray:
    """用平行移动标架与连续性约束构造无跳变的 6-DoF 单位四元数序列 [qx, qy, qz, qw]。"""
    L = len(positions)
    tangents = np.gradient(positions, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-8)

    quats = np.zeros((L, 4), dtype=np.float64)
    prev_x: np.ndarray | None = None
    for i in range(L):
        z_ax = tool_z_dirs[i] / max(1e-8, float(np.linalg.norm(tool_z_dirs[i])))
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


def _points_clear_of_workpiece(
    pts: np.ndarray,
    wp_collider: Optional[WorkpieceCoalCollider],
    min_dist: float = 0.032,
) -> bool:
    """确认路径 TCP 采样点本身处于工件离缝自由空间中（不埋入实心壁面内）。"""
    if wp_collider is None:
        return True
    for pt in pts[:: max(1, len(pts) // 8)]:
        if wp_collider.capsule_min_distance(pt, pt + np.array([0.0, 0.0, 1e-4]), 0.005) < min_dist:
            return False
    return True


def _sample_portal_interior_raw(
    portal: PortalSpec,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    在指定孔洞 portal 通达的封闭腔室内部生成一条 6-DoF 加工路径。

    路径深入腔内 0.16~0.58m，长度适中（0.16~0.38m），专门匹配“前臂穿过窄洞悬停稳住、
    主要靠后三轴手腕 + 小幅前三轴完成加工”的 RCM 运动特征。
    """
    c = np.asarray(portal.center, dtype=np.float64)
    n_out = np.asarray(portal.entry_normal, dtype=np.float64)  # 指向外部
    n_in = -n_out  # 指向腔内
    tu = np.asarray(portal.tangent_u, dtype=np.float64)
    tv = np.asarray(portal.tangent_v, dtype=np.float64)
    bmin = np.asarray(portal.cavity_bbox_min, dtype=np.float64)
    bmax = np.asarray(portal.cavity_bbox_max, dtype=np.float64)

    # 路径真正深入封闭腔室内部 0.22~0.65m（既实现“深腔钻洞”高难形态，又契合 2m 级工业臂最佳伸展作业区）
    max_d = min(0.65, max(0.28, portal.cavity_depth * 0.62))
    depth_start = float(rng.uniform(0.22, max_d))
    # 在孔洞投影偏置范围内采样局部腔内工作中心（使粗壮前臂有充足钻洞对准空间）
    u_off = float(rng.uniform(-0.30, 0.30) * portal.width)
    v_off = float(rng.uniform(-0.30, 0.30) * portal.height)
    p_mid = c + depth_start * n_in + u_off * tu + v_off * tv
    p_mid = np.clip(p_mid, bmin + 0.06, bmax - 0.06)

    # 生成腔内光滑 RCM 曲线（0.16~0.34m，自然匹配洞口枢轴低前三轴摆幅加工！）
    seg_len = float(rng.uniform(0.16, 0.34))
    ang = float(rng.uniform(0.0, np.pi))
    dir_in_plane = np.cos(ang) * tu + np.sin(ang) * tv
    depth_slope = float(rng.uniform(-0.18, 0.20))
    curve_dir = dir_in_plane + depth_slope * n_in
    curve_dir /= max(1e-6, float(np.linalg.norm(curve_dir)))
    ortho = np.cross(curve_dir, n_in)
    if float(np.linalg.norm(ortho)) < 1e-4:
        ortho = tu
    else:
        ortho /= np.linalg.norm(ortho)

    u = np.linspace(-0.5, 0.5, 4)
    arch = float(rng.uniform(-0.035, 0.035))
    pts = p_mid[None, :] + (seg_len * u)[:, None] * curve_dir[None, :] + (arch * np.cos(np.pi * u))[:, None] * ortho[None, :]
    pts = np.clip(pts, bmin + 0.05, bmax - 0.05)

    # RCM 射线定向：工具 +Z 轴从孔洞外侧枢轴（Remote Center of Motion）顺直指向每个洞内路点！
    # 这让手腕位于孔洞附近微转即可完成 6-DoF 加工，物理上大幅压缩前三轴（J1/J2/J3）扫掠幅度！
    rcm_pivot = c + float(rng.uniform(0.22, 0.40)) * n_out
    rays = pts - rcm_pivot[None, :]
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-6)
    # 叠加轻微工艺倾角模拟真实涂胶/点焊喷嘴姿态
    tilt = float(rng.uniform(-0.22, 0.22)) * tu + float(rng.uniform(-0.22, 0.22)) * tv
    norms = rays + tilt[None, :]
    norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-6)
    return pts, norms


def _sample_portal_rim_raw(
    portal: PortalSpec,
    rng: np.random.Generator,
    standoff_m: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """沿着孔洞（门框/窗框/圆孔）周缘外侧或内缘离缝生成涂胶/滚边/打磨轨迹。"""
    c = np.asarray(portal.center, dtype=np.float64)
    n_out = np.asarray(portal.entry_normal, dtype=np.float64)
    tu = np.asarray(portal.tangent_u, dtype=np.float64)
    tv = np.asarray(portal.tangent_v, dtype=np.float64)

    hw = max(0.14, 0.5 * portal.width - 0.04)
    hh = max(0.14, 0.5 * portal.height - 0.04)
    offset_n = float(rng.uniform(0.03, 0.08))  # 略靠洞口外侧离缝处

    if portal.shape == "circle":
        a0 = float(rng.uniform(0.0, 2.0 * np.pi))
        span = float(rng.uniform(np.deg2rad(65.0), np.deg2rad(155.0)))
        angs = np.linspace(a0, a0 + span, 6)
        r = min(hw, hh)
        pts = np.array(
            [c + (0.5 * portal.wall_thickness + standoff_m) * n_out + r * np.cos(a) * tu + r * np.sin(a) * tv for a in angs]
        )
        # 工具指向圆孔边缘壁面（沿 -n_out + 微向边缘倾角）
        norms = np.array([-n_out + 0.25 * (np.cos(a) * tu + np.sin(a) * tv) for a in angs])
    else:
        # 矩形门/窗框沿单边或 L 型拐角走胶条
        edge = int(rng.integers(0, 4))
        u = np.linspace(-0.78, 0.78, 5)
        if edge == 0:
            pts = np.array([c + (0.5 * portal.wall_thickness + standoff_m) * n_out + (s * hw) * tu + hh * tv for s in u])
            norms = np.tile(-n_out + 0.22 * tv, (5, 1))
        elif edge == 1:
            pts = np.array([c + (0.5 * portal.wall_thickness + standoff_m) * n_out + (s * hw) * tu - hh * tv for s in u])
            norms = np.tile(-n_out - 0.22 * tv, (5, 1))
        elif edge == 2:
            pts = np.array([c + (0.5 * portal.wall_thickness + standoff_m) * n_out + hw * tu + (s * hh) * tv for s in u])
            norms = np.tile(-n_out + 0.22 * tu, (5, 1))
        else:
            pts = np.array([c + (0.5 * portal.wall_thickness + standoff_m) * n_out - hw * tu + (s * hh) * tv for s in u])
            norms = np.tile(-n_out - 0.22 * tu, (5, 1))
        _ = offset_n

    norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-6)
    return pts, norms


def _sample_cross_handoff_raw(
    guide: GuideWorkspace,
    rng: np.random.Generator,
    standoff_m: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """生成跨越巨型工件外轮廓/顶框/侧围的长距离协同路径（0.9~1.75m，强制考验换臂分段接力）。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    pattern = str(rng.choice(["long_side_seam", "long_roof_arch", "long_top_rail"]))
    n_ctrl = 6
    u = np.linspace(0.0, 1.0, n_ctrl)

    if pattern == "long_side_seam":
        side = float(rng.choice([-1.0, 1.0]))
        xs = np.linspace(-hx * 0.56, hx * 0.56, n_ctrl)
        ys = np.full(n_ctrl, side * (hy + standoff_m + 0.05))
        zs = cz + float(rng.uniform(-hz * 0.22, hz * 0.32)) + 0.10 * np.sin(np.pi * u)
        normals = np.tile(np.array([0.0, -side, -0.22]), (n_ctrl, 1))
    elif pattern == "long_roof_arch":
        x_p = float(rng.uniform(-hx * 0.38, hx * 0.38))
        xs = np.full(n_ctrl, x_p) + 0.06 * np.sin(np.pi * u)
        ys = np.linspace(-(hy + standoff_m + 0.04), hy + standoff_m + 0.04, n_ctrl)
        zs = cz + hz * 0.48 + (hz * 0.58 + standoff_m) * np.sin(np.pi * u)
        normals = np.column_stack([np.zeros(n_ctrl), -0.60 * np.cos(np.pi * u), -0.85 * np.sin(np.pi * u) - 0.18])
    else:
        side = float(rng.choice([-1.0, 1.0]))
        xs = np.linspace(-hx * 0.55, hx * 0.55, n_ctrl)
        ys = np.full(n_ctrl, side * (hy * 0.62))
        zs = np.full(n_ctrl, cz + hz + standoff_m + 0.05) + 0.04 * np.sin(np.pi * u)
        normals = np.tile(np.array([0.0, -0.25 * side, -0.96]), (n_ctrl, 1))

    pts = np.column_stack([xs, ys, zs])
    pts[:, 2] = np.maximum(pts[:, 2], 0.28)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
    return pts, normals


def generate_candidate_paths(
    target_num_paths: int,
    guide: GuideWorkspace,
    robots: List[ManipulatorSpec],
    handoff_ratio: float,
    free_space_ratio: float,
    multi_mode_ratio: float,
    step_m: float,
    rng: np.random.Generator,
    oversample_factor: float = 2.8,
    portals: Optional[List[PortalSpec]] = None,
    wp_collider: Optional[WorkpieceCoalCollider] = None,
) -> List[TargetPath]:
    """
    面向封闭多腔带窄洞工件生成高难 6-DoF 目标加工路径池。

    优先把 ~52% 的候选路径生成在真实孔洞深入的封闭腔室内部（portal_interior_seam），
    ~23% 沿门窗孔洞边缘生成（portal_rim_seam），~25% 为跨臂展换臂分段长路径。
    """
    _ = free_space_ratio
    base_positions = np.array([r.base_position for r in robots], dtype=np.float64)
    total_candidates = max(target_num_paths + 10, int(np.ceil(target_num_paths * oversample_factor)))

    has_portals = bool(portals and len(portals) > 0)
    # 精准筛选至少被一台机械臂“正面朝向且臂展可及”的活跃孔洞，避免向侧墙背后或垂直背向的孔洞浪费配额
    active_portals: List[PortalSpec] = []
    if has_portals and portals is not None:
        for p in portals:
            pc = np.asarray(p.center, dtype=np.float64)
            pn = np.asarray(p.entry_normal, dtype=np.float64)
            for r in robots:
                bp = np.asarray(r.base_position, dtype=np.float64)
                to_b = bp - pc
                dist_b = float(np.linalg.norm(to_b))
                if dist_b < 0.35 or dist_b > r.approx_reach * 0.88:
                    continue
                if abs(pn[2]) >= 0.70:
                    # 顶部天窗：吊装臂直达，或水平距离在 1.45m 内的地面高臂可探入
                    if r.mount_type == "ceiling" or float(np.linalg.norm(to_b[:2])) <= 1.45:
                        active_portals.append(p)
                        break
                else:
                    # 侧向/斜向孔洞：机械臂底座位于洞口正面约 ±65° 锥角内，才能顺直穿洞
                    cos_ang = float(np.dot(to_b / dist_b, pn))
                    if cos_ang >= 0.42:
                        active_portals.append(p)
                        break
        if not active_portals:
            active_portals = list(portals)

    if has_portals:
        n_handoff = max(2, int(round(total_candidates * handoff_ratio)))
        n_rim = max(2, int(round(total_candidates * 0.23)))
        n_interior = max(4, total_candidates - n_handoff - n_rim)
        plan_types = (
            ["portal_interior_seam"] * n_interior
            + ["portal_rim_seam"] * n_rim
            + ["cross_portal_handoff_seam"] * n_handoff
        )
    else:
        plan_types = ["cross_portal_handoff_seam"] * total_candidates

    rng.shuffle(plan_types)
    paths: List[TargetPath] = []
    next_id = 0
    portal_cursor = 0

    for ptype in plan_types:
        for _ in range(18):
            try:
                portal_id = -1
                is_interior = False
                if ptype == "portal_interior_seam" and has_portals:
                    portal = active_portals[portal_cursor % len(active_portals)]
                    portal_cursor += 1
                    standoff = float(rng.uniform(0.030, 0.060))
                    raw_pts, raw_norms = _sample_portal_interior_raw(portal, rng)
                    portal_id = portal.portal_id
                    is_interior = True
                elif ptype == "portal_rim_seam" and has_portals:
                    portal = active_portals[portal_cursor % len(active_portals)]
                    portal_cursor += 1
                    standoff = float(rng.uniform(0.035, 0.070))
                    raw_pts, raw_norms = _sample_portal_rim_raw(portal, rng, standoff)
                    portal_id = portal.portal_id
                    is_interior = False
                else:
                    standoff = float(rng.uniform(0.035, 0.070))
                    raw_pts, raw_norms = _sample_cross_handoff_raw(guide, rng, standoff)

                # 确保曲线不接近机械臂固定底座且 TCP 本身不在实心壁面内部
                dists_to_bases = np.linalg.norm(raw_pts[:, None, :] - base_positions[None, :, :], axis=2)
                if float(np.min(dists_to_bases)) < 0.42:
                    continue
                if not _points_clear_of_workpiece(raw_pts, wp_collider, min_dist=0.030):
                    continue

                pts, norms, arc = _resample_curve_by_arclength(raw_pts, raw_norms, step_m=step_m)
                if float(arc[-1]) < 0.12:
                    continue
                if not _points_clear_of_workpiece(pts, wp_collider, min_dist=0.028):
                    continue

                roll_off = float(rng.uniform(-np.pi, np.pi))
                quats = _build_smooth_quaternions(pts, norms, roll_offset_rad=roll_off)
                rmode = "narrow_portal" if is_interior else ("multi_mode" if rng.random() < multi_mode_ratio else "narrow_portal")
                meta = TargetPathMeta(
                    path_id=next_id,
                    path_type=ptype,
                    reachability_mode=rmode,
                    num_waypoints=len(pts),
                    total_length_m=float(arc[-1]),
                    standoff_m=float(standoff),
                    max_feed_speed_mps=float(rng.uniform(0.16, 0.36)),
                    portal_id=portal_id,
                    is_interior=is_interior,
                    bidirectional=True,
                    splittable=True,
                )
                paths.append(TargetPath(meta=meta, positions=pts, quaternions_xyzw=quats, arc_lengths=arc))
                next_id += 1
                break
            except Exception:
                continue

    return paths
