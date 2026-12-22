"""
v3 五类贴面高难 6-DoF 目标加工路径池生成器（v3 Five-Category Surface-Hugging Path Generator）。

严格按 v3 需求配比构造贴面目标路径（几乎全部紧贴真实工件表面 25~48mm 工艺离缝，杜绝洞口外大面积空旷飘浮路径）：
1. cross_body_corner_seam（~27%）：藏在封闭腔室远侧/对侧角落，需由对侧机械臂跨窗/跨洞伸入加工；
2. deep_corner_pocket_seam（~33%）：深入腔室内部折角、L 型拐角与死角口袋（后续叠加极窄走廊微扰筛查）；
3. interior_surface_handoff_seam（~18%）：沿内部顶纵梁/内腔壁延伸 0.75~1.40m 的腔内长缝，强制跨洞换臂分段；
4. tight_crease_exterior_seam（~12%）：外部雨槽、门框深止口与结构折角缝；
5. simple_accessible_seam（~10%）：保留约 10% 常规易达的贴面/洞缘简单路径，兼顾真实产线难易梯度。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import trimesh

from ..schema import InteriorCornerZone, ManipulatorSpec, PortalSpec, TargetPath, TargetPathMeta
from ..witness.collision import WorkpieceCoalCollider
from .guide_manifolds import GuideWorkspace
from .surface_seams import (
    SurfaceQueryHelper,
    count_adjacent_walls,
    resample_and_orient_seam,
    sample_corner_zone_raw,
    sample_exotic_inner_wall_walk,
    snap_and_verify_surface_seam,
)


def _best_portal_approach_dir(
    mid_p: np.ndarray,
    portals: List[PortalSpec],
    wp_collider: Optional[WorkpieceCoalCollider],
    cav_center: np.ndarray,
    want_cross_body: bool,
) -> Optional[np.ndarray]:
    """寻找从腔内角落中点 mid_p 望向最佳无遮挡入洞口（跨窗任务优先选对侧洞口）的单位方向向量。"""
    if not portals:
        return None
    v_mid = (mid_p - cav_center)[:2]
    nm = float(np.linalg.norm(v_mid))
    best_dir = None
    best_score = -1e9
    for p in portals:
        pc = np.asarray(p.center, dtype=np.float64)
        pn = np.asarray(p.entry_normal, dtype=np.float64)
        depth_in = float(np.dot(pc - mid_p, pn))
        if depth_in < 0.08:
            continue
        v_to_p = pc - mid_p
        dist = float(np.linalg.norm(v_to_p))
        if dist < 0.15:
            continue
        # 粗验视线是否被实心隔板阻断
        if wp_collider is not None and dist > 0.22:
            p0 = mid_p + (0.08 / dist) * v_to_p
            p1 = pc - 0.04 * pn
            if wp_collider.capsule_collides(p0, p1, 0.025, 0.0):
                continue
        v_p = (pc - cav_center)[:2]
        np_ = float(np.linalg.norm(v_p))
        opp_dot = float(np.dot(v_mid / max(nm, 1e-5), v_p / max(np_, 1e-5))) if (nm > 0.10 and np_ > 0.20) else 0.0
        # 跨窗模式强偏好对侧洞口（opp_dot < -0.2 且深入 >= 0.7m），非跨窗模式偏好较近洞口
        if want_cross_body:
            score = (-opp_dot * 2.5) + min(depth_in, 1.5) * 0.8 - dist * 0.25
        else:
            score = -dist + (0.4 if depth_in > 0.35 else 0.0)
        if score > best_score:
            best_score = score
            best_dir = v_to_p / dist
    return best_dir


def _sample_simple_accessible_raw(
    portal: PortalSpec,
    rng: np.random.Generator,
    standoff_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """沿孔洞外缘贴面生成常规易达路径（保留的 ~10% 简单路径，依然严格贴合真实外表面离缝！）。"""
    c = np.asarray(portal.center, dtype=np.float64)
    n_out = np.asarray(portal.entry_normal, dtype=np.float64)
    tu = np.asarray(portal.tangent_u, dtype=np.float64)
    tv = np.asarray(portal.tangent_v, dtype=np.float64)

    hw = max(0.14, 0.5 * portal.width + 0.04)
    hh = max(0.14, 0.5 * portal.height + 0.04)
    n_shift = 0.5 * portal.wall_thickness + standoff_m

    if portal.shape == "circle":
        a0 = float(rng.uniform(0.0, 2.0 * np.pi))
        span = float(rng.uniform(np.deg2rad(55.0), np.deg2rad(125.0)))
        angs = np.linspace(a0, a0 + span, 5)
        r = min(hw, hh)
        pts = np.array([c + n_shift * n_out + r * np.cos(a) * tu + r * np.sin(a) * tv for a in angs])
        off_dirs = np.tile(n_out, (5, 1))
        tool_z = np.tile(-n_out, (5, 1))
    else:
        edge = int(rng.integers(0, 4))
        u = np.linspace(-0.72, 0.72, 5)
        if edge == 0:
            pts = np.array([c + n_shift * n_out + (s * hw) * tu + hh * tv for s in u])
        elif edge == 1:
            pts = np.array([c + n_shift * n_out + (s * hw) * tu - hh * tv for s in u])
        elif edge == 2:
            pts = np.array([c + n_shift * n_out + hw * tu + (s * hh) * tv for s in u])
        else:
            pts = np.array([c + n_shift * n_out - hw * tu + (s * hh) * tv for s in u])
        off_dirs = np.tile(n_out, (5, 1))
        tool_z = np.tile(-n_out, (5, 1))

    return pts, off_dirs, tool_z


def _sample_tight_exterior_crease_raw(
    zone: Optional[InteriorCornerZone],
    portal: Optional[PortalSpec],
    rng: np.random.Generator,
    standoff_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成外部深凹槽/顶棱雨槽/门框止口折角路径（严格贴合外折槽，非大平面直线）。"""
    if zone is not None:
        return sample_corner_zone_raw(zone, rng, long_mode=False)
    assert portal is not None
    # 沿孔洞喉颈内折角（位于门框内厚度中段，贴着洞壁折边走线！）
    c = np.asarray(portal.center, dtype=np.float64)
    n_out = np.asarray(portal.entry_normal, dtype=np.float64)
    tu = np.asarray(portal.tangent_u, dtype=np.float64)
    tv = np.asarray(portal.tangent_v, dtype=np.float64)
    hw = max(0.12, 0.5 * portal.width - standoff_m)
    hh = max(0.12, 0.5 * portal.height - standoff_m)
    if portal.shape == "circle":
        # 沿圆孔喉颈外缘与外壳交界折角沟槽（避开倒圆根部，确保距壁面净空合规）
        a0 = float(rng.uniform(0.0, 2.0 * np.pi))
        angs = np.linspace(a0, a0 + float(rng.uniform(1.0, 1.8)), 5)
        r = 0.5 * portal.width + 0.135
        pts = np.array([c + (0.06 + standoff_m) * n_out + r * np.cos(a) * tu + r * np.sin(a) * tv for a in angs])
        off_dirs = np.array([0.45 * (np.cos(a) * tu + np.sin(a) * tv) + 0.89 * n_out for a in angs])
        tool_z = -off_dirs
    else:
        # 矩形门框内侧 L 型止口折角
        su = float(rng.choice([-1.0, 1.0]))
        sv = float(rng.choice([-1.0, 1.0]))
        p_corner = c + su * hw * tu + sv * hh * tv - 0.02 * n_out
        p_a = p_corner - su * min(0.24, hw * 1.1) * tu
        p_b = p_corner - sv * min(0.24, hh * 1.1) * tv
        pts = np.vstack([p_a, 0.5 * (p_a + p_corner), p_corner, 0.5 * (p_corner + p_b), p_b])
        bis = -(su * tu + sv * tv) + 0.35 * n_out
        bis /= max(1e-8, float(np.linalg.norm(bis)))
        off_dirs = np.tile(bis, (5, 1))
        tool_z = np.tile(-bis, (5, 1))
    return pts, off_dirs, tool_z


def generate_candidate_paths(
    target_num_paths: int,
    guide: GuideWorkspace,
    robots: List[ManipulatorSpec],
    handoff_ratio: float,
    free_space_ratio: float,
    multi_mode_ratio: float,
    step_m: float,
    rng: np.random.Generator,
    oversample_factor: float = 3.2,
    portals: Optional[List[PortalSpec]] = None,
    wp_collider: Optional[WorkpieceCoalCollider] = None,
    visual_mesh: Optional[trimesh.Trimesh] = None,
    corner_zones: Optional[List[InteriorCornerZone]] = None,
) -> List[TargetPath]:
    """
    面向 v3 封闭多腔窄洞工件生成五类高难贴面 6-DoF 候选路径池。

    配比：~27% 对侧跨窗深角 / ~33% 深腔隐蔽折角 / ~18% 腔内长缝换臂 / ~12% 外凹槽角 / ~10% 常规简单路径。
    """
    _ = (handoff_ratio, free_space_ratio, multi_mode_ratio)
    base_positions = np.array([r.base_position for r in robots], dtype=np.float64)
    total_candidates = max(target_num_paths * 3, int(np.ceil(target_num_paths * oversample_factor)))

    surf_helper = (
        SurfaceQueryHelper(visual_mesh, num_samples=14000, seed=int(rng.integers(0, 100000)))
        if visual_mesh is not None
        else SurfaceQueryHelper(trimesh.Trimesh())
    )

    zones = list(corner_zones or [])
    int_cross_zones = [z for z in zones if z.is_interior and z.prefer_cross_body]
    int_long_zones = [z for z in zones if z.is_interior and not z.prefer_cross_body]
    int_all_zones = [z for z in zones if z.is_interior]
    ext_zones = [z for z in zones if not z.is_interior]

    has_portals = bool(portals and len(portals) > 0)
    active_portals: List[PortalSpec] = []
    if has_portals and portals is not None:
        for p in portals:
            pc = np.asarray(p.center, dtype=np.float64)
            pn = np.asarray(p.entry_normal, dtype=np.float64)
            for r in robots:
                bp = np.asarray(r.base_position, dtype=np.float64)
                to_b = bp - pc
                dist_b = float(np.linalg.norm(to_b))
                if 0.30 <= dist_b <= r.approx_reach * 0.92:
                    if abs(pn[2]) >= 0.70 or float(np.dot(to_b / dist_b, pn)) >= 0.32:
                        active_portals.append(p)
                        break
        if not active_portals:
            active_portals = list(portals)

    # 五类候选路径配比（对难解的对侧跨窗与深腔角加大超采样，确保最终选中严格达成 27/33/18/12/10%）
    n_cb = max(8, int(round(total_candidates * 0.32)))
    n_dc = max(8, int(round(total_candidates * 0.32)))
    n_ho = max(5, int(round(total_candidates * 0.16)))
    n_ex = max(4, int(round(total_candidates * 0.11)))
    n_sp = max(3, int(round(total_candidates * 0.09)))

    plan_types = (
        ["cross_body_corner_seam"] * n_cb
        + ["deep_corner_pocket_seam"] * n_dc
        + ["interior_surface_handoff_seam"] * n_ho
        + ["tight_crease_exterior_seam"] * n_ex
        + ["simple_accessible_seam"] * n_sp
    )
    rng.shuffle(plan_types)

    cav_min = (
        np.asarray(portals[0].cavity_bbox_min, dtype=np.float64)
        if has_portals and portals is not None
        else np.array([-guide.half_extents[0] * 0.7, -guide.half_extents[1] * 0.7, max(0.25, guide.center_z - guide.half_extents[2] * 0.6)])
    )
    cav_max = (
        np.asarray(portals[0].cavity_bbox_max, dtype=np.float64)
        if has_portals and portals is not None
        else np.array([guide.half_extents[0] * 0.7, guide.half_extents[1] * 0.7, guide.center_z + guide.half_extents[2] * 0.6])
    )

    cav_center = 0.5 * (cav_min + cav_max)
    paths: List[TargetPath] = []
    next_id = 0
    cursor = 0

    for ptype in plan_types:
        for _ in range(24):
            try:
                cursor += 1
                standoff = float(rng.uniform(0.029, 0.039))
                portal_id = -1
                is_interior = ptype in ("cross_body_corner_seam", "deep_corner_pocket_seam", "interior_surface_handoff_seam")
                want_cross_body = ptype == "cross_body_corner_seam"
                v_portal_hint: Optional[np.ndarray] = None

                if ptype == "cross_body_corner_seam":
                    if guide.topology_family == "exotic_topology" and rng.random() < 0.45:
                        walk = sample_exotic_inner_wall_walk(
                            surf_helper, portals or [], cav_min, cav_max, rng, target_len_m=float(rng.uniform(0.20, 0.34))
                        )
                        if walk is None:
                            continue
                        raw_pts, off_dirs, tool_z, _ = walk
                        v_portal_hint = _best_portal_approach_dir(raw_pts[len(raw_pts) // 2], active_portals or (portals or []), wp_collider, cav_center, True)
                    elif int_cross_zones:
                        zone = int_cross_zones[cursor % len(int_cross_zones)]
                        z_mid = 0.5 * (np.asarray(zone.p0) + np.asarray(zone.p1))
                        v_portal_hint = _best_portal_approach_dir(z_mid, active_portals or (portals or []), wp_collider, cav_center, True)
                        raw_pts, off_dirs, tool_z = sample_corner_zone_raw(zone, rng, long_mode=False, v_to_portal=v_portal_hint)
                    else:
                        continue

                elif ptype == "deep_corner_pocket_seam":
                    if guide.topology_family == "exotic_topology" and rng.random() < 0.45:
                        walk = sample_exotic_inner_wall_walk(
                            surf_helper, portals or [], cav_min, cav_max, rng, target_len_m=float(rng.uniform(0.20, 0.34))
                        )
                        if walk is None:
                            continue
                        raw_pts, off_dirs, tool_z, _ = walk
                        # 奇异封闭壳体内壁深角必须面向对侧/开阔入洞口定向（绝不背朝同侧近壁！）
                        v_portal_hint = _best_portal_approach_dir(raw_pts[len(raw_pts) // 2], active_portals or (portals or []), wp_collider, cav_center, True)
                    elif int_all_zones:
                        zone = int_all_zones[cursor % len(int_all_zones)]
                        z_mid = 0.5 * (np.asarray(zone.p0) + np.asarray(zone.p1))
                        v_portal_hint = _best_portal_approach_dir(z_mid, active_portals or (portals or []), wp_collider, cav_center, True)
                        raw_pts, off_dirs, tool_z = sample_corner_zone_raw(zone, rng, long_mode=False, v_to_portal=v_portal_hint)
                    else:
                        continue

                elif ptype == "interior_surface_handoff_seam":
                    if guide.topology_family == "exotic_topology" and rng.random() < 0.45:
                        walk = sample_exotic_inner_wall_walk(
                            surf_helper, portals or [], cav_min, cav_max, rng, target_len_m=float(rng.uniform(0.52, 0.84))
                        )
                        if walk is None:
                            continue
                        raw_pts, off_dirs, tool_z, _ = walk
                        # 腔内换臂长缝保持对称指向空腔中心，使前后/左右多台机械臂均可分别穿不同洞口接力覆盖！
                        v_portal_hint = None
                    elif int_long_zones:
                        zone = int_long_zones[cursor % len(int_long_zones)]
                        # 不偏向单一洞口，令工具姿态对称对准折缝平分线，最大化双臂前后/左右分段交接成功率！
                        raw_pts, off_dirs, tool_z = sample_corner_zone_raw(zone, rng, long_mode=True, v_to_portal=None)
                        v_portal_hint = np.asarray(zone.bisector_in, dtype=np.float64)
                    else:
                        continue

                elif ptype == "tight_crease_exterior_seam":
                    if ext_zones and rng.random() < 0.55:
                        zone = ext_zones[cursor % len(ext_zones)]
                        raw_pts, off_dirs, tool_z = _sample_tight_exterior_crease_raw(zone, None, rng, standoff)
                    elif active_portals:
                        p_sel = active_portals[cursor % len(active_portals)]
                        portal_id = p_sel.portal_id
                        raw_pts, off_dirs, tool_z = _sample_tight_exterior_crease_raw(None, p_sel, rng, standoff)
                    else:
                        continue

                else:  # simple_accessible_seam (~10% 保留常规易达贴面/洞缘简单路径)
                    if not active_portals:
                        continue
                    p_sel = active_portals[cursor % len(active_portals)]
                    portal_id = p_sel.portal_id
                    raw_pts, off_dirs, tool_z = _sample_simple_accessible_raw(p_sel, rng, standoff)

                # 1. 精确贴面离缝投影 + coal 避埋入校验（兼顾细锥嘴贴角净空与 <=55mm 严格贴面红线）
                if visual_mesh is not None and len(visual_mesh.faces) > 0:
                    snapped_res = snap_and_verify_surface_seam(
                        raw_pts, off_dirs, surf_helper, wp_collider, target_standoff_m=standoff, max_allowed_dist_m=0.058
                    )
                    if snapped_res is None:
                        continue
                    snapped_pts, actual_surf_d = snapped_res
                else:
                    snapped_pts = raw_pts
                    actual_surf_d = standoff

                dists_to_bases = np.linalg.norm(snapped_pts[:, None, :] - base_positions[None, :, :], axis=2)
                if float(np.min(dists_to_bases)) < 0.42:
                    continue

                # 2. 按弧长均匀重采样，并将折角工具杆伸出方向 (+X_tcp) 精准对准最佳入洞口方向！
                mid_p = snapped_pts[len(snapped_pts) // 2]
                if is_interior:
                    approach_hint = v_portal_hint if v_portal_hint is not None else (cav_center - mid_p)
                    # 若奇异内壁法向恰好与入洞视线完全反向（夹角 < 28°），给 tool_z 略加 25° 腔向倾角，
                    # 防止折角/L枪的 +X_tcp 投影退化后乱甩撞进曲壁！
                    if guide.topology_family == "exotic_topology" and v_portal_hint is not None:
                        tz_mean = np.mean(tool_z, axis=0)
                        tz_mean /= max(1e-8, float(np.linalg.norm(tz_mean)))
                        if abs(float(np.dot(tz_mean, v_portal_hint))) > 0.86:
                            # 朝远离顶/底近壁的垂直方向偏 25°，留足折角枪身净空
                            z_bias = np.array([0.0, 0.0, 0.45 if mid_p[2] > cav_center[2] else -0.45])
                            tool_z = tool_z + z_bias[None, :]
                            tool_z /= np.maximum(np.linalg.norm(tool_z, axis=1, keepdims=True), 1e-8)
                    roll_off = float(rng.uniform(-0.18, 0.18))
                else:
                    approach_hint = mid_p - cav_center
                    roll_off = float(rng.uniform(-0.55, 0.55))
                pts, quats, arc = resample_and_orient_seam(
                    snapped_pts, tool_z, step_m=step_m, roll_offset_rad=roll_off, approach_hint_dir=approach_hint
                )
                min_len = 0.48 if ptype == "interior_surface_handoff_seam" else 0.14
                if float(arc[-1]) < min_len:
                    continue

                if visual_mesh is not None and len(visual_mesh.faces) > 0:
                    d_final, _, _ = surf_helper.nearest_surface(pts)
                    actual_surf_d = float(np.mean(d_final))
                    if actual_surf_d > 0.058:
                        continue
                if wp_collider is not None:
                    bad_pt = False
                    for pt_c in pts[:: max(1, len(pts) // 8)]:
                        if wp_collider.capsule_min_distance(pt_c, pt_c + np.array([0.0, 0.0, 1e-4]), 0.004) < 0.026:
                            bad_pt = True
                            break
                    if bad_pt:
                        continue

                # 4. 角落包围度校验（双壁及以上方向 <= 11cm 贴壁）
                n_walls = count_adjacent_walls(pts, wp_collider, probe_dist=0.11)
                is_corner = n_walls >= 2

                rmode = (
                    "cross_body"
                    if want_cross_body
                    else ("simple" if ptype == "simple_accessible_seam" else "narrow_corridor")
                )
                meta = TargetPathMeta(
                    path_id=next_id,
                    path_type=ptype,
                    reachability_mode=rmode,
                    num_waypoints=len(pts),
                    total_length_m=float(arc[-1]),
                    standoff_m=float(standoff),
                    max_feed_speed_mps=float(rng.uniform(0.16, 0.34)),
                    portal_id=portal_id,
                    entry_portal_id=-1,
                    is_interior=is_interior,
                    is_cross_body=False,  # 由见证解实际入洞几何最终实证写入！
                    is_corner_seam=is_corner,
                    surface_standoff_actual_m=float(actual_surf_d),
                    corridor_survival_rate=1.0,
                    bidirectional=True,
                    splittable=True,
                )
                paths.append(TargetPath(meta=meta, positions=pts, quaternions_xyzw=quats, arc_lengths=arc))
                next_id += 1
                break
            except Exception:
                continue

    return paths
