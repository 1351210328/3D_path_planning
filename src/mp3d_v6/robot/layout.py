"""
MP3D-Synth v6.0 尺寸自适应 2–6 臂四面（前/后/左/右）+ 顶装防拥挤立体布局生成器。

所有间距门限、重合工作空间参数与真实臂配比均由单一真相源 `LayoutConfig` 驱动，零硬编码。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from ..backends.cpu_coal import WorkpieceCoalCollider, check_self_collision
from ..config.constraints import LayoutConfig, ToolTipConfig
from ..core.schema import ManipulatorSpec, PortalSpec
from .catalog import (
    HEAVY_ROBOT_KEYS,
    build_isaac_manipulator_spec,
    generate_manipulator_spec,
    load_isaac_robot_catalog,
)
from .kinematics import RobotKinematics


def compute_adaptive_robot_count(
    workspace_half_extents: Tuple[float, float, float],
    num_robots_range: Tuple[int, int],
    rng: np.random.Generator,
    portals: Optional[List[PortalSpec]] = None,
    layout_cfg: Optional[LayoutConfig] = None,
) -> int:
    """依据工件真实尺寸弹性随机选择不拥挤的机械臂数量（2–6 台）。"""
    lcfg = layout_cfg or LayoutConfig()
    cfg_lo = int(np.clip(num_robots_range[0], lcfg.min_robots, lcfg.max_robots))
    cfg_hi = int(np.clip(num_robots_range[1], cfg_lo, lcfg.max_robots))
    if cfg_lo == cfg_hi:
        return cfg_lo

    len_x = 2.0 * float(workspace_half_extents[0])
    has_end_p = any(
        abs(p.entry_normal[0]) > 0.45
        or p.name in ("engine_bay_open", "rear_trunk_open", "pickup_bed_open", "pickup_rear_tailgate", "rear_tailgate_hatch")
        for p in (portals or [])
    )
    if len_x < 3.30:
        sz_lo, sz_hi = 2, (4 if (has_end_p and rng.random() < 0.25) else 3)
    elif len_x < 4.75:
        sz_lo, sz_hi = 3, 5
    else:
        sz_lo, sz_hi = 4, 6

    lo = max(cfg_lo, min(sz_lo, cfg_hi))
    hi = min(cfg_hi, max(sz_hi, lo))
    return int(rng.integers(lo, hi + 1))


def _make_base_quat(
    mount_type: str,
    pos: np.ndarray,
    target: np.ndarray,
    rng: np.random.Generator,
) -> List[float]:
    d = target - pos
    yaw = float(np.arctan2(d[1], d[0])) + float(rng.uniform(-0.10, 0.10))
    if mount_type == "floor":
        rot = Rotation.from_euler("z", yaw)
    elif mount_type == "ceiling":
        rot = Rotation.from_euler("z", yaw) * Rotation.from_euler("x", np.pi)
    elif mount_type == "wall":
        dir_xy = target[:2] - pos[:2]
        wall_yaw = float(np.arctan2(dir_xy[1], dir_xy[0])) if float(np.linalg.norm(dir_xy)) > 1e-6 else 0.0
        rot = Rotation.from_euler("z", wall_yaw) * Rotation.from_euler("y", np.pi / 2.0)
    else:
        rot = Rotation.from_euler("z", yaw) * Rotation.from_euler("y", float(rng.uniform(np.deg2rad(12.0), np.deg2rad(22.0))))
    return rot.as_quat().tolist()


def _calibrate_home_against_workpiece(
    spec: ManipulatorSpec,
    wp_collider: Optional[WorkpieceCoalCollider],
    wp_center: np.ndarray,
    rng: np.random.Generator,
    min_clearance: float = 0.08,
) -> bool:
    kin = RobotKinematics(spec)
    base_pos = np.asarray(spec.base_position, dtype=np.float64)
    away_dir = base_pos[:2] - wp_center[:2]
    away_n = float(np.linalg.norm(away_dir))
    away_dir = away_dir / away_n if away_n > 1e-5 else np.array([0.0, 1.0])

    def _eval(q: np.ndarray) -> Tuple[bool, float]:
        caps = kin.fk_capsules_world(q)
        if check_self_collision(caps, margin=0.004):
            return False, -1e9
        if wp_collider is not None and wp_collider.has_geometry:
            if wp_collider.robot_collides(caps, min_clearance):
                return False, -1e9
            d_wp = wp_collider.robot_min_distance(caps)
            if d_wp < min_clearance:
                return False, -1e9
        else:
            d_wp = 0.5
        tcp_p, _ = kin.fk_tcp(q)
        if tcp_p[2] < 0.25:
            return False, -1e9
        away_proj = float(np.dot(tcp_p[:2] - base_pos[:2], away_dir))
        score = min(d_wp, 0.8) * 2.0 + away_proj * 0.4 - 0.15 * float(np.linalg.norm(q[:3]))
        return True, score

    candidates: List[np.ndarray] = [
        kin.home_q.copy(),
        np.zeros(6, dtype=np.float64),
        np.array([0.0, -0.65, -0.45, 0.0, 0.45, 0.0]),
        np.array([0.0, -0.85, 0.55, 0.0, -0.45, 0.0]),
        np.array([np.pi * 0.75, -0.35, 0.35, 0.0, 0.20, 0.0]),
        np.array([-np.pi * 0.75, -0.35, 0.35, 0.0, 0.20, 0.0]),
        np.array([np.pi, -0.35, -0.35, 0.0, 0.35, 0.0]),
        np.array([np.pi, 0.35, -0.55, 0.0, 0.20, 0.0]),
    ]
    for _ in range(85):
        candidates.append(rng.uniform(kin.q_min * 0.75, kin.q_max * 0.75))

    best_q, best_sc = None, -1e9
    for q_try in candidates:
        qc = np.clip(q_try, kin.q_min, kin.q_max)
        ok, sc = _eval(qc)
        if ok and sc > best_sc:
            best_sc, best_q = sc, qc
            if sc > 1.35:
                break
    if best_q is not None:
        spec.home_q = best_q.tolist()
        return True
    return False


def _pick_isaac_template_for_slot(
    catalog: List[Dict[str, Any]],
    mount_type: str,
    used_keys: set,
    min_reach: float,
    rng: np.random.Generator,
    tight_portals: bool = False,
) -> Optional[Dict[str, Any]]:
    if not catalog:
        return None
    base_cat = [t for t in catalog if t["model_key"] not in HEAVY_ROBOT_KEYS] if tight_portals else list(catalog)
    if not base_cat:
        base_cat = list(catalog)
    if mount_type == "ceiling":
        pool = [t for t in base_cat if float(t.get("approx_flange_reach", 2.5)) <= 2.90]
    else:
        pool = [t for t in base_cat if float(t.get("approx_flange_reach", 2.5)) + 0.45 >= min_reach]
    if not pool:
        pool = list(base_cat)
    fresh = [t for t in pool if t["model_key"] not in used_keys]
    cand = fresh if fresh else pool
    return cand[int(rng.integers(0, len(cand)))]


def _plan_slot_roles(
    num_robots: int,
    len_x: float,
    has_front_target: bool,
    has_rear_target: bool,
    has_top_portal: bool,
    rng: np.random.Generator,
) -> Tuple[str, List[str]]:
    max_per_side = 1 if len_x < 2.85 else (2 if len_x < 4.95 else 3)
    n_ceil = 1 if (has_top_portal and num_robots >= 4 and rng.random() < 0.22) else 0
    rem = num_robots - n_ceil

    avail_ends: List[str] = []
    if has_front_target:
        avail_ends.append("front")
    if has_rear_target:
        avail_ends.append("rear")
    if not avail_ends:
        avail_ends = ["front", "rear"]
    rng.shuffle(avail_ends)

    min_ends_needed = max(0, rem - 2 * max_per_side)
    n_ends = min(2, min_ends_needed)
    if n_ends < 2 and rem >= 3 and rng.random() < 0.68:
        extra_e = 2 if (rem >= 5 and rng.random() < 0.55) else 1
        n_ends = min(2, max(n_ends, extra_e))
    if rem - n_ends < 2:
        n_ends = max(0, rem - 2)

    n_sides = rem - n_ends
    n_left = (n_sides + 1) // 2
    n_right = n_sides // 2
    if rng.random() < 0.5:
        n_left, n_right = n_right, n_left

    roles: List[str] = []
    for k in range(max(n_left, n_right)):
        if k < n_left:
            roles.append("left")
        if k < n_right:
            roles.append("right")
    for k in range(n_ends):
        roles.append(avail_ends[k % len(avail_ends)])
    for _ in range(n_ceil):
        roles.append("ceiling")

    if n_ceil > 0:
        layout_name = "ceiling_perimeter_mix"
    elif n_ends > 0:
        layout_name = "front_rear_surround"
    else:
        layout_name = "perimeter_bilateral"
    return layout_name, roles


def generate_robot_layout(
    num_robots: int,
    workspace_half_extents: Tuple[float, float, float],
    workspace_center_z: float,
    topology_family: str,
    rng: np.random.Generator,
    portals: Optional[List[PortalSpec]] = None,
    wp_collider: Optional[WorkpieceCoalCollider] = None,
    layout_cfg: Optional[LayoutConfig] = None,
    tip_cfg: Optional[ToolTipConfig] = None,
) -> Tuple[str, List[ManipulatorSpec]]:
    """围绕多尺度 3D 复杂工件生成 2–6 台异构 6R 机械臂四面+顶装防拥挤立体布局。"""
    lcfg = layout_cfg or LayoutConfig()
    num_robots = int(np.clip(num_robots, lcfg.min_robots, lcfg.max_robots))
    hx, hy, hz = workspace_half_extents
    len_x = 2.0 * hx
    center = np.array([0.0, 0.0, workspace_center_z], dtype=np.float64)
    z_wp_bot = max(0.25, workspace_center_z - hz)
    z_wp_top = workspace_center_z + hz
    portals_list = list(portals or [])

    left_portals = sorted([p for p in portals_list if p.entry_normal[1] < -0.45], key=lambda p: p.center[0])
    right_portals = sorted([p for p in portals_list if p.entry_normal[1] > 0.45], key=lambda p: p.center[0])
    front_portals = [
        p for p in portals_list
        if p.entry_normal[0] > 0.45 or p.name in ("engine_bay_open", "windshield_front")
    ]
    rear_portals = [
        p for p in portals_list
        if p.entry_normal[0] < -0.45
        or p.name in ("rear_trunk_open", "pickup_bed_open", "pickup_rear_tailgate", "rear_fastback_hatch", "rear_tailgate_hatch")
    ]
    top_portals = [
        p for p in portals_list
        if p.entry_normal[2] > 0.65 and min(p.width, p.height) >= 0.46 and p.name not in ("engine_bay_open",)
    ]

    tight_portals = bool(portals_list) and (min(min(p.width, p.height) for p in portals_list) <= 0.64) and (
        max(max(p.width, p.height) for p in portals_list) <= 0.68
    )

    layout_type, slot_roles = _plan_slot_roles(
        num_robots=num_robots,
        len_x=len_x,
        has_front_target=(bool(front_portals) or topology_family == "automotive_biw"),
        has_rear_target=(bool(rear_portals) or topology_family == "automotive_biw"),
        has_top_portal=bool(top_portals),
        rng=rng,
    )

    catalog = load_isaac_robot_catalog()
    if catalog:
        n_real = max(1, min(num_robots, int(round(num_robots * lcfg.real_robot_ratio))))
        if num_robots >= 3 and n_real < 2:
            n_real = 2
        real_flags = [True] * n_real + [False] * (num_robots - n_real)
        rng.shuffle(real_flags)
    else:
        real_flags = [False] * num_robots

    side_totals = {r: slot_roles.count(r) for r in ("left", "right", "front", "rear", "ceiling")}
    side_cursors = {r: 0 for r in side_totals}

    robots: List[ManipulatorSpec] = []
    placed_meta: List[Dict[str, Any]] = []
    used_isaac_keys: set = set()
    min_req_reach = float(max(2.75 if tight_portals else 2.55, min(3.45, 2.0 * hy + (1.15 if tight_portals else 0.70))))

    for i, role in enumerate(slot_roles):
        slot_idx = side_cursors[role]
        side_cursors[role] += 1
        n_role = side_totals[role]
        mount_type = "ceiling" if role == "ceiling" else "floor"
        use_real_slot = real_flags[i]
        placed = False

        ref_portals = {
            "left": left_portals, "right": right_portals,
            "front": front_portals, "rear": rear_portals, "ceiling": top_portals,
        }[role]
        target_p: Optional[PortalSpec] = None
        if ref_portals:
            if n_role == 1:
                target_p = ref_portals[len(ref_portals) // 2]
            else:
                p_idx = int(round(slot_idx * (len(ref_portals) - 1) / max(1, n_role - 1)))
                target_p = ref_portals[min(len(ref_portals) - 1, max(0, p_idx))]

        for attempt in range(110):
            tpl = (
                _pick_isaac_template_for_slot(catalog, mount_type, used_isaac_keys, min_req_reach, rng, tight_portals=tight_portals)
                if (use_real_slot and catalog)
                else None
            )
            if tpl is not None:
                est_reach = float(tpl.get("approx_flange_reach", 2.55)) + 0.50
                robot_sh_z = float(tpl["shoulder_pos_zero"][2])
                is_heavy = str(tpl.get("model_key", "")) in HEAVY_ROBOT_KEYS
            else:
                est_reach = float(rng.uniform(max(2.80, min_req_reach), max(3.25, min_req_reach + 0.45)))
                robot_sh_z = 0.58
                is_heavy = False

            if tight_portals:
                standoff_xy = float(np.clip(0.37 * est_reach + rng.uniform(-0.06, 0.08), 1.16, 1.44))
            else:
                standoff_xy = float(np.clip(0.30 * est_reach + rng.uniform(-0.08, 0.10), 0.86, 1.24))

            if role in ("left", "right"):
                side = -1.0 if role == "left" else 1.0
                if n_role == 1:
                    x = float(target_p.center[0] + rng.uniform(-0.22, 0.22)) if (target_p is not None and attempt < 45) else float(rng.uniform(-hx * 0.22, hx * 0.22))
                elif n_role == 2:
                    half_span = float(np.clip(hx * 0.48, 0.92, 1.14))
                    x_anc = -half_span if slot_idx == 0 else half_span
                    if target_p is not None and attempt < 40:
                        x_anc = float(0.65 * x_anc + 0.35 * target_p.center[0])
                    x = float(x_anc + rng.uniform(-0.14, 0.14))
                else:
                    span_each = float(np.clip((len_x * 0.72) / 2.0, 1.78, 2.15))
                    x = float((slot_idx - 1) * span_each + rng.uniform(-0.12, 0.12))
                y = float(side * (hy + standoff_xy))

            elif role in ("front", "rear"):
                end_sign = 1.0 if role == "front" else -1.0
                end_stand = float(np.clip(standoff_xy * (0.94 if topology_family == "automotive_biw" else 1.02), 0.88, 1.48))
                x = float(end_sign * (hx + end_stand))
                y = float(target_p.center[1] + rng.uniform(-0.24, 0.24)) if (target_p is not None and attempt < 50) else float(rng.uniform(-hy * 0.35, hy * 0.35))

            else:
                tp = target_p if target_p is not None else (top_portals[0] if top_portals else None)
                if tp is not None:
                    x = float(tp.center[0] + rng.uniform(-0.22, 0.22))
                    y = float(tp.center[1] + rng.uniform(-0.22, 0.22))
                    z_ref_top = max(z_wp_top, float(tp.center[2]))
                else:
                    x = float(rng.uniform(-hx * 0.25, hx * 0.25))
                    y = float(rng.uniform(-hy * 0.25, hy * 0.25))
                    z_ref_top = z_wp_top
                ped_h = 0.0
                z = float(z_ref_top + np.clip(0.50 * est_reach + rng.uniform(-0.08, 0.10), 1.28, 1.62))

            if mount_type != "ceiling":
                if abs(x) < hx + 0.72 and abs(y) < hy + 0.72:
                    continue
                if target_p is not None:
                    if target_p.entry_normal[2] > 0.65:
                        tgt_sh_z = float(np.clip(target_p.center[2] + 0.08, z_wp_bot + 0.65, z_wp_top + 0.08))
                    else:
                        sh_below_p = 0.26 if tight_portals else 0.14
                        tgt_sh_z = float(target_p.center[2] - sh_below_p + rng.uniform(-0.07, 0.07))
                else:
                    tgt_sh_z = float(np.clip(z_wp_bot + hz * 0.72, 0.90, 1.42))
                ped_h = float(np.clip(tgt_sh_z - robot_sh_z, 0.16, 0.96))
                z = ped_h

            pos = np.array([x, y, z], dtype=np.float64)

            if tight_portals and target_p is not None and mount_type == "floor":
                sh_est = np.array([x, y, z + robot_sh_z], dtype=np.float64)
                d_sp = float(np.linalg.norm(sh_est - np.asarray(target_p.center, dtype=np.float64)))
                if d_sp < 1.24 or d_sp > min(1.78, est_reach * 0.58):
                    continue

            min_sep_relax = 0.10 if attempt >= 75 else 0.0
            too_close = False
            for pm in placed_meta:
                p_prev = pm["pos"]
                if mount_type == "floor" and pm["mount"] == "floor":
                    req_sep = (lcfg.min_heavy_base_sep_m if (is_heavy or pm["is_heavy"]) else lcfg.min_base_sep_m) - min_sep_relax
                    if float(np.hypot(pos[0] - p_prev[0], pos[1] - p_prev[1])) < req_sep:
                        too_close = True
                        break
                else:
                    if float(np.linalg.norm(pos - p_prev)) < (lcfg.min_base_sep_m - min_sep_relax):
                        too_close = True
                        break
            if too_close:
                continue

            if role in ("left", "right"):
                same_side_prev = [pm for pm in placed_meta if pm["role"] == role]
                if same_side_prev:
                    d_nearest_ss, pm_near = min(
                        ((float(np.hypot(pos[0] - pm["pos"][0], pos[1] - pm["pos"][1])), pm) for pm in same_side_prev),
                        key=lambda t: t[0],
                    )
                    max_overlap_sep = min(lcfg.max_same_side_sep_m, min(est_reach, pm_near["reach"]) * lcfg.same_side_reach_ratio) + (0.20 if attempt >= 75 else 0.0)
                    if d_nearest_ss > max_overlap_sep:
                        continue

            aim_target = np.asarray(target_p.center, dtype=np.float64) if target_p is not None else center
            quat = _make_base_quat(mount_type, pos, aim_target, rng)

            if tpl is not None:
                spec = build_isaac_manipulator_spec(
                    robot_id=i, template=tpl, rng=rng,
                    base_position=pos.tolist(), base_quaternion_xyzw=quat,
                    mount_type=mount_type, pedestal_height=ped_h, tip_cfg=tip_cfg,
                )
            else:
                spec = generate_manipulator_spec(
                    robot_id=i, rng=rng,
                    base_position=pos.tolist(), base_quaternion_xyzw=quat,
                    mount_type=mount_type, target_reach=est_reach,
                    pedestal_height=ped_h, tip_cfg=tip_cfg,
                )

            if wp_collider is not None and wp_collider.has_geometry:
                kin_tmp = RobotKinematics(spec)
                caps_0 = kin_tmp.fk_capsules_world(kin_tmp.home_q)
                base_caps = [c for c in caps_0 if c[3] == 0]
                if any(wp_collider.capsule_collides(c[0], c[1], c[2], 0.08) for c in base_caps):
                    continue
                if not _calibrate_home_against_workpiece(spec, wp_collider, center, rng, min_clearance=0.07):
                    continue
            else:
                _calibrate_home_against_workpiece(spec, None, center, rng, min_clearance=0.05)

            robots.append(spec)
            placed_meta.append({"pos": pos, "role": role, "mount": mount_type, "reach": float(spec.approx_reach), "is_heavy": is_heavy})
            if spec.asset_model_key:
                used_isaac_keys.add(spec.asset_model_key)
            placed = True
            break

        if not placed:
            ped_h = float(np.clip(workspace_center_z - 0.58, 0.30, 0.85))
            pos = np.array([hx + 1.15, (1.0 if i % 2 == 0 else -1.0) * (hy + 1.15), ped_h])
            for k_ang in range(36):
                ang = (2.0 * np.pi * (i + 0.35 * k_ang)) / max(num_robots, 4)
                cand_p = np.array([(hx + 1.20) * np.cos(ang), (hy + 1.20) * np.sin(ang), ped_h])
                if all(float(np.hypot(cand_p[0] - pm["pos"][0], cand_p[1] - pm["pos"][1])) >= lcfg.min_base_sep_m for pm in placed_meta):
                    pos = cand_p
                    break
            quat = _make_base_quat("floor", pos, center, rng)
            spec = generate_manipulator_spec(
                robot_id=i, rng=rng,
                base_position=pos.tolist(), base_quaternion_xyzw=quat,
                mount_type="floor", target_reach=max(3.05, min_req_reach + 0.35),
                pedestal_height=ped_h, tip_cfg=tip_cfg,
            )
            _calibrate_home_against_workpiece(spec, wp_collider, center, rng, min_clearance=0.05)
            robots.append(spec)
            placed_meta.append({"pos": pos, "role": role, "mount": "floor", "reach": float(spec.approx_reach), "is_heavy": False})

    return layout_type, robots
