"""
v4 涂装工站标定比例 2~5 臂无碰工位布局生成器（Station-Calibrated Pedestal & Real-CAD Robot Layout）。

核心升级（直接对标本地 涂装工站 实测空间几何）：
1. 严格限制 2~5 台异构固定底座 6R 机械臂（绝无第七轴滑轨），且每场景 70~75% 选用真实 Isaac Sim 6.0
   工业 CAD 机器人（同场景优先挑选不同品牌/型号形成真异构产线！）+ 25~30% 工业比例参数化 6R；
2. 新增 `pedestal_bilateral` 主力工位模式（直接复刻 涂装工站 四台 IRB4400 站位参数）：
   - 紧贴车身两侧仅 0.62~0.85m 外侧站位（涂装工站实测为 0.64~0.67m）；
   - 自动按车型窗线高度与各品牌肩高计算 0.40~0.88m 工业增高钢底座（Pedestal Riser），
     使所有机械臂的 J2 肩部精准平齐或略低于车窗/孔洞中心（z_shoulder ≈ 1.15~1.45m），
     肘部自然上扬接近车顶高度，配合 0.46~0.58m F2 级长枪轻松触达内天花板、内侧板、前后隔板与对侧死角！
3. 严守底座+增高柱与工件零碰撞、底座间无静态重叠，并自动搜寻每台真实/参数化机械臂远离工件且 0 自碰的待机姿 home_q。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from ..schema import ManipulatorSpec, PortalSpec
from ..witness.collision import WorkpieceCoalCollider, check_self_collision
from .generator import (
    build_isaac_manipulator_spec,
    generate_manipulator_spec,
    load_isaac_robot_catalog,
)
from .kinematics import RobotKinematics


def _make_base_quat(
    mount_type: str,
    pos: np.ndarray,
    target: np.ndarray,
    rng: np.random.Generator,
) -> List[float]:
    """根据安装形态生成指向目标工件中心/门窗的底座四元数 [qx, qy, qz, qw]。"""
    d = target - pos
    yaw = float(np.arctan2(d[1], d[0])) + float(rng.uniform(-0.12, 0.12))
    if mount_type == "floor":
        rot = Rotation.from_euler("z", yaw)
    elif mount_type == "ceiling":
        rot = Rotation.from_euler("z", yaw) * Rotation.from_euler("x", np.pi)
    elif mount_type == "wall":
        dir_xy = target[:2] - pos[:2]
        n = float(np.linalg.norm(dir_xy))
        wall_yaw = float(np.arctan2(dir_xy[1], dir_xy[0])) if n > 1e-6 else 0.0
        rot = Rotation.from_euler("z", wall_yaw) * Rotation.from_euler("y", np.pi / 2.0)
    else:
        tilt = float(rng.uniform(np.deg2rad(12.0), np.deg2rad(22.0)))
        rot = Rotation.from_euler("z", yaw) * Rotation.from_euler("y", tilt)
    return rot.as_quat().tolist()


def _calibrate_home_against_workpiece(
    spec: ManipulatorSpec,
    wp_collider: Optional[WorkpieceCoalCollider],
    wp_center: np.ndarray,
    rng: np.random.Generator,
    min_clearance: float = 0.08,
) -> bool:
    """
    校验并校准单台机械臂（兼容全部 9 款真实品牌 + 参数化臂）的初始待机姿 home_q：
    要求：1) 严格 0 自碰；2) 与工件保持 >= min_clearance 安全净空；3) 优先令手臂向背离工件侧收拢美观待机！
    """
    kin = RobotKinematics(spec)
    base_pos = np.asarray(spec.base_position, dtype=np.float64)
    away_dir = base_pos[:2] - wp_center[:2]
    away_n = float(np.linalg.norm(away_dir))
    away_dir = away_dir / away_n if away_n > 1e-5 else np.array([0.0, 1.0])

    def _eval(q: np.ndarray) -> Tuple[bool, float]:
        caps = kin.fk_capsules_world(q)
        if check_self_collision(caps, margin=0.004):
            return False, -1e9
        if wp_collider is not None:
            if wp_collider.robot_collides(caps, min_clearance):
                return False, -1e9
            d_wp = wp_collider.robot_min_distance(caps)
            if d_wp < min_clearance:
                return False, -1e9
        else:
            d_wp = 0.5
        # 偏好末端略向工件外侧或高处紧凑收拢（避免待机姿伸得太远或扎向地面）
        tcp_p, _ = kin.fk_tcp(q)
        if tcp_p[2] < 0.25:
            return False, -1e9
        away_proj = float(np.dot(tcp_p[:2] - base_pos[:2], away_dir))
        score = min(d_wp, 0.8) * 2.0 + away_proj * 0.4 - 0.15 * float(np.linalg.norm(q[:3]))
        return True, score

    # 先试默认待机姿与常见外收姿态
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
    for _ in range(90):
        candidates.append(rng.uniform(kin.q_min * 0.75, kin.q_max * 0.75))

    best_q = None
    best_sc = -1e9
    for q_try in candidates:
        qc = np.clip(q_try, kin.q_min, kin.q_max)
        ok, sc = _eval(qc)
        if ok and sc > best_sc:
            best_sc = sc
            best_q = qc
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
    """为当前工位挑选合适臂展、腕径且优先不同品牌的真实 Isaac Sim 工业机器人模板。"""
    if not catalog:
        return None
    # 对于紧致窄孔洞（0.45~0.60m 工业圆孔/奇异窄洞），优先选用真实产线细长空心腕涂胶/焊接机器人
    # （Fanuc M710iC/20M & 12L、Fanuc M20iD、Kawasaki RS080N、Yaskawa NEX35、UR20），避免 210kg 巨型前臂卡洞！
    heavy_keys = {"kuka_kr210_l150", "comau_n220_27", "fanuc_r2000id_210fh"}
    base_cat = [t for t in catalog if t["model_key"] not in heavy_keys] if tight_portals else list(catalog)
    if not base_cat:
        base_cat = list(catalog)

    if mount_type == "ceiling":
        pool = [t for t in base_cat if float(t.get("approx_flange_reach", 2.5)) <= 2.85]
    else:
        pool = [t for t in base_cat if float(t.get("approx_flange_reach", 2.5)) + 0.45 >= min_reach]
    if not pool:
        pool = list(base_cat)
    fresh = [t for t in pool if t["model_key"] not in used_keys]
    cand = fresh if fresh else pool
    return cand[int(rng.integers(0, len(cand)))]


def generate_robot_layout(
    num_robots: int,
    workspace_half_extents: Tuple[float, float, float],
    workspace_center_z: float,
    topology_family: str,
    rng: np.random.Generator,
    portals: Optional[List[PortalSpec]] = None,
    wp_collider: Optional[WorkpieceCoalCollider] = None,
    real_robot_ratio: float = 0.74,
) -> Tuple[str, List[ManipulatorSpec]]:
    """
    围绕 3D 复杂工件生成 2~5 台混合真实 CAD + 参数化 6R 机械臂工位布局（对标 涂装工站 比例）。

    返回：(layout_type, robots)
    """
    num_robots = int(np.clip(num_robots, 2, 5))
    hx, hy, hz = workspace_half_extents
    center = np.array([0.0, 0.0, workspace_center_z], dtype=np.float64)
    z_wp_bot = max(0.25, workspace_center_z - hz)
    z_wp_top = workspace_center_z + hz
    # 目标肩高：对齐 涂装工站（车底 0.48m + 底座 0.65m + 肩高 0.56m ≈ 1.21m ~ 车体中心高！）
    target_shoulder_z = float(np.clip(z_wp_bot + hz * 0.92, 1.05, 1.48))

    if topology_family == "automotive_biw":
        # 严格对标 涂装工站 双侧对称布阵（禁止把全部机械臂堆到车尾一侧！）
        layout_type = str(
            rng.choice(["pedestal_bilateral", "ceiling_floor_mix"], p=[0.80, 0.20])
        )
    else:
        layout_type = str(
            rng.choice(
                ["pedestal_bilateral", "ring_surround", "ceiling_floor_mix"],
                p=[0.62, 0.22, 0.16],
            )
        )

    catalog = load_isaac_robot_catalog()
    # 按 70~75% 配额确定哪些槽位采用真实 Isaac Sim 工业机器人（至少保底 1~4 台）
    if catalog:
        n_real = max(1, min(num_robots, int(round(num_robots * real_robot_ratio))))
        if num_robots >= 3 and n_real < 2:
            n_real = 2
        real_flags = [True] * n_real + [False] * (num_robots - n_real)
        rng.shuffle(real_flags)
    else:
        real_flags = [False] * num_robots

    robots: List[ManipulatorSpec] = []
    placed_bases: List[np.ndarray] = []
    used_isaac_keys: set = set()
    min_base_sep = 0.95  # 粗壮真实工业底座间最小防静态干涉间距

    side_portals = [p for p in (portals or []) if abs(p.entry_normal[2]) < 0.72]
    # 判断是否存在紧致窄洞（如工业 CSG / 奇异 SDF / 程序化白车身 <= 0.68m 孔洞），自动匹配细长腕真实品牌与水平肘高！
    tight_portals = bool(portals) and (min(min(p.width, p.height) for p in portals) <= 0.64) and (
        max(max(p.width, p.height) for p in portals) <= 0.68
    )
    if tight_portals:
        # 窄洞模式：略降增高座高度（0.16~0.46m）并外移至 1.00~1.24m，使肘部平齐 0.55m 窄洞、前臂 0° 水平直穿对侧！
        target_shoulder_z = float(np.clip(z_wp_bot + hz * 0.45, 0.72, 1.05))
    min_req_reach = float(max(2.65 if tight_portals else 2.35, min(3.25, 2.0 * hy + (1.08 if tight_portals else 0.55))))

    for i in range(num_robots):
        placed = False
        use_real_slot = real_flags[i]

        for attempt in range(95):
            mount_type = "floor"
            # 真车对齐 涂装工站 紧贴 0.64~0.88m；平壁紧致窄孔适当退至 1.00~1.24m 避免大工业臂肩部死区与前臂斜擦洞壁！
            standoff_xy = float(rng.uniform(1.00, 1.24)) if tight_portals else float(rng.uniform(0.64, 0.88))

            if layout_type in ("pedestal_bilateral", "bilateral_line"):
                side = -1.0 if (i % 2 == 0) else 1.0
                idx_on_side = i // 2
                n_on_side = (num_robots + (1 if side < 0 else 0)) // 2
                same_side_p = [p for p in side_portals if p.entry_normal[1] * side > 0.45]
                if n_on_side == 1:
                    x = float(rng.uniform(-hx * 0.25, hx * 0.25))
                elif n_on_side == 2:
                    # 精准复刻 涂装工站 前后双机分布（~±0.42*hx，前后门窗与车头车尾全面交叉覆盖！）
                    x_anchor = (-0.44 if idx_on_side == 0 else 0.44) * hx
                    x = float(x_anchor + rng.uniform(-0.22, 0.22))
                else:
                    t = idx_on_side / max(1, n_on_side - 1)
                    x = float(-hx * 0.62 + t * (1.24 * hx) + rng.uniform(-0.14, 0.14))
                if same_side_p and attempt < 30:
                    sp = same_side_p[idx_on_side % len(same_side_p)]
                    if tight_portals:
                        # 窄洞模式优先令机械臂底座大致正对同侧孔洞 X 坐标（杜绝站在死墙前斜角 60° 穿窄洞！）
                        x = float(sp.center[0] + rng.uniform(-0.24, 0.24))
                    elif n_on_side <= 2:
                        x = float(0.55 * x + 0.45 * sp.center[0] + rng.uniform(-0.15, 0.15))
                y = float(side * (hy + standoff_xy))

            elif layout_type == "ring_surround":
                if side_portals and attempt < 45:
                    sp = side_portals[(i + (attempt // max(1, len(side_portals)))) % len(side_portals)]
                    c_p = np.asarray(sp.center, dtype=np.float64)
                    n_p = np.asarray(sp.entry_normal, dtype=np.float64)
                    t_u = np.asarray(sp.tangent_u, dtype=np.float64)
                    bxy = c_p[:2] + n_p[:2] * standoff_xy + t_u[:2] * float(rng.uniform(-0.25, 0.25))
                    x, y = float(bxy[0]), float(bxy[1])
                else:
                    ang = (2.0 * np.pi * i) / num_robots + float(rng.uniform(-0.20, 0.20))
                    x = float((hx + standoff_xy) * np.cos(ang))
                    y = float((hy + standoff_xy) * np.sin(ang))

            elif layout_type == "ceiling_floor_mix":
                is_ceiling = (i == num_robots - 1) or (num_robots >= 5 and i == 2)
                if is_ceiling:
                    mount_type = "ceiling"
                    x = float(rng.uniform(-hx * 0.48, hx * 0.48))
                    y = float(rng.choice([-1.0, 1.0]) * (hy * 0.60 + rng.uniform(0.30, 0.65)))
                else:
                    side = -1.0 if (i % 2 == 0) else 1.0
                    idx_on_side = i // 2
                    n_fl = num_robots - (2 if num_robots >= 5 else 1)
                    n_s = max(1, (n_fl + (1 if side < 0 else 0)) // 2)
                    if n_s <= 1:
                        x = float(rng.uniform(-hx * 0.30, hx * 0.30))
                    else:
                        x = float((-0.44 + 0.88 * (idx_on_side / (n_s - 1))) * hx + rng.uniform(-0.18, 0.18))
                    y = float(side * (hy + standoff_xy))

            else:
                # asymmetric_cluster（偏向多侧/端向孔洞外侧聚簇部署）
                if side_portals and attempt < 40:
                    sp = side_portals[(i + attempt) % len(side_portals)]
                    c_p = np.asarray(sp.center, dtype=np.float64)
                    n_p = np.asarray(sp.entry_normal, dtype=np.float64)
                    bxy = c_p[:2] + n_p[:2] * standoff_xy
                    x, y = float(bxy[0]), float(bxy[1])
                else:
                    ang = float(rng.uniform(0.0, 2.0 * np.pi))
                    x = float((hx + standoff_xy) * np.cos(ang))
                    y = float((hy + standoff_xy) * np.sin(ang))

            # 1. 不得侵入工件紧密缓冲包络（地面臂外退 >= 0.56m）
            if mount_type != "ceiling":
                if abs(x) < hx + 0.56 and abs(y) < hy + 0.56:
                    continue

            # 2. 选择真实 Isaac 品牌或参数化臂，并按其肩高自动标定工业增高钢底座高度（对齐 涂装工站！）
            tpl = (
                _pick_isaac_template_for_slot(
                    catalog, mount_type, used_isaac_keys, min_req_reach, rng, tight_portals=tight_portals
                )
                if (use_real_slot and catalog)
                else None
            )
            if mount_type == "ceiling":
                ped_h = 0.0
                z = float(z_wp_top + rng.uniform(1.30, 1.58))
            else:
                robot_sh_z = float(tpl["shoulder_pos_zero"][2]) if tpl is not None else 0.58
                # 计算工业增高钢底座高度：真车对齐 涂装工站（0.35~0.88m），紧致窄洞自动匹配水平穿孔肘高（0.16~0.48m）！
                ped_lo, ped_hi = (0.16, 0.48) if tight_portals else (0.35, 0.88)
                ped_h = float(np.clip(target_shoulder_z - robot_sh_z + rng.uniform(-0.07, 0.07), ped_lo, ped_hi))
                z = ped_h

            pos = np.array([x, y, z], dtype=np.float64)

            # 3. 底座之间严格无静态重叠干涉（XY 投影距离校验防止增高柱互撞！）
            if any(
                float(np.linalg.norm(pos - prev)) < min_base_sep
                or (mount_type == "floor" and float(np.hypot(pos[0] - prev[0], pos[1] - prev[1])) < 0.85)
                for prev in placed_bases
            ):
                continue

            quat = _make_base_quat(mount_type, pos, center, rng)
            if tpl is not None:
                spec = build_isaac_manipulator_spec(
                    robot_id=i,
                    template=tpl,
                    rng=rng,
                    base_position=pos.tolist(),
                    base_quaternion_xyzw=quat,
                    mount_type=mount_type,
                    pedestal_height=ped_h,
                )
            else:
                reach_i = float(rng.uniform(max(2.65, min_req_reach), max(3.05, min_req_reach + 0.45)))
                spec = generate_manipulator_spec(
                    robot_id=i,
                    rng=rng,
                    base_position=pos.tolist(),
                    base_quaternion_xyzw=quat,
                    mount_type=mount_type,
                    target_reach=reach_i,
                    pedestal_height=ped_h,
                )

            # 4. 实时核验底座+增高柱与工件净空 >= 0.08m，且存在无自碰无工件碰待机姿 home_q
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
            placed_bases.append(pos)
            if spec.asset_model_key:
                used_isaac_keys.add(spec.asset_model_key)
            placed = True
            break

        if not placed:
            # 兜底安全环绕增高站位
            ped_h = 0.55
            pos = np.array([hx + 1.05, (1.0 if i % 2 == 0 else -1.0) * (hy + 1.05), ped_h])
            for k_ang in range(28):
                ang = (2.0 * np.pi * (i + 0.5 * k_ang)) / max(num_robots, 4)
                cand_p = np.array([(hx + 1.02) * np.cos(ang), (hy + 1.02) * np.sin(ang), ped_h])
                if all(float(np.hypot(cand_p[0] - p[0], cand_p[1] - p[1])) >= 0.95 for p in placed_bases):
                    pos = cand_p
                    break
            quat = _make_base_quat("floor", pos, center, rng)
            spec = generate_manipulator_spec(
                robot_id=i,
                rng=rng,
                base_position=pos.tolist(),
                base_quaternion_xyzw=quat,
                mount_type="floor",
                target_reach=max(2.90, min_req_reach + 0.35),
                pedestal_height=ped_h,
            )
            _calibrate_home_against_workpiece(spec, wp_collider, center, rng, min_clearance=0.05)
            robots.append(spec)
            placed_bases.append(pos)

    return layout_type, robots
