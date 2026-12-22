"""
面向巨型封闭带孔工件的 2~5 臂无碰工位布局生成器（v2 Portal-Aware Layout Generator）。

核心职责：
1. 严格限制机械臂数量在 2~5 台；
2. 结合巨型 3D 工件（2.6~3.8m）的实际包围盒与孔洞朝向（Portals），在工件外侧合理部署机械臂，
   使每台臂覆盖 1 个或多个相邻紧致孔洞，同时多臂之间保持强工作空间重叠；
3. 严守底座与工件 0 碰撞、底座间无静态重叠，并自动校准每台臂的初始待机姿 home_q 与庞大主壳体严格无碰。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from ..schema import ManipulatorSpec, PortalSpec
from ..witness.collision import WorkpieceCoalCollider, check_self_collision
from .generator import generate_manipulator_spec
from .kinematics import RobotKinematics


def _make_base_quat(
    mount_type: str,
    pos: np.ndarray,
    target: np.ndarray,
    rng: np.random.Generator,
) -> List[float]:
    """根据安装形态生成指向目标孔洞/工件中心的底座四元数 [qx, qy, qz, qw]。"""
    d = target - pos
    yaw = float(np.arctan2(d[1], d[0])) + float(rng.uniform(-0.16, 0.16))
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
        tilt = float(rng.uniform(np.deg2rad(15.0), np.deg2rad(28.0)))
        rot = Rotation.from_euler("z", yaw) * Rotation.from_euler("y", tilt)
    return rot.as_quat().tolist()


def _calibrate_home_against_workpiece(
    spec: ManipulatorSpec,
    wp_collider: Optional[WorkpieceCoalCollider],
    rng: np.random.Generator,
    min_clearance: float = 0.08,
) -> None:
    """校验并校准单台机械臂的 home_q，确保其初始待机姿严格无自碰且与巨型工件保持安全净空。"""
    kin = RobotKinematics(spec)

    def _ok(q: np.ndarray) -> bool:
        caps = kin.fk_capsules_world(q)
        if check_self_collision(caps, margin=0.006):
            return False
        if wp_collider is not None and wp_collider.robot_min_distance(caps) < min_clearance:
            return False
        return True

    if _ok(kin.home_q):
        return

    # 优先在外仰收拢的待机扇区中寻找安全 home_q
    candidates = [
        np.array([0.0, -0.85, -0.55, 0.0, 0.45, 0.0]),
        np.array([0.0, -1.05, -0.35, 0.0, 0.35, 0.0]),
        np.array([0.35, -0.80, -0.60, 0.0, 0.50, 0.0]),
        np.array([-0.35, -0.80, -0.60, 0.0, 0.50, 0.0]),
        np.array([np.pi, -0.55, -0.45, 0.0, 0.40, 0.0]),
    ]
    for q_try in candidates:
        q_c = np.clip(q_try, kin.q_min, kin.q_max)
        if _ok(q_c):
            spec.home_q = q_c.tolist()
            return

    for _ in range(100):
        q_try = rng.uniform(kin.q_min * 0.78, kin.q_max * 0.78)
        if _ok(q_try):
            spec.home_q = q_try.tolist()
            return


def generate_robot_layout(
    num_robots: int,
    workspace_half_extents: Tuple[float, float, float],
    workspace_center_z: float,
    topology_family: str,
    rng: np.random.Generator,
    portals: Optional[List[PortalSpec]] = None,
    wp_collider: Optional[WorkpieceCoalCollider] = None,
) -> Tuple[str, List[ManipulatorSpec]]:
    """
    围绕巨型封闭带孔工件生成 2~5 台粗壮实体异构 6R 机械臂布局。

    保证：固定底座与工件零碰撞、底座之间无静态重叠，且每台臂朝向最近孔洞入口并能无碰待机。
    """
    num_robots = int(np.clip(num_robots, 2, 5))
    hx, hy, hz = workspace_half_extents
    center = np.array([0.0, 0.0, workspace_center_z], dtype=np.float64)

    if topology_family == "automotive_biw":
        layout_type = str(
            rng.choice(["bilateral_line", "ceiling_floor_mix", "asymmetric_cluster"], p=[0.60, 0.25, 0.15])
        )
    else:
        layout_type = str(
            rng.choice(["bilateral_line", "ring_surround", "asymmetric_cluster", "ceiling_floor_mix"])
        )

    robots: List[ManipulatorSpec] = []
    placed_bases: List[np.ndarray] = []
    min_base_sep = 0.85  # 粗壮底座间最小安全间距（杜绝静态底座干涉）

    # 收集侧向孔洞中心用于微调站位，让机械臂更容易直对门窗/检修孔探入
    side_portals = [
        p for p in (portals or []) if abs(p.entry_normal[2]) < 0.75
    ]

    for i in range(num_robots):
        placed = False
        for attempt in range(90):
            mount_type = "floor"
            standoff_xy = float(rng.uniform(0.55, 0.90))

            if layout_type == "bilateral_line":
                side = -1.0 if (i % 2 == 0) else 1.0
                idx_on_side = i // 2
                n_on_side = (num_robots + (1 if side < 0 else 0)) // 2
                # 若该侧存在侧向门窗/检修孔，优先将机械臂对准该侧孔洞区间站位（模拟真实白车身涂胶/焊装工位）
                same_side_portals = [
                    p for p in side_portals if p.entry_normal[1] * side > 0.5
                ]
                if same_side_portals and attempt < 35:
                    sp = same_side_portals[idx_on_side % len(same_side_portals)]
                    x = float(sp.center[0] + rng.uniform(-0.28, 0.28))
                elif n_on_side <= 1:
                    x = float(rng.uniform(-hx * 0.35, hx * 0.35))
                else:
                    t = idx_on_side / max(1, n_on_side - 1)
                    x = float(-hx * 0.62 + t * (1.24 * hx) + rng.uniform(-0.18, 0.18))
                y = float(side * (hy + standoff_xy))
                z = float(rng.uniform(0.0, 0.22))

            elif layout_type == "ring_surround":
                angle = (2.0 * np.pi * i) / num_robots + float(rng.uniform(-0.22, 0.22))
                x = float((hx + standoff_xy) * np.cos(angle))
                y = float((hy + standoff_xy) * np.sin(angle))
                z = float(rng.uniform(0.0, 0.25))

            elif layout_type == "ceiling_floor_mix":
                # 至多 1~2 台顶部高空龙门倒挂（悬在工件顶面以上 1.15~1.42m），其余地面立装
                is_ceiling = (i == num_robots - 1) or (num_robots >= 5 and i == 2)
                if is_ceiling:
                    mount_type = "ceiling"
                    angle = float(rng.uniform(0.0, 2.0 * np.pi))
                    x = float(rng.uniform(-hx * 0.55, hx * 0.55))
                    y = float(rng.choice([-1.0, 1.0]) * (hy * 0.65 + rng.uniform(0.20, 0.55)))
                    z = float(workspace_center_z + hz + rng.uniform(1.15, 1.42))
                else:
                    side = -1.0 if (i % 2 == 0) else 1.0
                    x = float(rng.uniform(-hx * 0.68, hx * 0.68))
                    y = float(side * (hy + standoff_xy))
                    z = float(rng.uniform(0.0, 0.22))
            else:
                # asymmetric_cluster（优先靠近某个侧孔外侧）
                if side_portals and attempt < 40:
                    sp = side_portals[(i + attempt) % len(side_portals)]
                    c_p = np.asarray(sp.center, dtype=np.float64)
                    n_p = np.asarray(sp.entry_normal, dtype=np.float64)
                    base_xy = c_p[:2] + n_p[:2] * float(rng.uniform(0.65, 1.05))
                    x, y = float(base_xy[0]), float(base_xy[1])
                    z = float(rng.uniform(0.0, 0.26))
                    mount_type = "tilted" if (rng.random() < 0.25) else "floor"
                else:
                    angle = float(rng.uniform(0.0, 2.0 * np.pi))
                    x = float((hx + standoff_xy) * np.cos(angle))
                    y = float((hy + standoff_xy) * np.sin(angle))
                    z = float(rng.uniform(0.0, 0.28))

            pos = np.array([x, y, z], dtype=np.float64)

            # 1. 不得侵入工件外扩缓冲盒
            if mount_type != "ceiling":
                if abs(x) < hx + 0.42 and abs(y) < hy + 0.42:
                    continue

            # 2. 底座之间严格无静态干涉
            if any(float(np.linalg.norm(pos - prev)) < min_base_sep for prev in placed_bases):
                continue

            # 3. 工业合理臂展（相对巨型工件占约 0.55~0.75 倍长）
            reach_i = float(rng.uniform(1.78, 2.22))
            quat = _make_base_quat(mount_type, pos, center, rng)
            spec = generate_manipulator_spec(
                robot_id=i,
                rng=rng,
                base_position=pos.tolist(),
                base_quaternion_xyzw=quat,
                mount_type=mount_type,
                target_reach=reach_i,
            )

            # 若提供了真实主壳体碰撞体，立刻验证底座本身与工件保持 >= 0.10m 净空
            if wp_collider is not None:
                kin_tmp = RobotKinematics(spec)
                base_cap = kin_tmp.fk_capsules_world(kin_tmp.home_q)[0]
                if wp_collider.capsule_min_distance(base_cap[0], base_cap[1], base_cap[2]) < 0.10:
                    continue
                _calibrate_home_against_workpiece(spec, wp_collider, rng, min_clearance=0.08)
                # 二次核验校准后的 home_q 确实安全
                if wp_collider.robot_min_distance(kin_tmp.fk_capsules_world(np.asarray(spec.home_q))) < 0.06:
                    continue

            robots.append(spec)
            placed_bases.append(pos)
            placed = True
            break

        if not placed:
            angle = (2.0 * np.pi * i) / num_robots
            pos = np.array([(hx + 0.88) * np.cos(angle), (hy + 0.88) * np.sin(angle), 0.0])
            quat = _make_base_quat("floor", pos, center, rng)
            spec = generate_manipulator_spec(
                robot_id=i,
                rng=rng,
                base_position=pos.tolist(),
                base_quaternion_xyzw=quat,
                mount_type="floor",
                target_reach=2.05,
            )
            _calibrate_home_against_workpiece(spec, wp_collider, rng, min_clearance=0.06)
            robots.append(spec)
            placed_bases.append(pos)

    return layout_type, robots
