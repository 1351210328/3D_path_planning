"""
多形态机械臂工位布局生成器（Multi-Robot Cell Layout Generator）。

支持 5 类工业与通用空间站位模式：
- bilateral_line: 类汽车涂装/焊接产线的双侧多机排布；
- ring_surround: 环形/多边形包围排布；
- asymmetric_cluster: 非对称方位与高低错台排布；
- ceiling_floor_mix: 地面立装 + 顶部龙门倒挂混合立体围合；
- wall_tilted_mix: 地面立装 + 侧壁挂装/斜台底座混合排布。

自动校验底座间防干涉以及多臂工作空间在核心工件区的重叠度。
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from ..schema import ManipulatorSpec
from .generator import generate_manipulator_spec


def _yaw_towards_origin(pos: np.ndarray, target: np.ndarray) -> float:
    """计算使底座 +X 朝向目标中心点的偏航角（rad）。"""
    d = target - pos
    return float(np.arctan2(d[1], d[0]))


def _make_base_quat(mount_type: str, pos: np.ndarray, center: np.ndarray, rng: np.random.Generator) -> List[float]:
    """根据安装方式生成指向工作区中心的合理底座四元数 [qx, qy, qz, qw]。"""
    yaw = _yaw_towards_origin(pos, center) + float(rng.uniform(-0.22, 0.22))
    if mount_type == "floor":
        rot = Rotation.from_euler("z", yaw)
    elif mount_type == "ceiling":
        # 顶置倒挂：绕 X 翻转 180 度使局部 +Z 朝下指向工作区
        rot = Rotation.from_euler("z", yaw) * Rotation.from_euler("x", np.pi)
    elif mount_type == "wall":
        # 侧壁水平挂装：局部 +Z 朝向中心点水平方向
        dir_xy = center[:2] - pos[:2]
        n = float(np.linalg.norm(dir_xy))
        if n < 1e-6:
            dir_xy = np.array([1.0, 0.0])
        else:
            dir_xy /= n
        wall_yaw = float(np.arctan2(dir_xy[1], dir_xy[0]))
        rot = Rotation.from_euler("z", wall_yaw) * Rotation.from_euler("y", np.pi / 2.0)
    else:
        # tilted：斜台安装（绕局部 Y 前倾 20~35 度）
        tilt = float(rng.uniform(np.deg2rad(18.0), np.deg2rad(35.0)))
        rot = Rotation.from_euler("z", yaw) * Rotation.from_euler("y", tilt)
    return rot.as_quat().tolist()


def generate_robot_layout(
    num_robots: int,
    workspace_half_extents: Tuple[float, float, float],
    workspace_center_z: float,
    topology_family: str,
    rng: np.random.Generator,
) -> Tuple[str, List[ManipulatorSpec]]:
    """
    为场景生成 N 台异构 6 轴串联臂及无干涉、强重叠的空间工位布局。

    参数：
        num_robots: 机械臂数量（2~8）。
        workspace_half_extents: 目标工件核心区半包络 (hx, hy, hz)（m）。
        workspace_center_z: 目标工件中心高度（m）。
        topology_family: 拓扑谱系（汽车谱系偏向双侧/混合产线，其他谱系全随机）。
        rng: 随机数生成器。

    返回：
        (layout_type, robots_list)
    """
    hx, hy, hz = workspace_half_extents
    center = np.array([0.0, 0.0, workspace_center_z], dtype=np.float64)

    if topology_family == "automotive_biw":
        layout_type = str(
            rng.choice(
                ["bilateral_line", "ceiling_floor_mix", "asymmetric_cluster"],
                p=[0.60, 0.25, 0.15],
            )
        )
    else:
        layout_type = str(
            rng.choice(
                [
                    "bilateral_line",
                    "ring_surround",
                    "asymmetric_cluster",
                    "ceiling_floor_mix",
                    "wall_tilted_mix",
                ]
            )
        )

    robots: List[ManipulatorSpec] = []
    placed_bases: List[np.ndarray] = []
    min_base_sep = 0.62  # 任意两台底座最小间距（m）

    # 根据工作区尺寸自适应机械臂臂展区间，保证强工作空间重叠
    diag_xy = float(np.hypot(hx, hy))
    base_reach_low = float(np.clip(diag_xy * 0.95 + 0.55, 1.35, 1.95))
    base_reach_high = float(np.clip(diag_xy * 1.25 + 0.85, 1.85, 2.55))

    for i in range(num_robots):
        placed = False
        for attempt in range(80):
            mount_type = "floor"
            if layout_type == "bilateral_line":
                side = -1.0 if (i % 2 == 0) else 1.0
                idx_on_side = i // 2
                n_on_side = (num_robots + (1 if side < 0 else 0)) // 2
                if n_on_side <= 1:
                    x = float(rng.uniform(-hx * 0.45, hx * 0.45))
                else:
                    t = idx_on_side / max(1, n_on_side - 1)
                    x = float(-hx * 0.85 + t * (1.70 * hx) + rng.uniform(-0.18, 0.18))
                y = float(side * (hy + rng.uniform(0.55, 0.92)))
                z = float(rng.uniform(0.0, 0.30))
                if attempt > 30:
                    y *= 1.05

            elif layout_type == "ring_surround":
                base_angle = (2.0 * np.pi * i) / num_robots + float(rng.uniform(-0.28, 0.28))
                rx = hx + float(rng.uniform(0.55, 0.95))
                ry = hy + float(rng.uniform(0.55, 0.95))
                x = float(rx * np.cos(base_angle))
                y = float(ry * np.sin(base_angle))
                z = float(rng.uniform(0.0, 0.35))

            elif layout_type == "ceiling_floor_mix":
                # 约 30%~45% 顶部龙门倒挂，其余地面立装
                is_ceiling = (i % 3 == 2) or (num_robots == 2 and i == 1 and rng.random() < 0.5)
                if is_ceiling:
                    mount_type = "ceiling"
                    angle = float(rng.uniform(0.0, 2.0 * np.pi))
                    # 龙门倒挂臂挂在工件外侧上方（避免待机垂直插进工件正中央）
                    r_xy = float(rng.uniform(max(0.55, min(hx, hy) * 0.65), max(hx, hy) + 0.55))
                    x = float(r_xy * np.cos(angle))
                    y = float(r_xy * np.sin(angle))
                    z = float(workspace_center_z + hz + rng.uniform(1.08, 1.38))
                else:
                    mount_type = "floor"
                    angle = (2.0 * np.pi * i) / max(1, num_robots) + float(rng.uniform(-0.35, 0.35))
                    x = float((hx + rng.uniform(0.55, 0.95)) * np.cos(angle))
                    y = float((hy + rng.uniform(0.55, 0.95)) * np.sin(angle))
                    z = float(rng.uniform(0.0, 0.28))

            elif layout_type == "wall_tilted_mix":
                role = i % 3
                angle = (2.0 * np.pi * i) / num_robots + float(rng.uniform(-0.30, 0.30))
                if role == 1:
                    mount_type = "wall"
                    x = float((hx + rng.uniform(0.68, 1.05)) * np.cos(angle))
                    y = float((hy + rng.uniform(0.68, 1.05)) * np.sin(angle))
                    z = float(workspace_center_z + rng.uniform(-0.15, hz * 0.65))
                elif role == 2:
                    mount_type = "tilted"
                    x = float((hx + rng.uniform(0.58, 0.95)) * np.cos(angle))
                    y = float((hy + rng.uniform(0.58, 0.95)) * np.sin(angle))
                    z = float(rng.uniform(0.15, 0.45))
                else:
                    mount_type = "floor"
                    x = float((hx + rng.uniform(0.55, 0.92)) * np.cos(angle))
                    y = float((hy + rng.uniform(0.55, 0.92)) * np.sin(angle))
                    z = float(rng.uniform(0.0, 0.25))

            else:
                # asymmetric_cluster
                angle = float(rng.uniform(0.0, 2.0 * np.pi))
                rx = hx + float(rng.uniform(0.52, 0.98))
                ry = hy + float(rng.uniform(0.52, 0.98))
                x = float(rx * np.cos(angle))
                y = float(ry * np.sin(angle))
                z = float(rng.uniform(0.0, 0.45))
                mount_type = str(rng.choice(["floor", "tilted"], p=[0.75, 0.25]))

            pos = np.array([x, y, z], dtype=np.float64)

            # 1. 不得侵入工件核心区安全缓冲盒
            in_core_xy = (abs(x) < hx + 0.34) and (abs(y) < hy + 0.34)
            in_core_z = (z < workspace_center_z + hz + 0.45) and (z > workspace_center_z - hz - 0.35)
            if mount_type != "ceiling" and in_core_xy and in_core_z:
                continue

            # 2. 底座之间保持安全距离
            if any(float(np.linalg.norm(pos - prev)) < min_base_sep for prev in placed_bases):
                continue

            # 计算距离工作区中心所需最小臂展，确保该机械臂能轻松覆盖核心区大半区域
            dist_to_center = float(np.linalg.norm(pos - center))
            reach_i = float(
                np.clip(
                    rng.uniform(max(base_reach_low, dist_to_center + 0.45), max(base_reach_high, dist_to_center + 0.85)),
                    1.30,
                    2.60,
                )
            )
            quat = _make_base_quat(mount_type, pos, center, rng)
            spec = generate_manipulator_spec(
                robot_id=i,
                rng=rng,
                base_position=pos.tolist(),
                base_quaternion_xyzw=quat,
                mount_type=mount_type,
                target_reach=reach_i,
            )
            robots.append(spec)
            placed_bases.append(pos)
            placed = True
            break

        if not placed:
            # 兜底均匀环形放置，保证永不失败
            angle = (2.0 * np.pi * i) / num_robots
            pos = np.array(
                [(hx + 0.95) * np.cos(angle), (hy + 0.95) * np.sin(angle), 0.0],
                dtype=np.float64,
            )
            quat = _make_base_quat("floor", pos, center, rng)
            dist_to_center = float(np.linalg.norm(pos - center))
            spec = generate_manipulator_spec(
                robot_id=i,
                rng=rng,
                base_position=pos.tolist(),
                base_quaternion_xyzw=quat,
                mount_type="floor",
                target_reach=float(np.clip(dist_to_center + 0.70, 1.50, 2.55)),
            )
            robots.append(spec)
            placed_bases.append(pos)

    return layout_type, robots
