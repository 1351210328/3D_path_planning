"""
异构固定底座 6 轴串联机械臂参数化生成器（Parametric Heterogeneous 6-DoF Manipulator Generator）。

支持 3 种工业常见 6R 串联构型家族：
1. industrial_spherical（工业球形腕 6R，类似 ABB IRB / KUKA KR 系列）；
2. offset_wrist（偏置腕 6R，类似 UR 系列）；
3. compact_bent_elbow（紧凑折臂 6R，适合侧壁挂装、倒挂与狭窄工位）。

每种构型的连杆长度、连杆半径、关节角限位、速度/加速度上限与末端工具（TCP）均随机化采样，
从而在同一场景和跨场景间构造高度异构的机械臂集合。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from ..schema import LinkGeomSpec, ManipulatorSpec, ToolSpec


def _sample_tool(rng: np.random.Generator, scale: float) -> ToolSpec:
    """随机生成刚体末端工具（直枪 / 折角点胶枪 / L 型工具）及其相对法兰的 TCP 变换。"""
    tool_type = str(rng.choice(["straight_gun", "angled_gun", "l_bracket_tool"]))
    length = float(rng.uniform(0.14, 0.28) * np.clip(scale, 0.85, 1.25))
    radius = float(rng.uniform(0.016, 0.028))

    if tool_type == "straight_gun":
        bend_angle = 0.0
        tip_len = 0.0
        tcp_xyz = [length, 0.0, 0.0]
        # 约定：工具主作用轴（沿工具尖端指向外侧）为 TCP 的 +Z 轴，便于直观对齐工艺方向
        # 法兰 +X 映射为 TCP +Z（绕 Y 轴旋转 +90 度）
        rot = Rotation.from_euler("y", np.pi / 2.0)
    elif tool_type == "angled_gun":
        bend_angle = float(rng.uniform(np.deg2rad(25.0), np.deg2rad(55.0)))
        tip_len = float(rng.uniform(0.06, 0.12))
        main_len = length * 0.65
        tcp_xyz = [
            main_len + tip_len * float(np.cos(bend_angle)),
            0.0,
            -tip_len * float(np.sin(bend_angle)),
        ]
        # TCP +Z 沿折弯尖端指向外侧
        rot = Rotation.from_euler("y", np.pi / 2.0 + bend_angle)
        length = main_len
    else:
        # L 型工具：沿法兰 +X 伸出后折弯 90 度指向 -Z
        bend_angle = float(np.pi / 2.0)
        tip_len = float(rng.uniform(0.07, 0.14))
        main_len = length * 0.60
        tcp_xyz = [main_len, 0.0, -tip_len]
        rot = Rotation.from_euler("y", np.pi)
        length = main_len

    quat = rot.as_quat().tolist()  # scipy 默认顺序即为 [qx, qy, qz, qw]
    return ToolSpec(
        tool_type=tool_type,
        length=float(length),
        radius=float(radius),
        bend_angle_rad=float(bend_angle),
        tip_length=float(tip_len),
        tcp_offset_xyz=[float(v) for v in tcp_xyz],
        tcp_offset_quat_xyzw=[float(v) for v in quat],
    )


def generate_manipulator_spec(
    robot_id: int,
    rng: np.random.Generator,
    base_position: List[float],
    base_quaternion_xyzw: List[float],
    mount_type: str = "floor",
    target_reach: Optional[float] = None,
    family: Optional[str] = None,
) -> ManipulatorSpec:
    """
    生成一台异构 6 轴串联仿机械臂完整参数定义。

    参数：
        robot_id: 机械臂编号（从 0 开始）。
        rng: 独立随机数生成器。
        base_position: 底座世界坐标位置 [x, y, z]（m）。
        base_quaternion_xyzw: 底座世界坐标四元数 [qx, qy, qz, qw]。
        mount_type: 安装方式（"floor" | "ceiling" | "wall" | "tilted"）。
        target_reach: 期望近似臂展（m），为 None 时自动在 [1.25, 2.35] m 采样。
        family: 构型家族名称，为 None 时随机选取。
    """
    if family is None:
        family = str(
            rng.choice(
                ["industrial_spherical", "offset_wrist", "compact_bent_elbow"],
                p=[0.45, 0.30, 0.25],
            )
        )

    reach = float(target_reach if target_reach is not None else rng.uniform(1.25, 2.35))
    # 参考基准臂展 1.80m，推导尺度因子
    scale = reach / 1.80

    base_height = float(rng.uniform(0.24, 0.42) * np.clip(scale, 0.8, 1.25))
    base_radius = float(rng.uniform(0.11, 0.17) * np.clip(scale, 0.85, 1.2))
    tool = _sample_tool(rng, scale)
    tool_reach = float(np.linalg.norm(tool.tcp_offset_xyz))

    # 扣除工具与肩偏置后，分配大臂与小臂长度
    arm_budget = max(0.85, reach - tool_reach - 0.12 * scale)

    if family == "industrial_spherical":
        # 经典工业 6R（Z-Y-Y-X-Y-X）：肩偏置 + 大臂 + 肘偏置 + 前臂 + 球形腕
        a1 = float(rng.uniform(0.08, 0.20) * scale)
        d1_top = float(rng.uniform(0.14, 0.24) * scale)
        upper_ratio = float(rng.uniform(0.45, 0.56))
        a2 = arm_budget * upper_ratio
        d4 = arm_budget * (1.0 - upper_ratio)
        a3 = float(rng.uniform(0.05, 0.16) * scale)
        d6 = float(rng.uniform(0.09, 0.15) * scale)

        joint_origins = [
            [0.0, 0.0, base_height],  # J1（腰转 Z）
            [a1, 0.0, d1_top],  # J2（肩俯仰 Y）
            [0.0, 0.0, a2],  # J3（肘俯仰 Y）
            [d4 * 0.48, 0.0, a3],  # J4（前臂自转 X）
            [d4 * 0.52, 0.0, 0.0],  # J5（腕俯仰 Y）
            [d6, 0.0, 0.0],  # J6（法兰自转 X）
        ]
        joint_axes = [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
        q_low = [-2.95, -1.65, -2.25, -3.14, -2.15, -3.14]
        q_high = [2.95, 1.85, 1.65, 3.14, 2.15, 3.14]
        # 向后上方紧凑收拢待机姿，腾空中央工作区
        home_q = [0.0, -0.70, -0.65, 0.0, 0.45, 0.0]

    elif family == "offset_wrist":
        # 偏置腕 6R（Z-Y-Y-Y-Z-X，类 UR 构型）
        d1_top = float(rng.uniform(0.12, 0.20) * scale)
        y_shoulder = float(rng.uniform(0.10, 0.16) * scale) * float(rng.choice([-1.0, 1.0]))
        upper_ratio = float(rng.uniform(0.48, 0.56))
        a2 = arm_budget * upper_ratio
        a3 = arm_budget * (1.0 - upper_ratio)
        y_wrist = -np.sign(y_shoulder) * float(rng.uniform(0.08, 0.13) * scale)
        d5 = float(rng.uniform(0.09, 0.14) * scale)
        d6 = float(rng.uniform(0.08, 0.13) * scale)

        joint_origins = [
            [0.0, 0.0, base_height],  # J1（Z）
            [0.0, y_shoulder, d1_top],  # J2（Y）
            [0.0, 0.0, a2],  # J3（Y）
            [a3, y_wrist, 0.0],  # J4（Y）
            [0.0, float(np.sign(y_shoulder) * 0.08 * scale), -d5],  # J5（Z）
            [d6, 0.0, 0.0],  # J6（X）
        ]
        joint_axes = [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ]
        q_low = [-3.05, -2.10, -2.55, -2.80, -3.05, -3.14]
        q_high = [3.05, 2.10, 2.55, 2.80, 3.05, 3.14]
        home_q = [0.0, -0.75, -0.60, -0.25, 0.0, 0.0]

    else:
        # compact_bent_elbow（紧凑折臂 6R：Z-Y-Y-X-Y-X，大肩伸、短前臂高灵活性）
        a1 = float(rng.uniform(0.12, 0.24) * scale)
        d1_top = float(rng.uniform(0.12, 0.20) * scale)
        upper_ratio = float(rng.uniform(0.42, 0.52))
        a2 = arm_budget * upper_ratio
        d4 = arm_budget * (1.0 - upper_ratio)
        a3 = float(rng.uniform(-0.10, 0.14) * scale)
        d6 = float(rng.uniform(0.08, 0.13) * scale)

        joint_origins = [
            [0.0, 0.0, base_height],  # J1（Z）
            [a1, 0.0, d1_top],  # J2（Y）
            [0.0, 0.0, a2],  # J3（Y）
            [d4 * 0.45, 0.0, a3],  # J4（X）
            [d4 * 0.55, 0.0, 0.0],  # J5（Y）
            [d6, 0.0, 0.0],  # J6（X）
        ]
        joint_axes = [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
        q_low = [-2.85, -1.80, -2.35, -3.14, -2.25, -3.14]
        q_high = [2.85, 1.95, 1.85, 3.14, 2.25, 3.14]
        home_q = [0.0, -0.65, -0.55, 0.0, 0.40, 0.0]

    # 对限位加入轻微个体异构扰动（仍保证包含 home_q）
    q_low = [float(v + rng.uniform(-0.12, 0.12)) for v in q_low]
    q_high = [float(v + rng.uniform(-0.12, 0.12)) for v in q_high]
    for j in range(6):
        q_low[j] = min(q_low[j], home_q[j] - 0.5)
        q_high[j] = max(q_high[j], home_q[j] + 0.5)

    # 异构关节最大角速度与加速度（大臂慢、小腕快，符合工业物理规律）
    vel_scale = float(rng.uniform(0.85, 1.25))
    joint_max_vel = [
        float(v * vel_scale) for v in [1.75, 1.60, 1.95, 2.85, 2.95, 3.60]
    ]
    joint_max_acc = [float(v * 2.8) for v in joint_max_vel]

    # 连杆胶囊体半径（底座 -> 末端逐级收细）
    r_scale = float(np.clip(scale, 0.80, 1.20) * rng.uniform(0.90, 1.12))
    link_radii = [
        base_radius,  # base
        float(0.082 * r_scale),  # link_1（腰座到肩）
        float(0.068 * r_scale),  # link_2（大臂）
        float(0.056 * r_scale),  # link_3（肘到前臂）
        float(0.048 * r_scale),  # link_4（前臂到腕）
        float(0.040 * r_scale),  # link_5（腕到法兰）
        float(0.032 * r_scale),  # link_6（法兰端）
    ]

    # 近似实际最大臂展
    approx_reach = float(
        sum(float(np.linalg.norm(o)) for o in joint_origins[1:]) + tool_reach
    )

    return ManipulatorSpec(
        robot_id=robot_id,
        name=f"robot_{robot_id}",
        family=family,
        mount_type=mount_type,
        base_position=[float(v) for v in base_position],
        base_quaternion_xyzw=[float(v) for v in base_quaternion_xyzw],
        joint_origins_xyz=[[float(x) for x in o] for o in joint_origins],
        joint_axes=[[float(x) for x in a] for a in joint_axes],
        joint_lower_limits=q_low,
        joint_upper_limits=q_high,
        joint_max_vel=joint_max_vel,
        joint_max_acc=joint_max_acc,
        link_radii=link_radii,
        base_height=base_height,
        base_radius=base_radius,
        home_q=[float(v) for v in home_q],
        approx_reach=approx_reach,
        tool=tool,
        urdf_relpath=f"robots/robot_{robot_id}.urdf",
    )


def get_link_capsules_local(spec: ManipulatorSpec) -> List[LinkGeomSpec]:
    """
    提取机械臂所有碰撞胶囊体在各自父连杆局部坐标系中的精确定义。

    约定 parent_joint_idx 含义：
    - 0: base_link（世界系经 base_pose 变换后的底座）
    - 1..6: link_1..link_6（位于 joint_1..joint_6 之后）
    - 7: tool_link（固连于 link_6 法兰坐标系）
    """
    capsules: List[LinkGeomSpec] = []

    # 0. 固定底座柱体（沿底座局部 +Z 从 0 到 base_height）
    capsules.append(
        LinkGeomSpec(
            name="base_cap",
            parent_joint_idx=0,
            p0_local=[0.0, 0.0, 0.0],
            p1_local=[0.0, 0.0, spec.base_height],
            radius=spec.base_radius,
        )
    )

    # 1..5: 每个连杆 link_k 连接 joint_k 原点 [0,0,0] 到下一个关节原点 joint_origins[k]
    for k in range(1, 6):
        p_next = spec.joint_origins_xyz[k]
        seg_len = float(np.linalg.norm(p_next))
        if seg_len < 1e-4:
            p1 = [0.0, 0.0, 0.02]
        else:
            p1 = list(p_next)
        capsules.append(
            LinkGeomSpec(
                name=f"link_{k}_cap",
                parent_joint_idx=k,
                p0_local=[0.0, 0.0, 0.0],
                p1_local=p1,
                radius=spec.link_radii[k],
            )
        )

    # 6: 法兰短连杆 link_6
    capsules.append(
        LinkGeomSpec(
            name="link_6_cap",
            parent_joint_idx=6,
            p0_local=[0.0, 0.0, 0.0],
            p1_local=[0.04, 0.0, 0.0],
            radius=spec.link_radii[6],
        )
    )

    # 7: 末端刚体工具（1 段或 2 段折弯胶囊体）
    t = spec.tool
    if t.tool_type == "straight_gun":
        capsules.append(
            LinkGeomSpec(
                name="tool_main_cap",
                parent_joint_idx=7,
                p0_local=[0.0, 0.0, 0.0],
                p1_local=list(t.tcp_offset_xyz),
                radius=t.radius,
            )
        )
    else:
        bend_pt = [t.length, 0.0, 0.0]
        capsules.append(
            LinkGeomSpec(
                name="tool_main_cap",
                parent_joint_idx=7,
                p0_local=[0.0, 0.0, 0.0],
                p1_local=bend_pt,
                radius=t.radius,
            )
        )
        capsules.append(
            LinkGeomSpec(
                name="tool_tip_cap",
                parent_joint_idx=7,
                p0_local=bend_pt,
                p1_local=list(t.tcp_offset_xyz),
                radius=max(0.012, t.radius * 0.80),
            )
        )

    return capsules
