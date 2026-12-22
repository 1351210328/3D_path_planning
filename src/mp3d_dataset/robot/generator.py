"""
异构固定底座 6 轴串联工业实体机械臂生成器（v2 Heavy Solid Industrial 6R Generator）。

相比 v1 的关键升级：
1. 全面按真实工业 6 轴机器人（ABB IRB 2600/4400、KUKA KR 60、UR16/20 等）比例加粗连杆与底座体态：
   底座半径 0.17~0.22m、大臂直径 18~22cm、前臂直径 12.5~16cm、实体末端折角枪/焊嘴；
2. 臂展精准锚定工业标准档位 [1.70, 2.25] m，与 2.6~3.8m 巨型带孔 3D 工件形成真实震撼的比例关系；
3. 保留 3 种差异显著的工业运动学构型家族（industrial_spherical / offset_wrist / compact_bent_elbow）。
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from ..schema import LinkGeomSpec, ManipulatorSpec, ToolSpec


def _sample_tool(rng: np.random.Generator, scale: float) -> ToolSpec:
    """生成带实体护套与细长鹅颈尖端的工业末端工具（点胶枪 / 长折角喷枪 / L 型焊枪，适配跨腔深角加工）。"""
    tool_type = str(rng.choice(["straight_gun", "angled_gun", "l_bracket_tool"], p=[0.22, 0.50, 0.28]))
    length = float(rng.uniform(0.30, 0.42) * np.clip(scale, 0.92, 1.08))
    radius = float(rng.uniform(0.022, 0.028))

    if tool_type == "straight_gun":
        bend_angle = 0.0
        tip_len = 0.0
        tcp_xyz = [length, 0.0, 0.0]
        rot = Rotation.from_euler("y", np.pi / 2.0)
    elif tool_type == "angled_gun":
        bend_angle = float(rng.uniform(np.deg2rad(30.0), np.deg2rad(55.0)))
        tip_len = float(rng.uniform(0.11, 0.17))
        main_len = length * 0.62
        tcp_xyz = [
            main_len + tip_len * float(np.cos(bend_angle)),
            0.0,
            -tip_len * float(np.sin(bend_angle)),
        ]
        rot = Rotation.from_euler("y", np.pi / 2.0 + bend_angle)
        length = main_len
    else:
        bend_angle = float(np.pi / 2.0)
        tip_len = float(rng.uniform(0.11, 0.17))
        main_len = length * 0.58
        tcp_xyz = [main_len, 0.0, -tip_len]
        rot = Rotation.from_euler("y", np.pi)
        length = main_len

    quat = rot.as_quat().tolist()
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
    """生成一台粗壮工业体态的异构固定底座 6 轴串联机械臂。"""
    if family is None:
        family = str(
            rng.choice(
                ["industrial_spherical", "offset_wrist", "compact_bent_elbow"],
                p=[0.50, 0.25, 0.25],
            )
        )

    reach = float(target_reach if target_reach is not None else rng.uniform(2.52, 2.82))
    scale = reach / 2.55

    base_radius = float(rng.uniform(0.145, 0.168))
    # 关键几何匹配公式：z_shoulder(0.50~0.58m) + a2(0.66~0.76m) ≈ 1.20~1.30m == 车窗/孔洞中心高度！
    # 确保无论够取底角还是顶角，粗壮肘部自然处于窗洞中心高度外侧，纤长前臂水平直穿窄洞零碰跨腔！
    base_height = float(max(2.05 * base_radius, rng.uniform(0.32, 0.39)))
    tool = _sample_tool(rng, scale)
    tool_reach = float(np.linalg.norm(tool.tcp_offset_xyz))

    arm_budget = max(1.55, reach - tool_reach - 0.12 * scale)

    if family == "industrial_spherical":
        a1 = float(rng.uniform(0.12, 0.17) * scale)
        d1_top = float(rng.uniform(0.16, 0.21))
        upper_ratio = float(rng.uniform(0.31, 0.36))  # 紧致大臂(0.66~0.76m) + 纤长穿洞前臂(1.32~1.52m)
        a2 = arm_budget * upper_ratio
        d4 = arm_budget * (1.0 - upper_ratio)
        a3 = float(rng.uniform(0.03, 0.07))
        d6 = float(rng.uniform(0.10, 0.14))

        joint_origins = [
            [0.0, 0.0, base_height],
            [a1, 0.0, d1_top],
            [0.0, 0.0, a2],
            [d4 * 0.46, 0.0, a3],
            [d4 * 0.54, 0.0, 0.0],
            [d6, 0.0, 0.0],
        ]
        joint_axes = [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
        q_low = [-2.95, -1.60, -2.25, -3.14, -2.20, -3.14]
        q_high = [2.95, 1.85, 1.65, 3.14, 2.20, 3.14]
        home_q = [0.0, -0.58, -0.45, 0.0, 0.45, 0.0]

    elif family == "offset_wrist":
        d1_top = float(rng.uniform(0.16, 0.21))
        y_shoulder = float(rng.uniform(0.11, 0.15)) * float(rng.choice([-1.0, 1.0]))
        upper_ratio = float(rng.uniform(0.32, 0.37))
        a2 = arm_budget * upper_ratio
        a3 = arm_budget * (1.0 - upper_ratio)
        y_wrist = -np.sign(y_shoulder) * float(rng.uniform(0.10, 0.14) * scale)
        d5 = float(rng.uniform(0.15, 0.19) * scale)
        d6 = float(rng.uniform(0.11, 0.15) * scale)

        joint_origins = [
            [0.0, 0.0, base_height],
            [0.0, y_shoulder, d1_top],
            [0.0, 0.0, a2],
            [a3, y_wrist, 0.0],
            [0.0, float(np.sign(y_shoulder) * 0.11 * scale), -d5],
            [d6, 0.0, 0.0],
        ]
        joint_axes = [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ]
        q_low = [-3.05, -2.05, -2.55, -2.80, -3.05, -3.14]
        q_high = [3.05, 2.05, 2.55, 2.80, 3.05, 3.14]
        home_q = [0.0, -0.62, -0.48, -0.25, 0.0, 0.0]

    else:
        a1 = float(rng.uniform(0.12, 0.17) * scale)
        d1_top = float(rng.uniform(0.16, 0.21))
        upper_ratio = float(rng.uniform(0.31, 0.36))
        a2 = arm_budget * upper_ratio
        d4 = arm_budget * (1.0 - upper_ratio)
        a3 = float(rng.uniform(0.03, 0.07))
        d6 = float(rng.uniform(0.10, 0.13))

        joint_origins = [
            [0.0, 0.0, base_height],
            [a1, 0.0, d1_top],
            [0.0, 0.0, a2],
            [d4 * 0.44, 0.0, a3],
            [d4 * 0.56, 0.0, 0.0],
            [d6, 0.0, 0.0],
        ]
        joint_axes = [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
        q_low = [-2.85, -1.75, -2.35, -3.14, -2.25, -3.14]
        q_high = [2.85, 1.95, 1.85, 3.14, 2.25, 3.14]
        home_q = [0.0, -0.55, -0.42, 0.0, 0.40, 0.0]

    q_low = [float(v + rng.uniform(-0.10, 0.10)) for v in q_low]
    q_high = [float(v + rng.uniform(-0.10, 0.10)) for v in q_high]
    for j in range(6):
        q_low[j] = min(q_low[j], home_q[j] - 0.5)
        q_high[j] = max(q_high[j], home_q[j] + 0.5)

    vel_scale = float(rng.uniform(0.88, 1.22))
    joint_max_vel = [float(v * vel_scale) for v in [1.70, 1.55, 1.90, 2.90, 3.10, 3.80]]
    joint_max_acc = [float(v * 2.8) for v in joint_max_vel]

    # 粗壮真实工业机械臂体积半径（底座粗重、大臂厚实、长前臂兼顾刚性与钻窄洞灵活性）
    r_scale = float(np.clip(scale, 0.95, 1.04) * rng.uniform(0.96, 1.04))
    link_radii = [
        base_radius,  # base (~0.17-0.20m)
        float(0.130 * r_scale),  # link_1（腰转回转塔）
        float(0.090 * r_scale),  # link_2（粗壮大臂，直径 ~18cm）
        float(0.068 * r_scale),  # link_3（肘部前段，直径 ~14cm）
        float(0.058 * r_scale),  # link_4（穿洞纤长前臂，直径 ~11.6cm，仿涂胶空心腕臂）
        float(0.046 * r_scale),  # link_5（球形/偏置手腕）
        float(0.038 * r_scale),  # link_6（法兰端）
    ]

    approx_reach = float(sum(float(np.linalg.norm(o)) for o in joint_origins[1:]) + tool_reach)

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
    """提取机械臂全部真实体积碰撞胶囊体在各自父连杆局部坐标系下的精确定义。"""
    # 底座胶囊体两端扣减自身半径，使底端严丝合缝坐落于安装面 z=0、顶端齐平于 J1 (z=base_height)，
    # 彻底避免底座半球端盖伸入地面或误与大臂 link_2 产生结构性自碰
    z0_base = min(spec.base_radius, spec.base_height * 0.45)
    z1_base = max(z0_base + 0.02, spec.base_height - spec.base_radius)
    capsules: List[LinkGeomSpec] = [
        LinkGeomSpec(
            name="base_cap",
            parent_joint_idx=0,
            p0_local=[0.0, 0.0, z0_base],
            p1_local=[0.0, 0.0, z1_base],
            radius=spec.base_radius,
        )
    ]

    for k in range(1, 6):
        p_next = spec.joint_origins_xyz[k]
        p1 = [0.0, 0.0, 0.03] if float(np.linalg.norm(p_next)) < 1e-4 else list(p_next)
        capsules.append(
            LinkGeomSpec(
                name=f"link_{k}_cap",
                parent_joint_idx=k,
                p0_local=[0.0, 0.0, 0.0],
                p1_local=p1,
                radius=spec.link_radii[k],
            )
        )

    capsules.append(
        LinkGeomSpec(
            name="link_6_cap",
            parent_joint_idx=6,
            p0_local=[0.0, 0.0, 0.0],
            p1_local=[0.05, 0.0, 0.0],
            radius=spec.link_radii[6],
        )
    )

    t = spec.tool
    tcp_arr = np.asarray(t.tcp_offset_xyz, dtype=np.float64)
    if t.tool_type == "straight_gun":
        # 主枪体 + 细长锥形喷嘴尖端（尖端缩回 8mm 留出真实涂胶/电弧离缝，防止粗大球帽卡死在 90° 墙角！）
        split_pt = (tcp_arr * 0.65).tolist()
        tip_end = (tcp_arr * max(0.85, 1.0 - 0.008 / max(1e-4, float(np.linalg.norm(tcp_arr))))).tolist()
        capsules.append(
            LinkGeomSpec(
                name="tool_main_cap",
                parent_joint_idx=7,
                p0_local=[0.0, 0.0, 0.0],
                p1_local=split_pt,
                radius=t.radius,
            )
        )
        capsules.append(
            LinkGeomSpec(
                name="tool_tip_cap",
                parent_joint_idx=7,
                p0_local=split_pt,
                p1_local=tip_end,
                radius=min(0.012, max(0.009, t.radius * 0.45)),
            )
        )
    else:
        bend_pt = np.array([t.length, 0.0, 0.0], dtype=np.float64)
        tip_vec = tcp_arr - bend_pt
        tip_norm = float(np.linalg.norm(tip_vec))
        tip_end = (bend_pt + tip_vec * max(0.82, 1.0 - 0.008 / max(1e-4, tip_norm))).tolist()
        capsules.append(
            LinkGeomSpec(
                name="tool_main_cap",
                parent_joint_idx=7,
                p0_local=[0.0, 0.0, 0.0],
                p1_local=bend_pt.tolist(),
                radius=t.radius,
            )
        )
        capsules.append(
            LinkGeomSpec(
                name="tool_tip_cap",
                parent_joint_idx=7,
                p0_local=bend_pt.tolist(),
                p1_local=tip_end,
                radius=min(0.012, max(0.009, t.radius * 0.45)),
            )
        )

    return capsules
