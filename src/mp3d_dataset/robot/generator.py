"""
异构固定底座 6 轴串联工业实体机械臂生成器（MP3D-Synth v4 Hybrid Real-CAD + Parametric 6R）。

v4 核心升级（严格对齐用户审阅反馈 #5 与 涂装工站 实测标定）：
1. 混合机械臂资产池（A1 方案）：
   - 70~75% 直接实例化来自服务器 Isaac Sim 6.0 公开工业资产库的 9 款真实 6-DoF 工业机器人
     （Fanuc M-710iC/20M & 12L、Fanuc R-2000iD/210FH、Fanuc M-20iD/25、KUKA KR210 L150、
     Comau N-220-2.7、Kawasaki RS080N、Yaskawa NEX35、UR20），附带真实多连杆 CAD 网格与精确拟合碰撞胶囊；
   - 25~30% 保留按真实涂装/焊装工业比例标定的参数化 6R 变体（增强运动学结构多样性，仍无第 7 轴滑轨）。
2. 全系标配 涂装工站 同级 F2 细长折角点胶/焊枪（总长 0.44~0.60m，对齐 点胶枪蔚来F2.obj 实测 590mm），
   统一经由 flange_rpy 变换对齐至各品牌真实 J6 法兰外法向，使长枪笔直探入车顶内天花板、内侧板与前后死角！
3. 支持工业钢制增高底座（Pedestal Riser，高度 0.40~0.88m，使不同品牌机械臂的 J2 肩部枢纽自动平齐窗线高度），
   并自动附加真实增高柱静态碰撞体，彻底杜绝穿模或底座悬空。
"""

from __future__ import annotations

import json
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from ..schema import LinkGeomSpec, ManipulatorSpec, ToolSpec


def _default_isaac_assets_dir() -> Path:
    """自动定位项目根目录下的 assets/robots_isaac 目录（允许通过绝对路径回退）。"""
    proj_root = Path(__file__).resolve().parents[3]
    cand = proj_root / "assets" / "robots_isaac"
    if cand.exists():
        return cand
    return Path("/mnt/sdc/ubuntu/zbw/3D_path_planning/assets/robots_isaac")


@lru_cache(maxsize=4)
def load_isaac_robot_catalog(assets_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """缓存加载服务器端提取好的 9 款真实 Isaac Sim 6-DoF 工业机器人模板目录。"""
    root = Path(assets_dir) if assets_dir else _default_isaac_assets_dir()
    cat_path = root / "catalog.json"
    if not cat_path.exists():
        return []
    try:
        cat = json.loads(cat_path.read_text(encoding="utf-8"))
        out: List[Dict[str, Any]] = []
        for entry in cat.get("robots", []):
            tpl_path = root / entry["template_relpath"]
            if not tpl_path.exists():
                continue
            tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
            tpl["_assets_root"] = str(root)
            out.append(tpl)
        return out
    except Exception:
        return []


def _sample_tool(rng: np.random.Generator, scale: float, prefer_f2: bool = True) -> ToolSpec:
    """
    生成对标 涂装工站 点胶枪蔚来F2.obj（实测总长 590mm）的工业细长末端执行器：
    - angled_gun（55%）：F2 级 35°~55° 折角细长点胶/涂胶长枪（总伸出 0.46~0.58m）；
    - l_bracket_tool（25%）：75°~90° 鹅颈/L 型深角勾枪（专攻车顶弓梁后侧与天花板内表面）；
    - straight_gun（20%）：0.42~0.54m 细长直杆点胶/激光焊枪。
    """
    if prefer_f2:
        tool_type = str(rng.choice(["angled_gun", "l_bracket_tool", "straight_gun"], p=[0.55, 0.25, 0.20]))
    else:
        tool_type = str(rng.choice(["angled_gun", "l_bracket_tool", "straight_gun"], p=[0.48, 0.28, 0.24]))

    s_clamped = float(np.clip(scale, 0.90, 1.12))
    radius = float(rng.uniform(0.018, 0.023))
    tip_shape = str(rng.choice(["cone", "tri_pyramid"]))
    tip_tcp_ext = float(rng.uniform(0.005, 0.010))  # 严守 5~10 mm 锥尖外延至 TCP！
    tip_base_r = (
        float(rng.uniform(0.015, 0.019))
        if tip_shape == "cone"
        else float(rng.uniform(0.017, 0.021))
    )

    if tool_type == "straight_gun":
        total_len = float(rng.uniform(0.44, 0.55) * s_clamped)
        bend_angle = 0.0
        tip_len = float(rng.uniform(0.105, 0.135))
        tcp_xyz = [total_len, 0.0, 0.0]
        rot = Rotation.from_euler("y", np.pi / 2.0)
        main_len = total_len - tip_len
    elif tool_type == "angled_gun":
        bend_angle = float(rng.uniform(np.deg2rad(30.0), np.deg2rad(46.0)))
        main_len = float(rng.uniform(0.35, 0.44) * s_clamped)
        tip_len = float(rng.uniform(0.11, 0.16) * s_clamped)
        tcp_xyz = [
            main_len + tip_len * float(np.cos(bend_angle)),
            0.0,
            -tip_len * float(np.sin(bend_angle)),
        ]
        rot = Rotation.from_euler("y", np.pi / 2.0 + bend_angle)
    else:
        bend_angle = float(rng.uniform(np.deg2rad(70.0), np.deg2rad(86.0)))
        main_len = float(rng.uniform(0.35, 0.45) * s_clamped)
        tip_len = float(rng.uniform(0.10, 0.145) * s_clamped)
        tcp_xyz = [
            main_len + tip_len * float(np.cos(bend_angle)),
            0.0,
            -tip_len * float(np.sin(bend_angle)),
        ]
        rot = Rotation.from_euler("y", np.pi / 2.0 + bend_angle)

    quat = rot.as_quat().tolist()
    return ToolSpec(
        tool_type=tool_type,
        length=float(main_len),
        radius=float(radius),
        bend_angle_rad=float(bend_angle),
        tip_length=float(tip_len),
        tcp_offset_xyz=[float(v) for v in tcp_xyz],
        tcp_offset_quat_xyzw=[float(v) for v in quat],
        tip_shape=tip_shape,
        tip_base_radius=float(tip_base_r),
        tip_tcp_extension_m=float(tip_tcp_ext),
    )


def build_isaac_manipulator_spec(
    robot_id: int,
    template: Dict[str, Any],
    rng: np.random.Generator,
    base_position: List[float],
    base_quaternion_xyzw: List[float],
    mount_type: str = "floor",
    pedestal_height: float = 0.0,
) -> ManipulatorSpec:
    """
    基于服务器端提取的真实 Isaac Sim 6.0 工业机器人模板实例化 ManipulatorSpec。

    关键坐标系对齐：
    - 全部 9 款提取模板的 flange_in_link6 局部 +Z 均指向真实法兰正前方；
    - 通过在 tool_fixed 末端叠加 Ry(-pi/2)，将 tool_link 局部 +X 精准映射到法兰正前方 +Z，
      使所有 F2 级长枪（straight/angled/l_bracket）与 涂装工站 点胶枪 CAD 严丝合缝螺栓固连！
    """
    model_key = str(template["model_key"])
    joints = template["joints"]
    joint_origins_xyz = [[float(v) for v in j["xyz"]] for j in joints]
    joint_origins_rpy = [[float(v) for v in j["rpy"]] for j in joints]
    joint_axes = [[float(v) for v in j["axis"]] for j in joints]
    q_low = [float(j["lower"]) for j in joints]
    q_high = [float(j["upper"]) for j in joints]
    vel_scale = float(rng.uniform(0.92, 1.12))
    joint_max_vel = [float(j["vel_limit"]) * vel_scale for j in joints]
    joint_max_acc = [float(v * 2.8) for v in joint_max_vel]

    fl = template["flange_in_link6"]
    fl_xyz = [float(v) for v in fl["xyz"]]
    R_fl = Rotation.from_euler("xyz", fl["rpy"]).as_matrix()
    # 将 tool_link 局部 +X 对齐至法兰外法向 (+Z_flange)：R_align @ [1, 0, 0] = [0, 0, 1]
    R_tool_mount = R_fl @ Rotation.from_euler("y", -np.pi / 2.0).as_matrix()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fl_rpy = Rotation.from_matrix(R_tool_mount).as_euler("xyz", degrees=False).tolist()

    flange_reach = float(template.get("approx_flange_reach", 2.4))
    tool = _sample_tool(rng, scale=flange_reach / 2.55, prefer_f2=True)
    tool_reach = float(np.linalg.norm(tool.tcp_offset_xyz))

    # 读取精确 CAD 拟合胶囊体（轻微收缩底座与 J1/J2 端帽 6% 消除厚重外包矩形对内凹转塔的保守假自碰）
    custom_caps: List[Dict[str, Any]] = []
    link_radii_est = [0.22, 0.16, 0.11, 0.085, 0.070, 0.055, 0.045]
    for ci, c in enumerate(template.get("capsules", [])):
        jid = int(c["parent_joint_idx"])
        r_orig = float(c["radius"])
        # 穿洞前臂 (link_4~6) 保持贴身准确半径；基座/大臂略去 6% 矩形角冗余
        r_use = r_orig * (0.94 if jid <= 2 else 0.96)
        r_use = float(np.clip(r_use, 0.032, 0.30))
        custom_caps.append(
            {
                "name": f"isaac_l{jid}_c{ci}",
                "parent_joint_idx": jid,
                "p0_local": [float(v) for v in c["p0"]],
                "p1_local": [float(v) for v in c["p1"]],
                "radius": round(r_use, 4),
            }
        )
        if 0 <= jid <= 6:
            link_radii_est[jid] = max(link_radii_est[jid] * 0.5, r_use)

    base_radius = float(np.clip(template.get("base_radius", 0.22), 0.16, 0.28))
    base_height = float(np.clip(template.get("base_height", 0.45), 0.22, 0.78))
    home_q = [float(v) for v in template.get("default_home_q", [0.0] * 6)]
    for j in range(6):
        home_q[j] = float(np.clip(home_q[j], q_low[j] + 0.05, q_high[j] - 0.05))

    paint_rgba = [float(v) for v in template.get("paint_rgba", [0.92, 0.45, 0.10, 1.0])]
    tool_mesh_rel = "assets/tools/nio_f2_gun.obj" if tool.tool_type == "angled_gun" else ""

    return ManipulatorSpec(
        robot_id=robot_id,
        name=f"robot_{robot_id}_{model_key}",
        family=f"isaac_{template.get('vendor', 'industrial').lower()}",
        mount_type=mount_type,
        base_position=[float(v) for v in base_position],
        base_quaternion_xyzw=[float(v) for v in base_quaternion_xyzw],
        joint_origins_xyz=joint_origins_xyz,
        joint_axes=joint_axes,
        joint_lower_limits=q_low,
        joint_upper_limits=q_high,
        joint_max_vel=joint_max_vel,
        joint_max_acc=joint_max_acc,
        link_radii=link_radii_est,
        base_height=base_height,
        base_radius=base_radius,
        home_q=home_q,
        approx_reach=float(flange_reach + tool_reach),
        tool=tool,
        urdf_relpath=f"robots/robot_{robot_id}.urdf",
        joint_origins_rpy=joint_origins_rpy,
        flange_xyz=fl_xyz,
        flange_rpy=[float(v) for v in fl_rpy],
        custom_capsules=custom_caps,
        asset_model_key=model_key,
        cad_mesh_dir=f"assets/robots_isaac/{model_key}/meshes",
        pedestal_height=float(max(0.0, pedestal_height)),
        paint_rgba=paint_rgba,
        tool_mesh_relpath=tool_mesh_rel,
    )


def generate_manipulator_spec(
    robot_id: int,
    rng: np.random.Generator,
    base_position: List[float],
    base_quaternion_xyzw: List[float],
    mount_type: str = "floor",
    target_reach: Optional[float] = None,
    family: Optional[str] = None,
    pedestal_height: float = 0.0,
) -> ManipulatorSpec:
    """生成一台真实工业比例的参数化固定底座 6 轴串联机械臂（用于补充 25~30% 异构变体）。"""
    if family is None:
        family = str(
            rng.choice(
                ["industrial_spherical", "offset_wrist", "compact_bent_elbow"],
                p=[0.50, 0.25, 0.25],
            )
        )

    reach = float(target_reach if target_reach is not None else rng.uniform(2.65, 3.10))
    scale = reach / 2.75

    base_radius = float(rng.uniform(0.155, 0.185))
    base_height = float(max(2.05 * base_radius, rng.uniform(0.35, 0.44)))
    tool = _sample_tool(rng, scale, prefer_f2=True)
    tool_reach = float(np.linalg.norm(tool.tcp_offset_xyz))

    arm_budget = max(1.65, reach - tool_reach - 0.12 * scale)

    if family == "industrial_spherical":
        a1 = float(rng.uniform(0.14, 0.22) * scale)
        d1_top = float(rng.uniform(0.18, 0.24))
        upper_ratio = float(rng.uniform(0.35, 0.42))
        a2 = arm_budget * upper_ratio
        d4 = arm_budget * (1.0 - upper_ratio)
        a3 = float(rng.uniform(0.04, 0.09))
        d6 = float(rng.uniform(0.11, 0.15))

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
        q_low = [-2.95, -1.65, -2.25, -3.14, -2.20, -3.14]
        q_high = [2.95, 1.85, 1.65, 3.14, 2.20, 3.14]
        home_q = [0.0, -0.58, -0.45, 0.0, 0.45, 0.0]

    elif family == "offset_wrist":
        d1_top = float(rng.uniform(0.18, 0.24))
        y_shoulder = float(rng.uniform(0.12, 0.16)) * float(rng.choice([-1.0, 1.0]))
        upper_ratio = float(rng.uniform(0.36, 0.43))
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
        a1 = float(rng.uniform(0.14, 0.20) * scale)
        d1_top = float(rng.uniform(0.18, 0.24))
        upper_ratio = float(rng.uniform(0.34, 0.40))
        a2 = arm_budget * upper_ratio
        d4 = arm_budget * (1.0 - upper_ratio)
        a3 = float(rng.uniform(0.04, 0.08))
        d6 = float(rng.uniform(0.10, 0.14))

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

    vel_scale = float(rng.uniform(0.90, 1.20))
    joint_max_vel = [float(v * vel_scale) for v in [1.75, 1.60, 1.95, 2.95, 3.15, 3.85]]
    joint_max_acc = [float(v * 2.8) for v in joint_max_vel]

    r_scale = float(np.clip(scale, 0.94, 1.08) * rng.uniform(0.96, 1.04))
    link_radii = [
        base_radius,
        float(0.132 * r_scale),
        float(0.092 * r_scale),
        float(0.070 * r_scale),
        float(0.058 * r_scale),
        float(0.045 * r_scale),
        float(0.038 * r_scale),
    ]

    approx_reach = float(sum(float(np.linalg.norm(o)) for o in joint_origins[1:]) + tool_reach)
    tool_mesh_rel = "assets/tools/nio_f2_gun.obj" if tool.tool_type == "angled_gun" else ""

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
        pedestal_height=float(max(0.0, pedestal_height)),
        tool_mesh_relpath=tool_mesh_rel,
    )


def get_link_capsules_local(spec: ManipulatorSpec) -> List[LinkGeomSpec]:
    """
    提取机械臂全部真实体积碰撞胶囊体在各自父连杆局部坐标系下的精确定义。

    支持：
    - 真实 Isaac Sim CAD 拟合胶囊体（spec.custom_capsules）；
    - 参数化 6R 胶囊体；
    - 工业增高钢底座静态碰撞胶囊（pedestal_height > 0.08m 时挂于 base_link，绝不悬空穿模）；
    - F2 级双段细长工具枪胶囊体（主枪体 + 细锥喷嘴尖端，缩回 8mm 适配 90° 死角离缝）。
    """
    capsules: List[LinkGeomSpec] = []

    if spec.custom_capsules:
        for c in spec.custom_capsules:
            capsules.append(
                LinkGeomSpec(
                    name=str(c["name"]),
                    parent_joint_idx=int(c["parent_joint_idx"]),
                    p0_local=[float(v) for v in c["p0_local"]],
                    p1_local=[float(v) for v in c["p1_local"]],
                    radius=float(c["radius"]),
                )
            )
    else:
        z0_base = min(spec.base_radius, spec.base_height * 0.45)
        z1_base = max(z0_base + 0.02, spec.base_height - spec.base_radius)
        capsules.append(
            LinkGeomSpec(
                name="base_cap",
                parent_joint_idx=0,
                p0_local=[0.0, 0.0, z0_base],
                p1_local=[0.0, 0.0, z1_base],
                radius=spec.base_radius,
            )
        )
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

    # 若使用工业增高钢底座（Pedestal Riser），向 base_link 添加向下的静态增高柱碰撞体
    if spec.pedestal_height > 0.12 and spec.mount_type == "floor":
        r_ped = float(min(0.24, max(0.15, spec.base_radius * 0.92)))
        z_bot_ped = -spec.pedestal_height + min(r_ped, spec.pedestal_height * 0.40)
        z_top_ped = -min(r_ped * 0.55, spec.pedestal_height * 0.20)
        if z_top_ped < z_bot_ped + 0.02:
            z_top_ped = z_bot_ped + 0.02
        capsules.append(
            LinkGeomSpec(
                name="pedestal_riser_cap",
                parent_joint_idx=0,
                p0_local=[0.0, 0.0, float(z_bot_ped)],
                p1_local=[0.0, 0.0, float(z_top_ped)],
                radius=r_ped,
            )
        )

    # 末端刚体工业工具碰撞体（parent_joint_idx = 7 -> tool_link）：
    # v5.2 主枪杆为胶囊体 + 枪尖为精确圆锥（cone）或正三角锥（tri_pyramid），
    # 锥体尖端（p1_local）后退 tip_tcp_extension_m（5~10 mm），使 TCP 精确位于锥尖外延 5~10 mm 处！
    t = spec.tool
    tcp_arr = np.asarray(t.tcp_offset_xyz, dtype=np.float64)
    tip_shape = str(getattr(t, "tip_shape", "cone"))
    tip_ext = float(getattr(t, "tip_tcp_extension_m", 0.008))
    tip_base_r = float(getattr(t, "tip_base_radius", 0.017))

    if t.tool_type == "straight_gun":
        tot_l = max(0.20, float(np.linalg.norm(tcp_arr)))
        tip_dir = tcp_arr / tot_l
        cone_h = float(np.clip(t.tip_length - tip_ext if t.tip_length > 0.05 else tot_l * 0.28, 0.075, tot_l * 0.42))
        apex_pt = tcp_arr - tip_ext * tip_dir
        base_pt = apex_pt - cone_h * tip_dir
        # 枪杆胶囊末端略回退避免其半球包络溢出锥体底面
        barrel_end = base_pt - min(0.010, 0.45 * t.radius) * tip_dir
        capsules.append(
            LinkGeomSpec(
                name="tool_main_cap",
                parent_joint_idx=7,
                p0_local=[0.0, 0.0, 0.0],
                p1_local=barrel_end.tolist(),
                radius=t.radius,
                geom_type="capsule",
            )
        )
        capsules.append(
            LinkGeomSpec(
                name="tool_tip_cone",
                parent_joint_idx=7,
                p0_local=base_pt.tolist(),
                p1_local=apex_pt.tolist(),
                radius=(tip_base_r if tip_shape in ("cone", "tri_pyramid") else min(0.011, max(0.008, t.radius * 0.45))),
                geom_type=(tip_shape if tip_shape in ("cone", "tri_pyramid") else "capsule"),
            )
        )
    else:
        bend_pt = np.array([t.length, 0.0, 0.0], dtype=np.float64)
        tip_vec = tcp_arr - bend_pt
        tip_norm = max(0.04, float(np.linalg.norm(tip_vec)))
        tip_dir = tip_vec / tip_norm
        apex_pt = tcp_arr - min(tip_ext, tip_norm * 0.35) * tip_dir
        capsules.append(
            LinkGeomSpec(
                name="tool_main_cap",
                parent_joint_idx=7,
                p0_local=[0.0, 0.0, 0.0],
                p1_local=bend_pt.tolist(),
                radius=t.radius,
                geom_type="capsule",
            )
        )
        capsules.append(
            LinkGeomSpec(
                name="tool_tip_cone",
                parent_joint_idx=7,
                p0_local=bend_pt.tolist(),
                p1_local=apex_pt.tolist(),
                radius=(tip_base_r if tip_shape in ("cone", "tri_pyramid") else min(0.011, max(0.008, t.radius * 0.45))),
                geom_type=(tip_shape if tip_shape in ("cone", "tri_pyramid") else "capsule"),
            )
        )

    return capsules
