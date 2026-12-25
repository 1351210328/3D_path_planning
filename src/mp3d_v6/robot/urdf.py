"""
MP3D-Synth v6.0 独立标准 URDF 编译器（Standard URDF Builder with Exact Cone/TriPyramid Meshes）。

统一调用 `mp3d_v6.primitives.shapes` 生成与 CPU `coal`、GPU Warp、Blender 100% 一致的碰撞体与末端尖锥网格。
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.schema import LinkGeomSpec, ManipulatorSpec
from ..primitives.shapes import canonical_z_align_matrix, export_tip_obj_mesh
from .catalog import get_link_geoms_local


def _segment_pose_rpy_xyz(p0: List[float], p1: List[float]) -> Tuple[List[float], List[float], float]:
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    vec = b - a
    length = float(np.linalg.norm(vec))
    mid = ((a + b) * 0.5).tolist()
    if length < 1e-8:
        return mid, [0.0, 0.0, 0.0], 1e-4
    R = canonical_z_align_matrix(a, b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rpy = Rotation.from_matrix(R).as_euler("xyz", degrees=False).tolist()
    return mid, rpy, length


def _fmt_vec(vals: List[float]) -> str:
    return " ".join(f"{float(v):.6f}" for v in vals)


def _geom_urdf_blocks(cap: LinkGeomSpec, rgba: str, tip_mesh_filename: Optional[str] = None) -> str:
    gtype = str(getattr(cap, "geom_type", "capsule"))
    if gtype in ("cone", "tri_pyramid"):
        a = np.asarray(cap.p0_local, dtype=np.float64)
        b = np.asarray(cap.p1_local, dtype=np.float64)
        mid = (0.5 * (a + b)).tolist()
        length = max(1e-4, float(np.linalg.norm(b - a)))
        R_z = canonical_z_align_matrix(a, b)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rpy = Rotation.from_matrix(R_z).as_euler("xyz", degrees=False).tolist()
        geom_xml = (
            f'<mesh filename="{tip_mesh_filename}"/>'
            if tip_mesh_filename
            else f'<cylinder radius="{cap.radius * 0.5:.6f}" length="{length:.6f}"/>'
        )
        lines_t: List[str] = []
        for tag in ("visual", "collision"):
            mat = f'\n      <material name="mat_{cap.name}"><color rgba="{rgba}"/></material>' if tag == "visual" else ""
            lines_t.append(
                f'    <{tag} name="{cap.name}_{gtype}_{tag}">\n'
                f'      <origin xyz="{_fmt_vec(mid)}" rpy="{_fmt_vec(rpy)}"/>\n'
                f'      <geometry>{geom_xml}</geometry>{mat}\n'
                f'    </{tag}>'
            )
        return "\n".join(lines_t)

    mid, rpy, length = _segment_pose_rpy_xyz(cap.p0_local, cap.p1_local)
    r = cap.radius
    lines: List[str] = []
    for tag in ("visual", "collision"):
        mat = f'\n      <material name="mat_{cap.name}"><color rgba="{rgba}"/></material>' if tag == "visual" else ""
        lines.append(
            f'    <{tag} name="{cap.name}_cyl_{tag}">\n'
            f'      <origin xyz="{_fmt_vec(mid)}" rpy="{_fmt_vec(rpy)}"/>\n'
            f'      <geometry><cylinder radius="{r:.6f}" length="{length:.6f}"/></geometry>{mat}\n'
            f'    </{tag}>'
        )
    for idx, pt in enumerate((cap.p0_local, cap.p1_local)):
        for tag in ("visual", "collision"):
            mat = f'\n      <material name="mat_{cap.name}_{idx}"><color rgba="{rgba}"/></material>' if tag == "visual" else ""
            lines.append(
                f'    <{tag} name="{cap.name}_sph{idx}_{tag}">\n'
                f'      <origin xyz="{_fmt_vec(pt)}" rpy="0 0 0"/>\n'
                f'      <geometry><sphere radius="{r:.6f}"/></geometry>{mat}\n'
                f'    </{tag}>'
            )
    return "\n".join(lines)


def build_urdf_string(spec: ManipulatorSpec, tip_mesh_filename: Optional[str] = None) -> str:
    """将 `ManipulatorSpec` 编译为标准 URDF XML 字符串。"""
    capsules = get_link_geoms_local(spec)
    by_idx: Dict[int, List[LinkGeomSpec]] = {i: [] for i in range(8)}
    for cap in capsules:
        by_idx[cap.parent_joint_idx].append(cap)

    palette = {
        0: "0.22 0.24 0.28 1.0", 1: "0.92 0.50 0.14 1.0", 2: "0.95 0.56 0.18 1.0",
        3: "0.88 0.46 0.12 1.0", 4: "0.35 0.42 0.50 1.0", 5: "0.28 0.34 0.42 1.0",
        6: "0.18 0.22 0.26 1.0", 7: "0.15 0.65 0.85 1.0",
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        base_rpy = Rotation.from_quat(spec.base_quaternion_xyzw).as_euler("xyz", degrees=False).tolist()
        tcp_rpy = Rotation.from_quat(spec.tool.tcp_offset_quat_xyzw).as_euler("xyz", degrees=False).tolist()

    parts: List[str] = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<robot name="{spec.name}">',
        '  <link name="world"/>',
        '  <joint name="world_to_base" type="fixed">',
        '    <parent link="world"/>',
        '    <child link="base_link"/>',
        f'    <origin xyz="{_fmt_vec(spec.base_position)}" rpy="{_fmt_vec(base_rpy)}"/>',
        '  </joint>',
    ]

    link_names = ["base_link"] + [f"link_{k}" for k in range(1, 7)]
    for idx, lname in enumerate(link_names):
        parts.append(f'  <link name="{lname}">')
        parts.append(
            '    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="5.0"/>'
            '<inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/></inertial>'
        )
        for cap in by_idx[idx]:
            parts.append(_geom_urdf_blocks(cap, palette[idx]))
        parts.append("  </link>")

    rpys = (
        spec.joint_origins_rpy
        if (spec.joint_origins_rpy and len(spec.joint_origins_rpy) == 6)
        else [[0.0, 0.0, 0.0] for _ in range(6)]
    )
    for j in range(6):
        parent = "base_link" if j == 0 else f"link_{j}"
        child = f"link_{j + 1}"
        parts.append(f'  <joint name="joint_{j + 1}" type="revolute">')
        parts.append(f'    <parent link="{parent}"/>')
        parts.append(f'    <child link="{child}"/>')
        parts.append(f'    <origin xyz="{_fmt_vec(spec.joint_origins_xyz[j])}" rpy="{_fmt_vec(rpys[j])}"/>')
        parts.append(f'    <axis xyz="{_fmt_vec(spec.joint_axes[j])}"/>')
        parts.append(
            f'    <limit lower="{spec.joint_lower_limits[j]:.6f}" '
            f'upper="{spec.joint_upper_limits[j]:.6f}" effort="200.0" '
            f'velocity="{spec.joint_max_vel[j]:.6f}"/>'
        )
        parts.append("  </joint>")

    fl_xyz = spec.flange_xyz if (spec.flange_xyz and len(spec.flange_xyz) == 3) else [0.0, 0.0, 0.0]
    fl_rpy = spec.flange_rpy if (spec.flange_rpy and len(spec.flange_rpy) == 3) else [0.0, 0.0, 0.0]
    parts.append('  <link name="tool_link">')
    parts.append(
        '    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="1.5"/>'
        '<inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>'
    )
    for cap in by_idx[7]:
        parts.append(_geom_urdf_blocks(cap, palette[7], tip_mesh_filename=tip_mesh_filename))
    parts.append("  </link>")

    parts.append('  <joint name="tool_fixed" type="fixed">')
    parts.append('    <parent link="link_6"/>')
    parts.append('    <child link="tool_link"/>')
    parts.append(f'    <origin xyz="{_fmt_vec(fl_xyz)}" rpy="{_fmt_vec(fl_rpy)}"/>')
    parts.append("  </joint>")

    parts.append('  <link name="tcp_frame"/>')
    parts.append('  <joint name="tcp_fixed" type="fixed">')
    parts.append('    <parent link="tool_link"/>')
    parts.append('    <child link="tcp_frame"/>')
    parts.append(f'    <origin xyz="{_fmt_vec(spec.tool.tcp_offset_xyz)}" rpy="{_fmt_vec(tcp_rpy)}"/>')
    parts.append("  </joint>")

    parts.append("</robot>")
    return "\n".join(parts) + "\n"


def write_robot_urdf(spec: ManipulatorSpec, urdf_path: Path) -> Path:
    """将机械臂 URDF 与对应的精确圆锥/正三角锥末端 `.obj` 网格写入磁盘。"""
    urdf_path.parent.mkdir(parents=True, exist_ok=True)
    tip_mesh_name: Optional[str] = None
    for cap in get_link_geoms_local(spec):
        gt = str(getattr(cap, "geom_type", "capsule"))
        if cap.parent_joint_idx == 7 and gt in ("cone", "tri_pyramid"):
            h_tip = float(np.linalg.norm(np.asarray(cap.p1_local) - np.asarray(cap.p0_local)))
            tip_mesh_name = f"{urdf_path.stem}_tip_{gt}.obj"
            export_tip_obj_mesh(urdf_path.parent / tip_mesh_name, gt, cap.radius, h_tip)
            break
    urdf_path.write_text(build_urdf_string(spec, tip_mesh_filename=tip_mesh_name), encoding="utf-8")
    return urdf_path
