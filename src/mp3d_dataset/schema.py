"""
数据集核心数据结构与序列化契约（MP3D-Synth v2 Core Data Schema）。

统一约定：
- 全局右手笛卡尔坐标系，+Z 竖直向上，长度米（m），角度弧度（rad），时间秒（s）；
- 所有单位四元数统一采用 [qx, qy, qz, qw]（标量在后）顺序；
- v2 全高难标准：2~5 台粗壮实体异构 6R 臂、2.6~3.8m 封闭多腔带紧致窄洞工件、
  严守臂-工件零碰撞与静态底座无干涉，保留并量化多机动态臂间干涉供阶段二算法求解。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class PortalSpec:
    """
    工件封闭壳体上的规整贯通孔洞定义（Portal / Narrow Opening Specification）。

    记录孔洞中心、指向壳体外部的法向（入洞方向为 -entry_normal）、规则口径与内腔深度，
    用于引导深腔路径生成、机械臂穿洞对准与孔洞收口边框强化。
    """

    portal_id: int
    name: str
    shape: str  # "rect" | "circle" | "arch"
    center: List[float]  # 洞口中心世界坐标 [x, y, z]（m）
    entry_normal: List[float]  # 指向工件外部的单位法向（m）
    tangent_u: List[float]  # 洞口平面主切向（宽度方向）
    tangent_v: List[float]  # 洞口平面副切向（高度方向）
    width: float  # 洞口宽度或直径（m）
    height: float  # 洞口高度或直径（m）
    wall_thickness: float  # 洞壁厚度（m）
    cavity_depth: float  # 沿 -entry_normal 方向的内腔可用深度（m）
    cavity_bbox_min: List[float]  # 该洞口通达的局部内腔包围盒下界
    cavity_bbox_max: List[float]  # 该洞口通达的局部内腔包围盒上界


@dataclass
class ToolSpec:
    """末端刚体工业工具参数（End-Effector Tool Specification）。"""

    tool_type: str  # "straight_gun" | "angled_gun" | "l_bracket_tool"
    length: float  # 工具主干长度（m）
    radius: float  # 工具胶囊体半径（m）
    bend_angle_rad: float  # 末端折弯角度（rad，直枪为 0）
    tip_length: float  # 折弯后尖端段长度（m）
    tcp_offset_xyz: List[float]  # 相对法兰坐标系的 TCP 位置偏置 [x, y, z]（m）
    tcp_offset_quat_xyzw: List[float]  # 相对法兰坐标系的 TCP 姿态四元数 [qx, qy, qz, qw]


@dataclass
class LinkGeomSpec:
    """连杆胶囊体碰撞几何参数（Link Capsule Geometry）。"""

    name: str
    parent_joint_idx: int  # 0: 底座，1~6: 连杆 1~6，7: 末端工具
    p0_local: List[float]
    p1_local: List[float]
    radius: float


@dataclass
class ManipulatorSpec:
    """异构固定底座 6 轴串联工业实体机械臂参数定义（Heterogeneous Fixed-Base 6-DoF Manipulator）。"""

    robot_id: int
    name: str
    family: str  # "industrial_spherical" | "offset_wrist" | "compact_bent_elbow"
    mount_type: str  # "floor" | "ceiling" | "wall" | "tilted"
    base_position: List[float]
    base_quaternion_xyzw: List[float]
    joint_origins_xyz: List[List[float]]
    joint_axes: List[List[float]]
    joint_lower_limits: List[float]
    joint_upper_limits: List[float]
    joint_max_vel: List[float]
    joint_max_acc: List[float]
    link_radii: List[float]  # 长度 7（底座 + 6 根粗壮连杆半径，m）
    base_height: float
    base_radius: float
    home_q: List[float]
    approx_reach: float
    tool: ToolSpec
    urdf_relpath: str = ""


@dataclass
class TargetPathMeta:
    """单条 6-DoF 目标加工路径语义元信息。"""

    path_id: int
    path_type: str  # "portal_interior_seam" | "portal_rim_seam" | "cross_portal_handoff_seam" | "exterior_surface_seam"
    reachability_mode: str  # "narrow_portal" | "multi_mode"
    num_waypoints: int
    total_length_m: float
    standoff_m: float
    max_feed_speed_mps: float
    portal_id: int = -1  # >=0 表示经由指定孔洞进入深腔加工，-1 表示外部路径
    is_interior: bool = False
    bidirectional: bool = True
    splittable: bool = True


@dataclass
class TargetPath:
    """完整 6-DoF 目标加工路径对象。"""

    meta: TargetPathMeta
    positions: np.ndarray  # (L, 3)
    quaternions_xyzw: np.ndarray  # (L, 4)
    arc_lengths: np.ndarray  # (L,)


@dataclass
class PathSegmentAssignment:
    """见证解中的单段路径分配记录（支持双向遍历与中途换臂分段）。"""

    path_id: int
    segment_id: int
    robot_id: int
    start_wp_idx: int
    end_wp_idx: int
    direction: int  # +1 正向，-1 反向
    t_start: float
    t_end: float
    start_frame_idx: int
    end_frame_idx: int
    j123_range_rad: float = 0.0  # 该加工段内前三轴最大角位移幅度（rad）


@dataclass
class VerificationSummary:
    """
    独立零信任终检报告摘要（v2 解耦臂间动态干涉版）。

    硬验收红线：
    - workpiece_collisions == 0（全程 Home->进洞->加工->退洞->Home 臂-工件绝对零碰）
    - self_collisions == 0（单臂零自碰）
    - static_base_collisions == 0（固定底座间无静态重叠）
    - joint_limit_violations == 0 & vel_limit_violations == 0
    - home_to_start_verified == True（每台臂严格由 home_q 出发并回归）
    - path_coverage_ratio == 1.0 且 6-DoF 误差达标

    协同挑战统计项（不判失败，供阶段二协同算法评估臂间冲突强度）：
    - inter_robot_collisions（多臂并行见证轨迹中的动态臂间干涉帧数）
    - min_inter_robot_clearance_m
    """

    passed: bool
    num_frames_checked: int
    workpiece_collisions: int
    inter_robot_collisions: int  # 仅作协同冲突度统计，不触发失败
    self_collisions: int
    static_base_collisions: int
    joint_limit_violations: int
    vel_limit_violations: int
    min_workpiece_clearance_m: float
    min_inter_robot_clearance_m: float
    max_pos_error_m: float
    max_rot_error_rad: float
    path_coverage_ratio: float
    home_to_start_verified: bool = True
    avg_j123_work_range_rad: float = 0.0
    max_j123_work_range_rad: float = 0.0
    failure_reasons: List[str] = field(default_factory=list)


@dataclass
class SceneMetadata:
    """单场景完整元信息（MP3D-Synth v2 统一全高难标准）。"""

    scene_id: str
    split: str
    seed: int
    difficulty: str  # 统一为 "hard"（全高难标准，通过连续指标描述复杂度）
    topology_family: str  # "automotive_biw" | "industrial_csg" | "exotic_topology"
    topology_subtype: str
    layout_type: str
    num_robots: int
    num_portals: int
    num_paths: int
    num_interior_paths: int
    num_handoff_paths: int
    num_multi_arm_reachable_paths: int
    total_path_length_m: float
    workpiece_bbox_min: List[float]
    workpiece_bbox_max: List[float]
    workpiece_extents_m: List[float]
    workpiece_num_vertices: int
    workpiece_num_faces: int
    workpiece_num_convex_hulls: int
    target_clearance_m: float
    witness_makespan_s: float
    avg_j123_work_range_rad: float = 0.0
    inter_robot_conflict_frames: int = 0
    schema_version: str = "2.0"
    units: Dict[str, str] = field(
        default_factory=lambda: {
            "length": "m",
            "angle": "rad",
            "time": "s",
            "quaternion_order": "xyzw",
            "coordinate_frame": "right_handed_world_z_up",
        }
    )
    verification: Optional[VerificationSummary] = None


def save_portals(scene_dir: Path, portals: List[PortalSpec]) -> None:
    """将工件孔洞定义列表保存至 portals.json。"""
    with open(scene_dir / "portals.json", "w", encoding="utf-8") as f:
        json.dump([asdict(p) for p in portals], f, ensure_ascii=False, indent=2)


def load_portals(scene_dir: Path) -> List[PortalSpec]:
    """从 portals.json 加载孔洞列表（若旧场景无此文件则返回空列表）。"""
    path = scene_dir / "portals.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [PortalSpec(**item) for item in json.load(f)]


def save_paths(scene_dir: Path, paths: List[TargetPath]) -> None:
    """将目标路径列表序列化写入 paths.npz 与 paths_meta.json。"""
    arrays: Dict[str, Any] = {"num_paths": np.array(len(paths), dtype=np.int32)}
    metas: List[Dict[str, Any]] = []
    for p in paths:
        pid = p.meta.path_id
        arrays[f"path_{pid}_positions"] = np.asarray(p.positions, dtype=np.float64)
        arrays[f"path_{pid}_quaternions"] = np.asarray(p.quaternions_xyzw, dtype=np.float64)
        arrays[f"path_{pid}_arc_lengths"] = np.asarray(p.arc_lengths, dtype=np.float64)
        metas.append(asdict(p.meta))
    np.savez_compressed(scene_dir / "paths.npz", **arrays)
    with open(scene_dir / "paths_meta.json", "w", encoding="utf-8") as f:
        json.dump(metas, f, ensure_ascii=False, indent=2)


def load_paths(scene_dir: Path) -> List[TargetPath]:
    """从磁盘加载 paths.npz 与 paths_meta.json。"""
    with open(scene_dir / "paths_meta.json", "r", encoding="utf-8") as f:
        metas_raw = json.load(f)
    data = np.load(scene_dir / "paths.npz")
    paths: List[TargetPath] = []
    for m_dict in metas_raw:
        meta = TargetPathMeta(**m_dict)
        pid = meta.path_id
        paths.append(
            TargetPath(
                meta=meta,
                positions=np.asarray(data[f"path_{pid}_positions"], dtype=np.float64),
                quaternions_xyzw=np.asarray(data[f"path_{pid}_quaternions"], dtype=np.float64),
                arc_lengths=np.asarray(data[f"path_{pid}_arc_lengths"], dtype=np.float64),
            )
        )
    return paths


def save_convex_hulls(scene_dir: Path, hulls: List[Tuple[np.ndarray, np.ndarray]]) -> None:
    """将工件凸分解碰撞体集合保存为 workpiece_collision.npz。"""
    arrays: Dict[str, Any] = {"num_hulls": np.array(len(hulls), dtype=np.int32)}
    for i, (verts, faces) in enumerate(hulls):
        arrays[f"hull_{i}_vertices"] = np.asarray(verts, dtype=np.float64)
        arrays[f"hull_{i}_faces"] = np.asarray(faces, dtype=np.int32)
    np.savez_compressed(scene_dir / "workpiece_collision.npz", **arrays)


def load_convex_hulls(scene_dir: Path) -> List[Tuple[np.ndarray, np.ndarray]]:
    """从 workpiece_collision.npz 加载凸包列表。"""
    data = np.load(scene_dir / "workpiece_collision.npz")
    n = int(data["num_hulls"])
    hulls: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(n):
        verts = np.asarray(data[f"hull_{i}_vertices"], dtype=np.float64)
        faces = np.asarray(data[f"hull_{i}_faces"], dtype=np.int32)
        hulls.append((verts, faces))
    return hulls


def save_witness_solution(
    scene_dir: Path,
    timestamps: np.ndarray,
    joint_trajectories: np.ndarray,
    assignments: List[PathSegmentAssignment],
    witness_makespan: float,
) -> None:
    """保存构造期完整可行见证解至 witness_solution.npz。"""
    assign_json = json.dumps([asdict(a) for a in assignments], ensure_ascii=False)
    np.savez_compressed(
        scene_dir / "witness_solution.npz",
        timestamps=np.asarray(timestamps, dtype=np.float64),
        joint_trajectories=np.asarray(joint_trajectories, dtype=np.float64),
        assignments_json=np.array(assign_json),
        witness_makespan=np.array(float(witness_makespan), dtype=np.float64),
    )


def load_witness_solution(
    scene_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, List[PathSegmentAssignment], float]:
    """从 witness_solution.npz 读取见证解。"""
    data = np.load(scene_dir / "witness_solution.npz", allow_pickle=False)
    timestamps = np.asarray(data["timestamps"], dtype=np.float64)
    joint_trajectories = np.asarray(data["joint_trajectories"], dtype=np.float64)
    assign_raw = json.loads(str(data["assignments_json"].item()))
    assignments = [PathSegmentAssignment(**item) for item in assign_raw]
    makespan = float(data["witness_makespan"].item())
    return timestamps, joint_trajectories, assignments, makespan


def save_robots_json(scene_dir: Path, robots: List[ManipulatorSpec]) -> None:
    """保存所有异构机械臂参数至 robots/robots.json。"""
    robots_dir = scene_dir / "robots"
    robots_dir.mkdir(parents=True, exist_ok=True)
    with open(robots_dir / "robots.json", "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in robots], f, ensure_ascii=False, indent=2)


def load_robots_json(scene_dir: Path) -> List[ManipulatorSpec]:
    """从 robots/robots.json 加载异构机械臂列表。"""
    with open(scene_dir / "robots" / "robots.json", "r", encoding="utf-8") as f:
        raw_list = json.load(f)
    robots: List[ManipulatorSpec] = []
    for item in raw_list:
        tool_dict = item.pop("tool")
        robots.append(ManipulatorSpec(**item, tool=ToolSpec(**tool_dict)))
    return robots


def save_scene_metadata(scene_dir: Path, meta: SceneMetadata) -> None:
    """保存场景级 metadata.json。"""
    with open(scene_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(asdict(meta), f, ensure_ascii=False, indent=2)


def load_scene_metadata(scene_dir: Path) -> SceneMetadata:
    """从 metadata.json 加载场景级元信息。"""
    with open(scene_dir / "metadata.json", "r", encoding="utf-8") as f:
        raw = json.load(f)
    ver_raw = raw.pop("verification", None)
    ver = VerificationSummary(**ver_raw) if ver_raw is not None else None
    return SceneMetadata(**raw, verification=ver)
