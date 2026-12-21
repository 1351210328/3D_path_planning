"""
数据集核心数据结构与序列化契约（Core Data Schema & Serialization）。

本模块统一约定：
- 全局右手笛卡尔坐标系，长度单位米（m），角度单位弧度（rad），时间单位秒（s）；
- 所有单位四元数均采用 [qx, qy, qz, qw]（标量在后）顺序。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ToolSpec:
    """末端刚体工具参数（End-Effector Tool Specification）。"""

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
    parent_joint_idx: int  # 所属运动学关节索引（0 表示底座，1~6 表示连杆 1~6，7 表示工具）
    p0_local: List[float]  # 连杆局部坐标系下胶囊体起点 [x, y, z]
    p1_local: List[float]  # 连杆局部坐标系下胶囊体终点 [x, y, z]
    radius: float  # 胶囊体半径（m）


@dataclass
class ManipulatorSpec:
    """
    异构固定底座 6 轴串联机械臂参数定义（Heterogeneous Fixed-Base 6-DoF Manipulator）。

    通过关节相对偏移与旋转轴定义完整运动学树，既支持标准工业球形腕构型，
    也支持偏置腕与紧凑折臂构型。
    """

    robot_id: int
    name: str
    family: str  # "industrial_spherical" | "offset_wrist" | "compact_bent_elbow"
    mount_type: str  # "floor" | "ceiling" | "wall" | "tilted"
    base_position: List[float]  # 底座在世界系的位置 [x, y, z]（m）
    base_quaternion_xyzw: List[float]  # 底座在世界系的姿态 [qx, qy, qz, qw]
    # 6 个关节在父连杆局部系下的平移偏移与旋转轴
    joint_origins_xyz: List[List[float]]  # 长度 6，每项 [x, y, z]
    joint_axes: List[List[float]]  # 长度 6，每项单位轴向量
    joint_lower_limits: List[float]  # 长度 6（rad）
    joint_upper_limits: List[float]  # 长度 6（rad）
    joint_max_vel: List[float]  # 长度 6（rad/s）
    joint_max_acc: List[float]  # 长度 6（rad/s^2）
    link_radii: List[float]  # 长度 7（底座 + 6 根连杆半径，m）
    base_height: float  # 底座柱体高度（m）
    base_radius: float  # 底座半径（m）
    home_q: List[float]  # 安全初始关节角（rad，长度 6）
    approx_reach: float  # 近似最大工作半径（m）
    tool: ToolSpec
    urdf_relpath: str = ""  # 相对场景目录的 URDF 文件路径


@dataclass
class TargetPathMeta:
    """单条 6-DoF 目标路径的语义元信息（Target Path Metadata）。"""

    path_id: int
    path_type: str  # "surface_seam" | "free_space_curve" | "long_handoff_seam"
    reachability_mode: str  # "multi_mode" | "narrow_mode"
    num_waypoints: int
    total_length_m: float
    standoff_m: float  # 工艺离缝余量（自由空间路径为 0）
    max_feed_speed_mps: float  # 推荐最大加工进给线速度（m/s）
    bidirectional: bool = True
    splittable: bool = True


@dataclass
class TargetPath:
    """完整的 6-DoF 目标加工路径对象（含数值路点与元信息）。"""

    meta: TargetPathMeta
    positions: np.ndarray  # shape (L, 3), float64
    quaternions_xyzw: np.ndarray  # shape (L, 4), float64，单位四元数
    arc_lengths: np.ndarray  # shape (L,), float64，单调递增累计弧长


@dataclass
class PathSegmentAssignment:
    """
    见证解中的单段路径分配记录（Segment Assignment in Witness Solution）。

    允许一条目标路径由多台机械臂分段接力完成，每段支持正向或反向遍历。
    """

    path_id: int
    segment_id: int
    robot_id: int
    start_wp_idx: int  # 闭区间起点路点索引（含，始终 <= end_wp_idx）
    end_wp_idx: int  # 闭区间终点路点索引（含）
    direction: int  # +1 表示正向（start -> end），-1 表示反向（end -> start）
    t_start: float  # 该段加工开始时间（s）
    t_end: float  # 该段加工结束时间（s）
    start_frame_idx: int  # 对应同步轨迹数组中的起始帧索引
    end_frame_idx: int  # 对应同步轨迹数组中的结束帧索引


@dataclass
class VerificationSummary:
    """独立零信任终检报告摘要（Zero-Trust Verification Summary）。"""

    passed: bool
    num_frames_checked: int
    workpiece_collisions: int
    inter_robot_collisions: int
    self_collisions: int
    joint_limit_violations: int
    vel_limit_violations: int
    min_workpiece_clearance_m: float
    min_inter_robot_clearance_m: float
    max_pos_error_m: float
    max_rot_error_rad: float
    path_coverage_ratio: float
    failure_reasons: List[str] = field(default_factory=list)


@dataclass
class SceneMetadata:
    """单场景完整元信息（Scene-Level Metadata）。"""

    scene_id: str
    split: str  # "train" | "val" | "test"
    seed: int
    difficulty: str  # "easy" | "medium" | "hard"
    topology_family: str  # "automotive_biw" | "industrial_csg" | "exotic_topology"
    topology_subtype: str  # 具体子类型标签（如 "sedan_shell", "gyroid_tpms" 等）
    layout_type: str  # 工位布局模式
    num_robots: int
    num_paths: int
    num_handoff_paths: int  # 实际由 >=2 台机械臂分段完成的路径数
    num_multi_arm_reachable_paths: int  # 同时被 >=2 台臂可达或分段协作的路径数
    total_path_length_m: float
    workpiece_bbox_min: List[float]
    workpiece_bbox_max: List[float]
    workpiece_num_vertices: int
    workpiece_num_faces: int
    workpiece_num_convex_hulls: int
    target_clearance_m: float
    witness_makespan_s: float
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
    """将 CoACD 凸分解碰撞体集合保存为 workpiece_collision.npz。"""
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
