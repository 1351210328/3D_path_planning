"""
MP3D-Synth v6.0 独立核心数据结构定义（Zero-Legacy Schema v6.0）。

所有坐标采用右手笛卡尔世界坐标系（米 `m`），旋转采用四元数 `[qx, qy, qz, qw]`（与 SciPy/Pinocchio 一致）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import numpy as np


@dataclass
class PortalSpec:
    """工件壳体上的贯通门窗/圆孔/开放舱口语义描述。"""

    portal_id: int
    name: str
    shape: str                              # "rect" | "circle"
    center: List[float]                     # [x, y, z]
    entry_normal: List[float]               # 指向工件外侧的单位法向
    tangent_u: List[float]
    tangent_v: List[float]
    width: float
    height: float
    wall_thickness: float
    cavity_depth: float
    cavity_bbox_min: List[float]
    cavity_bbox_max: List[float]


@dataclass
class InteriorCornerZone:
    """工件内腔显式注册的结构化板件交线/折角锚区。"""

    name: str
    p0: List[float]
    p1: List[float]
    bisector_in: List[float]
    wall_normal_a: List[float]
    wall_normal_b: List[float]
    corner_side: List[float]
    is_interior: bool = True
    prefer_cross_body: bool = False
    l_bend_point: Optional[List[float]] = None


@dataclass
class ToolSpec:
    """机械臂末端刚体工业工具参数（圆锥/正三角锥枪尖 + 5~10 mm 尖端外延 TCP）。"""

    tool_type: str                          # "straight_gun" | "angled_gun" | "l_bracket_tool"
    length: float
    radius: float
    bend_angle_rad: float
    tip_length: float
    tcp_offset_xyz: List[float]
    tcp_offset_quat_xyzw: List[float]
    tip_shape: str = "cone"                 # "cone" | "tri_pyramid"
    tip_base_radius: float = 0.017
    tip_tcp_extension_m: float = 0.008


@dataclass
class LinkGeomSpec:
    """机械臂单个连杆/枪尖的局部碰撞与视觉几何原语。"""

    name: str
    parent_joint_idx: int                   # 0=base, 1..6=link_1..6, 7=tool_link
    p0_local: List[float]
    p1_local: List[float]
    radius: float
    geom_type: str = "capsule"              # "capsule" | "cone" | "tri_pyramid"


@dataclass
class ManipulatorSpec:
    """单台固定底座 6 轴串联工业机械臂完整规格（兼容真实 Isaac Sim CAD 与参数化 6R）。"""

    robot_id: int
    name: str
    family: str
    mount_type: str                         # "floor" | "ceiling" | "wall" | "tilted"
    base_position: List[float]
    base_quaternion_xyzw: List[float]
    joint_origins_xyz: List[List[float]]
    joint_axes: List[List[float]]
    joint_lower_limits: List[float]
    joint_upper_limits: List[float]
    joint_max_vel: List[float]
    joint_max_acc: List[float]
    link_radii: List[float]
    base_height: float
    base_radius: float
    home_q: List[float]
    approx_reach: float
    tool: ToolSpec
    urdf_relpath: str
    asset_brand: str = ""
    asset_model_key: str = ""
    cad_mesh_dir: str = ""
    pedestal_height: float = 0.0
    paint_rgba: List[float] = field(default_factory=lambda: [0.92, 0.50, 0.14, 1.0])
    visual_mesh_relpaths: List[str] = field(default_factory=list)
    tool_mesh_relpath: str = ""
    custom_capsules: List[Dict[str, Any]] = field(default_factory=list)
    joint_origins_rpy: List[List[float]] = field(default_factory=list)
    flange_xyz: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    flange_rpy: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])


@dataclass
class TargetPathMeta:
    """单条 6-DoF 目标加工路径的元数据。"""

    path_id: int
    path_type: str
    reachability_mode: str
    num_waypoints: int
    total_length_m: float
    standoff_m: float
    max_feed_speed_mps: float
    portal_id: int = -1
    entry_portal_id: int = -1
    is_interior: bool = False
    is_cross_body: bool = False
    is_corner_seam: bool = False
    surface_standoff_actual_m: float = 0.009
    corridor_survival_rate: float = 1.0
    surface_zone: str = "interior_side_wall"
    length_tier: str = "L2_medium"
    shape_class: str = "curved_arc"
    is_crease_seam: bool = False
    is_mandatory_concave_seam: bool = False
    concave_angle_deg: float = 180.0
    bidirectional: bool = True
    splittable: bool = True


@dataclass
class TargetPath:
    """单条完整 6-DoF 固定位姿目标加工路径。"""

    meta: TargetPathMeta
    positions: np.ndarray                   # (K, 3) float64
    quaternions_xyzw: np.ndarray            # (K, 4) float64
    arc_lengths: np.ndarray                 # (K,) float64


@dataclass
class PathSegmentAssignment:
    """保底见证解中单段加工任务分配记录（支持换臂分段覆盖）。"""

    path_id: int
    segment_id: int
    robot_id: int
    start_wp_idx: int
    end_wp_idx: int
    direction: int                          # +1 正向 | -1 反向
    start_frame_idx: int
    end_frame_idx: int
    entry_portal_id: int = -1


@dataclass
class VerificationSummary:
    """独立磁盘重载零信任终检报告。"""

    passed: bool
    num_frames_checked: int
    workpiece_collisions: int
    inter_robot_collisions: int
    self_collisions: int
    static_base_collisions: int
    joint_limit_violations: int
    vel_limit_violations: int
    min_workpiece_clearance_m: float
    min_inter_robot_clearance_m: float
    max_pos_error_m: float
    max_rot_error_rad: float
    path_coverage_ratio: float
    home_to_start_verified: bool
    avg_j123_work_range_rad: float = 0.0
    max_j123_work_range_rad: float = 0.0
    avg_path_surface_dist_mm: float = 0.0
    avg_corridor_survival_rate: float = 1.0
    gpu_prescreen_used: bool = False
    cpu_exact_frames_checked: int = 0
    failure_reasons: List[str] = field(default_factory=list)


@dataclass
class SceneMetadata:
    """MP3D-Synth v6.0 场景级完整元数据清单。"""

    scene_id: str
    split: str
    shard_id: str
    seed: int
    difficulty: str
    topology_family: str
    topology_subtype: str
    size_tier: str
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
    workpiece_mesh_relpath: str
    witness_makespan_s: float
    avg_j123_work_range_rad: float
    inter_robot_conflict_frames: int
    num_cross_body_paths: int
    num_corner_paths: int
    num_narrow_corridor_paths: int
    num_simple_paths: int
    avg_corridor_survival_rate: float
    avg_path_surface_dist_mm: float
    min_robot_base_dist_m: float
    min_same_side_overlap_m: float
    x_balance_neg_ratio: float
    y_balance_neg_ratio: float
    per_robot_seg_counts: Dict[str, int]
    max_shell_opening_m: float
    shell_open_area_ratio: float
    workpiece_source: str = "procedural"
    backend_used: str = "gpu_warp"
    build_elapsed_s: float = 0.0
    num_real_cad_robots: int = 0
    robot_models: List[str] = field(default_factory=list)
    zone_path_counts: Dict[str, int] = field(default_factory=dict)
    num_long_backbone_paths: int = 0
    num_interior_long_backbone_paths: int = 0
    interior_l4_ratio: float = 0.0
    interior_l3_ratio: float = 0.0
    non_straight_length_ratio: float = 0.0
    crease_seam_ratio: float = 0.0
    length_tier_counts: Dict[str, int] = field(default_factory=dict)
    shape_class_counts: Dict[str, int] = field(default_factory=dict)
    detail_displacement_rms_mm: float = 0.0
    exterior_sharp_edge_ratio: float = 0.0
    interior_sharp_edge_ratio: float = 0.0
    mean_curvature_p90: float = 0.0
    num_mfg_features: int = 0
    num_mandatory_concave_paths: int = 0
    concave_dihedral_seam_ratio: float = 0.0
    schema_version: str = "6.0"
    verification: Optional[VerificationSummary] = None


# ============================================================================
# 标准化无依赖磁盘读写辅助（JSON + 压缩 NPZ）
# ============================================================================

def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def save_robots_json(scene_dir: Path, robots: List[ManipulatorSpec]) -> None:
    save_json(scene_dir / "robots" / "robots_spec.json", [asdict(r) for r in robots])


def load_robots_json(scene_dir: Path) -> List[ManipulatorSpec]:
    raw = json.loads((scene_dir / "robots" / "robots_spec.json").read_text(encoding="utf-8"))
    out: List[ManipulatorSpec] = []
    for item in raw:
        d = dict(item)
        d["tool"] = ToolSpec(**d["tool"])
        out.append(ManipulatorSpec(**d))
    return out


def save_portals_json(scene_dir: Path, portals: List[PortalSpec]) -> None:
    save_json(scene_dir / "portals.json", [asdict(p) for p in portals])


def load_portals_json(scene_dir: Path) -> List[PortalSpec]:
    p = scene_dir / "portals.json"
    if not p.exists():
        return []
    return [PortalSpec(**it) for it in json.loads(p.read_text(encoding="utf-8"))]


def save_paths_bundle(scene_dir: Path, paths: List[TargetPath]) -> None:
    metas = [asdict(p.meta) for p in paths]
    save_json(scene_dir / "paths_meta.json", metas)
    arrays: Dict[str, np.ndarray] = {}
    for p in paths:
        pid = p.meta.path_id
        arrays[f"pos_{pid}"] = np.asarray(p.positions, dtype=np.float32)
        arrays[f"quat_{pid}"] = np.asarray(p.quaternions_xyzw, dtype=np.float32)
        arrays[f"arc_{pid}"] = np.asarray(p.arc_lengths, dtype=np.float32)
    np.savez_compressed(scene_dir / "paths.npz", **arrays)


def load_paths_bundle(scene_dir: Path) -> List[TargetPath]:
    metas = json.loads((scene_dir / "paths_meta.json").read_text(encoding="utf-8"))
    data = np.load(scene_dir / "paths.npz")
    out: List[TargetPath] = []
    for m in metas:
        meta = TargetPathMeta(**m)
        pid = meta.path_id
        out.append(
            TargetPath(
                meta=meta,
                positions=np.asarray(data[f"pos_{pid}"], dtype=np.float64),
                quaternions_xyzw=np.asarray(data[f"quat_{pid}"], dtype=np.float64),
                arc_lengths=np.asarray(data[f"arc_{pid}"], dtype=np.float64),
            )
        )
    return out


def save_witness_bundle(
    scene_dir: Path,
    timestamps: np.ndarray,
    joint_trajectories: np.ndarray,
    assignments: List[PathSegmentAssignment],
    witness_makespan: float,
) -> None:
    np.savez_compressed(
        scene_dir / "witness_solution.npz",
        timestamps=np.asarray(timestamps, dtype=np.float32),
        joint_trajectories=np.asarray(joint_trajectories, dtype=np.float32),
        assignments_json=np.array(json.dumps([asdict(a) for a in assignments], ensure_ascii=False)),
        witness_makespan_s=np.array(float(witness_makespan), dtype=np.float64),
    )


def load_witness_bundle(scene_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[PathSegmentAssignment], float]:
    data = np.load(scene_dir / "witness_solution.npz", allow_pickle=False)
    ts = np.asarray(data["timestamps"], dtype=np.float64)
    trajs = np.asarray(data["joint_trajectories"], dtype=np.float64)
    raw_a = json.loads(str(data["assignments_json"].item()))
    assigns = [PathSegmentAssignment(**a) for a in raw_a]
    makespan = float(data["witness_makespan_s"].item())
    return ts, trajs, assigns, makespan


def save_scene_metadata(scene_dir: Path, meta: SceneMetadata) -> None:
    save_json(scene_dir / "metadata.json", asdict(meta))


def load_scene_metadata(scene_dir: Path) -> SceneMetadata:
    raw = json.loads((scene_dir / "metadata.json").read_text(encoding="utf-8"))
    if raw.get("verification") is not None:
        raw["verification"] = VerificationSummary(**raw["verification"])
    return SceneMetadata(**raw)
