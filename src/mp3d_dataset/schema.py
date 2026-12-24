"""
数据集核心数据结构与序列化契约（MP3D-Synth v4 Core Data Schema）。

统一约定：
- 全局右手笛卡尔坐标系，+Z 竖直向上，长度米（m），角度弧度（rad），时间秒（s）；
- 所有单位四元数统一采用 [qx, qy, qz, qw]（标量在后）顺序；
- v4 真实工业资产 + 弹性多孔位 + 六大表面全覆盖百路径标准：
  - 2~5 台异构固定底座 6R 工业机械臂（70~75% 真实 Isaac Sim 工业 CAD 机器人 + 25~30% 参数化 6R，无第七轴滑轨），
    标配 F2 级 0.42~0.62m 细长折角点胶/焊枪与 0.50~0.85m 工业增高底座（Pedestal Riser）；
  - 融合真实白车身（本地标定 SUV + 公开跑车/轿车/掀背车/越野皮卡白车身）与全尺寸程序化白车身/工业 CSG/密封奇异壳体，
    单孔面积严格封顶、孔洞数量（2~10+）与相邻孔壁间距（0.08~0.45m）弹性取值；
  - 单模型 >= 100 条（100~220 条）完整 6-DoF 贴面目标路径，全覆盖六大语义表面区
    （内天花板 / 内侧板 / 内前后板 / 内底板折角 / 外天花板折槽 / <=10% 简单外路径），内腔占比 >= 80%；
  - 严守臂-工件零碰撞（支持 coal BVH 精确三角网格与凸包双模）、单臂零自碰、静态底座无重叠与全程 Home 连通，
    刻意解耦并量化动态臂间冲突度供阶段二多臂协同规划算法求解。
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
    工件封闭壳体上的规整紧致贯通孔洞定义（Tight Portal Specification）。

    记录孔洞中心、指向壳体外部的单位法向（入洞方向为 -entry_normal）、口径宽高、
    壁厚喉深与所连通的局部内腔包围盒。
    """

    portal_id: int
    name: str
    shape: str  # "rect" | "circle"
    center: List[float]  # 洞口中心世界坐标 [x, y, z]（m）
    entry_normal: List[float]  # 指向工件外部的单位法向
    tangent_u: List[float]  # 洞口平面主切向（宽度方向）
    tangent_v: List[float]  # 洞口平面副切向（高度方向）
    width: float  # 洞口宽度或直径（m）
    height: float  # 洞口高度或直径（m）
    wall_thickness: float  # 洞壁与喉颈厚度（m）
    cavity_depth: float  # 沿 -entry_normal 方向的内腔可用深度（m）
    cavity_bbox_min: List[float]
    cavity_bbox_max: List[float]


@dataclass
class InteriorCornerZone:
    """
    工件真实物理二面角/折角焊缝锚定区（用于生成贴面深角与 L 型拐角路径）。

    由壳体生成器沿真实的顶梁-立柱、尾门内框、门槛-侧壁、隔框-腹板交界线显式注册。
    """

    name: str
    p0: List[float]  # 折角交线起点 [x, y, z]
    p1: List[float]  # 折角交线终点 [x, y, z]
    bisector_in: List[float]  # 指向自由空域的二面角平分线单位向量（工艺离缝偏移方向）
    wall_normal_a: List[float]  # 壁面 A 指向自由空域的单位法向
    wall_normal_b: List[float]  # 壁面 B 指向自由空域的单位法向
    corner_side: List[float]  # 该角落所贴近的外壁朝向（指向外部，用于识别对侧跨窗！）
    is_interior: bool = True
    prefer_cross_body: bool = True
    l_bend_point: Optional[List[float]] = None  # 可选 L 型拐角中继顶点（p0 -> l_bend_point -> p1）


@dataclass
class ToolSpec:
    """末端刚体工业工具参数（End-Effector Tool Specification，v5.2 支持圆锥/正三角锥枪尖与尖端外延 TCP）。"""

    tool_type: str  # "straight_gun" | "angled_gun" | "l_bracket_tool"
    length: float  # 工具主干长度（m）
    radius: float  # 工具主干胶囊体半径（m）
    bend_angle_rad: float  # 末端折弯角度（rad，直枪为 0）
    tip_length: float  # 折弯后尖端段总长（m，含尖端外延）
    tcp_offset_xyz: List[float]
    tcp_offset_quat_xyzw: List[float]
    # v5.2 圆锥 / 三角锥末端扩展字段（默认兼容旧版）
    tip_shape: str = "cone"  # "cone" | "tri_pyramid" | "capsule"
    tip_base_radius: float = 0.017  # 锥体底面半径/外接圆半径（m）
    tip_tcp_extension_m: float = 0.008  # 自锥体尖端沿 +Z_tcp 向外延长至 TCP 的距离（5~10 mm）


@dataclass
class LinkGeomSpec:
    """连杆/工具碰撞原语参数（支持 Capsule、Cone 与 TriPyramid 三种精确几何）。"""

    name: str
    parent_joint_idx: int  # 0: 底座，1~6: 连杆 1~6，7: 末端工具
    p0_local: List[float]  # 胶囊起点 / 锥体底面中心
    p1_local: List[float]  # 胶囊终点 / 锥体尖端顶点（Apex）
    radius: float          # 胶囊半径 / 锥体底面半径（三角锥为外接圆半径）
    geom_type: str = "capsule"  # "capsule" | "cone" | "tri_pyramid"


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
    link_radii: List[float]
    base_height: float
    base_radius: float
    home_q: List[float]
    approx_reach: float
    tool: ToolSpec
    urdf_relpath: str = ""
    # v4 真实工业 CAD 机械臂扩展字段（全部带默认值，100% 向下兼容参数化 6R）
    joint_origins_rpy: List[List[float]] = field(default_factory=lambda: [[0.0, 0.0, 0.0] for _ in range(6)])
    flange_xyz: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    flange_rpy: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    custom_capsules: Optional[List[Dict[str, Any]]] = None
    asset_model_key: str = ""
    cad_mesh_dir: str = ""
    pedestal_height: float = 0.0
    paint_rgba: List[float] = field(default_factory=list)
    tool_mesh_relpath: str = ""


@dataclass
class TargetPathMeta:
    """单条 6-DoF 目标加工路径语义元信息（Schema v3.0 五类路径标准）。"""

    path_id: int
    # "cross_body_corner_seam" | "deep_corner_pocket_seam" | "interior_surface_handoff_seam"
    # | "tight_crease_exterior_seam" | "simple_accessible_seam"
    path_type: str
    reachability_mode: str  # "narrow_corridor" | "cross_body" | "multi_mode" | "simple"
    num_waypoints: int
    total_length_m: float
    standoff_m: float
    max_feed_speed_mps: float
    portal_id: int = -1  # 建议/邻近孔洞 ID
    entry_portal_id: int = -1  # 见证解实际穿入的孔洞 ID（对侧跨窗时为对面洞口！）
    is_interior: bool = False
    is_cross_body: bool = False  # True 表示由对侧机械臂跨窗/跨腔伸入远侧死角加工
    is_corner_seam: bool = False  # True 表示经双壁距离校验确属真实折角/死角缝
    surface_standoff_actual_m: float = 0.035  # 实测路点到工件三角网格的平均贴面距离（m）
    corridor_survival_rate: float = 1.0  # ±10° 关节微扰无工件碰存活率（越低越窄越难）
    # v4 六大语义表面区：interior_ceiling | interior_side_wall | interior_front_rear |
    # interior_floor_corner | exterior_ceiling_crease | simple_accessible_seam
    surface_zone: str = "interior_side_wall"
    # v4.1 涂装工站标定多尺度长度层级、几何形态与结构折痕接缝属性
    length_tier: str = "L2_medium"  # "L4_backbone" | "L3_long" | "L2_medium" | "L1_short"
    shape_class: str = "straight"   # "straight" | "smooth_arc" | "L_bend" | "U_or_Z_bend" | "multi_bend_3D"
    is_crease_seam: bool = False    # True 表示源自通用结构折痕/二面角/法兰接缝图
    is_mandatory_concave_seam: bool = False  # v5.1 True 表示 Phase-0 强制优先生成的直角/锐角内凹接缝
    concave_angle_deg: float = 180.0         # v5.1 实测内凹二面角（°，<=95° 为锐角/直角深凹缝）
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
    j123_range_rad: float = 0.0
    entry_portal_id: int = -1
    is_cross_body: bool = False
    corridor_survival_rate: float = 1.0


@dataclass
class VerificationSummary:
    """
    独立零信任终检报告摘要（v3 贴面深角 + 解耦动态臂间干涉版）。

    硬验收红线：
    - workpiece_collisions == 0 & min_workpiece_clearance_m > 0
    - self_collisions == 0 & static_base_collisions == 0
    - joint_limit_violations == 0 & vel_limit_violations == 0
    - home_to_start_verified == True
    - path_coverage_ratio == 1.0 且 6-DoF 误差达标

    质量与协同挑战连续指标（供阶段二算法与质量审计分析）：
    - inter_robot_collisions / min_inter_robot_clearance_m
    - avg_j123_work_range_rad / max_j123_work_range_rad
    - avg_path_surface_dist_mm / avg_corridor_survival_rate
    """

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
    home_to_start_verified: bool = True
    avg_j123_work_range_rad: float = 0.0
    max_j123_work_range_rad: float = 0.0
    avg_path_surface_dist_mm: float = 0.0
    avg_corridor_survival_rate: float = 1.0
    zone_coverage_ok: bool = True
    non_straight_length_ratio: float = 0.0
    crease_seam_ratio: float = 0.0
    long_backbone_length_ratio: float = 0.0
    interior_l4_ratio: float = 0.0
    interior_l3_ratio: float = 0.0
    failure_reasons: List[str] = field(default_factory=list)


@dataclass
class SceneMetadata:
    """单场景完整元信息（MP3D-Synth v3 全高难贴面深角标准）。"""

    scene_id: str
    split: str
    seed: int
    difficulty: str  # 统一为 "hard"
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
    num_cross_body_paths: int = 0
    num_corner_paths: int = 0
    num_narrow_corridor_paths: int = 0
    num_simple_paths: int = 0
    avg_corridor_survival_rate: float = 1.0
    avg_path_surface_dist_mm: float = 0.0
    max_shell_opening_m: float = 0.0
    shell_open_area_ratio: float = 0.0
    # v4 新增真实资产、碰撞模式、六区分布与弹性孔洞审计字段
    workpiece_source: str = "procedural"  # "local_biw" | "public_biw" | "procedural"
    collision_mode: str = "bvh"  # "bvh" | "hulls"
    num_real_cad_robots: int = 0
    robot_models: List[str] = field(default_factory=list)
    zone_path_counts: Dict[str, int] = field(default_factory=dict)
    min_portal_wall_gap_m: float = 0.0
    max_portal_area_m2: float = 0.0
    # v4.1 / v4.2 涂装工站标定多尺度、结构折痕与内腔角落长缝分布审计字段
    num_long_backbone_paths: int = 0
    num_interior_long_backbone_paths: int = 0
    interior_l4_ratio: float = 0.0
    interior_l3_ratio: float = 0.0
    long_backbone_length_ratio: float = 0.0
    non_straight_length_ratio: float = 0.0
    crease_seam_ratio: float = 0.0
    length_tier_counts: Dict[str, int] = field(default_factory=dict)
    shape_class_counts: Dict[str, int] = field(default_factory=dict)
    # v5 / v5.1 多尺度工艺微细节与强制内凹接缝审计字段（向后兼容带默认值）
    detail_displacement_rms_mm: float = 0.0
    sharp_edge_ratio: float = 0.0
    exterior_sharp_edge_ratio: float = 0.0
    interior_sharp_edge_ratio: float = 0.0
    mean_curvature_p90: float = 0.0
    num_mfg_features: int = 0
    num_mandatory_concave_paths: int = 0
    concave_dihedral_seam_ratio: float = 0.0
    schema_version: str = "5.2"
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
    """从 portals.json 加载孔洞列表。"""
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
