"""
MP3D-Synth v6.0 单一真相源约束配置（Single Source of Truth Configuration）。

将分散在旧版十余个文件中的全部物理/工艺/几何/调度参数集中管理，
后续任何规则修改只需调整本配置或 YAML 覆盖，无需深入内核四处翻找魔数。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class StandoffConfig:
    """5–15 mm 极紧贴面离缝约束（Tight Surface Standoff Constraints）。"""

    target_min_m: float = 0.0070          # 目标离缝采样下界（7.0 mm）
    target_max_m: float = 0.0130          # 目标离缝采样上界（13.0 mm）
    mean_min_m: float = 0.0048            # 单条路径精确 BVH 均值离缝硬下限（4.8 mm）
    mean_max_m: float = 0.0155            # 单条路径精确 BVH 均值离缝硬上限（15.5 mm）
    point_min_m: float = 0.0042           # 逐路点最小防穿模净空（4.2 mm）
    point_max_m: float = 0.0205           # 局部三面死角逐点最大允许离缝（20.5 mm）
    chord_clear_m: float = 0.0020         # 相邻路点弦中点最小防切肉净空（2.0 mm）
    path_step_m: float = 0.024            # 路径重采样加密步距（24 mm）
    shell_clearance_procedural_m: float = 0.0035  # 程序化厚壳规划净空（3.5 mm）
    shell_clearance_real_biw_m: float = 0.0048    # 真实薄壁冲压件规划净空（4.8 mm）


@dataclass
class ToolTipConfig:
    """圆锥（Cone）与正三角锥（Triangular Pyramid）末端枪尖及 5–10 mm 尖端外延 TCP 约束。"""

    allowed_shapes: Tuple[str, ...] = ("cone", "tri_pyramid")
    tcp_extension_range_m: Tuple[float, float] = (0.005, 0.010)    # 锥尖沿 +Z_tcp 向外延申 5~10 mm
    cone_base_radius_range_m: Tuple[float, float] = (0.015, 0.019)
    pyramid_base_radius_range_m: Tuple[float, float] = (0.017, 0.021)


@dataclass
class PathBudgetConfig:
    """
    v6.0 2× 高密度路径预算配置（精准照顾小型紧凑件，避免小腔体过度黏连）：
    - 超小紧凑件（L <= 3.15m 或面积 <= 22 m²）：160~200 条 / 42~55 m（适度控制条数防拥挤，总长约旧版 1.9×）
    - 紧凑小车与标准中型件（3.15 < L < 4.0m）：200~248 条 / 60~80 m（条数与长度双 2×！）
    - 全尺寸标准车（4.0 <= L < 4.85m）：212~276 条 / 78~99 m（双 2×！）
    - 大型加长车/工业舱（L >= 4.85m）：236~304 条 / 91~115 m（双 2×！）
    """

    scale_multiplier: float = 2.0
    compact_num_range: Tuple[int, int] = (160, 200)
    compact_len_range_m: Tuple[float, float] = (42.0, 55.0)
    medium_num_range: Tuple[int, int] = (200, 248)
    medium_len_range_m: Tuple[float, float] = (60.0, 80.0)
    full_biw_num_range: Tuple[int, int] = (212, 276)
    full_biw_len_range_m: Tuple[float, float] = (78.0, 99.0)
    large_num_range: Tuple[int, int] = (236, 304)
    large_len_range_m: Tuple[float, float] = (91.0, 115.0)

    # 门禁比例与均匀度要求
    min_interior_ratio: float = 0.72
    max_simple_ratio: float = 0.14
    min_half_balance_ratio: float = 0.24   # X-/X+ 与 Y-/Y+ 每一半腔均 >= 24%
    min_segs_per_robot: int = 2            # 零摆设硬门禁（每台机械臂 >= 2 段真实任务）
    min_len_per_robot_m: float = 0.25      # 每台机械臂有效加工弧长 >= 0.25 m
    mandatory_panel_seam_cap_ratio: float = 0.22  # 强制工业板件随形接缝上限占比

    # 按拓扑族物理可达性微调的 2× 预算系数（程序化白车身/工业多腔体恒为 1.0）
    exotic_num_scale: float = 0.72         # 强封闭奇异拓扑路径条数系数
    exotic_len_scale: float = 0.68         # 强封闭奇异拓扑路径总长系数
    real_biw_len_scale: float = 0.78       # 真实冲压减重孔白车身总长系数（条数保持 1.0）


@dataclass
class LayoutConfig:
    """2–6 臂尺寸自适应四面（前/后/左/右）+ 顶装防拥挤布局约束。"""

    min_robots: int = 2
    max_robots: int = 6
    min_base_sep_m: float = 1.65           # 常规落地机械臂最小中心距（m）
    min_heavy_base_sep_m: float = 1.92     # 含重型臂（KR210/N220/R2000）最小中心距（m）
    max_same_side_sep_m: float = 2.48      # 同侧相邻臂最大中心距上限（确保必有重合工作区！）
    same_side_reach_ratio: float = 0.88    # 同侧相邻间距 <= min(R_i, R_j) * 0.88
    min_same_side_overlap_m: float = 1.50  # 同侧工作球面最小重合宽度（m）
    real_robot_ratio: float = 0.75


@dataclass
class BackendConfig:
    """混合 GPU（NVIDIA Warp）与 CPU（Pinocchio + coal）双算力底座配置。"""

    mode: str = "auto"                     # "auto" | "gpu_warp" | "cpu_coal"
    gpu_device: str = "cuda:0"
    warp_cache_dir: str = ".cache/warp"
    max_ik_batch: int = 2048               # Warp GPU 批量 DLS-IK 单批并发上限
    max_query_batch: int = 65536           # Warp GPU 批量 BVH 查询单批点数上限
    verify_near_band_m: float = 0.012      # GPU 校验预筛警戒带（<12mm 的帧 100% 交由 CPU coal 零信任精确复核！）


@dataclass
class StorageConfig:
    """面向 10,000+ 规模数据集的分片目录 + 压缩网格 + SQLite WAL 原子索引 + 密采样与样条存储配置。"""

    shard_size: int = 1000                 # 每片目录存放 1,000 个场景（shard_000/scene_00000）
    mesh_format: str = "glb"               # "glb"（推荐，比 ASCII .obj 小 3.5x 且加载快 8x）或 "obj"
    sqlite_index_name: str = "manifest.sqlite"
    save_convex_hulls: bool = False        # v6 全链路精确 BVH，默认不存冗余近似凸包以省 30% 磁盘
    export_path_step_m: float = 0.005      # 落盘保存的细粒度路点采样步距（默认 5 mm，约原 24 mm 步距的 5 倍精度）
    save_path_splines: bool = True         # 是否保存每条路径的连续参数样条曲线至 path_splines.npz（支持任意粒度重采样）


@dataclass
class ConstraintConfig:
    """MP3D-Synth v6.0 顶层全局约束集合（单一真相源）。"""

    schema_version: str = "6.0"
    standoff: StandoffConfig = field(default_factory=StandoffConfig)
    tool_tip: ToolTipConfig = field(default_factory=ToolTipConfig)
    path_budget: PathBudgetConfig = field(default_factory=PathBudgetConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    traj_dt_s: float = 0.035
    max_interior_j123_span_rad: float = 0.80
    sdf_grid_resolution: int = 84
    enable_micro_details: bool = True
    detail_strength: float = 1.0
    max_retries: int = 8

    def to_dict(self) -> Dict:
        from dataclasses import asdict
        return asdict(self)
