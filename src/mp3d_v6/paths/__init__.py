"""MP3D-Synth v6.0 GPU 全批量 6-DoF 目标加工路径与板件接缝引擎包（Zero-Legacy）。"""

from .candidate_pool import compute_v6_path_budget, generate_candidate_paths
from .crease_graph import (
    LENGTH_TIER_BOUNDS,
    LENGTH_TIERS,
    CreaseEntry,
    CreaseSeamGraph,
    classify_length_tier,
    classify_path_morphology,
    extract_mandatory_concave_seams,
)
from .panel_seams import (
    OptimizedPanelSeam,
    extract_industrial_panel_seams,
    regularize_conformal_seam,
    trim_occluded_sections_batch,
)
from .surface_snapper import (
    INTERIOR_ZONES,
    SURFACE_ZONES,
    ZONE_TARGET_WEIGHTS,
    SurfaceQueryHelper,
    SurfaceZoneBank,
    batch_snap_and_verify_seams,
    count_adjacent_walls,
    measure_exact_surface_distances,
    resample_and_orient_seam,
    sample_corner_zone_raw,
    sample_zone_surface_walk,
    sample_zone_surface_walk_at_seed,
    snap_and_verify_surface_seam,
)

__all__ = [
    "SURFACE_ZONES",
    "INTERIOR_ZONES",
    "ZONE_TARGET_WEIGHTS",
    "LENGTH_TIERS",
    "LENGTH_TIER_BOUNDS",
    "SurfaceQueryHelper",
    "SurfaceZoneBank",
    "CreaseEntry",
    "CreaseSeamGraph",
    "OptimizedPanelSeam",
    "compute_v6_path_budget",
    "generate_candidate_paths",
    "extract_industrial_panel_seams",
    "extract_mandatory_concave_seams",
    "classify_length_tier",
    "classify_path_morphology",
    "batch_snap_and_verify_seams",
    "snap_and_verify_surface_seam",
    "measure_exact_surface_distances",
    "resample_and_orient_seam",
    "regularize_conformal_seam",
    "trim_occluded_sections_batch",
    "sample_zone_surface_walk",
    "sample_zone_surface_walk_at_seed",
    "sample_corner_zone_raw",
    "count_adjacent_walls",
]
