"""MP3D-Synth v6.0 模块化 GPU 加速保底见证解规划引擎包（Zero-Legacy）。"""

from .assembler import AcceptedWorkTask, WitnessPlanResult, assemble_portal_clustered_trajectories
from .orchestrator import solve_witness_plan
from .roadmap import PortalRoadmapTree, build_forward_cavity_trees
from .rrt import (
    batch_edges_collision_free_gpu,
    compute_portal_retract_waypoints,
    edge_collision_free,
    plan_birrt_connect,
    plan_portal_aware_transition,
    shortcut_smooth,
    time_parameterize_joint_waypoints,
)
from .stitcher import RobotIntervalCandidate, stitch_best_interval_cover
from .tracker import (
    batch_precheck_candidates_gpu,
    evaluate_corridor_narrowness_batch,
    rotate_quats_about_local_z,
    track_adaptive_corner,
    track_seam_from_anchor,
)

__all__ = [
    "solve_witness_plan",
    "WitnessPlanResult",
    "AcceptedWorkTask",
    "PortalRoadmapTree",
    "build_forward_cavity_trees",
    "assemble_portal_clustered_trajectories",
    "batch_precheck_candidates_gpu",
    "evaluate_corridor_narrowness_batch",
    "track_seam_from_anchor",
    "track_adaptive_corner",
    "rotate_quats_about_local_z",
    "RobotIntervalCandidate",
    "stitch_best_interval_cover",
    "edge_collision_free",
    "batch_edges_collision_free_gpu",
    "shortcut_smooth",
    "plan_birrt_connect",
    "compute_portal_retract_waypoints",
    "plan_portal_aware_transition",
    "time_parameterize_joint_waypoints",
]
