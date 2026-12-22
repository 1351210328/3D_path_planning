"""主壳体避障穿洞见证解规划、Bi-RRT 无碰进出洞、碰撞检测与完整扫掠包络子包。"""

from .collision import (
    WorkpieceCoalCollider,
    capsule_capsule_distance,
    check_inter_robot_collision,
    check_self_collision,
)
from .planner import WitnessPlanResult, solve_free_space_witness
from .rrt_planner import (
    compute_portal_retract_waypoints,
    plan_birrt_connect,
    plan_portal_aware_transition,
    time_parameterize_joint_waypoints,
)
from .swept_volume import SweptVolumeIndex, build_swept_volume_index

__all__ = [
    "WorkpieceCoalCollider",
    "capsule_capsule_distance",
    "check_inter_robot_collision",
    "check_self_collision",
    "WitnessPlanResult",
    "solve_free_space_witness",
    "plan_birrt_connect",
    "compute_portal_retract_waypoints",
    "plan_portal_aware_transition",
    "time_parameterize_joint_waypoints",
    "SweptVolumeIndex",
    "build_swept_volume_index",
]
