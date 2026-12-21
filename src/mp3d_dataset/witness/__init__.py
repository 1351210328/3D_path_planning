"""自由空间多机见证解规划、碰撞检测与完整扫掠包络子包。"""

from .collision import (
    WorkpieceCoalCollider,
    capsule_capsule_distance,
    check_inter_robot_collision,
    check_self_collision,
)
from .planner import WitnessPlanResult, solve_free_space_witness
from .swept_volume import SweptVolumeIndex, build_swept_volume_index

__all__ = [
    "WorkpieceCoalCollider",
    "capsule_capsule_distance",
    "check_inter_robot_collision",
    "check_self_collision",
    "WitnessPlanResult",
    "solve_free_space_witness",
    "SweptVolumeIndex",
    "build_swept_volume_index",
]
