"""v6.0 可热插拔双算力底座包（GPU NVIDIA Warp / CPU coal 自动切换）。"""

from .base import ComputeBackend, RobotGpuData, create_backend
from .cpu_coal import (
    CpuCoalBackend,
    WorkpieceCoalCollider,
    capsule_capsule_distance,
    check_packed_inter_collision,
    check_self_collision,
    pack_capsules,
)

__all__ = [
    "ComputeBackend",
    "CpuCoalBackend",
    "RobotGpuData",
    "WorkpieceCoalCollider",
    "capsule_capsule_distance",
    "check_packed_inter_collision",
    "check_self_collision",
    "create_backend",
    "pack_capsules",
]
