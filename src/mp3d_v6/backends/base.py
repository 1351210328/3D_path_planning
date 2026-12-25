"""
MP3D-Synth v6.0 统一计算底座抽象协议（ComputeBackend Protocol）。

将上层路径生成、板件接缝、穿洞规划与校验逻辑与底层硬件（CPU coal / GPU NVIDIA Warp）彻底解耦：
- 上层算法只面向统一批量向量接口编程；
- 支持通过 `BackendConfig.mode = "auto" | "gpu_warp" | "cpu_coal"` 一键切换，且在共享 GPU 不可用时无缝回落 CPU。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import trimesh

from ..config.constraints import BackendConfig


@dataclass
class RobotGpuData:
    """导出给 NVIDIA Warp GPU Kernel 的单台 6R 机器人纯连续数组运动学与微球碰撞包。"""

    base_pos: np.ndarray        # (3,) float32
    base_rot: np.ndarray        # (3, 3) float32
    j_origins: np.ndarray       # (6, 3) float32
    j_axes: np.ndarray          # (6, 3) float32
    j_rpy_mats: np.ndarray      # (6, 3, 3) float32
    q_min: np.ndarray           # (6,) float32
    q_max: np.ndarray           # (6,) float32
    tcp_pos_local: np.ndarray   # (3,) float32  (相对 link_6 原点)
    tcp_rot_local: np.ndarray   # (3, 3) float32
    sph_joint_idx: np.ndarray   # (S,) int32    (0=base, 1..6=link_1..6, 7=tool->同link_6)
    sph_local: np.ndarray       # (S, 3) float32
    sph_radii: np.ndarray       # (S,) float32


class ComputeBackend(ABC):
    """v6.0 统一批量几何与运动学算力底座基类。"""

    name: str = "base"
    is_gpu: bool = False

    @abstractmethod
    def batch_point_closest(
        self,
        points: np.ndarray,
        max_dist: float = 2.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """批量计算 (N, 3) 空间点到工件三角网格的精确解析距离 (N,) 与最近表面点 (N, 3)。"""

    @abstractmethod
    def batch_capsule_collides(
        self,
        p0s: np.ndarray,
        p1s: np.ndarray,
        radii: np.ndarray,
        clearance: float = 0.0,
    ) -> np.ndarray:
        """批量检测 (M, 3) 线段胶囊群与工件网格的碰撞布尔数组 (M,)。"""

    @abstractmethod
    def batch_concave_dihedral_probe(
        self,
        points: np.ndarray,
        free_normals: np.ndarray,
        s_off: float = 0.036,
        d_max: float = 0.105,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        批量切平面 4 组正交双向射线（8 射线/点）内凹二面角探测：
        返回 `(is_concave (M,) bool, concave_angle_deg (M,) float64)`。
        """

    @abstractmethod
    def batch_fk_collide(
        self,
        robot_gpu: RobotGpuData,
        q_batch: np.ndarray,
        clearance: float = 0.0035,
        search_pad: float = 0.018,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        批量计算单台 6R 机器人在 `q_batch (B, 6)` 下的工件碰撞布尔数组 `(B,)` 与最小净空 `(B,)`。
        """

    @abstractmethod
    def batch_dls_ik_and_collide(
        self,
        robot_gpu: RobotGpuData,
        tgt_positions: np.ndarray,
        tgt_rot_mats: np.ndarray,
        q_inits: np.ndarray,
        clearance: float = 0.0035,
        max_iters: int = 18,
        pos_tol: float = 6e-4,
        rot_tol: float = 6e-3,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        批量求解 `(B,)` 组 6-DoF 目标位姿的阻尼最小二乘 IK 并即时做工件无碰校验：
        返回 `(q_solutions (B, 6) float64, valid_mask (B,) bool)`。
        """

    def point_closest_distance(self, pt: np.ndarray) -> Tuple[float, np.ndarray]:
        d, cp = self.batch_point_closest(np.asarray(pt, dtype=np.float64).reshape(1, 3))
        return float(d[0]), cp[0]

    def capsule_collides(self, p0: np.ndarray, p1: np.ndarray, radius: float, clearance: float = 0.0) -> bool:
        hit = self.batch_capsule_collides(
            np.asarray(p0, dtype=np.float64).reshape(1, 3),
            np.asarray(p1, dtype=np.float64).reshape(1, 3),
            np.asarray([radius], dtype=np.float64),
            clearance=clearance,
        )
        return bool(hit[0])


def create_backend(
    mesh: trimesh.Trimesh,
    cfg: Optional[BackendConfig] = None,
) -> ComputeBackend:
    """工厂方法：按配置优先创建 NVIDIA Warp GPU 加速底座，不可用或指定 cpu_coal 时平滑创建 CPU 精确底座。"""
    bcfg = cfg or BackendConfig()
    mode = str(bcfg.mode).lower()
    if mode in ("auto", "gpu_warp"):
        try:
            from .gpu_warp import GpuWarpBackend, is_warp_gpu_available

            if is_warp_gpu_available(bcfg.warp_cache_dir):
                return GpuWarpBackend(mesh=mesh, cfg=bcfg)
        except Exception:
            if mode == "gpu_warp":
                raise
    from .cpu_coal import CpuCoalBackend

    return CpuCoalBackend(mesh=mesh)
