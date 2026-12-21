"""
轻量级虚拟引导轮廓定义（Virtual Guide Manifolds）。

在逆向“先解后建”管线中，目标工件尚未实体化前，需先定义一个与目标拓扑谱系
相呼应的抽象空间包络（Guide Workspace），用于：
1. 指导多台异构机械臂的合理环绕站位；
2. 沿预设壳体面/棱边/空间流形生成附带平滑外法向的 6-DoF 表面离缝路径，
   使后续在补集空间构造的 3D 工件与加工路径天然贴合、层次分明。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class GuideWorkspace:
    """虚拟工件核心区引导参数。"""

    topology_family: str
    topology_subtype: str
    half_extents: Tuple[float, float, float]  # (hx, hy, hz)（m）
    center_z: float  # 核心区中心高度（m）

    @property
    def bbox_min(self) -> np.ndarray:
        hx, hy, hz = self.half_extents
        return np.array([-hx, -hy, self.center_z - hz], dtype=np.float64)

    @property
    def bbox_max(self) -> np.ndarray:
        hx, hy, hz = self.half_extents
        return np.array([hx, hy, self.center_z + hz], dtype=np.float64)


FAMILY_SUBTYPES = {
    "automotive_biw": ["sedan_biw", "suv_biw", "hatchback_biw", "van_frame"],
    "industrial_csg": ["space_truss", "multi_bay_cabinet", "ribbed_housing", "pipe_rack"],
    "exotic_topology": ["gyroid_tpms", "twisted_pipe_net", "metaball_cavern", "eccentric_cage"],
}


def sample_guide_workspace(
    topology_family: str,
    difficulty: str,
    rng: np.random.Generator,
    forced_subtype: str | None = None,
) -> GuideWorkspace:
    """按拓扑家族与难度档位采样合理的 3D 工件核心区尺度与子类型（支持显式指定均衡子类型）。"""
    diff_scale = {"easy": 0.90, "medium": 1.02, "hard": 1.15}[difficulty]

    if topology_family == "automotive_biw":
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["automotive_biw"]))
        hx = float(rng.uniform(0.95, 1.45) * diff_scale)  # 车长约 1.9~3.3m（缩比或紧凑车体）
        hy = float(rng.uniform(0.42, 0.62) * np.clip(diff_scale, 0.92, 1.12))  # 车宽约 0.8~1.4m
        hz = float(rng.uniform(0.36, 0.56) * np.clip(diff_scale, 0.92, 1.12))  # 车高约 0.7~1.2m
        center_z = float(hz + rng.uniform(0.28, 0.45))  # 车身架在工装夹具高度上
    elif topology_family == "industrial_csg":
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["industrial_csg"]))
        hx = float(rng.uniform(0.75, 1.25) * diff_scale)
        hy = float(rng.uniform(0.50, 0.85) * diff_scale)
        hz = float(rng.uniform(0.42, 0.72) * np.clip(diff_scale, 0.92, 1.12))
        center_z = float(hz + rng.uniform(0.22, 0.40))
    else:
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["exotic_topology"]))
        hx = float(rng.uniform(0.70, 1.15) * diff_scale)
        hy = float(rng.uniform(0.55, 0.90) * diff_scale)
        hz = float(rng.uniform(0.45, 0.72) * np.clip(diff_scale, 0.92, 1.12))
        center_z = float(hz + rng.uniform(0.25, 0.42))

    return GuideWorkspace(
        topology_family=topology_family,
        topology_subtype=subtype,
        half_extents=(hx, hy, hz),
        center_z=center_z,
    )
