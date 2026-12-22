"""
v2 巨型封闭多腔工件核心尺度与子类型采样器（v2 Full-Scale Guide Workspace）。

v2 核心尺度规范（全高难统一标准，无 Easy/Medium/Hard 分档）：
- 类汽车白模（automotive_biw）：总长 3.0~3.8m、宽 1.48~1.84m、高 1.28~1.58m；
- 封闭多孔工业大件（industrial_csg）：总长 2.7~3.5m、宽 1.45~1.92m、高 1.32~1.76m；
- 巨型奇异多孔体（exotic_topology）：总长 2.5~3.3m、宽 1.55~2.00m、高 1.35~1.80m。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


FAMILY_SUBTYPES = {
    "automotive_biw": ["sedan_biw", "suv_biw", "hatchback_biw", "van_frame"],
    "industrial_csg": [
        "fuselage_bulkhead",
        "multi_chamber_vault",
        "flanged_pressure_hull",
        "cellular_box_girder",
    ],
    "exotic_topology": [
        "gyroid_monolith",
        "torus_knot_vault",
        "swiss_cavern",
        "nested_geodesic_cage",
    ],
}


@dataclass
class GuideWorkspace:
    """巨型 3D 复杂工件的全局包络与拓扑子类型描述。"""

    topology_family: str
    topology_subtype: str
    half_extents: Tuple[float, float, float]  # (hx, hy, hz)（m）
    center_z: float  # 工件中心高度（m）

    @property
    def bbox_min(self) -> np.ndarray:
        hx, hy, hz = self.half_extents
        return np.array([-hx, -hy, self.center_z - hz], dtype=np.float64)

    @property
    def bbox_max(self) -> np.ndarray:
        hx, hy, hz = self.half_extents
        return np.array([hx, hy, self.center_z + hz], dtype=np.float64)


def sample_guide_workspace(
    topology_family: str,
    difficulty: str,
    rng: np.random.Generator,
    forced_subtype: str | None = None,
) -> GuideWorkspace:
    """按拓扑谱系采样 v2 全高难巨型 3D 工件尺寸（相对机械臂占压倒性视觉与空间主体）。"""
    _ = difficulty  # v2 统一全高难标准
    if topology_family == "automotive_biw":
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["automotive_biw"]))
        hx = float(rng.uniform(1.50, 1.88))  # 车长 3.0~3.76m
        hy = float(rng.uniform(0.74, 0.92))  # 车宽 1.48~1.84m
        hz = float(rng.uniform(0.64, 0.78))  # 车高 1.28~1.56m
        center_z = float(hz + rng.uniform(0.22, 0.30))  # 车底离地工装高度 0.22~0.30m
    elif topology_family == "industrial_csg":
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["industrial_csg"]))
        hx = float(rng.uniform(1.35, 1.75))  # 长 2.7~3.5m
        hy = float(rng.uniform(0.74, 0.96))  # 宽 1.48~1.92m
        hz = float(rng.uniform(0.66, 0.86))  # 高 1.32~1.72m
        center_z = float(hz + rng.uniform(0.18, 0.28))
    else:
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["exotic_topology"]))
        hx = float(rng.uniform(1.25, 1.62))  # 长 2.5~3.24m
        hy = float(rng.uniform(0.78, 0.98))  # 宽 1.56~1.96m
        hz = float(rng.uniform(0.68, 0.88))  # 高 1.36~1.76m
        center_z = float(hz + rng.uniform(0.18, 0.28))

    return GuideWorkspace(
        topology_family=topology_family,
        topology_subtype=subtype,
        half_extents=(hx, hy, hz),
        center_z=center_z,
    )
