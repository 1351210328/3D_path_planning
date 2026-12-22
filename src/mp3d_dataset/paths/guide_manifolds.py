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
        hx = float(rng.uniform(1.50, 1.85))  # 车长 3.0~3.7m
        hy = float(rng.uniform(0.74, 0.90))  # 车宽 1.48~1.80m
        hz = float(rng.uniform(0.62, 0.74))  # 车高 1.24~1.48m
        # 仿真实汽车涂装/焊装滑撬工装高度（车底离地 0.50~0.62m，使车窗与落地机械臂肘部齐平、长前臂平直跨窗！）
        center_z = float(hz + rng.uniform(0.50, 0.62))
    elif topology_family == "industrial_csg":
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["industrial_csg"]))
        hx = float(rng.uniform(1.35, 1.72))  # 长 2.7~3.44m
        hy = float(rng.uniform(0.72, 0.88))  # 宽 1.44~1.76m
        hz = float(rng.uniform(0.58, 0.68))  # 高 1.16~1.36m
        # 工装支撑高度使侧向孔洞中心稳定在 z≈1.12~1.24m（与落地臂肘部高度精准平齐！）
        center_z = float(hz + rng.uniform(0.50, 0.58))
    else:
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["exotic_topology"]))
        hx = float(rng.uniform(1.38, 1.62))  # 长 2.76~3.24m（宏大雕塑体量，与 3.4m 汽车白模同级！）
        hy = float(rng.uniform(0.68, 0.78))  # 基础半宽（叠加上外凸环面结/融球后视觉总宽 1.60~1.85m，匹配对侧跨腔臂展！）
        hz = float(rng.uniform(0.56, 0.66))  # 基础半高（叠加外凸筋骨后视觉总高 1.35~1.55m）
        center_z = float(hz + rng.uniform(0.54, 0.62))  # 侧洞中心稳定在 z≈1.14~1.24m，与落地臂肘高精准齐平！

    return GuideWorkspace(
        topology_family=topology_family,
        topology_subtype=subtype,
        half_extents=(hx, hy, hz),
        center_z=center_z,
    )
