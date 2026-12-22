"""
v4 全尺寸复杂工件核心尺度与子类型采样器（MP3D-Synth v4 Full-Scale & Real-BIW Guide Workspace）。

v4 尺度与构型升级（严格对标本地 涂装工站 4.49x2.00x1.47m 实测比例 + 用户弹性多孔要求）：
- 汽车白车身（automotive_biw）：
  - 真实白车身库（real_biw_*）：直接加载服务器端真实白车身 CAD/FE 资产
    （nio_hercules_suv / drivaer_fastback_coupe / ccsa_yaris_hatchback / ccsa_camry_sedan）；
  - 程序化全尺寸白车身：sports_coupe_biw（低矮跑车）、sedan_biw、suv_biw、van_frame，
    总长 3.8~4.6m、宽 1.76~2.00m、高 1.22~1.56m，置于 0.46~0.56m 涂装滑撬工装上；
- 弹性多孔工业大件（industrial_csg）：总长 3.0~4.2m、宽 1.56~1.92m、高 1.26~1.56m，孔数 2~10 弹性取值、壁距 0.10~0.38m 弹性取值；
- 弹性密封奇异体（exotic_topology）：总长 2.9~3.9m、宽 1.50~1.84m、高 1.24~1.52m，孔数 2~8 弹性取值、壁距 0.10~0.36m 弹性取值且严禁大豁口。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


REAL_BIW_SUBTYPES = [
    "real_nio_hercules_suv",
    "real_drivaer_fastback_coupe",
    "real_ccsa_yaris_hatchback",
    "real_ccsa_camry_sedan",
]

PROCEDURAL_AUTO_SUBTYPES = [
    "sports_coupe_biw",
    "sedan_biw",
    "suv_biw",
    "van_frame",
]

FAMILY_SUBTYPES = {
    "automotive_biw": REAL_BIW_SUBTYPES + PROCEDURAL_AUTO_SUBTYPES,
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
    """全尺寸 3D 复杂工件的全局包络与拓扑子类型描述。"""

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
    """按拓扑谱系采样 v4 全尺寸 3D 工件尺寸（严格与 涂装工站 及真实工业 6R 机器人比例协调）。"""
    _ = difficulty
    if topology_family == "automotive_biw":
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["automotive_biw"]))
        if subtype == "sports_coupe_biw":
            hx = float(rng.uniform(1.95, 2.25))  # 跑车长 3.9~4.5m
            hy = float(rng.uniform(0.88, 0.96))  # 跑车宽 1.76~1.92m
            hz = float(rng.uniform(0.58, 0.65))  # 低矮跑车高 1.16~1.30m
        elif subtype == "van_frame":
            hx = float(rng.uniform(2.05, 2.32))
            hy = float(rng.uniform(0.92, 1.00))
            hz = float(rng.uniform(0.72, 0.80))
        elif subtype == "suv_biw":
            hx = float(rng.uniform(2.00, 2.30))  # 对标 涂装工站 4.49x2.00x1.47m
            hy = float(rng.uniform(0.92, 1.00))
            hz = float(rng.uniform(0.68, 0.76))
        else:
            hx = float(rng.uniform(1.90, 2.25))  # 轿车/真实白车身默认标称包络（真实资产加载后会覆写为实测值）
            hy = float(rng.uniform(0.86, 0.98))
            hz = float(rng.uniform(0.64, 0.74))
        # 对标 涂装工站 滑撬高度：车底离地 0.46~0.56m
        center_z = float(hz + rng.uniform(0.46, 0.56))
    elif topology_family == "industrial_csg":
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["industrial_csg"]))
        hx = float(rng.uniform(1.52, 2.05))  # 长 3.04~4.10m
        hy = float(rng.uniform(0.78, 0.95))  # 宽 1.56~1.90m
        hz = float(rng.uniform(0.62, 0.76))  # 高 1.24~1.52m
        center_z = float(hz + rng.uniform(0.46, 0.56))
    else:
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["exotic_topology"]))
        hx = float(rng.uniform(1.48, 1.92))  # 长 2.96~3.84m
        hy = float(rng.uniform(0.74, 0.90))  # 宽 1.48~1.80m
        hz = float(rng.uniform(0.60, 0.74))  # 高 1.20~1.48m
        center_z = float(hz + rng.uniform(0.48, 0.58))

    return GuideWorkspace(
        topology_family=topology_family,
        topology_subtype=subtype,
        half_extents=(hx, hy, hz),
        center_z=center_z,
    )
