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
    "compact_hatch_biw",
    "sports_coupe_biw",
    "sedan_biw",
    "fullsize_offroad_suv_biw",
    "mpv_7seat_biw",
    "fullsize_pickup_biw",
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
    size_tier: str = "medium"  # "small" | "medium" | "large"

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
    size_tier: str | None = None,
) -> GuideWorkspace:
    """
    v5.3 按真实工程尺寸梯度采样 3D 工件包络（总长跨度 2.50~5.80m，体积极差 ~5x）：
    - 汽车白车身按现实 6 级车型精准拉开尺寸（紧凑两厢 3.7m -> 跑车 4.3m -> 轿车 4.7m ->
      全尺寸硬派越野 5.15m -> 7座商务MPV 5.30m -> 全尺寸长货斗皮卡 5.55m）；
    - 工业多腔体与奇异拓扑支持 small / medium / large 三档尺寸弹性随机！
    """
    _ = difficulty
    tier_out = size_tier or "medium"

    if topology_family == "automotive_biw":
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["automotive_biw"]))
        if subtype in ("compact_hatch_biw", "hatchback_biw"):
            hx = float(rng.uniform(1.82, 2.04))  # 紧凑两厢车长 3.64~4.08m
            hy = float(rng.uniform(0.84, 0.90))  # 宽 1.68~1.80m
            hz = float(rng.uniform(0.68, 0.73))  # 高 1.36~1.46m
            tier_out = "small"
        elif subtype == "sports_coupe_biw":
            hx = float(rng.uniform(2.08, 2.24))  # 低矮宽体跑车长 4.16~4.48m
            hy = float(rng.uniform(0.90, 0.95))  # 宽 1.80~1.90m（修长不发胖）
            hz = float(rng.uniform(0.59, 0.64))  # 低矮高 1.18~1.28m
            tier_out = "medium"
        elif subtype == "sedan_biw":
            hx = float(rng.uniform(2.28, 2.44))  # 标准中级三厢轿车长 4.56~4.88m
            hy = float(rng.uniform(0.90, 0.95))  # 宽 1.80~1.90m
            hz = float(rng.uniform(0.68, 0.73))  # 高 1.36~1.46m
            tier_out = "medium"
        elif subtype in ("fullsize_offroad_suv_biw", "suv_biw"):
            hx = float(rng.uniform(2.48, 2.66))  # 全尺寸硬派越野 SUV 长 4.96~5.32m
            hy = float(rng.uniform(0.97, 1.04))  # 宽 1.94~2.08m
            hz = float(rng.uniform(0.85, 0.93))  # 高 1.70~1.86m
            tier_out = "large"
        elif subtype in ("mpv_7seat_biw", "van_frame"):
            hx = float(rng.uniform(2.54, 2.75))  # 7 座大型商务 MPV 长 5.08~5.50m
            hy = float(rng.uniform(0.95, 1.02))  # 宽 1.90~2.04m
            hz = float(rng.uniform(0.87, 0.96))  # 高 1.74~1.92m
            tier_out = "large"
        elif subtype == "fullsize_pickup_biw":
            hx = float(rng.uniform(2.66, 2.90))  # 全尺寸双排长货斗皮卡长 5.32~5.80m
            hy = float(rng.uniform(0.98, 1.05))  # 宽 1.96~2.10m
            hz = float(rng.uniform(0.85, 0.93))  # 高 1.70~1.86m
            tier_out = "large"
        else:
            # 真实白车身标称值（加载真实资产后将由 real_biw.py 覆写为实测值）
            hx = float(rng.uniform(1.92, 2.35))
            hy = float(rng.uniform(0.86, 1.00))
            hz = float(rng.uniform(0.65, 0.78))
            tier_out = "small" if "yaris" in subtype else "medium"
        skid_z = float(rng.uniform(0.46, 0.56))
        if subtype in ("fullsize_offroad_suv_biw", "fullsize_pickup_biw"):
            skid_z = float(rng.uniform(0.52, 0.62))
        center_z = float(hz + skid_z)

    elif topology_family == "industrial_csg":
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["industrial_csg"]))
        tier_out = size_tier or str(rng.choice(["small", "medium", "large"], p=[0.30, 0.40, 0.30]))
        if tier_out == "small":
            hx = float(rng.uniform(1.26, 1.50))  # 紧凑工业舱长 2.52~3.00m
            hy = float(rng.uniform(0.70, 0.80))  # 宽 1.40~1.60m
            hz = float(rng.uniform(0.59, 0.68))  # 高 1.18~1.36m
        elif tier_out == "large":
            hx = float(rng.uniform(2.40, 2.72))  # 大型加长机身/舱段长 4.80~5.44m
            hy = float(rng.uniform(0.96, 1.08))  # 宽 1.92~2.16m
            hz = float(rng.uniform(0.82, 0.94))  # 高 1.64~1.88m
        else:
            hx = float(rng.uniform(1.80, 2.12))  # 中型标准工业件长 3.60~4.24m
            hy = float(rng.uniform(0.86, 0.96))  # 宽 1.72~1.92m
            hz = float(rng.uniform(0.70, 0.80))  # 高 1.40~1.60m
        center_z = float(hz + rng.uniform(0.46, 0.56))

    else:
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["exotic_topology"]))
        tier_out = size_tier or str(rng.choice(["small", "medium", "large"], p=[0.30, 0.40, 0.30]))
        if tier_out == "small":
            hx = float(rng.uniform(1.26, 1.50))  # 紧凑奇异体长 2.52~3.00m
            hy = float(rng.uniform(0.70, 0.80))  # 宽 1.40~1.60m
            hz = float(rng.uniform(0.60, 0.69))  # 高 1.20~1.38m
        elif tier_out == "large":
            hx = float(rng.uniform(2.36, 2.68))  # 大型加长奇异洞窟长 4.72~5.36m
            hy = float(rng.uniform(0.95, 1.07))  # 宽 1.90~2.14m
            hz = float(rng.uniform(0.80, 0.92))  # 高 1.60~1.84m
        else:
            hx = float(rng.uniform(1.78, 2.10))  # 中型标准奇异体长 3.56~4.20m
            hy = float(rng.uniform(0.85, 0.96))  # 宽 1.70~1.92m
            hz = float(rng.uniform(0.70, 0.80))  # 高 1.40~1.60m
        center_z = float(hz + rng.uniform(0.46, 0.56))

    return GuideWorkspace(
        topology_family=topology_family,
        topology_subtype=subtype,
        half_extents=(hx, hy, hz),
        center_z=center_z,
        size_tier=tier_out,
    )
