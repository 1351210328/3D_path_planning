"""
MP3D-Synth v6.0 可扩展工件拓扑插件注册表与多尺度包络采样器（Workpiece Plugin Registry）。

通过 `@register_workpiece(family)` 装饰器解耦拓扑家族实现与主流水线；
同时按真实工程尺寸梯度（2.50–5.80 m，体积极差 ~5×）采样全系工件包络。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import trimesh

from ..config.constraints import ConstraintConfig
from ..core.schema import InteriorCornerZone, PortalSpec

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

FAMILY_SUBTYPES: Dict[str, List[str]] = {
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
    "hybrid_topology": [
        "hybrid_curved_spine",
        "hybrid_shell_core",
        "hybrid_carve_graft",
        "hybrid_lty_branch",
        "hybrid_field_morph",
        "hybrid_cantilever_stack",
    ],
}

HYBRID_SUBTYPES: List[str] = FAMILY_SUBTYPES["hybrid_topology"]


@dataclass
class GuideWorkspace:
    """多尺度 3D 复杂工件的全局包络与拓扑子类型描述。"""

    topology_family: str
    topology_subtype: str
    half_extents: Tuple[float, float, float]
    center_z: float
    size_tier: str = "medium"

    @property
    def bbox_min(self) -> np.ndarray:
        hx, hy, hz = self.half_extents
        return np.array([-hx, -hy, self.center_z - hz], dtype=np.float64)

    @property
    def bbox_max(self) -> np.ndarray:
        hx, hy, hz = self.half_extents
        return np.array([hx, hy, self.center_z + hz], dtype=np.float64)


@dataclass
class WorkpieceBuildResult:
    """任意拓扑家族插件统一返回的标准工件产物包。"""

    mesh: trimesh.Trimesh
    portals: List[PortalSpec]
    corner_zones: List[InteriorCornerZone]
    guide: GuideWorkspace
    workpiece_source: str = "procedural"
    max_opening_m: float = 0.0
    open_area_ratio: float = 0.0
    detail_audit: Dict[str, float] = field(default_factory=dict)


WorkpieceBuilderFn = Callable[[GuideWorkspace, ConstraintConfig, np.random.Generator], Optional[WorkpieceBuildResult]]
_WORKPIECE_REGISTRY: Dict[str, WorkpieceBuilderFn] = {}


def register_workpiece(family: str) -> Callable[[WorkpieceBuilderFn], WorkpieceBuilderFn]:
    """装饰器：将新拓扑家族的工件生成器注册到 v6.0 全局插件表。"""
    def _wrap(fn: WorkpieceBuilderFn) -> WorkpieceBuilderFn:
        _WORKPIECE_REGISTRY[str(family)] = fn
        return fn
    return _wrap


def list_registered_families() -> List[str]:
    return sorted(_WORKPIECE_REGISTRY.keys())


def generate_workpiece(
    guide: GuideWorkspace,
    cfg: ConstraintConfig,
    rng: np.random.Generator,
) -> Optional[WorkpieceBuildResult]:
    """通过插件注册表分发调用对应拓扑家族的 v6.0 工件生成器。"""
    fn = _WORKPIECE_REGISTRY.get(guide.topology_family)
    if fn is None:
        raise ValueError(f"未注册的拓扑家族: {guide.topology_family}（已注册: {list_registered_families()}）")
    return fn(guide, cfg, rng)


def sample_guide_workspace(
    topology_family: str,
    rng: np.random.Generator,
    forced_subtype: Optional[str] = None,
    size_tier: Optional[str] = None,
) -> GuideWorkspace:
    """按真实工程尺寸梯度采样 3D 工件包络（总长 2.50–5.80 m，支持 small / medium / large 三档）。"""
    tier_out = size_tier or "medium"

    if topology_family == "automotive_biw":
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["automotive_biw"]))
        if subtype in ("compact_hatch_biw", "hatchback_biw"):
            hx, hy, hz, tier_out = float(rng.uniform(1.82, 2.04)), float(rng.uniform(0.84, 0.90)), float(rng.uniform(0.68, 0.73)), "small"
        elif subtype == "sports_coupe_biw":
            hx, hy, hz, tier_out = float(rng.uniform(2.08, 2.24)), float(rng.uniform(0.90, 0.95)), float(rng.uniform(0.59, 0.64)), "medium"
        elif subtype == "sedan_biw":
            hx, hy, hz, tier_out = float(rng.uniform(2.28, 2.44)), float(rng.uniform(0.90, 0.95)), float(rng.uniform(0.68, 0.73)), "medium"
        elif subtype in ("fullsize_offroad_suv_biw", "suv_biw"):
            hx, hy, hz, tier_out = float(rng.uniform(2.48, 2.66)), float(rng.uniform(0.97, 1.04)), float(rng.uniform(0.85, 0.93)), "large"
        elif subtype in ("mpv_7seat_biw", "van_frame"):
            hx, hy, hz, tier_out = float(rng.uniform(2.54, 2.75)), float(rng.uniform(0.95, 1.02)), float(rng.uniform(0.87, 0.96)), "large"
        elif subtype == "fullsize_pickup_biw":
            hx, hy, hz, tier_out = float(rng.uniform(2.66, 2.90)), float(rng.uniform(0.98, 1.05)), float(rng.uniform(0.85, 0.93)), "large"
        else:
            hx, hy, hz = float(rng.uniform(1.92, 2.35)), float(rng.uniform(0.86, 1.00)), float(rng.uniform(0.65, 0.78))
            tier_out = "small" if "yaris" in subtype else "medium"
        skid_z = float(rng.uniform(0.52, 0.62)) if subtype in ("fullsize_offroad_suv_biw", "fullsize_pickup_biw") else float(rng.uniform(0.46, 0.56))
        center_z = float(hz + skid_z)

    elif topology_family == "industrial_csg":
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["industrial_csg"]))
        tier_out = size_tier or str(rng.choice(["small", "medium", "large"], p=[0.30, 0.40, 0.30]))
        if tier_out == "small":
            hx, hy, hz = float(rng.uniform(1.26, 1.50)), float(rng.uniform(0.70, 0.80)), float(rng.uniform(0.59, 0.68))
        elif tier_out == "large":
            hx, hy, hz = float(rng.uniform(2.40, 2.72)), float(rng.uniform(0.96, 1.08)), float(rng.uniform(0.82, 0.94))
        else:
            hx, hy, hz = float(rng.uniform(1.80, 2.12)), float(rng.uniform(0.86, 0.96)), float(rng.uniform(0.70, 0.80))
        center_z = float(hz + rng.uniform(0.46, 0.56))

    elif topology_family == "hybrid_topology":
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["hybrid_topology"]))
        tier_out = size_tier or str(rng.choice(["small", "medium", "large"], p=[0.30, 0.40, 0.30]))
        if tier_out == "small":
            hx, hy, hz = float(rng.uniform(1.32, 1.56)), float(rng.uniform(0.75, 0.92)), float(rng.uniform(0.62, 0.78))
        elif tier_out == "large":
            hx, hy, hz = float(rng.uniform(2.45, 2.81)), float(rng.uniform(1.15, 1.48)), float(rng.uniform(0.88, 1.15))
        else:
            hx, hy, hz = float(rng.uniform(1.78, 2.18)), float(rng.uniform(0.95, 1.24)), float(rng.uniform(0.74, 0.98))
        center_z = float(hz + rng.uniform(0.42, 0.52))

    else:
        subtype = forced_subtype or str(rng.choice(FAMILY_SUBTYPES["exotic_topology"]))
        tier_out = size_tier or str(rng.choice(["small", "medium", "large"], p=[0.30, 0.40, 0.30]))
        if tier_out == "small":
            hx, hy, hz = float(rng.uniform(1.26, 1.50)), float(rng.uniform(0.70, 0.80)), float(rng.uniform(0.60, 0.69))
        elif tier_out == "large":
            hx, hy, hz = float(rng.uniform(2.36, 2.68)), float(rng.uniform(0.95, 1.07)), float(rng.uniform(0.80, 0.92))
        else:
            hx, hy, hz = float(rng.uniform(1.78, 2.10)), float(rng.uniform(0.85, 0.96)), float(rng.uniform(0.70, 0.80))
        center_z = float(hz + rng.uniform(0.46, 0.56))

    return GuideWorkspace(
        topology_family=topology_family,
        topology_subtype=subtype,
        half_extents=(hx, hy, hz),
        center_z=center_z,
        size_tier=tier_out,
    )
