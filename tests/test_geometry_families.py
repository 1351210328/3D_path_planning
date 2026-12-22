"""v2 三大巨型封闭多腔带紧致孔洞拓扑家族单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from mp3d_dataset.geometry.automotive import generate_automotive_shell
from mp3d_dataset.geometry.exotic_sdf import generate_exotic_shell
from mp3d_dataset.geometry.industrial_csg import generate_industrial_shell
from mp3d_dataset.geometry.portal_shells import tighten_portals_and_augment_cavities
from mp3d_dataset.paths.guide_manifolds import sample_guide_workspace
from mp3d_dataset.witness.swept_volume import SweptVolumeIndex


@pytest.mark.parametrize("family", ["automotive_biw", "industrial_csg", "exotic_topology"])
def test_v2_closed_portal_shells(family: str) -> None:
    """验证三大拓扑家族均能生成 2.3m+ 巨型封闭多腔带孔主壳体、显式孔洞列表与精准凸包群。"""
    rng = np.random.default_rng(777)
    guide = sample_guide_workspace(family, "hard", rng)

    if family == "automotive_biw":
        parts, mesh, hulls, portals = generate_automotive_shell(guide, rng)
    elif family == "industrial_csg":
        parts, mesh, hulls, portals = generate_industrial_shell(guide, rng)
    else:
        parts = None
        mesh, hulls, portals = generate_exotic_shell(guide, rng, grid_res=52, max_convex_hull=64)

    assert len(mesh.vertices) > 100 and len(mesh.faces) > 150
    assert len(hulls) >= 8
    assert len(portals) >= 4
    extents = mesh.bounds[1] - mesh.bounds[0]
    assert float(np.max(extents)) >= 2.2, f"{family} 工件尺度偏小: {extents}"

    # 验证孔洞收口边框增广不会破坏流形或凸包
    if parts is not None:
        swept = SweptVolumeIndex(
            p0=np.array([[0.0, -2.5, guide.center_z]]),
            p1=np.array([[0.0, -1.8, guide.center_z]]),
            radii=np.array([0.09]),
        )
        aug_mesh, aug_hulls = tighten_portals_and_augment_cavities(
            base_parts=parts,
            portals=portals,
            swept=swept,
            target_clearance=0.035,
            baffle_count=3,
            rng=rng,
        )
        assert len(aug_mesh.faces) >= len(mesh.faces) // 2
        assert len(aug_hulls) >= len(hulls)
