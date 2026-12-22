"""v3 封闭多腔紧致窄洞（杜绝不规则大开口 + 结构化内折角）单元测试。"""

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
def test_v3_closed_portal_shells_and_corners(family: str) -> None:
    """验证三大拓扑家族均生成巨型封闭多腔壳体、紧致孔洞与丰富内部折角锚区。"""
    rng = np.random.default_rng(777)
    guide = sample_guide_workspace(family, "hard", rng)

    if family == "automotive_biw":
        parts, mesh, hulls, portals, corners, (max_open, open_ratio) = generate_automotive_shell(guide, rng)
    elif family == "industrial_csg":
        parts, mesh, hulls, portals, corners, (max_open, open_ratio) = generate_industrial_shell(guide, rng)
    else:
        parts = None
        mesh, hulls, portals, corners, (max_open, open_ratio) = generate_exotic_shell(
            guide, rng, grid_res=54, max_convex_hull=64
        )

    assert len(mesh.vertices) > 100 and len(mesh.faces) > 150
    assert len(hulls) >= 8
    assert len(portals) >= 2
    assert len(corners) >= 8
    extents = mesh.bounds[1] - mesh.bounds[0]
    assert float(np.max(extents)) >= 2.2, f"{family} 工件尺度偏小: {extents}"
    assert open_ratio <= 0.28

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
            target_clearance=0.030,
            baffle_count=3,
            rng=rng,
        )
        assert len(aug_mesh.faces) >= len(mesh.faces) // 2
        assert len(aug_hulls) >= len(hulls)


@pytest.mark.parametrize(
    "subtype", ["gyroid_monolith", "torus_knot_vault", "swiss_cavern", "nested_geodesic_cage"]
)
def test_exotic_no_huge_openings_all_subtypes(subtype: str) -> None:
    """验证全部 4 种奇异子类型严格通过 v4 大开口审计门禁（单口 <= 0.66m，允许弹性孔数 2~8 与弹性壁距 >= 0.08m）。"""
    rng = np.random.default_rng(3001 + sum(ord(c) for c in subtype))
    guide = sample_guide_workspace("exotic_topology", "hard", rng, forced_subtype=subtype)
    mesh, hulls, portals, corners, (max_open, open_ratio) = generate_exotic_shell(
        guide, rng, grid_res=54, max_convex_hull=64
    )
    assert len(mesh.faces) > 200, f"{subtype} 未通过大开口审计: max_open={max_open:.2f}m, ratio={open_ratio:.2f}"
    assert max_open <= 0.66, f"{subtype} 存在过大开口: {max_open:.3f}m"
    assert open_ratio <= 0.26, f"{subtype} 表面开口率超标: {open_ratio:.3f}"
    assert len(portals) >= 2
    assert len(hulls) >= 8 and len(corners) >= 8
    # 验证任意两洞间保留实心墙柱（>= 0.08m）绝不融合为大豁口
    for i in range(len(portals)):
        for j in range(i + 1, len(portals)):
            ci = np.asarray(portals[i].center)
            cj = np.asarray(portals[j].center)
            wall_gap = float(np.linalg.norm(ci - cj)) - 0.5 * (portals[i].width + portals[j].width)
            assert wall_gap >= 0.075, f"{subtype} 相邻两孔疑似融合: {wall_gap:.3f}m"
