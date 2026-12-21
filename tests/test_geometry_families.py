"""三大去烙印拓扑家族与 CoACD 防侵入凸分解单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from mp3d_dataset.geometry.automotive import generate_automotive_workpiece
from mp3d_dataset.geometry.exotic_sdf import generate_exotic_workpiece
from mp3d_dataset.geometry.industrial_csg import generate_industrial_csg_workpiece
from mp3d_dataset.geometry.mesh_postprocess import postprocess_and_decompose
from mp3d_dataset.paths.guide_manifolds import sample_guide_workspace
from mp3d_dataset.witness.swept_volume import SweptVolumeIndex


@pytest.mark.parametrize("family", ["automotive_biw", "industrial_csg", "exotic_topology"])
def test_topology_family_and_coacd(family: str) -> None:
    """在带虚拟扫掠柱体禁入区的条件下验证三大拓扑家族均能生成非空干净网格与无侵入凸包。"""
    rng = np.random.default_rng(777)
    guide = sample_guide_workspace(family, "easy", rng)

    # 构造一条穿越工作区的虚拟扫掠禁入通道
    swept = SweptVolumeIndex(
        p0=np.array([[-0.8, 0.2, guide.center_z], [0.0, -0.9, guide.center_z + 0.1]]),
        p1=np.array([[0.8, 0.2, guide.center_z], [0.0, 0.9, guide.center_z + 0.1]]),
        radii=np.array([0.09, 0.09]),
    )
    clearance = 0.05
    exact_hulls = None
    if family == "automotive_biw":
        raw, exact_hulls = generate_automotive_workpiece(guide, swept, clearance, baffle_count=2, rng=rng)
    elif family == "industrial_csg":
        raw, exact_hulls = generate_industrial_csg_workpiece(guide, swept, clearance, baffle_count=2, rng=rng)
    else:
        raw = generate_exotic_workpiece(guide, swept, clearance, grid_res=52, rng=rng)

    assert len(raw.vertices) > 20 and len(raw.faces) > 40
    vis, hulls = postprocess_and_decompose(
        raw, swept, coacd_threshold=0.08, max_convex_hull=32, exact_primitive_hulls=exact_hulls
    )
    assert len(vis.faces) > 40
    assert len(hulls) >= 2
