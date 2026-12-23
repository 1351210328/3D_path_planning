"""v4.1 通用结构折痕图、形态分类器与 1~3 臂贪心区间接力拼接单元测试。"""

from __future__ import annotations

import numpy as np
import trimesh

from mp3d_dataset.paths.crease_graph import (
    CreaseSeamGraph,
    classify_length_tier,
    classify_path_morphology,
)
from mp3d_dataset.paths.surface_seams import SurfaceQueryHelper
from mp3d_dataset.witness.planner import _stitch_best_interval_cover


def test_morphology_classifier_five_shapes() -> None:
    """验证形态分类器能准确区分直线、光滑弧线、L 型、U/Z 型与三维多折弯路径。"""
    # 1. 直线
    t = np.linspace(0.0, 1.0, 25)
    p_str = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
    assert classify_path_morphology(p_str)[0] == "straight"

    # 2. 光滑空间弧线
    th = np.linspace(0.0, np.pi * 0.55, 30)
    p_arc = np.column_stack([0.6 * np.cos(th), 0.6 * np.sin(th), np.zeros_like(th)])
    assert classify_path_morphology(p_arc)[0] == "smooth_arc"

    # 3. 锐利 L 型 90° 折角
    leg1 = np.column_stack([np.linspace(0.0, 0.4, 12), np.zeros(12), np.zeros(12)])
    leg2 = np.column_stack([np.full(12, 0.4), np.linspace(0.03, 0.4, 12), np.zeros(12)])
    assert classify_path_morphology(np.vstack([leg1, leg2]))[0] == "L_bend"

    # 4. 平面 U 型双折弯
    leg3 = np.column_stack([np.linspace(0.37, 0.0, 12), np.full(12, 0.4), np.zeros(12)])
    assert classify_path_morphology(np.vstack([leg1, leg2, leg3]))[0] == "U_or_Z_bend"

    # 5. 三维多折弯轮廓
    leg4 = np.column_stack([np.zeros(12), np.full(12, 0.4), np.linspace(0.03, 0.4, 12)])
    assert classify_path_morphology(np.vstack([leg1, leg2, leg3, leg4]))[0] == "multi_bend_3D"

    assert classify_length_tier(1.45) == "L4_backbone"
    assert classify_length_tier(0.62) == "L3_long"
    assert classify_length_tier(0.28) == "L2_medium"
    assert classify_length_tier(0.11) == "L1_short"


def test_greedy_3arm_interval_cover_stitcher() -> None:
    """验证 1~3 臂贪心区间覆盖拼接器能把三段重叠追踪区间无缝拼成 1.8m 连续路径。"""
    arc = np.linspace(0.0, 1.80, 51)
    q0 = np.zeros((22, 6), dtype=np.float64)
    q1 = np.ones((22, 6), dtype=np.float64)
    q2 = np.full((21, 6), 2.0, dtype=np.float64)
    # Robot 0: [0..21], Robot 1: [16..37], Robot 2: [30..50]
    hits = [
        (0, 1, 0, 21, q0, 0, False),
        (1, 2, 16, 37, q1, 0, True),
        (2, 3, 30, 50, q2, 0, False),
    ]
    res = _stitch_best_interval_cover(arc, hits, min_keep_len_m=1.00, prefer_multi_arm=True)
    assert res is not None
    ts0, ts1, segs = res
    assert ts0 == 0 and ts1 == 50
    assert len(segs) == 3
    assert [s[0] for s in segs] == [0, 1, 2]
    # 校验所有局部边无缝对接
    assert segs[0][2] == 0
    assert segs[0][3] == segs[1][2]
    assert segs[1][3] == segs[2][2]
    assert segs[2][3] == 50
    for s in segs:
        assert len(s[4]) == (s[3] - s[2] + 1)


def test_crease_graph_extracts_box_dihedral_edges() -> None:
    """验证通用结构折痕图能在带直角折痕的 3D 网格上快速提边并追踪。"""
    box = trimesh.creation.box(extents=[2.4, 1.6, 1.2])
    box.apply_translation([0.0, 0.0, 0.8])
    sh = SurfaceQueryHelper(box, num_samples=8000, seed=7)
    rng = np.random.default_rng(7)
    cg = CreaseSeamGraph(
        mesh=box,
        surf_helper=sh,
        body_min=box.bounds[0],
        body_max=box.bounds[1],
        portals=[],
        wp_collider=None,
        rng=rng,
    )
    assert len(cg.node_pos) >= 20
    assert int(cg.node_is_sharp.sum()) >= 20
