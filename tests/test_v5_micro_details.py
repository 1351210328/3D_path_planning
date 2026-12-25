"""MP3D-Synth v5 多尺度 C1/C2 可导制造工艺微细节引擎专项自动化验证套件。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import trimesh

from mp3d_dataset.geometry.automotive import generate_automotive_shell
from mp3d_dataset.geometry.exotic_sdf import generate_exotic_shell
from mp3d_dataset.geometry.industrial_csg import generate_industrial_shell
from mp3d_dataset.geometry.micro_details import (
    sharp_v_crease_profile,
    smax_c2,
    smin_c2,
    smoothstep_c2,
    stamped_trough_profile_c2,
    wendland_c2,
)
from mp3d_dataset.paths.crease_graph import CreaseSeamGraph
from mp3d_dataset.paths.guide_manifolds import sample_guide_workspace
from mp3d_dataset.paths.surface_seams import SurfaceQueryHelper
from mp3d_dataset.pipeline.scene_builder import SceneBuildConfig, build_single_scene
from mp3d_dataset.pipeline.verifier import verify_scene_from_disk
from mp3d_dataset.witness.collision import WorkpieceCoalCollider


def _assert_c2_smooth_1d(fn, xs: np.ndarray, tol_d1: float = 1e-2, tol_d2: float = 0.25) -> None:
    """用高密度数值差分检验一维解析核函数在一阶与二阶导数上严格无跳变（C2 连续）。"""
    ys = np.asarray(fn(xs), dtype=np.float64)
    dx = float(xs[1] - xs[0])
    d1 = np.diff(ys) / dx
    d2 = np.diff(d1) / dx
    # 检验相邻格点间的一阶导跳变与二阶导跳变均有界连续
    assert float(np.max(np.abs(np.diff(d1)))) < tol_d1 * (float(np.max(np.abs(d1))) + 1.0)
    assert float(np.max(np.abs(np.diff(d2)))) < tol_d2 * (float(np.max(np.abs(d2))) + 1.0)


def test_c2_mathematical_continuity_all_kernels() -> None:
    """严格检验三次 smin_c2/smax_c2、Wendland C2、五次 smoothstep 与冲压滑轨剖面的 C2 二阶连续性。"""
    xs = np.linspace(-0.20, 0.20, 4001)
    _assert_c2_smooth_1d(lambda x: smin_c2(x, 0.0, k=0.05), xs, tol_d1=1e-2, tol_d2=0.08)
    _assert_c2_smooth_1d(lambda x: smax_c2(x, 0.0, k=0.05), xs, tol_d1=1e-2, tol_d2=0.08)

    rs = np.linspace(-1.3, 1.3, 4001)
    _assert_c2_smooth_1d(wendland_c2, rs, tol_d1=2e-2, tol_d2=0.12)
    _assert_c2_smooth_1d(lambda r: stamped_trough_profile_c2(r, amp_m=-0.022, shoulder_amp_m=0.006), rs, tol_d1=2e-2, tol_d2=0.15)

    ts = np.linspace(-0.3, 1.3, 4001)
    _assert_c2_smooth_1d(lambda t: smoothstep_c2(t, 0.0, 1.0), ts, tol_d1=1e-2, tol_d2=0.08)

    # 校验冲压滑轨槽剖面确实具备“中心凹谷 + 外侧微隆拉延肩唇 + 边界平滑归零”
    assert float(stamped_trough_profile_c2(0.0, -0.022, 0.006)) < -0.020
    assert float(stamped_trough_profile_c2(0.72, -0.022, 0.006)) > 0.0005
    assert abs(float(stamped_trough_profile_c2(1.0, -0.022, 0.006))) < 1e-12

    # v5.1 校验锐角 V 型折槽剖面在谷底形成清晰尖锐凹槽且在边界归零
    assert float(sharp_v_crease_profile(0.0, depth_m=0.022, shoulder_amp_m=0.005)) < -0.020
    assert abs(float(sharp_v_crease_profile(1.0, depth_m=0.022, shoulder_amp_m=0.005))) < 1e-12


def test_v5_vs_v4_ablation_sharp_edges_and_detail_spectrum() -> None:
    """定量消融对比：v5 相对 v4.2 直角箱体在白车身与工业 CSG 上锐角边占比骤降 >80% 且具真实微细节幅值。"""
    for fam, st in [("automotive_biw", "sports_coupe_biw"), ("industrial_csg", "multi_chamber_vault")]:
        rng_v4 = np.random.default_rng(5101)
        guide_v4 = sample_guide_workspace(fam, "hard", rng_v4, forced_subtype=st)
        if fam == "automotive_biw":
            _, mesh_v4, _, _, _, _ = generate_automotive_shell(guide_v4, rng_v4, enable_v5_micro_details=False)
        else:
            _, mesh_v4, _, _, _, _ = generate_industrial_shell(guide_v4, rng_v4, enable_v5_micro_details=False)

        rng_v5 = np.random.default_rng(5101)
        guide_v5 = sample_guide_workspace(fam, "hard", rng_v5, forced_subtype=st)
        if fam == "automotive_biw":
            parts_v5, mesh_v5, hulls_v5, portals_v5, corners_v5, _ = generate_automotive_shell(
                guide_v5, rng_v5, enable_v5_micro_details=True, detail_strength=1.0
            )
        else:
            parts_v5, mesh_v5, hulls_v5, portals_v5, corners_v5, _ = generate_industrial_shell(
                guide_v5, rng_v5, enable_v5_micro_details=True, detail_strength=1.0
            )

        audit_v4 = mesh_v4.metadata["v5_detail_audit"]
        audit_v5 = mesh_v5.metadata["v5_detail_audit"]

        assert parts_v5 is None  # v5 光滑壳体绝不走 Step 5 硬贴直角方盒！
        assert len(hulls_v5) >= 8 and len(portals_v5) >= 3 and len(corners_v5) >= 8
        assert 14000 <= len(mesh_v5.faces) <= 88000, f"{fam}/{st} 面数超预期: {len(mesh_v5.faces)}"
        assert np.all(np.isfinite(mesh_v5.vertices))
        # 外表面保持极度丝滑 C2（相对 v4.2 箱体锐角边骤降 > 80%），同时允许内腔出现受控锐角细节！
        assert audit_v4["sharp_edge_ratio"] > 0.15
        assert audit_v5["exterior_sharp_edge_ratio"] < audit_v4["sharp_edge_ratio"] * 0.22, (
            f"{fam}/{st} 外表面锐角边未显著消除: v4={audit_v4['sharp_edge_ratio']:.4f}, "
            f"v5_ext={audit_v5['exterior_sharp_edge_ratio']:.4f}"
        )
        assert 2.6 <= audit_v5["detail_displacement_rms_mm"] <= 24.0
        assert audit_v5["num_mfg_features"] >= 16


@pytest.mark.parametrize(
    "subtype",
    [
        "compact_hatch_biw",
        "sports_coupe_biw",
        "sedan_biw",
        "fullsize_offroad_suv_biw",
        "mpv_7seat_biw",
        "fullsize_pickup_biw",
    ],
)
def test_v5_all_automotive_subtypes_realistic_openings_and_crease_graph(subtype: str) -> None:
    """验证全部 6 款真实尺寸梯度程序化白车身（含全尺寸敞开长货斗皮卡与 7 座 MPV）均具合理比例与高密折痕图。"""
    rng = np.random.default_rng(6001 + sum(ord(c) for c in subtype))
    guide = sample_guide_workspace("automotive_biw", "hard", rng, forced_subtype=subtype)
    parts, mesh, hulls, portals, corners, _ = generate_automotive_shell(
        guide, rng, enable_v5_micro_details=True, detail_strength=1.0
    )
    assert parts is None
    assert len(mesh.faces) >= 18000
    assert len(hulls) >= 8 and len(corners) >= 10
    eng_portals = [p for p in portals if p.name == "engine_bay_open"]
    assert len(eng_portals) == 1
    assert eng_portals[0].height >= 0.65, f"{subtype} 前机舱宽度过窄像假方洞: {eng_portals[0].height}"
    if subtype == "fullsize_pickup_biw":
        bed_p = [p for p in portals if p.name == "pickup_bed_open"]
        assert len(bed_p) == 1 and bed_p[0].width >= 1.45 and bed_p[0].height >= 1.35, "全尺寸皮卡货斗未敞开成真实大尺寸！"
    sh = SurfaceQueryHelper(mesh, num_samples=12000, seed=19)
    cg = CreaseSeamGraph(
        mesh=mesh,
        surf_helper=sh,
        body_min=mesh.bounds[0],
        body_max=mesh.bounds[1],
        portals=portals,
        wp_collider=None,
        rng=rng,
        corner_zones=corners,
    )
    assert len(cg.node_pos) >= 250


def test_v5_exotic_micro_sculpting_preserves_tight_openings() -> None:
    """验证 v5 高分奇异体微雕叠加后仍严守大开口审计门禁且具真实多尺度表面微细节。"""
    rng = np.random.default_rng(7077)
    guide = sample_guide_workspace("exotic_topology", "hard", rng, forced_subtype="gyroid_monolith")
    mesh, hulls, portals, corners, (max_open, open_ratio) = generate_exotic_shell(
        guide, rng, grid_res=80, enable_v5_micro_details=True, detail_strength=1.0
    )
    audit = mesh.metadata["v5_detail_audit"]
    assert len(mesh.faces) >= 16000
    assert max_open <= 0.66 and open_ratio <= 0.26
    assert len(hulls) >= 8 and len(portals) >= 2 and len(corners) >= 8
    assert audit["detail_displacement_rms_mm"] >= 3.0
    assert audit["num_mfg_features"] >= 15


def test_v5_1_universal_concave_dihedral_detector() -> None:
    """验证 v5.1 切平面双射线内凹二面角探测算子精准命中 90° 内凹槽角、拒绝凸角并提取强制内凹接缝。"""
    from mp3d_dataset.geometry.anti_imprint import manifold_box, manifold_to_trimesh

    # 用布尔差集构造真实水密焊接的开放式 U 型槽（外表面全为 270° 凸角，内底与两侧/前壁构成严格 90° 内凹接缝！）
    outer = manifold_box(np.array([-1.0, -0.70, 0.50]), np.array([1.0, 0.70, 1.30]))
    inner = manifold_box(np.array([-1.1, -0.60, 0.60]), np.array([0.90, 0.60, 1.40]))
    mesh = manifold_to_trimesh(outer - inner)

    wp_col = WorkpieceCoalCollider.from_trimesh(mesh)
    sh = SurfaceQueryHelper(mesh, num_samples=12000, seed=42)
    rng = np.random.default_rng(42)
    cg = CreaseSeamGraph(
        mesh=mesh,
        surf_helper=sh,
        body_min=mesh.bounds[0],
        body_max=mesh.bounds[1],
        portals=[],
        wp_collider=wp_col,
        rng=rng,
    )
    assert len(cg.concave_entries) >= 35, f"未能检测到足够内凹直角接缝节点: {len(cg.concave_entries)}"
    conc_angles = [cg.entries[e].concave_angle_deg for e in cg.concave_entries]
    assert float(np.median(conc_angles)) <= 105.0, f"内凹角估计偏大: median={np.median(conc_angles):.1f}°"
    # 确认没有把外表面简单凸角误判为内凹接缝
    ext_simple_conc = [e for e in cg.concave_entries if cg.entries[e].zone == "simple_accessible_seam"]
    assert len(ext_simple_conc) == 0, f"外凸简单边被误判为内凹接缝: {len(ext_simple_conc)}"

    seams = cg.extract_mandatory_concave_seams(rng, max_seams=12)
    assert len(seams) >= 3, f"强制内凹接缝提取不足: {len(seams)}"


def test_v5_2_cone_and_tri_pyramid_tip_tcp_and_coal_exactness() -> None:
    """严格检验 v5.2 圆锥与正三角锥末端几何、5-10mm 锥尖外延 TCP 与 coal BVH 精确碰撞距离。"""
    from mp3d_dataset.robot.generator import generate_manipulator_spec, get_link_capsules_local
    from mp3d_dataset.robot.kinematics import RobotKinematics
    from mp3d_dataset.witness.collision import canonical_z_align_matrix, make_tip_coal_shape

    # 1. 验证圆锥与正三角锥尖端到 TCP 精确外延 5~10 mm 且与 +Z_tcp 严格共线
    rng = np.random.default_rng(202652)
    seen_shapes = set()
    for i in range(16):
        spec = generate_manipulator_spec(i, rng, [1.5, 0.0, 0.5], [0.0, 0.0, 0.0, 1.0])
        assert spec.tool.tip_shape in ("cone", "tri_pyramid")
        seen_shapes.add(spec.tool.tip_shape)
        assert 0.005 <= spec.tool.tip_tcp_extension_m <= 0.010
        caps = get_link_capsules_local(spec)
        tip_caps = [c for c in caps if c.parent_joint_idx == 7 and c.geom_type in ("cone", "tri_pyramid")]
        assert len(tip_caps) == 1
        tc = tip_caps[0]
        base_p = np.asarray(tc.p0_local, dtype=np.float64)
        apex_p = np.asarray(tc.p1_local, dtype=np.float64)
        tcp_p = np.asarray(spec.tool.tcp_offset_xyz, dtype=np.float64)
        ext_vec = tcp_p - apex_p
        ext_len = float(np.linalg.norm(ext_vec))
        assert abs(ext_len - spec.tool.tip_tcp_extension_m) < 1e-5
        cone_dir = (apex_p - base_p) / max(1e-8, float(np.linalg.norm(apex_p - base_p)))
        assert float(np.dot(cone_dir, ext_vec / ext_len)) > 0.9999

        kin = RobotKinematics(spec)
        world_prims = kin.fk_capsules_world(kin.home_q)
        cone_prims = [c for c in world_prims if len(c) >= 6 and c[3] == 7]
        assert len(cone_prims) == 1

    assert seen_shapes == {"cone", "tri_pyramid"}

    # 2. 验证 coal.Cone 与 coal.Convex(正三角锥) 对 BVH 平面的精确距离与 security_margin
    slab = trimesh.creation.box(extents=[1.0, 1.0, 0.1])
    slab.apply_translation([0.0, 0.0, -0.05])
    col = WorkpieceCoalCollider.from_trimesh(slab)
    R_down = canonical_z_align_matrix(np.array([0.0, 0.0, 0.11]), np.array([0.0, 0.0, 0.01]))
    for gt in ("cone", "tri_pyramid"):
        sh = make_tip_coal_shape(gt, 0.018, 0.10)
        p0, p1 = np.array([0.0, 0.0, 0.11]), np.array([0.0, 0.0, 0.01])
        d_exact = col.shape_min_distance(sh, R_down, 0.5 * (p0 + p1))
        assert abs(d_exact - 0.010) < 1e-4, f"{gt} 精确距面偏差过大: {d_exact}"
        assert col.shape_collides(sh, R_down, p0, p1, 0.018, clearance=0.005) is False
        assert col.shape_collides(sh, R_down, p0, p1, 0.018, clearance=0.015) is True


def test_v5_end_to_end_procedural_biw_zero_trust_bvh(tmp_path: Path) -> None:
    """对 v5.2 一体化程序化白车身（sports_coupe_biw）执行 5-15mm 贴面 + 锥体末端端到端零信任校验。"""
    cfg = SceneBuildConfig(
        scene_id="scene_v5_e2e_coupe",
        split="train",
        seed=8821,
        difficulty="hard",
        topology_family="automotive_biw",
        topology_subtype="sports_coupe_biw",
        num_robots_range=(3, 4),
        num_paths_range=(20, 24),
        handoff_ratio_range=(0.15, 0.24),
        free_space_ratio_range=(0.06, 0.10),
        multi_mode_ratio=0.25,
        clearance_range=(0.018, 0.040),
        baffle_count_range=(2, 3),
        path_step_m=0.024,
        traj_dt_s=0.035,
        sdf_grid_resolution=80,
        min_required_paths=16,
        enable_v5_micro_details=True,
        detail_strength=1.0,
        max_retries=6,
    )
    ok, meta, msg = build_single_scene(cfg, tmp_path)
    assert ok and meta is not None, f"v5.2 程序化白车身端到端构建失败: {msg}"
    ver = verify_scene_from_disk(tmp_path / "train" / cfg.scene_id, collision_mode="bvh")
    assert ver.passed, f"v5.2 零信任终检未通过: {ver.failure_reasons}"
    assert ver.workpiece_collisions == 0 and ver.self_collisions == 0
    assert meta.schema_version == "5.3"
    assert 5.0 <= meta.avg_path_surface_dist_mm <= 15.5
    assert meta.num_mfg_features >= 16
    assert meta.num_mandatory_concave_paths >= 3
    assert meta.detail_displacement_rms_mm >= 3.0
    assert meta.exterior_sharp_edge_ratio < 0.04


def test_v5_2_panel_seam_conformal_merge_and_symmetry() -> None:
    """全面验证 v5.2 工业级板件接缝引擎：板件边界识别、保角随形去锯齿、连续断缝合并、短段过滤与左右对称补全！"""
    from mp3d_dataset.geometry.anti_imprint import manifold_box, manifold_to_trimesh
    from mp3d_dataset.paths.panel_seams import (
        _merge_continuous_seams,
        extract_optimized_panel_seams,
        regularize_conformal_seam,
    )

    # 1. 构造左右严格对称的开放 U 型板件腔体 + 地板横向加强筋（检验板件识别、随形起伏与左右对称性！）
    outer = manifold_box(np.array([-1.2, -0.75, 0.40]), np.array([1.2, 0.75, 1.30]))
    inner = manifold_box(np.array([-1.1, -0.65, 0.50]), np.array([1.1, 0.65, 1.40]))
    crossmember = manifold_box(np.array([-0.10, -0.65, 0.50]), np.array([0.10, 0.65, 0.58]))
    mesh = manifold_to_trimesh((outer - inner) + crossmember)
    wp_col = WorkpieceCoalCollider.from_trimesh(mesh)
    sh = SurfaceQueryHelper(mesh, num_samples=16000, seed=52)
    rng = np.random.default_rng(52)

    seams = extract_optimized_panel_seams(
        mesh=mesh,
        surf_helper=sh,
        wp_collider=wp_col,
        body_min=mesh.bounds[0],
        body_max=mesh.bounds[1],
        portals=[],
        corner_zones=[],
        rng=rng,
        step_m=0.024,
        standoff_range_m=(0.008, 0.012),
        max_seams=20,
    )
    assert len(seams) >= 4, f"板件接缝识别数量不足: {len(seams)}"
    # 全部接缝严格落在 5~15mm 精确 BVH 贴面带，且全部满足最小长度过滤（无孤立极短噪点）
    for s in seams:
        arc = float(np.sum(np.linalg.norm(np.diff(s.positions, axis=0), axis=1)))
        assert arc >= 0.18, f"孤立短段未被过滤: len={arc:.3f}m"
        assert 0.0048 <= s.surface_dist_m <= 0.0155, f"贴面距离超标: {s.surface_dist_m*1000:.2f}mm"
    assert any(s.is_bilateral_paired for s in seams), "对称腔体未触发左右对称校验配对！"

    # 2. 验证保角随形规整器：强压制侧向 ±25mm 锯齿摆动，同时保留法向 45mm 高度起伏（随板面起伏！）
    xs = np.linspace(-0.6, 0.6, 51)
    y_zig = 0.024 * np.sin(np.arange(len(xs)) * 2.1)  # 模拟网格侧向锯齿
    z_bump = 0.045 * np.exp(-((xs / 0.14) ** 2))      # 模拟地板横向加强筋真实起伏
    pts_noisy = np.column_stack([xs, y_zig, z_bump])
    nrms_up = np.tile(np.array([[0.0, 0.0, 1.0]]), (len(xs), 1))
    reg_p, _ = regularize_conformal_seam(pts_noisy, nrms_up, step_m=0.024)
    assert float(np.std(reg_p[:, 1])) < float(np.std(y_zig)) * 0.35, "侧向锯齿抖动未能显著拉直！"
    assert float(np.max(reg_p[:, 2]) - np.min(reg_p[:, 2])) >= 0.032, "板面法向高度起伏被过度削平！"

    # 3. 验证连续微断缝（65mm 间隙）自动合并，且不中断后续合法对合并
    x1 = np.linspace(-0.80, -0.04, 32)
    x2 = np.linspace(0.025, 0.80, 32)  # 间距 65mm < 115mm
    p1 = np.column_stack([x1, np.full_like(x1, -0.635), np.full_like(x1, 0.515)])
    p2 = np.column_stack([x2, np.full_like(x2, -0.635), np.full_like(x2, 0.515)])
    n_bis = np.array([0.0, 0.7071, 0.7071])
    merged = _merge_continuous_seams(
        [
            (p1, np.tile(n_bis, (len(p1), 1)), "interior_floor_corner", "panel_corner", 90.0, 0.0),
            (p2, np.tile(n_bis, (len(p2), 1)), "interior_floor_corner", "panel_corner", 90.0, 0.0),
        ],
        sh,
        None,
        max_gap_m=0.115,
    )
    assert len(merged) == 1, f"同轴 65mm 断缝未能成功合并: len={len(merged)}"
    assert float(np.sum(np.linalg.norm(np.diff(merged[0][0], axis=0), axis=1))) >= 1.55


def test_v5_3_multiscale_sizes_front_rear_6arms_and_overlap() -> None:
    """验证 v5.3 尺寸梯度拉开（3.7m 小车 -> 5.6m 皮卡 / 2.6m~5.4m 工业件）、2-6 臂自适应、前后站位与同侧重合工作区。"""
    from mp3d_dataset.robot.layout import compute_adaptive_robot_count, generate_robot_layout

    rng = np.random.default_rng(202653)
    # 1. 验证 6 款程序化车型呈现真实严格递增的尺寸梯度
    g_hatch = sample_guide_workspace("automotive_biw", "hard", rng, forced_subtype="compact_hatch_biw")
    g_sedan = sample_guide_workspace("automotive_biw", "hard", rng, forced_subtype="sedan_biw")
    g_mpv = sample_guide_workspace("automotive_biw", "hard", rng, forced_subtype="mpv_7seat_biw")
    g_pickup = sample_guide_workspace("automotive_biw", "hard", rng, forced_subtype="fullsize_pickup_biw")
    assert 2.0 * g_hatch.half_extents[0] < 4.15
    assert 2.0 * g_sedan.half_extents[0] > 2.0 * g_hatch.half_extents[0] + 0.45
    assert 2.0 * g_mpv.half_extents[0] >= 5.05
    assert 2.0 * g_pickup.half_extents[0] >= 5.30

    # 2. 验证小/中/大工业件尺寸跨度与自适应不拥挤臂数（2~6 台）
    g_s = sample_guide_workspace("industrial_csg", "hard", rng, size_tier="small")
    g_l = sample_guide_workspace("industrial_csg", "hard", rng, size_tier="large")
    assert 2.0 * g_s.half_extents[0] <= 3.05 and 2.0 * g_l.half_extents[0] >= 4.75
    cnts_s = [compute_adaptive_robot_count(g_s.half_extents, (2, 6), rng) for _ in range(30)]
    cnts_l = [compute_adaptive_robot_count(g_l.half_extents, (2, 6), rng) for _ in range(30)]
    assert max(cnts_s) <= 4 and min(cnts_l) >= 4 and max(cnts_l) == 6

    # 3. 验证大型 5.5m 车布置 6 台机械臂：出现前后站位、任意落地臂间距 >= 1.55m、同侧机械臂必有重合工作区！
    seen_front_or_rear = False
    for k in range(12):
        r_k = np.random.default_rng(7100 + k)
        _, robots = generate_robot_layout(6, g_pickup.half_extents, g_pickup.center_z, "automotive_biw", r_k)
        assert len(robots) == 6
        for r in robots:
            if r.mount_type == "floor" and abs(r.base_position[0]) > g_pickup.half_extents[0] + 0.50:
                seen_front_or_rear = True
        for i in range(6):
            for j in range(i + 1, 6):
                bi = np.asarray(robots[i].base_position)
                bj = np.asarray(robots[j].base_position)
                assert float(np.linalg.norm(bi - bj)) >= 1.50
                if robots[i].mount_type == "floor" and robots[j].mount_type == "floor":
                    if abs(bi[1]) > g_pickup.half_extents[1] + 0.5 and abs(bj[1]) > g_pickup.half_extents[1] + 0.5 and bi[1] * bj[1] > 0:
                        dxy = float(np.hypot(bi[0] - bj[0], bi[1] - bj[1]))
                        assert (robots[i].approx_reach + robots[j].approx_reach) - dxy >= 1.50
    assert seen_front_or_rear, "多轮大型 6 臂布局均未启用车头/车尾前后端站位！"
