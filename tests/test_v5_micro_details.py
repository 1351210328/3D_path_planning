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
    "subtype", ["sports_coupe_biw", "sedan_biw", "suv_biw", "van_frame", "hatchback_biw"]
)
def test_v5_all_automotive_subtypes_realistic_openings_and_crease_graph(subtype: str) -> None:
    """验证全部 5 款程序化白车身均具备真实开放机舱（无邮票小方洞）、丰富微细节且兼容曲率感知折痕图。"""
    rng = np.random.default_rng(6001 + sum(ord(c) for c in subtype))
    guide = sample_guide_workspace("automotive_biw", "hard", rng, forced_subtype=subtype)
    parts, mesh, hulls, portals, corners, _ = generate_automotive_shell(
        guide, rng, enable_v5_micro_details=True, detail_strength=1.0
    )
    assert parts is None
    assert len(mesh.faces) >= 18000
    assert len(hulls) >= 8 and len(corners) >= 10
    # 确认采用真实开放式前机舱（width/height 真实合理，彻底杜绝假小方洞！）
    eng_portals = [p for p in portals if p.name == "engine_bay_open"]
    assert len(eng_portals) == 1
    assert eng_portals[0].height >= 0.65, f"{subtype} 前机舱宽度过窄像假方洞: {eng_portals[0].height}"
    # 验证曲率感知 CreaseSeamGraph 能在光滑 C2 倒角车身上稳定提取高密度结构折痕骨架！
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


def test_v5_end_to_end_procedural_biw_zero_trust_bvh(tmp_path: Path) -> None:
    """对 v5.1 一体化程序化白车身（sports_coupe_biw）执行完整端到端生成与零信任 BVH 校验。"""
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
        path_step_m=0.036,
        traj_dt_s=0.035,
        sdf_grid_resolution=80,
        min_required_paths=16,
        enable_v5_micro_details=True,
        detail_strength=1.0,
        max_retries=6,
    )
    ok, meta, msg = build_single_scene(cfg, tmp_path)
    assert ok and meta is not None, f"v5.1 程序化白车身端到端构建失败: {msg}"
    ver = verify_scene_from_disk(tmp_path / "train" / cfg.scene_id, collision_mode="bvh")
    assert ver.passed, f"v5.1 零信任终检未通过: {ver.failure_reasons}"
    assert ver.workpiece_collisions == 0 and ver.self_collisions == 0
    assert meta.schema_version == "5.1"
    assert meta.num_mfg_features >= 16
    assert meta.num_mandatory_concave_paths >= 3
    assert meta.detail_displacement_rms_mm >= 3.0
    assert meta.exterior_sharp_edge_ratio < 0.04
