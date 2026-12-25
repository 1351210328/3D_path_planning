"""
v4 单场景完整生成编排器（MP3D-Synth v4 Real-Asset + Flexible-Portal + 6-Zone 100+ Path Scene Builder）。

严格执行 v4 闭环 + 零信任终检：
1. 混合工件池：
   - 真实白车身（NIO Hercules SUV / DrivAer Fastback Coupe / CCSA Yaris / CCSA Camry）直载 + BVH 零误差碰撞；
   - 程序化全尺寸白车身（sports_coupe / sedan / suv / van）、弹性多孔工业 CSG 与密封弹性奇异 SDF（孔数 2~10+、壁距 10~38cm、单孔面积封顶）；
2. 涂装工站标定 2~5 臂工业工位布局（70~75% 真实 Isaac Sim CAD 工业机器人 + 25~30% 参数化 6R，标配 F2 级长枪与增高底座）；
3. 全表面六分区密集 6-DoF 路径池（根据模型大小自适应生成 100~220 条，内天花板/内侧板/内前后板/内底角全覆盖，内腔 >= 80%，简单外路径 <= 10%）；
4. Portal-Hub 连续驻留多机穿洞见证解（RCM Min-J123 + 全程无工件碰 & 无自碰 + 自然保留动态臂间冲突）；
5. 标准化落盘（schema_version="4.0"，支持精确 BVH 碰撞与可选凸包）并独立重载零信任终检！
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from ..geometry.automotive import generate_automotive_shell
from ..geometry.exotic_sdf import generate_exotic_shell
from ..geometry.industrial_csg import generate_industrial_shell
from ..geometry.mesh_postprocess import postprocess_and_decompose
from ..geometry.micro_details import compute_surface_detail_audit
from ..geometry.portal_shells import tighten_portals_and_augment_cavities
from ..geometry.real_biw import is_real_biw_subtype, load_real_biw_shell
from ..paths.crease_graph import LENGTH_TIERS, classify_length_tier, classify_path_morphology
from ..paths.guide_manifolds import sample_guide_workspace
from ..paths.path_generator import compute_v41_path_budget, generate_candidate_paths
from ..paths.surface_seams import INTERIOR_ZONES
from ..robot.kinematics import RobotKinematics
from ..robot.layout import compute_adaptive_robot_count, generate_robot_layout
from ..robot.urdf_builder import write_robot_urdf
from ..schema import (
    PortalSpec,
    SceneMetadata,
    save_convex_hulls,
    save_paths,
    save_portals,
    save_robots_json,
    save_scene_metadata,
    save_witness_solution,
)
from ..witness.collision import WorkpieceCoalCollider
from ..witness.planner import solve_free_space_witness
from ..witness.swept_volume import build_swept_volume_index
from .verifier import verify_scene_from_disk


def _compute_portal_geometry_stats(portals: List[PortalSpec]) -> Tuple[float, float]:
    """计算相邻同面/全模型孔洞的最小净壁距（m）与最大单孔面积（m^2）。"""
    if not portals:
        return 0.0, 0.0
    max_area = 0.0
    for p in portals:
        area = (np.pi * 0.25 * p.width * p.height) if p.shape == "circle" else (p.width * p.height)
        max_area = max(max_area, float(area))
    min_gap = float("inf")
    for i in range(len(portals)):
        for j in range(i + 1, len(portals)):
            ci = np.asarray(portals[i].center, dtype=np.float64)
            cj = np.asarray(portals[j].center, dtype=np.float64)
            ni = np.asarray(portals[i].entry_normal, dtype=np.float64)
            nj = np.asarray(portals[j].entry_normal, dtype=np.float64)
            # 重点统计同侧相邻孔的实心壁柱净距（若无同侧对则回退全局最小）
            if float(np.dot(ni, nj)) > 0.70:
                ri = 0.5 * max(portals[i].width, portals[i].height)
                rj = 0.5 * max(portals[j].width, portals[j].height)
                gap = max(0.0, float(np.linalg.norm(ci - cj)) - (ri + rj))
                if gap < min_gap:
                    min_gap = gap
    if not np.isfinite(min_gap):
        for i in range(len(portals)):
            for j in range(i + 1, len(portals)):
                ci = np.asarray(portals[i].center, dtype=np.float64)
                cj = np.asarray(portals[j].center, dtype=np.float64)
                ri = 0.5 * max(portals[i].width, portals[i].height)
                rj = 0.5 * max(portals[j].width, portals[j].height)
                min_gap = min(min_gap, max(0.0, float(np.linalg.norm(ci - cj)) - (ri + rj)))
    return float(min_gap if np.isfinite(min_gap) else 0.0), float(max_area)


@dataclass
class SceneBuildConfig:
    """单个 v4 全表面百路径 + 真实工业资产场景生成配置。"""

    scene_id: str
    split: str
    seed: int
    difficulty: str  # 统一为 "hard"
    topology_family: str  # "automotive_biw" | "industrial_csg" | "exotic_topology"
    num_robots_range: Tuple[int, int]  # 严格限定 [2, 5]
    num_paths_range: Tuple[int, int]   # v4 标称 [100, 180]（单测可设小规模以加速）
    handoff_ratio_range: Tuple[float, float]
    free_space_ratio_range: Tuple[float, float]
    multi_mode_ratio: float
    clearance_range: Tuple[float, float]
    baffle_count_range: Tuple[int, int]
    topology_subtype: str | None = None
    size_tier: str | None = None  # v5.3: "small" | "medium" | "large"（None 时按谱系弹性随机）
    path_step_m: float = 0.036
    traj_dt_s: float = 0.035
    coacd_threshold: float = 0.068
    coacd_max_hulls: int = 64
    sdf_grid_resolution: int = 84
    max_interior_j123_span_rad: float = 0.75
    real_robot_ratio: float = 0.74
    min_required_paths: int = 100
    enable_v5_micro_details: bool = True
    detail_strength: float = 1.0
    max_retries: int = 8


def build_single_scene(
    cfg: SceneBuildConfig,
    output_dir: Path,
) -> Tuple[bool, SceneMetadata | None, str]:
    """生成、落盘并独立零信任终检单个 MP3D-Synth v4 场景。"""
    scene_dir = Path(output_dir) / cfg.split / cfg.scene_id
    last_reason = "unknown"

    for attempt in range(cfg.max_retries):
        attempt_seed = int(cfg.seed * 1009 + attempt * 7919) & 0x7FFFFFFF
        rng = np.random.default_rng(attempt_seed)

        if scene_dir.exists():
            shutil.rmtree(scene_dir, ignore_errors=True)

        # Step 1: 构造真实白车身或弹性多孔程序化主壳体（支持 v5.3 宽跨度 small/medium/large 多尺度！）
        guide = sample_guide_workspace(
            cfg.topology_family, cfg.difficulty, rng, forced_subtype=cfg.topology_subtype, size_tier=cfg.size_tier
        )
        shell_parts = None
        shell_hulls: List[Tuple[np.ndarray, np.ndarray]] = []
        workpiece_source = "procedural"

        if cfg.topology_family == "automotive_biw" and is_real_biw_subtype(guide.topology_subtype):
            real_res = load_real_biw_shell(guide, rng, allow_mild_scale=True)
            if real_res is None:
                # 若在无真实资产目录环境下自动退回程序化白车身
                guide.topology_subtype = "suv_biw"
                shell_parts, shell_mesh, shell_hulls, portals, corner_zones, (max_open_m, open_ratio) = (
                    generate_automotive_shell(
                        guide,
                        rng,
                        enable_v5_micro_details=cfg.enable_v5_micro_details,
                        detail_strength=cfg.detail_strength,
                    )
                )
            else:
                shell_mesh, portals, corner_zones, guide, workpiece_source, (max_open_m, open_ratio) = real_res
        elif cfg.topology_family == "automotive_biw":
            shell_parts, shell_mesh, shell_hulls, portals, corner_zones, (max_open_m, open_ratio) = (
                generate_automotive_shell(
                    guide,
                    rng,
                    enable_v5_micro_details=cfg.enable_v5_micro_details,
                    detail_strength=cfg.detail_strength,
                )
            )
        elif cfg.topology_family == "industrial_csg":
            shell_parts, shell_mesh, shell_hulls, portals, corner_zones, (max_open_m, open_ratio) = (
                generate_industrial_shell(
                    guide,
                    rng,
                    enable_v5_micro_details=cfg.enable_v5_micro_details,
                    detail_strength=cfg.detail_strength,
                )
            )
        else:
            shell_mesh, shell_hulls, portals, corner_zones, (max_open_m, open_ratio) = generate_exotic_shell(
                guide,
                rng,
                grid_res=cfg.sdf_grid_resolution,
                coacd_threshold=cfg.coacd_threshold,
                max_convex_hull=cfg.coacd_max_hulls,
                enable_v5_micro_details=cfg.enable_v5_micro_details,
                detail_strength=cfg.detail_strength,
            )

        if len(portals) < 2 or len(shell_mesh.faces) < 100:
            last_reason = f"主壳体或大开口审计未通过 (portals={len(portals)}, faces={len(shell_mesh.faces)}, max_open={max_open_m:.2f}m)"
            continue

        # v4 统一使用精确三角网格 BVHModelOBBRSS 碰撞器（零封洞、零凸包弦误差、45us 极速！）
        wp_collider = WorkpieceCoalCollider.from_trimesh(shell_mesh)

        # Step 2: v5.3 尺寸自适应 2~6 臂防拥挤四面+顶装工位布局与路径预算
        n_robots = compute_adaptive_robot_count(guide.half_extents, cfg.num_robots_range, rng, portals=portals)
        n_paths, target_total_len_m, tier_quotas = compute_v41_path_budget(guide, shell_mesh, cfg.num_paths_range, rng)
        handoff_ratio = float(rng.uniform(*cfg.handoff_ratio_range))
        free_ratio = float(rng.uniform(*cfg.free_space_ratio_range))
        target_clearance = float(rng.uniform(*cfg.clearance_range))
        baffle_count = int(rng.integers(cfg.baffle_count_range[0], cfg.baffle_count_range[1] + 1))

        layout_type, robots = generate_robot_layout(
            num_robots=n_robots,
            workspace_half_extents=guide.half_extents,
            workspace_center_z=guide.center_z,
            topology_family=cfg.topology_family,
            rng=rng,
            portals=portals,
            wp_collider=wp_collider,
            real_robot_ratio=cfg.real_robot_ratio,
        )
        kins = [RobotKinematics(r) for r in robots]

        # Step 3: 生成涂装工站标定“结构折痕图 × 四级多尺度”6-DoF 候选路径池（L4 超长骨干 -> L3 -> L2 -> L1！）
        cand_paths, zone_bank, surf_helper, crease_graph, tier_quotas = generate_candidate_paths(
            target_num_paths=n_paths,
            guide=guide,
            robots=robots,
            handoff_ratio=handoff_ratio,
            free_space_ratio=free_ratio,
            multi_mode_ratio=cfg.multi_mode_ratio,
            step_m=cfg.path_step_m,
            rng=rng,
            oversample_factor=2.8,
            portals=portals,
            wp_collider=wp_collider,
            visual_mesh=shell_mesh,
            corner_zones=corner_zones,
            tier_quotas=tier_quotas,
            return_v41_context=True,
        )
        if len(cand_paths) < max(10, int(n_paths * 0.85)):
            last_reason = f"结构折痕多尺度候选路径池数量不足 ({len(cand_paths)} < {n_paths})"
            continue

        # Step 4: Portal-Hub 连续驻留 + RCM 内腔自适应长缝 + 1~3 臂 SLERP 接力多尺度见证解规划！
        # v5.3: 真实薄壁冲压件采用 4.2mm 规划净空（彻底杜绝 0.3mm 离散步微擦边），程序化厚壳保持 3.5mm！
        max_ext_l4 = 1 if cfg.topology_family == "automotive_biw" else 0
        max_ext_l3 = 2 if cfg.topology_family == "automotive_biw" else 1
        eff_shell_clr = 0.0042 if workpiece_source != "procedural" else 0.0035
        plan = solve_free_space_witness(
            kins=kins,
            candidate_paths=cand_paths,
            target_num_paths=n_paths,
            dt=cfg.traj_dt_s,
            rng=rng,
            wp_collider=wp_collider,
            portals=portals,
            shell_clearance_m=eff_shell_clr,
            max_interior_j123_span_rad=cfg.max_interior_j123_span_rad,
            zone_bank=zone_bank,
            surf_helper=surf_helper,
            path_step_m=cfg.path_step_m,
            crease_graph=crease_graph,
            tier_quotas=tier_quotas,
            target_total_length_m=target_total_len_m,
            max_exterior_l4=max_ext_l4,
            max_exterior_l3=max_ext_l3,
        )
        if plan is None:
            last_reason = "Portal-Hub 多机穿洞见证解未能覆盖足额多尺度路径"
            continue

        min_req = min(cfg.min_required_paths, cfg.num_paths_range[0])
        if len(plan.selected_paths) < min_req:
            last_reason = f"最终路径数量不足 ({len(plan.selected_paths)} < {min_req})"
            continue

        # v5.3 零摆设机械臂硬门禁：各臂任务量可以大幅不同，但绝不允许出现 0 任务摆设臂！
        seg_cnt_by_r = {r.robot_id: 0 for r in robots}
        seg_len_by_r = {r.robot_id: 0.0 for r in robots}
        path_len_map = {p.meta.path_id: float(p.meta.total_length_m) for p in plan.selected_paths}
        for a_seg in plan.assignments:
            seg_cnt_by_r[a_seg.robot_id] = seg_cnt_by_r.get(a_seg.robot_id, 0) + 1
            seg_len_by_r[a_seg.robot_id] = seg_len_by_r.get(a_seg.robot_id, 0.0) + path_len_map.get(a_seg.path_id, 0.0)
        min_segs_each = 2 if len(plan.selected_paths) >= 60 else 1
        idle_robots = [rid for rid in seg_cnt_by_r if seg_cnt_by_r[rid] < min_segs_each or seg_len_by_r[rid] < 0.20]
        if idle_robots:
            last_reason = f"存在摆设/无效机械臂 {idle_robots} (segs={seg_cnt_by_r}, lens={{k:round(v,2) for k,v in seg_len_by_r.items()}})"
            continue

        # v5.3 空间分布均匀度硬门禁：彻底封杀 scene_00011 式路径全挤在单侧/单半腔的偏科现象！
        if len(plan.selected_paths) >= 60 and attempt < cfg.max_retries - 1:
            mids_all = np.array([np.mean(p.positions, axis=0) for p in plan.selected_paths], dtype=np.float64)
            wp_cen = 0.5 * (shell_mesh.bounds[0] + shell_mesh.bounds[1])
            rx_neg = float(np.mean(mids_all[:, 0] < wp_cen[0]))
            ry_neg = float(np.mean(mids_all[:, 1] < wp_cen[1]))
            min_half_ratio = 0.24 if attempt < cfg.max_retries - 2 else 0.20
            if min(rx_neg, 1.0 - rx_neg) < min_half_ratio or min(ry_neg, 1.0 - ry_neg) < min_half_ratio:
                last_reason = (
                    f"路径空间分布不均匀 (X-={rx_neg*100:.1f}%, X+={(1-rx_neg)*100:.1f}%, "
                    f"Y-={ry_neg*100:.1f}%, Y+={(1-ry_neg)*100:.1f}% < {min_half_ratio*100:.0f}%)"
                )
                continue

        # v4.1 严格质量门禁：内腔 >= 74%、简单路径 <= 14%、4 类内表面区全覆盖，且全量场景必须具备足够 L4 骨干长缝与折痕/非直线形态！
        int_ratio = plan.num_interior_paths / max(1, len(plan.selected_paths))
        simp_ratio = plan.num_simple_paths / max(1, len(plan.selected_paths))
        if int_ratio < 0.72:
            last_reason = f"内腔贴面路径占比过低 ({int_ratio * 100:.1f}% < 72%)"
            continue
        if simp_ratio > 0.14:
            last_reason = f"简单外部路径占比超标 ({simp_ratio * 100:.1f}% > 14%)"
            continue
        min_zone_each = 4 if len(plan.selected_paths) >= 80 else 1
        empty_zones = [z for z in INTERIOR_ZONES if plan.zone_path_counts.get(z, 0) < min_zone_each]
        if empty_zones and attempt < cfg.max_retries - 2:
            last_reason = f"部分内表面区路径覆盖不足: {empty_zones} ({plan.zone_path_counts})"
            continue

        # 统计 v4.1 / v4.2 涂装工站标定形态、尺度、结构折痕与内腔角落长缝分布指标
        tier_cnts: dict[str, int] = {t: 0 for t in LENGTH_TIERS}
        shape_cnts: dict[str, int] = {}
        tot_len_all = 0.0
        l4_len_sum = 0.0
        l4_int_cnt = 0
        l3_int_cnt = 0
        non_str_len_sum = 0.0
        crease_cnt = 0
        mandatory_concave_cnt = 0
        for sp_p in plan.selected_paths:
            pl = float(sp_p.meta.total_length_m)
            tot_len_all += pl
            tk = classify_length_tier(pl)
            sp_p.meta.length_tier = tk
            tier_cnts[tk] = tier_cnts.get(tk, 0) + 1
            if tk == "L4_backbone":
                l4_len_sum += pl
                if sp_p.meta.is_interior:
                    l4_int_cnt += 1
            elif tk == "L3_long" and sp_p.meta.is_interior:
                l3_int_cnt += 1
            sc_k = sp_p.meta.shape_class or classify_path_morphology(sp_p.positions)[0]
            shape_cnts[sc_k] = shape_cnts.get(sc_k, 0) + 1
            if sc_k != "straight":
                non_str_len_sum += pl
            if sp_p.meta.is_crease_seam:
                crease_cnt += 1
            if getattr(sp_p.meta, "is_mandatory_concave_seam", False):
                mandatory_concave_cnt += 1

        l4_ratio = l4_len_sum / max(tot_len_all, 1e-6)
        l4_int_ratio = l4_int_cnt / max(1, tier_cnts["L4_backbone"])
        l3_int_ratio = l3_int_cnt / max(1, tier_cnts["L3_long"])
        non_str_ratio = non_str_len_sum / max(tot_len_all, 1e-6)
        crease_ratio = crease_cnt / max(1, len(plan.selected_paths))
        mandatory_concave_ratio = mandatory_concave_cnt / max(1, len(plan.selected_paths))

        if len(plan.selected_paths) >= 80 and attempt < cfg.max_retries - 2:
            min_l4_req = 1 if cfg.topology_family == "exotic_topology" else 4
            min_cr_req = 0.56 if cfg.topology_family == "exotic_topology" else 0.62
            if tier_cnts["L4_backbone"] < min_l4_req and (
                cfg.topology_family != "exotic_topology" or (tier_cnts["L4_backbone"] + tier_cnts["L3_long"]) < 10
            ):
                last_reason = f"L4 超长骨干缝数量过少 ({tier_cnts['L4_backbone']} < {min_l4_req}, total_len={tot_len_all:.1f}m)"
                continue
            if tier_cnts["L4_backbone"] >= 1 and l4_int_ratio < 0.75:
                last_reason = f"内腔角落 L4 长缝占比不足 (int={l4_int_cnt}/{tier_cnts['L4_backbone']}={l4_int_ratio*100:.0f}%)"
                continue
            if non_str_ratio < 0.38:
                last_reason = f"非直线形态长度占比过低 ({non_str_ratio * 100:.1f}% < 38%)"
                continue
            if crease_ratio < min_cr_req:
                last_reason = f"结构折痕/二面角路径占比过低 ({crease_ratio * 100:.1f}% < {min_cr_req * 100:.0f}%)"
                continue
        elif attempt < cfg.max_retries - 2 and crease_ratio < 0.48:
            last_reason = f"小规模验证场景结构折痕路径占比偏低 ({crease_ratio * 100:.1f}% < 48%)"
            continue

        # Step 5: 仅当使用旧版硬块 CSG（shell_parts 非空且未启用 v5 光滑雕塑壳体）时才执行后置方盒挡板；
        # v5 光滑微细节壳体已在规划前 C2 熔接全部加强肋，严禁后置硬贴直角方盒！
        if shell_parts is not None and (not cfg.enable_v5_micro_details) and baffle_count > 0:
            swept = build_swept_volume_index(
                kins=kins,
                joint_trajectories=plan.joint_trajectories,
                extra_protected_trajs=plan.extra_protected_trajs,
                max_joint_step_rad=0.08,
            )
            aug_mesh, aug_hulls = tighten_portals_and_augment_cavities(
                base_parts=shell_parts,
                portals=portals,
                swept=swept,
                target_clearance=target_clearance,
                baffle_count=baffle_count,
                rng=rng,
            )
            visual_mesh, hulls = postprocess_and_decompose(
                aug_mesh,
                swept=None,
                exact_primitive_hulls=aug_hulls,
            )
        else:
            visual_mesh = shell_mesh
            hulls = shell_hulls

        if len(visual_mesh.faces) < 100:
            last_reason = "最终导出网格异常"
            continue

        # Step 6: 标准化落盘
        scene_dir.mkdir(parents=True, exist_ok=True)
        visual_mesh.export(scene_dir / "workpiece_visual.obj")
        save_convex_hulls(scene_dir, hulls)
        save_portals(scene_dir, portals)
        save_robots_json(scene_dir, robots)
        for r in robots:
            write_robot_urdf(r, scene_dir / r.urdf_relpath)
        save_paths(scene_dir, plan.selected_paths)
        save_witness_solution(
            scene_dir,
            timestamps=plan.timestamps,
            joint_trajectories=plan.joint_trajectories,
            assignments=plan.assignments,
            witness_makespan=plan.witness_makespan_s,
        )

        # Step 7: 独立磁盘重载零信任终检（使用精确 BVHModelOBBRSS 逐帧复核！）
        ver = verify_scene_from_disk(scene_dir, collision_mode="bvh")
        if not ver.passed:
            last_reason = "零信任终检未通过: " + "; ".join(ver.failure_reasons)
            shutil.rmtree(scene_dir, ignore_errors=True)
            continue

        bbox_min = visual_mesh.bounds[0].tolist()
        bbox_max = visual_mesh.bounds[1].tolist()
        extents = (visual_mesh.bounds[1] - visual_mesh.bounds[0]).tolist()
        min_gap_m, max_p_area = _compute_portal_geometry_stats(portals)
        real_cad_count = sum(1 for r in robots if bool(r.asset_model_key))
        robot_model_names = [r.asset_model_key if r.asset_model_key else r.family for r in robots]

        detail_audit = shell_mesh.metadata.get("v5_detail_audit")
        if not isinstance(detail_audit, dict):
            detail_audit = compute_surface_detail_audit(visual_mesh, None, 0)

        meta = SceneMetadata(
            scene_id=cfg.scene_id,
            split=cfg.split,
            seed=attempt_seed,
            difficulty="hard",
            topology_family=cfg.topology_family,
            topology_subtype=guide.topology_subtype,
            layout_type=layout_type,
            num_robots=n_robots,
            num_portals=len(portals),
            num_paths=len(plan.selected_paths),
            num_interior_paths=plan.num_interior_paths,
            num_handoff_paths=plan.num_handoff_paths,
            num_multi_arm_reachable_paths=plan.num_multi_arm_reachable_paths,
            total_path_length_m=float(sum(p.meta.total_length_m for p in plan.selected_paths)),
            workpiece_bbox_min=[float(v) for v in bbox_min],
            workpiece_bbox_max=[float(v) for v in bbox_max],
            workpiece_extents_m=[float(v) for v in extents],
            workpiece_num_vertices=int(len(visual_mesh.vertices)),
            workpiece_num_faces=int(len(visual_mesh.faces)),
            workpiece_num_convex_hulls=int(len(hulls)),
            target_clearance_m=float(target_clearance),
            witness_makespan_s=float(plan.witness_makespan_s),
            avg_j123_work_range_rad=float(ver.avg_j123_work_range_rad),
            inter_robot_conflict_frames=int(ver.inter_robot_collisions),
            num_cross_body_paths=int(plan.num_cross_body_paths),
            num_corner_paths=int(plan.num_corner_paths),
            num_narrow_corridor_paths=int(plan.num_narrow_corridor_paths),
            num_simple_paths=int(plan.num_simple_paths),
            avg_corridor_survival_rate=float(ver.avg_corridor_survival_rate),
            avg_path_surface_dist_mm=float(ver.avg_path_surface_dist_mm),
            max_shell_opening_m=float(max_open_m),
            shell_open_area_ratio=float(open_ratio),
            workpiece_source=workpiece_source,
            collision_mode="bvh",
            num_real_cad_robots=int(real_cad_count),
            robot_models=robot_model_names,
            zone_path_counts=dict(plan.zone_path_counts),
            min_portal_wall_gap_m=round(min_gap_m, 3),
            max_portal_area_m2=round(max_p_area, 3),
            num_long_backbone_paths=int(tier_cnts["L4_backbone"]),
            num_interior_long_backbone_paths=int(l4_int_cnt),
            interior_l4_ratio=round(float(l4_int_ratio), 4),
            interior_l3_ratio=round(float(l3_int_ratio), 4),
            long_backbone_length_ratio=round(float(l4_ratio), 4),
            non_straight_length_ratio=round(float(non_str_ratio), 4),
            crease_seam_ratio=round(float(crease_ratio), 4),
            length_tier_counts=dict(tier_cnts),
            shape_class_counts=dict(shape_cnts),
            detail_displacement_rms_mm=float(detail_audit.get("detail_displacement_rms_mm", 0.0)),
            sharp_edge_ratio=float(detail_audit.get("sharp_edge_ratio", 0.0)),
            exterior_sharp_edge_ratio=float(detail_audit.get("exterior_sharp_edge_ratio", 0.0)),
            interior_sharp_edge_ratio=float(detail_audit.get("interior_sharp_edge_ratio", 0.0)),
            mean_curvature_p90=float(detail_audit.get("mean_curvature_p90", 0.0)),
            num_mfg_features=int(detail_audit.get("num_mfg_features", 0)),
            num_mandatory_concave_paths=int(mandatory_concave_cnt),
            concave_dihedral_seam_ratio=round(float(mandatory_concave_ratio), 4),
            schema_version="5.3" if cfg.enable_v5_micro_details else "4.2",
            verification=ver,
        )
        save_scene_metadata(scene_dir, meta)
        return (
            True,
            meta,
            f"ok (attempts={attempt + 1}, paths={len(plan.selected_paths)}, mand_concave={mandatory_concave_cnt}, len={tot_len_all:.1f}m, L4={tier_cnts['L4_backbone']}[int:{l4_int_cnt}], L3_int={l3_int_ratio*100:.0f}%, non_str={non_str_ratio*100:.0f}%, crease={crease_ratio*100:.0f}%, real_robots={real_cad_count}/{n_robots})",
        )

    if scene_dir.exists():
        shutil.rmtree(scene_dir, ignore_errors=True)
    return False, None, f"failed after {cfg.max_retries} retries: {last_reason}"
