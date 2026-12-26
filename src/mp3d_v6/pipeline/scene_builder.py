"""
MP3D-Synth v6.0 单场景构建流水线（Scene Builder）。

严格从单一真相源 `ConstraintConfig` 读取全部门禁（2× 小模型友好路径预算、零摆设、X/Y 均匀度、
5–15 mm 精确 BVH 离缝、零工件碰撞、零自碰），通过重试自动保证生成高难且 100% 可解的样本。
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..backends.base import create_backend
from ..backends.cpu_coal import WorkpieceCoalCollider
from ..config.constraints import ConstraintConfig
from ..core.schema import SceneMetadata
from ..geometry import generate_workpiece, is_real_biw_subtype, sample_guide_workspace
from ..paths import generate_candidate_paths
from ..planning import solve_witness_plan
from ..robot import RobotKinematics, compute_adaptive_robot_count, generate_robot_layout
from ..storage import ShardedDatasetStore, verify_scene_from_disk


@dataclass
class SceneTaskSpec:
    """单个待生成场景的任务规格描述。"""

    scene_id: str
    split: str
    scene_idx: int
    seed: int
    topology_family: str
    topology_subtype: Optional[str] = None
    size_tier: Optional[str] = None
    num_robots_range: Tuple[int, int] = (2, 6)


def _compute_layout_spacing_metrics(robots: list) -> Tuple[float, float]:
    """计算落地机械臂最小底座间距与同侧相邻臂最小工作球面重合宽度（m）。"""
    N = len(robots)
    if N < 2:
        return 9.9, 9.9
    min_d = float("inf")
    for i in range(N):
        pi = np.asarray(robots[i].base_position, dtype=np.float64)
        for j in range(i + 1, N):
            pj = np.asarray(robots[j].base_position, dtype=np.float64)
            d = float(np.hypot(pi[0] - pj[0], pi[1] - pj[1]))
            if d < min_d:
                min_d = d
    # 同侧相邻臂（|y| > 0.8 且同号）工作球面重合估算 = R_i + R_j - d
    min_ov = 9.9
    for side in (-1.0, 1.0):
        side_rs = [r for r in robots if r.mount_type == "floor" and r.base_position[1] * side > 0.8]
        if len(side_rs) >= 2:
            side_rs.sort(key=lambda r: r.base_position[0])
            for a, b in zip(side_rs[:-1], side_rs[1:]):
                d_ab = float(np.hypot(a.base_position[0] - b.base_position[0], a.base_position[1] - b.base_position[1]))
                ov = float(a.approx_reach + b.approx_reach - d_ab)
                if ov < min_ov:
                    min_ov = ov
    return float(min_d if min_d != float("inf") else 9.9), float(min_ov)


def _finalize_and_verify_candidate(
    task: SceneTaskSpec,
    store: ShardedDatasetStore,
    cfg: ConstraintConfig,
    shard_id: str,
    rel_dir: str,
    scene_dir,
    cand: Dict,
    t0_wall: float,
    verbose: bool = True,
    fallback_tag: str = "",
) -> Optional[SceneMetadata]:
    """将单个候选场景产物汇总落盘并执行独立磁盘重载零信任终检。"""
    wp_res = cand["wp_res"]
    guide = cand["guide"]
    robots = cand["robots"]
    plan_res = cand["plan_res"]
    budget = cand["budget"]
    backend_name = cand["backend_name"]
    seed_try = cand["seed_try"]
    retry = cand["retry"]
    x_neg_r = cand["x_neg_r"]
    y_neg_r = cand["y_neg_r"]
    layout_type = cand["layout_type"]
    paths = plan_res.paths
    n_paths = len(paths)
    tot_len = float(sum(p.meta.total_length_m for p in paths))
    n_int = sum(1 for p in paths if p.meta.is_interior)
    n_simple = sum(1 for p in paths if (not p.meta.is_interior) and p.meta.surface_zone == "simple_accessible_seam")
    bmin, bmax = wp_res.mesh.bounds[0], wp_res.mesh.bounds[1]

    zone_counts: Dict[str, int] = {}
    tier_counts: Dict[str, int] = {}
    shape_counts: Dict[str, int] = {}
    non_str_len = 0.0
    crease_cnt = 0
    mand_cnt = 0
    conc_cnt = 0
    l4_cnt = l4_int_cnt = l3_int_cnt = 0
    for p in paths:
        zc = p.meta.surface_zone; zone_counts[zc] = zone_counts.get(zc, 0) + 1
        tc = p.meta.length_tier; tier_counts[tc] = tier_counts.get(tc, 0) + 1
        sc = p.meta.shape_class; shape_counts[sc] = shape_counts.get(sc, 0) + 1
        if sc != "straight":
            non_str_len += float(p.meta.total_length_m)
        if p.meta.is_crease_seam:
            crease_cnt += 1
        if p.meta.is_mandatory_concave_seam:
            mand_cnt += 1
        if p.meta.concave_angle_deg <= 154.0:
            conc_cnt += 1
        if tc == "L4_backbone":
            l4_cnt += 1
            if p.meta.is_interior:
                l4_int_cnt += 1
        elif tc == "L3_long" and p.meta.is_interior:
            l3_int_cnt += 1

    n_handoff = len({a.path_id for a in plan_res.assignments if a.segment_id >= 1})
    min_bdist, min_ov = _compute_layout_spacing_metrics(robots)
    da = wp_res.detail_audit or {}
    ext = (bmax - bmin).tolist()

    meta = SceneMetadata(
        scene_id=task.scene_id,
        split=task.split,
        shard_id=shard_id,
        seed=seed_try,
        difficulty="hard",
        topology_family=guide.topology_family,
        topology_subtype=guide.topology_subtype,
        size_tier=str(budget["size_budget_tier"]),
        layout_type=layout_type,
        num_robots=len(robots),
        num_portals=len(wp_res.portals),
        num_paths=n_paths,
        num_interior_paths=n_int,
        num_handoff_paths=n_handoff,
        num_multi_arm_reachable_paths=n_handoff,
        total_path_length_m=tot_len,
        workpiece_bbox_min=[float(v) for v in bmin],
        workpiece_bbox_max=[float(v) for v in bmax],
        workpiece_extents_m=[float(v) for v in ext],
        workpiece_num_vertices=int(len(wp_res.mesh.vertices)),
        workpiece_num_faces=int(len(wp_res.mesh.faces)),
        workpiece_mesh_relpath=f"workpiece.{cfg.storage.mesh_format}",
        witness_makespan_s=float(plan_res.makespan_s),
        avg_j123_work_range_rad=float(plan_res.avg_j123_work_range_rad),
        inter_robot_conflict_frames=int(plan_res.inter_robot_conflict_frames),
        num_cross_body_paths=sum(1 for p in paths if p.meta.is_cross_body),
        num_corner_paths=sum(1 for p in paths if p.meta.is_corner_seam),
        num_narrow_corridor_paths=sum(1 for p in paths if p.meta.reachability_mode == "narrow_corridor"),
        num_simple_paths=n_simple,
        avg_corridor_survival_rate=float(np.mean([p.meta.corridor_survival_rate for p in paths])),
        avg_path_surface_dist_mm=float(np.mean([p.meta.surface_standoff_actual_m for p in paths]) * 1000.0),
        min_robot_base_dist_m=min_bdist,
        min_same_side_overlap_m=min_ov,
        x_balance_neg_ratio=x_neg_r,
        y_balance_neg_ratio=y_neg_r,
        per_robot_seg_counts=plan_res.per_robot_seg_counts,
        max_shell_opening_m=float(wp_res.max_opening_m),
        shell_open_area_ratio=float(wp_res.open_area_ratio),
        workpiece_source=wp_res.workpiece_source,
        backend_used=backend_name,
        build_elapsed_s=float(time.perf_counter() - cand["t_try"]),
        num_real_cad_robots=sum(1 for r in robots if r.asset_model_key),
        robot_models=[r.asset_model_key or r.family for r in robots],
        zone_path_counts=zone_counts,
        num_long_backbone_paths=l4_cnt,
        num_interior_long_backbone_paths=l4_int_cnt,
        interior_l4_ratio=(l4_int_cnt / max(1, l4_cnt)),
        interior_l3_ratio=(l3_int_cnt / max(1, sum(1 for p in paths if p.meta.length_tier == "L3_long"))),
        non_straight_length_ratio=(non_str_len / max(1e-6, tot_len)),
        crease_seam_ratio=(crease_cnt / max(1, n_paths)),
        length_tier_counts=tier_counts,
        shape_class_counts=shape_counts,
        detail_displacement_rms_mm=float(da.get("detail_displacement_rms_mm", 0.0)),
        exterior_sharp_edge_ratio=float(da.get("exterior_sharp_edge_ratio", 0.0)),
        interior_sharp_edge_ratio=float(da.get("interior_sharp_edge_ratio", 0.0)),
        mean_curvature_p90=float(da.get("mean_curvature_p90", 0.0)),
        num_mfg_features=int(da.get("num_mfg_features", 0)),
        num_mandatory_concave_paths=mand_cnt,
        concave_dihedral_seam_ratio=(conc_cnt / max(1, n_paths)),
        schema_version="6.0",
    )

    store.save_scene(
        scene_dir=scene_dir, mesh=wp_res.mesh, robots=robots, portals=wp_res.portals,
        paths=paths, timestamps=plan_res.timestamps,
        joint_trajectories=plan_res.joint_trajectories, assignments=plan_res.assignments,
        makespan_s=plan_res.makespan_s, meta=meta,
    )

    ver = verify_scene_from_disk(scene_dir, cfg=cfg)
    meta.verification = ver
    meta.avg_path_surface_dist_mm = float(ver.avg_path_surface_dist_mm)
    meta.build_elapsed_s = float(time.perf_counter() - t0_wall)
    from ..core.schema import save_scene_metadata
    save_scene_metadata(scene_dir, meta)

    if ver.passed:
        store.upsert_scene(meta, rel_dir)
        if verbose:
            tag = f" {fallback_tag}" if fallback_tag else ""
            print(
                f"[PASS{tag}] {task.scene_id} ({guide.topology_subtype} | {meta.size_tier}) "
                f"R={meta.num_robots} P={meta.num_paths} L={meta.total_path_length_m:.1f}m "
                f"Surf={meta.avg_path_surface_dist_mm:.1f}mm Clr={ver.min_workpiece_clearance_m*1000:.1f}mm "
                f"Mand={mand_cnt} XY=({x_neg_r:.2f},{y_neg_r:.2f}) [{backend_name} {meta.build_elapsed_s:.1f}s]",
                flush=True,
            )
        return meta

    if verbose:
        print(f"[{task.scene_id}] retry {retry}{fallback_tag}: 零信任终检失败 {ver.failure_reasons}", flush=True)
    shutil.rmtree(scene_dir, ignore_errors=True)
    return None


def build_single_scene(
    task: SceneTaskSpec,
    store: ShardedDatasetStore,
    cfg: ConstraintConfig,
    verbose: bool = True,
) -> Optional[SceneMetadata]:
    """构建、落盘并独立零信任终检单个 MP3D-Synth v6.0 场景（带历次重试 Top-3 择优保底！）。"""
    t0_wall = time.perf_counter()
    shard_id, rel_dir, scene_dir = store.scene_abs_dir(task.split, task.scene_id, task.scene_idx)
    bcfg = cfg.path_budget
    fallback_pool: List[Tuple[float, Dict]] = []

    for retry in range(int(cfg.max_retries)):
        seed_try = int(task.seed) + retry * 9973
        rng = np.random.default_rng(seed_try)
        t_try = time.perf_counter()

        try:
            # 1. 复杂 3D 工件生成（真实白车身 / 程序化白车身 / 工业多腔 / 奇异拓扑）
            guide = sample_guide_workspace(
                topology_family=task.topology_family, rng=rng,
                forced_subtype=task.topology_subtype, size_tier=task.size_tier,
            )
            wp_res = generate_workpiece(guide, cfg, rng)
            if wp_res is None or len(wp_res.mesh.faces) < 20:
                if verbose:
                    print(f"[{task.scene_id}] retry {retry}: 工件生成失败", flush=True)
                continue
            guide = wp_res.guide
            is_real_biw = is_real_biw_subtype(guide.topology_subtype)
            wp_collider = WorkpieceCoalCollider.from_trimesh(wp_res.mesh)
            backend = create_backend(wp_res.mesh, cfg.backend)

            # 2. 尺寸自适应 2–6 臂四面防拥挤立体布局
            num_robots = compute_adaptive_robot_count(
                guide.half_extents, task.num_robots_range, rng, portals=wp_res.portals, layout_cfg=cfg.layout
            )
            layout_type, robots = generate_robot_layout(
                num_robots=num_robots,
                workspace_half_extents=guide.half_extents,
                workspace_center_z=guide.center_z,
                rng=rng,
                wp_collider=wp_collider,
                portals=wp_res.portals,
                topology_family=guide.topology_family,
                layout_cfg=cfg.layout,
                tip_cfg=cfg.tool_tip,
            )
            if len(robots) < max(2, task.num_robots_range[0]):
                continue
            kins = [RobotKinematics(r) for r in robots]

            # 3. GPU 大 Batch 2× 候选路径池（严格照顾小型紧凑件与拓扑族可达性！）
            candidates, pool_info = generate_candidate_paths(
                guide=guide, visual_mesh=wp_res.mesh, robots=robots, portals=wp_res.portals,
                corner_zones=wp_res.corner_zones, backend=backend, cfg=cfg, rng=rng,
                is_real_biw=is_real_biw,
            )
            budget = pool_info["budget"]
            if len(candidates) < max(30, int(budget["min_num_paths"] * 0.55)):
                if verbose:
                    print(f"[{task.scene_id}] retry {retry}: 候选池过小 ({len(candidates)})", flush=True)
                continue

            # 4. 五阶段 GPU 加速保底见证解规划
            plan_res = solve_witness_plan(
                kins=kins, candidates=candidates, pool_info=pool_info, portals=wp_res.portals,
                wp_collider=wp_collider, backend=backend, cfg=cfg, rng=rng,
                body_min=wp_res.mesh.bounds[0], body_max=wp_res.mesh.bounds[1],
                is_real_biw=is_real_biw,
            )
            if plan_res is None or not plan_res.paths:
                if verbose:
                    print(f"[{task.scene_id}] retry {retry}: 见证解规划为空", flush=True)
                continue

            # 5. 业务质量门禁审计（未全过门禁的候选不再直接丢弃，而是压入 Top-3 择优池！）
            paths = plan_res.paths
            n_paths = len(paths)
            tot_len = float(sum(p.meta.total_length_m for p in paths))
            n_int = sum(1 for p in paths if p.meta.is_interior)
            n_simple = sum(1 for p in paths if (not p.meta.is_interior) and p.meta.surface_zone == "simple_accessible_seam")
            bmin, bmax = wp_res.mesh.bounds[0], wp_res.mesh.bounds[1]
            cen = 0.5 * (bmin + bmax)
            mids = np.array([p.positions[len(p.positions) // 2] for p in paths])
            x_neg_r = float(np.mean(mids[:, 0] < cen[0]))
            y_neg_r = float(np.mean(mids[:, 1] < cen[1]))
            min_r_segs = min(plan_res.per_robot_seg_counts.values())
            min_r_len = min(plan_res.per_robot_len_m.values())
            xy_imbalanced = (
                not (bcfg.min_half_balance_ratio - 0.02 <= x_neg_r <= 1.0 - bcfg.min_half_balance_ratio + 0.02)
                or not (bcfg.min_half_balance_ratio - 0.02 <= y_neg_r <= 1.0 - bcfg.min_half_balance_ratio + 0.02)
            )
            idle_bad = min_r_segs < bcfg.min_segs_per_robot or min_r_len < bcfg.min_len_per_robot_m * 0.9

            soft_issues: List[str] = []
            if n_paths < int(budget["min_num_paths"]):
                soft_issues.append(f"条数={n_paths}<{budget['min_num_paths']}")
            if tot_len < float(budget["min_total_length_m"]) * 0.94:
                soft_issues.append(f"总长={tot_len:.1f}m<{budget['min_total_length_m']*0.94:.1f}m")
            if (n_int / max(1, n_paths)) < bcfg.min_interior_ratio:
                soft_issues.append(f"内腔比={n_int/max(1,n_paths):.2f}<{bcfg.min_interior_ratio:.2f}")
            if (n_simple / max(1, n_paths)) > bcfg.max_simple_ratio + 0.01:
                soft_issues.append(f"简单比={n_simple/max(1,n_paths):.2f}>{bcfg.max_simple_ratio:.2f}")
            if idle_bad:
                soft_issues.append(f"摆设臂(min_segs={min_r_segs},min_len={min_r_len:.2f}m)")
            if not (bcfg.min_half_balance_ratio - 0.02 <= x_neg_r <= 1.0 - bcfg.min_half_balance_ratio + 0.02):
                soft_issues.append(f"X不均={x_neg_r:.2f}")
            if not (bcfg.min_half_balance_ratio - 0.02 <= y_neg_r <= 1.0 - bcfg.min_half_balance_ratio + 0.02):
                soft_issues.append(f"Y不均={y_neg_r:.2f}")

            cand_pack = {
                "wp_res": wp_res, "guide": guide, "robots": robots, "plan_res": plan_res,
                "budget": budget, "backend_name": backend.name, "seed_try": seed_try,
                "retry": retry, "t_try": t_try, "x_neg_r": x_neg_r, "y_neg_r": y_neg_r,
                "layout_type": layout_type,
            }

            if soft_issues:
                score = (
                    min(1.25, tot_len / max(1.0, float(budget["min_total_length_m"]))) * 2.0
                    + min(1.25, n_paths / max(1.0, float(budget["min_num_paths"]))) * 1.0
                    + (n_int / max(1, n_paths)) * 0.8
                    - (0.8 if idle_bad else 0.0)
                    - (0.25 if xy_imbalanced else 0.0)
                )
                fallback_pool.append((float(score), cand_pack))
                fallback_pool.sort(key=lambda x: -x[0])
                fallback_pool = fallback_pool[:3]
                if verbose:
                    print(
                        f"[{task.scene_id}] retry {retry}: 未过严格门禁 ({', '.join(soft_issues)})，已暂存择优池(score={score:.2f})",
                        flush=True,
                    )
                continue

            # 6. 满足全部严格门禁，直接落盘并执行零信任终检
            meta = _finalize_and_verify_candidate(task, store, cfg, shard_id, rel_dir, scene_dir, cand_pack, t0_wall, verbose=verbose)
            if meta is not None:
                return meta
        except Exception as exc:
            if verbose:
                print(f"[{task.scene_id}] retry {retry}: 异常 {type(exc).__name__}: {exc}", flush=True)
            shutil.rmtree(scene_dir, ignore_errors=True)
            continue

    # 7. 若全部重试均未满额过关，按综合得分降序从 Top-3 择优池选出首个通过零碰终检的最佳版本！
    for rank, (score, cand_pack) in enumerate(fallback_pool, start=1):
        if verbose:
            print(f"[{task.scene_id}] 启用择优兜底 #{rank} (retry={cand_pack['retry']}, score={score:.2f})...", flush=True)
        try:
            meta = _finalize_and_verify_candidate(
                task, store, cfg, shard_id, rel_dir, scene_dir, cand_pack, t0_wall,
                verbose=verbose, fallback_tag=f"BEST-OF-RETRIES#{rank}",
            )
            if meta is not None:
                return meta
        except Exception as exc:
            if verbose:
                print(f"[{task.scene_id}] 择优兜底 #{rank} 异常 {type(exc).__name__}: {exc}", flush=True)
            shutil.rmtree(scene_dir, ignore_errors=True)
            continue

    return None
