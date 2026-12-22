"""
v2 单场景完整生成编排器（Full-Scale Closed-Shell Portal Scene Builder）。

严格执行 v2 七步闭环：
1. 生成 2.6~3.8m 封闭厚壁多腔带紧致孔洞主壳体 W_shell 与显式孔洞列表 portals；
2. 围绕主壳体布置 2~5 台粗壮实体异构 6R 机械臂（保证底座与 Home 与主壳体严格无碰、底座间无静态重叠）；
3. 沿深腔内壁、门窗孔缘与跨洞长轨生成高难 6-DoF 目标路径池；
4. 在真实主壳体避障约束下，采用 Weighted Min-J123 IK 与 Bi-RRT + Reverse-Retract 两阶段进出洞求解完整轨迹；
5. 拼接全局完整穿洞扫掠包络 V_swept，在补集空域增广孔洞收口边框与内部加强筋/挡板（收紧净空至 25~60mm）；
6. 标准化落盘（含 portals.json）并执行零信任独立终检（严守臂-工件 0 碰撞，量化记录动态臂间干涉）。
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

from ..geometry.automotive import generate_automotive_shell
from ..geometry.exotic_sdf import generate_exotic_shell
from ..geometry.industrial_csg import generate_industrial_shell
from ..geometry.mesh_postprocess import postprocess_and_decompose
from ..geometry.portal_shells import tighten_portals_and_augment_cavities
from ..paths.guide_manifolds import sample_guide_workspace
from ..paths.path_generator import generate_candidate_paths
from ..robot.kinematics import RobotKinematics
from ..robot.layout import generate_robot_layout
from ..robot.urdf_builder import write_robot_urdf
from ..schema import (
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


@dataclass
class SceneBuildConfig:
    """单个 v2 全高难场景生成任务配置。"""

    scene_id: str
    split: str
    seed: int
    difficulty: str  # 统一为 "hard"
    topology_family: str  # "automotive_biw" | "industrial_csg" | "exotic_topology"
    num_robots_range: Tuple[int, int]  # 严格限定 [2, 5]
    num_paths_range: Tuple[int, int]
    handoff_ratio_range: Tuple[float, float]
    free_space_ratio_range: Tuple[float, float]
    multi_mode_ratio: float
    clearance_range: Tuple[float, float]
    baffle_count_range: Tuple[int, int]
    topology_subtype: str | None = None
    path_step_m: float = 0.028
    traj_dt_s: float = 0.025
    coacd_threshold: float = 0.065
    coacd_max_hulls: int = 72
    sdf_grid_resolution: int = 60
    max_interior_j123_span_rad: float = 0.72
    max_retries: int = 12


def build_single_scene(
    cfg: SceneBuildConfig,
    output_dir: Path,
) -> Tuple[bool, SceneMetadata | None, str]:
    """生成、落盘并零信任终检单个 v2 高难封闭多腔带窄洞场景。"""
    scene_dir = Path(output_dir) / cfg.split / cfg.scene_id
    last_reason = "unknown"

    for attempt in range(cfg.max_retries):
        attempt_seed = int(cfg.seed * 1009 + attempt * 7919) & 0x7FFFFFFF
        rng = np.random.default_rng(attempt_seed)

        if scene_dir.exists():
            shutil.rmtree(scene_dir, ignore_errors=True)

        # Step 1: 构造巨型封闭厚壁多腔带窄洞主壳体 W_shell 与显式孔洞列表
        guide = sample_guide_workspace(
            cfg.topology_family, cfg.difficulty, rng, forced_subtype=cfg.topology_subtype
        )
        shell_parts = None
        if cfg.topology_family == "automotive_biw":
            shell_parts, shell_mesh, shell_hulls, portals = generate_automotive_shell(guide, rng)
        elif cfg.topology_family == "industrial_csg":
            shell_parts, shell_mesh, shell_hulls, portals = generate_industrial_shell(guide, rng)
        else:
            shell_mesh, shell_hulls, portals = generate_exotic_shell(
                guide, rng, grid_res=cfg.sdf_grid_resolution, coacd_threshold=cfg.coacd_threshold, max_convex_hull=cfg.coacd_max_hulls
            )

        if len(shell_hulls) < 8 or len(portals) < 3:
            last_reason = f"主壳体或孔洞生成不充分 (hulls={len(shell_hulls)}, portals={len(portals)})"
            continue

        wp_collider = WorkpieceCoalCollider(shell_hulls)

        # Step 2: 布置 2~5 台粗壮实体异构 6R 机械臂（确保与主壳体 0 碰撞且底座间无静态重叠）
        n_robots = int(np.clip(rng.integers(cfg.num_robots_range[0], cfg.num_robots_range[1] + 1), 2, 5))
        n_paths = int(rng.integers(cfg.num_paths_range[0], cfg.num_paths_range[1] + 1))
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
        )
        kins = [RobotKinematics(r) for r in robots]

        # Step 3: 沿封闭腔室内部、门窗孔缘与跨洞长轨生成 6-DoF 候选路径池
        cand_paths = generate_candidate_paths(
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
        )
        if len(cand_paths) < max(6, n_paths // 2):
            last_reason = "深腔/孔缘候选路径池数量不足"
            continue

        # Step 4: 在真实主壳体避障下求解 Min-J123 穿洞加工 + 两阶段无碰进出洞完整见证轨迹
        plan = solve_free_space_witness(
            kins=kins,
            candidate_paths=cand_paths,
            target_num_paths=n_paths,
            dt=cfg.traj_dt_s,
            rng=rng,
            wp_collider=wp_collider,
            portals=portals,
            shell_clearance_m=max(0.014, target_clearance * 0.45),
            max_interior_j123_span_rad=cfg.max_interior_j123_span_rad,
        )
        if plan is None:
            last_reason = "主壳体穿洞见证解未能覆盖足额目标路径"
            continue

        # 硬质量门槛：确保场景包含真正的深腔钻洞路径（>= 25%）
        if plan.num_interior_paths < max(2, int(len(plan.selected_paths) * 0.25)):
            last_reason = f"洞内深腔路径占比偏低 ({plan.num_interior_paths}/{len(plan.selected_paths)})"
            continue

        # Step 5: 拼接完整穿洞轨迹扫掠体积 -> 补集增广孔洞收口边框与腔室内加强筋/隔板
        swept = build_swept_volume_index(
            kins=kins,
            joint_trajectories=plan.joint_trajectories,
            extra_protected_trajs=plan.extra_protected_trajs,
            max_joint_step_rad=0.055,
        )
        if shell_parts is not None:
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
                swept=None,  # 每一个基础与增广原语均已经严格通过主壳体与扫掠净空核验
                exact_primitive_hulls=aug_hulls,
            )
        else:
            visual_mesh, hulls = postprocess_and_decompose(
                shell_mesh,
                swept=None,  # 奇异主壳体本身即为规划时的真实碰撞体，完整保留零丢失
                exact_primitive_hulls=shell_hulls,
            )

        if len(hulls) < 8 or len(visual_mesh.faces) < 100:
            last_reason = "最终导出网格或凸包异常"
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

        # Step 7: 独立磁盘重载零信任终检（严守臂-工件 0 碰 & 全程 Home 连通 & 6-DoF 精度）
        ver = verify_scene_from_disk(scene_dir)
        if not ver.passed:
            last_reason = "零信任终检未通过: " + "; ".join(ver.failure_reasons)
            shutil.rmtree(scene_dir, ignore_errors=True)
            continue

        bbox_min = visual_mesh.bounds[0].tolist()
        bbox_max = visual_mesh.bounds[1].tolist()
        extents = (visual_mesh.bounds[1] - visual_mesh.bounds[0]).tolist()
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
            verification=ver,
        )
        save_scene_metadata(scene_dir, meta)
        return True, meta, f"ok (attempts={attempt + 1})"

    if scene_dir.exists():
        shutil.rmtree(scene_dir, ignore_errors=True)
    return False, None, f"failed after {cfg.max_retries} retries: {last_reason}"
