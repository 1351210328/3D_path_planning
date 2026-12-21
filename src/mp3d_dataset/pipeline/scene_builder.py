"""
单场景完整生成编排器（Single Scene End-to-End Builder）。

严格执行“先解后建 + 去烙印构造 + 磁盘重载零信任终检”完整闭环：
1. 采样虚拟引导轮廓与多形态异构固定底座 6R 机械臂布局；
2. 生成 6-DoF 表面离缝/自由空间/跨臂展长路径池；
3. 自由空间多机协同见证解求解（双向 + 换臂分段 + 多分支保护）；
4. 拼接完整扫掠禁入包络；
5. 按指定拓扑家族生成去烙印 3D 工件并执行 CoACD 凸分解与防侵入保护；
6. 标准化落盘并立即运行零信任独立终检，任一指标不达标则自动清理重试。
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

from ..geometry.automotive import generate_automotive_workpiece
from ..geometry.exotic_sdf import generate_exotic_workpiece
from ..geometry.industrial_csg import generate_industrial_csg_workpiece
from ..geometry.mesh_postprocess import postprocess_and_decompose
from ..paths.guide_manifolds import sample_guide_workspace
from ..paths.path_generator import generate_candidate_paths
from ..robot.kinematics import RobotKinematics
from ..robot.layout import generate_robot_layout
from ..robot.urdf_builder import write_robot_urdf
from ..schema import (
    SceneMetadata,
    save_convex_hulls,
    save_paths,
    save_robots_json,
    save_scene_metadata,
    save_witness_solution,
)
from ..witness.planner import solve_free_space_witness
from ..witness.swept_volume import build_swept_volume_index
from .verifier import verify_scene_from_disk


@dataclass
class SceneBuildConfig:
    """单个场景生成任务配置。"""

    scene_id: str
    split: str
    seed: int
    difficulty: str  # "easy" | "medium" | "hard"
    topology_family: str  # "automotive_biw" | "industrial_csg" | "exotic_topology"
    num_robots_range: Tuple[int, int]
    num_paths_range: Tuple[int, int]
    handoff_ratio_range: Tuple[float, float]
    free_space_ratio_range: Tuple[float, float]
    multi_mode_ratio: float
    clearance_range: Tuple[float, float]
    baffle_count_range: Tuple[int, int]
    topology_subtype: str | None = None  # 可选：显式指定均衡子类型
    path_step_m: float = 0.025
    traj_dt_s: float = 0.02
    coacd_threshold: float = 0.06
    coacd_max_hulls: int = 48
    sdf_grid_resolution: int = 72
    max_retries: int = 12


def build_single_scene(
    cfg: SceneBuildConfig,
    output_dir: Path,
) -> Tuple[bool, SceneMetadata | None, str]:
    """
    生成、落盘并独立终检单个场景样本。

    返回：(success, metadata_or_none, status_message)
    """
    scene_dir = Path(output_dir) / cfg.split / cfg.scene_id
    last_reason = "unknown"

    for attempt in range(cfg.max_retries):
        attempt_seed = int(cfg.seed * 1009 + attempt * 7919) & 0x7FFFFFFF
        rng = np.random.default_rng(attempt_seed)

        # 清理上次重试残留目录
        if scene_dir.exists():
            shutil.rmtree(scene_dir, ignore_errors=True)

        # Step 1: 虚拟引导轮廓 + 异构 6R 机械臂与布局
        guide = sample_guide_workspace(
            cfg.topology_family, cfg.difficulty, rng, forced_subtype=cfg.topology_subtype
        )
        n_robots = int(rng.integers(cfg.num_robots_range[0], cfg.num_robots_range[1] + 1))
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
        )
        kins = [RobotKinematics(r) for r in robots]

        # Step 2: 候选 6-DoF 目标路径生成
        cand_paths = generate_candidate_paths(
            target_num_paths=n_paths,
            guide=guide,
            robots=robots,
            handoff_ratio=handoff_ratio,
            free_space_ratio=free_ratio,
            multi_mode_ratio=cfg.multi_mode_ratio,
            step_m=cfg.path_step_m,
            rng=rng,
            oversample_factor=1.35,
        )
        if len(cand_paths) < max(4, n_paths // 2):
            last_reason = "候选路径池数量不足"
            continue

        # Step 3: 自由空间多机协同见证解求解
        plan = solve_free_space_witness(
            kins=kins,
            candidate_paths=cand_paths,
            target_num_paths=n_paths,
            dt=cfg.traj_dt_s,
            rng=rng,
            inter_robot_margin=0.025,
        )
        if plan is None:
            last_reason = "自由空间见证解无法覆盖足够数量路径"
            continue

        # 非退化质量门控：至少存在多臂可达/协作路径（N>=2 时）
        if n_robots >= 2 and plan.num_multi_arm_reachable_paths < max(2, len(plan.selected_paths) // 5):
            last_reason = "多臂工作空间重叠路径过少（退化样本）"
            continue
        # 中高难度至少包含 1 条实际换臂分段协同路径
        if cfg.difficulty in ("medium", "hard") and plan.num_handoff_paths < 1:
            last_reason = "中高难度样本未成功构造换臂分段协同路径"
            continue

        # Step 4: 全局完整扫掠体积拼接
        swept = build_swept_volume_index(
            kins=kins,
            joint_trajectories=plan.joint_trajectories,
            extra_protected_trajs=plan.extra_protected_trajs,
            max_joint_step_rad=0.045,
        )

        # Step 5: 在补集空间内进行去烙印 3D 复杂工件生成
        exact_hulls = None
        if cfg.topology_family == "automotive_biw":
            raw_mesh, exact_hulls = generate_automotive_workpiece(
                guide, swept, target_clearance + 0.004, baffle_count, rng
            )
        elif cfg.topology_family == "industrial_csg":
            raw_mesh, exact_hulls = generate_industrial_csg_workpiece(
                guide, swept, target_clearance + 0.004, baffle_count, rng
            )
        else:
            raw_mesh = generate_exotic_workpiece(
                guide, swept, target_clearance + 0.014, cfg.sdf_grid_resolution, rng
            )

        if len(raw_mesh.faces) < 40:
            last_reason = f"生成的 3D 工件网格过于稀疏 ({len(raw_mesh.faces)} 面)"
            continue

        visual_mesh, hulls = postprocess_and_decompose(
            raw_mesh,
            swept=swept,
            coacd_threshold=cfg.coacd_threshold,
            max_convex_hull=cfg.coacd_max_hulls,
            min_safe_clearance_m=max(0.005, target_clearance * 0.30),
            exact_primitive_hulls=exact_hulls,
        )
        # 工件结构丰满度硬门控（绝不放行被扫空退化的残片工件！）
        min_hulls_req = 12 if cfg.topology_family in ("automotive_biw", "industrial_csg") else 7
        min_faces_req = 160 if cfg.topology_family in ("automotive_biw", "industrial_csg") else 800
        if len(hulls) < min_hulls_req or len(visual_mesh.faces) < min_faces_req:
            last_reason = f"工件丰满度不足 (hulls={len(hulls)}<{min_hulls_req}, faces={len(visual_mesh.faces)}<{min_faces_req})"
            continue
        extents = visual_mesh.bounds[1] - visual_mesh.bounds[0]
        guide_span = 2.0 * np.asarray(guide.half_extents, dtype=np.float64)
        if float(extents[2]) < float(guide_span[2]) * 0.55 or float(np.max(extents[:2])) < float(np.max(guide_span[:2])) * 0.55:
            last_reason = f"工件三维体量偏小/被削矮 (extents={extents.round(2).tolist()})"
            continue

        # Step 6: 标准化落盘
        scene_dir.mkdir(parents=True, exist_ok=True)
        visual_mesh.export(scene_dir / "workpiece_visual.obj")
        save_convex_hulls(scene_dir, hulls)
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

        # Step 7: 零信任独立磁盘重载终检
        ver = verify_scene_from_disk(scene_dir)
        if not ver.passed:
            last_reason = "零信任终检未通过: " + "; ".join(ver.failure_reasons)
            shutil.rmtree(scene_dir, ignore_errors=True)
            continue

        bbox_min = visual_mesh.bounds[0].tolist()
        bbox_max = visual_mesh.bounds[1].tolist()
        meta = SceneMetadata(
            scene_id=cfg.scene_id,
            split=cfg.split,
            seed=attempt_seed,
            difficulty=cfg.difficulty,
            topology_family=cfg.topology_family,
            topology_subtype=guide.topology_subtype,
            layout_type=layout_type,
            num_robots=n_robots,
            num_paths=len(plan.selected_paths),
            num_handoff_paths=plan.num_handoff_paths,
            num_multi_arm_reachable_paths=plan.num_multi_arm_reachable_paths,
            total_path_length_m=float(sum(p.meta.total_length_m for p in plan.selected_paths)),
            workpiece_bbox_min=[float(v) for v in bbox_min],
            workpiece_bbox_max=[float(v) for v in bbox_max],
            workpiece_num_vertices=int(len(visual_mesh.vertices)),
            workpiece_num_faces=int(len(visual_mesh.faces)),
            workpiece_num_convex_hulls=int(len(hulls)),
            target_clearance_m=float(target_clearance),
            witness_makespan_s=float(plan.witness_makespan_s),
            verification=ver,
        )
        save_scene_metadata(scene_dir, meta)
        return True, meta, f"ok (attempts={attempt + 1})"

    if scene_dir.exists():
        shutil.rmtree(scene_dir, ignore_errors=True)
    return False, None, f"failed after {cfg.max_retries} retries: {last_reason}"
