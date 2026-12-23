"""
统一 Python 数据集加载器（MP3D-Synth v2 Unified Dataset Loader）。

供第二阶段多机械臂协同路径规划算法与 Blender 3D 渲染管线按 split / 索引 / 目录直接读取：
- 封闭多腔带孔工件视觉网格（trimesh.Trimesh）与零封洞精确凸分解碰撞体（WorkpieceCoalCollider）；
- 工件规整穿洞口语义列表（PortalSpec）；
- 全部 2~5 台异构固定底座 6R 实体机械臂参数（ManipulatorSpec）与 Pinocchio 运动学对象；
- 全部 6-DoF 目标加工路径（TargetPath）；
- 可选加载构造期保底见证解（含 Home->进洞->加工->退洞->Home 完整无工件碰轨迹）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import trimesh

from ..robot.kinematics import RobotKinematics
from ..schema import (
    ManipulatorSpec,
    PathSegmentAssignment,
    PortalSpec,
    SceneMetadata,
    TargetPath,
    load_convex_hulls,
    load_paths,
    load_portals,
    load_robots_json,
    load_scene_metadata,
    load_witness_solution,
)
from ..witness.collision import WorkpieceCoalCollider


@dataclass
class LoadedScene:
    """已加载到内存的完整单个场景对象（MP3D-Synth v2）。"""

    scene_dir: Path
    metadata: SceneMetadata
    visual_mesh: trimesh.Trimesh
    convex_hulls: List[Tuple[np.ndarray, np.ndarray]]
    robots: List[ManipulatorSpec]
    paths: List[TargetPath]
    portals: List[PortalSpec] = field(default_factory=list)
    witness_timestamps: Optional[np.ndarray] = None
    witness_joint_trajs: Optional[np.ndarray] = None
    witness_assignments: Optional[List[PathSegmentAssignment]] = None
    witness_makespan_s: Optional[float] = None

    def build_kinematics(self) -> List[RobotKinematics]:
        """从场景目录内的标准 URDF 构建所有机械臂的 Pinocchio 运动学实例。"""
        return [RobotKinematics(r, urdf_path=self.scene_dir / r.urdf_relpath) for r in self.robots]

    def build_workpiece_collider(self) -> WorkpieceCoalCollider:
        """构建高速 coal 精确碰撞检测器（v4 优先使用零封洞三角网格 BVHModelOBBRSS，兼容凸包模式）。"""
        if self.metadata.collision_mode == "bvh" or len(self.convex_hulls) == 0:
            return WorkpieceCoalCollider.from_trimesh(self.visual_mesh)
        return WorkpieceCoalCollider(self.convex_hulls)


def load_scene_from_dir(scene_dir: str | Path, include_witness: bool = False) -> LoadedScene:
    """直接从单个场景文件夹加载完整场景对象。"""
    sdir = Path(scene_dir)
    meta = load_scene_metadata(sdir)
    mesh = trimesh.load(sdir / "workpiece_visual.obj", force="mesh")
    hulls = load_convex_hulls(sdir) if (sdir / "workpiece_collision.npz").exists() else []
    robots = load_robots_json(sdir)
    paths = load_paths(sdir)
    portals = load_portals(sdir)

    w_ts = w_q = w_as = w_ms = None
    if include_witness:
        w_ts, w_q, w_as, w_ms = load_witness_solution(sdir)

    return LoadedScene(
        scene_dir=sdir,
        metadata=meta,
        visual_mesh=mesh,
        convex_hulls=hulls,
        robots=robots,
        paths=paths,
        portals=portals,
        witness_timestamps=w_ts,
        witness_joint_trajs=w_q,
        witness_assignments=w_as,
        witness_makespan_s=w_ms,
    )


class MP3DDataset:
    """MP3D-Synth 数据集统一读取接口。"""

    def __init__(self, dataset_dir: str | Path, split: str = "all") -> None:
        self.dataset_dir = Path(dataset_dir)
        self.split = split
        index_path = self.dataset_dir / "dataset_index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"未找到数据集索引文件: {index_path}")
        with open(index_path, "r", encoding="utf-8") as f:
            self.index = json.load(f)

        self.entries = [
            s for s in self.index["scenes"] if (split == "all" or s["split"] == split)
        ]

    def __len__(self) -> int:
        return len(self.entries)

    def get_scene_dir(self, idx: int) -> Path:
        e = self.entries[idx]
        return self.dataset_dir / e["split"] / e["scene_id"]

    def load_scene(self, idx: int, include_witness: bool = False) -> LoadedScene:
        return load_scene_from_dir(self.get_scene_dir(idx), include_witness=include_witness)

    def __getitem__(self, idx: int) -> LoadedScene:
        return self.load_scene(idx, include_witness=False)
