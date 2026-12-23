"""
谱系 A-Real（v4）：真实汽车白车身（Real Production & Public BIW）资产加载与自适应微调模块。

从服务器端 `assets/public_biw/catalog.json` 加载 4 款清洗降面后的真实白车身：
- `real_nio_hercules_suv`（本地 涂装工站 授权实测 SUV 白车身，严禁上传 GitHub）；
- `real_drivaer_fastback_coupe`（TUM DrivAer 溜背跑车中空白车身）；
- `real_ccsa_yaris_hatchback`（CCSA 2010 Toyota Yaris 紧凑型掀背车白车身）；
- `real_ccsa_camry_sedan`（CCSA 2012 Toyota Camry 中型三厢轿车白车身）。

支持轻度随机缩放扰动（0.96~1.04x）与自动修正 GuideWorkspace 包络及全部门窗/天窗/尾门 PortalSpec，
并与 BVHModelOBBRSS 零误差三角网格碰撞器无缝衔接。
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

from ..paths.guide_manifolds import GuideWorkspace
from ..schema import InteriorCornerZone, PortalSpec


def _default_biw_assets_dir() -> Path:
    env_dir = os.environ.get("MP3D_ASSETS_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        for cand in (p / "public_biw", p / "assets" / "public_biw", p):
            if (cand / "catalog.json").exists():
                return cand
    proj_root = Path(__file__).resolve().parents[3]
    for anc in (proj_root, *proj_root.parents):
        cand = anc / "assets" / "public_biw"
        if (cand / "catalog.json").exists():
            return cand
    return Path("/mnt/sdc/ubuntu/zbw/3D_path_planning/assets/public_biw")


@lru_cache(maxsize=4)
def load_real_biw_catalog(assets_dir: Optional[str] = None) -> Dict[str, Dict]:
    """缓存读取服务器端真实白车身资产目录（映射 subtype -> entry）。"""
    root = Path(assets_dir) if assets_dir else _default_biw_assets_dir()
    cat_path = root / "catalog.json"
    if not cat_path.exists():
        return {}
    try:
        raw = json.loads(cat_path.read_text(encoding="utf-8"))
        out: Dict[str, Dict] = {}
        for item in raw.get("biws", []):
            key = str(item["biw_key"])
            item_copy = dict(item)
            item_copy["_root"] = str(root)
            out[f"real_{key}"] = item_copy
            out[key] = item_copy
        return out
    except Exception:
        return {}


def is_real_biw_subtype(subtype: str) -> bool:
    """判断拓扑子类型是否为真实汽车白车身资产。"""
    return subtype.startswith("real_") or (subtype in load_real_biw_catalog())


def load_real_biw_shell(
    guide: GuideWorkspace,
    rng: np.random.Generator,
    allow_mild_scale: bool = True,
) -> Optional[Tuple[trimesh.Trimesh, List[PortalSpec], List[InteriorCornerZone], GuideWorkspace, str, Tuple[float, float]]]:
    """
    加载真实汽车白车身三角网格、标定门窗孔洞列表与更新后的实测 GuideWorkspace。

    返回：(visual_mesh, portals, corner_zones, updated_guide, source_tag, (max_open_m, open_ratio))
    """
    cat = load_real_biw_catalog()
    entry = cat.get(guide.topology_subtype)
    if entry is None:
        return None

    root = Path(entry["_root"])
    mesh_path = root / entry["mesh_relpath"]
    portals_path = root / entry["portals_relpath"]
    if not mesh_path.exists() or not portals_path.exists():
        return None

    mesh = trimesh.load(mesh_path, force="mesh")
    portals_raw = json.loads(portals_path.read_text(encoding="utf-8"))
    portals = [PortalSpec(**p) for p in portals_raw]

    # 轻度尺度微扰（96%~104%，仅缩放 XY 与车身高度，保持支腿底部紧贴地面 z=0）
    scale = float(rng.uniform(0.96, 1.04)) if allow_mild_scale else 1.0
    if abs(scale - 1.0) > 1e-4:
        mesh.apply_scale(scale)
        z_min = float(mesh.bounds[0][2])
        if abs(z_min) > 1e-4:
            mesh.apply_translation([0.0, 0.0, -z_min])
        for p in portals:
            p.center = [float(v * scale) for v in p.center]
            p.center[2] -= z_min
            p.width = float(p.width * scale)
            p.height = float(p.height * scale)
            p.cavity_depth = float(p.cavity_depth * scale)
            p.cavity_bbox_min = [float(v * scale) for v in p.cavity_bbox_min]
            p.cavity_bbox_min[2] -= z_min
            p.cavity_bbox_max = [float(v * scale) for v in p.cavity_bbox_max]
            p.cavity_bbox_max[2] -= z_min

    # 依据真实白车身主体包络（排除底部 0.44m 滑撬支腿）更新 GuideWorkspace
    skid_cut = 0.44 * scale
    v_body = mesh.vertices[mesh.vertices[:, 2] >= skid_cut]
    if len(v_body) < 100:
        v_body = mesh.vertices
    bmin = v_body.min(axis=0)
    bmax = v_body.max(axis=0)
    hx = float(0.5 * (bmax[0] - bmin[0]))
    hy = float(0.5 * (bmax[1] - bmin[1]))
    hz = float(0.5 * (bmax[2] - bmin[2]))
    cz = float(0.5 * (bmin[2] + bmax[2]))

    updated_guide = GuideWorkspace(
        topology_family=guide.topology_family,
        topology_subtype=guide.topology_subtype,
        half_extents=(hx, hy, hz),
        center_z=cz,
    )
    max_open = max((max(p.width, p.height) for p in portals), default=0.58)
    source_tag = str(entry.get("source_tag", "public_biw"))
    return mesh, portals, [], updated_guide, source_tag, (float(max_open), 0.16)
