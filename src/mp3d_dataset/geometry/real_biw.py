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
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

from ..paths.guide_manifolds import GuideWorkspace
from ..schema import InteriorCornerZone, PortalSpec


def _default_biw_assets_dir() -> Path:
    proj_root = Path(__file__).resolve().parents[3]
    cand = proj_root / "assets" / "public_biw"
    if cand.exists():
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

    # v5.3: 恢复真实小型车 Yaris 的现实比例（~3.85x1.72m，纠正旧资产被拉胖至 4.22x2.04m 的失真），
    # 并叠加轻度随机尺度微扰（96%~104%），同步缩放所有门窗孔洞与内腔包络！
    scale = float(rng.uniform(0.96, 1.04)) if allow_mild_scale else 1.0
    if "yaris" in guide.topology_subtype:
        sx, sy, sz = 0.91 * scale, 0.85 * scale, 0.98 * scale
    else:
        sx = sy = sz = scale
    s_vec = np.array([sx, sy, sz], dtype=np.float64)

    if float(np.max(np.abs(s_vec - 1.0))) > 1e-4:
        mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) * s_vec[None, :]
        z_min = float(mesh.bounds[0][2])
        if abs(z_min) > 1e-4:
            mesh.apply_translation([0.0, 0.0, -z_min])
        for p in portals:
            p.center = [float(p.center[k] * s_vec[k]) for k in range(3)]
            p.center[2] -= z_min
            tu = np.abs(np.asarray(p.tangent_u, dtype=np.float64))
            tv = np.abs(np.asarray(p.tangent_v, dtype=np.float64))
            tn = np.abs(np.asarray(p.entry_normal, dtype=np.float64))
            p.width = float(p.width * float(np.dot(tu, s_vec)))
            p.height = float(p.height * float(np.dot(tv, s_vec)))
            p.cavity_depth = float(p.cavity_depth * float(np.dot(tn, s_vec)))
            p.cavity_bbox_min = [float(p.cavity_bbox_min[k] * s_vec[k]) for k in range(3)]
            p.cavity_bbox_min[2] -= z_min
            p.cavity_bbox_max = [float(p.cavity_bbox_max[k] * s_vec[k]) for k in range(3)]
            p.cavity_bbox_max[2] -= z_min

    # 依据真实白车身主体包络（排除底部 0.44m 滑撬支腿）更新 GuideWorkspace
    skid_cut = 0.44 * sz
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
        size_tier=("small" if 2.0 * hx < 4.10 else ("large" if 2.0 * hx >= 4.90 else "medium")),
    )
    max_open = max((max(p.width, p.height) for p in portals), default=0.58)
    source_tag = str(entry.get("source_tag", "public_biw"))
    return mesh, portals, [], updated_guide, source_tag, (float(max_open), 0.16)
