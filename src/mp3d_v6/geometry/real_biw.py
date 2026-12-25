"""
MP3D-Synth v6.0 真实汽车白车身（Real Production & Public BIW）资产加载器（Zero-Legacy）。

从 `assets/public_biw/catalog.json` 加载 4 款清洗降面后的真实白车身，
并恢复 Yaris 紧凑小车的真实尺寸比例（~3.6–3.9 m），自动同步缩放门窗孔洞与 `GuideWorkspace`。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import trimesh

from ..core.schema import PortalSpec
from .micro_details import compute_surface_detail_audit
from .registry import GuideWorkspace, WorkpieceBuildResult


def _default_biw_assets_dir() -> Path:
    proj_root = Path(__file__).resolve().parents[3]
    cand = proj_root / "assets" / "public_biw"
    if cand.exists():
        return cand
    return Path("/mnt/sdc/ubuntu/zbw/3D_path_planning/assets/public_biw")


@lru_cache(maxsize=4)
def load_real_biw_catalog(assets_dir: Optional[str] = None) -> Dict[str, Dict]:
    root = Path(assets_dir) if assets_dir else _default_biw_assets_dir()
    cat_path = root / "catalog.json"
    if not cat_path.exists():
        return {}
    try:
        raw = json.loads(cat_path.read_text(encoding="utf-8"))
        out: Dict[str, Dict] = {}
        for item in raw.get("biws", []):
            key = str(item["biw_key"])
            cp = dict(item)
            cp["_root"] = str(root)
            out[f"real_{key}"] = cp
            out[key] = cp
        return out
    except Exception:
        return {}


def is_real_biw_subtype(subtype: str) -> bool:
    return subtype.startswith("real_") or (subtype in load_real_biw_catalog())


def load_real_biw_workpiece(
    guide: GuideWorkspace,
    rng: np.random.Generator,
    allow_mild_scale: bool = True,
) -> Optional[WorkpieceBuildResult]:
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
    portals = [PortalSpec(**p) for p in json.loads(portals_path.read_text(encoding="utf-8"))]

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

    skid_cut = 0.44 * sz
    v_body = mesh.vertices[mesh.vertices[:, 2] >= skid_cut]
    if len(v_body) < 100:
        v_body = mesh.vertices
    bmin, bmax = v_body.min(axis=0), v_body.max(axis=0)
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
    audit = compute_surface_detail_audit(mesh, None, 0)
    max_open = max((max(p.width, p.height) for p in portals), default=0.58)
    return WorkpieceBuildResult(
        mesh=mesh,
        portals=portals,
        corner_zones=[],
        guide=updated_guide,
        workpiece_source=str(entry.get("source_tag", "public_biw")),
        max_opening_m=float(max_open),
        open_area_ratio=0.16,
        detail_audit=audit,
    )
