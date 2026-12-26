"""
MP3D-Synth v6.0 2× 高密度候选路径池生成器（精准照顾小型紧凑件，GPU 全批量 5–15 mm 吸附核验）。

路径预算严格从单一真相源 `PathBudgetConfig` 读取：
- 超小紧凑件（`L <= 3.15 m` 或面积 `<= 22 m²`）：**160–200 条 / 42–55 m**（绝不强逼 >200 条！）
- 紧凑小车与中型件（`3.15 < L < 4.0 m`）：**200–248 条 / 60–80 m**
- 全尺寸标准白车身（`4.0 <= L < 4.85 m`）：**212–276 条 / 78–99 m**
- 大型加长车/工业舱（`L >= 4.85 m`）：**236–304 条 / 91–115 m**
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

from ..backends.base import ComputeBackend
from ..config.constraints import ConstraintConfig, PathBudgetConfig
from ..core.schema import InteriorCornerZone, ManipulatorSpec, PortalSpec, TargetPath, TargetPathMeta
from ..geometry.registry import GuideWorkspace
from .crease_graph import (
    LENGTH_TIER_BOUNDS,
    LENGTH_TIERS,
    CreaseSeamGraph,
    classify_length_tier,
    classify_path_morphology,
    extract_mandatory_concave_seams,
)
from .panel_seams import extract_industrial_panel_seams, regularize_conformal_seam, trim_occluded_sections_batch
from .surface_snapper import (
    INTERIOR_ZONES,
    SURFACE_ZONES,
    SurfaceQueryHelper,
    SurfaceZoneBank,
    batch_snap_and_verify_seams,
    count_adjacent_walls,
    measure_exact_surface_distances,
    resample_and_orient_seam,
    sample_corner_zone_raw,
    sample_zone_surface_walk,
)

L4_ZONE_WEIGHTS: Dict[str, float] = {
    "interior_floor_corner": 0.34,
    "interior_side_wall": 0.24,
    "interior_front_rear": 0.22,
    "interior_ceiling": 0.16,
    "exterior_ceiling_crease": 0.04,
    "simple_accessible_seam": 0.00,
}

L3_ZONE_WEIGHTS: Dict[str, float] = {
    "interior_floor_corner": 0.30,
    "interior_side_wall": 0.26,
    "interior_front_rear": 0.22,
    "interior_ceiling": 0.18,
    "exterior_ceiling_crease": 0.04,
    "simple_accessible_seam": 0.00,
}

SHORT_ZONE_WEIGHTS: Dict[str, float] = {
    "interior_ceiling": 0.16,
    "interior_side_wall": 0.25,
    "interior_front_rear": 0.15,
    "interior_floor_corner": 0.18,
    "exterior_ceiling_crease": 0.14,
    "simple_accessible_seam": 0.12,
}


def compute_v6_path_budget(
    mesh: Optional[trimesh.Trimesh],
    body_min: np.ndarray,
    body_max: np.ndarray,
    budget_cfg: Optional[PathBudgetConfig] = None,
    rng: Optional[np.random.Generator] = None,
    topology_family: str = "automotive_biw",
    is_real_biw: bool = False,
) -> Dict:
    """
    依据工件真实长度、表面积与拓扑族物理可达性计算 v6.0 2× 目标与最低门禁预算：
    - 严格照顾小型紧凑件（compact 保持 160–200 / 42–55 m）；
    - 对强封闭 `exotic_topology` 施加 `(exotic_num_scale, exotic_len_scale)` 可达性系数；
    - 对自带密集冲压孔的 `real_biw` 保持条数 1.0×、总长乘 `real_biw_len_scale`。
    """
    bcfg = budget_cfg or PathBudgetConfig()
    g = rng or np.random.default_rng(42)
    ext = np.maximum(np.asarray(body_max, dtype=np.float64) - np.asarray(body_min, dtype=np.float64), 0.1)
    len_x = float(ext[0])
    bbox_area = 2.0 * float(ext[0] * ext[1] + ext[0] * ext[2] + ext[1] * ext[2])
    surf_area = float(mesh.area) if (mesh is not None and len(mesh.faces) > 0 and float(mesh.area) > 1.0) else bbox_area
    # 真实薄壁单面网格面积可能略小于闭合 bbox，取两者较大值评估物理体量档位
    eff_area = max(bbox_area, 0.85 * surf_area)

    if len_x <= 3.15 or eff_area <= 22.0:
        tier_name = "compact"
        n_lo, n_hi = bcfg.compact_num_range
        l_lo, l_hi = bcfg.compact_len_range_m
        l4_frac = float(g.uniform(0.055, 0.080))
        l3_frac = float(g.uniform(0.130, 0.160))
    elif len_x < 4.0:
        tier_name = "medium"
        n_lo, n_hi = bcfg.medium_num_range
        l_lo, l_hi = bcfg.medium_len_range_m
        l4_frac = float(g.uniform(0.095, 0.125))
        l3_frac = float(g.uniform(0.185, 0.220))
    elif len_x < 4.85:
        tier_name = "full_biw"
        n_lo, n_hi = bcfg.full_biw_num_range
        l_lo, l_hi = bcfg.full_biw_len_range_m
        l4_frac = float(g.uniform(0.120, 0.155))
        l3_frac = float(g.uniform(0.200, 0.240))
    else:
        tier_name = "large"
        n_lo, n_hi = bcfg.large_num_range
        l_lo, l_hi = bcfg.large_len_range_m
        l4_frac = float(g.uniform(0.130, 0.165))
        l3_frac = float(g.uniform(0.210, 0.250))

    # 按拓扑族物理可达性缩放预算（程序化白车身与工业多腔体恒保持 1.0×）
    num_scale, len_scale = 1.0, 1.0
    if topology_family in ("exotic_topology", "hybrid_topology"):
        num_scale = float(bcfg.exotic_num_scale)
        len_scale = float(bcfg.exotic_len_scale)
    elif is_real_biw:
        len_scale = float(bcfg.real_biw_len_scale)
    n_lo = max(40, int(round(n_lo * num_scale)))
    n_hi = max(n_lo + 4, int(round(n_hi * num_scale)))
    l_lo = round(float(l_lo) * len_scale, 2)
    l_hi = round(float(l_hi) * len_scale, 2)

    target_n = int(g.integers(n_lo, n_hi + 1)) if n_hi > n_lo else int(n_lo)
    target_len = float(g.uniform(l_lo, l_hi))
    l2_frac = float(g.uniform(0.285, 0.330))
    n_l4 = max(6, int(round(target_n * l4_frac)))
    n_l3 = max(16, int(round(target_n * l3_frac)))
    n_l2 = max(36, int(round(target_n * l2_frac)))
    n_l1 = max(40, target_n - n_l4 - n_l3 - n_l2)
    tier_quotas = {"L4_backbone": n_l4, "L3_long": n_l3, "L2_medium": n_l2, "L1_short": n_l1}

    return {
        "size_budget_tier": tier_name,
        "len_x_m": len_x,
        "eff_area_m2": eff_area,
        "num_range": (int(n_lo), int(n_hi)),
        "len_range_m": (float(l_lo), float(l_hi)),
        "min_num_paths": int(n_lo),
        "max_num_paths": int(n_hi),
        "target_num_paths": int(sum(tier_quotas.values())),
        "min_total_length_m": float(l_lo),
        "target_total_length_m": float(target_len),
        "tier_quotas": tier_quotas,
        "budget_family_scale": {"num": num_scale, "len": len_scale},
    }


def _best_portal_approach_dir(
    mid_p: np.ndarray,
    portals: List[PortalSpec],
    cav_center: np.ndarray,
    want_cross_body: bool,
) -> Optional[Tuple[np.ndarray, int]]:
    if not portals:
        return None
    v_mid = (mid_p - cav_center)[:2]
    nm = float(np.linalg.norm(v_mid))
    best_dir, best_pid, best_sc = None, -1, -1e9
    for p in portals:
        pc = np.asarray(p.center, dtype=np.float64)
        pn = np.asarray(p.entry_normal, dtype=np.float64)
        depth_in = float(np.dot(pc - mid_p, pn))
        if depth_in < 0.04:
            continue
        v_tp = pc - mid_p
        dist = float(np.linalg.norm(v_tp))
        if dist < 0.12 or dist > 3.10:
            continue
        v_p = (pc - cav_center)[:2]
        np_ = float(np.linalg.norm(v_p))
        opp = float(np.dot(v_mid / max(nm, 1e-5), v_p / max(np_, 1e-5))) if (nm > 0.10 and np_ > 0.20) else 0.0
        sc = ((-opp * 2.2) + min(depth_in, 1.6) * 0.7 - dist * 0.25) if want_cross_body else (-dist + (0.35 if depth_in > 0.30 else 0.0))
        if sc > best_sc:
            best_sc, best_dir, best_pid = sc, v_tp / dist, int(p.portal_id)
    return (best_dir, best_pid) if best_dir is not None else None


def _classify_corner_zone(zone: InteriorCornerZone, body_min: np.ndarray, body_max: np.ndarray) -> str:
    if not zone.is_interior:
        return "exterior_ceiling_crease"
    mid = 0.5 * (np.asarray(zone.p0) + np.asarray(zone.p1))
    z_frac = (mid[2] - body_min[2]) / max(0.3, body_max[2] - body_min[2])
    bis = np.asarray(zone.bisector_in, dtype=np.float64)
    if z_frac >= 0.68 and bis[2] < -0.25:
        return "interior_ceiling"
    if z_frac <= 0.38 and bis[2] > 0.25:
        return "interior_floor_corner"
    if abs(bis[0]) >= abs(bis[1]) * 1.1:
        return "interior_front_rear"
    return "interior_side_wall"


def generate_candidate_paths(
    guide: GuideWorkspace,
    visual_mesh: trimesh.Trimesh,
    robots: List[ManipulatorSpec],
    portals: List[PortalSpec],
    corner_zones: List[InteriorCornerZone],
    backend: Optional[ComputeBackend],
    cfg: ConstraintConfig,
    rng: np.random.Generator,
    is_real_biw: bool = False,
    oversample_factor: float = 3.2,
) -> Tuple[List[TargetPath], Dict]:
    """
    GPU 全批量生成 2× 高密度候选 6-DoF 目标加工路径池（单次大 Batch 完成全部吸附与精确距离审计！）。
    """
    scfg = cfg.standoff
    bcfg = cfg.path_budget
    body_min, body_max = guide.bbox_min, guide.bbox_max
    cav_center = 0.5 * (body_min + body_max)
    base_positions = np.array([r.base_position for r in robots], dtype=np.float64)
    budget = compute_v6_path_budget(
        visual_mesh, body_min, body_max, bcfg, rng,
        topology_family=guide.topology_family, is_real_biw=is_real_biw,
    )
    target_n = int(budget["target_num_paths"])
    tier_quotas = budget["tier_quotas"]

    surf_helper = SurfaceQueryHelper(visual_mesh, num_samples=26000, seed=int(rng.integers(0, 100000)))
    crease_graph = CreaseSeamGraph(
        mesh=visual_mesh, surf_helper=surf_helper, body_min=body_min, body_max=body_max,
        portals=portals, backend=backend, rng=rng, corner_zones=corner_zones,
    )
    zone_bank = SurfaceZoneBank(
        surf_helper=surf_helper, body_min=body_min, body_max=body_max,
        portals=portals, backend=backend, rng=rng, max_candidates_to_classify=6500,
    )

    corners_by_zone: Dict[str, List[InteriorCornerZone]] = {z: [] for z in SURFACE_ZONES}
    for cz in (corner_zones or []):
        corners_by_zone[_classify_corner_zone(cz, body_min, body_max)].append(cz)

    # 1. Phase-0 强制工业板件接缝提取（v6 2× 场景提高上限至 48 条！）
    raw_mand = extract_industrial_panel_seams(
        mesh=visual_mesh, portals=portals, corner_zones=corner_zones or [],
        body_min=body_min, body_max=body_max, surf_helper=surf_helper,
        backend=backend, rng=rng, is_real_biw=is_real_biw, max_seams=48, standoff_cfg=scfg,
    )
    if len(raw_mand) < 10:
        cg_mand = extract_mandatory_concave_seams(crease_graph, rng, max_seams=36)
        if cg_mand:
            reg_l = [regularize_conformal_seam(m[0], m[1], step_m=scfg.path_step_m) for m in cg_mand]
            sts = [float(rng.uniform(scfg.target_min_m, scfg.target_max_m)) for _ in cg_mand]
            sn_l = batch_snap_and_verify_seams([r[0] for r in reg_l], [r[1] for r in reg_l], sts, surf_helper, backend, scfg)
            tr_in, tr_meta = [], []
            for m, (_, rn), sr, st in zip(cg_mand, reg_l, sn_l, sts):
                if sr is not None:
                    sp, _ = sr
                    rn_i = rn if len(sp) == len(rn) else rn[np.linspace(0, len(rn) - 1, len(sp)).round().astype(int)]
                    tr_in.append((sp, rn_i)); tr_meta.append((m, st))
            if tr_in:
                tr_out = trim_occluded_sections_batch(tr_in, backend, portals, min_keep_len_m=0.16)
                for tm, (m, st) in zip(tr_out, tr_meta):
                    if tm is not None:
                        raw_mand.append(
                            {
                                "positions": tm[0], "offset_dirs": tm[1], "tool_z_dirs": -tm[1],
                                "surface_zone": m[3], "concave_angle_deg": float(m[4]),
                                "is_mandatory_concave_seam": True, "is_crease_seam": True, "surface_dist_m": st,
                            }
                        )

    # 2. 构造 ~650–920 条常规候选原料（L4 -> L3 -> L2 -> L1 排序）
    raw_cands: List[Dict] = []
    min_sep = float(np.clip(0.14 - 0.00028 * target_n, 0.042, 0.095))
    ex_pts_zone: Dict[str, List[np.ndarray]] = {z: [] for z in SURFACE_ZONES}
    is_biw = guide.topology_family == "automotive_biw"

    tier_ov = {
        "L4_backbone": max(6.5, oversample_factor * 2.05),
        "L3_long": max(4.2, oversample_factor * 1.38),
        "L2_medium": max(2.2, oversample_factor * 0.78),
        "L1_short": max(1.8, oversample_factor * 0.65),
    }

    plan_items: List[Tuple[str, str]] = []
    for tier in LENGTH_TIERS:
        q_t = max(2, int(tier_quotas.get(tier, 2)))
        n_ct = int(np.ceil(q_t * tier_ov[tier]))
        zw = dict(L4_ZONE_WEIGHTS if tier == "L4_backbone" else (L3_ZONE_WEIGHTS if tier == "L3_long" else SHORT_ZONE_WEIGHTS))
        if tier == "L4_backbone" and not is_biw:
            zw["exterior_ceiling_crease"] = 0.0
        elif tier == "L3_long" and not is_biw:
            zw["exterior_ceiling_crease"] = 0.02
        ws = sum(zw.values())
        tl = []
        for zn in SURFACE_ZONES:
            w = zw.get(zn, 0.0) / max(ws, 1e-8)
            if w > 0.0:
                tl.extend([(tier, zn)] * max(2, int(round(n_ct * w))))
        rng.shuffle(tl)
        plan_items.extend(tl)

    cursor = 0
    for tier, zname in plan_items:
        cursor += 1
        is_int = zname in INTERIOR_ZONES
        lo_l, hi_l = LENGTH_TIER_BOUNDS[tier]
        is_long = tier in ("L4_backbone", "L3_long")
        u_r = float(rng.random())
        if is_int:
            if tier == "L4_backbone" or (tier == "L3_long" and u_r < 0.55):
                ptype, want_cb = "interior_surface_handoff_seam", (zname == "interior_side_wall" and rng.random() < 0.35)
            elif u_r < 0.34:
                ptype, want_cb = "cross_body_corner_seam", True
            else:
                ptype, want_cb = "deep_corner_pocket_seam", (zname == "interior_side_wall" and rng.random() < 0.45)
        elif zname == "exterior_ceiling_crease":
            ptype, want_cb = "tight_crease_exterior_seam", False
        else:
            ptype, want_cb = "simple_accessible_seam", False

        ex_arr = np.vstack(ex_pts_zone[zname]) if ex_pts_zone[zname] else None
        has_cg = len(crease_graph.entries_by_zone.get(zname, ())) >= 4
        zc = corners_by_zone.get(zname, [])
        if is_real_biw:
            p_cg = 0.62 if tier == "L4_backbone" else (0.56 if tier == "L3_long" else 0.48)
        else:
            p_cg = 0.90 if tier == "L4_backbone" else (0.82 if tier == "L3_long" else 0.72)

        for _ in range(4):
            raw_pts = off_dirs = tool_z = None
            is_cr = False
            v_hint, pid = None, -1
            if has_cg and rng.random() < p_cg:
                cg_r = crease_graph.sample_crease_seam(zname, tier, rng, ex_arr, min_sep * (1.1 if is_long else 0.75))
                if cg_r is not None:
                    raw_pts, off_dirs, tool_z, _ = cg_r
                    is_cr = True
            elif zc and tier in ("L3_long", "L2_medium") and rng.random() < 0.55:
                zo = zc[cursor % len(zc)]
                if is_int and portals:
                    ph = _best_portal_approach_dir(0.5 * (np.asarray(zo.p0) + np.asarray(zo.p1)), portals, cav_center, want_cb)
                    if ph is not None:
                        v_hint, pid = ph
                raw_pts, off_dirs, tool_z = sample_corner_zone_raw(zo, rng, long_mode=is_long, v_to_portal=v_hint)
                is_cr = True
            else:
                tl_m = float(rng.uniform(max(lo_l, 0.08), min(hi_l, 1.35)))
                wk = sample_zone_surface_walk(
                    zname, zone_bank, surf_helper, backend, rng, tl_m,
                    ([p[len(p) // 2] for p in ex_pts_zone[zname]] if ex_pts_zone[zname] else None),
                    min_sep * 0.85,
                )
                if wk is not None:
                    raw_pts, off_dirs, tool_z = wk

            if raw_pts is None or len(raw_pts) < 3:
                continue
            if is_int and portals and v_hint is None:
                ph = _best_portal_approach_dir(raw_pts[len(raw_pts) // 2], portals, cav_center, want_cb)
                if ph is not None:
                    v_hint, pid = ph
            raw_cands.append(
                {
                    "raw_pts": raw_pts, "off_dirs": off_dirs, "tool_z": tool_z,
                    "zone": zname, "tier": tier, "lo_l": lo_l, "hi_l": hi_l,
                    "is_int": is_int, "ptype": ptype, "want_cb": want_cb,
                    "v_hint": v_hint, "portal_id": pid, "is_crease": is_cr,
                    "is_mand": False, "conc_ang": 180.0,
                    "standoff": float(rng.uniform(scfg.target_min_m, scfg.target_max_m)),
                }
            )
            stride = max(1, len(raw_pts) // 6)
            ex_pts_zone[zname].append(raw_pts[::stride].copy())
            break

    # 3. GPU 单次大 Batch 吸附验证全部常规候选路径（将 ~800 条压缩为 3 次 CUDA Kernel！）
    snapped_all = batch_snap_and_verify_seams(
        [c["raw_pts"] for c in raw_cands],
        [c["off_dirs"] for c in raw_cands],
        [c["standoff"] for c in raw_cands],
        surf_helper, backend, scfg,
    )

    # 4. 组装并重采样全部强制接缝 + 存活常规候选
    pre_paths: List[Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]] = []

    def _orient_and_stage(sp: np.ndarray, tz_in: np.ndarray, info: Dict, is_mand: bool) -> None:
        if len(sp) < 3:
            return
        if float(np.min(np.linalg.norm(sp[:, None, :] - base_positions[None, :, :], axis=2))) < 0.36:
            return
        mid_p = sp[len(sp) // 2]
        v_hint = info.get("v_hint")
        pid = int(info.get("portal_id", -1))
        is_int = bool(info.get("is_int", True))
        if v_hint is None and is_int and portals:
            ph = _best_portal_approach_dir(mid_p, portals, cav_center, bool(info.get("want_cb", False)))
            if ph is not None:
                v_hint, pid = ph
        tz = tz_in.copy()
        if len(tz) != len(sp):
            tz = tz[np.linspace(0, len(tz) - 1, len(sp)).round().astype(int)]
        if is_int:
            app_h = v_hint if v_hint is not None else (cav_center - mid_p)
            if v_hint is not None:
                tw = 0.08 if is_mand else (float(rng.uniform(0.08, 0.14)) if info.get("tier") in ("L4_backbone", "L3_long") else float(rng.uniform(0.10, 0.18)))
                tz = tz - tw * v_hint[None, :]
                tz /= np.maximum(np.linalg.norm(tz, axis=1, keepdims=True), 1e-8)
            roll_off = 0.0 if is_mand else float(rng.uniform(-0.20, 0.20))
        else:
            app_h = mid_p - cav_center
            roll_off = float(rng.uniform(-0.45, 0.45))
        try:
            pts, quats, arc = resample_and_orient_seam(sp, tz, step_m=scfg.path_step_m, roll_offset_rad=roll_off, approach_hint_dir=app_h)
        except Exception:
            return
        al = float(arc[-1])
        if is_mand:
            if len(pts) < 5 or al < 0.14 or al > 2.55:
                return
        else:
            if al < float(info["lo_l"]) * 0.85 or al > float(info["hi_l"]) * 1.15:
                return
        st_info = dict(info); st_info["portal_id"] = pid; st_info["actual_len"] = al
        pre_paths.append((pts, quats, arc, st_info))

    for m in raw_mand:
        _orient_and_stage(
            m["positions"], m["tool_z_dirs"],
            {
                "zone": m.get("surface_zone", "interior_floor_corner"),
                "tier": classify_length_tier(float(np.sum(np.linalg.norm(np.diff(m["positions"], axis=0), axis=1)))),
                "is_int": True, "ptype": "deep_corner_pocket_seam", "want_cb": False,
                "is_crease": True, "is_mand": True, "conc_ang": float(m.get("concave_angle_deg", 92.0)),
                "standoff": float(m.get("surface_dist_m", 0.010)),
            },
            is_mand=True,
        )

    for c, sr in zip(raw_cands, snapped_all):
        if sr is None:
            continue
        _orient_and_stage(sr[0], c["tool_z"], c, is_mand=False)

    # 5. GPU 单次大 Batch 精确 BVH 距离核验 + 路点净空校验
    candidates: List[TargetPath] = []
    if pre_paths:
        all_wpts = np.vstack([x[0] for x in pre_paths])
        d_all = measure_exact_surface_distances(all_wpts, surf_helper, backend)
        cur = 0
        next_id = 0
        mand_dedup: List[np.ndarray] = []
        for pts, quats, arc, info in pre_paths:
            df = d_all[cur : cur + len(pts)]
            cur += len(pts)
            asd = float(np.mean(df))
            if asd < scfg.mean_min_m or asd > scfg.mean_max_m or float(np.min(df)) < scfg.point_min_m or float(np.max(df)) > scfg.point_max_m + 0.001:
                continue
            al = float(info["actual_len"])
            is_mand = bool(info["is_mand"])
            if is_mand:
                if mand_dedup:
                    ex = np.vstack(mand_dedup)
                    q = pts[:: max(1, len(pts) // 10)]
                    if float(np.mean(np.min(np.linalg.norm(ex[None, :, :] - q[:, None, :], axis=2), axis=1) < 0.050)) > 0.62:
                        continue
                mand_dedup.append(pts[:: max(1, len(pts) // 10)].copy())
                ptype = "interior_surface_handoff_seam" if al >= 0.70 else "deep_corner_pocket_seam"
                rmode = "narrow_corridor"
            else:
                ptype = str(info["ptype"])
                rmode = "cross_body" if info["want_cb"] else ("simple" if ptype == "simple_accessible_seam" else "narrow_corridor")
            shape_c, _, _, _ = classify_path_morphology(pts)
            meta = TargetPathMeta(
                path_id=next_id,
                path_type=ptype,
                reachability_mode=rmode,
                num_waypoints=len(pts),
                total_length_m=al,
                standoff_m=float(info["standoff"]),
                max_feed_speed_mps=float(rng.uniform(0.18, 0.36)),
                portal_id=int(info["portal_id"]),
                entry_portal_id=-1,
                is_interior=bool(info["is_int"]),
                is_cross_body=False,
                is_corner_seam=bool(info["is_crease"] or is_mand),
                surface_standoff_actual_m=asd,
                corridor_survival_rate=1.0,
                surface_zone=str(info["zone"]) if str(info["zone"]) in SURFACE_ZONES else "interior_side_wall",
                length_tier=classify_length_tier(al),
                shape_class=shape_c,
                is_crease_seam=bool(info["is_crease"] or is_mand),
                is_mandatory_concave_seam=is_mand,
                concave_angle_deg=float(info["conc_ang"]),
                bidirectional=True,
                splittable=True,
            )
            candidates.append(TargetPath(meta=meta, positions=pts, quaternions_xyzw=quats, arc_lengths=arc))
            next_id += 1

    pool_info = {
        "budget": budget,
        "zone_bank": zone_bank,
        "crease_graph": crease_graph,
        "surf_helper": surf_helper,
        "num_raw_candidates": len(raw_cands) + len(raw_mand),
        "num_snapped_candidates": len(candidates),
        "num_mandatory_candidates": sum(1 for c in candidates if c.meta.is_mandatory_concave_seam),
    }
    return candidates, pool_info
