"""
MP3D-Synth v4.1 涂装工站标定“结构折痕图 × 四级多尺度”6-DoF 目标加工路径池生成器。

全面响应用户基于真实 `涂装工站` 测绘的路径升级要求：
1. **以涂装工站总路径长度为标尺**：
   - 全尺寸 4.2~4.8m 汽车白车身目标总长度标定在 `36 ~ 52 m`（居中平衡 `L1_ISS` 单工站 27.54m 与整车完整 PVC 67.16m）；
   - 紧凑型 3.0~3.9m 工业 CSG / 奇异 SDF 按包络表面积等比缩放至 `25 ~ 38 m`；
   - 同时硬保底 `>= 100` 条路径（典型 102~142 条）。
2. **四级帕累托重尾多尺度长度构成**（彻底告别清一色 20cm 短巧克力棒！）：
   - `L4_backbone`（`1.00 ~ 2.40 m` 超长骨干缝）：约 8%~12% 数量，贡献 ~38%~48% 总长度；
   - `L3_long`（`0.45 ~ 1.00 m` 中长弯折/弧形缝）：约 14%~18% 数量，贡献 ~22%~28% 总长度；
   - `L2_medium`（`0.18 ~ 0.45 m` 中等贴缝）：约 28%~34% 数量，贡献 ~18%~24% 总长度；
   - `L1_short`（`0.06 ~ 0.18 m` 短拐角/封堵补缝）：约 38%~46% 数量，贡献 ~8%~12% 总长度。
3. **82%+ 结构折痕与二面角接缝锚定 + 多形态曲线**：
   - 优先从通用 `CreaseSeamGraph`（二面角折痕 + 开口法兰边 + 奇异 SDF 凹谷脊线 + 注册结构角）追踪，
     覆盖底板-门槛纵缝、车顶双侧流水槽、横贯车宽横梁/前围/尾门缝、轮罩弧线与 3D 多折弯轮廓，
     按长度非直线比例稳定落在 `55% ~ 68%`（精准对齐 `涂装工站` 实测 61.5%）；
   - 严格保持六大语义表面区均衡覆盖（内腔 >= 76%、简单外部路径 <= 10%）。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

from ..schema import InteriorCornerZone, ManipulatorSpec, PortalSpec, TargetPath, TargetPathMeta
from ..witness.collision import WorkpieceCoalCollider
from .crease_graph import (
    LENGTH_TIER_BOUNDS,
    LENGTH_TIERS,
    CreaseSeamGraph,
    classify_length_tier,
    classify_path_morphology,
)
from .guide_manifolds import GuideWorkspace
from .panel_seams import (
    extract_optimized_panel_seams,
    regularize_conformal_seam,
    trim_occluded_sections,
)
from .surface_seams import (
    INTERIOR_ZONES,
    SURFACE_ZONES,
    ZONE_TARGET_WEIGHTS,
    SurfaceQueryHelper,
    SurfaceZoneBank,
    count_adjacent_walls,
    measure_exact_surface_distances,
    resample_and_orient_seam,
    sample_corner_zone_raw,
    sample_zone_surface_walk,
    snap_and_verify_surface_seam,
)


def compute_adaptive_target_paths(
    guide: GuideWorkspace,
    visual_mesh: Optional[trimesh.Trimesh],
    num_paths_range: Tuple[int, int],
    rng: np.random.Generator,
) -> int:
    """根据工件包络尺寸与表面积自适应确定目标路径条数（保持向下兼容签名）。"""
    n_paths, _, _ = compute_v41_path_budget(guide, visual_mesh, num_paths_range, rng)
    return n_paths


def compute_v41_path_budget(
    guide: GuideWorkspace,
    visual_mesh: Optional[trimesh.Trimesh],
    num_paths_range: Tuple[int, int],
    rng: np.random.Generator,
) -> Tuple[int, float, Dict[str, int]]:
    """
    计算涂装工站标定的 v4.1 场景路径预算：(target_num_paths, target_total_length_m, tier_quotas)。

    - 全尺寸汽车白车身（表面积 >= 31 m^2 或车长 >= 4.0m）：总长 38~50m（落在 [36, 52]m），条数 106~138；
    - 紧凑型工业 CSG / 奇异 SDF（表面积 20~31 m^2）：按面积比例缩放至 26.5~37.5m（落在 [25, 38]m），条数 102~126；
    - 单元测试极速小规模模式（num_paths_range[1] < 40）：自动等比微缩。
    """
    lo, hi = int(num_paths_range[0]), int(num_paths_range[1])
    hx, hy, hz = guide.half_extents
    approx_area = 2.0 * (4.0 * hx * hy + 4.0 * hx * hz + 4.0 * hy * hz)
    len_x = 2.0 * hx

    if hi < 40:
        target_n = lo if hi <= lo else int(rng.integers(lo, hi + 1))
        n_l4 = max(1, int(round(target_n * 0.10)))
        n_l3 = max(2, int(round(target_n * 0.17)))
        n_l2 = max(3, int(round(target_n * 0.32)))
        n_l1 = max(2, target_n - n_l4 - n_l3 - n_l2)
        quotas = {"L4_backbone": n_l4, "L3_long": n_l3, "L2_medium": n_l2, "L1_short": n_l1}
        tgt_len = float(n_l4 * 1.35 + n_l3 * 0.65 + n_l2 * 0.30 + n_l1 * 0.12)
        return sum(quotas.values()), tgt_len, quotas

    is_large_body = (approx_area >= 42.0) or (len_x >= 4.85)
    is_compact_body = (approx_area <= 22.0) or (len_x <= 3.15)
    is_full_biw = (approx_area >= 31.0) or (len_x >= 4.0)
    if is_large_body:
        # 大型加长车型/工业舱（5.0~5.8m，如 7座MPV / 全尺寸越野 / 全尺寸皮卡 / 大型长舱）
        base_lo, base_hi = max(lo, 118), min(max(lo, hi), 152)
        target_n = base_lo if base_hi <= base_lo else int(rng.integers(base_lo, base_hi + 1))
        target_total_len = float(rng.uniform(45.5, 57.5))
        l4_frac = float(rng.uniform(0.100, 0.125))
        l3_frac = float(rng.uniform(0.155, 0.185))
    elif is_compact_body:
        # 紧凑小型件（2.5~3.1m，如小型工业舱/奇异体）
        base_lo, base_hi = max(lo, 100), min(max(lo, hi), 116)
        target_n = base_lo if base_hi <= base_lo else int(rng.integers(base_lo, base_hi + 1))
        target_total_len = float(rng.uniform(22.5, 30.0))
        l4_frac = float(rng.uniform(0.068, 0.092))
        l3_frac = float(rng.uniform(0.140, 0.168))
    elif is_full_biw:
        base_lo, base_hi = max(lo, 106), min(max(lo, hi), 138)
        target_n = base_lo if base_hi <= base_lo else int(rng.integers(base_lo, base_hi + 1))
        target_total_len = float(rng.uniform(39.0, 49.5))
        l4_frac = float(rng.uniform(0.095, 0.118))
        l3_frac = float(rng.uniform(0.150, 0.178))
    else:
        frac = float(np.clip((approx_area - 18.0) / 14.0, 0.0, 1.0))
        base_lo, base_hi = max(lo, 102), min(max(lo, hi), 126)
        target_n = base_lo if base_hi <= base_lo else int(rng.integers(base_lo, base_hi + 1))
        target_total_len = float(rng.uniform(27.5 + 5.5 * frac, 32.5 + 4.8 * frac))
        l4_frac = float(rng.uniform(0.078, 0.102))
        l3_frac = float(rng.uniform(0.145, 0.172))

    l2_frac = float(rng.uniform(0.285, 0.330))
    n_l4 = max(7, int(round(target_n * l4_frac)))
    n_l3 = max(14, int(round(target_n * l3_frac)))
    n_l2 = max(26, int(round(target_n * l2_frac)))
    n_l1 = max(32, target_n - n_l4 - n_l3 - n_l2)
    quotas = {
        "L4_backbone": n_l4,
        "L3_long": n_l3,
        "L2_medium": n_l2,
        "L1_short": n_l1,
    }
    return sum(quotas.values()), target_total_len, quotas


def _best_portal_approach_dir(
    mid_p: np.ndarray,
    portals: List[PortalSpec],
    wp_collider: Optional[WorkpieceCoalCollider],
    cav_center: np.ndarray,
    want_cross_body: bool,
) -> Optional[Tuple[np.ndarray, int]]:
    """寻找从腔内表面点 mid_p 望向最佳无遮挡入洞口的单位方向向量与推荐孔洞 ID。"""
    if not portals:
        return None
    v_mid = (mid_p - cav_center)[:2]
    nm = float(np.linalg.norm(v_mid))
    best_dir = None
    best_pid = -1
    best_score = -1e9
    for p in portals:
        pc = np.asarray(p.center, dtype=np.float64)
        pn = np.asarray(p.entry_normal, dtype=np.float64)
        depth_in = float(np.dot(pc - mid_p, pn))
        if depth_in < 0.04:
            continue
        v_to_p = pc - mid_p
        dist = float(np.linalg.norm(v_to_p))
        if dist < 0.12 or dist > 2.95:
            continue
        if wp_collider is not None and wp_collider.has_geometry and dist > 0.22:
            p0 = mid_p + (0.07 / dist) * v_to_p
            p1 = pc - 0.03 * pn
            if wp_collider.capsule_collides(p0, p1, 0.020, 0.0):
                continue
        v_p = (pc - cav_center)[:2]
        np_ = float(np.linalg.norm(v_p))
        opp_dot = float(np.dot(v_mid / max(nm, 1e-5), v_p / max(np_, 1e-5))) if (nm > 0.10 and np_ > 0.20) else 0.0
        if want_cross_body:
            score = (-opp_dot * 2.2) + min(depth_in, 1.6) * 0.7 - dist * 0.25
        else:
            score = -dist + (0.35 if depth_in > 0.30 else 0.0)
        if score > best_score:
            best_score = score
            best_dir = v_to_p / dist
            best_pid = int(p.portal_id)
    if best_dir is None:
        return None
    return best_dir, best_pid


def _classify_corner_zone(zone: InteriorCornerZone, body_min: np.ndarray, body_max: np.ndarray) -> str:
    """将结构化 InteriorCornerZone 自动映射到六大语义表面区。"""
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


# v4.2 严格内腔角落长缝配比：L4/L3 长路径几乎全部锚定在模型内部角落（底板-门槛、内侧板、内前后隔板、内顶角），
# 严禁外表面/上表面抢占长尺寸路径！（汽车白车身仅保留极少量外顶导水槽备选，工业 CSG/奇异体 100% 内腔！）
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

# 中短缝（L2/L1）负责补齐外顶折槽与 <=10% 简单外路径配额，保持全六区覆盖但不占用长路径名额！
SHORT_ZONE_WEIGHTS: Dict[str, float] = {
    "interior_ceiling": 0.16,
    "interior_side_wall": 0.25,
    "interior_front_rear": 0.15,
    "interior_floor_corner": 0.18,
    "exterior_ceiling_crease": 0.14,
    "simple_accessible_seam": 0.12,
}


def generate_candidate_paths(
    target_num_paths: int,
    guide: GuideWorkspace,
    robots: List[ManipulatorSpec],
    handoff_ratio: float,
    free_space_ratio: float,
    multi_mode_ratio: float,
    step_m: float,
    rng: np.random.Generator,
    oversample_factor: float = 2.8,
    portals: Optional[List[PortalSpec]] = None,
    wp_collider: Optional[WorkpieceCoalCollider] = None,
    visual_mesh: Optional[trimesh.Trimesh] = None,
    corner_zones: Optional[List[InteriorCornerZone]] = None,
    return_surface_context: bool = False,
    tier_quotas: Optional[Dict[str, int]] = None,
    return_v41_context: bool = False,
):
    """
    v4.1 涂装工站标定“结构折痕图 × 四级多尺度”候选 6-DoF 路径池生成器。

    按 L4（超长骨干 1.0~2.4m）-> L3（中长多折 0.45~1.0m）-> L2（中等 0.18~0.45m）-> L1（短角 0.06~0.18m）
    优先排序输出候选池，确保规划器优先锚定珍贵的贯通长主缝，再用中短折角缝自然铺满全模型六大区！
    """
    _ = (handoff_ratio, free_space_ratio, multi_mode_ratio)
    base_positions = np.array([r.base_position for r in robots], dtype=np.float64)

    surf_helper = (
        SurfaceQueryHelper(visual_mesh, num_samples=38000, seed=int(rng.integers(0, 100000)))
        if visual_mesh is not None and len(visual_mesh.faces) > 0
        else SurfaceQueryHelper(trimesh.Trimesh())
    )

    body_min = guide.bbox_min
    body_max = guide.bbox_max
    cav_center = 0.5 * (body_min + body_max)
    portals_list = list(portals or [])

    # 1. 构建通用 3D 结构折痕与接缝图（82%+ 路径主力来源）与六大表面点云银行（18% 光滑面板补充）
    crease_graph = CreaseSeamGraph(
        mesh=visual_mesh if visual_mesh is not None else trimesh.Trimesh(),
        surf_helper=surf_helper,
        body_min=body_min,
        body_max=body_max,
        portals=portals_list,
        wp_collider=wp_collider,
        rng=rng,
        corner_zones=corner_zones,
    )
    zone_bank = SurfaceZoneBank(
        surf_helper=surf_helper,
        body_min=body_min,
        body_max=body_max,
        portals=portals_list,
        wp_collider=wp_collider,
        rng=rng,
        max_candidates_to_classify=8000,
    )

    corners_by_zone: Dict[str, List[InteriorCornerZone]] = {z: [] for z in SURFACE_ZONES}
    for cz_item in (corner_zones or []):
        zk = _classify_corner_zone(cz_item, body_min, body_max)
        corners_by_zone[zk].append(cz_item)

    if tier_quotas is None:
        _, _, tier_quotas = compute_v41_path_budget(guide, visual_mesh, (target_num_paths, target_num_paths), rng)

    # 按层级设定超采样倍率（L4 超长骨干缝给 5.5x 超采，保证每条都能找到 1~3 臂无缝接力的黄金路径！）
    tier_oversample = {
        "L4_backbone": max(4.8, oversample_factor * 1.9),
        "L3_long": max(3.4, oversample_factor * 1.25),
        "L2_medium": max(2.6, oversample_factor * 0.95),
        "L1_short": max(2.4, oversample_factor * 0.90),
    }

    # 按 L4 -> L3 -> L2 -> L1 顺序生成分阶段任务列表（L4/L3 强聚焦内腔角落；L2/L1 补足外顶折槽与简单外路径！）
    is_biw_family = guide.topology_family == "automotive_biw"
    plan_items: List[Tuple[str, str]] = []
    for tier in LENGTH_TIERS:
        q_t = max(1, int(tier_quotas.get(tier, 1)))
        n_cands_t = int(np.ceil(q_t * tier_oversample[tier]))
        if tier == "L4_backbone":
            z_weights = dict(L4_ZONE_WEIGHTS)
            if not is_biw_family:
                z_weights["exterior_ceiling_crease"] = 0.0
        elif tier == "L3_long":
            z_weights = dict(L3_ZONE_WEIGHTS)
            if not is_biw_family:
                z_weights["exterior_ceiling_crease"] = 0.02
        else:
            z_weights = dict(SHORT_ZONE_WEIGHTS)
        w_sum = sum(z_weights.values())
        tier_list: List[Tuple[str, str]] = []
        for zname in SURFACE_ZONES:
            w = z_weights.get(zname, 0.0) / max(w_sum, 1e-8)
            if w <= 0.0:
                continue
            cnt = max(2 if tier != "L4_backbone" else 1, int(round(n_cands_t * w)))
            tier_list.extend([(tier, zname)] * cnt)
        rng.shuffle(tier_list)
        plan_items.extend(tier_list)

    min_sep = float(np.clip(0.22 - 0.0005 * target_num_paths, 0.09, 0.18))
    existing_pts_by_zone: Dict[str, List[np.ndarray]] = {z: [] for z in SURFACE_ZONES}
    paths: List[TargetPath] = []
    next_id = 0
    cursor = 0

    # ========================================================================
    # Phase-0 (v5.2 工业级板件接缝随形引擎):
    # 1. 板件分割 + 相邻板件角接边界/搭接距离(<=18mm)筛选；
    # 2. 沿板件接缝随形采样 + 保角双边规整（消除歪七扭八锯齿、忠实随板面起伏）；
    # 3. 合并连续接缝 + 过滤孤立短路径 + 左右对称性检查与镜像补全 + 局部遮挡裁剪！
    # （仅作用于强制接缝路径；后续 L4/L3/L2/L1 其他位置路径完全保留原有生成规则！）
    # ========================================================================
    opt_panel_seams = (
        extract_optimized_panel_seams(
            mesh=visual_mesh,
            surf_helper=surf_helper,
            wp_collider=wp_collider,
            body_min=body_min,
            body_max=body_max,
            portals=portals_list,
            corner_zones=corner_zones or [],
            rng=rng,
            step_m=step_m,
            standoff_range_m=(0.0075, 0.0125),
            max_seams=34,
        )
        if visual_mesh is not None and len(visual_mesh.faces) >= 20
        else []
    )

    mandatory_pts_dedup: List[np.ndarray] = []

    def _register_mandatory_seam(
        sp_m: np.ndarray,
        tz_m: np.ndarray,
        z_m: str,
        ang_m: float,
        standoff_m: float,
    ) -> None:
        nonlocal next_id
        if float(np.min(np.linalg.norm(sp_m[:, None, :] - base_positions[None, :, :], axis=2))) < 0.38:
            return
        mid_m = sp_m[len(sp_m) // 2]
        ph_m = _best_portal_approach_dir(mid_m, portals_list, wp_collider, cav_center, want_cross_body=False) if portals_list else None
        p_id_m = -1
        tz_use = tz_m.copy()
        if ph_m is not None:
            v_ph, p_id_m = ph_m
            # 轻柔导向入洞口（0.08），保持圆锥/三角锥尖端忠实对准接缝角平分线
            tz_use = tz_use - 0.08 * v_ph[None, :]
            tz_use /= np.maximum(np.linalg.norm(tz_use, axis=1, keepdims=True), 1e-8)
            app_m = v_ph
        else:
            app_m = cav_center - mid_m

        pts_m, quats_m, arc_m = resample_and_orient_seam(
            sp_m, tz_use, step_m=step_m, roll_offset_rad=0.0, approach_hint_dir=app_m
        )
        len_m = float(arc_m[-1])
        if len(pts_m) < 5 or len_m < 0.18 or len_m > 2.55:
            return

        if mandatory_pts_dedup:
            ex_m = np.vstack(mandatory_pts_dedup)
            st_m = max(1, len(pts_m) // 10)
            dm_m = np.min(np.linalg.norm(ex_m[None, :, :] - pts_m[::st_m, None, :], axis=2), axis=1)
            if float(np.mean(dm_m < 0.055)) > 0.62:
                return

        if visual_mesh is not None and len(visual_mesh.faces) > 0:
            df_m = measure_exact_surface_distances(pts_m, surf_helper, wp_collider)
            asd_m = float(np.mean(df_m))
            if asd_m < 0.0048 or asd_m > 0.0155 or float(np.min(df_m)) < 0.0042 or float(np.max(df_m)) > 0.021:
                return
        else:
            asd_m = standoff_m

        tier_m = classify_length_tier(len_m)
        shape_m, _, _, _ = classify_path_morphology(pts_m)
        meta_m = TargetPathMeta(
            path_id=next_id,
            path_type=("interior_surface_handoff_seam" if len_m >= 0.70 else "deep_corner_pocket_seam"),
            reachability_mode="narrow_corridor",
            num_waypoints=len(pts_m),
            total_length_m=len_m,
            standoff_m=float(standoff_m),
            max_feed_speed_mps=float(rng.uniform(0.18, 0.34)),
            portal_id=int(p_id_m),
            entry_portal_id=-1,
            is_interior=True,
            is_cross_body=False,
            is_corner_seam=True,
            surface_standoff_actual_m=float(asd_m),
            corridor_survival_rate=1.0,
            surface_zone=z_m if z_m in SURFACE_ZONES else "interior_floor_corner",
            length_tier=tier_m,
            shape_class=shape_m,
            is_crease_seam=True,
            is_mandatory_concave_seam=True,
            concave_angle_deg=float(ang_m),
            bidirectional=True,
            splittable=True,
        )
        paths.append(TargetPath(meta=meta_m, positions=pts_m, quaternions_xyzw=quats_m, arc_lengths=arc_m))
        mandatory_pts_dedup.append(pts_m[:: max(1, len(pts_m) // 10)].copy())
        next_id += 1

    for ps in opt_panel_seams:
        try:
            _register_mandatory_seam(ps.positions, ps.tool_z_dirs, ps.zone, ps.concave_angle_deg, ps.surface_dist_m)
        except Exception:
            continue

    # 仅当极简/退化测试网格板件接缝提取不足 4 条时，回退由折痕图经保角随形规整与遮挡裁剪补足缺口
    if len(mandatory_pts_dedup) < 4:
        for m_pts, m_off, m_tz, m_zone, m_ang, _ in crease_graph.extract_mandatory_concave_seams(rng, max_seams=16):
            if len(mandatory_pts_dedup) >= 12:
                break
            try:
                reg_p, reg_n = regularize_conformal_seam(m_pts, m_off, step_m=step_m)
                standoff_m = float(rng.uniform(0.0075, 0.0125))
                if visual_mesh is not None and len(visual_mesh.faces) > 0:
                    sn_m = snap_and_verify_surface_seam(
                        reg_p, reg_n, surf_helper, wp_collider,
                        target_standoff_m=standoff_m, max_allowed_dist_m=0.015, max_point_dist_m=0.020,
                    )
                    if sn_m is None:
                        continue
                    sp_m, _ = sn_m
                    idx_i = np.linspace(0, len(reg_n) - 1, len(sp_m)).round().astype(int)
                    rn_m = reg_n[idx_i].copy()
                    tr_m = trim_occluded_sections(sp_m, rn_m, wp_collider, portals_list, min_keep_len_m=0.18)
                    if tr_m is None:
                        continue
                    sp_m, rn_m = tr_m
                    tz_use = -rn_m
                else:
                    sp_m, tz_use = reg_p, -reg_n
                _register_mandatory_seam(sp_m, tz_use, m_zone, float(m_ang), standoff_m)
            except Exception:
                continue

    for tier, zname in plan_items:
        is_interior = zname in INTERIOR_ZONES
        lo_len, hi_len = LENGTH_TIER_BOUNDS[tier]
        is_long_tier = tier in ("L4_backbone", "L3_long")

        u_role = float(rng.random())
        if is_interior:
            if tier == "L4_backbone" or (tier == "L3_long" and u_role < 0.55):
                ptype = "interior_surface_handoff_seam"
                want_cb = (zname == "interior_side_wall" and rng.random() < 0.35)
            elif u_role < 0.34:
                ptype = "cross_body_corner_seam"
                want_cb = True
            else:
                ptype = "deep_corner_pocket_seam"
                want_cb = (zname == "interior_side_wall" and rng.random() < 0.45)
        elif zname == "exterior_ceiling_crease":
            ptype = "tight_crease_exterior_seam"
            want_cb = False
        else:
            ptype = "simple_accessible_seam"
            want_cb = False

        ex_arr = (
            np.vstack(existing_pts_by_zone[zname])
            if existing_pts_by_zone[zname]
            else None
        )

        for _ in range(10):
            try:
                cursor += 1
                standoff = float(rng.uniform(0.007, 0.013))
                portal_id = -1
                v_portal_hint: Optional[np.ndarray] = None
                is_crease = False

                has_cg_zone = len(crease_graph.entries_by_zone.get(zname, ())) >= 4
                z_corners = corners_by_zone.get(zname, [])

                # 84% 优先走通用结构折痕图（L4 更达 94%！），少量走结构化注册折角或带曲率光滑面板弧线
                p_use_cg = 0.94 if tier == "L4_backbone" else (0.86 if tier == "L3_long" else 0.80)
                use_cg = has_cg_zone and (rng.random() < p_use_cg)
                use_cz = (not use_cg) and bool(z_corners) and (tier in ("L3_long", "L2_medium")) and (rng.random() < 0.55)

                if use_cg:
                    cg_res = crease_graph.sample_crease_seam(
                        zone_name=zname,
                        length_tier=tier,
                        rng=rng,
                        existing_sample_pts=ex_arr,
                        min_seed_sep_m=min_sep * (1.25 if is_long_tier else 0.85),
                    )
                    if cg_res is None:
                        continue
                    raw_pts, off_dirs, tool_z, _ = cg_res
                    is_crease = True
                elif use_cz:
                    zone_obj = z_corners[cursor % len(z_corners)]
                    z_mid = 0.5 * (np.asarray(zone_obj.p0) + np.asarray(zone_obj.p1))
                    if is_interior and portals_list:
                        ph = _best_portal_approach_dir(z_mid, portals_list, wp_collider, cav_center, want_cb)
                        if ph is not None:
                            v_portal_hint, portal_id = ph
                    raw_pts, off_dirs, tool_z = sample_corner_zone_raw(
                        zone_obj, rng, long_mode=(tier in ("L4_backbone", "L3_long")), v_to_portal=v_portal_hint
                    )
                    is_crease = True
                else:
                    tgt_len = float(rng.uniform(max(lo_len, 0.08), min(hi_len, 1.35)))
                    walk = sample_zone_surface_walk(
                        zone_name=zname,
                        zone_bank=zone_bank,
                        surf_helper=surf_helper,
                        wp_collider=wp_collider,
                        rng=rng,
                        target_len_m=tgt_len,
                        existing_midpoints=([p[len(p) // 2] for p in existing_pts_by_zone[zname]] if existing_pts_by_zone[zname] else None),
                        min_midpoint_sep_m=min_sep,
                    )
                    if walk is None:
                        continue
                    raw_pts, off_dirs, tool_z = walk
                    is_crease = False

                if is_interior and portals_list and v_portal_hint is None:
                    ph = _best_portal_approach_dir(
                        raw_pts[len(raw_pts) // 2], portals_list, wp_collider, cav_center, want_cb
                    )
                    if ph is not None:
                        v_portal_hint, portal_id = ph

                # 1. v5.2 极紧贴面离缝投影（均值 5~15 mm，局部三面死角允许至 20 mm！）
                max_surf_d = 0.015
                if visual_mesh is not None and len(visual_mesh.faces) > 0:
                    snapped_res = snap_and_verify_surface_seam(
                        raw_pts, off_dirs, surf_helper, wp_collider,
                        target_standoff_m=standoff, max_allowed_dist_m=max_surf_d, max_point_dist_m=0.020,
                    )
                    if snapped_res is None:
                        continue
                    snapped_pts, actual_surf_d = snapped_res
                    # 若 snap_and_verify_surface_seam 对极个别三面角端点做了裁剪，保持 off_dirs / tool_z 长度一致
                    if len(snapped_pts) != len(tool_z):
                        idx_interp = np.linspace(0, len(tool_z) - 1, len(snapped_pts)).round().astype(int)
                        tool_z = tool_z[idx_interp].copy()
                else:
                    snapped_pts = raw_pts
                    actual_surf_d = standoff

                dists_to_bases = np.linalg.norm(snapped_pts[:, None, :] - base_positions[None, :, :], axis=2)
                if float(np.min(dists_to_bases)) < 0.40:
                    continue

                # 2. 面向入洞口柔和调姿（5-15mm 紧贴面下严格收紧倾角，保证圆锥/三角锥鼻尖顺直对准接缝！）
                mid_p = snapped_pts[len(snapped_pts) // 2]
                if is_interior:
                    approach_hint = v_portal_hint if v_portal_hint is not None else (cav_center - mid_p)
                    if v_portal_hint is not None:
                        tilt_w = float(rng.uniform(0.08, 0.14)) if is_long_tier else float(rng.uniform(0.10, 0.18))
                        tool_z = tool_z - tilt_w * v_portal_hint[None, :]
                        tz_m = np.mean(tool_z, axis=0)
                        tz_m /= max(1e-8, float(np.linalg.norm(tz_m)))
                        if abs(float(np.dot(tz_m, v_portal_hint))) > 0.88:
                            to_c = cav_center - mid_p
                            tc_n = float(np.linalg.norm(to_c))
                            if tc_n > 0.05:
                                tool_z = tool_z - 0.22 * (to_c / tc_n)[None, :]
                        tool_z /= np.maximum(np.linalg.norm(tool_z, axis=1, keepdims=True), 1e-8)
                    roll_off = float(rng.uniform(-0.20, 0.20))
                else:
                    approach_hint = mid_p - cav_center
                    roll_off = float(rng.uniform(-0.45, 0.45))

                pts, quats, arc = resample_and_orient_seam(
                    snapped_pts, tool_z, step_m=step_m, roll_offset_rad=roll_off, approach_hint_dir=approach_hint
                )
                actual_len = float(arc[-1])
                if actual_len < lo_len * 0.92 or actual_len > hi_len * 1.12:
                    continue

                if visual_mesh is not None and len(visual_mesh.faces) > 0:
                    d_final = measure_exact_surface_distances(pts, surf_helper, wp_collider)
                    actual_surf_d = float(np.mean(d_final))
                    if actual_surf_d < 0.0048 or actual_surf_d > 0.0155 or float(np.min(d_final)) < 0.0042 or float(np.max(d_final)) > 0.021:
                        continue
                if wp_collider is not None and wp_collider.has_geometry:
                    bad_pt = False
                    step_chk = max(1, len(pts) // 12)
                    for pt_c in pts[::step_chk]:
                        if wp_collider.capsule_collides(pt_c, pt_c + np.array([0.0, 0.0, 1e-4]), 0.0042, 0.0):
                            bad_pt = True
                            break
                    if bad_pt:
                        continue

                n_walls = count_adjacent_walls(pts, wp_collider, probe_dist=0.12)
                is_corner = bool(is_crease or (n_walls >= 2))
                actual_tier = classify_length_tier(actual_len)
                shape_cls, _, _, _ = classify_path_morphology(pts)
                rmode = (
                    "cross_body"
                    if want_cb
                    else ("simple" if ptype == "simple_accessible_seam" else "narrow_corridor")
                )
                meta = TargetPathMeta(
                    path_id=next_id,
                    path_type=ptype,
                    reachability_mode=rmode,
                    num_waypoints=len(pts),
                    total_length_m=actual_len,
                    standoff_m=float(standoff),
                    max_feed_speed_mps=float(rng.uniform(0.18, 0.36)),
                    portal_id=portal_id,
                    entry_portal_id=-1,
                    is_interior=is_interior,
                    is_cross_body=False,
                    is_corner_seam=is_corner,
                    surface_standoff_actual_m=float(actual_surf_d),
                    corridor_survival_rate=1.0,
                    surface_zone=zname,
                    length_tier=actual_tier,
                    shape_class=shape_cls,
                    is_crease_seam=is_crease,
                    bidirectional=True,
                    splittable=True,
                )
                paths.append(TargetPath(meta=meta, positions=pts, quaternions_xyzw=quats, arc_lengths=arc))
                # 记录每 18cm 抽样点供后续种子空间防重叠（对 2m 长缝尤为关键！）
                samp_stride = max(1, int(round(0.18 / max(step_m, 0.02))))
                existing_pts_by_zone[zname].append(pts[::samp_stride].copy())
                next_id += 1
                break
            except Exception:
                continue

    if return_v41_context:
        return paths, zone_bank, surf_helper, crease_graph, tier_quotas
    if return_surface_context:
        return paths, zone_bank, surf_helper
    return paths
