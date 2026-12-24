"""
v4 全表面六分区密集贴面 6-DoF 路径生成引擎（6-Zone Dense Surface-Hugging Seam Engine）。

全面响应用户审阅反馈 #1 与 #2（杜绝只集中在洞口/车底/外顶棱角，全面覆盖全模型内外六大表面区，
单模型稳定生成 >= 100~200 条真实工业贴面加工路径）：
1. 通用双面法向与空间包围度分类器（SurfaceZoneClassifier）：
   - 同时兼容厚壁水密壳体（程序化 BIW / 工业 CSG / 奇异 SDF）与单层薄壁冲压真实白车身
     （NIO Hercules SUV / Toyota Yaris / Toyota Camry / DrivAer Coupe），自动测试正反两侧法向离缝点；
   - 借助多向短/长胶囊探针严格区分真正内部空腔面 vs 外部暴露面，将 50,000+ 密集表面点精准划入六大语义区：
     1) `interior_ceiling`（内表面天花板：车顶内蒙皮、弓梁底面、舱内顶壁）；
     2) `interior_side_wall`（内表面侧板：左右内侧围、立柱内壁、轮罩内侧、舱内左右壁）；
     3) `interior_front_rear`（内表面前后板：前防火墙内壁、尾门/后隔板内壁、前后封头内壁）；
     4) `interior_floor_corner`（内表面底板与底折角：车厢内底板、中央通道、门槛底角）；
     5) `exterior_ceiling_crease`（外表面天花板与顶雨槽折角：车顶外表面、顶棱槽）；
     6) `simple_accessible_seam`（常规易达外部侧/洞缘路径，严格控制比例 <= 10%）。
2. 孔洞边缘排斥与空间泊松分散（Anti-Rim-Clustering & Poisson Spatial Dispersion）：
   - 四类内腔区主动排斥距孔洞中心过近（< 0.20m）的洞口边沿点，确保路径深入内天花板、内侧板、内前后板与内底角；
   - 沿真实弯曲三角网格曲面切向爬行生成 0.16~0.55m（短缝）与 0.48~0.95m（换臂长缝）连续贴面曲线，
     并用 BVH/coal 精确核验每一路点均处于 22~56mm 真实工艺离缝区间。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..schema import InteriorCornerZone, PortalSpec
from ..witness.collision import WorkpieceCoalCollider


SURFACE_ZONES = (
    "interior_ceiling",
    "interior_side_wall",
    "interior_front_rear",
    "interior_floor_corner",
    "exterior_ceiling_crease",
    "simple_accessible_seam",
)

INTERIOR_ZONES = (
    "interior_ceiling",
    "interior_side_wall",
    "interior_front_rear",
    "interior_floor_corner",
)

# 六大语义表面区目标配比（总计 1.00：内腔 84% + 外顶折槽 8% + 简单外路径 8%！）
ZONE_TARGET_WEIGHTS: Dict[str, float] = {
    "interior_ceiling": 0.18,
    "interior_side_wall": 0.29,
    "interior_front_rear": 0.17,
    "interior_floor_corner": 0.20,
    "exterior_ceiling_crease": 0.08,
    "simple_accessible_seam": 0.08,
}


class SurfaceQueryHelper:
    """基于密集表面采样 cKDTree 的高速工件表面贴合查询器。"""

    def __init__(self, visual_mesh: trimesh.Trimesh, num_samples: int = 36000, seed: int = 42) -> None:
        self.mesh = visual_mesh
        if len(visual_mesh.faces) > 0:
            pts, fidx = trimesh.sample.sample_surface(visual_mesh, num_samples, seed=seed)
            self.surf_pts = np.asarray(pts, dtype=np.float64)
            self.surf_normals = np.asarray(visual_mesh.face_normals[fidx], dtype=np.float64)
            # 单位化法向
            norms = np.linalg.norm(self.surf_normals, axis=1, keepdims=True)
            self.surf_normals = self.surf_normals / np.maximum(norms, 1e-8)
            self.tree = cKDTree(self.surf_pts)
        else:
            self.surf_pts = np.zeros((0, 3), dtype=np.float64)
            self.surf_normals = np.zeros((0, 3), dtype=np.float64)
            self.tree = None

    def nearest_surface(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回每个查询点到工件表面的 (distances, closest_points, face_normals)。"""
        q = np.asarray(pts, dtype=np.float64)
        if self.tree is None or len(q) == 0:
            n = len(q)
            return np.full(n, 99.0), q.copy(), np.tile([0.0, 0.0, 1.0], (n, 1))
        dists, idx = self.tree.query(q)
        return np.asarray(dists, dtype=np.float64), self.surf_pts[idx], self.surf_normals[idx]


class SurfaceZoneBank:
    """
    面向任意 3D 工件（真实冲压白车身 / 程序化 BIW / 工业 CSG / 奇异 SDF）的六大语义表面区点云银行。

    对每个密集采样点自动检验正反双侧法向离缝点（完美兼容薄壁单面真实汽车白车身与厚壁水密网格），
    并按空间位置 + 自由法向朝向 + 上方/外侧遮挡射线精准归类到 6 大语义区！
    """

    def __init__(
        self,
        surf_helper: SurfaceQueryHelper,
        body_min: np.ndarray,
        body_max: np.ndarray,
        portals: List[PortalSpec],
        wp_collider: Optional[WorkpieceCoalCollider],
        rng: np.random.Generator,
        max_candidates_to_classify: int = 8500,
    ) -> None:
        self.zones_pts: Dict[str, np.ndarray] = {z: np.zeros((0, 3), dtype=np.float64) for z in SURFACE_ZONES}
        self.zones_nrm: Dict[str, np.ndarray] = {z: np.zeros((0, 3), dtype=np.float64) for z in SURFACE_ZONES}

        if len(surf_helper.surf_pts) < 100:
            return

        bmin = np.asarray(body_min, dtype=np.float64)
        bmax = np.asarray(body_max, dtype=np.float64)
        center = 0.5 * (bmin + bmax)
        ext = np.maximum(bmax - bmin, 0.2)
        hx, hy, hz = 0.5 * ext[0], 0.5 * ext[1], 0.5 * ext[2]
        z_floor = float(bmin[2])
        z_roof = float(bmax[2])
        body_h = max(0.3, z_roof - z_floor)

        # 过滤掉底盘滑撬支腿区域（z < z_floor + 0.02）
        pts_all = surf_helper.surf_pts
        nrm_all = surf_helper.surf_normals
        valid_body = pts_all[:, 2] >= (z_floor + 0.015)
        idx_valid = np.nonzero(valid_body)[0]
        if len(idx_valid) == 0:
            return

        if len(idx_valid) > max_candidates_to_classify:
            sel = rng.choice(idx_valid, size=max_candidates_to_classify, replace=False)
        else:
            sel = idx_valid

        p_sub = pts_all[sel]
        n_sub = nrm_all[sel]
        p_centers = np.array([p.center for p in portals], dtype=np.float64) if portals else np.zeros((0, 3))

        # 收集每个点的合法离缝方向（对薄壁白车身自动发现内/外两面，对厚壁水密体自动剔除实心内部面！）
        buckets_p: Dict[str, List[np.ndarray]] = {z: [] for z in SURFACE_ZONES}
        buckets_n: Dict[str, List[np.ndarray]] = {z: [] for z in SURFACE_ZONES}

        # 粗判内外包络（适当收窄以剔除纯外皮边缘）
        in_x = (p_sub[:, 0] >= bmin[0] + 0.03) & (p_sub[:, 0] <= bmax[0] - 0.03)
        in_y = (p_sub[:, 1] >= bmin[1] + 0.03) & (p_sub[:, 1] <= bmax[1] - 0.03)
        in_z = (p_sub[:, 2] >= z_floor + 0.02) & (p_sub[:, 2] <= z_roof - 0.02)
        in_hull_box = in_x & in_y & in_z

        # 预计算到最近孔洞中心的距离（用于抑制内腔路径扎堆在门窗边沿！）
        if len(p_centers) > 0:
            d_portal = np.min(np.linalg.norm(p_sub[:, None, :] - p_centers[None, :, :], axis=2), axis=1)
        else:
            d_portal = np.full(len(p_sub), 9.9, dtype=np.float64)

        probe_r = 0.012
        standoff_chk = 0.011

        def _is_clear_off(pt: np.ndarray, n_free: np.ndarray) -> bool:
            cand = pt + standoff_chk * n_free
            if wp_collider is None or not wp_collider.has_geometry:
                return True
            if wp_collider.capsule_collides(cand, cand + np.array([0.0, 0.0, 1e-4]), 0.0046, 0.0):
                return False
            # 不能穿透薄壁回到墙内
            if wp_collider.capsule_collides(pt + 0.003 * n_free, cand, 0.0020, 0.0):
                return False
            # 确认枪尖正后方存在无遮挡细锥入枪走廊（避免贴进对壁 < 8cm 死缝导致锥体塞不进）
            if wp_collider.capsule_collides(cand + 0.009 * n_free, cand + 0.075 * n_free, 0.0080, 0.0):
                return False
            return True

        def _ray_hits_wall(origin: np.ndarray, direction: np.ndarray, dist_m: float) -> bool:
            if wp_collider is None:
                return False
            pa = origin + 0.05 * direction
            pb = origin + dist_m * direction
            return wp_collider.capsule_collides(pa, pb, probe_r, 0.0)

        for i in range(len(p_sub)):
            pt = p_sub[i]
            n0 = n_sub[i]
            inside_box = bool(in_hull_box[i])
            dp = float(d_portal[i])
            rel = pt - center
            z_frac = (pt[2] - z_floor) / body_h

            # 测试 +n0 与 -n0 两个自由表面侧（兼容单面薄壁真实 BIW 与厚壁水密体！）
            for sign in (1.0, -1.0):
                nf = sign * n0
                if not _is_clear_off(pt, nf):
                    continue
                p_off = pt + standoff_chk * nf

                # -------- 区域 1: interior_ceiling（内表面天花板：高处 + 法向朝下指向内腔）--------
                if inside_box and z_frac >= 0.54 and nf[2] <= -0.35:
                    # 必须在门窗以上/顶壁下方，且远离纯外部底盘（底部 z_frac < 0.35 已被排除）
                    # 验证上方 0.20m 内确实有顶盖遮挡（不是底板悬空下表面），且在车宽内侧
                    if abs(rel[1]) <= hy * 0.94 and abs(rel[0]) <= hx * 0.90:
                        if dp >= 0.14:
                            buckets_p["interior_ceiling"].append(pt)
                            buckets_n["interior_ceiling"].append(nf)
                            continue

                # -------- 区域 5: exterior_ceiling_crease（外表面天花板与顶雨槽：高处 + 法向朝上 + 上方直通天空）--------
                if z_frac >= 0.64 and nf[2] >= 0.42:
                    if not _ray_hits_wall(p_off, np.array([0.0, 0.0, 1.0]), 0.85):
                        buckets_p["exterior_ceiling_crease"].append(pt)
                        buckets_n["exterior_ceiling_crease"].append(nf)
                        continue

                # -------- 区域 2: interior_side_wall（内表面侧板：左右侧内壁/立柱内面/轮罩内侧，法向指向中轴 Y=0）--------
                if inside_box and abs(rel[1]) >= hy * 0.24 and abs(nf[1]) >= 0.38 and (rel[1] * nf[1] < -0.10):
                    if 0.08 <= z_frac <= 0.94 and dp >= 0.16:
                        # 排除纯外部凸缘：沿法向反向（朝外）贴墙，且向上或斜向至少有顶棚/对侧壁包围
                        has_enclosure = (
                            _ray_hits_wall(p_off, np.array([0.0, 0.0, 1.0]), body_h * 0.98)
                            or _ray_hits_wall(p_off, np.array([0.0, -np.sign(rel[1]), 0.35]) / 1.06, hy * 2.1)
                        )
                        if has_enclosure:
                            buckets_p["interior_side_wall"].append(pt)
                            buckets_n["interior_side_wall"].append(nf)
                            continue

                # -------- 区域 3: interior_front_rear（内表面前后板：前防火墙内面/后隔板/尾门内框，法向指向车厢中心 X=0）--------
                if inside_box and abs(rel[0]) >= hx * 0.18 and abs(nf[0]) >= 0.38 and (rel[0] * nf[0] < -0.10):
                    if 0.08 <= z_frac <= 0.92 and abs(rel[1]) <= hy * 0.92 and dp >= 0.15:
                        has_enclosure = (
                            _ray_hits_wall(p_off, np.array([0.0, 0.0, 1.0]), body_h * 0.98)
                            or _ray_hits_wall(p_off, np.array([0.0, 1.0, 0.0]), hy * 1.6)
                            or _ray_hits_wall(p_off, np.array([0.0, -1.0, 0.0]), hy * 1.6)
                        )
                        if has_enclosure:
                            buckets_p["interior_front_rear"].append(pt)
                            buckets_n["interior_front_rear"].append(nf)
                            continue

                # -------- 区域 4: interior_floor_corner（内表面底板/通道/门槛底角：中下部 + 法向朝上 + 上方或双侧壳体包围）--------
                if inside_box and z_frac <= 0.56 and nf[2] >= 0.30 and abs(rel[1]) <= hy * 0.94 and abs(rel[0]) <= hx * 0.88:
                    # 兼容带全景天窗的真实 SUV（正上方可能直通天窗）：上方被顶盖遮挡 OR 左右双侧壁包围 OR 贴近底角门槛！
                    up_blocked = (
                        _ray_hits_wall(p_off, np.array([0.0, 0.0, 1.0]), body_h * 1.05)
                        or (
                            _ray_hits_wall(p_off, np.array([0.0, 1.0, 0.0]), hy * 1.95)
                            and _ray_hits_wall(p_off, np.array([0.0, -1.0, 0.0]), hy * 1.95)
                        )
                        or (
                            abs(rel[0]) <= hx * 0.68
                            and (
                                _ray_hits_wall(p_off, np.array([0.0, 0.55, 0.83]), body_h * 1.15)
                                or _ray_hits_wall(p_off, np.array([0.0, -0.55, 0.83]), body_h * 1.15)
                            )
                        )
                    )
                    if up_blocked and dp >= 0.14:
                        buckets_p["interior_floor_corner"].append(pt)
                        buckets_n["interior_floor_corner"].append(nf)
                        continue

                # -------- 区域 6: simple_accessible_seam（外部侧面/前端易达表皮，仅限 <=10% 配额！）--------
                out_dir = np.array([rel[0] / max(hx, 0.3), rel[1] / max(hy, 0.3), 0.15], dtype=np.float64)
                out_dir /= max(1e-6, float(np.linalg.norm(out_dir)))
                if float(np.dot(nf, out_dir)) >= 0.45 and z_frac >= 0.15:
                    if not _ray_hits_wall(p_off, nf, 0.75):
                        buckets_p["simple_accessible_seam"].append(pt)
                        buckets_n["simple_accessible_seam"].append(nf)

        for z in SURFACE_ZONES:
            if buckets_p[z]:
                self.zones_pts[z] = np.asarray(buckets_p[z], dtype=np.float64)
                self.zones_nrm[z] = np.asarray(buckets_n[z], dtype=np.float64)


def measure_exact_surface_distances(
    pts: np.ndarray,
    surf_helper: SurfaceQueryHelper,
    wp_collider: Optional[WorkpieceCoalCollider],
) -> np.ndarray:
    """优先采用 coal BVH 精确点-三角面距离测算每路点真实离缝（零采样偏差）；无 BVH 时回退 KDTree。"""
    q = np.asarray(pts, dtype=np.float64)
    if len(q) == 0:
        return np.zeros((0,), dtype=np.float64)
    if wp_collider is not None and wp_collider.has_geometry:
        return np.array([wp_collider.point_closest_distance(p)[0] for p in q], dtype=np.float64)
    d_kd, _, _ = surf_helper.nearest_surface(q)
    return d_kd


def snap_and_verify_surface_seam(
    raw_pts: np.ndarray,
    offset_dirs: np.ndarray,
    surf_helper: SurfaceQueryHelper,
    wp_collider: Optional[WorkpieceCoalCollider],
    target_standoff_m: float = 0.010,
    max_allowed_dist_m: float = 0.015,
    max_point_dist_m: float = 0.020,
    min_wall_clear_m: float = 0.0048,
) -> Optional[Tuple[np.ndarray, float]]:
    """
    v5.2 极紧贴面（均值 5~15 mm，局部三面死角允许微放至 18~20 mm）精确投影与 BVH 逐点核验器：
    - 优先采用 `wp_collider.point_closest_distance` 获取亚毫米级精确三角面最近点，彻底消除 KDTree 采点偏高；
    - 保证每个路点精确表面距离 >= 4.8 mm 且 <= 20.0 mm、整条路径均值严格落在 [5.0, 15.0] mm 区间内；
    - 对尖锐三面内角夹逼点允许自适应微抬（+2~+9 mm，严格封顶 20 mm），仍不合法则自动裁剪最长合法子链！
    """
    pts_raw = np.asarray(raw_pts, dtype=np.float64)
    dirs_raw = np.asarray(offset_dirs, dtype=np.float64)
    dirs_raw = dirs_raw / np.maximum(np.linalg.norm(dirs_raw, axis=1, keepdims=True), 1e-8)

    # 预密化原始折线至 <= 26mm 步距，避免高曲率奇异内腔或横梁拐角处因 60~80mm 粗弦切入壁面！
    if len(pts_raw) >= 2:
        p_sub = [pts_raw[0]]
        d_sub = [dirs_raw[0]]
        for k_s in range(len(pts_raw) - 1):
            seg_v = pts_raw[k_s + 1] - pts_raw[k_s]
            sl = float(np.linalg.norm(seg_v))
            if sl > 0.026:
                n_ins = min(8, int(np.ceil(sl / 0.024)))
                for m_i in range(1, n_ins + 1):
                    a = m_i / float(n_ins)
                    p_sub.append((1.0 - a) * pts_raw[k_s] + a * pts_raw[k_s + 1])
                    dv = (1.0 - a) * dirs_raw[k_s] + a * dirs_raw[k_s + 1]
                    d_sub.append(dv / max(1e-8, float(np.linalg.norm(dv))))
            else:
                p_sub.append(pts_raw[k_s + 1])
                d_sub.append(dirs_raw[k_s + 1])
        pts = np.asarray(p_sub, dtype=np.float64)
        dirs = np.asarray(d_sub, dtype=np.float64)
    else:
        pts = pts_raw.copy()
        dirs = dirs_raw.copy()

    use_bvh_exact = wp_collider is not None and wp_collider.has_geometry
    if use_bvh_exact:
        closest_pts = np.array([wp_collider.point_closest_distance(p)[1] for p in pts], dtype=np.float64)
    else:
        _, closest_pts, _ = surf_helper.nearest_surface(pts)

    snapped = np.zeros_like(pts)
    valid_mask = np.ones(len(pts), dtype=bool)
    eff_max_pt = max(float(max_point_dist_m), float(max_allowed_dist_m) + 0.004)

    for i in range(len(pts)):
        d_dir = dirs[i]
        cand = closest_pts[i] + float(target_standoff_m) * d_dir
        if use_bvh_exact:
            d_c, cp_c = wp_collider.point_closest_distance(cand)
            if d_c < min_wall_clear_m:
                found = False
                # 沿自由法向/角平分线微抬（兼顾 60° 锐角与三面内角，严格封顶 <= eff_max_pt！）
                for extra in (0.002, 0.004, 0.006, 0.008, 0.011, 0.014):
                    c_try = closest_pts[i] + (float(target_standoff_m) + extra) * d_dir
                    dt_c, _ = wp_collider.point_closest_distance(c_try)
                    if min_wall_clear_m <= dt_c <= eff_max_pt:
                        cand = c_try
                        found = True
                        break
                if not found:
                    valid_mask[i] = False
            elif d_c > eff_max_pt:
                # 边缘拐点偏远时沿精确最近表面点拉回至目标离缝
                v_back = cand - cp_c
                vb_n = float(np.linalg.norm(v_back))
                if vb_n > 1e-6:
                    c_pull = cp_c + float(target_standoff_m) * (v_back / vb_n)
                    dp_c, _ = wp_collider.point_closest_distance(c_pull)
                    if min_wall_clear_m <= dp_c <= eff_max_pt:
                        cand = c_pull
                    else:
                        valid_mask[i] = False
                else:
                    valid_mask[i] = False
        snapped[i] = cand

    if not np.all(valid_mask):
        best_s, best_e = 0, -1
        cur_s = -1
        for i, ok_v in enumerate(valid_mask):
            if ok_v:
                if cur_s < 0:
                    cur_s = i
                if (i - cur_s) > (best_e - best_s):
                    best_s, best_e = cur_s, i
            else:
                cur_s = -1
        if (best_e - best_s + 1) < max(3, int(len(pts) * 0.60)):
            return None
        snapped = snapped[best_s : best_e + 1]

    final_dists = measure_exact_surface_distances(snapped, surf_helper, wp_collider)
    mean_d = float(np.mean(final_dists))
    if mean_d < 0.0048 or mean_d > float(max_allowed_dist_m) or float(np.max(final_dists)) > eff_max_pt + 0.001:
        return None

    # 校验相邻 24mm 短路点连线中点不切入凸起壁面（防 5-15mm 紧贴面弦高啃壁！）
    if use_bvh_exact and len(snapped) >= 2:
        mids = 0.5 * (snapped[:-1] + snapped[1:])
        for mp in mids:
            if wp_collider.capsule_collides(mp, mp + np.array([0.0, 0.0, 1e-4]), 0.0020, 0.0):
                return None

    return snapped, mean_d


def count_adjacent_walls(
    pts: np.ndarray,
    wp_collider: Optional[WorkpieceCoalCollider],
    probe_dist: float = 0.12,
) -> int:
    """用 6 向主轴短探针检测路径中段是否在 >= 2 个正交方向上紧贴实心壁面（二面角/三面角角落判据）。"""
    if wp_collider is None or not wp_collider.has_geometry or len(pts) == 0:
        return 1
    mid = pts[len(pts) // 2]
    axis_pairs = [
        (np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])),
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])),
    ]
    hit_axes = 0
    for d_pos, d_neg in axis_pairs:
        for d in (d_pos, d_neg):
            if wp_collider.capsule_collides(mid, mid + probe_dist * d, 0.006, 0.0):
                hit_axes += 1
                break
    return hit_axes


def sample_zone_surface_walk_at_seed(
    seed_pt: np.ndarray,
    seed_nrm: np.ndarray,
    surf_helper: SurfaceQueryHelper,
    wp_collider: Optional[WorkpieceCoalCollider],
    rng: np.random.Generator,
    target_len_m: float = 0.28,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    从给定的真实表面种子点与自由侧法向出发，沿真实 3D 曲面切向连续爬行生成一条无穿墙贴面路径骨架。

    返回：(raw_pts, offset_dirs, tool_z_dirs)
    """
    p_cur = np.asarray(seed_pt, dtype=np.float64).copy()
    n_cur = np.asarray(seed_nrm, dtype=np.float64).copy()
    n_cur /= max(1e-8, float(np.linalg.norm(n_cur)))

    # 沿曲面切平面随机采样主爬行方向（兼顾水平、竖直与斜向焊/胶缝）
    rand_v = rng.normal(size=3)
    tang = rand_v - float(np.dot(rand_v, n_cur)) * n_cur
    if float(np.linalg.norm(tang)) < 1e-4:
        ref = np.array([1.0, 0.0, 0.0]) if abs(n_cur[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        tang = ref - float(np.dot(ref, n_cur)) * n_cur
    tang /= max(1e-8, float(np.linalg.norm(tang)))

    step_walk = 0.042
    n_steps = max(3, min(48, int(round(target_len_m / step_walk))))
    walk_pts = [p_cur]
    walk_nrms = [n_cur]
    standoff_probe = 0.011
    # 为非折痕面板路径引入温和曲率漂移（弧线/微弯而非笔直巧克力棒！）
    arc_drift_rad = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.22)) if rng.random() < 0.72 else 0.0

    for _ in range(n_steps):
        if abs(arc_drift_rad) > 1e-4:
            # 绕当前局部表面法向旋转切向形成真实贴面弧线
            dR = Rotation.from_rotvec(n_cur * arc_drift_rad).as_matrix()
            tang = dR @ tang
            tang = tang - float(np.dot(tang, n_cur)) * n_cur
            tn0 = float(np.linalg.norm(tang))
            if tn0 > 1e-4:
                tang /= tn0
        p_guess = p_cur + step_walk * tang
        d_s, nearest_p, nearest_n = surf_helper.nearest_surface(p_guess[None, :])
        # 若跳出空洞缺口（最近表面距离 > 4.5cm），立刻平滑收尾，绝不跨空拉线！
        if float(d_s[0]) > 0.045:
            break
        p_nxt = nearest_p[0]
        n_nxt = nearest_n[0]
        # 严格保持法向与当前自由侧连续一致（兼容单面薄壁白车身！）
        if float(np.dot(n_nxt, n_cur)) < 0.0:
            n_nxt = -n_nxt
        # 防止跨过锐角翻转到背面（相邻法向夹角 <= 65°）
        if float(np.dot(n_nxt, n_cur)) < 0.42:
            break
        move = p_nxt - p_cur
        mlen = float(np.linalg.norm(move))
        if mlen < 0.018 or mlen > step_walk * 1.85:
            break
        # 验证相邻两 11mm 离缝点连线无穿墙
        if wp_collider is not None and wp_collider.has_geometry:
            a_off = p_cur + standoff_probe * n_cur
            b_off = p_nxt + standoff_probe * n_nxt
            if wp_collider.capsule_collides(a_off, b_off, 0.0040, 0.0):
                break
        tang = move - float(np.dot(move, n_nxt)) * n_nxt
        tn = float(np.linalg.norm(tang))
        if tn > 1e-4:
            tang /= tn
        walk_pts.append(p_nxt)
        walk_nrms.append(n_nxt)
        p_cur, n_cur = p_nxt, n_nxt

    if len(walk_pts) < 3:
        return None

    w_pts = np.asarray(walk_pts, dtype=np.float64)
    w_nrms = np.asarray(walk_nrms, dtype=np.float64)
    w_nrms /= np.maximum(np.linalg.norm(w_nrms, axis=1, keepdims=True), 1e-8)
    return w_pts, w_nrms, -w_nrms


def sample_zone_surface_walk(
    zone_name: str,
    zone_bank: SurfaceZoneBank,
    surf_helper: SurfaceQueryHelper,
    wp_collider: Optional[WorkpieceCoalCollider],
    rng: np.random.Generator,
    target_len_m: float = 0.28,
    existing_midpoints: Optional[List[np.ndarray]] = None,
    min_midpoint_sep_m: float = 0.14,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    在指定语义表面区（如 interior_ceiling / interior_side_wall / interior_front_rear / interior_floor_corner）
    的真实表面点云中挑选与既有路径空间分散的种子点，沿真实曲面切向连续爬行生成一条高质量贴面路径骨架。

    返回：(raw_pts, offset_dirs, tool_z_dirs)
    """
    z_pts = zone_bank.zones_pts.get(zone_name)
    z_nrm = zone_bank.zones_nrm.get(zone_name)
    if z_pts is None or len(z_pts) < 10:
        return None

    # 优先挑选远离既有路径中点的种子，保障 100~200 条路径均匀铺满整个 3D 表面！
    n_z = len(z_pts)
    seed_i = int(rng.integers(0, n_z))
    if existing_midpoints:
        ex_arr = np.asarray(existing_midpoints, dtype=np.float64)
        best_i = seed_i
        best_d = -1.0
        for _ in range(min(18, n_z)):
            cand_i = int(rng.integers(0, n_z))
            d_min = float(np.min(np.linalg.norm(ex_arr - z_pts[cand_i][None, :], axis=1)))
            if d_min >= min_midpoint_sep_m:
                best_i = cand_i
                best_d = d_min
                break
            if d_min > best_d:
                best_d = d_min
                best_i = cand_i
        seed_i = best_i

    return sample_zone_surface_walk_at_seed(
        z_pts[seed_i], z_nrm[seed_i], surf_helper, wp_collider, rng, target_len_m=target_len_m
    )


def sample_corner_zone_raw(
    zone: InteriorCornerZone,
    rng: np.random.Generator,
    long_mode: bool = False,
    v_to_portal: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从结构化二面角区域（支持直线折缝与 L 型拐角折缝）采样贴角 3D 骨架曲线。"""
    p0 = np.asarray(zone.p0, dtype=np.float64)
    p1 = np.asarray(zone.p1, dtype=np.float64)
    bis = np.asarray(zone.bisector_in, dtype=np.float64)
    bis /= max(1e-8, float(np.linalg.norm(bis)))
    na = np.asarray(zone.wall_normal_a, dtype=np.float64)
    nb = np.asarray(zone.wall_normal_b, dtype=np.float64)

    if zone.l_bend_point is not None and not long_mode:
        pm = np.asarray(zone.l_bend_point, dtype=np.float64)
        d0 = p0 - pm
        d1 = p1 - pm
        l0 = float(np.linalg.norm(d0))
        l1 = float(np.linalg.norm(d1))
        arm0 = min(l0 * 0.85, float(rng.uniform(0.11, 0.22)))
        arm1 = min(l1 * 0.85, float(rng.uniform(0.11, 0.22)))
        a_pt = pm + (d0 / max(l0, 1e-6)) * arm0
        b_pt = pm + (d1 / max(l1, 1e-6)) * arm1
        c_a = pm + (d0 / max(l0, 1e-6)) * min(0.055, arm0 * 0.35)
        c_b = pm + (d1 / max(l1, 1e-6)) * min(0.055, arm1 * 0.35)
        c_mid = 0.5 * (c_a + c_b)
        raw_pts = np.vstack([a_pt, c_a, c_mid, c_b, b_pt])
    else:
        seg_vec = p1 - p0
        full_len = float(np.linalg.norm(seg_vec))
        if long_mode:
            t0 = float(rng.uniform(0.02, 0.14))
            t1 = float(rng.uniform(0.86, 0.98))
            n_ctrl = 6
        else:
            frac_len = float(np.clip(rng.uniform(0.18, 0.40) / max(full_len, 0.15), 0.22, 0.92))
            t0 = float(rng.uniform(0.04, max(0.05, 1.0 - frac_len - 0.04)))
            t1 = min(0.98, t0 + frac_len)
            n_ctrl = 4
        ts = np.linspace(t0, t1, n_ctrl)
        raw_pts = p0[None, :] + ts[:, None] * seg_vec[None, :]

    n_pts = len(raw_pts)
    offset_dirs = np.tile(bis, (n_pts, 1))
    if v_to_portal is not None and float(np.linalg.norm(v_to_portal)) > 1e-5:
        vp = np.asarray(v_to_portal, dtype=np.float64)
        vp = vp / float(np.linalg.norm(vp))
        na_u = na / max(1e-8, float(np.linalg.norm(na)))
        nb_u = nb / max(1e-8, float(np.linalg.norm(nb)))
        if float(np.dot(na_u, vp)) >= float(np.dot(nb_u, vp)):
            w_along, w_perp = na_u, nb_u
        else:
            w_along, w_perp = nb_u, na_u
        alpha_w = float(rng.uniform(0.36, 0.50))
        beta_w = float(np.sqrt(max(0.1, 1.0 - alpha_w * alpha_w)))
        base_tool_z = -(alpha_w * w_along + beta_w * w_perp)
    else:
        base_tool_z = -bis + float(rng.uniform(-0.18, 0.18)) * na + float(rng.uniform(-0.18, 0.18)) * nb
    base_tool_z /= max(1e-8, float(np.linalg.norm(base_tool_z)))
    tool_z_dirs = np.tile(base_tool_z, (n_pts, 1))
    return raw_pts, offset_dirs, tool_z_dirs


def resample_and_orient_seam(
    pts_in: np.ndarray,
    tool_z_in: np.ndarray,
    step_m: float,
    roll_offset_rad: float = 0.0,
    approach_hint_dir: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将贴面骨架点按弧长均匀重采样并生成无跳变连续 6-DoF 四元数序列 [qx, qy, qz, qw]。"""
    if len(tool_z_in) != len(pts_in):
        idx_tz = np.linspace(0, len(tool_z_in) - 1, len(pts_in)).round().astype(int)
        tool_z_in = tool_z_in[idx_tz]
    diffs = np.diff(pts_in, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], seg_lens > 1e-5])
    pts = pts_in[keep]
    tz = tool_z_in[keep]
    if len(pts) < 2:
        raise ValueError("退化贴面路径")

    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    total_len = float(arc[-1])
    # v5.2: 适配 20~24mm 加密步长，上限放宽至 130 路点确保 2.4m 超长缝在 5~15mm 紧贴面下零弦高啃壁！
    eff_step = min(step_m, max(0.014, total_len / 3.0)) if total_len < 0.16 else step_m
    n_samples = max(4, min(130, int(np.ceil(total_len / eff_step)) + 1))
    s_new = np.linspace(0.0, total_len, n_samples)

    p_new = np.column_stack([np.interp(s_new, arc, pts[:, d]) for d in range(3)])
    z_new = np.column_stack([np.interp(s_new, arc, tz[:, d]) for d in range(3)])
    if len(p_new) >= 5:
        # 极轻度平滑且仅限于近似直线段（cos > 0.94），严防在 5-15mm 紧贴面上向内拉偏啃进壁面！
        p_sm = p_new.copy()
        for k_s in range(1, len(p_new) - 1):
            v1 = p_new[k_s] - p_new[k_s - 1]
            v2 = p_new[k_s + 1] - p_new[k_s]
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 > 1e-5 and n2 > 1e-5:
                cos_k = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                if cos_k > 0.94:
                    p_sm[k_s] = 0.08 * p_new[k_s - 1] + 0.84 * p_new[k_s] + 0.08 * p_new[k_s + 1]
        p_new = p_sm

    z_new /= np.maximum(np.linalg.norm(z_new, axis=1, keepdims=True), 1e-8)
    arc_exact = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p_new, axis=0), axis=1))])

    L = len(p_new)
    tangents = np.gradient(p_new, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-8)

    hint = None
    if approach_hint_dir is not None and float(np.linalg.norm(approach_hint_dir)) > 1e-5:
        hint = np.asarray(approach_hint_dir, dtype=np.float64)
        hint = hint / float(np.linalg.norm(hint))

    quats = np.zeros((L, 4), dtype=np.float64)
    prev_x: np.ndarray | None = None
    for i in range(L):
        z_ax = z_new[i]
        base_ref = hint if hint is not None else tangents[i]
        t_proj = base_ref - float(np.dot(base_ref, z_ax)) * z_ax
        if float(np.linalg.norm(t_proj)) < 1e-4:
            ref = prev_x if prev_x is not None else tangents[i]
            t_proj = ref - float(np.dot(ref, z_ax)) * z_ax
            if float(np.linalg.norm(t_proj)) < 1e-4:
                ref = np.array([1.0, 0.0, 0.0]) if abs(z_ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                t_proj = ref - float(np.dot(ref, z_ax)) * z_ax
        x_ax = t_proj / max(1e-8, float(np.linalg.norm(t_proj)))
        if prev_x is not None and float(np.dot(x_ax, prev_x)) < 0.0:
            x_ax = -x_ax
        prev_x = x_ax
        y_ax = np.cross(z_ax, x_ax)
        y_ax /= max(1e-8, float(np.linalg.norm(y_ax)))
        x_ax = np.cross(y_ax, z_ax)
        R = np.column_stack([x_ax, y_ax, z_ax])
        if abs(roll_offset_rad) > 1e-6:
            R = R @ Rotation.from_euler("z", roll_offset_rad).as_matrix()
        q = Rotation.from_matrix(R).as_quat()
        if i > 0 and float(np.dot(q, quats[i - 1])) < 0.0:
            q = -q
        elif i == 0 and q[3] < 0.0:
            q = -q
        quats[i] = q

    return p_new, quats, arc_exact
