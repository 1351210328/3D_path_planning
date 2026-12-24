"""
MP3D-Synth v5.2 工业级板件接缝识别、随形轨迹生成与胶路全局优化引擎（Panel-Seam Conformal Sealing Engine）。

精准响应涂胶/焊装真机工站的高标准接缝胶路约束（专门服务 Phase-0 强制接缝路径，彻底告别粗体素游走导致的“歪七扭八”与漂离接缝问题）：
1. **板件分割与相邻板件边界/距离/搭接关系识别**：
   - 基于焊接容差（3mm）的对偶面法向连续区域生长（`segment_mesh_panels`），自动将任意 3D 工件
     （真实冲压薄壁白车身 / 程序化白车身 / 工业多腔体 / 高频折肋奇异体）分割为连贯结构板件；
   - 同步提取三类真实接缝来源：
     (a) **相邻板件角接边界**：严格按同一板件对 `(Pa, Pb)` 沿真实三角网交线追踪，绝不中途漂移到板件正中央；
     (b) **非焊接板件搭接缝（Lap Joint）与 T/L 法兰接缝**：检测板件自由边到相邻板件的距离（`<= 18mm`）与法向搭接关系，
         同时通过无邻板空洞门控自动剔除悬空门窗洞沿；
     (c) **光顺倒角壳体解析交线 + 内凹曲率脊中心线**：将显式注册的结构交线沿真实表面投影随形起伏（自动翻越地板横梁），
         并在光滑奇异体中提取内凹锐角折谷脊线。
2. **随形精确轨迹生成（Conformal Straightening & Height-Normal Following）**：
   - 先检测并锁死真实结构折角顶点（如 90° 防火墙角、地板横梁台阶），再对折角间的连续段沿板面侧向执行双边光滑规整
     （彻底消除三角网锯齿摆动），同时忠实保留沿局部表面法向的高度起伏（`随板面起伏`）；
   - 以精确 BVH `point_closest_distance` 亚毫米级重投影至真实接缝表面，按平滑二面角角平分法向偏置至 `5~15mm`（三面死角 `<=20mm`）。
3. **胶路全局优化（合并连续接缝 + 过滤孤立短路径 + 左右对称性补全 + 局部遮挡裁剪）**：
   - 合并同轴/连续微断缝（`gap <= 110mm` 且切向/法向连续、桥接贴面无悬空）；
   - 过滤孤立噪声短片段（`< 0.24m`）与平行双边重影；
   - 自动检测工件左右（`Y <-> -Y`）对称性，对单侧缺失的高置信板件接缝执行精确镜像与 BVH 重吸附补全；
   - 基于锥体入枪走廊与门窗通视性的局部遮挡检测，自动裁除不可达死胡同端头。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ..schema import InteriorCornerZone, PortalSpec
from ..witness.collision import WorkpieceCoalCollider
from .surface_seams import (
    INTERIOR_ZONES,
    SURFACE_ZONES,
    SurfaceQueryHelper,
    measure_exact_surface_distances,
    snap_and_verify_surface_seam,
)


@dataclass
class OptimizedPanelSeam:
    """经过板件边界识别、随形拟合、合并去重、对称补全与局部遮挡校验的高质量接缝胶路。"""

    positions: np.ndarray        # (K, 3) 已按 5-15mm 精确贴面偏置的胶路空间坐标
    offset_dirs: np.ndarray      # (K, 3) 指向自由空域的平滑二面角平分/面板法向
    tool_z_dirs: np.ndarray      # (K, 3) 指向接缝的平滑喷嘴轴向（=-offset_dirs）
    zone: str                    # 六大语义区之一
    seam_kind: str               # "panel_corner" | "panel_lap" | "registered_conformal" | "concave_valley"
    concave_angle_deg: float     # 实测内凹二面角（°）
    lap_gap_mm: float            # 搭接缝板间实测间距（mm，角接缝为 0）
    is_bilateral_paired: bool    # 是否经左右对称校验配对/补全
    surface_dist_m: float        # BVH 实测平均贴面距离（m）


def _is_on_open_portal_rim(pt: np.ndarray, portals: List[PortalSpec]) -> bool:
    """判断点是否处于悬空门窗/洞口边缘带。"""
    for p in portals:
        pc = np.asarray(p.center, dtype=np.float64)
        pu = np.asarray(p.tangent_u, dtype=np.float64)
        pv = np.asarray(p.tangent_v, dtype=np.float64)
        pn = np.asarray(p.entry_normal, dtype=np.float64)
        pu /= max(1e-8, float(np.linalg.norm(pu)))
        pv /= max(1e-8, float(np.linalg.norm(pv)))
        pn /= max(1e-8, float(np.linalg.norm(pn)))
        rel = pt - pc
        ln = abs(float(np.dot(rel, pn)))
        wt_h = max(0.055, 0.5 * float(p.wall_thickness))
        if ln > wt_h + 0.045:
            continue
        lu = abs(float(np.dot(rel, pu)))
        lv = abs(float(np.dot(rel, pv)))
        hw = 0.5 * float(p.width)
        hh = 0.5 * float(p.height)
        d_2d = (float(np.hypot(lu, lv)) - max(hw, hh)) if p.shape == "circle" else max(lu - hw, lv - hh)
        if -0.055 <= d_2d <= 0.068:
            return True
    return False


def _probe_concave_dihedral_fast(
    pt: np.ndarray,
    nf: np.ndarray,
    wp_collider: Optional[WorkpieceCoalCollider],
) -> Tuple[bool, float]:
    """法向免疫切平面双向射线内凹二面角校验（精确判别真实内凹夹角 vs 平面/外凸角）。"""
    if wp_collider is None or not wp_collider.has_geometry:
        return True, 90.0
    s_off = 0.036
    p_off = pt + s_off * nf
    if wp_collider.capsule_collides(p_off, p_off + np.array([0.0, 0.0, 1e-4]), 0.008, 0.0):
        s_off = 0.020
        p_off = pt + s_off * nf
    ref = np.array([0.0, 0.0, 1.0]) if abs(nf[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(ref, nf)
    t1 /= max(1e-8, float(np.linalg.norm(t1)))
    t2 = np.cross(nf, t1)

    best_ang = 180.0
    found = False
    r_pr = 0.010
    d_max = 0.105
    for ca, sa in ((1.0, 0.0), (0.0, 1.0), (0.70710678, 0.70710678), (0.70710678, -0.70710678)):
        u = ca * t1 + sa * t2
        if not wp_collider.capsule_collides(p_off + 0.014 * u, p_off + d_max * u, r_pr, 0.0):
            continue
        if not wp_collider.capsule_collides(p_off - 0.014 * u, p_off - d_max * u, r_pr, 0.0):
            continue
        found = True
        d_pos = 0.088
        if wp_collider.capsule_collides(p_off + 0.014 * u, p_off + 0.038 * u, r_pr, 0.0):
            d_pos = 0.028
        elif wp_collider.capsule_collides(p_off + 0.014 * u, p_off + 0.062 * u, r_pr, 0.0):
            d_pos = 0.050
        d_neg = 0.088
        if wp_collider.capsule_collides(p_off - 0.014 * u, p_off - 0.038 * u, r_pr, 0.0):
            d_neg = 0.028
        elif wp_collider.capsule_collides(p_off - 0.014 * u, p_off - 0.062 * u, r_pr, 0.0):
            d_neg = 0.050
        ang = float(np.rad2deg(np.arctan(d_pos / s_off) + np.arctan(d_neg / s_off)))
        if ang < best_ang:
            best_ang = ang
            if best_ang <= 86.0:
                break
    return found, best_ang


def _classify_point_zone(
    pt: np.ndarray,
    nf: np.ndarray,
    body_min: np.ndarray,
    body_max: np.ndarray,
) -> str:
    """将内腔接缝点按空间高度与自由法向归入六大语义区中的对应内腔区。"""
    cen = 0.5 * (body_min + body_max)
    ext = np.maximum(body_max - body_min, 0.30)
    z_frac = (pt[2] - body_min[2]) / ext[2]
    rel = pt - cen
    if z_frac >= 0.56 and nf[2] <= -0.22:
        return "interior_ceiling"
    if z_frac <= 0.48 and nf[2] >= 0.22:
        return "interior_floor_corner"
    if abs(rel[0]) / (0.5 * ext[0]) >= abs(rel[1]) / (0.5 * ext[1]) and abs(nf[0]) >= 0.25:
        return "interior_front_rear"
    return "interior_side_wall"


def _chain_edge_list(
    edges: np.ndarray,
    V: np.ndarray,
    min_chain_len_m: float = 0.14,
) -> List[np.ndarray]:
    """
    将一组属于同一板件对 `(Pa, Pb)` 的无向网格边精确串接为无分叉有序折线链（严格不跳离板件交线！）。

    在 T 型/三面交汇节点处自动沿最小偏转角延续直行，并在锐拐角处保持精确顶点坐标。
    """
    if len(edges) < 1:
        return []
    adj: Dict[int, List[int]] = {}
    for u, v in edges.tolist():
        if u == v:
            continue
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

    used_edges: set = set()

    def _ekey(a: int, b: int) -> Tuple[int, int]:
        return (a, b) if a < b else (b, a)

    # 优先从端点（度=1）或拐角汇交点（度>=3）起链，避免把长直边从中间劈断！
    start_nodes = [n for n, nbs in adj.items() if len(nbs) != 2] + [n for n, nbs in adj.items() if len(nbs) == 2]
    chains: List[np.ndarray] = []

    for s_node in start_nodes:
        for nxt0 in adj[s_node]:
            ek0 = _ekey(s_node, nxt0)
            if ek0 in used_edges:
                continue
            used_edges.add(ek0)
            chain_ids = [s_node, nxt0]
            prev_n = s_node
            cur_n = nxt0
            while True:
                p_prev = V[prev_n]
                p_cur = V[cur_n]
                d_cur = p_cur - p_prev
                dn = float(np.linalg.norm(d_cur))
                d_u = d_cur / max(dn, 1e-8)

                best_nb = -1
                best_cos = -2.0
                for cand in adj[cur_n]:
                    if cand == prev_n or _ekey(cur_n, cand) in used_edges:
                        continue
                    v_c = V[cand] - p_cur
                    vn = float(np.linalg.norm(v_c))
                    if vn < 1e-6:
                        continue
                    c_val = float(np.dot(v_c / vn, d_u))
                    if c_val > best_cos:
                        best_cos = c_val
                        best_nb = cand
                # 仅在明显折返（cos < -0.35）或无未访问边时停链，90° 真实板件拐角保持连续！
                if best_nb < 0 or best_cos < -0.35:
                    break
                if best_nb in chain_ids:
                    break
                used_edges.add(_ekey(cur_n, best_nb))
                chain_ids.append(best_nb)
                prev_n = cur_n
                cur_n = best_nb

            if len(chain_ids) >= 2:
                pts = V[np.asarray(chain_ids, dtype=np.int64)]
                arc = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
                if arc >= min_chain_len_m:
                    chains.append(pts)
    return chains


def _regularize_conformal_seam(
    pts_in: np.ndarray,
    nrms_in: np.ndarray,
    step_m: float = 0.024,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    保角随形双边规整器（Corner-Preserving Conformal Regularizer）：
    1. 先按统一 20mm 步长重采样，定位所有真实结构折角（60mm 弦窗转角 >= 36°，如防火墙 90° 角与横梁台阶）并锁死；
    2. 对相邻锁死拐角之间的连续接缝段，将位移分解为：
       - **板面侧向摆动**（垂直于切向与法向，即导致视觉“歪七扭八”的三角网锯齿）：强抑制（权重 0.72，高斯平滑窗口 7 点）；
       - **板面法向高度起伏**（沿局部面板法向，如地板横梁/冲压筋起伏）：温和保真（权重 0.22，随板面起伏不削平！）。
    3. 同步对自由法向做高斯平滑，使机器人手腕沿板面连续顺滑转枪。
    """
    pts = np.asarray(pts_in, dtype=np.float64)
    nrms = np.asarray(nrms_in, dtype=np.float64)
    if len(pts) < 2:
        return pts, nrms

    # 1. 去重并按 20mm 均匀重采样
    diffs = np.diff(pts, axis=0)
    sl = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], sl > 1e-5])
    pts = pts[keep]
    nrms = nrms[keep]
    if len(pts) < 2:
        return pts, nrms
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    tot = float(arc[-1])
    if tot < 0.06:
        return pts, nrms
    n_s = max(4, min(140, int(round(tot / min(step_m, 0.022))) + 1))
    s_u = np.linspace(0.0, tot, n_s)
    p_u = np.column_stack([np.interp(s_u, arc, pts[:, d]) for d in range(3)])
    n_u = np.column_stack([np.interp(s_u, arc, nrms[:, d]) for d in range(3)])
    n_u /= np.maximum(np.linalg.norm(n_u, axis=1, keepdims=True), 1e-8)

    L = len(p_u)
    if L < 5:
        return p_u, n_u

    # 2. 140mm 宏观弦窗 + 局部转角 NMS 检测真实结构折角（彻底杜绝将 40-80mm 网格锯齿波峰误锁为拐角，同时牢牢锁死真 90° 拐角！）
    ds_u = tot / max(1, L - 1)
    k_win = max(3, min(8, int(round(0.140 / max(ds_u, 0.015)))))
    locked = np.zeros(L, dtype=bool)
    locked[0] = True
    locked[-1] = True
    cos_corner = float(np.cos(np.deg2rad(38.0)))
    if L > 2 * k_win + 1:
        # 先在临时低通骨架上测宏观转向，确保高频锯齿波峰绝不会触发误锁！
        p_macro = p_u.copy()
        for _ in range(4):
            p_m_nxt = p_macro.copy()
            p_m_nxt[1:-1] = 0.25 * p_macro[:-2] + 0.50 * p_macro[1:-1] + 0.25 * p_macro[2:]
            p_macro = p_m_nxt

        turn_cos = np.ones(L, dtype=np.float64)
        for i in range(k_win, L - k_win):
            v1 = p_macro[i] - p_macro[i - k_win]
            v2 = p_macro[i + k_win] - p_macro[i]
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 > 0.06 and n2 > 0.06:
                turn_cos[i] = float(np.dot(v1, v2) / (n1 * n2))

        # 局部转角非极大值抑制（每个真拐角 120mm 邻域仅锁最尖锐的 1 个折点）
        for i in range(k_win, L - k_win):
            if turn_cos[i] < cos_corner:
                lo_n = max(k_win, i - k_win // 2)
                hi_n = min(L - k_win, i + k_win // 2 + 1)
                if turn_cos[i] <= float(np.min(turn_cos[lo_n:hi_n])) + 1e-6:
                    locked[i] = True

    # 3. 各向异性随形双边平滑（6 轮强滤侧向蛇形抖动 0.88，极温和保真板面法向起伏 0.16！）
    w_gauss = np.array([0.08, 0.15, 0.18, 0.18, 0.18, 0.15, 0.08], dtype=np.float64)
    half_w = len(w_gauss) // 2
    p_cur = p_u.copy()
    for _ in range(6):
        p_nxt = p_cur.copy()
        for i in range(1, L - 1):
            if locked[i]:
                continue
            # 切向用宽 2 步估计（防止切向被高频锯齿带偏！）、板面法向、板面侧向三正交基
            tang = p_cur[min(L - 1, i + 2)] - p_cur[max(0, i - 2)]
            tn = float(np.linalg.norm(tang))
            if tn < 1e-6:
                continue
            tang /= tn
            nrm = n_u[i]
            lat = np.cross(tang, nrm)
            ln = float(np.linalg.norm(lat))
            if ln < 1e-5:
                continue
            lat /= ln
            nrm_orth = np.cross(lat, tang)
            nrm_orth /= max(1e-8, float(np.linalg.norm(nrm_orth)))

            # 在不跨越锁死拐角的局部窗口内计算加权平均目标点
            w_sum = 0.0
            p_avg = np.zeros(3, dtype=np.float64)
            for off in range(-half_w, half_w + 1):
                j = i + off
                if j < 0 or j >= L:
                    continue
                if off < 0 and np.any(locked[j + 1 : i]):
                    continue
                if off > 0 and np.any(locked[i + 1 : j]):
                    continue
                wj = w_gauss[off + half_w]
                p_avg += wj * p_cur[j]
                w_sum += wj
            if w_sum <= 1e-6:
                continue
            delta = (p_avg / w_sum) - p_cur[i]
            d_lat = float(np.dot(delta, lat))
            d_nrm = float(np.dot(delta, nrm_orth))
            d_tan = float(np.dot(delta, tang))
            # 强拉直侧向蛇形抖动（0.88），温和随形保留法向高度起伏（0.16）！
            p_nxt[i] = p_cur[i] + 0.88 * d_lat * lat + 0.16 * d_nrm * nrm_orth + 0.30 * d_tan * tang
        p_cur = p_nxt

    # 4. 沿弧长柔和匀化法向（防手腕抖动）
    n_cur = n_u.copy()
    for _ in range(3):
        n_nxt = n_cur.copy()
        for i in range(1, L - 1):
            if locked[i]:
                n_nxt[i] = 0.15 * n_cur[i - 1] + 0.70 * n_cur[i] + 0.15 * n_cur[i + 1]
            else:
                n_nxt[i] = 0.24 * n_cur[i - 1] + 0.52 * n_cur[i] + 0.24 * n_cur[i + 1]
        n_nxt /= np.maximum(np.linalg.norm(n_nxt, axis=1, keepdims=True), 1e-8)
        n_cur = n_nxt

    return p_cur, n_cur


def _trim_occluded_sections(
    pts: np.ndarray,
    nrms: np.ndarray,
    wp_collider: Optional[WorkpieceCoalCollider],
    portals: List[PortalSpec],
    min_keep_len_m: float = 0.20,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    局部遮挡与圆锥入枪可达性裁剪（Local Occlusion & Cone-Approach Clearance Check）：
    逐点校验圆锥/三角锥枪尖沿自由法向（及 ±22° 微倾入枪角）是否存在无碰撞进枪净空；
    自动裁掉钻入密闭夹层或被横梁严密遮挡的死胡同端头，仅保留最长连续无遮挡胶路段！
    """
    if len(pts) < 4:
        return None
    if wp_collider is None or not wp_collider.has_geometry:
        return pts, nrms

    n_pts = len(pts)
    ok_mask = np.zeros(n_pts, dtype=bool)
    p_centers = [np.asarray(p.center, dtype=np.float64) for p in portals]

    for i in range(n_pts):
        p = pts[i]
        nf = nrms[i]
        # 1) 优先检测沿二面角自由法向的 95mm 细锥体净空走廊
        if not wp_collider.capsule_collides(p + 0.009 * nf, p + 0.095 * nf, 0.011, 0.0):
            ok_mask[i] = True
            continue
        # 2) 若正法向有局部加强筋微挡，测试 4 组 ±22° 微斜角或望向最近门窗口的无碰入枪通道
        ref = np.array([0.0, 0.0, 1.0]) if abs(nf[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        t1 = np.cross(ref, nf)
        t1 /= max(1e-8, float(np.linalg.norm(t1)))
        t2 = np.cross(nf, t1)
        passed_tilt = False
        for d_try in (
            0.92 * nf + 0.38 * t1,
            0.92 * nf - 0.38 * t1,
            0.92 * nf + 0.38 * t2,
            0.92 * nf - 0.38 * t2,
        ):
            du = d_try / max(1e-8, float(np.linalg.norm(d_try)))
            if not wp_collider.capsule_collides(p + 0.009 * du, p + 0.090 * du, 0.010, 0.0):
                passed_tilt = True
                break
        if not passed_tilt and p_centers:
            # 检测朝向最近孔洞方向是否存在无碰入枪小段
            nearest_pc = min(p_centers, key=lambda pc: float(np.linalg.norm(pc - p)))
            v_p = nearest_pc - p
            vn = float(np.linalg.norm(v_p))
            if vn > 0.12:
                du = v_p / vn
                if float(np.dot(du, nf)) > 0.15 and not wp_collider.capsule_collides(p + 0.010 * du, p + 0.095 * du, 0.010, 0.0):
                    passed_tilt = True
        ok_mask[i] = passed_tilt

    # 取最长连续无遮挡子段
    best_s, best_e = 0, -1
    cur_s = -1
    for i, v_ok in enumerate(ok_mask):
        if v_ok:
            if cur_s < 0:
                cur_s = i
            if (i - cur_s) > (best_e - best_s):
                best_s, best_e = cur_s, i
        else:
            cur_s = -1

    if (best_e - best_s + 1) < 4:
        return None
    sub_p = pts[best_s : best_e + 1]
    sub_n = nrms[best_s : best_e + 1]
    arc_len = float(np.sum(np.linalg.norm(np.diff(sub_p, axis=0), axis=1)))
    if arc_len < min_keep_len_m:
        return None
    return sub_p, sub_n


def _check_no_self_folding(pts: np.ndarray, min_nonadj_dist_m: float = 0.042) -> bool:
    """严格防回文折返/自相交安全阀：任意索引差 >= 4 的路点间距必须 >= 42mm。"""
    if len(pts) < 6:
        return True
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    idx = np.arange(len(pts))
    far = np.abs(idx[:, None] - idx[None, :]) >= 4
    return not bool(np.any(dmat[far] < min_nonadj_dist_m))


def _merge_continuous_seams(
    seams: List[Tuple[np.ndarray, np.ndarray, str, str, float, float]],
    surf_helper: SurfaceQueryHelper,
    wp_collider: Optional[WorkpieceCoalCollider],
    max_gap_m: float = 0.115,
    max_merged_len_m: float = 2.35,
) -> List[Tuple[np.ndarray, np.ndarray, str, str, float, float]]:
    """
    合并连续板件接缝（Collinear & Corner-Continuous Seam Merger）：
    自动跨越板件上的排水小孔、横梁局部切口或三角网微断缝（<= 115mm），将同走势连续胶路合并为完整长缝！
    """
    if len(seams) < 2:
        return list(seams)

    work = [
        [p.copy(), n.copy(), z, kind, ang, lap, idx_w]
        for idx_w, (p, n, z, kind, ang, lap) in enumerate(seams)
    ]
    next_uid = len(work)
    rejected_pairs: set = set()

    def _endpoint_tangent(pts: np.ndarray, at_end: bool) -> np.ndarray:
        k = min(3, len(pts) - 1)
        v = (pts[-1] - pts[-1 - k]) if at_end else (pts[0] - pts[k])
        vn = float(np.linalg.norm(v))
        return (v / vn) if vn > 1e-6 else np.array([1.0, 0.0, 0.0])

    merged_any = True
    while merged_any and len(work) >= 2:
        merged_any = False
        best_pair = None
        best_score = 1e9

        for i in range(len(work)):
            pi, ni, uid_i = work[i][0], work[i][1], work[i][6]
            li = float(np.sum(np.linalg.norm(np.diff(pi, axis=0), axis=1)))
            if li >= max_merged_len_m * 0.96:
                continue
            for j in range(i + 1, len(work)):
                uid_j = work[j][6]
                pkey = (uid_i, uid_j) if uid_i < uid_j else (uid_j, uid_i)
                if pkey in rejected_pairs:
                    continue
                pj, nj = work[j][0], work[j][1]
                lj = float(np.sum(np.linalg.norm(np.diff(pj, axis=0), axis=1)))
                if li + lj + max_gap_m > max_merged_len_m:
                    continue

                # 枚举 4 种端对端拼接方向：(flip_i, flip_j) 使拼接点为 i_end -> j_start
                combos = [
                    (False, False, pi[-1], pj[0], _endpoint_tangent(pi, True), -_endpoint_tangent(pj, False), ni[-1], nj[0]),
                    (False, True,  pi[-1], pj[-1], _endpoint_tangent(pi, True), -_endpoint_tangent(pj, True), ni[-1], nj[-1]),
                    (True,  False, pi[0],  pj[0],  _endpoint_tangent(pi, False), -_endpoint_tangent(pj, False), ni[0], nj[0]),
                    (True,  True,  pi[0],  pj[-1], _endpoint_tangent(pi, False), -_endpoint_tangent(pj, True), ni[0], nj[-1]),
                ]
                for fi, fj, pa, pb, ta_out, tb_in, na_e, nb_s in combos:
                    gap = float(np.linalg.norm(pb - pa))
                    if gap > max_gap_m:
                        continue
                    ndot = float(np.dot(na_e, nb_s))
                    if ndot < 0.45:
                        continue
                    tdot = float(np.dot(ta_out, tb_in))
                    if gap > 0.015:
                        b_dir = (pb - pa) / gap
                        align_a = float(np.dot(ta_out, b_dir))
                        align_b = float(np.dot(b_dir, tb_in))
                        collinear_ok = (tdot >= 0.68) and (align_a >= 0.62) and (align_b >= 0.62)
                        corner_ok = (gap <= 0.055) and (tdot >= -0.15) and (work[i][2] == work[j][2])
                    else:
                        collinear_ok = tdot >= 0.45
                        corner_ok = (tdot >= -0.15) and (work[i][2] == work[j][2])
                    if not (collinear_ok or corner_ok):
                        continue

                    sc = gap - 0.03 * tdot
                    if sc < best_score:
                        best_score = sc
                        best_pair = (i, j, fi, fj, gap, pkey)

        if best_pair is not None:
            i, j, fi, fj, gap, pkey = best_pair
            pi = work[i][0][::-1] if fi else work[i][0]
            ni = work[i][1][::-1] if fi else work[i][1]
            pj = work[j][0][::-1] if fj else work[j][0]
            nj = work[j][1][::-1] if fj else work[j][1]

            # 校验桥接段贴面且不穿墙
            bridge_ok = True
            bridge_p_list: List[np.ndarray] = []
            bridge_n_list: List[np.ndarray] = []
            if gap > 0.024:
                n_b = max(2, int(np.ceil(gap / 0.022)))
                ts = np.linspace(0.0, 1.0, n_b + 1)[1:-1]
                for a in ts:
                    pm = (1.0 - a) * pi[-1] + a * pj[0]
                    nm = (1.0 - a) * ni[-1] + a * nj[0]
                    nm /= max(1e-8, float(np.linalg.norm(nm)))
                    if wp_collider is not None and wp_collider.has_geometry:
                        dm, _ = wp_collider.point_closest_distance(pm)
                        if dm < 0.0040 or dm > 0.024:
                            bridge_ok = False
                            break
                    bridge_p_list.append(pm)
                    bridge_n_list.append(nm)
            if bridge_ok:
                parts_p = [pi] + ([np.asarray(bridge_p_list)] if bridge_p_list else []) + [pj[1:] if gap < 0.012 else pj]
                parts_n = [ni] + ([np.asarray(bridge_n_list)] if bridge_n_list else []) + [nj[1:] if gap < 0.012 else nj]
                comb_p = np.vstack(parts_p)
                comb_n = np.vstack(parts_n)
                if _check_no_self_folding(comb_p):
                    work[i][0] = comb_p
                    work[i][1] = comb_n
                    work[i][4] = min(work[i][4], work[j][4])
                    work[i][5] = max(work[i][5], work[j][5])
                    work[i][6] = next_uid
                    next_uid += 1
                    work.pop(j)
                    merged_any = True
                else:
                    rejected_pairs.add(pkey)
                    merged_any = True
            else:
                rejected_pairs.add(pkey)
                merged_any = True

    return [(w[0], w[1], w[2], w[3], w[4], w[5]) for w in work]


def _check_workpiece_bilateral_symmetry(
    surf_helper: SurfaceQueryHelper,
    y_mid: float,
    rng: np.random.Generator,
) -> bool:
    """自动检测工件是否具备左右（Y <-> 2*y_mid - Y）对称构型（真实/程序化汽车与工业多腔均为 True）。"""
    if surf_helper.tree is None or len(surf_helper.surf_pts) < 200:
        return False
    n_s = min(1400, len(surf_helper.surf_pts))
    idx = rng.choice(len(surf_helper.surf_pts), size=n_s, replace=False)
    pts = surf_helper.surf_pts[idx]
    mir = pts.copy()
    mir[:, 1] = 2.0 * y_mid - mir[:, 1]
    d_mir, _ = surf_helper.tree.query(mir)
    return float(np.median(d_mir)) < 0.048


def _project_registered_corner_conformal(
    cz: InteriorCornerZone,
    wp_collider: Optional[WorkpieceCoalCollider],
    surf_helper: SurfaceQueryHelper,
    step_m: float = 0.022,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    将显式注册的板件交线（如地板-门槛纵线、车顶内边梁）沿真实工件表面做随形采样：
    不再拉成穿过地板横梁的死直线，而是逐 22mm 探测真实底板高度/内角起伏，使其完美翻越横向加强梁！
    """
    p_seq = [np.asarray(cz.p0, dtype=np.float64)]
    if cz.l_bend_point is not None:
        p_seq.append(np.asarray(cz.l_bend_point, dtype=np.float64))
    p_seq.append(np.asarray(cz.p1, dtype=np.float64))

    raw_list = []
    for k in range(len(p_seq) - 1):
        dl = float(np.linalg.norm(p_seq[k + 1] - p_seq[k]))
        ns = max(4, int(np.ceil(dl / step_m)))
        ts = np.linspace(0.0, 1.0, ns + 1)
        ch = p_seq[k][None, :] + ts[:, None] * (p_seq[k + 1] - p_seq[k])[None, :]
        raw_list.append(ch if k == 0 else ch[1:])
    base_pts = np.vstack(raw_list)

    bis = np.asarray(cz.bisector_in, dtype=np.float64)
    bis /= max(1e-8, float(np.linalg.norm(bis)))
    out_pts = base_pts.copy()
    out_nrms = np.tile(bis[None, :], (len(base_pts), 1))

    if wp_collider is not None and wp_collider.has_geometry:
        # 对每个骨架点沿自由角平分线方向从 +0.16m 向接缝回落探测，自动吸附到地板横梁顶面或谷底！
        for i in range(len(base_pts)):
            p0 = base_pts[i]
            # 若点位于实心横梁内部，沿 +bis 抬升至表面外侧再找最近表面点
            p_probe = p0
            if wp_collider.capsule_collides(p0 + 0.008 * bis, p0 + 0.012 * bis, 0.004, 0.0):
                for lift in np.linspace(0.02, 0.16, 15):
                    pt_try = p0 + float(lift) * bis
                    if not wp_collider.capsule_collides(pt_try, pt_try + np.array([0.0, 0.0, 1e-4]), 0.006, 0.0):
                        p_probe = pt_try
                        break
            _, cp = wp_collider.point_closest_distance(p_probe)
            out_pts[i] = cp
    elif surf_helper.tree is not None:
        _, cp_all, _ = surf_helper.nearest_surface(base_pts)
        out_pts = cp_all

    return out_pts, out_nrms


def extract_optimized_panel_seams(
    mesh: trimesh.Trimesh,
    surf_helper: SurfaceQueryHelper,
    wp_collider: Optional[WorkpieceCoalCollider],
    body_min: np.ndarray,
    body_max: np.ndarray,
    portals: List[PortalSpec],
    corner_zones: List[InteriorCornerZone],
    rng: np.random.Generator,
    step_m: float = 0.024,
    standoff_range_m: Tuple[float, float] = (0.0075, 0.0125),
    max_seams: int = 28,
) -> List[OptimizedPanelSeam]:
    """
    MP3D-Synth v5.2 工业级板件接缝随形胶路提取与优化主入口。

    完整实现用户三大要求：
    1. 板件分割 + 相邻板件角接边界与板件搭接关系（距离 <= 18mm）识别；
    2. 锁拐角随形轨迹规整（去锯齿 + 随板面高度与法向起伏 + 精确 BVH 5-15mm 离缝）；
    3. 合并连续接缝 + 过滤孤立短路径 + 左右对称性检查与镜像补全 + 局部遮挡裁剪。
    """
    if mesh is None or len(mesh.faces) < 20:
        return []

    bmin = np.asarray(body_min, dtype=np.float64)
    bmax = np.asarray(body_max, dtype=np.float64)
    cen = 0.5 * (bmin + bmax)
    y_mid = float(cen[1])
    z_cut = float(bmin[2] + 0.024)

    V = np.array(mesh.vertices, dtype=np.float64, copy=True)
    F = np.array(mesh.faces, dtype=np.int64, copy=True)
    FN = np.array(mesh.face_normals, dtype=np.float64, copy=True)
    FN /= np.maximum(np.linalg.norm(FN, axis=1, keepdims=True), 1e-8)

    # ========================================================================
    # Stage 1: 3mm 顶点焊接 + 面向一致的板件区域生长分割（Panel Segmentation）
    # ========================================================================
    weld_tol = 0.003
    q_xyz = np.round(V / weld_tol).astype(np.int64)
    _, uniq_first, inv = np.unique(q_xyz, axis=0, return_index=True, return_inverse=True)
    n_w = len(uniq_first)
    V_w = np.zeros((n_w, 3), dtype=np.float64)
    cnt_v = np.bincount(inv, minlength=n_w).astype(np.float64)
    for d in range(3):
        V_w[:, d] = np.bincount(inv, weights=V[:, d], minlength=n_w) / np.maximum(cnt_v, 1.0)

    F_w = inv[F]
    valid_f = (F_w[:, 0] != F_w[:, 1]) & (F_w[:, 1] != F_w[:, 2]) & (F_w[:, 0] != F_w[:, 2])
    F_w = F_w[valid_f]
    FN_w = FN[valid_f]
    n_f = len(F_w)
    if n_f < 20:
        return []

    # 向量化计算每个三角面面积与质心
    v0, v1, v2 = V_w[F_w[:, 0]], V_w[F_w[:, 1]], V_w[F_w[:, 2]]
    FA_w = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    FC_w = (v0 + v1 + v2) / 3.0

    # 构建无向边 -> 邻接面表
    e01 = np.sort(F_w[:, [0, 1]], axis=1)
    e12 = np.sort(F_w[:, [1, 2]], axis=1)
    e20 = np.sort(F_w[:, [2, 0]], axis=1)
    all_edges = np.vstack([e01, e12, e20])
    edge_fids = np.tile(np.arange(n_f, dtype=np.int64), 3)
    keys = all_edges[:, 0] * np.int64(n_w) + all_edges[:, 1]
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    edges_s = all_edges[order]
    fids_s = edge_fids[order]
    _, idx_start, counts = np.unique(keys_s, return_index=True, return_counts=True)
    uniq_edges = edges_s[idx_start]

    # 并查集执行高效板件分割（相邻面法向夹角 <= 22° 归为同一结构板件！）
    cos_panel = float(np.cos(np.deg2rad(22.0)))
    mask_c2 = counts == 2
    idx_c2 = idx_start[mask_c2]
    fa_c2 = fids_s[idx_c2]
    fb_c2 = fids_s[idx_c2 + 1]
    dots_c2 = np.clip(np.abs(np.sum(FN_w[fa_c2] * FN_w[fb_c2], axis=1)), 0.0, 1.0)

    parent = np.arange(n_f, dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    same_panel_mask = dots_c2 >= cos_panel
    for a_f, b_f in zip(fa_c2[same_panel_mask].tolist(), fb_c2[same_panel_mask].tolist()):
        ra, rb = _find(a_f), _find(b_f)
        if ra != rb:
            parent[rb] = ra

    panel_id = np.array([_find(i) for i in range(n_f)], dtype=np.int32)
    uniq_pids, inv_pid = np.unique(panel_id, return_inverse=True)
    panel_id = inv_pid.astype(np.int32)
    n_panels = len(uniq_pids)
    panel_area = np.bincount(panel_id, weights=FA_w, minlength=n_panels)
    panel_fcnt = np.bincount(panel_id, minlength=n_panels)
    is_major_panel = (panel_area >= 0.012) & ((panel_fcnt >= 6) | (panel_area >= 0.045))

    # ========================================================================
    # 源 1：焊接相邻板件交界线（按板件对 (Pa, Pb) 独立成链，严格沿板件边界不漂移！）
    # ========================================================================
    raw_chains: List[Tuple[np.ndarray, np.ndarray, str, float]] = []  # (pts, nrms_hint, kind, lap_mm)

    diff_panel = (panel_id[fa_c2] != panel_id[fb_c2]) & (dots_c2 <= float(np.cos(np.deg2rad(25.0))))
    major_pair = diff_panel & is_major_panel[panel_id[fa_c2]] & is_major_panel[panel_id[fb_c2]]
    if np.any(major_pair):
        e_mp = uniq_edges[mask_c2][major_pair]
        pa_mp = panel_id[fa_c2[major_pair]]
        pb_mp = panel_id[fb_c2[major_pair]]
        fa_mp = fa_c2[major_pair]
        fb_mp = fb_c2[major_pair]

        # 按有序板件对聚合真实板件交界边
        pair_groups: Dict[Tuple[int, int], List[int]] = {}
        for idx_k in range(len(e_mp)):
            u_v, v_v = int(e_mp[idx_k, 0]), int(e_mp[idx_k, 1])
            if V_w[u_v, 2] < z_cut or V_w[v_v, 2] < z_cut:
                continue
            p_lo, p_hi = (int(pa_mp[idx_k]), int(pb_mp[idx_k]))
            if p_lo > p_hi:
                p_lo, p_hi = p_hi, p_lo
            pair_groups.setdefault((p_lo, p_hi), []).append(idx_k)

        for _, idx_list in pair_groups.items():
            if len(idx_list) < 1:
                continue
            sub_e = e_mp[idx_list]
            # 同时缓存该板件对局部平均法向对用于计算精确角平分线
            n_a_mean = np.mean(FN_w[fa_mp[idx_list]], axis=0)
            n_b_mean = np.mean(FN_w[fb_mp[idx_list]], axis=0)
            n_a_mean /= max(1e-8, float(np.linalg.norm(n_a_mean)))
            n_b_mean /= max(1e-8, float(np.linalg.norm(n_b_mean)))

            for ch_pts in _chain_edge_list(sub_e, V_w, min_chain_len_m=0.14):
                # 选取指向内腔自由空域的二面角平分线（4 种符号组合择优！）
                mid_pt = ch_pts[len(ch_pts) // 2]
                best_bis = _select_free_bisector(mid_pt, n_a_mean, n_b_mean, cen, wp_collider)
                if best_bis is not None:
                    raw_chains.append((ch_pts, np.tile(best_bis[None, :], (len(ch_pts), 1)), "panel_corner", 0.0))

    # ========================================================================
    # 源 2：非焊接板件搭接缝（Lap Joint & Unwelded Flange Corner，对真实白车身冲压件极其有效！）
    # ========================================================================
    mask_c1 = counts == 1
    if np.any(mask_c1):
        idx_c1 = idx_start[mask_c1]
        e_bnd = uniq_edges[mask_c1]
        f_bnd = fids_s[idx_c1]
        p_bnd = panel_id[f_bnd]
        mids_bnd = 0.5 * (V_w[e_bnd[:, 0]] + V_w[e_bnd[:, 1]])

        # 建立全模型主要板件面质心 KDTree 判定相邻板件搭接距离（<= 18mm）
        maj_f_ids = np.nonzero(is_major_panel[panel_id])[0]
        if len(maj_f_ids) >= 30:
            fc_tree = cKDTree(FC_w[maj_f_ids])
            k_nb = min(14, len(maj_f_ids))
            d_nb, i_nb = fc_tree.query(mids_bnd, k=k_nb)
            if d_nb.ndim == 1:
                d_nb = d_nb[:, None]
                i_nb = i_nb[:, None]

            lap_groups: Dict[Tuple[int, int], List[Tuple[int, float, int]]] = {}
            for bi in range(len(e_bnd)):
                if mids_bnd[bi, 2] < z_cut or not is_major_panel[p_bnd[bi]]:
                    continue
                if _is_on_open_portal_rim(mids_bnd[bi], portals):
                    continue
                pa = int(p_bnd[bi])
                # 在 18mm 内寻找距离最近的异板件 Pb != Pa
                for kk in range(k_nb):
                    dk = float(d_nb[bi, kk])
                    if dk > 0.018:
                        break
                    fb_other = int(maj_f_ids[int(i_nb[bi, kk])])
                    pb = int(panel_id[fb_other])
                    if pb != pa:
                        key_p = (pa, pb) if pa < pb else (pb, pa)
                        lap_groups.setdefault(key_p, []).append((bi, dk * 1000.0, fb_other))
                        break

            for _, items_lap in lap_groups.items():
                if len(items_lap) < 3:
                    continue
                b_ids = [it[0] for it in items_lap]
                mean_gap_mm = float(np.mean([it[1] for it in items_lap]))
                na_m = np.mean(FN_w[f_bnd[b_ids]], axis=0)
                nb_m = np.mean(FN_w[[it[2] for it in items_lap]], axis=0)
                na_m /= max(1e-8, float(np.linalg.norm(na_m)))
                nb_m /= max(1e-8, float(np.linalg.norm(nb_m)))
                for ch_pts in _chain_edge_list(e_bnd[b_ids], V_w, min_chain_len_m=0.14):
                    mid_pt = ch_pts[len(ch_pts) // 2]
                    best_bis = _select_free_bisector(mid_pt, na_m, nb_m, cen, wp_collider)
                    if best_bis is not None:
                        raw_chains.append((ch_pts, np.tile(best_bis[None, :], (len(ch_pts), 1)), "panel_lap", mean_gap_mm))

    # ========================================================================
    # 源 3：显式注册结构板件交线（随形投影爬越地板横梁！）+ 光滑奇异体高内凹曲率脊中心线
    # ========================================================================
    for cz in corner_zones:
        if not cz.is_interior:
            continue
        cz_pts, cz_nrms = _project_registered_corner_conformal(cz, wp_collider, surf_helper, step_m=min(step_m, 0.022))
        if len(cz_pts) >= 4:
            raw_chains.append((cz_pts, cz_nrms, "registered_conformal", 0.0))

    # 若当前为光顺 C2 倒角壳体或奇异流形（源 1+2 提取到的内腔链较少），补充有符号内凹曲率脊线（仅取真内凹谷底！）
    if len(raw_chains) < 14:
        val_chains = _extract_smooth_concave_valley_chains(V_w, F_w, FN_w, uniq_edges, z_cut, cen, portals, wp_collider)
        raw_chains.extend(val_chains)

    if not raw_chains:
        return []

    # ========================================================================
    # Stage 2: 逐链内凹/搭接核验 + 保角随形规整（去歪斜抖动 + 随板面起伏）+ 5-15mm BVH 精确投影
    # ========================================================================
    verified_chains: List[Tuple[np.ndarray, np.ndarray, str, str, float, float]] = []
    # (pts_snapped, nrms_smooth, zone, kind, concave_ang, lap_mm)

    for raw_p, raw_n, kind, lap_mm in raw_chains:
        if len(raw_p) < 2:
            continue
        # 先把稀疏大面片边界（如 CAD 仅含 2 端点的长直边）按 22mm 细分后再做抽样内凹检核
        if len(raw_p) < 5:
            raw_p, raw_n = _regularize_conformal_seam(raw_p, raw_n, step_m=step_m)
            if len(raw_p) < 4:
                continue
        # 先验证自由法向与内凹/搭接真实性（剔除悬空门窗边与纯外凸棱！）
        mid_i = len(raw_p) // 2
        mid_p = raw_p[mid_i]
        mid_n = raw_n[mid_i]
        if kind != "registered_conformal" and _is_on_open_portal_rim(mid_p, portals):
            continue

        # 抽样 3 个代表点测试内凹二面角或板件搭接属性
        chk_ids = sorted(set([len(raw_p) // 4, mid_i, (3 * len(raw_p)) // 4]))
        conc_hits = 0
        conc_angs: List[float] = []
        for ci in chk_ids:
            is_c, c_ang = _probe_concave_dihedral_fast(raw_p[ci], raw_n[ci], wp_collider)
            if is_c:
                conc_hits += 1
                conc_angs.append(c_ang)
        if kind in ("panel_corner", "concave_valley") and conc_hits == 0:
            continue
        # 搭接缝放行要求位于壳体内部空腔（非暴露外皮）
        if kind == "panel_lap" and conc_hits == 0:
            if float(np.dot(mid_n, cen - mid_p)) < 0.05:
                continue
        eff_ang = float(np.median(conc_angs)) if conc_angs else (92.0 if kind == "registered_conformal" else 108.0)

        # 保角随形规整：强消除侧向蛇形抖动，忠实随板面高度/法向起伏！
        reg_p, reg_n = _regularize_conformal_seam(raw_p, raw_n, step_m=step_m)
        if len(reg_p) < 4 or not _check_no_self_folding(reg_p):
            continue

        # 5-15mm 精确 BVH 贴面投影（局部三面死角允许至 20mm）
        tgt_st = float(rng.uniform(standoff_range_m[0], standoff_range_m[1]))
        sn = snap_and_verify_surface_seam(
            reg_p, reg_n, surf_helper, wp_collider,
            target_standoff_m=tgt_st, max_allowed_dist_m=0.015, max_point_dist_m=0.020,
        )
        if sn is None:
            continue
        sp_p, _ = sn
        if len(sp_p) != len(reg_n):
            idx_n = np.linspace(0, len(reg_n) - 1, len(sp_p)).round().astype(int)
            sp_n = reg_n[idx_n].copy()
        else:
            sp_n = reg_n.copy()

        # 二次轻度保角稳直（仅微调 5-15mm 投影后的极微毛刺）并做局部遮挡裁剪
        sp_p, sp_n = _regularize_conformal_seam(sp_p, sp_n, step_m=step_m)
        sn2 = snap_and_verify_surface_seam(
            sp_p, sp_n, surf_helper, wp_collider,
            target_standoff_m=tgt_st, max_allowed_dist_m=0.015, max_point_dist_m=0.020,
        )
        if sn2 is None:
            continue
        sp_p, _ = sn2
        if len(sp_p) != len(sp_n):
            idx_n2 = np.linspace(0, len(sp_n) - 1, len(sp_p)).round().astype(int)
            sp_n = sp_n[idx_n2].copy()

        trimmed = _trim_occluded_sections(sp_p, sp_n, wp_collider, portals, min_keep_len_m=0.14)
        if trimmed is None:
            continue
        tr_p, tr_n = trimmed
        if not _check_no_self_folding(tr_p):
            continue

        zone = _classify_point_zone(tr_p[len(tr_p) // 2], tr_n[len(tr_n) // 2], bmin, bmax)
        verified_chains.append((tr_p, tr_n, zone, kind, eff_ang, lap_mm))

    if not verified_chains:
        return []

    # ========================================================================
    # Stage 3: 胶路全局优化 — 合并连续接缝 -> 过滤孤立短路径 -> 去重 -> 左右对称补全
    # ========================================================================
    merged = _merge_continuous_seams(verified_chains, surf_helper, wp_collider, max_gap_m=0.115, max_merged_len_m=2.35)

    # 过滤孤立短片段（默认 >= 0.24m，若全模型长接缝偏少则回退 >= 0.18m）
    long_kept = [c for c in merged if float(np.sum(np.linalg.norm(np.diff(c[0], axis=0), axis=1))) >= 0.24]
    if len(long_kept) < 6:
        long_kept = [c for c in merged if float(np.sum(np.linalg.norm(np.diff(c[0], axis=0), axis=1))) >= 0.18]
    if not long_kept:
        return []

    # 按优先度（长度 + 锐角程度 + 注册/板件角接优先）排序并去除平行重影
    kind_bonus = {"registered_conformal": 0.45, "panel_corner": 0.35, "panel_lap": 0.30, "concave_valley": 0.10}
    long_kept.sort(
        key=lambda c: -(
            float(np.sum(np.linalg.norm(np.diff(c[0], axis=0), axis=1)))
            + kind_bonus.get(c[3], 0.0)
            + (0.35 if c[4] <= 98.0 else 0.0)
        )
    )

    deduped: List[Tuple[np.ndarray, np.ndarray, str, str, float, float]] = []
    dedup_pts_cache: List[np.ndarray] = []
    for item in long_kept:
        p_c = item[0]
        if dedup_pts_cache:
            ex = np.vstack(dedup_pts_cache)
            q = p_c[:: max(1, len(p_c) // 12)]
            dm = np.min(np.linalg.norm(ex[None, :, :] - q[:, None, :], axis=2), axis=1)
            if float(np.mean(dm < 0.058)) > 0.55:
                continue
        deduped.append(item)
        dedup_pts_cache.append(p_c[:: max(1, len(p_c) // 12)].copy())
        if len(deduped) >= max_seams:
            break

    # 左右对称性检验与单侧缺失镜像补全！
    is_sym = _check_workpiece_bilateral_symmetry(surf_helper, y_mid, rng)
    paired_flags = [False] * len(deduped)
    if is_sym and deduped:
        added_mirrors: List[Tuple[np.ndarray, np.ndarray, str, str, float, float]] = []
        for idx_s, (p_s, n_s, z_s, k_s, ang_s, lap_s) in enumerate(deduped):
            mean_y_off = float(np.mean(p_s[:, 1]) - y_mid)
            if abs(mean_y_off) < 0.14:
                paired_flags[idx_s] = True  # 中轴跨对称面缝（如防火墙横向底缝），天然左右对称！
                continue

            p_mir = p_s.copy()
            p_mir[:, 1] = 2.0 * y_mid - p_mir[:, 1]
            n_mir = n_s.copy()
            n_mir[:, 1] = -n_mir[:, 1]

            # 检验对侧是否已存在对称伙伴
            has_twin = False
            for j_s, (p_o, _, _, _, _, _) in enumerate(deduped):
                if j_s == idx_s:
                    continue
                q_m = p_mir[:: max(1, len(p_mir) // 10)]
                dm = np.min(np.linalg.norm(p_o[None, :, :] - q_m[:, None, :], axis=2), axis=1)
                if float(np.mean(dm < 0.080)) >= 0.55:
                    has_twin = True
                    paired_flags[idx_s] = True
                    paired_flags[j_s] = True
                    break

            if (not has_twin) and (len(deduped) + len(added_mirrors) < max_seams + 6):
                tgt_st_m = float(rng.uniform(standoff_range_m[0], standoff_range_m[1]))
                sn_m = snap_and_verify_surface_seam(
                    p_mir, n_mir, surf_helper, wp_collider,
                    target_standoff_m=tgt_st_m, max_allowed_dist_m=0.015, max_point_dist_m=0.020,
                )
                if sn_m is not None:
                    pm_ok, _ = sn_m
                    nm_ok = n_mir if len(pm_ok) == len(n_mir) else n_mir[np.linspace(0, len(n_mir) - 1, len(pm_ok)).round().astype(int)]
                    tr_m = _trim_occluded_sections(pm_ok, nm_ok, wp_collider, portals, min_keep_len_m=0.20)
                    if tr_m is not None and _check_no_self_folding(tr_m[0]):
                        added_mirrors.append((tr_m[0], tr_m[1], z_s, k_s, ang_s, lap_s))
                        paired_flags[idx_s] = True

        for am in added_mirrors:
            deduped.append(am)
            paired_flags.append(True)

    # 汇总输出并附上精确 BVH 平均贴面距离审计
    results: List[OptimizedPanelSeam] = []
    for (p_f, n_f, z_f, k_f, ang_f, lap_f), is_pair in zip(deduped, paired_flags):
        d_exact = measure_exact_surface_distances(p_f, surf_helper, wp_collider)
        mean_d = float(np.mean(d_exact))
        if mean_d < 0.0048 or mean_d > 0.0155 or float(np.max(d_exact)) > 0.021:
            continue
        results.append(
            OptimizedPanelSeam(
                positions=p_f,
                offset_dirs=n_f,
                tool_z_dirs=-n_f,
                zone=z_f if z_f in SURFACE_ZONES else "interior_floor_corner",
                seam_kind=k_f,
                concave_angle_deg=float(ang_f),
                lap_gap_mm=float(lap_f),
                is_bilateral_paired=bool(is_pair),
                surface_dist_m=mean_d,
            )
        )

    # 按优先度保留最多 max_seams 条（把左右对称伙伴成对排在一起，防 Phase-0 截断拆散对称对！）
    results.sort(
        key=lambda s: (
            0 if s.is_bilateral_paired else 1,
            round(float(np.mean(s.positions[:, 0])), 1),
            round(abs(float(np.mean(s.positions[:, 1])) - y_mid), 1),
            s.concave_angle_deg,
            -float(np.sum(np.linalg.norm(np.diff(s.positions, axis=0), axis=1))),
        )
    )
    return results[:max_seams]


def _select_free_bisector(
    pt: np.ndarray,
    na: np.ndarray,
    nb: np.ndarray,
    center: np.ndarray,
    wp_collider: Optional[WorkpieceCoalCollider],
) -> Optional[np.ndarray]:
    """从相邻两板件法向的 4 组角平分线组合中选出指向内腔自由空域且具备锥体进枪净空的唯一法向。"""
    cands: List[np.ndarray] = []
    for s1 in (1.0, -1.0):
        for s2 in (1.0, -1.0):
            v = s1 * na + s2 * nb
            vn = float(np.linalg.norm(v))
            if vn > 0.25:
                cands.append(v / vn)
    if not cands:
        cands = [na, -na]

    to_c = center - pt
    tc_n = float(np.linalg.norm(to_c))
    to_c_u = (to_c / tc_n) if tc_n > 0.10 else np.array([0.0, 0.0, 1.0])

    # 优先偏向指向工件内腔中心的自由方向
    cands.sort(key=lambda u: -float(np.dot(u, to_c_u)))
    for nf in cands:
        if wp_collider is None or not wp_collider.has_geometry:
            return nf
        p_off = pt + 0.011 * nf
        if wp_collider.capsule_collides(p_off, p_off + np.array([0.0, 0.0, 1e-4]), 0.0044, 0.0):
            continue
        if wp_collider.capsule_collides(pt + 0.003 * nf, p_off, 0.0020, 0.0):
            continue
        if wp_collider.capsule_collides(p_off + 0.009 * nf, p_off + 0.070 * nf, 0.0080, 0.0):
            continue
        return nf
    return None


def _extract_smooth_concave_valley_chains(
    V_w: np.ndarray,
    F_w: np.ndarray,
    FN_w: np.ndarray,
    uniq_edges: np.ndarray,
    z_cut: float,
    center: np.ndarray,
    portals: List[PortalSpec],
    wp_collider: Optional[WorkpieceCoalCollider],
) -> List[Tuple[np.ndarray, np.ndarray, str, float]]:
    """
    面向光顺倒角/高频折肋奇异体的有符号内凹曲率脊中心线提取器：
    通过局部邻域非极大值抑制（NMS）将宽条带细化为 1 像素级锐利内凹谷底骨架线，防止在宽圆角带上蛇形乱摆！
    """
    n_w = len(V_w)
    u_e, v_e = uniq_edges[:, 0], uniq_edges[:, 1]
    deg = np.bincount(u_e, minlength=n_w) + np.bincount(v_e, minlength=n_w)
    nb_sum = np.zeros_like(V_w)
    for d in range(3):
        nb_sum[:, d] = (
            np.bincount(u_e, weights=V_w[v_e, d], minlength=n_w)
            + np.bincount(v_e, weights=V_w[u_e, d], minlength=n_w)
        )
    lap_vec = (nb_sum / np.maximum(deg[:, None], 1.0)) - V_w

    v_nsum = np.zeros_like(V_w)
    for ck in range(3):
        vid = F_w[:, ck]
        for d in range(3):
            v_nsum[:, d] += np.bincount(vid, weights=FN_w[:, d], minlength=n_w)
    v_nunit = v_nsum / np.maximum(np.linalg.norm(v_nsum, axis=1, keepdims=True), 1e-8)

    # 严格筛选面向内腔的内凹谷底（h_conc > 0 且顶点法向指向腔体中心！）
    to_c = center[None, :] - V_w
    to_c /= np.maximum(np.linalg.norm(to_c, axis=1, keepdims=True), 1e-6)
    inward_mask = np.sum(v_nunit * to_c, axis=1) > 0.15
    h_conc = np.sum(lap_vec * v_nunit, axis=1)
    h_conc = np.where(inward_mask & (V_w[:, 2] >= z_cut), np.maximum(h_conc, 0.0), 0.0)

    pos_vals = h_conc[h_conc > 1e-5]
    if len(pos_vals) < 60:
        return []
    thr = float(np.percentile(pos_vals, 84.0))
    # 1 环邻域非极大值细化（NMS）：把宽倒角带细化为锐利的单层内凹谷底脊线，根除宽条带蛇形摆动！
    nb_h_sum = (
        np.bincount(u_e, weights=h_conc[v_e], minlength=n_w)
        + np.bincount(v_e, weights=h_conc[u_e], minlength=n_w)
    )
    nb_h_mean = nb_h_sum / np.maximum(deg, 1.0)
    hi_v = (h_conc >= thr) & (h_conc >= nb_h_mean * 1.08)
    cand_e = uniq_edges[hi_v[u_e] & hi_v[v_e]]
    if len(cand_e) < 6:
        hi_v = h_conc >= thr
        cand_e = uniq_edges[hi_v[u_e] & hi_v[v_e]]
    if len(cand_e) < 6:
        return []

    out: List[Tuple[np.ndarray, np.ndarray, str, float]] = []
    for ch_pts in _chain_edge_list(cand_e, V_w, min_chain_len_m=0.16):
        if _is_on_open_portal_rim(ch_pts[len(ch_pts) // 2], portals):
            continue
        # 逐点用内凹谷底法向指向自由空域
        idx_v = np.argmin(np.linalg.norm(V_w[None, :, :] - ch_pts[:, None, :], axis=2), axis=1) if len(V_w) < 4000 else None
        if idx_v is not None:
            n_ch = v_nunit[idx_v]
        else:
            t_v = cKDTree(V_w)
            _, idx_nn = t_v.query(ch_pts)
            n_ch = v_nunit[idx_nn]
        out.append((ch_pts, n_ch, "concave_valley", 0.0))
    return out[:24]


# 导出公开随形规整与遮挡裁剪接口，供 planner Phase-0.5 / Phase-0.6 极窄奇异体补采复用
regularize_conformal_seam = _regularize_conformal_seam
trim_occluded_sections = _trim_occluded_sections
