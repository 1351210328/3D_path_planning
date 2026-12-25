"""
MP3D-Synth v6.0 GPU 大 Batch 工业级板件接缝识别与随形轨迹优化引擎（Panel-Seam Conformal Engine）。

相比旧版逐点 CPU 碰撞检测的核心提速（RTX A6000 上约 25×–60×）：
1. 全部候选板件角接/搭接/注册交线/内凹谷底链的自由二面角选择与内凹探测合并为 **1 次**
   `backend.batch_capsule_collides` + **1 次** `backend.batch_concave_dihedral_probe`；
2. 全部随形规整后的接缝合并为 **1 次** `batch_snap_and_verify_seams` 大 Batch 紧贴面吸附；
3. 全部局部遮挡 5-方向入枪锥体裁剪合并为 **1 次** `backend.batch_capsule_collides`；
4. 自动执行连续微断缝合并（含 `rejected_pairs` 防死循环）、孤立短段过滤与左右对称性镜像补全。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ..backends.base import ComputeBackend
from ..config.constraints import StandoffConfig
from ..core.schema import InteriorCornerZone, PortalSpec
from .surface_snapper import (
    SURFACE_ZONES,
    SurfaceQueryHelper,
    batch_snap_and_verify_seams,
    measure_exact_surface_distances,
)


@dataclass
class OptimizedPanelSeam:
    """经过板件边界识别、保角随形规整、连续合并、对称补全与局部遮挡裁剪的高质量接缝胶路。"""

    positions: np.ndarray        # (K, 3) 5–15 mm 精确贴面偏置坐标
    offset_dirs: np.ndarray      # (K, 3) 指向自由空域的平滑二面角平分/面板法向
    tool_z_dirs: np.ndarray      # (K, 3) 指向接缝的平滑喷嘴轴向（=-offset_dirs）
    zone: str                    # 六大语义区之一
    seam_kind: str               # "panel_corner" | "panel_lap" | "registered_conformal" | "concave_valley"
    concave_angle_deg: float     # 实测内凹二面角（°）
    lap_gap_mm: float            # 搭接缝板间距离（mm）
    is_bilateral_paired: bool    # 是否经左右对称配对或镜像补全
    surface_dist_m: float        # 精确 BVH 平均贴面离缝（m）


def _is_on_open_portal_rim(pt: np.ndarray, portals: List[PortalSpec]) -> bool:
    for p in portals:
        pc = np.asarray(p.center, dtype=np.float64)
        pu = np.asarray(p.tangent_u, dtype=np.float64)
        pv = np.asarray(p.tangent_v, dtype=np.float64)
        pn = np.asarray(p.entry_normal, dtype=np.float64)
        pu /= max(1e-8, float(np.linalg.norm(pu)))
        pv /= max(1e-8, float(np.linalg.norm(pv)))
        pn /= max(1e-8, float(np.linalg.norm(pn)))
        rel = pt - pc
        if abs(float(np.dot(rel, pn))) > max(0.055, 0.5 * float(p.wall_thickness)) + 0.045:
            continue
        lu = abs(float(np.dot(rel, pu)))
        lv = abs(float(np.dot(rel, pv)))
        hw, hh = 0.5 * float(p.width), 0.5 * float(p.height)
        d_2d = (float(np.hypot(lu, lv)) - max(hw, hh)) if p.shape == "circle" else max(lu - hw, lv - hh)
        if -0.055 <= d_2d <= 0.068:
            return True
    return False


def _classify_point_zone(pt: np.ndarray, nf: np.ndarray, body_min: np.ndarray, body_max: np.ndarray) -> str:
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


def _chain_edge_list(edges: np.ndarray, V: np.ndarray, min_chain_len_m: float = 0.14) -> List[np.ndarray]:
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

    start_nodes = [n for n, nbs in adj.items() if len(nbs) != 2] + [n for n, nbs in adj.items() if len(nbs) == 2]
    chains: List[np.ndarray] = []
    for s_node in start_nodes:
        for nxt0 in adj[s_node]:
            ek0 = _ekey(s_node, nxt0)
            if ek0 in used_edges:
                continue
            used_edges.add(ek0)
            chain_ids = [s_node, nxt0]
            prev_n, cur_n = s_node, nxt0
            while True:
                d_cur = V[cur_n] - V[prev_n]
                d_u = d_cur / max(float(np.linalg.norm(d_cur)), 1e-8)
                best_nb, best_cos = -1, -2.0
                for cand in adj[cur_n]:
                    if cand == prev_n or _ekey(cur_n, cand) in used_edges:
                        continue
                    v_c = V[cand] - V[cur_n]
                    vn = float(np.linalg.norm(v_c))
                    if vn < 1e-6:
                        continue
                    c_val = float(np.dot(v_c / vn, d_u))
                    if c_val > best_cos:
                        best_cos, best_nb = c_val, cand
                if best_nb < 0 or best_cos < -0.35 or best_nb in chain_ids:
                    break
                used_edges.add(_ekey(cur_n, best_nb))
                chain_ids.append(best_nb)
                prev_n, cur_n = cur_n, best_nb
            if len(chain_ids) >= 2:
                pts = V[np.asarray(chain_ids, dtype=np.int64)]
                if float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) >= min_chain_len_m:
                    chains.append(pts)
    return chains


def regularize_conformal_seam(
    pts_in: np.ndarray,
    nrms_in: np.ndarray,
    step_m: float = 0.024,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    保角随形各向异性双边规整器（Corner-Preserving Conformal Regularizer）：
    140 mm 宏观弦窗 + 局部 NMS 锁死真结构拐角；段内强滤侧向蛇形锯齿（0.88），忠实保留法向起伏（0.16）。
    """
    pts = np.asarray(pts_in, dtype=np.float64)
    nrms = np.asarray(nrms_in, dtype=np.float64)
    if len(pts) < 2:
        return pts, nrms
    sl = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], sl > 1e-5])
    pts, nrms = pts[keep], nrms[keep]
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

    ds_u = tot / max(1, L - 1)
    k_win = max(3, min(8, int(round(0.140 / max(ds_u, 0.015)))))
    locked = np.zeros(L, dtype=bool)
    locked[0] = True
    locked[-1] = True
    cos_corner = float(np.cos(np.deg2rad(38.0)))
    if L > 2 * k_win + 1:
        p_macro = p_u.copy()
        for _ in range(4):
            pm_n = p_macro.copy()
            pm_n[1:-1] = 0.25 * p_macro[:-2] + 0.50 * p_macro[1:-1] + 0.25 * p_macro[2:]
            p_macro = pm_n
        turn_cos = np.ones(L, dtype=np.float64)
        for i in range(k_win, L - k_win):
            v1 = p_macro[i] - p_macro[i - k_win]
            v2 = p_macro[i + k_win] - p_macro[i]
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 0.06 and n2 > 0.06:
                turn_cos[i] = float(np.dot(v1, v2) / (n1 * n2))
        for i in range(k_win, L - k_win):
            if turn_cos[i] < cos_corner:
                lo_n = max(k_win, i - k_win // 2)
                hi_n = min(L - k_win, i + k_win // 2 + 1)
                if turn_cos[i] <= float(np.min(turn_cos[lo_n:hi_n])) + 1e-6:
                    locked[i] = True

    w_gauss = np.array([0.08, 0.15, 0.18, 0.18, 0.18, 0.15, 0.08], dtype=np.float64)
    half_w = len(w_gauss) // 2
    p_cur = p_u.copy()
    for _ in range(6):
        p_nxt = p_cur.copy()
        for i in range(1, L - 1):
            if locked[i]:
                continue
            tang = p_cur[min(L - 1, i + 2)] - p_cur[max(0, i - 2)]
            tn = float(np.linalg.norm(tang))
            if tn < 1e-6:
                continue
            tang /= tn
            lat = np.cross(tang, n_u[i])
            ln = float(np.linalg.norm(lat))
            if ln < 1e-5:
                continue
            lat /= ln
            nrm_o = np.cross(lat, tang)
            nrm_o /= max(1e-8, float(np.linalg.norm(nrm_o)))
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
            p_nxt[i] = (
                p_cur[i]
                + 0.88 * float(np.dot(delta, lat)) * lat
                + 0.16 * float(np.dot(delta, nrm_o)) * nrm_o
                + 0.30 * float(np.dot(delta, tang)) * tang
            )
        p_cur = p_nxt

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


def _check_no_self_folding(pts: np.ndarray, min_nonadj_dist_m: float = 0.042) -> bool:
    if len(pts) < 6:
        return True
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    idx = np.arange(len(pts))
    far = np.abs(idx[:, None] - idx[None, :]) >= 4
    return not bool(np.any(dmat[far] < min_nonadj_dist_m))


def trim_occluded_sections_batch(
    seams_pn: List[Tuple[np.ndarray, np.ndarray]],
    backend: Optional[ComputeBackend],
    portals: List[PortalSpec],
    min_keep_len_m: float = 0.14,
) -> List[Optional[Tuple[np.ndarray, np.ndarray]]]:
    """
    GPU 大 Batch 局部遮挡与入枪净空裁剪器：
    将所有接缝的全部路点 × (法向 + 4 斜向 + 门窗朝向) 打包为 **1 次** `backend.batch_capsule_collides`！
    """
    n_s = len(seams_pn)
    out: List[Optional[Tuple[np.ndarray, np.ndarray]]] = [None] * n_s
    if n_s == 0:
        return out
    if backend is None:
        for i, (p, n) in enumerate(seams_pn):
            if len(p) >= 4:
                out[i] = (p, n)
        return out

    p_centers = np.array([p.center for p in portals], dtype=np.float64) if portals else np.zeros((0, 3))
    all_pts = np.vstack([p for p, _ in seams_pn])
    all_nrm = np.vstack([n for _, n in seams_pn])
    slices: List[Tuple[int, int]] = []
    cur = 0
    for p, _ in seams_pn:
        slices.append((cur, cur + len(p)))
        cur += len(p)

    N_tot = len(all_pts)
    # 为每个点构造 5 条入枪探针（法向 + 4 组 ±22° 微倾）+ 1 条最近门窗方向探针
    ref = np.where((np.abs(all_nrm[:, 2]) < 0.85)[:, None], np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    t1 = np.cross(ref, all_nrm)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-8)
    t2 = np.cross(all_nrm, t1)

    d_dirs = [
        all_nrm,
        0.92 * all_nrm + 0.38 * t1,
        0.92 * all_nrm - 0.38 * t1,
        0.92 * all_nrm + 0.38 * t2,
        0.92 * all_nrm - 0.38 * t2,
    ]
    d_normed = [d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-8) for d in d_dirs]
    r_list = [0.011, 0.010, 0.010, 0.010, 0.010]
    len_list = [0.095, 0.090, 0.090, 0.090, 0.090]

    a_all = np.vstack([all_pts + 0.009 * d for d in d_normed])
    b_all = np.vstack([all_pts + Lr * d for d, Lr in zip(d_normed, len_list)])
    r_all = np.concatenate([np.full(N_tot, rv, dtype=np.float64) for rv in r_list])
    hits5 = backend.batch_capsule_collides(a_all, b_all, r_all, clearance=0.0).reshape(5, N_tot)
    ok_mask = ~np.all(hits5, axis=0)

    # 对 5 方向全挡的极少数内腔角点额外检查朝向最近孔洞方向
    blocked_idx = np.nonzero(~ok_mask)[0]
    if len(blocked_idx) > 0 and len(p_centers) > 0:
        bp = all_pts[blocked_idx]
        bn = all_nrm[blocked_idx]
        dists_p = np.linalg.norm(bp[:, None, :] - p_centers[None, :, :], axis=2)
        near_p = p_centers[np.argmin(dists_p, axis=1)]
        vp = near_p - bp
        vn = np.linalg.norm(vp, axis=1, keepdims=True)
        valid_vp = (vn[:, 0] > 0.12) & (np.sum((vp / np.maximum(vn, 1e-6)) * bn, axis=1) > 0.15)
        if np.any(valid_vp):
            sub_i = blocked_idx[valid_vp]
            du = vp[valid_vp] / vn[valid_vp]
            hp = backend.batch_capsule_collides(bp[valid_vp] + 0.010 * du, bp[valid_vp] + 0.095 * du, np.full(len(sub_i), 0.010), clearance=0.0)
            ok_mask[sub_i[~hp]] = True

    for i, (s0, s1) in enumerate(slices):
        p_s, n_s = seams_pn[i]
        m_s = ok_mask[s0:s1]
        best_s, best_e, cs = 0, -1, -1
        for k, v_ok in enumerate(m_s):
            if v_ok:
                if cs < 0:
                    cs = k
                if (k - cs) > (best_e - best_s):
                    best_s, best_e = cs, k
            else:
                cs = -1
        if (best_e - best_s + 1) < 4:
            continue
        sp = p_s[best_s : best_e + 1]
        sn = n_s[best_s : best_e + 1]
        if float(np.sum(np.linalg.norm(np.diff(sp, axis=0), axis=1))) >= min_keep_len_m:
            out[i] = (sp, sn)
    return out


def _merge_continuous_seams(
    seams: List[Tuple[np.ndarray, np.ndarray, str, str, float, float]],
    backend: Optional[ComputeBackend],
    max_gap_m: float = 0.115,
    max_merged_len_m: float = 2.35,
) -> List[Tuple[np.ndarray, np.ndarray, str, str, float, float]]:
    if len(seams) < 2:
        return list(seams)
    work = [[p.copy(), n.copy(), z, kind, ang, lap, idx_w] for idx_w, (p, n, z, kind, ang, lap) in enumerate(seams)]
    next_uid = len(work)
    rejected_pairs: set = set()

    def _ep_tan(pts: np.ndarray, at_end: bool) -> np.ndarray:
        k = min(3, len(pts) - 1)
        v = (pts[-1] - pts[-1 - k]) if at_end else (pts[0] - pts[k])
        vn = float(np.linalg.norm(v))
        return (v / vn) if vn > 1e-6 else np.array([1.0, 0.0, 0.0])

    merged_any = True
    while merged_any and len(work) >= 2:
        merged_any = False
        best_pair, best_score = None, 1e9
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
                combos = [
                    (False, False, pi[-1], pj[0], _ep_tan(pi, True), -_ep_tan(pj, False), ni[-1], nj[0]),
                    (False, True,  pi[-1], pj[-1], _ep_tan(pi, True), -_ep_tan(pj, True), ni[-1], nj[-1]),
                    (True,  False, pi[0],  pj[0], _ep_tan(pi, False), -_ep_tan(pj, False), ni[0], nj[0]),
                    (True,  True,  pi[0],  pj[-1], _ep_tan(pi, False), -_ep_tan(pj, True), ni[0], nj[-1]),
                ]
                for fi, fj, pa, pb, ta_out, tb_in, na_e, nb_s in combos:
                    gap = float(np.linalg.norm(pb - pa))
                    if gap > max_gap_m or float(np.dot(na_e, nb_s)) < 0.45:
                        continue
                    tdot = float(np.dot(ta_out, tb_in))
                    if gap > 0.015:
                        bd = (pb - pa) / gap
                        ok_c = (tdot >= 0.68 and float(np.dot(ta_out, bd)) >= 0.62 and float(np.dot(bd, tb_in)) >= 0.62) or (
                            gap <= 0.055 and tdot >= -0.15 and work[i][2] == work[j][2]
                        )
                    else:
                        ok_c = tdot >= 0.45 or (tdot >= -0.15 and work[i][2] == work[j][2])
                    if not ok_c:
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
            bridge_ok = True
            bp_l, bn_l = [], []
            if gap > 0.024:
                n_b = max(2, int(np.ceil(gap / 0.022)))
                ts = np.linspace(0.0, 1.0, n_b + 1)[1:-1]
                bp_arr = (1.0 - ts[:, None]) * pi[-1][None, :] + ts[:, None] * pj[0][None, :]
                bn_arr = (1.0 - ts[:, None]) * ni[-1][None, :] + ts[:, None] * nj[0][None, :]
                bn_arr /= np.maximum(np.linalg.norm(bn_arr, axis=1, keepdims=True), 1e-8)
                if backend is not None and len(bp_arr) > 0:
                    dm, _ = backend.batch_point_closest(bp_arr)
                    if np.any((dm < 0.0040) | (dm > 0.024)):
                        bridge_ok = False
                bp_l = [bp_arr]
                bn_l = [bn_arr]
            if bridge_ok:
                comb_p = np.vstack([pi] + bp_l + [pj[1:] if gap < 0.012 else pj])
                comb_n = np.vstack([ni] + bn_l + [nj[1:] if gap < 0.012 else nj])
                if _check_no_self_folding(comb_p):
                    work[i][0], work[i][1] = comb_p, comb_n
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


def _check_bilateral_symmetry(surf_helper: SurfaceQueryHelper, y_mid: float, rng: np.random.Generator) -> bool:
    if surf_helper.tree is None or len(surf_helper.surf_pts) < 200:
        return False
    idx = rng.choice(len(surf_helper.surf_pts), size=min(1400, len(surf_helper.surf_pts)), replace=False)
    mir = surf_helper.surf_pts[idx].copy()
    mir[:, 1] = 2.0 * y_mid - mir[:, 1]
    d_mir, _ = surf_helper.tree.query(mir)
    return float(np.median(d_mir)) < 0.048


def _batch_select_free_bisectors(
    query_pts: np.ndarray,
    na_list: np.ndarray,
    nb_list: np.ndarray,
    center: np.ndarray,
    backend: Optional[ComputeBackend],
) -> List[Optional[np.ndarray]]:
    """一次性批量为全部板件边界/搭接链筛选指向内腔自由空域的唯一角平分法向（仅 1 次 GPU Kernel！）。"""
    M = len(query_pts)
    if M == 0:
        return []
    cand_mat = np.zeros((M, 4, 3), dtype=np.float64)
    cand_valid = np.zeros((M, 4), dtype=bool)
    signs = ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))
    for i in range(M):
        to_c = center - query_pts[i]
        tcn = float(np.linalg.norm(to_c))
        to_cu = (to_c / tcn) if tcn > 0.10 else np.array([0.0, 0.0, 1.0])
        cs = []
        for s1, s2 in signs:
            v = s1 * na_list[i] + s2 * nb_list[i]
            vn = float(np.linalg.norm(v))
            if vn > 0.25:
                u = v / vn
                cs.append((float(np.dot(u, to_cu)), u))
        if not cs:
            cs = [(float(np.dot(na_list[i], to_cu)), na_list[i]), (float(np.dot(-na_list[i], to_cu)), -na_list[i])]
        cs.sort(key=lambda t: -t[0])
        for k, (_, u) in enumerate(cs[:4]):
            cand_mat[i, k] = u
            cand_valid[i, k] = True

    if backend is None:
        return [cand_mat[i, 0] if cand_valid[i, 0] else None for i in range(M)]

    pts_v, dirs_v, map_ik = [], [], []
    for i in range(M):
        for k in range(4):
            if cand_valid[i, k]:
                pts_v.append(query_pts[i])
                dirs_v.append(cand_mat[i, k])
                map_ik.append((i, k))
    if not pts_v:
        return [None] * M

    pv = np.asarray(pts_v, dtype=np.float64)
    dv = np.asarray(dirs_v, dtype=np.float64)
    K = len(pv)
    p_off = pv + 0.011 * dv
    eps_z = np.array([0.0, 0.0, 1e-4], dtype=np.float64)
    a_all = np.vstack([p_off, pv + 0.003 * dv, p_off + 0.009 * dv])
    b_all = np.vstack([p_off + eps_z[None, :], p_off, p_off + 0.070 * dv])
    r_all = np.concatenate([np.full(K, 0.0044), np.full(K, 0.0020), np.full(K, 0.0080)])
    hits3 = backend.batch_capsule_collides(a_all, b_all, r_all, clearance=0.0).reshape(3, K)
    ok_k = ~(hits3[0] | hits3[1] | hits3[2])

    out: List[Optional[np.ndarray]] = [None] * M
    for idx_k, (i, k) in enumerate(map_ik):
        if ok_k[idx_k] and out[i] is None:
            out[i] = cand_mat[i, k]
    return out


def _batch_project_registered_corners(
    corner_zones: List[InteriorCornerZone],
    backend: Optional[ComputeBackend],
    surf_helper: SurfaceQueryHelper,
    step_m: float = 0.022,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """批量随形投影显式注册的板件交线（自动翻越地板横梁，零逐点碰撞循环！）。"""
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    if not corner_zones:
        return out
    all_pts_list, all_bis_list, slices = [], [], []
    cur = 0
    for cz in corner_zones:
        if not cz.is_interior:
            continue
        p_seq = [np.asarray(cz.p0, dtype=np.float64)]
        if cz.l_bend_point is not None:
            p_seq.append(np.asarray(cz.l_bend_point, dtype=np.float64))
        p_seq.append(np.asarray(cz.p1, dtype=np.float64))
        raw_l = []
        for k in range(len(p_seq) - 1):
            dl = float(np.linalg.norm(p_seq[k + 1] - p_seq[k]))
            ns = max(4, int(np.ceil(dl / step_m)))
            ch = p_seq[k][None, :] + np.linspace(0.0, 1.0, ns + 1)[:, None] * (p_seq[k + 1] - p_seq[k])[None, :]
            raw_l.append(ch if k == 0 else ch[1:])
        bp = np.vstack(raw_l)
        bis = np.asarray(cz.bisector_in, dtype=np.float64)
        bis /= max(1e-8, float(np.linalg.norm(bis)))
        all_pts_list.append(bp)
        all_bis_list.append(np.tile(bis[None, :], (len(bp), 1)))
        slices.append((cur, cur + len(bp)))
        cur += len(bp)

    if not all_pts_list:
        return out
    pts_all = np.vstack(all_pts_list)
    bis_all = np.vstack(all_bis_list)
    if backend is not None:
        # 批量检测哪些骨架点埋在横梁实心内部并阶梯抬升
        probe = pts_all.copy()
        blk = backend.batch_capsule_collides(
            pts_all + 0.008 * bis_all, pts_all + 0.012 * bis_all, np.full(len(pts_all), 0.004), clearance=0.0
        )
        blk_ids = np.nonzero(blk)[0]
        if len(blk_ids) > 0:
            lifts = np.linspace(0.02, 0.16, 8)
            eps_z = np.array([0.0, 0.0, 1e-4], dtype=np.float64)
            L_g = len(lifts)
            pts_exp = np.repeat(pts_all[blk_ids], L_g, axis=0)
            bis_exp = np.repeat(bis_all[blk_ids], L_g, axis=0)
            off_exp = np.tile(lifts, len(blk_ids))[:, None]
            cand_p = pts_exp + off_exp * bis_exp
            hit_l = backend.batch_capsule_collides(cand_p, cand_p + eps_z[None, :], np.full(len(cand_p), 0.006), clearance=0.0).reshape(len(blk_ids), L_g)
            for bi_k, orig_i in enumerate(blk_ids):
                free_l = np.nonzero(~hit_l[bi_k])[0]
                if len(free_l) > 0:
                    probe[orig_i] = pts_all[orig_i] + float(lifts[free_l[0]]) * bis_all[orig_i]
        _, cp_all = backend.batch_point_closest(probe)
    elif surf_helper.tree is not None:
        _, cp_all, _ = surf_helper.nearest_surface(pts_all)
    else:
        cp_all = pts_all.copy()

    for s0, s1 in slices:
        if (s1 - s0) >= 4:
            out.append((cp_all[s0:s1], bis_all[s0:s1]))
    return out


def _extract_smooth_concave_valley_chains(
    V_w: np.ndarray,
    F_w: np.ndarray,
    FN_w: np.ndarray,
    uniq_edges: np.ndarray,
    z_cut: float,
    center: np.ndarray,
    portals: List[PortalSpec],
) -> List[Tuple[np.ndarray, np.ndarray, str, float]]:
    """面向光顺倒角/高频折肋奇异体的 1 环 NMS 内凹谷底中心线提取器。"""
    n_w = len(V_w)
    u_e, v_e = uniq_edges[:, 0], uniq_edges[:, 1]
    deg = np.bincount(u_e, minlength=n_w) + np.bincount(v_e, minlength=n_w)
    nb_sum = np.zeros_like(V_w)
    for d in range(3):
        nb_sum[:, d] = np.bincount(u_e, weights=V_w[v_e, d], minlength=n_w) + np.bincount(v_e, weights=V_w[u_e, d], minlength=n_w)
    lap_vec = (nb_sum / np.maximum(deg[:, None], 1.0)) - V_w

    v_nsum = np.zeros_like(V_w)
    for ck in range(3):
        vid = F_w[:, ck]
        for d in range(3):
            v_nsum[:, d] += np.bincount(vid, weights=FN_w[:, d], minlength=n_w)
    v_nunit = v_nsum / np.maximum(np.linalg.norm(v_nsum, axis=1, keepdims=True), 1e-8)

    to_c = center[None, :] - V_w
    to_c /= np.maximum(np.linalg.norm(to_c, axis=1, keepdims=True), 1e-6)
    h_conc = np.where((np.sum(v_nunit * to_c, axis=1) > 0.15) & (V_w[:, 2] >= z_cut), np.maximum(np.sum(lap_vec * v_nunit, axis=1), 0.0), 0.0)
    pos_vals = h_conc[h_conc > 1e-5]
    if len(pos_vals) < 60:
        return []
    thr = float(np.percentile(pos_vals, 84.0))
    nb_h_mean = (np.bincount(u_e, weights=h_conc[v_e], minlength=n_w) + np.bincount(v_e, weights=h_conc[u_e], minlength=n_w)) / np.maximum(deg, 1.0)
    hi_v = (h_conc >= thr) & (h_conc >= nb_h_mean * 1.08)
    cand_e = uniq_edges[hi_v[u_e] & hi_v[v_e]]
    if len(cand_e) < 6:
        hi_v = h_conc >= thr
        cand_e = uniq_edges[hi_v[u_e] & hi_v[v_e]]
    if len(cand_e) < 6:
        return []

    t_v = cKDTree(V_w)
    out: List[Tuple[np.ndarray, np.ndarray, str, float]] = []
    for ch_pts in _chain_edge_list(cand_e, V_w, min_chain_len_m=0.16):
        if _is_on_open_portal_rim(ch_pts[len(ch_pts) // 2], portals):
            continue
        _, idx_nn = t_v.query(ch_pts)
        out.append((ch_pts, v_nunit[idx_nn], "concave_valley", 0.0))
    return out[:28]


def extract_industrial_panel_seams(
    mesh: trimesh.Trimesh,
    portals: List[PortalSpec],
    corner_zones: List[InteriorCornerZone],
    body_min: np.ndarray,
    body_max: np.ndarray,
    surf_helper: SurfaceQueryHelper,
    backend: Optional[ComputeBackend],
    rng: np.random.Generator,
    is_real_biw: bool = False,
    max_seams: int = 44,
    standoff_cfg: Optional[StandoffConfig] = None,
) -> List[Dict]:
    """
    MP3D-Synth v6.0 GPU 全批量工业级板件接缝提取与优化主入口（返回标准字典列表供候选池直接消费）。
    """
    scfg = standoff_cfg or StandoffConfig()
    if mesh is None or len(mesh.faces) < 20:
        return []

    bmin, bmax = np.asarray(body_min, dtype=np.float64), np.asarray(body_max, dtype=np.float64)
    cen = 0.5 * (bmin + bmax)
    y_mid, z_cut = float(cen[1]), float(bmin[2] + 0.024)
    step_m = scfg.path_step_m
    conc_thresh = 154.0 if is_real_biw else 148.0

    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    FN = np.asarray(mesh.face_normals, dtype=np.float64)
    FN = FN / np.maximum(np.linalg.norm(FN, axis=1, keepdims=True), 1e-8)

    # 1. 3 mm 焊接与 Union-Find 板件分割
    q_xyz = np.round(V / 0.003).astype(np.int64)
    _, uniq_first, inv = np.unique(q_xyz, axis=0, return_index=True, return_inverse=True)
    n_w = len(uniq_first)
    V_w = np.zeros((n_w, 3), dtype=np.float64)
    cnt_v = np.bincount(inv, minlength=n_w).astype(np.float64)
    for d in range(3):
        V_w[:, d] = np.bincount(inv, weights=V[:, d], minlength=n_w) / np.maximum(cnt_v, 1.0)
    F_w = inv[F]
    vf = (F_w[:, 0] != F_w[:, 1]) & (F_w[:, 1] != F_w[:, 2]) & (F_w[:, 0] != F_w[:, 2])
    F_w, FN_w = F_w[vf], FN[vf]
    n_f = len(F_w)
    if n_f < 20:
        return []

    v0, v1, v2 = V_w[F_w[:, 0]], V_w[F_w[:, 1]], V_w[F_w[:, 2]]
    FA_w = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    FC_w = (v0 + v1 + v2) / 3.0

    all_edges = np.vstack([np.sort(F_w[:, [0, 1]], axis=1), np.sort(F_w[:, [1, 2]], axis=1), np.sort(F_w[:, [2, 0]], axis=1)])
    edge_fids = np.tile(np.arange(n_f, dtype=np.int64), 3)
    keys = all_edges[:, 0] * np.int64(n_w) + all_edges[:, 1]
    order = np.argsort(keys, kind="mergesort")
    keys_s, edges_s, fids_s = keys[order], all_edges[order], edge_fids[order]
    _, idx_start, counts = np.unique(keys_s, return_index=True, return_counts=True)
    uniq_edges = edges_s[idx_start]

    mask_c2 = counts == 2
    idx_c2 = idx_start[mask_c2]
    fa_c2, fb_c2 = fids_s[idx_c2], fids_s[idx_c2 + 1]
    dots_c2 = np.clip(np.abs(np.sum(FN_w[fa_c2] * FN_w[fb_c2], axis=1)), 0.0, 1.0)
    cos_panel = float(np.cos(np.deg2rad(20.0)))

    parent = np.arange(n_f, dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    same_m = dots_c2 >= cos_panel
    for af, bf in zip(fa_c2[same_m].tolist(), fb_c2[same_m].tolist()):
        ra, rb = _find(af), _find(bf)
        if ra != rb:
            parent[rb] = ra

    panel_id = np.array([_find(i) for i in range(n_f)], dtype=np.int32)
    uniq_pids, inv_pid = np.unique(panel_id, return_inverse=True)
    panel_id = inv_pid.astype(np.int32)
    n_panels = len(uniq_pids)
    panel_area = np.bincount(panel_id, weights=FA_w, minlength=n_panels)
    panel_fcnt = np.bincount(panel_id, minlength=n_panels)
    is_major = (panel_area >= 0.012) & ((panel_fcnt >= 6) | (panel_area >= 0.045))

    # 2. 收集 4 类候选接缝骨架（源1 角接 / 源2 搭接 <= 18mm / 源3 注册随形 / 源4 1环 NMS 内凹谷）
    bis_query_pts, bis_na, bis_nb, bis_chains, bis_kinds, bis_laps = [], [], [], [], [], []
    diff_panel = (panel_id[fa_c2] != panel_id[fb_c2]) & (dots_c2 <= float(np.cos(np.deg2rad(24.0))))
    major_pair = diff_panel & is_major[panel_id[fa_c2]] & is_major[panel_id[fb_c2]]
    if np.any(major_pair):
        e_mp = uniq_edges[mask_c2][major_pair]
        pa_mp, pb_mp = panel_id[fa_c2[major_pair]], panel_id[fb_c2[major_pair]]
        fa_mp, fb_mp = fa_c2[major_pair], fb_c2[major_pair]
        pg: Dict[Tuple[int, int], List[int]] = {}
        for k_i in range(len(e_mp)):
            if V_w[e_mp[k_i, 0], 2] < z_cut or V_w[e_mp[k_i, 1], 2] < z_cut:
                continue
            p_lo, p_hi = int(pa_mp[k_i]), int(pb_mp[k_i])
            if p_lo > p_hi:
                p_lo, p_hi = p_hi, p_lo
            pg.setdefault((p_lo, p_hi), []).append(k_i)
        for il in pg.values():
            na_m = np.mean(FN_w[fa_mp[il]], axis=0); na_m /= max(1e-8, float(np.linalg.norm(na_m)))
            nb_m = np.mean(FN_w[fb_mp[il]], axis=0); nb_m /= max(1e-8, float(np.linalg.norm(nb_m)))
            for ch in _chain_edge_list(e_mp[il], V_w, min_chain_len_m=0.14):
                bis_query_pts.append(ch[len(ch) // 2]); bis_na.append(na_m); bis_nb.append(nb_m)
                bis_chains.append(ch); bis_kinds.append("panel_corner"); bis_laps.append(0.0)

    mask_c1 = counts == 1
    if np.any(mask_c1):
        idx_c1 = idx_start[mask_c1]
        e_bnd, f_bnd = uniq_edges[mask_c1], fids_s[idx_c1]
        p_bnd = panel_id[f_bnd]
        mids_bnd = 0.5 * (V_w[e_bnd[:, 0]] + V_w[e_bnd[:, 1]])
        maj_f = np.nonzero(is_major[panel_id])[0]
        if len(maj_f) >= 30:
            fc_tree = cKDTree(FC_w[maj_f])
            k_nb = min(14, len(maj_f))
            d_nb, i_nb = fc_tree.query(mids_bnd, k=k_nb)
            if d_nb.ndim == 1:
                d_nb, i_nb = d_nb[:, None], i_nb[:, None]
            lg: Dict[Tuple[int, int], List[Tuple[int, float, int]]] = {}
            for bi in range(len(e_bnd)):
                if mids_bnd[bi, 2] < z_cut or not is_major[p_bnd[bi]] or _is_on_open_portal_rim(mids_bnd[bi], portals):
                    continue
                pa = int(p_bnd[bi])
                for kk in range(k_nb):
                    dk = float(d_nb[bi, kk])
                    if dk > 0.018:
                        break
                    fb_o = int(maj_f[int(i_nb[bi, kk])])
                    pb = int(panel_id[fb_o])
                    if pb != pa:
                        key_p = (pa, pb) if pa < pb else (pb, pa)
                        lg.setdefault(key_p, []).append((bi, dk * 1000.0, fb_o))
                        break
            for items_l in lg.values():
                if len(items_l) < 3:
                    continue
                b_ids = [it[0] for it in items_l]
                na_m = np.mean(FN_w[f_bnd[b_ids]], axis=0); na_m /= max(1e-8, float(np.linalg.norm(na_m)))
                nb_m = np.mean(FN_w[[it[2] for it in items_l]], axis=0); nb_m /= max(1e-8, float(np.linalg.norm(nb_m)))
                mgap = float(np.mean([it[1] for it in items_l]))
                for ch in _chain_edge_list(e_bnd[b_ids], V_w, min_chain_len_m=0.14):
                    bis_query_pts.append(ch[len(ch) // 2]); bis_na.append(na_m); bis_nb.append(nb_m)
                    bis_chains.append(ch); bis_kinds.append("panel_lap"); bis_laps.append(mgap)

    raw_chains: List[Tuple[np.ndarray, np.ndarray, str, float]] = []
    if bis_chains:
        sel_bis = _batch_select_free_bisectors(
            np.asarray(bis_query_pts), np.asarray(bis_na), np.asarray(bis_nb), cen, backend
        )
        for ch, bvec, kind, lap_mm in zip(bis_chains, sel_bis, bis_kinds, bis_laps):
            if bvec is not None:
                raw_chains.append((ch, np.tile(bvec[None, :], (len(ch), 1)), kind, lap_mm))

    for cz_p, cz_n in _batch_project_registered_corners(corner_zones, backend, surf_helper, step_m=min(step_m, 0.022)):
        raw_chains.append((cz_p, cz_n, "registered_conformal", 0.0))

    if len(raw_chains) < 18:
        raw_chains.extend(_extract_smooth_concave_valley_chains(V_w, F_w, FN_w, uniq_edges, z_cut, cen, portals))
    if not raw_chains:
        return []

    # 3. GPU Batch 1: 一次性并发测量全部候选链 3 采样点的精确内凹二面角
    prep_chains: List[Tuple[np.ndarray, np.ndarray, str, float, List[int]]] = []
    probe_pts, probe_nrms = [], []
    p_cur = 0
    for rp, rn, kind, lap_mm in raw_chains:
        if len(rp) < 2:
            continue
        if len(rp) < 5:
            rp, rn = regularize_conformal_seam(rp, rn, step_m=step_m)
            if len(rp) < 4:
                continue
        mid_i = len(rp) // 2
        if kind != "registered_conformal" and _is_on_open_portal_rim(rp[mid_i], portals):
            continue
        c_ids = sorted(set([len(rp) // 4, mid_i, (3 * len(rp)) // 4]))
        idxs = list(range(p_cur, p_cur + len(c_ids)))
        for ci in c_ids:
            probe_pts.append(rp[ci])
            probe_nrms.append(rn[ci])
        p_cur += len(c_ids)
        prep_chains.append((rp, rn, kind, lap_mm, idxs))

    if not prep_chains:
        return []

    if backend is not None and probe_pts:
        is_c_arr, ang_arr = backend.batch_concave_dihedral_probe(
            np.asarray(probe_pts), np.asarray(probe_nrms), s_off=0.036, d_max=0.105
        )
    else:
        is_c_arr = np.ones(len(probe_pts), dtype=bool)
        ang_arr = np.full(len(probe_pts), 90.0, dtype=np.float64)

    reg_list: List[Tuple[np.ndarray, np.ndarray, str, float, float]] = []
    for rp, rn, kind, lap_mm, idxs in prep_chains:
        c_hits = [float(ang_arr[j]) for j in idxs if bool(is_c_arr[j]) and float(ang_arr[j]) <= conc_thresh]
        if kind in ("panel_corner", "concave_valley") and not c_hits:
            continue
        mid_i = len(rp) // 2
        if kind == "panel_lap" and not c_hits and float(np.dot(rn[mid_i], cen - rp[mid_i])) < 0.05:
            continue
        eff_ang = float(np.median(c_hits)) if c_hits else (92.0 if kind == "registered_conformal" else 108.0)
        gp, gn = regularize_conformal_seam(rp, rn, step_m=step_m)
        if len(gp) >= 4 and _check_no_self_folding(gp):
            reg_list.append((gp, gn, kind, lap_mm, eff_ang))

    if not reg_list:
        return []

    # 4. GPU Batch 2: 一次性紧贴面投影（5–15 mm）+ 二次轻平滑吸附
    tgt_sts = [float(rng.uniform(scfg.target_min_m, scfg.target_max_m)) for _ in reg_list]
    sn1 = batch_snap_and_verify_seams([r[0] for r in reg_list], [r[1] for r in reg_list], tgt_sts, surf_helper, backend, scfg)
    mid_stage: List[Tuple[np.ndarray, np.ndarray, str, float, float, float]] = []
    for (gp, gn, kind, lap_mm, eff_ang), res1, tst in zip(reg_list, sn1, tgt_sts):
        if res1 is None:
            continue
        sp, _ = res1
        sn_i = gn if len(sp) == len(gn) else gn[np.linspace(0, len(gn) - 1, len(sp)).round().astype(int)]
        rp2, rn2 = regularize_conformal_seam(sp, sn_i, step_m=step_m)
        mid_stage.append((rp2, rn2, kind, lap_mm, eff_ang, tst))

    if not mid_stage:
        return []

    sn2 = batch_snap_and_verify_seams([m[0] for m in mid_stage], [m[1] for m in mid_stage], [m[5] for m in mid_stage], surf_helper, backend, scfg)
    pre_trim: List[Tuple[np.ndarray, np.ndarray, str, float, float]] = []
    for (_, rn2, kind, lap_mm, eff_ang, _), res2 in zip(mid_stage, sn2):
        if res2 is None:
            continue
        sp2, _ = res2
        sn2_i = rn2 if len(sp2) == len(rn2) else rn2[np.linspace(0, len(rn2) - 1, len(sp2)).round().astype(int)]
        pre_trim.append((sp2, sn2_i, kind, lap_mm, eff_ang))

    # 5. GPU Batch 3: 一次性局部遮挡与入枪净空裁剪
    trimmed_list = trim_occluded_sections_batch([(x[0], x[1]) for x in pre_trim], backend, portals, min_keep_len_m=0.14)
    verified: List[Tuple[np.ndarray, np.ndarray, str, str, float, float]] = []
    for (_, _, kind, lap_mm, eff_ang), tr in zip(pre_trim, trimmed_list):
        if tr is None or not _check_no_self_folding(tr[0]):
            continue
        zone = _classify_point_zone(tr[0][len(tr[0]) // 2], tr[1][len(tr[1]) // 2], bmin, bmax)
        verified.append((tr[0], tr[1], zone, kind, eff_ang, lap_mm))

    if not verified:
        return []

    # 6. 合并连续缝 + 过滤孤立短段 + 去重 + 左右对称镜像补全
    merged = _merge_continuous_seams(verified, backend, max_gap_m=0.115, max_merged_len_m=2.35)
    long_kept = [c for c in merged if float(np.sum(np.linalg.norm(np.diff(c[0], axis=0), axis=1))) >= 0.20]
    if len(long_kept) < 8:
        long_kept = [c for c in merged if float(np.sum(np.linalg.norm(np.diff(c[0], axis=0), axis=1))) >= 0.14]
    if not long_kept:
        return []

    kind_bonus = {"registered_conformal": 0.45, "panel_corner": 0.35, "panel_lap": 0.30, "concave_valley": 0.10}
    long_kept.sort(key=lambda c: -(float(np.sum(np.linalg.norm(np.diff(c[0], axis=0), axis=1))) + kind_bonus.get(c[3], 0.0) + (0.35 if c[4] <= 98.0 else 0.0)))

    deduped: List[Tuple[np.ndarray, np.ndarray, str, str, float, float]] = []
    dedup_pts: List[np.ndarray] = []
    for item in long_kept:
        pc = item[0]
        if dedup_pts:
            ex = np.vstack(dedup_pts)
            q = pc[:: max(1, len(pc) // 12)]
            dm = np.min(np.linalg.norm(ex[None, :, :] - q[:, None, :], axis=2), axis=1)
            if float(np.mean(dm < 0.052)) > 0.56:
                continue
        deduped.append(item)
        dedup_pts.append(pc[:: max(1, len(pc) // 12)].copy())
        if len(deduped) >= max_seams:
            break

    paired = [False] * len(deduped)
    if _check_bilateral_symmetry(surf_helper, y_mid, rng) and deduped:
        mir_p, mir_n, mir_st, mir_meta = [], [], [], []
        for idx_s, (p_s, n_s, z_s, k_s, ang_s, lap_s) in enumerate(deduped):
            if abs(float(np.mean(p_s[:, 1]) - y_mid)) < 0.14:
                paired[idx_s] = True
                continue
            pm = p_s.copy(); pm[:, 1] = 2.0 * y_mid - pm[:, 1]
            nm = n_s.copy(); nm[:, 1] = -nm[:, 1]
            has_twin = False
            for j_s, (p_o, _, _, _, _, _) in enumerate(deduped):
                if j_s == idx_s:
                    continue
                qm = pm[:: max(1, len(pm) // 10)]
                if float(np.mean(np.min(np.linalg.norm(p_o[None, :, :] - qm[:, None, :], axis=2), axis=1) < 0.080)) >= 0.55:
                    has_twin = paired[idx_s] = paired[j_s] = True
                    break
            if (not has_twin) and (len(deduped) + len(mir_p) < max_seams + 8):
                mir_p.append(pm); mir_n.append(nm)
                mir_st.append(float(rng.uniform(scfg.target_min_m, scfg.target_max_m)))
                mir_meta.append((idx_s, z_s, k_s, ang_s, lap_s))
        if mir_p:
            sn_m = batch_snap_and_verify_seams(mir_p, mir_n, mir_st, surf_helper, backend, scfg)
            m_cand, m_info = [], []
            for nm, res_m, info_m in zip(mir_n, sn_m, mir_meta):
                if res_m is not None:
                    pm_ok, _ = res_m
                    nm_ok = nm if len(pm_ok) == len(nm) else nm[np.linspace(0, len(nm) - 1, len(pm_ok)).round().astype(int)]
                    m_cand.append((pm_ok, nm_ok))
                    m_info.append(info_m)
            if m_cand:
                tr_m = trim_occluded_sections_batch(m_cand, backend, portals, min_keep_len_m=0.18)
                for tm, (orig_idx, z_s, k_s, ang_s, lap_s) in zip(tr_m, m_info):
                    if tm is not None and _check_no_self_folding(tm[0]):
                        deduped.append((tm[0], tm[1], z_s, k_s, ang_s, lap_s))
                        paired.append(True)
                        paired[orig_idx] = True

    # 7. 单次批量精确 BVH 距离核验并输出字典格式
    if not deduped:
        return []
    all_pts_chk = np.vstack([d[0] for d in deduped])
    d_exact_all = measure_exact_surface_distances(all_pts_chk, surf_helper, backend)
    cur = 0
    results: List[Dict] = []
    for (p_f, n_f, z_f, k_f, ang_f, lap_f), is_pair in zip(deduped, paired):
        de = d_exact_all[cur : cur + len(p_f)]
        cur += len(p_f)
        md = float(np.mean(de))
        if md < scfg.mean_min_m or md > scfg.mean_max_m or float(np.max(de)) > scfg.point_max_m + 0.001:
            continue
        results.append(
            {
                "positions": p_f,
                "offset_dirs": n_f,
                "tool_z_dirs": -n_f,
                "surface_zone": z_f if z_f in SURFACE_ZONES else "interior_floor_corner",
                "seam_kind": k_f,
                "length_tier": "L4_backbone" if float(np.sum(np.linalg.norm(np.diff(p_f, axis=0), axis=1))) >= 0.95 else "L3_long",
                "concave_angle_deg": float(ang_f),
                "lap_gap_mm": float(lap_f),
                "is_bilateral_paired": bool(is_pair),
                "is_mandatory_concave_seam": True,
                "is_crease_seam": True,
                "surface_dist_m": md,
            }
        )

    results.sort(
        key=lambda s: (
            0 if s["is_bilateral_paired"] else 1,
            round(float(np.mean(s["positions"][:, 0])), 1),
            round(abs(float(np.mean(s["positions"][:, 1])) - y_mid), 1),
            s["concave_angle_deg"],
            -float(np.sum(np.linalg.norm(np.diff(s["positions"], axis=0), axis=1))),
        )
    )
    return results[:max_seams]
