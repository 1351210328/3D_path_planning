"""
MP3D-Synth v6.0 Blender 5.2.6 LTS 载荷打包与 2×2 渲染合图导出器（Zero-Legacy）。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pinocchio as pin
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from ..storage import MP3Dv6Dataset, load_scene_v6


def find_blender_bin(explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(explicit)
    proj_root = Path(__file__).resolve().parents[3]
    for cand in (
        proj_root / ".tools" / "blender-5.2.6" / "blender",
        proj_root / ".cache" / "blender" / "blender-5.2.6-linux-x64" / "blender",
    ):
        if cand.exists():
            return cand
    sys_b = shutil.which("blender")
    if sys_b:
        return Path(sys_b)
    raise FileNotFoundError("未找到 Blender 可执行文件，请通过 --blender_bin 指定。")


def _select_hero_and_closeup(scene, kins, frame_indices: np.ndarray):
    assigns = scene.witness_assignments or []
    path_by_id = {p.meta.path_id: p for p in scene.paths}
    portal_by_id = {p.portal_id: p for p in scene.portals}
    best_h, best_hs = len(frame_indices) // 2, -1.0
    best_c, best_cs, best_info = best_h, -1.0, None
    for si, orig_f in enumerate(frame_indices):
        hs = 0.0
        for a in assigns:
            if a.start_frame_idx <= orig_f <= a.end_frame_idx:
                p = path_by_id.get(a.path_id)
                if p is not None and p.meta.is_interior:
                    hs += (5.0 if p.meta.is_cross_body else 3.2)
                    pid = a.entry_portal_id if a.entry_portal_id >= 0 else p.meta.portal_id
                    po = portal_by_id.get(pid)
                    if po is not None:
                        tcp_p, _ = kins[a.robot_id].fk_tcp(scene.witness_joint_trajs[a.robot_id, orig_f])
                        pc, pn = np.asarray(po.center), np.asarray(po.entry_normal)
                        di = float(np.dot(pc - tcp_p, pn))
                        cs = (6.0 if p.meta.is_cross_body else 1.5) + (2.0 if abs(pn[2]) < 0.5 else 0.6) + max(0.0, min(1.0, di)) * 2.5
                        if cs > best_cs:
                            best_cs, best_c = cs, si
                            best_info = (po, tcp_p, np.asarray(scene.robots[a.robot_id].base_position))
                else:
                    hs += 1.0
        if hs > best_hs:
            best_hs, best_h = hs, si

    wp_c = 0.5 * (scene.visual_mesh.bounds[0] + scene.visual_mesh.bounds[1])
    if best_info is not None:
        po, tcp_p, bp = best_info
        pc, pn, pu, pv = np.asarray(po.center), np.asarray(po.entry_normal), np.asarray(po.tangent_u), np.asarray(po.tangent_v)
        su = -1.0 if float(np.dot(bp - pc, pu)) >= 0.0 else 1.0
        cam = pc + pn * 2.05 + (su * 1.15) * pu + 0.72 * pv
        cam[2] = max(0.55, float(cam[2]))
        return best_h, best_c, 0.58 * pc + 0.42 * tcp_p, cam
    if scene.portals:
        po = scene.portals[0]
        pc, pn, pu = np.asarray(po.center), np.asarray(po.entry_normal), np.asarray(po.tangent_u)
        return best_h, best_h, pc, pc + pn * 1.55 + pu * 0.55 + np.array([0.0, 0.0, 0.35])
    return best_h, best_h, wp_c, wp_c + np.array([1.6, -1.6, 0.9])


def _build_payload(scene_dir: Path, payload_path: Path, max_frames: int = 80) -> Dict[str, Any]:
    scene = load_scene_v6(scene_dir, include_witness=True)
    kins = scene.build_kinematics()
    N, T, _ = scene.witness_joint_trajs.shape
    frame_indices = np.unique(np.linspace(0, T - 1, min(max_frames, T), dtype=int))
    F = len(frame_indices)
    hero_i, cu_i, cu_tgt, cu_cam = _select_hero_and_closeup(scene, kins, frame_indices)
    is_sm = str(scene.metadata.workpiece_source) == "procedural"
    arrays: Dict[str, Any] = {
        "num_robots": np.array(N, dtype=np.int32),
        "num_frames": np.array(F, dtype=np.int32),
        "hero_frame": np.array(hero_i, dtype=np.int32),
        "closeup_frame": np.array(cu_i, dtype=np.int32),
        "topology_family": np.array(scene.metadata.topology_family),
        "is_v5_smooth_sculpted": np.array(1 if is_sm else 0, dtype=np.int32),
        "wp_verts": np.asarray(scene.visual_mesh.vertices, dtype=np.float32),
        "wp_faces": np.asarray(scene.visual_mesh.faces, dtype=np.int32),
        "closeup_target": np.asarray(cu_tgt, dtype=np.float64),
        "closeup_cam": np.asarray(cu_cam, dtype=np.float64),
        "robots_meta_json": np.array(json.dumps([asdict(r) for r in scene.robots], ensure_ascii=False)),
        "paths_meta_json": np.array(json.dumps([asdict(p.meta) for p in scene.paths], ensure_ascii=False)),
    }
    bmin = scene.visual_mesh.bounds[0].copy()
    bmax = scene.visual_mesh.bounds[1].copy()
    for ri, kin in enumerate(kins):
        nc = len(kin.capsules_local)
        cp0 = np.zeros((F, nc, 3), dtype=np.float32)
        cp1 = np.zeros((F, nc, 3), dtype=np.float32)
        cr = np.array([float(c.radius) for c in kin.capsules_local], dtype=np.float32)
        cj = np.array([int(c.parent_joint_idx) for c in kin.capsules_local], dtype=np.int32)
        cg = np.array([str(getattr(c, "geom_type", "capsule")) for c in kin.capsules_local])
        cq = np.zeros((F, nc, 4), dtype=np.float32)
        lp = np.zeros((F, 7, 3), dtype=np.float32)
        lq = np.zeros((F, 7, 4), dtype=np.float32)
        tp = np.zeros((F, 3), dtype=np.float32)
        ta = np.zeros((F, 3), dtype=np.float32)
        lfids = [kin.model.getFrameId("base_link")] + [kin.model.getFrameId(f"link_{k+1}") for k in range(6)]
        for fi, of in enumerate(frame_indices):
            pin.forwardKinematics(kin.model, kin.data, scene.witness_joint_trajs[ri, of])
            pin.updateFramePlacements(kin.model, kin.data)
            for ci, fid in enumerate(kin.capsule_frame_ids):
                M = kin.data.oMf[fid]
                p0w, p1w = M.rotation @ kin._cap_p0[ci] + M.translation, M.rotation @ kin._cap_p1[ci] + M.translation
                cp0[fi, ci], cp1[fi, ci] = p0w, p1w
                if kin._cap_local_R[ci] is not None:
                    qw = Rotation.from_matrix(M.rotation @ kin._cap_local_R[ci]).as_quat()
                    cq[fi, ci] = [qw[3], qw[0], qw[1], qw[2]]
                    if int(cj[ci]) == 7:
                        ta[fi] = p1w
                else:
                    cq[fi, ci] = [1.0, 0.0, 0.0, 0.0]
            for lk, lfid in enumerate(lfids):
                Ml = kin.data.oMf[lfid]
                lp[fi, lk] = Ml.translation
                qw = Rotation.from_matrix(Ml.rotation).as_quat()
                lq[fi, lk] = [qw[3], qw[0], qw[1], qw[2]]
            tp[fi] = kin.data.oMf[kin.tcp_frame_id].translation
            if float(np.linalg.norm(ta[fi])) < 1e-6:
                ta[fi] = cp1[fi, nc - 1]
        bmin = np.minimum(bmin, cp0.reshape(-1, 3).min(axis=0) - 0.15)
        bmax = np.maximum(bmax, cp1.reshape(-1, 3).max(axis=0) + 0.15)
        arrays[f"r{ri}_cap_p0"], arrays[f"r{ri}_cap_p1"], arrays[f"r{ri}_cap_r"] = cp0, cp1, cr
        arrays[f"r{ri}_cap_jids"], arrays[f"r{ri}_cap_gtypes"], arrays[f"r{ri}_cap_quat_wxyz"] = cj, cg, cq
        arrays[f"r{ri}_link_pos"], arrays[f"r{ri}_link_quat_wxyz"] = lp, lq
        arrays[f"r{ri}_tcp_pos"], arrays[f"r{ri}_tip_apex_pos"] = tp, ta
    for p in scene.paths:
        arrays[f"path_{p.meta.path_id}_pos"] = np.asarray(p.positions, dtype=np.float32)
    arrays["scene_bbox_min"], arrays["scene_bbox_max"] = bmin, bmax
    payload_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(payload_path, **arrays)
    return asdict(scene.metadata)


def _load_font(sz: int):
    for c in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(c).exists():
            return ImageFont.truetype(c, size=sz)
    return ImageFont.load_default()


def _compose_sheet(views_dir: Path, out_png: Path, meta: Dict[str, Any]) -> None:
    files = [
        ("1. Isometric Overview (Solid)", views_dir / "view1_iso_front.png"),
        ("2. Opposite Rear Overview", views_dir / "view2_iso_rear.png"),
        ("3. X-Ray Translucent Cavity", views_dir / "view3_xray_cavity.png"),
        ("4. Close-Up Portal Threading", views_dir / "view4_portal_closeup.png"),
    ]
    imgs = [Image.open(p).convert("RGB") for _, p in files]
    w, h = imgs[0].size
    hdr, gap = 92, 10
    canvas = Image.new("RGB", (w * 2 + gap * 3, h * 2 + hdr + gap * 3), (244, 246, 249))
    draw = ImageDraw.Draw(canvas)
    ext = meta.get("workpiece_extents_m", [0.0, 0.0, 0.0])
    ver = meta.get("verification") or {}
    min_cl = float(ver.get("min_workpiece_clearance_m", 0.0)) * 1000.0
    int_pct = 100.0 * meta.get("num_interior_paths", 0) / max(1, meta.get("num_paths", 1))
    l1 = (
        f"MP3D-Synth v6.0 | {meta['scene_id']} [{meta['topology_family']} / {meta['topology_subtype']}]  "
        f"Tier:{meta.get('size_tier','?')} | {ext[0]:.2f}x{ext[1]:.2f}x{ext[2]:.2f}m | "
        f"R:{meta['num_robots']}(CAD:{meta.get('num_real_cad_robots',0)}) | {meta.get('backend_used','')}"
    )
    l2 = (
        f"2x Paths:{meta['num_paths']} (Int:{int_pct:.0f}% Mand:{meta.get('num_mandatory_concave_paths',0)} "
        f"L4:{meta.get('num_long_backbone_paths',0)} HO:{meta.get('num_handoff_paths',0)}) | "
        f"Len:{meta.get('total_path_length_m',0.0):.1f}m | Surf:{meta.get('avg_path_surface_dist_mm',0.0):.1f}mm | "
        f"Clr:{min_cl:.1f}mm | XY:({meta.get('x_balance_neg_ratio',0.5):.2f},{meta.get('y_balance_neg_ratio',0.5):.2f})"
    )
    draw.text((16, 15), l1, fill=(22, 28, 38), font=_load_font(17))
    draw.text((16, 52), l2, fill=(52, 62, 78), font=_load_font(13))
    fb = _load_font(16)
    for (lbl, _), im, (px, py) in zip(files, imgs, [(gap, hdr + gap), (w + gap * 2, hdr + gap), (gap, hdr + h + gap * 2), (w + gap * 2, hdr + h + gap * 2)]):
        canvas.paste(im, (px, py))
        draw.rectangle([px + 10, py + 10, px + 360, py + 42], fill=(20, 26, 36))
        draw.text((px + 20, py + 16), lbl, fill=(242, 246, 252), font=fb)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, optimize=True)


def render_v6_scene(
    scene_dir: Path,
    out_dir: Path,
    blender_bin: Path,
    samples: int = 48,
    res_x: int = 960,
    res_y: int = 640,
    max_frames: int = 80,
    gpu_index: Optional[int] = None,
    skip_existing: bool = True,
) -> Tuple[Path, Path]:
    proj_root = Path(__file__).resolve().parents[3]
    if skip_existing:
        existing_png = list(out_dir.glob(f"{scene_dir.name}_*_cycles4view.png"))
        existing_bl = list(out_dir.glob(f"{scene_dir.name}_*.blend"))
        if existing_png and existing_bl and existing_png[0].stat().st_size > 10000:
            print(f"[RenderV6] 跳过已完成: {existing_png[0].name}", flush=True)
            return existing_bl[0], existing_png[0]
    cache_tmp = proj_root / ".cache" / "tmp" / f"blender_v6_{scene_dir.name}"
    cache_home = proj_root / ".cache" / "home"
    cache_tmp.mkdir(parents=True, exist_ok=True); cache_home.mkdir(parents=True, exist_ok=True)
    payload_p = cache_tmp / "payload.npz"
    views_dir = cache_tmp / "views"
    meta = _build_payload(scene_dir, payload_p, max_frames=max_frames)
    tag = f"{meta['scene_id']}_{meta['topology_family']}_{meta['topology_subtype']}"
    blend_out = out_dir / f"{tag}.blend"
    png_out = out_dir / f"{tag}_cycles4view.png"
    b_script = Path(__file__).resolve().parent / "blender_exporter.py"
    env = os.environ.copy()
    env["HOME"] = str(cache_home)
    env["TMPDIR"] = str(cache_tmp)
    env["XDG_CACHE_HOME"] = str(proj_root / ".cache" / "xdg")
    env["XDG_CONFIG_HOME"] = str(proj_root / ".cache" / "xdg_cfg")
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))
    cmd = [
        str(blender_bin), "--background", "--factory-startup", "--python", str(b_script), "--",
        "--payload", str(payload_p), "--blend_out", str(blend_out), "--views_dir", str(views_dir),
        "--proj_root", str(proj_root), "--samples", str(samples), "--res_x", str(res_x), "--res_y", str(res_y),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Blender 渲染失败 ({scene_dir.name}): {res.stderr[-1500:]}")
    _compose_sheet(views_dir, png_out, meta)
    shutil.rmtree(cache_tmp, ignore_errors=True)
    print(f"[RenderV6] 完成: {blend_out.name} & {png_out.name} (gpu={gpu_index})", flush=True)
    return blend_out, png_out


def render_v6_dataset(
    dataset_dir: Path | str,
    output_dir: Path | str,
    blender_bin: Optional[str] = None,
    all_scenes: bool = True,
    max_scenes: int = 14,
    workers: int = 4,
    samples: int = 48,
) -> List[Path]:
    ds = MP3Dv6Dataset(dataset_dir, passed_only=True)
    out_dir = Path(output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    bb = find_blender_bin(blender_bin)
    recs = ds.records if all_scenes else ds.records[:max_scenes]
    # 查询空闲显存充足的 GPU 列表，强制每个 Blender 进程仅独占绑定一张卡防 OOM！
    gpu_ids: List[int] = []
    try:
        q = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=8, stderr=subprocess.DEVNULL,
        )
        rows = []
        for ln in q.strip().splitlines():
            ps = [p.strip() for p in ln.split(",")]
            if len(ps) == 2 and int(ps[1]) >= 8000:
                rows.append((int(ps[0]), int(ps[1])))
        rows.sort(key=lambda x: -x[1])
        gpu_ids = [r[0] for r in rows]
    except Exception:
        gpu_ids = []
    eff_workers = max(1, min(int(workers), len(gpu_ids) if gpu_ids else int(workers)))
    print(f"[RenderV6] 渲染 {len(recs)} 个场景 -> {out_dir} (workers={eff_workers}, gpus={gpu_ids}, blender={bb})", flush=True)

    def _job(pair):
        idx_j, r = pair
        gid = gpu_ids[idx_j % len(gpu_ids)] if gpu_ids else None
        return render_v6_scene(Path(dataset_dir) / r["rel_dir"], out_dir, bb, samples=samples, gpu_index=gid)[1]

    indexed = list(enumerate(recs))
    if eff_workers <= 1 or len(indexed) <= 1:
        return [_job(p) for p in indexed]
    with ThreadPoolExecutor(max_workers=eff_workers) as ex:
        return list(ex.map(_job, indexed))
