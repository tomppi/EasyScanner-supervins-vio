"""
CUDA 3D Gaussian Splatting trainer for EasyScanner PC Worker (`splat` mode).
Uses `gsplat` (e.g. gsplat 1.5.3+pt24cu124 on TOMPPIX RTX 3060 Ti) with:
  - BA-polished multi-camera poses (`splat_session.json`), Brown-Conrady undistortion,
    motion-smear filtering, optional foreground masks, and gentle exposure normalization
  - Laser cloud + BA+`cov6` anisotropic seeding, per-point adaptive kNN scales, and `scan_box.json` clipping
  - Exact Kerbl 11x11 Gaussian F.conv2d D-SSIM (`0.8 * L1 + 0.2 * (1 - SSIM)`),
    sparse laser `RGB+ED` depth supervision (`0.08 * L_depth`), progressive SH 0 -> 1 -> 2,
    and `gsplat.DefaultStrategy` (with Adam-moment-preserving fallback).

Exports:
  - `splat.ply`   : standard 3DGS binary little-endian PLY (f_dc_0..2, f_rest_0..23, opacity, scale_0..2, rot_0..3)
  - `scene.splat` : compact 32-byte/gaussian .splat for instant mobile/web viewing
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from gsplat.rendering import rasterization as gsplat_rasterization
    HAS_GSPLAT = True
except Exception:
    gsplat_rasterization = None
    HAS_GSPLAT = False

try:
    from gsplat.strategy import DefaultStrategy as GsplatDefaultStrategy
    HAS_GSPLAT_STRATEGY = True
except Exception:
    GsplatDefaultStrategy = None
    HAS_GSPLAT_STRATEGY = False

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except Exception:
    cv2 = None
    HAS_CV2 = False

try:
    from scipy.spatial import cKDTree  # type: ignore
    HAS_SCIPY_KDTREE = True
except Exception:
    cKDTree = None
    HAS_SCIPY_KDTREE = False

from trajectory import (
    _extract_dist5,
    build_splat_camera_lookup,
    load_ba_points_with_cov_meters,
    load_deltas_6dof,
    load_scan_box_aabb_m,
    resolve_splat_camera,
)


# ==============================================================================
# Undistortion, Foreground Masks & Exposure-Normalized View Loader
# ==============================================================================
def _undistort_image_np(
    arr: np.ndarray,
    K: np.ndarray,
    dist5: Tuple[float, float, float, float, float],
) -> np.ndarray:
    """Undistorts an HxWxC or HxW float32 array with 5-param Brown-Conrady `dist5`."""
    if HAS_CV2 and cv2 is not None:
        K64 = K.astype(np.float64)
        d64 = np.array(dist5, dtype=np.float64)
        out = cv2.undistort(arr, K64, d64, None, K64)
        return np.asarray(out, dtype=np.float32)

    # Exact PyTorch grid_sample fallback (zero cv2 dependency).
    H, W = arr.shape[:2]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    k1, k2, p1, p2, k3 = dist5
    ys = torch.arange(H, dtype=torch.float32)
    xs = torch.arange(W, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    xn = (gx - cx) / max(fx, 1e-6)
    yn = (gy - cy) / max(fy, 1e-6)
    r2 = xn * xn + yn * yn
    rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xy2 = 2.0 * xn * yn
    xd = xn * rad + p1 * xy2 + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + p2 * xy2
    ud = fx * xd + cx
    vd = fy * yd + cy
    gx_n = 2.0 * ud / max(W - 1, 1) - 1.0
    gy_n = 2.0 * vd / max(H - 1, 1) - 1.0
    grid = torch.stack([gx_n, gy_n], dim=-1).unsqueeze(0)

    if arr.ndim == 3:
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0)
        warped = F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return warped[0].permute(1, 2, 0).contiguous().numpy()
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    warped = F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return warped[0, 0].contiguous().numpy()


def _find_foreground_mask(masks_dir: Path, img_path: Path) -> Optional[Path]:
    if not masks_dir.is_dir():
        return None
    stem = img_path.stem
    for cand in (
        masks_dir / f"{stem}.png",
        masks_dir / f"{stem}_mask.png",
        masks_dir / f"{stem}.jpg",
        masks_dir / f"{stem}.pgm",
        masks_dir / img_path.name,
    ):
        if cand.is_file():
            return cand
    return None


def _load_splat_views(
    session_dir: Path,
    max_long_side: int = 1280,
) -> List[Dict[str, Any]]:
    from PIL import Image

    manifest_path = session_dir / "splat_session.json"
    photos_dir = session_dir / "splat_photos"
    masks_dir = session_dir / "masks"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}")
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    raw_frames = manifest.get("frames") or manifest.get("images") or []
    by_idx, by_label, fallback_cam = build_splat_camera_lookup(manifest)

    # First pass: collect valid entries with smear metadata so we filter > 4.0 px smear
    # while always retaining at least 6 views if available.
    candidates: List[Tuple[float, Dict[str, Any], Path, np.ndarray]] = []
    for entry in raw_frames:
        if not isinstance(entry, dict):
            continue
        fname = entry.get("file") or entry.get("image") or entry.get("filename")
        if not fname:
            continue
        img_path = photos_dir / Path(fname).name
        if not img_path.is_file():
            img_path = session_dir / fname
        if not img_path.is_file():
            continue

        raw_p = entry.get("vio_pose16") or entry.get("pose16")
        if isinstance(raw_p, list) and len(raw_p) == 16:
            M = np.array(raw_p, dtype=np.float64).reshape(4, 4)
        elif isinstance(raw_p, str) and len(raw_p.strip()) >= 20:
            arr = np.fromstring(raw_p, sep=" ", dtype=np.float64)
            if arr.size != 16:
                continue
            M = arr.reshape(4, 4)
        else:
            continue
        if not np.all(np.isfinite(M)):
            continue

        smear_raw = entry.get("pixel_smear_px")
        try:
            smear_px = float(smear_raw) if smear_raw is not None else 0.0
            if not math.isfinite(smear_px):
                smear_px = 0.0
        except Exception:
            smear_px = 0.0
        candidates.append((smear_px, entry, img_path, M))

    if not candidates:
        return []

    crisp = [c for c in candidates if c[0] <= 4.0]
    if len(crisp) >= 6 or len(candidates) <= 6:
        selected = crisp if len(crisp) >= min(6, len(candidates)) else sorted(candidates, key=lambda c: c[0])[:6]
    else:
        selected = sorted(candidates, key=lambda c: c[0])[: max(6, len(crisp))]

    views: List[Dict[str, Any]] = []
    ev_list: List[Optional[float]] = []

    for smear_px, entry, img_path, M in selected:
        cam = resolve_splat_camera(entry, by_idx, by_label, fallback_cam)
        fx = float(entry.get("fx") or cam.get("fx", 0.0))
        fy = float(entry.get("fy") or cam.get("fy", 0.0))
        cx = float(entry.get("cx") or cam.get("cx", 0.0))
        cy = float(entry.get("cy") or cam.get("cy", 0.0))
        has_entry_k = bool(entry.get("fx") and entry.get("fy"))
        cw = float(entry.get("width", 0.0) if has_entry_k else cam.get("width", 0.0))
        ch = float(entry.get("height", 0.0) if has_entry_k else cam.get("height", 0.0))
        dist5 = _extract_dist5(entry, cam)

        im = Image.open(img_path).convert("RGB")
        ow, oh = im.size
        if fx <= 10.0 or fy <= 10.0:
            fx = fy = 0.85 * max(ow, oh)
            cx = ow * 0.5
            cy = oh * 0.5
            cw, ch = float(ow), float(oh)
        elif cw > 10.0 and ch > 10.0 and (abs(cw - ow) > 2 or abs(ch - oh) > 2):
            sx = ow / cw
            sy = oh / ch
            fx *= sx
            fy *= sy
            cx *= sx
            cy *= sy

        long_side = max(ow, oh)
        if max_long_side > 0 and long_side > max_long_side:
            sc = float(max_long_side) / float(long_side)
            nw = max(64, int(round(ow * sc)))
            nh = max(64, int(round(oh * sc)))
            im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            fx *= nw / float(ow)
            fy *= nh / float(oh)
            cx *= nw / float(ow)
            cy *= nh / float(oh)
            ow, oh = nw, nh

        rgb = np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

        mask_arr: Optional[np.ndarray] = None
        mask_path = _find_foreground_mask(masks_dir, img_path)
        if mask_path is not None:
            try:
                mim = Image.open(mask_path).convert("L")
                if mim.size != (ow, oh):
                    mim = mim.resize((ow, oh), Image.Resampling.BILINEAR)
                mask_arr = np.clip(np.asarray(mim, dtype=np.float32) * (1.0 / 255.0), 0.0, 1.0)
            except Exception:
                mask_arr = None

        # Undistort RGB (and matching foreground mask) when Brown-Conrady distortion is non-zero.
        undistorted = False
        if dist5 is not None:
            try:
                rgb = np.clip(_undistort_image_np(rgb, K, dist5), 0.0, 1.0)
                if mask_arr is not None:
                    mask_arr = np.clip(_undistort_image_np(mask_arr, K, dist5), 0.0, 1.0)
                undistorted = True
            except Exception:
                undistorted = False

        ts_ns = entry.get("sensor_timestamp_ns") or entry.get("ts_ns") or entry.get("timestamp_ns")
        ev_val: Optional[float] = None
        try:
            exp_ns = float(entry.get("exposure_ns") or 0.0)
            iso_v = float(entry.get("iso") or 0.0)
            if math.isfinite(exp_ns) and math.isfinite(iso_v) and exp_ns > 1e3 and iso_v > 1.0:
                ev_val = (exp_ns * 1e-6) * (iso_v / 100.0)
        except Exception:
            ev_val = None
        ev_list.append(ev_val)

        views.append(
            {
                "name": img_path.name,
                "ts_ns": int(ts_ns) if ts_ns is not None else 0,
                "w2c": M.astype(np.float32),
                "K": K,
                "width": ow,
                "height": oh,
                "rgb": rgb,
                "mask": mask_arr,
                "smear_px": smear_px,
                "undistorted": undistorted,
            }
        )

    # Gentle exposure normalization when exposure_ns * iso varies meaningfully across views.
    valid_evs = [e for e in ev_list if e is not None and e > 1e-6]
    if len(valid_evs) >= max(3, len(views) // 2):
        ev_min = min(valid_evs)
        ev_max = max(valid_evs)
        if ev_min > 1e-6 and (ev_max / ev_min) > 1.15:
            ev_med = float(np.median(valid_evs))
            for v, ev in zip(views, ev_list):
                if ev is not None and ev > 1e-6:
                    # sRGB gamma-aware gentle gain clamped tightly to avoid blowing highlights.
                    gain = float(np.clip((ev_med / ev) ** (1.0 / 2.2), 0.72, 1.38))
                    v["rgb"] = np.clip(v["rgb"] * gain, 0.0, 1.0).astype(np.float32)

    return views


# ==============================================================================
# Laser + BA+cov6 Seeding, kNN Adaptive Scales & Sparse Laser Depth Maps
# ==============================================================================
def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Converts a 3x3 proper rotation matrix to a unit quaternion `[w, x, y, z]`."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    qn = float(np.linalg.norm(q))
    if qn <= 1e-12 or not np.all(np.isfinite(q)):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return (q / qn).astype(np.float32)


def _compute_knn_radii(
    xyz: np.ndarray,
    device: torch.device,
    k: int = 3,
) -> np.ndarray:
    """Computes per-point adaptive scale from mean distance to `k` nearest neighbors."""
    N = xyz.shape[0]
    if N <= k:
        return np.full(N, 0.004, dtype=np.float32)
    if HAS_SCIPY_KDTREE and cKDTree is not None:
        tree = cKDTree(xyz.astype(np.float64))
        dists, _ = tree.query(xyz.astype(np.float64), k=k + 1)
        mean_d = np.mean(dists[:, 1:], axis=1).astype(np.float32)
        return np.clip(mean_d * 0.65, 0.0008, 0.025).astype(np.float32)

    # Chunked GPU torch.cdist fallback (zero scipy dependency).
    with torch.no_grad():
        pts = torch.from_numpy(np.ascontiguousarray(xyz, dtype=np.float32)).to(device)
        out = torch.empty(N, device=device, dtype=torch.float32)
        chunk = 1024
        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            dmat = torch.cdist(pts[i:j], pts)  # [C, N]
            vals, _ = torch.topk(dmat, k=k + 1, dim=1, largest=False)
            out[i:j] = vals[:, 1:].mean(dim=1)
        mean_d = out.cpu().numpy()
    return np.clip(mean_d * 0.65, 0.0008, 0.025).astype(np.float32)


def _load_ply_xyz_meters_auto(
    ply_path: Path,
    max_points: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Loads PLY XYZ (+ optional cov6), converting mm -> m automatically when extent > 5.0."""
    pts, cov6 = load_ba_points_with_cov_meters(ply_path, max_points=max_points)
    if pts is None or len(pts) < 10:
        return None, None
    extent = float(np.max(np.ptp(pts, axis=0)))
    if extent > 5.0:
        pts = pts * 1e-3
        if cov6 is not None:
            cov6 = cov6 * 1e-6
    return pts.astype(np.float32), (cov6.astype(np.float64) if cov6 is not None else None)


def _find_laser_cloud_ply(
    session_dir: Path,
    explicit_laser_ply: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Optional[Path]:
    cands: List[Path] = []
    if explicit_laser_ply is not None:
        cands.append(Path(explicit_laser_ply))
    for d in (output_dir, session_dir):
        if d is None:
            continue
        for nm in ("fusion-cloud.ply", "laser-only.ply", "laser_cloud.ply"):
            cands.append(Path(d) / nm)
    for p in cands:
        if p.is_file() and p.stat().st_size >= 64:
            return p
    return None


def _load_seed_gaussians(
    session_dir: Path,
    views: List[Dict[str, Any]],
    device: torch.device,
    laser_ply_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Loads metric 3D seed points from cleaned laser cloud (~24k pts) + `ba_object_points.ply` (with
    anisotropic `cov6` scales/rotations when valid) + optional `stereo_init.ply`.
    Clips distant floaters outside `scan_box.json` (+60 mm) when present, computes per-point
    adaptive kNN scales, and assigns Z-buffered initial colors from training views.

    Returns: `(xyz [N,3], rgb [N,3], init_scales [N,3], init_quats [N,4], laser_depth_pts_m or None)`.
    """
    xyz_chunks: List[np.ndarray] = []
    cov6_chunks: List[Optional[np.ndarray]] = []
    laser_depth_pts: Optional[np.ndarray] = None

    found_laser = _find_laser_cloud_ply(session_dir, laser_ply_path, output_dir)
    if found_laser is not None:
        dense_las, _ = _load_ply_xyz_meters_auto(found_laser, max_points=180000)
        if dense_las is not None and len(dense_las) >= 50:
            laser_depth_pts = dense_las
            step_l = max(1, len(dense_las) // 24000)
            las_seed = dense_las[::step_l][:24000]
            xyz_chunks.append(las_seed)
            cov6_chunks.append(None)

    ba_pts, ba_cov6 = _load_ply_xyz_meters_auto(session_dir / "ba_object_points.ply", max_points=30000)
    if ba_pts is not None and len(ba_pts) >= 10:
        xyz_chunks.append(ba_pts)
        cov6_chunks.append(ba_cov6)

    stereo_pts, _ = _load_ply_xyz_meters_auto(session_dir / "stereo_init.ply", max_points=24000)
    if stereo_pts is not None and len(stereo_pts) >= 10:
        xyz_chunks.append(stereo_pts)
        cov6_chunks.append(None)

    if xyz_chunks:
        xyz = np.vstack(xyz_chunks).astype(np.float32)
        cov6_all = np.zeros((len(xyz), 6), dtype=np.float64)
        off = 0
        for pts_c, cov_c in zip(xyz_chunks, cov6_chunks):
            n_c = len(pts_c)
            if cov_c is not None and len(cov_c) == n_c:
                cov6_all[off : off + n_c] = cov_c
            off += n_c
    else:
        # Fallback: sample a sphere of metric points in front of camera centers.
        centers = []
        look_dirs = []
        for v in views:
            R = v["w2c"][:3, :3]
            t = v["w2c"][:3, 3]
            c = -R.T @ t
            centers.append(c)
            look_dirs.append(R.T @ np.array([0.0, 0.0, 1.0], dtype=np.float32))
        c_mean = np.mean(centers, axis=0)
        d_mean = np.mean(look_dirs, axis=0)
        d_mean /= max(1e-6, float(np.linalg.norm(d_mean)))
        target = c_mean + d_mean * 0.45
        rng = np.random.default_rng(42)
        xyz = (target[None, :] + rng.normal(0.0, 0.12, size=(12000, 3))).astype(np.float32)
        cov6_all = np.zeros((len(xyz), 6), dtype=np.float64)

    # Softly clip distant background floaters outside `scan_box.json` (+60 mm pad) if >= 30% survive.
    delta_list: List[np.ndarray] = []
    for dname in ("ba_deltas_6dof.bin", "p2pl_deltas_6dof.bin"):
        dp = session_dir / dname
        if dp.is_file():
            darr = load_deltas_6dof(dp)
            if darr.shape[0] > 0:
                delta_list.append(darr)
    box_aabb = load_scan_box_aabb_m(session_dir, deltas=delta_list if delta_list else None, pad_m=0.060)
    if box_aabb is not None and len(xyz) >= 100:
        lo = np.array(box_aabb[:3], dtype=np.float32)
        hi = np.array(box_aabb[3:6], dtype=np.float32)
        in_box = np.all((xyz >= lo[None, :]) & (xyz <= hi[None, :]), axis=1)
        if int(np.count_nonzero(in_box)) >= max(300, int(len(xyz) * 0.30)):
            xyz = xyz[in_box]
            cov6_all = cov6_all[in_box]
        if laser_depth_pts is not None:
            in_b_l = np.all((laser_depth_pts >= lo[None, :]) & (laser_depth_pts <= hi[None, :]), axis=1)
            if int(np.count_nonzero(in_b_l)) >= max(300, int(len(laser_depth_pts) * 0.30)):
                laser_depth_pts = laser_depth_pts[in_b_l]

    N = xyz.shape[0]
    knn_r = _compute_knn_radii(xyz, device=device, k=3)
    init_scales = np.repeat(knn_r[:, None], 3, axis=1).astype(np.float32)
    init_quats = np.zeros((N, 4), dtype=np.float32)
    init_quats[:, 0] = 1.0

    # Initialize BA points with anisotropic covariance eigenvalues/eigenvectors when `cov6` is valid.
    valid_cov = (
        (cov6_all[:, 0] > 0.0)
        & (cov6_all[:, 3] > 0.0)
        & (cov6_all[:, 5] > 0.0)
        & np.all(np.isfinite(cov6_all), axis=1)
    )
    if np.any(valid_cov):
        idxs = np.nonzero(valid_cov)[0]
        c = cov6_all[idxs]
        mats = np.zeros((len(idxs), 3, 3), dtype=np.float64)
        mats[:, 0, 0] = c[:, 0]; mats[:, 0, 1] = c[:, 1]; mats[:, 0, 2] = c[:, 2]
        mats[:, 1, 0] = c[:, 1]; mats[:, 1, 1] = c[:, 3]; mats[:, 1, 2] = c[:, 4]
        mats[:, 2, 0] = c[:, 2]; mats[:, 2, 1] = c[:, 4]; mats[:, 2, 2] = c[:, 5]
        evals, evecs = np.linalg.eigh(mats)  # [M, 3], [M, 3, 3]
        sig = np.sqrt(np.clip(evals, 1e-8, 0.025 ** 2)).astype(np.float32)
        # Blend covariance std gently with local kNN radius so sparse regions still close cleanly.
        knn_m = knn_r[idxs, None]
        aniso = np.clip(np.maximum(sig, 0.5 * knn_m), 0.001, 0.025)
        init_scales[idxs] = aniso
        dets = np.linalg.det(evecs)
        for k_i, orig_i in enumerate(idxs):
            R_e = evecs[k_i]
            if dets[k_i] < 0.0:
                R_e = R_e.copy()
                R_e[:, 0] = -R_e[:, 0]
            init_quats[orig_i] = _rotmat_to_quat_wxyz(R_e)

    # Color seed points via coarse Z-buffered projection into up to 20 undistorted training views.
    r_acc = np.zeros(N, dtype=np.float32)
    g_acc = np.zeros(N, dtype=np.float32)
    b_acc = np.zeros(N, dtype=np.float32)
    w_acc = np.zeros(N, dtype=np.float32)
    step = max(1, len(views) // 20)
    for v in views[::step]:
        R = v["w2c"][:3, :3]
        t = v["w2c"][:3, 3]
        K = v["K"]
        W, H = v["width"], v["height"]
        Pc = xyz @ R.T + t[None, :]
        z = Pc[:, 2]
        ok = (z > 0.05) & (z < 2.5)
        if not np.any(ok):
            continue
        idx = np.nonzero(ok)[0]
        zv = z[idx]
        u = K[0, 0] * (Pc[idx, 0] / zv) + K[0, 2]
        vv = K[1, 1] * (Pc[idx, 1] / zv) + K[1, 2]
        inb = (u >= 1.0) & (u < W - 1.0) & (vv >= 1.0) & (vv < H - 1.0)
        if not np.any(inb):
            continue
        idx = idx[inb]
        zv = zv[inb]
        ui = np.rint(u[inb]).astype(np.int32)
        vi = np.rint(vv[inb]).astype(np.int32)

        # Coarse 4px Z-buffer prevents back-face seeds picking up front textures.
        ds = 4
        zw = max(1, (W + ds - 1) // ds)
        zh = max(1, (H + ds - 1) // ds)
        zu = np.clip(ui // ds, 0, zw - 1)
        zvg = np.clip(vi // ds, 0, zh - 1)
        zbuf = np.full(zh * zw, np.inf, dtype=np.float32)
        np.minimum.at(zbuf, zvg * zw + zu, zv)
        unocc = zv <= (zbuf[zvg * zw + zu] + 0.012)
        if not np.any(unocc):
            continue
        idx = idx[unocc]
        ui = ui[unocc]
        vi = vi[unocc]
        c_rgb = v["rgb"][vi, ui]
        r_acc[idx] += c_rgb[:, 0]
        g_acc[idx] += c_rgb[:, 1]
        b_acc[idx] += c_rgb[:, 2]
        w_acc[idx] += 1.0

    colors = np.full((N, 3), 0.5, dtype=np.float32)
    has = w_acc > 0.0
    colors[has, 0] = r_acc[has] / w_acc[has]
    colors[has, 1] = g_acc[has] / w_acc[has]
    colors[has, 2] = b_acc[has] / w_acc[has]
    return xyz, np.clip(colors, 0.02, 0.98), init_scales, init_quats, laser_depth_pts


def _precompute_laser_depth_maps(
    laser_pts_m: Optional[np.ndarray],
    views: List[Dict[str, Any]],
) -> Optional[List[np.ndarray]]:
    """Precomputes sparse Z-buffered per-view laser depth maps (metres, 0 = invalid)."""
    if laser_pts_m is None or len(laser_pts_m) < 500:
        return None
    depth_maps: List[np.ndarray] = []
    valid_views = 0
    for v in views:
        W, H = v["width"], v["height"]
        R = v["w2c"][:3, :3]
        t = v["w2c"][:3, 3]
        K = v["K"]
        Pc = laser_pts_m @ R.T + t[None, :]
        z = Pc[:, 2]
        ok = (z > 0.05) & (z < 2.5)
        dmap = np.zeros((H, W), dtype=np.float32)
        if np.any(ok):
            idx = np.nonzero(ok)[0]
            zv = z[idx]
            u = K[0, 0] * (Pc[idx, 0] / zv) + K[0, 2]
            vv = K[1, 1] * (Pc[idx, 1] / zv) + K[1, 2]
            inb = (u >= 0.0) & (u < W - 0.5) & (vv >= 0.0) & (vv < H - 0.5)
            if np.any(inb):
                ui = np.rint(u[inb]).astype(np.int32)
                vi = np.rint(vv[inb]).astype(np.int32)
                zv_in = zv[inb]
                flat = np.full(H * W, np.inf, dtype=np.float32)
                np.minimum.at(flat, vi * W + ui, zv_in)
                d2d = flat.reshape(H, W)
                valid_px = np.isfinite(d2d)
                dmap[valid_px] = d2d[valid_px]
                if int(np.count_nonzero(valid_px)) >= 50:
                    valid_views += 1
        depth_maps.append(dmap)
    return depth_maps if valid_views >= 3 else None


# ==============================================================================
# Exact Kerbl 11x11 Gaussian F.conv2d D-SSIM
# ==============================================================================
def _create_gaussian_window(
    window_size: int = 11,
    sigma: float = 1.5,
    channels: int = 3,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coords = torch.arange(window_size, dtype=torch.float32, device=dev) - float(window_size // 2)
    g1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1).contiguous()


def _ssim_kerbl(
    pred_hwc: torch.Tensor,
    gt_hwc: torch.Tensor,
    window: torch.Tensor,
    weight_hw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Exact Kerbl et al. 11x11 Gaussian F.conv2d SSIM (`sigma=1.5`, `C1=0.01^2`, `C2=0.03^2`
    strictly inside the denominator factors — never avg_pool2d, never +1e-6 outside denominator).
    """
    x = pred_hwc.permute(2, 0, 1).unsqueeze(0)
    y = gt_hwc.permute(2, 0, 1).unsqueeze(0)
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=3)
    mu_y = F.conv2d(y, window, padding=pad, groups=3)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = torch.clamp(F.conv2d(x * x, window, padding=pad, groups=3) - mu_x2, min=0.0)
    sigma_y2 = torch.clamp(F.conv2d(y * y, window, padding=pad, groups=3) - mu_y2, min=0.0)
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=3) - mu_xy
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = ((2.0 * mu_xy + C1) * (2.0 * sigma_xy + C2)) / (
        (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    )
    if weight_hw is not None:
        w = weight_hw.unsqueeze(0).unsqueeze(0)
        return (ssim_map * w).sum() / torch.clamp(w.sum() * 3.0, min=1e-6)
    return ssim_map.mean()


# ==============================================================================
# 3DGS PLY (SH0 + optional SH_rest) & Compact .splat Exporters
# ==============================================================================
def _export_3dgs_ply(
    out_path: Path,
    means: np.ndarray,
    log_scales: np.ndarray,
    quats: np.ndarray,
    opacities_logit: np.ndarray,
    sh0: np.ndarray,
    sh_rest: Optional[np.ndarray] = None,
):
    """
    Writes standard 3DGS binary little-endian PLY:
      x, y, z, nx, ny, nz, f_dc_0..2, [f_rest_0..23], opacity, scale_0..2, rot_0..3.
    `sh0` is `[N, 3]`, optional `sh_rest` is `[N, K, 3]` (exported channel-major per 3DGS spec).
    """
    N = means.shape[0]
    has_rest = sh_rest is not None and sh_rest.ndim == 3 and sh_rest.shape[0] == N and sh_rest.shape[1] > 0
    n_rest = int(sh_rest.shape[1] * 3) if has_rest and sh_rest is not None else 0

    rest_hdr = "".join(f"property float f_rest_{i}\n" for i in range(n_rest))
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {N}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        f"{rest_hdr}"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")

    arr = np.zeros((N, 17 + n_rest), dtype="<f4")
    arr[:, 0:3] = means
    arr[:, 6:9] = sh0
    if has_rest and sh_rest is not None:
        # Standard 3DGS channel-major ordering: [R_0..R_{K-1}, G_0..G_{K-1}, B_0..B_{K-1}].
        arr[:, 9 : 9 + n_rest] = sh_rest.transpose(0, 2, 1).reshape(N, n_rest)
    off = 9 + n_rest
    arr[:, off] = opacities_logit
    arr[:, off + 1 : off + 4] = log_scales
    arr[:, off + 4 : off + 8] = quats

    tmp = out_path.with_suffix(".ply.tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        arr.tofile(f)
    os.replace(tmp, out_path)


def _export_compact_splat(
    out_path: Path,
    means: np.ndarray,
    log_scales: np.ndarray,
    quats: np.ndarray,
    opacities_logit: np.ndarray,
    sh0: np.ndarray,
):
    """Writes standard 32-byte/Gaussian .splat format (pos3f, scale3f, rgba4u8, rot4u8)."""
    C0 = 0.28209479177387814
    scales = np.exp(np.clip(log_scales, -10.0, 2.0)).astype("<f4")
    alpha = 1.0 / (1.0 + np.exp(-np.clip(opacities_logit, -15.0, 15.0)))
    rgb = np.clip(0.5 + C0 * sh0, 0.0, 1.0)

    # Sort descending by importance (volume * opacity) per standard .splat convention.
    vol = scales[:, 0] * scales[:, 1] * scales[:, 2]
    order = np.argsort(-(vol * alpha))
    means_s = means[order].astype("<f4")
    scales_s = scales[order]
    rgb_s = np.clip(rgb[order] * 255.0, 0, 255).astype(np.uint8)
    alpha_s = np.clip(alpha[order] * 255.0, 0, 255).astype(np.uint8)
    q = quats[order]
    qn = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.maximum(qn, 1e-8)
    q_u8 = np.clip(q * 128.0 + 128.0, 0, 255).astype(np.uint8)

    N = means_s.shape[0]
    dtype = np.dtype(
        [
            ("pos", "<f4", 3),
            ("scale", "<f4", 3),
            ("rgba", "u1", 4),
            ("rot", "u1", 4),
        ]
    )
    buf = np.empty(N, dtype=dtype)
    buf["pos"] = means_s
    buf["scale"] = scales_s
    buf["rgba"][:, 0:3] = rgb_s
    buf["rgba"][:, 3] = alpha_s
    buf["rot"] = q_u8

    tmp = out_path.with_suffix(".splat.tmp")
    with open(tmp, "wb") as f:
        buf.tofile(f)
    os.replace(tmp, out_path)


# ==============================================================================
# Adam-Moment-Preserving Fallback Densification Helper
# ==============================================================================
def _replace_param_preserve_adam(
    optimizer: torch.optim.Adam,
    old_param: torch.nn.Parameter,
    new_tensor: torch.Tensor,
    keep_mask: torch.Tensor,
    n_appended: int,
) -> torch.nn.Parameter:
    """
    Replaces a parameter in `optimizer` while preserving `exp_avg`, `exp_avg_sq`, and `step`
    for all kept Gaussians and zero-initializing moments only for newly added Gaussians.
    """
    new_param = torch.nn.Parameter(new_tensor.detach().clone())
    old_state = optimizer.state.pop(old_param, None)
    for group in optimizer.param_groups:
        for i, p in enumerate(group["params"]):
            if p is old_param:
                group["params"][i] = new_param
                break
    if old_state:
        new_state: Dict[str, Any] = {}
        for k, v in old_state.items():
            if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == keep_mask.shape[0]:
                kept_v = v[keep_mask]
                if n_appended > 0:
                    zeros = torch.zeros((n_appended,) + v.shape[1:], device=v.device, dtype=v.dtype)
                    new_state[k] = torch.cat([kept_v, zeros], dim=0)
                else:
                    new_state[k] = kept_v.clone()
            else:
                new_state[k] = v
        optimizer.state[new_param] = new_state
    return new_param


# ==============================================================================
# Main CUDA 3DGS Training Pipeline
# ==============================================================================
def train_gaussian_splat_cuda(
    session_dir: Path,
    out_ply_path: Path,
    out_splat_path: Path,
    steps: int = 3500,
    max_long_side: int = 1024,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    laser_ply_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 3DGS Splat training (torch.cuda.is_available() is False)")
    if not HAS_GSPLAT or gsplat_rasterization is None:
        raise RuntimeError("gsplat is not installed in the active Python environment")

    t0 = time.time()
    device = torch.device("cuda")
    if progress_cb:
        progress_cb(66, "Loading & undistorting high-res photos for CUDA 3DGS training...")

    views = _load_splat_views(session_dir, max_long_side=max_long_side)
    if len(views) < 3:
        raise RuntimeError(f"Need at least 3 posed photos for Splat training (found {len(views)})")

    seed_xyz, seed_rgb, init_scales, init_quats, laser_depth_pts = _load_seed_gaussians(
        session_dir=session_dir,
        views=views,
        device=device,
        laser_ply_path=laser_ply_path,
        output_dir=out_ply_path.parent,
    )
    N = seed_xyz.shape[0]

    # Scene scale for means LR and densification thresholds.
    span = float(np.linalg.norm(np.percentile(seed_xyz, 90, axis=0) - np.percentile(seed_xyz, 10, axis=0)))
    scene_scale = max(0.25, span)
    C0 = 0.28209479177387814
    init_sh0 = ((seed_rgb - 0.5) / C0).astype(np.float32)[:, None, :]  # [N, 1, 3]
    init_shN = np.zeros((N, 8, 3), dtype=np.float32)                   # [N, 8, 3] for SH degree 2

    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.from_numpy(seed_xyz).to(device)),
            "scales": torch.nn.Parameter(torch.from_numpy(np.log(np.clip(init_scales, 1e-4, 0.1))).to(device)),
            "quats": torch.nn.Parameter(torch.from_numpy(init_quats).to(device)),
            "opacities": torch.nn.Parameter(torch.full((N,), -0.6, device=device, dtype=torch.float32)),
            "sh0": torch.nn.Parameter(torch.from_numpy(init_sh0).to(device)),
            "shN": torch.nn.Parameter(torch.from_numpy(init_shN).to(device)),
        }
    )

    means_lr_init = 1.6e-4 * scene_scale
    means_lr_final = 1.6e-6 * scene_scale
    optimizers: Dict[str, torch.optim.Adam] = {
        "means": torch.optim.Adam([{"params": [params["means"]], "lr": means_lr_init, "name": "means"}], eps=1e-15),
        "scales": torch.optim.Adam([{"params": [params["scales"]], "lr": 5.0e-3, "name": "scales"}], eps=1e-15),
        "quats": torch.optim.Adam([{"params": [params["quats"]], "lr": 1.0e-3, "name": "quats"}], eps=1e-15),
        "opacities": torch.optim.Adam([{"params": [params["opacities"]], "lr": 5.0e-2, "name": "opacities"}], eps=1e-15),
        "sh0": torch.optim.Adam([{"params": [params["sh0"]], "lr": 2.5e-3, "name": "sh0"}], eps=1e-15),
        "shN": torch.optim.Adam([{"params": [params["shN"]], "lr": 2.5e-3 / 20.0, "name": "shN"}], eps=1e-15),
    }

    # Precompute sparse per-view Z-buffered laser depth maps for RGB+ED supervision.
    depth_maps_np = _precompute_laser_depth_maps(laser_depth_pts, views)
    use_laser_depth = depth_maps_np is not None

    # Stage training views (+ masks + laser depth maps) on GPU when comfortably under 1.5 GB.
    est_bytes = sum(v["rgb"].nbytes for v in views)
    if depth_maps_np is not None:
        est_bytes += sum(d.nbytes for d in depth_maps_np)
    keep_on_gpu = est_bytes < 1_500_000_000
    stage_dev = device if keep_on_gpu else torch.device("cpu")
    gt_imgs = [torch.from_numpy(v["rgb"]).to(stage_dev) for v in views]
    gt_masks: List[Optional[torch.Tensor]] = [
        (torch.from_numpy(v["mask"]).to(stage_dev) if v.get("mask") is not None else None)
        for v in views
    ]
    gt_depths: Optional[List[torch.Tensor]] = (
        [torch.from_numpy(d).to(stage_dev) for d in depth_maps_np]
        if depth_maps_np is not None
        else None
    )
    viewmats = [torch.from_numpy(v["w2c"]).unsqueeze(0).to(device) for v in views]
    Ks = [torch.from_numpy(v["K"]).unsqueeze(0).to(device) for v in views]
    dims = [(v["width"], v["height"]) for v in views]

    # Exact Kerbl 11x11 Gaussian D-SSIM window on GPU.
    ssim_window = _create_gaussian_window(window_size=11, sigma=1.5, channels=3, device=device)

    # Prefer gsplat.DefaultStrategy when available; fall back cleanly to Adam-moment-preserving refinement.
    max_gaussians = 200000
    strategy = None
    strategy_state = None
    use_default_strategy = False
    if HAS_GSPLAT_STRATEGY and GsplatDefaultStrategy is not None:
        try:
            refine_stop = min(2400, int(steps * 0.72))
            reset_every = 1500 if steps >= 2200 else (steps + 100)
            strategy = GsplatDefaultStrategy(
                refine_start_iter=400,
                refine_stop_iter=refine_stop,
                refine_every=100,
                reset_every=reset_every,
                prune_opa=0.015,
                grow_grad2d=0.00025,
                grow_scale3d=0.015,
                verbose=False,
            )
            strategy.check_sanity(params, optimizers)
            strategy_state = strategy.initialize_state(scene_scale=scene_scale)
            use_default_strategy = True
        except Exception:
            strategy = None
            strategy_state = None
            use_default_strategy = False

    grad_accum = torch.zeros(N, device=device)
    grad_count = torch.zeros(N, device=device)

    rng = np.random.default_rng(1234)
    n_views = len(views)
    ema_loss = 0.0
    psnr = 0.0

    for step in range(1, steps + 1):
        if cancel_check and cancel_check():
            raise RuntimeError("Cancelled by user")

        # Smooth exponential LR decay on means.
        t_frac = float(step - 1) / float(max(1, steps - 1))
        lr_means = means_lr_init * ((means_lr_final / means_lr_init) ** t_frac)
        for pg in optimizers["means"].param_groups:
            pg["lr"] = lr_means

        # Progressive SH warmup: degree 0 -> 1 (@ step 300) -> 2 (@ step 900).
        if step < 300:
            active_sh = 0
        elif step < 900:
            active_sh = 1
        else:
            active_sh = 2

        vi = int(rng.integers(0, n_views))
        gt = gt_imgs[vi] if keep_on_gpu else gt_imgs[vi].to(device, non_blocking=True)
        mask_t = gt_masks[vi]
        if mask_t is not None and not keep_on_gpu:
            mask_t = mask_t.to(device, non_blocking=True)
        W, H = dims[vi]

        q_norm = F.normalize(params["quats"], dim=-1)
        sc = torch.exp(torch.clamp(params["scales"], -10.0, 1.5))
        op = torch.sigmoid(params["opacities"])
        sh_coeffs = torch.cat([params["sh0"], params["shN"]], dim=1)  # [N, 9, 3]

        renders, alphas, meta = gsplat_rasterization(
            means=params["means"],
            quats=q_norm,
            scales=sc,
            opacities=op,
            colors=sh_coeffs,
            viewmats=viewmats[vi],
            Ks=Ks[vi],
            width=W,
            height=H,
            sh_degree=active_sh,
            render_mode=("RGB+ED" if use_laser_depth else "RGB"),
            packed=False,
        )

        if use_default_strategy and strategy is not None and strategy_state is not None:
            try:
                strategy.step_pre_backward(
                    params=params,
                    optimizers=optimizers,
                    state=strategy_state,
                    step=step - 1,
                    info=meta,
                )
            except Exception:
                use_default_strategy = False

        pred_rgb = renders[0, :, :, :3].clamp(0.0, 1.0)
        if mask_t is not None:
            w_hw = 0.15 + 0.85 * mask_t
            w3 = w_hw.unsqueeze(-1)
            l1 = (torch.abs(pred_rgb - gt) * w3).sum() / torch.clamp(w3.sum() * 3.0, min=1e-6)
            ssim_val = _ssim_kerbl(pred_rgb, gt, ssim_window, weight_hw=w_hw)
        else:
            l1 = F.l1_loss(pred_rgb, gt)
            ssim_val = _ssim_kerbl(pred_rgb, gt, ssim_window)

        loss = 0.80 * l1 + 0.20 * (1.0 - ssim_val)

        if use_laser_depth and gt_depths is not None:
            dep_gt = gt_depths[vi] if keep_on_gpu else gt_depths[vi].to(device, non_blocking=True)
            dep_pred = renders[0, :, :, 3]
            valid_d = (dep_gt > 0.05) & (alphas[0, :, :, 0] > 0.15)
            if valid_d.any():
                loss = loss + 0.08 * F.l1_loss(dep_pred[valid_d], dep_gt[valid_d])

        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)
        loss.backward()

        if not use_default_strategy and params["means"].grad is not None:
            with torch.no_grad():
                gn = torch.norm(params["means"].grad, dim=-1)
                if grad_accum.shape[0] != gn.shape[0]:
                    grad_accum = torch.zeros_like(gn)
                    grad_count = torch.zeros_like(gn)
                grad_accum += gn
                grad_count += 1.0

        for opt in optimizers.values():
            opt.step()

        if use_default_strategy and strategy is not None and strategy_state is not None:
            if params["means"].shape[0] < max_gaussians:
                try:
                    strategy.step_post_backward(
                        params=params,
                        optimizers=optimizers,
                        state=strategy_state,
                        step=step - 1,
                        info=meta,
                        packed=False,
                    )
                except Exception:
                    use_default_strategy = False
        else:
            # Improved fallback densification & pruning that preserves Adam moments on kept Gaussians!
            if 500 <= step <= min(2400, int(steps * 0.72)) and step % 300 == 0 and params["means"].shape[0] < max_gaussians:
                with torch.no_grad():
                    cur_means = params["means"]
                    cur_scales = params["scales"]
                    cur_quats = params["quats"]
                    cur_op = params["opacities"]
                    cur_sh0 = params["sh0"]
                    cur_shN = params["shN"]

                    avg_g = grad_accum / torch.clamp(grad_count, min=1.0)
                    op_sig = torch.sigmoid(cur_op)
                    keep = op_sig > 0.02
                    if int(keep.sum().item()) < 1000:
                        keep = torch.ones_like(keep, dtype=torch.bool)
                    n_keep = int(keep.sum().item())
                    thresh = float(torch.quantile(avg_g[keep], 0.88).item()) if n_keep > 20 else 1e9
                    split_mask = keep & (avg_g > thresh) & (avg_g > 1e-4)
                    max_add = min(30000, max_gaussians - n_keep)
                    split_idx = torch.nonzero(split_mask, as_tuple=True)[0]
                    if split_idx.numel() > max_add:
                        split_idx = split_idx[:max_add]
                    n_add = int(split_idx.numel())

                    new_means = cur_means[keep]
                    new_scales = cur_scales[keep]
                    new_quats = cur_quats[keep]
                    new_op = cur_op[keep]
                    new_sh0 = cur_sh0[keep]
                    new_shN = cur_shN[keep]

                    if n_add > 0:
                        jitter = (
                            torch.randn((n_add, 3), device=device)
                            * torch.exp(torch.clamp(cur_scales[split_idx], -9.0, 0.0))
                            * 0.5
                        )
                        new_means = torch.cat([new_means, cur_means[split_idx] + jitter], dim=0)
                        new_scales = torch.cat([new_scales, cur_scales[split_idx] - math.log(1.6)], dim=0)
                        new_quats = torch.cat([new_quats, cur_quats[split_idx]], dim=0)
                        new_op = torch.cat([new_op, cur_op[split_idx]], dim=0)
                        new_sh0 = torch.cat([new_sh0, cur_sh0[split_idx]], dim=0)
                        new_shN = torch.cat([new_shN, cur_shN[split_idx]], dim=0)

                    params["means"] = _replace_param_preserve_adam(optimizers["means"], cur_means, new_means, keep, n_add)
                    params["scales"] = _replace_param_preserve_adam(optimizers["scales"], cur_scales, new_scales, keep, n_add)
                    params["quats"] = _replace_param_preserve_adam(optimizers["quats"], cur_quats, new_quats, keep, n_add)
                    params["opacities"] = _replace_param_preserve_adam(optimizers["opacities"], cur_op, new_op, keep, n_add)
                    params["sh0"] = _replace_param_preserve_adam(optimizers["sh0"], cur_sh0, new_sh0, keep, n_add)
                    params["shN"] = _replace_param_preserve_adam(optimizers["shN"], cur_shN, new_shN, keep, n_add)
                    grad_accum = torch.zeros(params["means"].shape[0], device=device)
                    grad_count = torch.zeros(params["means"].shape[0], device=device)

        with torch.no_grad():
            lv = float(loss.detach().item())
            ema_loss = lv if step == 1 else (0.95 * ema_loss + 0.05 * lv)
            mse_val = float(F.mse_loss(pred_rgb, gt).item())
            psnr = -10.0 * math.log10(max(1e-7, mse_val))

        if progress_cb and (step % 100 == 0 or step == steps):
            pct = 68 + int(27 * step / max(1, steps))
            progress_cb(
                pct,
                f"CUDA 3DGS (SH{active_sh}{'+ED' if use_laser_depth else ''}): "
                f"step {step}/{steps} · {params['means'].shape[0] // 1000}k splats · PSNR {psnr:.1f} dB",
            )

    # Prune near-transparent floaters before export.
    with torch.no_grad():
        op_sig = torch.sigmoid(params["opacities"])
        keep = op_sig > 0.03
        if int(keep.sum().item()) < 500:
            keep = torch.ones_like(keep, dtype=torch.bool)
        m_np = params["means"][keep].cpu().numpy()
        s_np = params["scales"][keep].cpu().numpy()
        q_np = F.normalize(params["quats"][keep], dim=-1).cpu().numpy()
        o_np = params["opacities"][keep].cpu().numpy()
        sh0_np = params["sh0"][keep, 0, :].cpu().numpy()   # [N, 3]
        shN_np = params["shN"][keep].cpu().numpy()         # [N, 8, 3]

    if progress_cb:
        progress_cb(96, f"Exporting splat.ply & scene.splat ({len(m_np):,} Gaussians)...")

    out_ply_path.parent.mkdir(parents=True, exist_ok=True)
    _export_3dgs_ply(out_ply_path, m_np, s_np, q_np, o_np, sh0_np, sh_rest=shN_np)
    _export_compact_splat(out_splat_path, m_np, s_np, q_np, o_np, sh0_np)

    del params, optimizers, gt_imgs, gt_masks, gt_depths, viewmats, Ks, ssim_window
    torch.cuda.empty_cache()

    return {
        "gaussians": int(len(m_np)),
        "views": n_views,
        "steps": steps,
        "sh_degree": 2,
        "laser_depth_supervision": use_laser_depth,
        "laser_seeded": laser_depth_pts is not None,
        "default_strategy": use_default_strategy,
        "undistorted_views": int(sum(1 for v in views if v.get("undistorted"))),
        "masked_views": int(sum(1 for v in views if v.get("mask") is not None)),
        "psnr_db": round(psnr, 2),
        "elapsed_s": round(time.time() - t0, 2),
        "ply_bytes": out_ply_path.stat().st_size,
        "splat_bytes": out_splat_path.stat().st_size,
    }
