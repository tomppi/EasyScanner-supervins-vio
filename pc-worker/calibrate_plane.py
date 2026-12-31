"""
TOMPPIX CUDA 6-DoF Global BA + Guided Flat-Surface Laser-Plane Calibrator (`POST /calibrate_plane`).

Takes a calibration bundle containing:
  - `ba_snapshot.bin`    : lossless keyframe snapshot captured during guided desk calibration
  - `calib_frames.json`  : buffered slow-motion calibration frames (vio_ts_sec, pose16, rx, ry, depth_bin, arc_quad)

Runs:
  1. Full 896x672 FP32 RaCo + ALIKED-n16 + Pure ALL-pairs LightGlue+ on CUDA RTX 3060 Ti
     + EasyScanner's exact C++ 6-DoF Global BA (`use_laser_depth=0`, pure 1.000x stereo scale!)
  2. Exact global flat desk fit on ALL converged BA 3D landmarks (`ba_object_points.ply`)
  3. Cell-balanced RANSAC + 2-pass Huber-IRLS SVD + analytical 3-DoF Huber LM minimizing
     end-to-end 3D world-desk reconstruction error `e_desk(n, b)`.
"""

from __future__ import annotations

import ctypes
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from models import CudaOfflineBaModels
from pipeline import (
    EXTRACT_CB_TYPE,
    EXTRACT_CB_V2_TYPE,
    MATCH_CB_TYPE,
    MATCH_CB_V2_TYPE,
    NativeCore,
    PROGRESS_CB_TYPE,
)
from trajectory import (
    _infer_frame_height,
    _rodrigues_rot_batch,
    apply_6dof_to_w2c16,
    interpolate_delta_6dof,
    load_ba_points_with_cov_meters,
    load_deltas_6dof,
)


def _normal_precision_weights(
    n: np.ndarray,
    cov6_mm2: Optional[np.ndarray],
    sigma_floor_mm: float = 0.5,
) -> Optional[np.ndarray]:
    """
    Computes normalized inverse-variance weights `1 / (n^T Sigma_3D n + sigma_floor^2)` along
    candidate desk normal `n`, suppressing height-uncertain 1D-edge landmarks while keeping
    crisp sub-mm corners dominant. Clamped to [0.05, 10.0] relative to median precision.
    """
    if cov6_mm2 is None or cov6_mm2.shape[0] == 0:
        return None
    var_n = (
        (n[0] * n[0]) * cov6_mm2[:, 0]
        + (n[1] * n[1]) * cov6_mm2[:, 3]
        + (n[2] * n[2]) * cov6_mm2[:, 5]
        + 2.0 * (
            (n[0] * n[1]) * cov6_mm2[:, 1]
            + (n[0] * n[2]) * cov6_mm2[:, 2]
            + (n[1] * n[2]) * cov6_mm2[:, 4]
        )
    )
    valid = (cov6_mm2[:, 0] > 0.0) & np.isfinite(var_n) & (var_n > 0.0)
    if np.count_nonzero(valid) < 10:
        return None
    floor2 = sigma_floor_mm * sigma_floor_mm
    w = np.ones(cov6_mm2.shape[0], dtype=np.float64)
    w[valid] = 1.0 / (var_n[valid] + floor2)
    med_w = float(np.median(w[valid]))
    if med_w > 0.0:
        w[valid] = np.clip(w[valid] / med_w, 0.05, 10.0)
        w[~valid] = 1.0
    return w


def _fit_world_plane_ransac(
    pts_mm: np.ndarray,
    cam_mean_mm: np.ndarray,
    inlier_mm: float = 5.0,
    cov6_mm2: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, float, float, np.ndarray]]:
    """Returns (n_unit [3], d_mm, mad_mm, inlier_mask) for the dominant flat desk in BA 3D points."""
    N = pts_mm.shape[0]
    if N < 25:
        return None
    rng = np.random.default_rng(42)
    best_score = 0.0
    best_n = None
    best_d = 0.0

    # Bias RANSAC triplet sampling toward sharpest 60% landmarks when Sigma_3D is available.
    pool = np.arange(N)
    if cov6_mm2 is not None and cov6_mm2.shape[0] == N:
        tr = cov6_mm2[:, 0] + cov6_mm2[:, 3] + cov6_mm2[:, 5]
        ok_tr = (cov6_mm2[:, 0] > 0.0) & np.isfinite(tr) & (tr > 0.0)
        if int(np.count_nonzero(ok_tr)) >= max(25, N // 3):
            ok_idx = np.nonzero(ok_tr)[0]
            order = np.argsort(tr[ok_idx])
            pool = ok_idx[order[: max(25, int(len(ok_idx) * 0.65))]]

    # Vectorized batch RANSAC (240 triplets)
    idx = pool[rng.integers(0, len(pool), size=(240, 3))]
    p0 = pts_mm[idx[:, 0]]
    p1 = pts_mm[idx[:, 1]]
    p2 = pts_mm[idx[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    areas = np.linalg.norm(cr, axis=1)
    good = areas > 2000.0
    for i in np.nonzero(good)[0]:
        n = cr[i] / areas[i]
        d = -float(np.dot(n, p0[i]))
        inl = np.abs(pts_mm @ n + d) <= inlier_mm
        cnt = int(np.count_nonzero(inl))
        if cnt < 12:
            continue
        if cov6_mm2 is not None:
            wp = _normal_precision_weights(n, cov6_mm2)
            score = float(np.sum(wp[inl])) if wp is not None else float(cnt)
        else:
            score = float(cnt)
        if score > best_score:
            best_score = score
            best_n = n
            best_d = d

    if best_n is None or best_score < 12.0:
        return None

    n = best_n
    d = best_d
    # 3-pass Huber + normal-projected Sigma_3D weighted IRLS SVD so (n, sigma_perp^2(n)) converge jointly.
    for mult in (1.5, 1.25, 1.15):
        e = np.abs(pts_mm @ n + d)
        mask = e <= inlier_mm * mult
        if int(np.count_nonzero(mask)) < 12:
            return None
        w = np.where(e[mask] <= 1.5, 1.0, 1.5 / np.maximum(e[mask], 1e-6))
        if cov6_mm2 is not None:
            wp = _normal_precision_weights(n, cov6_mm2[mask])
            if wp is not None:
                w = w * wp
        ws = float(np.sum(w))
        P = pts_mm[mask]
        mu = np.sum(P * w[:, None], axis=0) / ws
        _, _, vt = np.linalg.svd((P - mu) * np.sqrt(w)[:, None], full_matrices=False)
        n = vt[2]
        n /= np.linalg.norm(n)
        d = -float(np.dot(n, mu))

    if float(np.dot(n, cam_mean_mm) + d) < 0.0:
        n = -n
        d = -d

    errs = np.abs(pts_mm @ n + d)
    mask = errs <= inlier_mm * 1.25
    if int(np.count_nonzero(mask)) < max(12, int(N * 0.25)):
        return None
    mad = float(np.median(errs[mask]))
    return n, d, mad, mask


def _compute_az_deg(R_cw: np.ndarray, n_w: np.ndarray) -> float:
    z_w = R_cw[2, :]
    p = z_w - float(np.dot(z_w, n_w)) * n_w
    a = np.array([0.0, 0.0, 1.0]) if abs(n_w[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(a, n_w)
    t1 /= max(1e-6, float(np.linalg.norm(t1)))
    t2 = np.cross(n_w, t1)
    deg = math.degrees(math.atan2(float(np.dot(p, t2)), float(np.dot(p, t1))))
    return deg + 360.0 if deg < 0.0 else deg


def _circular_span_deg(angles: np.ndarray) -> float:
    if angles.size < 2:
        return 0.0
    a = np.sort(angles % 360.0)
    gaps = np.empty_like(a)
    gaps[0] = (a[0] + 360.0) - a[-1]
    gaps[1:] = a[1:] - a[:-1]
    return float(np.clip(360.0 - float(np.max(gaps)), 0.0, 360.0))


def _is_plausible(n: np.ndarray, d_mm: float) -> bool:
    return (15.0 <= -d_mm <= 350.0) and (max(abs(float(n[0])), abs(float(n[1]))) >= 0.60)


def _extract_frame_rs_kinematics(
    f: Dict[str, Any],
    doc: Dict[str, Any],
    n_rays: int,
    ry: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float, Optional[np.ndarray]]:
    """
    Extracts optional rolling-shutter kinematics `(omega_cam [3], vel_cam [3], skew_s, v_norm_centered [M])`
    from a calibration frame entry and top-level `calib_frames.json` defaults.
    """
    om_raw = f.get("omega_cam") if f.get("omega_cam") is not None else f.get("omega")
    vel_raw = f.get("vel_cam") if f.get("vel_cam") is not None else f.get("vel")
    om: Optional[np.ndarray] = None
    vel: Optional[np.ndarray] = None
    if isinstance(om_raw, (list, tuple)) and len(om_raw) >= 3:
        arr = np.asarray(om_raw[:3], dtype=np.float64)
        if np.all(np.isfinite(arr)):
            wn = float(np.linalg.norm(arr))
            if wn > 6.0:
                arr = arr * (6.0 / wn)
            om = arr
    if isinstance(vel_raw, (list, tuple)) and len(vel_raw) >= 3:
        arr = np.asarray(vel_raw[:3], dtype=np.float64)
        if np.all(np.isfinite(arr)):
            vn = float(np.linalg.norm(arr))
            if vn > 2.5:
                arr = arr * (2.5 / vn)
            vel = arr

    skew_s = 0.0
    for src in (f, doc):
        if src.get("skew_s") is not None:
            try:
                v = float(src["skew_s"])
                if math.isfinite(v) and 0.0005 <= v <= 0.040:
                    skew_s = v
                    break
            except Exception:
                pass
        elif src.get("rolling_shutter_skew_ns") is not None:
            try:
                v = float(src["rolling_shutter_skew_ns"]) * 1e-9
                if math.isfinite(v) and 0.0005 <= v <= 0.040:
                    skew_s = v
                    break
            except Exception:
                pass

    v_norm_c: Optional[np.ndarray] = None
    raw_vn = f.get("v_norm")
    if isinstance(raw_vn, (list, tuple)) and len(raw_vn) == n_rays:
        vn = np.asarray(raw_vn, dtype=np.float64)
        if np.all(np.isfinite(vn)):
            # Accept either centered [-0.5, 0.5] or normalized [0, 1] row coordinates.
            if float(np.min(vn)) < -0.05:
                v_norm_c = np.clip(vn, -0.5, 0.5)
            else:
                v_norm_c = np.clip(vn, 0.0, 1.0) - 0.5
    if v_norm_c is None and skew_s > 0.0:
        fy = f.get("fy") if f.get("fy") is not None else doc.get("fy")
        cy = f.get("cy") if f.get("cy") is not None else doc.get("cy")
        ih = f.get("height") or f.get("img_h") or f.get("src_h") or doc.get("height") or doc.get("img_h") or doc.get("src_h") or 0
        try:
            fy_f = float(fy) if fy is not None else 0.0
            cy_f = float(cy) if cy is not None else 0.0
            ih_i = int(ih) if ih else 0
            if fy_f > 10.0 and cy_f > 10.0:
                fh = _infer_frame_height(cy_f, ih_i)
                if fh >= 16:
                    v_row = np.clip(fy_f * ry + cy_f, 0.0, float(fh - 1))
                    v_norm_c = v_row / float(fh - 1) - 0.5
        except Exception:
            v_norm_c = None

    return om, vel, skew_s, v_norm_c


def _intersect_desk_rays_with_rs(
    raw_frames: List[Dict[str, Any]],
    frames_doc: Dict[str, Any],
    ba_poses: List[np.ndarray],
    frame_weights: List[float],
    n_w: np.ndarray,
    d_w_mm: float,
    sup_pts: np.ndarray,
    depth_zones: int,
    arc_quads: int,
    td_extra_sec: float = 0.0,
) -> Optional[Dict[str, Any]]:
    """
    Intersects BA-posed undistorted laser rays with the global flat desk plane `Π_w`, applying
    per-ray rolling-shutter + `td_extra_sec` unwarping when `(omega_cam, vel_cam, skew_s)` exist,
    and preserving per-ray live laser quality weights (`qual`).
    """
    xs_l, ys_l, zs_l = [], [], []
    rx_l, ry_l, a_l, dc_l, cell_l, qual_l = [], [], [], [], [], []
    az_list = []
    frames_used = 0
    rs_frames_used = 0
    has_any_qual = False
    cell_count = np.zeros(depth_zones * arc_quads, dtype=np.int32)
    sub_sup = sup_pts[:: max(1, sup_pts.shape[0] // 600)] if sup_pts.shape[0] >= 20 else None

    for f, m_ba, fw in zip(raw_frames, ba_poses, frame_weights):
        if fw <= 0.0:
            continue
        R_cw = m_ba[:3, :3]
        t_cw_mm = m_ba[:3, 3] * 1000.0
        n_c_mid = R_cw @ n_w
        dc_mid_mm = d_w_mm - float(np.dot(n_c_mid, t_cw_mm))
        if abs(float(n_c_mid[2])) < 0.30:
            continue

        rx = np.asarray(f["rx"], dtype=np.float64)
        ry = np.asarray(f["ry"], dtype=np.float64)
        n_rays = int(rx.size)
        if n_rays < 8 or ry.size != n_rays:
            continue

        raw_q = f.get("qual") if f.get("qual") is not None else f.get("quality")
        if isinstance(raw_q, (list, tuple)) and len(raw_q) == n_rays:
            qv = np.asarray(raw_q, dtype=np.float64)
            qv = np.where(np.isfinite(qv) & (qv > 0.0), np.clip(qv, 0.05, 4.0), 1.0)
            has_any_qual = True
        else:
            qv = np.ones(n_rays, dtype=np.float64)
        qv = qv * float(fw)

        om, vel, skew_s, v_norm_c = _extract_frame_rs_kinematics(f, frames_doc, n_rays, ry)
        use_rs_kin = (om is not None or vel is not None) and (
            (skew_s > 0.0 and v_norm_c is not None) or abs(td_extra_sec) > 1e-6
        )
        if use_rs_kin:
            om_v = om if om is not None else np.zeros(3, dtype=np.float64)
            vel_v = vel if vel is not None else np.zeros(3, dtype=np.float64)
            dt_k = np.full(n_rays, float(td_extra_sec), dtype=np.float64)
            if skew_s > 0.0 and v_norm_c is not None:
                dt_k = dt_k + v_norm_c * skew_s
            n_c_k = _rodrigues_rot_batch(
                -dt_k[:, None] * om_v[None, :],
                np.broadcast_to(n_c_mid[None, :], (n_rays, 3)).copy(),
            )
            vel_w_mm = (R_cw.T @ vel_v) * 1000.0
            dc_k_mm = dc_mid_mm + float(np.dot(n_w, vel_w_mm)) * dt_k
            den = n_c_k[:, 0] * rx + n_c_k[:, 1] * ry + n_c_k[:, 2]
            rs_frames_used += 1
        else:
            om_v = None
            vel_w_mm = None
            dt_k = None
            dc_k_mm = np.full(n_rays, dc_mid_mm, dtype=np.float64)
            den = n_c_mid[0] * rx + n_c_mid[1] * ry + n_c_mid[2]

        rlen = np.sqrt(rx * rx + ry * ry + 1.0)
        ok = np.abs(den) >= 0.25 * rlen
        if not np.any(ok):
            continue
        rx, ry, den, dc_k_mm, qv = rx[ok], ry[ok], den[ok], dc_k_mm[ok], qv[ok]
        if dt_k is not None:
            dt_k = dt_k[ok]

        z = -dc_k_mm / den
        inz = (z >= 100.0) & (z <= 750.0)
        if not np.any(inz):
            continue
        rx, ry, den, dc_k_mm, qv, z = rx[inz], ry[inz], den[inz], dc_k_mm[inz], qv[inz], z[inz]
        if dt_k is not None:
            dt_k = dt_k[inz]
        xc, yc = rx * z, ry * z

        # Support check against BA desk landmarks (<= 85 mm).
        if sub_sup is not None:
            Pc = np.stack([xc, yc, z], axis=1)
            if use_rs_kin and dt_k is not None and om_v is not None and vel_w_mm is not None:
                p_wc_mid_mm = -R_cw.T @ t_cw_mm
                Pc_mid = _rodrigues_rot_batch(dt_k[:, None] * om_v[None, :], Pc)
                Pw = (Pc_mid @ R_cw) + p_wc_mid_mm[None, :] + dt_k[:, None] * vel_w_mm[None, :]
            else:
                Pw = (Pc - t_cw_mm[None, :]) @ R_cw
            d2 = np.sum((Pw[:, None, :] - sub_sup[None, :, :]) ** 2, axis=2)
            near = np.min(d2, axis=1) <= (85.0 ** 2)
            if not np.any(near):
                continue
            rx, ry, den, dc_k_mm, qv, z, xc, yc = (
                rx[near], ry[near], den[near], dc_k_mm[near], qv[near], z[near], xc[near], yc[near]
            )

        aq = int(np.clip(int(f.get("arc_quad", 0)), 0, arc_quads - 1))
        db = np.clip(((z - 140.0) / 50.0).astype(np.int32), 0, depth_zones - 1)
        cidx = db * arc_quads + aq
        for ci in cidx:
            cell_count[ci] += 1

        xs_l.append(xc); ys_l.append(yc); zs_l.append(z)
        rx_l.append(rx); ry_l.append(ry); a_l.append(den)
        dc_l.append(dc_k_mm); cell_l.append(cidx); qual_l.append(qv)
        az_list.append(_compute_az_deg(R_cw, n_w))
        frames_used += 1

    if not xs_l or frames_used < 8:
        return None

    xs = np.concatenate(xs_l); ys = np.concatenate(ys_l); zs = np.concatenate(zs_l)
    desk_rx = np.concatenate(rx_l); desk_ry = np.concatenate(ry_l)
    desk_a = np.concatenate(a_l); desk_dc = np.concatenate(dc_l)
    ray_cell = np.concatenate(cell_l); ray_qual = np.concatenate(qual_l)
    if xs.size < 180:
        return None
    return {
        "xs": xs, "ys": ys, "zs": zs,
        "desk_rx": desk_rx, "desk_ry": desk_ry,
        "desk_a": desk_a, "desk_dc": desk_dc,
        "ray_cell": ray_cell, "ray_qual": ray_qual,
        "cell_count": cell_count, "az_list": az_list,
        "frames_used": frames_used, "rs_frames_used": rs_frames_used,
        "has_any_qual": has_any_qual,
    }


def _fit_laser_plane_from_bundle(
    bundle: Dict[str, Any],
    seed: int = 1337,
    lm_iters: int = 12,
) -> Optional[Tuple[np.ndarray, float, float, np.ndarray]]:
    """
    Runs cell- and quality-weighted RANSAC + 2-pass Huber-IRLS SVD + analytical 3-DoF Huber LM
    minimizing world-desk reconstruction error `e_desk(n, b)`.
    Returns `(n_fin [3], d_fin_mm, desk_mad_mm, ray_w)`.
    """
    xs, ys, zs = bundle["xs"], bundle["ys"], bundle["zs"]
    desk_rx, desk_ry = bundle["desk_rx"], bundle["desk_ry"]
    desk_a, desk_dc = bundle["desk_a"], bundle["desk_dc"]
    ray_cell, ray_qual = bundle["ray_cell"], bundle["ray_qual"]
    cell_count = bundle["cell_count"]
    total = int(xs.size)
    pts_c = np.stack([xs, ys, zs], axis=1)
    cell_w = 1.0 / np.maximum(cell_count[ray_cell], 1).astype(np.float64)
    ray_w = cell_w * ray_qual

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, total, size=(450, 3))
    p0, p1, p2 = pts_c[idx[:, 0]], pts_c[idx[:, 1]], pts_c[idx[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    areas = np.linalg.norm(cr, axis=1)
    ev_step = max(1, total // 2400)
    eval_pts = pts_c[::ev_step]
    eval_w = ray_qual[::ev_step]
    best_score = 0.0
    best_cnt = 0
    n_cur = None
    d_cur = 0.0
    for i in np.nonzero(areas > 1200.0)[0]:
        nn = cr[i] / areas[i]
        dd = -float(np.dot(nn, p0[i]))
        if dd > 0.0:
            nn = -nn; dd = -dd
        if not _is_plausible(nn, dd):
            continue
        inl = np.abs(eval_pts @ nn + dd) <= 4.5
        cnt = int(np.count_nonzero(inl))
        if cnt < 20:
            continue
        sc_w = float(np.sum(eval_w[inl]))
        if sc_w > best_score:
            best_score = sc_w; best_cnt = cnt; n_cur = nn; d_cur = dd
    if n_cur is None or best_cnt < 20:
        return None

    for mult in (1.4, 1.1):
        e = np.abs(pts_c @ n_cur + d_cur)
        m = e <= 4.5 * mult
        if int(np.count_nonzero(m)) < 60:
            return None
        w = np.where(e[m] <= 1.2, 1.0, 1.2 / np.maximum(e[m], 1e-6)) * ray_w[m]
        ws = float(np.sum(w))
        if ws <= 1e-12:
            return None
        mu = np.sum(pts_c[m] * w[:, None], axis=0) / ws
        _, _, vt = np.linalg.svd((pts_c[m] - mu) * np.sqrt(w)[:, None], full_matrices=False)
        n_cur = vt[2] / np.linalg.norm(vt[2])
        d_cur = -float(np.dot(n_cur, mu))
        if d_cur > 0.0:
            n_cur = -n_cur; d_cur = -d_cur

    def eval_desk_mad(n_vec: np.ndarray, b_mm: float) -> float:
        den = n_vec[0] * desk_rx + n_vec[1] * desk_ry + n_vec[2]
        ok = den > 0.05
        if int(np.count_nonzero(ok)) < 60:
            return float("nan")
        e = np.abs((b_mm * desk_a[ok]) / den[ok] + desk_dc[ok])
        return float(np.median(e))

    b_cur = -d_cur
    best_mad = eval_desk_mad(n_cur, b_cur)
    best_n = n_cur.copy()
    best_b = b_cur
    lam = 1e-3
    for _ in range(lm_iters):
        if not math.isfinite(best_mad):
            break
        delta = max(0.5, 1.5 * best_mad)
        clip = max(10.0, 6.0 * best_mad)
        u = np.array([-n_cur[2] * n_cur[0], -n_cur[2] * n_cur[1], 1.0 - n_cur[2] * n_cur[2]], dtype=np.float64)
        ul = float(np.linalg.norm(u))
        u = u / ul if ul > 1e-5 else np.array([1.0, 0.0, 0.0])
        v = np.cross(n_cur, u)

        den = n_cur[0] * desk_rx + n_cur[1] * desk_ry + n_cur[2]
        ok = den > 0.05
        res = np.zeros_like(den)
        res[ok] = (b_cur * desk_a[ok]) / den[ok] + desk_dc[ok]
        use = ok & (np.abs(res) <= clip)
        if int(np.count_nonzero(use)) < 60:
            break
        rx_u, ry_u, a_u, den_u, res_u, rw_u = (
            desk_rx[use], desk_ry[use], desk_a[use], den[use], res[use], ray_w[use]
        )
        wh = np.where(np.abs(res_u) <= delta, 1.0, delta / np.maximum(np.abs(res_u), 1e-9))
        wt = rw_u * wh
        jb = a_u / den_u
        sc = -(b_cur * a_u) / (den_u * den_u)
        ja = sc * (u[0] * rx_u + u[1] * ry_u + u[2])
        jbt = sc * (v[0] * rx_u + v[1] * ry_u + v[2])
        J = np.stack([ja, jbt, jb], axis=1)
        H = (J * wt[:, None]).T @ J
        g = (J * wt[:, None]).T @ res_u
        H_d = H + np.diag(lam * np.maximum(np.diag(H), 1e-3))
        try:
            step = -np.linalg.solve(H_d, g)
        except np.linalg.LinAlgError:
            break
        step = np.array([
            float(np.clip(step[0], -0.05, 0.05)),
            float(np.clip(step[1], -0.05, 0.05)),
            float(np.clip(step[2], -8.0, 8.0)),
        ])
        cand_n = n_cur + step[0] * u + step[1] * v
        cand_n /= float(np.linalg.norm(cand_n))
        cand_b = b_cur + step[2]
        if not _is_plausible(cand_n, -cand_b):
            lam *= 10.0
            continue
        cmad = eval_desk_mad(cand_n, cand_b)
        if math.isfinite(cmad) and cmad <= best_mad + 0.01:
            n_cur = cand_n; b_cur = cand_b
            if cmad < best_mad:
                best_mad = cmad; best_n = cand_n.copy(); best_b = cand_b
            lam = max(1e-5, lam * 0.3)
            if abs(step[0]) < 1e-4 and abs(step[1]) < 1e-4 and abs(step[2]) < 0.02:
                break
        else:
            lam *= 8.0
            if lam > 1e3:
                break

    return best_n, -best_b, best_mad, ray_w


def solve_guided_plane_cuda(
    work_dir: Path,
    core: NativeCore,
    models: CudaOfflineBaModels,
) -> Dict:
    t0 = time.time()
    snap_path = work_dir / "ba_snapshot.bin"
    frames_path = work_dir / "calib_frames.json"
    if not snap_path.is_file():
        raise FileNotFoundError("Missing ba_snapshot.bin in calibration bundle")
    if not frames_path.is_file():
        raise FileNotFoundError("Missing calib_frames.json in calibration bundle")

    frames_doc = json.loads(frames_path.read_text())
    raw_frames = frames_doc.get("frames") or []
    depth_zones = int(frames_doc.get("depth_zones", 8))
    arc_quads = int(frames_doc.get("arc_quads", 4))
    wide_td_shift_init = float(frames_doc.get("wide_to_vio_td_shift_sec", 0.0) or 0.0)
    if not math.isfinite(wide_td_shift_init) or abs(wide_td_shift_init) > 0.10:
        wide_td_shift_init = 0.0
    if len(raw_frames) < 10:
        raise RuntimeError(f"Need at least 10 calibration frames (received {len(raw_frames)})")

    models.ensure_loaded()
    ba_ply_path = work_dir / "ba_object_points.ply"
    ba_deltas_path = work_dir / "ba_deltas_6dof.bin"
    json_buf = ctypes.create_string_buffer(65536)
    sum_buf = ctypes.create_string_buffer(1024)

    @PROGRESS_CB_TYPE
    def _prog_cb(stage_b, pct_i, detail_b):
        pass

    # Pure visual 1.000x stereo-scale 6-DoF Global BA (session_dir="" -> ZERO laser depth bias!).
    # Prefer v2 (with RaCo ranker stability weights + LightGlue+ PROSAC scores) when available.
    backend_label = f"PC-{models.device_label} Calib-BA".encode("utf-8")
    if hasattr(core.lib, "pc_run_global_ba_v2"):
        @EXTRACT_CB_V2_TYPE
        def _extract_cb_v2(kf_idx, total_kfs, luma_ptr, w, h, kp_cap, out_kp, out_cov, out_desc, out_rank):
            try:
                img = np.ctypeslib.as_array(luma_ptr, shape=(h, w))
                kp, cov, desc, ranks = models.extract_keyframe_with_ranks(img, max_kp=int(kp_cap))
                n = int(kp.shape[0])
                if n <= 0:
                    return 0
                ctypes.memmove(out_kp, kp.ctypes.data, n * 2 * 4)
                ctypes.memmove(out_cov, cov.ctypes.data, n * 3 * 4)
                ctypes.memmove(out_desc, desc.ctypes.data, n * 128 * 4)
                if out_rank:
                    ctypes.memmove(out_rank, ranks.ctypes.data, n * 4)
                return n
            except Exception as e:
                print(f"[calib-pc] extract_v2 error KF {kf_idx}: {e}", flush=True)
                return -1

        @MATCH_CB_V2_TYPE
        def _match_cb_v2(pair_idx, kp0_p, d0_p, n0, kp1_p, d1_p, n1, cam_w, cam_h, out_pairs_p, out_scores_p, max_pairs):
            try:
                kp0 = np.ctypeslib.as_array(kp0_p, shape=(n0, 2))
                d0 = np.ctypeslib.as_array(d0_p, shape=(n0, 128))
                kp1 = np.ctypeslib.as_array(kp1_p, shape=(n1, 2))
                d1 = np.ctypeslib.as_array(d1_p, shape=(n1, 128))
                pairs, scores = models.match_lightglue_plus_with_scores(
                    kp0, d0, kp1, d1, cam_w=int(cam_w), cam_h=int(cam_h)
                )
                m = min(int(pairs.shape[0]), int(max_pairs))
                if m > 0:
                    flat = np.ascontiguousarray(pairs[:m], dtype=np.int32)
                    ctypes.memmove(out_pairs_p, flat.ctypes.data, m * 2 * 4)
                    if out_scores_p:
                        sc_c = np.ascontiguousarray(scores[:m], dtype=np.float32)
                        ctypes.memmove(out_scores_p, sc_c.ctypes.data, m * 4)
                return m
            except Exception:
                return 0

        rc = core.lib.pc_run_global_ba_v2(
            str(snap_path).encode("utf-8"),
            b"",
            ctypes.c_double(wide_td_shift_init),
            ctypes.c_int(0),
            ctypes.c_int(1),
            ctypes.c_int(1024),
            ctypes.c_int(1),
            backend_label,
            _extract_cb_v2,
            _match_cb_v2,
            _prog_cb,
            str(ba_ply_path).encode("utf-8"),
            str(ba_deltas_path).encode("utf-8"),
            json_buf,
            len(json_buf),
            sum_buf,
            len(sum_buf),
        )
    else:
        @EXTRACT_CB_TYPE
        def _extract_cb(kf_idx, total_kfs, luma_ptr, w, h, kp_cap, out_kp, out_cov, out_desc):
            try:
                img = np.ctypeslib.as_array(luma_ptr, shape=(h, w))
                kp, cov, desc = models.extract_keyframe(img, max_kp=int(kp_cap))
                n = int(kp.shape[0])
                if n <= 0:
                    return 0
                ctypes.memmove(out_kp, kp.ctypes.data, n * 2 * 4)
                ctypes.memmove(out_cov, cov.ctypes.data, n * 3 * 4)
                ctypes.memmove(out_desc, desc.ctypes.data, n * 128 * 4)
                return n
            except Exception as e:
                print(f"[calib-pc] extract error KF {kf_idx}: {e}", flush=True)
                return -1

        @MATCH_CB_TYPE
        def _match_cb(pair_idx, kp0_p, d0_p, n0, kp1_p, d1_p, n1, cam_w, cam_h, out_pairs_p, max_pairs):
            try:
                kp0 = np.ctypeslib.as_array(kp0_p, shape=(n0, 2))
                d0 = np.ctypeslib.as_array(d0_p, shape=(n0, 128))
                kp1 = np.ctypeslib.as_array(kp1_p, shape=(n1, 2))
                d1 = np.ctypeslib.as_array(d1_p, shape=(n1, 128))
                pairs = models.match_lightglue_plus(kp0, d0, kp1, d1, cam_w=int(cam_w), cam_h=int(cam_h))
                m = min(int(pairs.shape[0]), int(max_pairs))
                if m > 0:
                    flat = np.ascontiguousarray(pairs[:m], dtype=np.int32)
                    ctypes.memmove(out_pairs_p, flat.ctypes.data, m * 2 * 4)
                return m
            except Exception:
                return 0

        rc = core.lib.pc_run_global_ba(
            str(snap_path).encode("utf-8"),
            b"",
            ctypes.c_double(wide_td_shift_init),
            ctypes.c_int(0),
            ctypes.c_int(1),
            ctypes.c_int(1024),
            ctypes.c_int(1),
            backend_label,
            _extract_cb,
            _match_cb,
            _prog_cb,
            str(ba_ply_path).encode("utf-8"),
            str(ba_deltas_path).encode("utf-8"),
            json_buf,
            len(json_buf),
            sum_buf,
            len(sum_buf),
        )

    ba_summary = sum_buf.value.decode("utf-8", errors="ignore")
    ba_json = {}
    raw_j = json_buf.value.decode("utf-8", errors="ignore")
    if raw_j:
        try:
            ba_json = json.loads(raw_j)
        except Exception:
            pass
    if rc != 1 or not ba_deltas_path.is_file() or not ba_ply_path.is_file():
        raise RuntimeError(f"PC CUDA 6-DoF Global BA failed/rejected: {ba_summary}")

    deltas = load_deltas_6dof(ba_deltas_path)
    ba_pts_m, ba_cov6_m2 = load_ba_points_with_cov_meters(ba_ply_path, max_points=60000)
    if deltas.shape[0] < 2 or ba_pts_m is None or ba_pts_m.shape[0] < 30:
        raise RuntimeError("PC CUDA 6-DoF Global BA produced too few poses or 3D landmarks")

    # Apply 6-DoF BA deltas to all calibration frames (including wide_to_vio_td_shift_sec).
    ba_poses = []
    cam_centers = []
    for f in raw_frames:
        m16 = np.array(f["pose16"], dtype=np.float64)
        ts_eval = float(f["vio_ts_sec"]) + wide_td_shift_init
        R_res, dt = interpolate_delta_6dof(deltas, ts_eval)
        m_ba = apply_6dof_to_w2c16(m16, R_res, dt).reshape(4, 4)
        ba_poses.append(m_ba)
        c_w = -m_ba[:3, :3].T @ m_ba[:3, 3]
        cam_centers.append(c_w * 1000.0)
    cam_mean_mm = np.mean(np.stack(cam_centers, axis=0), axis=0)

    # Gently skip or downweight frames captured while focus was moving (`focus_settled == False`).
    settled_count = sum(1 for f in raw_frames if f.get("focus_settled") is not False)
    skip_unsettled = settled_count >= 16
    frame_weights: List[float] = []
    unsettled_skipped = 0
    for f in raw_frames:
        if f.get("focus_settled") is False:
            if skip_unsettled:
                frame_weights.append(0.0)
                unsettled_skipped += 1
            else:
                frame_weights.append(0.25)
        else:
            frame_weights.append(1.0)

    # Fit global flat desk Π_w to ALL converged BA 3D points (mm) weighted by normal-projected Sigma_3D.
    ba_pts_mm = ba_pts_m * 1000.0
    ba_cov6_mm2 = (ba_cov6_m2 * 1.0e6) if ba_cov6_m2 is not None else None
    plane_res = _fit_world_plane_ransac(ba_pts_mm, cam_mean_mm, inlier_mm=5.0, cov6_mm2=ba_cov6_mm2)
    if plane_res is None:
        raise RuntimeError("Could not detect a clean flat desk plane in the CUDA BA 3D landmarks")
    n_w, d_w_mm, surf_mad_mm, sup_mask = plane_res
    sup_pts = ba_pts_mm[sup_mask]
    if sup_pts.shape[0] > 4000:
        sup_pts = sup_pts[:: max(1, sup_pts.shape[0] // 4000)]

    # Intersect rays with Π_w at td_extra = 0 (with rolling-shutter unwarping + quality weights).
    bundle = _intersect_desk_rays_with_rs(
        raw_frames, frames_doc, ba_poses, frame_weights, n_w, d_w_mm, sup_pts, depth_zones, arc_quads,
        td_extra_sec=0.0,
    )
    if bundle is None:
        raise RuntimeError("Too few BA-posed laser frames/rays intersected the flat desk")

    fit0 = _fit_laser_plane_from_bundle(bundle, seed=1337, lm_iters=12)
    if fit0 is None:
        raise RuntimeError("Laser plane RANSAC/SVD failed to find a rigid sheet")
    n_fin, d_fin, desk_mad_mm, ray_w = fit0
    td_extra_sec = 0.0

    # Optional 1D refinement of residual mid-exposure/timestamp offset `td_extra` in [-15 ms, +15 ms]
    # when frames carry camera motion `(omega_cam, vel_cam)` with observable sweep velocity.
    vel_norms = []
    om_norms = []
    for f, fw in zip(raw_frames, frame_weights):
        if fw <= 0.0:
            continue
        if isinstance(f.get("vel_cam"), (list, tuple)) and len(f["vel_cam"]) >= 3:
            v = np.asarray(f["vel_cam"][:3], dtype=np.float64)
            if np.all(np.isfinite(v)):
                vel_norms.append(float(np.linalg.norm(v)))
        if isinstance(f.get("omega_cam"), (list, tuple)) and len(f["omega_cam"]) >= 3:
            w = np.asarray(f["omega_cam"][:3], dtype=np.float64)
            if np.all(np.isfinite(w)):
                om_norms.append(float(np.linalg.norm(w)))
    has_motion_kin = (
        (len(vel_norms) >= 12 and float(np.median(vel_norms)) >= 0.03)
        or (len(om_norms) >= 12 and float(np.median(om_norms)) >= 0.08)
    )
    if has_motion_kin and math.isfinite(desk_mad_mm):
        td_cache: Dict[float, Tuple[float, Optional[Dict[str, Any]], Optional[Tuple]]] = {
            0.0: (desk_mad_mm, bundle, fit0)
        }

        def _eval_td(td_s: float) -> float:
            key = round(td_s, 6)
            if key in td_cache:
                return td_cache[key][0]
            b_try = _intersect_desk_rays_with_rs(
                raw_frames, frames_doc, ba_poses, frame_weights, n_w, d_w_mm, sup_pts, depth_zones, arc_quads,
                td_extra_sec=td_s,
            )
            if b_try is None:
                td_cache[key] = (float("inf"), None, None)
                return float("inf")
            f_try = _fit_laser_plane_from_bundle(b_try, seed=1337, lm_iters=8)
            if f_try is None or not math.isfinite(f_try[2]):
                td_cache[key] = (float("inf"), None, None)
                return float("inf")
            td_cache[key] = (float(f_try[2]), b_try, f_try)
            return float(f_try[2])

        grid_tds = (-0.015, -0.010, -0.005, 0.0, 0.005, 0.010, 0.015)
        best_grid_td = 0.0
        best_grid_mad = desk_mad_mm
        for cand_td in grid_tds:
            m_val = _eval_td(cand_td)
            if m_val < best_grid_mad:
                best_grid_mad = m_val
                best_grid_td = cand_td

        # Golden-section polish inside [best_grid_td - 5ms, best_grid_td + 5ms] clamped to [-15ms, +15ms].
        lo_td = max(-0.015, best_grid_td - 0.005)
        hi_td = min(0.015, best_grid_td + 0.005)
        inv_phi = (math.sqrt(5.0) - 1.0) * 0.5
        c_td = hi_td - inv_phi * (hi_td - lo_td)
        d_td = lo_td + inv_phi * (hi_td - lo_td)
        fc = _eval_td(c_td)
        fd = _eval_td(d_td)
        for _ in range(6):
            if fc < fd:
                hi_td = d_td
                d_td, fd = c_td, fc
                c_td = hi_td - inv_phi * (hi_td - lo_td)
                fc = _eval_td(c_td)
            else:
                lo_td = c_td
                c_td, fc = d_td, fd
                d_td = lo_td + inv_phi * (hi_td - lo_td)
                fd = _eval_td(d_td)

        best_key = min(td_cache.keys(), key=lambda k: td_cache[k][0])
        best_td_mad, best_bundle, best_fit = td_cache[best_key]
        # Accept refined td only when it strictly improves desk MAD by >= 0.03 mm and >= 3%.
        if (
            best_bundle is not None
            and best_fit is not None
            and (desk_mad_mm - best_td_mad) >= 0.03
            and best_td_mad <= desk_mad_mm * 0.97
        ):
            td_extra_sec = float(best_key)
            bundle = best_bundle
            full_fit = _fit_laser_plane_from_bundle(bundle, seed=1337, lm_iters=12)
            if full_fit is not None:
                n_fin, d_fin, desk_mad_mm, ray_w = full_fit
            else:
                n_fin, d_fin, desk_mad_mm, ray_w = best_fit

    xs, ys, zs = bundle["xs"], bundle["ys"], bundle["zs"]
    cell_count = bundle["cell_count"]
    az_list = bundle["az_list"]
    frames_used = int(bundle["frames_used"])
    rs_frames_used = int(bundle["rs_frames_used"])
    has_any_qual = bool(bundle["has_any_qual"])
    total = int(xs.size)

    z_min_mm = float(np.percentile(zs, 10.0))
    z_max_mm = float(np.percentile(zs, 90.0))
    z_span_mm = z_max_mm - z_min_mm
    if z_span_mm < 80.0:
        raise RuntimeError(f"Depth span too narrow ({z_span_mm:.0f} mm < 80 mm)")

    pts_c = np.stack([xs, ys, zs], axis=1)

    # Honest metrology metrics matching GuidedLaserPlaneCalibrator.kt.
    sr = pts_c @ n_fin + d_fin
    inl_mask = np.abs(sr) <= 4.5 * 1.2
    inl_cnt = int(np.count_nonzero(inl_mask))
    if inl_cnt < 60:
        raise RuntimeError(f"Insufficient final inlier rays ({inl_cnt}/{total})")
    mad_mm = float(np.median(np.abs(sr[inl_mask])))
    vert_stripe = abs(float(n_fin[0])) >= abs(float(n_fin[1]))
    long_axis = ys[inl_mask] if vert_stripe else xs[inl_mask]
    y_span_mm = float(np.percentile(long_axis, 90.0) - np.percentile(long_axis, 10.0))

    iz = zs[inl_mask]
    is_sr = sr[inl_mask]
    z33, z66 = np.percentile(iz, [33.3, 66.7])
    biases = []
    for m in (iz <= z33, (iz > z33) & (iz < z66), iz >= z66):
        if int(np.count_nonzero(m)) >= 8:
            biases.append(abs(float(np.median(is_sr[m]))))
    max_bin_bias_mm = max(biases) if biases else 0.0

    # Tangent-plane Fisher covariance.
    wt = np.where(inl_mask, np.where(np.abs(sr) <= 1.2, 1.0, 1.2 / np.maximum(np.abs(sr), 1e-6)) * ray_w, 0.0)
    ws = float(np.sum(wt))
    mu = np.sum(pts_c * wt[:, None], axis=0) / max(ws, 1e-9)
    ez = np.array([-n_fin[2] * n_fin[0], -n_fin[2] * n_fin[1], 1.0 - n_fin[2] * n_fin[2]])
    ez_l = float(np.linalg.norm(ez))
    ez = ez / ez_l if ez_l > 1e-6 else np.array([0.0, 0.0, 1.0])
    ey = np.cross(n_fin, ez)
    diff = pts_c - mu[None, :]
    uk = diff @ ez
    vk = diff @ ey
    c_uu = float(np.sum(wt * uk * uk) / max(ws, 1e-9))
    c_vv = float(np.sum(wt * vk * vk) / max(ws, 1e-9))
    c_uv = float(np.sum(wt * uk * vk) / max(ws, 1e-9))
    active_dz = int(sum(1 for dz in range(depth_zones) if int(np.sum(cell_count[dz * arc_quads:(dz + 1) * arc_quads])) >= 12))
    n_eff = max(4.0, min(float(frames_used), active_dz * 4.0))
    sigma_perp = max(0.20, 1.4826 * mad_mm)
    det_cov = c_uu * c_vv - c_uv * c_uv
    var_fac = (sigma_perp * sigma_perp) / n_eff
    sig_yaw_rad = math.sqrt(max(0.0, var_fac * (c_vv / det_cov))) if (det_cov > 1.0 and c_vv > 0.0) else (math.sqrt(var_fac / c_uu) if c_uu > 1.0 else float("nan"))
    sig_roll_rad = math.sqrt(max(0.0, var_fac * (c_uu / det_cov))) if (det_cov > 1.0 and c_uu > 0.0) else (math.sqrt(var_fac / c_vv) if c_vv > 1.0 else float("nan"))
    sig_dm = sigma_perp / math.sqrt(n_eff)
    lever = max(60.0, abs(200.0 - float(mu[2])), abs(350.0 - float(mu[2])))
    sig_scan = math.hypot(sig_dm, lever * sig_yaw_rad) if math.isfinite(sig_yaw_rad) else sig_dm
    est_err_30cm = math.hypot(sig_scan, max_bin_bias_mm) * (300.0 / max(25.0, abs(d_fin)))
    az_span_deg = _circular_span_deg(np.asarray(az_list, dtype=np.float64))

    ba_rms_px = float(ba_json.get("rms_final_px", float("nan")))
    elapsed_s = round(time.time() - t0, 2)

    return {
        "ok": True,
        "gpu": models.gpu_name,
        "device": models.device_label,
        "elapsed_s": elapsed_s,
        "ba_summary": ba_summary,
        "ba_rms_px": ba_rms_px if math.isfinite(ba_rms_px) else None,
        "ba_landmarks_used": int(np.count_nonzero(sup_mask)),
        "frames_used": frames_used,
        "rs_frames_used": rs_frames_used,
        "quality_weighted": has_any_qual,
        "focus_unsettled_skipped": unsettled_skipped,
        "td_shift_init_ms": round(wide_td_shift_init * 1000.0, 3),
        "td_refined_extra_ms": round(td_extra_sec * 1000.0, 3),
        "plane": {
            "nx": float(n_fin[0]),
            "ny": float(n_fin[1]),
            "nz": float(n_fin[2]),
            "d_mm": float(d_fin),
            "residual_mad_mm": round(mad_mm, 4),
            "desk_mad_mm": round(desk_mad_mm, 4) if math.isfinite(desk_mad_mm) else None,
            "inlier_count": inl_cnt,
            "total_points": total,
            "active_bins": active_dz,
            "frames_accepted": frames_used,
            "z_min_mm": round(z_min_mm, 2),
            "z_max_mm": round(z_max_mm, 2),
            "z_span_mm": round(z_span_mm, 2),
            "y_span_mm": round(y_span_mm, 2),
            "surface_mad_mm": round(surf_mad_mm, 4),
            "max_bin_bias_mm": round(max_bin_bias_mm, 4),
            "sigma_d_mm": round(sig_dm, 4) if math.isfinite(sig_dm) else None,
            "sigma_yaw_deg": round(math.degrees(sig_yaw_rad), 4) if math.isfinite(sig_yaw_rad) else None,
            "sigma_roll_deg": round(math.degrees(sig_roll_rad), 4) if math.isfinite(sig_roll_rad) else None,
            "est_err_30cm_mm": round(est_err_30cm, 4),
            "azimuth_span_deg": round(az_span_deg, 2),
            "source": "vio_guided_ba",
        },
    }
