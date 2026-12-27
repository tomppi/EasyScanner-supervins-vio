"""
Trajectory polishing (6-DoF SE(3) residual knots -> frames.csv & splat_session.json),
session-only 3-DoF rigid laser plane refinement anchored to BA 3D landmarks,
and binary little-endian metric PLY point cloud export (height-colored + optional Fusion RGB).

Exact Python/NumPy counterpart to EasyScanner's VioLoopTrajectoryPolisher,
VioLaserPlaneRefiner, and LaserOnlyExporter.
"""

from __future__ import annotations

import csv
import ctypes
import json
import math
import os
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


# ==============================================================================
# 6-DoF Residual Knot Interpolation & Application (Exact match to VioLoopTrajectoryPolisher)
# ==============================================================================
def load_deltas_6dof(path: Path) -> np.ndarray:
    """Loads packed float64 [N, 8]: [ts, qw, qx, qy, qz, dtx, dty, dtz]."""
    raw = np.fromfile(str(path), dtype=np.float64)
    if raw.size < 8:
        return np.empty((0, 8), dtype=np.float64)
    n = raw.size // 8
    arr = raw[: n * 8].reshape(n, 8).copy()
    valid = np.all(np.isfinite(arr), axis=1)
    arr = arr[valid]
    if arr.shape[0] == 0:
        return arr
    qn = np.linalg.norm(arr[:, 1:5], axis=1, keepdims=True)
    ok = qn[:, 0] > 1e-9
    arr = arr[ok]
    qn = qn[ok]
    sign = np.where(arr[:, 1:2] < 0.0, -1.0, 1.0)
    arr[:, 1:5] *= sign / qn
    order = np.argsort(arr[:, 0])
    return arr[order]


def quat_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def interpolate_delta_6dof(deltas: np.ndarray, ts: float) -> Tuple[np.ndarray, np.ndarray]:
    """Shortest-arc SLERP + linear translation interpolation. Returns (R_res [3,3], dt [3])."""
    n = deltas.shape[0]
    if n == 1 or ts <= deltas[0, 0]:
        d = deltas[0]
        return quat_to_rotmat(d[1], d[2], d[3], d[4]), d[5:8].copy()
    if ts >= deltas[-1, 0]:
        d = deltas[-1]
        return quat_to_rotmat(d[1], d[2], d[3], d[4]), d[5:8].copy()

    hi = int(np.searchsorted(deltas[:, 0], ts, side="right"))
    lo = max(0, hi - 1)
    hi = min(n - 1, hi)
    a = deltas[lo]
    b = deltas[hi]
    span = b[0] - a[0]
    if span <= 1e-9:
        return quat_to_rotmat(a[1], a[2], a[3], a[4]), a[5:8].copy()
    u = float(np.clip((ts - a[0]) / span, 0.0, 1.0))

    qa = a[1:5]
    qb = b[1:5].copy()
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    if dot > 0.999995:
        q = qa + u * (qb - qa)
    else:
        theta = math.acos(min(1.0, max(-1.0, dot)))
        sin_t = math.sin(theta)
        wa = math.sin((1.0 - u) * theta) / sin_t
        wb = math.sin(u * theta) / sin_t
        q = wa * qa + wb * qb
    qn = float(np.linalg.norm(q))
    if qn > 1e-12:
        q /= qn
    dt = a[5:8] + u * (b[5:8] - a[5:8])
    return quat_to_rotmat(q[0], q[1], q[2], q[3]), dt


def apply_6dof_to_w2c16(m16: np.ndarray, R_res: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """
    Applies world-frame residual T_res = (R_res, dt) to row-major 4x4 world->camera pose:
      R_cw' = R_cw @ R_res.T
      t_cw' = t_cw - R_cw' @ dt
    """
    M = m16.reshape(4, 4)
    R_cw = M[:3, :3]
    t_cw = M[:3, 3]
    R_new = R_cw @ R_res.T
    t_new = t_cw - R_new @ dt
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R_new
    out[:3, 3] = t_new
    return out.reshape(16)


def polish_frames_csv(
    csv_path: Path,
    deltas: np.ndarray,
    wide_to_vio_td_shift_sec: float = 0.0,
) -> Tuple[int, float]:
    """Updates vio_pose16 in frames.csv atomically. Returns (rows_updated, max_cam_shift_mm)."""
    if not csv_path.is_file() or deltas.shape[0] < 2:
        return 0, 0.0
    rows_out: List[List[str]] = []
    updated = 0
    max_shift_mm = 0.0

    with open(csv_path, "r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return 0, 0.0
        rows_out.append(header)
        try:
            i_ts = header.index("ts_ns")
            i_vio = header.index("vio_pose16")
        except ValueError:
            return 0, 0.0

        for row in reader:
            if not row or len(row) <= max(i_ts, i_vio):
                rows_out.append(row)
                continue
            pstr = row[i_vio].strip()
            if len(pstr) < 20:
                rows_out.append(row)
                continue
            try:
                ts_ns = int(row[i_ts].strip())
                vals = np.fromstring(pstr, sep=" ", dtype=np.float64)
                if vals.size != 16 or not np.all(np.isfinite(vals)):
                    rows_out.append(row)
                    continue
            except Exception:
                rows_out.append(row)
                continue
            ts_vio = ts_ns * 1e-9 + wide_to_vio_td_shift_sec
            R_res, dt = interpolate_delta_6dof(deltas, ts_vio)
            M_old = vals.reshape(4, 4)
            p_old = -M_old[:3, :3].T @ M_old[:3, 3]
            new_vals = apply_6dof_to_w2c16(vals, R_res, dt)
            M_new = new_vals.reshape(4, 4)
            p_new = -M_new[:3, :3].T @ M_new[:3, 3]
            sh_mm = float(np.linalg.norm(p_new - p_old) * 1000.0)
            if sh_mm > max_shift_mm:
                max_shift_mm = sh_mm
            row[i_vio] = " ".join(f"{v:.9g}" for v in new_vals)
            rows_out.append(row)
            updated += 1

    tmp = csv_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows_out)
    os.replace(tmp, csv_path)
    return updated, max_shift_mm


def polish_splat_manifest(
    manifest_path: Path,
    deltas: np.ndarray,
    wide_to_vio_td_shift_sec: float = 0.0,
) -> int:
    """Updates world->camera pose16 (or c2w) entries in splat_session.json atomically."""
    if not manifest_path.is_file() or deltas.shape[0] < 2:
        return 0
    with open(manifest_path, "r") as f:
        data = json.load(f)

    updated = 0
    frames = data.get("frames") or data.get("images") or []
    for entry in frames:
        if not isinstance(entry, dict):
            continue
        ts_ns = entry.get("sensor_timestamp_ns") or entry.get("ts_ns") or entry.get("timestamp_ns")
        if ts_ns is None:
            continue
        try:
            ts_ns_f = float(ts_ns)
        except Exception:
            continue
        if not math.isfinite(ts_ns_f) or ts_ns_f <= 0.0:
            continue
        ts_vio = ts_ns_f * 1e-9 + wide_to_vio_td_shift_sec
        R_res, dt = interpolate_delta_6dof(deltas, ts_vio)

        # EasyScanner splat_session.json stores vio_pose16 (world->camera row-major 16)
        # and/or pose16 / cam_to_world16.
        entry_updated = False
        for key in ("vio_pose16", "pose16"):
            raw = entry.get(key)
            if isinstance(raw, list) and len(raw) == 16:
                arr = np.array(raw, dtype=np.float64)
                if np.all(np.isfinite(arr)):
                    entry[key] = [float(x) for x in apply_6dof_to_w2c16(arr, R_res, dt)]
                    entry_updated = True
            elif isinstance(raw, str) and len(raw.strip()) >= 20:
                arr = np.fromstring(raw, sep=" ", dtype=np.float64)
                if arr.size == 16 and np.all(np.isfinite(arr)):
                    new_arr = apply_6dof_to_w2c16(arr, R_res, dt)
                    entry[key] = " ".join(f"{v:.9g}" for v in new_arr)
                    entry_updated = True
        if entry_updated:
            updated += 1

    if updated > 0:
        tmp = manifest_path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, manifest_path)
    return updated


# ==============================================================================
# Session-Only 3-DoF Rigid Laser Plane Refinement (BA-3D Anchored)
# ==============================================================================
def load_ba_points_with_cov_meters(
    ply_path: Path, max_points: int = 24000
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Loads BA 3D landmarks (metres) and optional RaCo-propagated symmetric 3x3 world covariance
    [cov_xx, cov_xy, cov_xz, cov_yy, cov_yz, cov_zz] (m^2) from `ba_object_points.ply`.
    Returns `(pts_m [N, 3], cov6_m2 [N, 6] or None)`.
    """
    if not ply_path.is_file() or ply_path.stat().st_size < 32:
        return None, None
    with open(ply_path, "rb") as f:
        is_binary = False
        n_verts = 0
        in_vert = False
        props: List[Tuple[str, str, int, int]] = []  # (name, type, byte_off, col_idx)
        stride = 0
        col_idx = 0
        type_sizes = {
            "float": 4, "float32": 4, "double": 8, "float64": 8,
            "int": 4, "int32": 4, "uint": 4, "uint32": 4,
            "short": 2, "int16": 2, "ushort": 2, "uint16": 2,
            "uchar": 1, "uint8": 1, "char": 1, "int8": 1,
        }
        while True:
            line = f.readline()
            if not line:
                return None, None
            s = line.decode("ascii", errors="ignore").strip()
            if s == "end_header":
                break
            if s.startswith("format "):
                is_binary = "binary_little_endian" in s
            elif s.startswith("element "):
                parts = s.split()
                in_vert = len(parts) >= 3 and parts[1] == "vertex"
                if in_vert:
                    n_verts = int(parts[2])
            elif in_vert and s.startswith("property "):
                parts = s.split()
                if len(parts) >= 3 and parts[1] != "list":
                    sz = type_sizes.get(parts[1], 0)
                    if sz > 0:
                        props.append((parts[2], parts[1], stride, col_idx))
                        stride += sz
                        col_idx += 1
        if n_verts < 10:
            return None, None
        cov_names = ("cov_xx", "cov_xy", "cov_xz", "cov_yy", "cov_yz", "cov_zz")
        cov_cols = [next((ci for nm, _, _, ci in props if nm == cn), -1) for cn in cov_names]
        cov_offs = [next((bo for nm, _, bo, _ in props if nm == cn), -1) for cn in cov_names]
        has_cov = all(c >= 0 for c in cov_cols)

        step = max(1, (n_verts + max_points - 1) // max_points)
        if not is_binary:
            pts = []
            covs = []
            max_need = max(cov_cols) if has_cov else 2
            for i in range(n_verts):
                line = f.readline()
                if not line:
                    break
                if i % step != 0:
                    continue
                parts = line.decode("ascii", errors="ignore").split()
                if len(parts) >= 3:
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                        pts.append((x, y, z))
                        if has_cov and len(parts) > max_need:
                            cv = [float(parts[ci]) for ci in cov_cols]
                            if all(math.isfinite(v) for v in cv) and cv[0] > 0.0 and cv[3] > 0.0 and cv[5] > 0.0:
                                covs.append(cv)
                            else:
                                covs.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                        elif has_cov:
                            covs.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            if len(pts) < 10:
                return None, None
            pts_arr = np.array(pts, dtype=np.float64)
            if has_cov and len(covs) == len(pts):
                cov_arr = np.array(covs, dtype=np.float64)
                if np.count_nonzero(cov_arr[:, 0] > 0.0) >= max(10, len(pts) // 4):
                    return pts_arr, cov_arr
            return pts_arr, None
        else:
            raw = f.read(n_verts * stride)
            if len(raw) < n_verts * stride:
                return None, None
            x_off = next((bo for nm, _, bo, _ in props if nm == "x"), -1)
            y_off = next((bo for nm, _, bo, _ in props if nm == "y"), -1)
            z_off = next((bo for nm, _, bo, _ in props if nm == "z"), -1)
            if min(x_off, y_off, z_off) < 0:
                return None, None
            u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_verts, stride)[::step]
            x = u8[:, x_off:x_off + 4].copy().view(np.float32)[:, 0]
            y = u8[:, y_off:y_off + 4].copy().view(np.float32)[:, 0]
            z = u8[:, z_off:z_off + 4].copy().view(np.float32)[:, 0]
            pts = np.stack([x, y, z], axis=1).astype(np.float64)
            ok = np.all(np.isfinite(pts), axis=1)
            pts = pts[ok]
            if len(pts) < 10:
                return None, None
            if has_cov:
                c_list = [u8[:, bo:bo + 4].copy().view(np.float32)[:, 0] for bo in cov_offs]
                cov_arr = np.stack(c_list, axis=1).astype(np.float64)[ok]
                bad = ~np.all(np.isfinite(cov_arr), axis=1) | (cov_arr[:, 0] <= 0.0) | (cov_arr[:, 3] <= 0.0) | (cov_arr[:, 5] <= 0.0)
                cov_arr[bad] = 0.0
                if np.count_nonzero(~bad) >= max(10, len(pts) // 4):
                    return pts, cov_arr
            return pts, None


def load_ba_points_ply_meters(ply_path: Path, max_points: int = 24000) -> Optional[np.ndarray]:
    pts, _ = load_ba_points_with_cov_meters(ply_path, max_points=max_points)
    return pts


def _rodrigues_rot_batch(om_dt: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Applies per-point axis-angle rotation `om_dt [N, 3]` to `pts [N, 3]`."""
    th = np.linalg.norm(om_dt, axis=1, keepdims=True)
    small = th[:, 0] < 1e-9
    out = np.empty_like(pts)
    if np.any(small):
        out[small] = pts[small] + np.cross(om_dt[small], pts[small])
    if np.any(~small):
        m = ~small
        k = om_dt[m] / th[m]
        s = np.sin(th[m])
        c = np.cos(th[m])
        p = pts[m]
        kdp = np.sum(k * p, axis=1, keepdims=True)
        out[m] = p * c + np.cross(k, p) * s + k * (kdp * (1.0 - c))
    return out


def _infer_frame_height(cy_val: float, info_src_h: int) -> int:
    if info_src_h >= 16:
        return info_src_h
    if not math.isfinite(cy_val) or cy_val <= 16.0:
        return 0
    if 640.0 <= cy_val <= 820.0:
        return 1440
    if 460.0 <= cy_val <= 610.0:
        return 1080
    if 310.0 <= cy_val <= 410.0:
        return 720
    if 200.0 <= cy_val <= 280.0:
        return 480
    return max(16, int(round(cy_val * 2.0)))


def _unwarp_rs_points(pts_mid: np.ndarray, rs: Optional[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 3-iter rolling-shutter inversion matching C++ `unwarpRollingShutterPoint`."""
    if not rs or len(pts_mid) == 0:
        return pts_mid, np.zeros(len(pts_mid), dtype=np.float64)
    fy = rs["fy"]
    cy = rs["cy"]
    skew = rs["skew"]
    hm1 = rs["hm1"]
    inv_hm1 = 1.0 / hm1
    om = rs["om"]
    vel = rs["vel"]
    p_tv = pts_mid.copy()
    v_row = np.clip(fy * (p_tv[:, 1] / np.maximum(p_tv[:, 2], 1e-6)) + cy, 0.0, hm1)
    dt = skew * (v_row * inv_hm1 - 0.5)
    for _ in range(3):
        p_tv = _rodrigues_rot_batch(-dt[:, None] * om[None, :], pts_mid - dt[:, None] * vel[None, :])
        z_safe = np.maximum(p_tv[:, 2], 1e-6)
        v_row = np.clip(fy * (p_tv[:, 1] / z_safe) + cy, 0.0, hm1)
        dt = skew * (v_row * inv_hm1 - 0.5)
    return p_tv, dt


def load_session_laser_frames_py(
    session_dir: Path,
    prefer_cnn_laser: bool = True,
    z_min_m: float = 0.04,
    z_max_m: float = 2.00,
    with_rs: bool = False,
) -> List[Tuple]:
    """
    Loads posed laser frames from frames.csv + laser_cnn/ (or laser/).
    Returns list of (frame_id, ts_sec, R_wc [3,3], p_wc [3], pts_cam_m [N,3] f32[, rs_dict]).
    """
    csv_path = session_dir / "frames.csv"
    if not csv_path.is_file():
        return []
    cnn_dir = session_dir / "laser_cnn" if prefer_cnn_laser else None
    raw_dir = session_dir / "laser"
    if not raw_dir.is_dir():
        return []

    info_src_h = 0
    if with_rs:
        inf_path = session_dir / "laser_img" / "info.json"
        if inf_path.is_file():
            try:
                info_src_h = int(json.loads(inf_path.read_text()).get("src_h", 0) or 0)
            except Exception:
                info_src_h = 0

    frames = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.reader(f)
        hdr = next(reader, None)
        if not hdr:
            return []
        try:
            i_frame = hdr.index("frame")
            i_ts = hdr.index("ts_ns")
            i_vio = hdr.index("vio_pose16")
        except ValueError:
            return []
        rs_cols = None
        if with_rs:
            req = ("fy", "cy", "skew_s", "omega_x", "omega_y", "omega_z", "vel_x", "vel_y", "vel_z")
            if all(c in hdr for c in req):
                rs_cols = [hdr.index(c) for c in req]

        for row in reader:
            if len(row) <= max(i_frame, i_ts, i_vio):
                continue
            pstr = row[i_vio].strip()
            if len(pstr) < 20:
                continue
            try:
                fid = int(row[i_frame].strip())
                ts_ns = int(row[i_ts].strip())
                vals = np.fromstring(pstr, sep=" ", dtype=np.float64)
                if vals.size != 16 or not np.all(np.isfinite(vals)):
                    continue
            except Exception:
                continue

            fname = f"f{fid:05d}.f32"
            fpath = (cnn_dir / fname) if (cnn_dir is not None and (cnn_dir / fname).is_file()) else (raw_dir / fname)
            if not fpath.is_file() or fpath.stat().st_size < 12:
                continue
            pts = np.fromfile(str(fpath), dtype=np.float32)
            n = pts.size // 3
            if n == 0:
                continue
            pts = (pts[: n * 3].reshape(n, 3)) * 0.001  # mm -> metres
            ok = np.all(np.isfinite(pts), axis=1) & (pts[:, 2] >= z_min_m) & (pts[:, 2] <= z_max_m)
            pts = pts[ok]
            if pts.shape[0] == 0:
                continue

            M = vals.reshape(4, 4)
            R_cw = M[:3, :3]
            t_cw = M[:3, 3]
            R_wc = R_cw.T
            p_wc = -R_wc @ t_cw
            if with_rs:
                rs_info = None
                if rs_cols is not None and len(row) > max(rs_cols):
                    try:
                        rf = [float(row[ci]) for ci in rs_cols]
                        if all(math.isfinite(v) for v in rf) and rf[0] > 10.0 and 0.0005 <= rf[2] <= 0.040:
                            fh = _infer_frame_height(rf[1], info_src_h)
                            if fh >= 16:
                                om = np.array(rf[3:6], dtype=np.float64)
                                vel = np.array(rf[6:9], dtype=np.float64)
                                wn = float(np.linalg.norm(om))
                                vn = float(np.linalg.norm(vel))
                                if wn >= 1e-4 or vn >= 1e-4:
                                    if wn > 6.0:
                                        om *= 6.0 / wn
                                    if vn > 2.5:
                                        vel *= 2.5 / vn
                                    rs_info = {
                                        "fy": rf[0],
                                        "cy": rf[1],
                                        "skew": rf[2],
                                        "hm1": float(fh - 1),
                                        "om": om,
                                        "vel": vel,
                                    }
                    except Exception:
                        rs_info = None
                frames.append((fid, ts_ns * 1e-9, R_wc, p_wc, pts, rs_info))
            else:
                frames.append((fid, ts_ns * 1e-9, R_wc, p_wc, pts))
    return frames


def refine_laser_plane_post_ba(
    session_dir: Path,
    prefer_cnn_laser: bool = True,
) -> Optional[Dict]:
    """
    Session-only 3-DoF rigid laser plane refinement anchored to BA 3D landmarks (`ba_object_points.ply`),
    with exact rolling-shutter compensation matching C++ `LaserPostBaRefiner`.
    Never modifies phone calibration files.
    """
    ba_pts, ba_cov6 = load_ba_points_with_cov_meters(session_dir / "ba_object_points.ply")
    if ba_pts is None or len(ba_pts) < 40:
        return None
    frames = load_session_laser_frames_py(session_dir, prefer_cnn_laser=prefer_cnn_laser, with_rs=True)
    if len(frames) < 16:
        return None

    # 1. Fit initial rigid laser plane n·P_tv + d = 0 from RS-unwarped camera-frame laser points.
    sample_pts = []
    f_step = max(1, len(frames) // 120)
    for _, _, _, _, pts, rs in frames[::f_step]:
        p_step = max(1, len(pts) // 256)
        p_sub = pts[::p_step].astype(np.float64)
        p_tv, _ = _unwarp_rs_points(p_sub, rs)
        ok = np.all(np.isfinite(p_tv), axis=1) & (p_tv[:, 2] > 0.04)
        if np.any(ok):
            sample_pts.append(p_tv[ok])
    if not sample_pts:
        return None
    all_c = np.vstack(sample_pts)
    if len(all_c) < 200:
        return None
    mean_c = all_c.mean(axis=0)
    _, _, vt = np.linalg.svd(all_c - mean_c, full_matrices=False)
    n0 = vt[2]
    n0 /= np.linalg.norm(n0)
    d0 = -float(np.dot(n0, mean_c))  # metres: n0·P + d0 = 0
    if d0 > 0.0:
        n0 = -n0
        d0 = -d0
    init_baseline_mm = abs(d0) * 1000.0
    if init_baseline_mm < 15.0 or init_baseline_mm > 500.0:
        return None

    # 2. Collect tight (BA_3D ∩ laser stripe) anchors in RS-unwarped camera frame,
    #    preserving exact normal-projected 3D covariance weight when available.
    anchors_p_cam = []
    anchors_w_prec = []
    for _, _, R_wc, p_wc, pts_c, rs in frames[::f_step]:
        if len(pts_c) < 12:
            continue
        p_tv, _ = _unwarp_rs_points(pts_c.astype(np.float64), rs)
        ok_l = np.all(np.isfinite(p_tv), axis=1) & (p_tv[:, 2] > 0.04)
        if np.count_nonzero(ok_l) < 12:
            continue
        p_tv = p_tv[ok_l]
        rays_l = p_tv[:, :2] / p_tv[:, 2:3]  # [M, 2]
        # BA points in frame-midpoint camera coordinates, then RS-unwarped to row exposure time.
        ba_c = (ba_pts - p_wc[None, :]) @ R_wc
        z_ba = ba_c[:, 2]
        in_z = (z_ba > 0.08) & (z_ba < 1.50)
        if not np.any(in_z):
            continue
        idx_z = np.nonzero(in_z)[0]
        ba_c = ba_c[idx_z]
        ba_tv, _ = _unwarp_rs_points(ba_c, rs)
        ok_b = np.all(np.isfinite(ba_tv), axis=1) & (ba_tv[:, 2] > 0.06)
        if not np.any(ok_b):
            continue
        idx_b = idx_z[ok_b]
        ba_tv = ba_tv[ok_b]
        rays_b = ba_tv[:, :2] / ba_tv[:, 2:3]

        # Only consider BA points within +-60 mm of initial plane before ray proximity check.
        signed_init = np.abs(ba_tv @ n0 + d0)
        near_p = signed_init < 0.060
        if not np.any(near_p):
            continue
        idx_n = idx_b[near_p]
        ba_tv = ba_tv[near_p]
        rays_b = rays_b[near_p]

        # Vectorized nearest laser ray per candidate BA point (small matrices, < 1 ms).
        l_sub = rays_l[:: max(1, len(rays_l) // 256)]
        diff = rays_b[:, None, :] - l_sub[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        min_d2 = np.min(d2, axis=1)
        hit = min_d2 < (0.0030 ** 2)
        if np.any(hit):
            anchors_p_cam.append(ba_tv[hit])
            if ba_cov6 is not None:
                # Project world-frame Sigma_3D onto world-frame laser plane normal n_w = R_wc @ n0.
                nw = R_wc @ n0
                cv = ba_cov6[idx_n[hit]]
                var_n = (
                    nw[0] * nw[0] * cv[:, 0]
                    + nw[1] * nw[1] * cv[:, 3]
                    + nw[2] * nw[2] * cv[:, 5]
                    + 2.0 * (nw[0] * nw[1] * cv[:, 1] + nw[0] * nw[2] * cv[:, 2] + nw[1] * nw[2] * cv[:, 4])
                )
                valid_v = (cv[:, 0] > 0.0) & np.isfinite(var_n) & (var_n > 0.0)
                w_p = np.ones(len(cv), dtype=np.float64)
                # 1.0 mm floor variance (1e-6 m^2)
                w_p[valid_v] = 1.0 / (var_n[valid_v] + 1.0e-6)
                med_wp = float(np.median(w_p[valid_v])) if np.any(valid_v) else 1.0
                if med_wp > 0.0:
                    w_p = np.clip(w_p / med_wp, 0.10, 8.0)
                anchors_w_prec.append(w_p)

    if not anchors_p_cam:
        return None
    A = np.vstack(anchors_p_cam)
    if len(A) < 40:
        return None
    w_prec = np.concatenate(anchors_w_prec) if (anchors_w_prec and len(anchors_w_prec) == len(anchors_p_cam)) else np.ones(len(A), dtype=np.float64)

    # 3. Robust Cauchy-IRLS plane fit (n·P + d = 0) weighted by RaCo-propagated 3D precision.
    init_err_mm = float(np.median(np.abs(A @ n0 + d0)) * 1000.0)
    n_cur = n0.copy()
    d_cur = float(d0)
    delta = 0.004  # 4 mm Cauchy scale
    for _ in range(12):
        r = A @ n_cur + d_cur
        w = (1.0 / (1.0 + (r / delta) ** 2)) * w_prec
        ws = float(np.sum(w))
        if ws < 20.0:
            return None
        mu = np.sum(A * w[:, None], axis=0) / ws
        X = (A - mu) * np.sqrt(w)[:, None]
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        n_new = vt[2]
        if np.dot(n_new, n0) < 0.0:
            n_new = -n_new
        n_cur = n_new / np.linalg.norm(n_new)
        d_cur = -float(np.dot(n_cur, mu))

    final_err_mm = float(np.median(np.abs(A @ n_cur + d_cur)) * 1000.0)
    tilt_deg = math.degrees(math.acos(min(1.0, max(-1.0, float(np.dot(n0, n_cur))))))
    d_delta_mm = (abs(d_cur) - abs(d0)) * 1000.0

    # Strict physical acceptance guardrails (never jump > 6 deg or > 20 mm baseline).
    if (
        tilt_deg > 6.0
        or abs(d_delta_mm) > 20.0
        or final_err_mm >= init_err_mm * 0.98
        or (init_err_mm - final_err_mm) < 0.05
    ):
        return None

    return {
        "accepted": True,
        "plane4": [float(n_cur[0]), float(n_cur[1]), float(n_cur[2]), float(d_cur * 1000.0)],
        "init_err_mm": round(init_err_mm, 3),
        "final_err_mm": round(final_err_mm, 3),
        "tilt_deg": round(tilt_deg, 3),
        "baseline_delta_mm": round(d_delta_mm, 3),
        "anchors": int(len(A)),
        "summary": (
            f"Session 3-DoF plane refined: {init_err_mm:.2f}->{final_err_mm:.2f} mm "
            f"(dB={d_delta_mm:+.2f} mm, tilt={tilt_deg:.2f} deg, {len(A)} BA anchors)"
        ),
    }


# ==============================================================================
# Scan Box ROI Loader (`scan_box.json`, schema `easyscanner.scan_box.v1`)
# ==============================================================================
def load_scan_box_aabb_m(
    session_dir: Path,
    deltas: Optional[Union[np.ndarray, Sequence[np.ndarray]]] = None,
    pad_m: float = 0.035,
) -> Optional[List[float]]:
    """
    Loads `scan_box.json` (`easyscanner.scan_box.v1`), optionally transforms its 8 corners by the
    median 6-DoF BA/P2Pl residual delta(s), and returns `[minX, minY, minZ, maxX, maxY, maxZ]`
    in world metres padded by `pad_m`.
    """
    box_path = session_dir / "scan_box.json"
    if not box_path.is_file():
        return None
    try:
        doc = json.loads(box_path.read_text())
    except Exception:
        return None
    if not isinstance(doc, dict):
        return None

    center_m = doc.get("center_m")
    if isinstance(center_m, list) and len(center_m) >= 3:
        wx, wy, wz = float(center_m[0]), float(center_m[1]), float(center_m[2])
    elif all(k in doc for k in ("wx", "wy", "wz")):
        wx, wy, wz = float(doc["wx"]), float(doc["wy"]), float(doc["wz"])
    else:
        return None

    half_ext = doc.get("half_extents_m")
    if isinstance(half_ext, list) and len(half_ext) >= 3:
        hx, hy, hz = float(half_ext[0]), float(half_ext[1]), float(half_ext[2])
    elif all(k in doc for k in ("half_x", "half_y", "half_z")):
        hx, hy, hz = float(doc["half_x"]), float(doc["half_y"]), float(doc["half_z"])
    else:
        return None

    yaw_rad = float(doc.get("yaw_rad", 0.0) or 0.0)
    vals = (wx, wy, wz, hx, hy, hz, yaw_rad)
    if not all(math.isfinite(v) for v in vals) or hx <= 1e-3 or hy <= 1e-3 or hz <= 1e-3:
        return None

    # Build 8 oriented corners in world metres (TargetTracker3D: local->world rotates XY by +yaw_rad).
    cy = math.cos(yaw_rad)
    sy = math.sin(yaw_rad)
    corners = []
    for sx in (-hx, hx):
        for sy_v in (-hy, hy):
            dx = cy * sx - sy * sy_v
            dy = sy * sx + cy * sy_v
            for sz in (-hz, hz):
                corners.append([wx + dx, wy + dy, wz + sz])
    pts = np.asarray(corners, dtype=np.float64)

    # Apply one or more sequential median 6-DoF BA/P2Pl residuals: P_new = R_med @ P_old + dt_med.
    delta_list: List[np.ndarray] = []
    if isinstance(deltas, np.ndarray):
        delta_list = [deltas]
    elif deltas is not None:
        delta_list = [d for d in deltas if isinstance(d, np.ndarray) and d.ndim == 2 and d.shape[1] >= 8]

    for darr in delta_list:
        if darr.shape[0] == 0:
            continue
        q_med = np.median(darr[:, 1:5], axis=0)
        qn = float(np.linalg.norm(q_med))
        if qn > 1e-9:
            q_med = q_med / qn
            R_med = quat_to_rotmat(float(q_med[0]), float(q_med[1]), float(q_med[2]), float(q_med[3]))
        else:
            R_med = np.eye(3, dtype=np.float64)
        dt_med = np.median(darr[:, 5:8], axis=0)
        if np.all(np.isfinite(R_med)) and np.all(np.isfinite(dt_med)):
            pts = (pts @ R_med.T) + dt_med[None, :]

    lo = np.min(pts, axis=0) - float(pad_m)
    hi = np.max(pts, axis=0) + float(pad_m)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        return None
    return [float(lo[0]), float(lo[1]), float(lo[2]), float(hi[0]), float(hi[1]), float(hi[2])]


# ==============================================================================
# Pre-Scan Table Heightmap & Non-Destructive 2-Stage Clean Object Isolation
# ==============================================================================
def _apply_deltas_to_plane_and_points(
    normal: np.ndarray,
    d: float,
    pts: Optional[np.ndarray],
    deltas: Optional[Union[np.ndarray, Sequence[np.ndarray]]],
) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
    """Transforms a world plane `(n, d)` and optional 3D points by sequential median 6-DoF BA/P2Pl deltas."""
    n_cur = normal.astype(np.float64).copy()
    d_cur = float(d)
    p_cur = pts.astype(np.float64).copy() if (pts is not None and len(pts) > 0) else pts

    delta_list: List[np.ndarray] = []
    if isinstance(deltas, np.ndarray):
        delta_list = [deltas]
    elif deltas is not None:
        delta_list = [arr for arr in deltas if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[1] >= 8]

    for darr in delta_list:
        if darr.shape[0] == 0:
            continue
        q_med = np.median(darr[:, 1:5], axis=0)
        qn = float(np.linalg.norm(q_med))
        if qn > 1e-9:
            q_med = q_med / qn
            R_med = quat_to_rotmat(float(q_med[0]), float(q_med[1]), float(q_med[2]), float(q_med[3]))
        else:
            R_med = np.eye(3, dtype=np.float64)
        dt_med = np.median(darr[:, 5:8], axis=0)
        if np.all(np.isfinite(R_med)) and np.all(np.isfinite(dt_med)):
            n_cur = R_med @ n_cur
            n_norm = float(np.linalg.norm(n_cur))
            if n_norm > 1e-9:
                n_cur = n_cur / n_norm
            d_cur = d_cur - float(np.dot(n_cur, dt_med))
            if p_cur is not None and len(p_cur) > 0:
                p_cur = (p_cur @ R_med.T) + dt_med[None, :]
    return n_cur, d_cur, p_cur


def load_pre_scan_table(
    session_dir: Path,
    deltas: Optional[Union[np.ndarray, Sequence[np.ndarray]]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Loads `pre_scan_table.json` (`easyscanner.pre_scan_table.v1`) and transforms its fitted table
    plane and 15 mm 2D heightmap cell anchors into the post-BA/P2Pl world frame.
    """
    tbl_path = session_dir / "pre_scan_table.json"
    if not tbl_path.is_file():
        return None
    try:
        doc = json.loads(tbl_path.read_text())
    except Exception:
        return None
    if not isinstance(doc, dict):
        return None
    n_raw = doc.get("normal")
    if not isinstance(n_raw, list) or len(n_raw) < 3:
        return None
    n_vec = np.array([float(n_raw[0]), float(n_raw[1]), float(n_raw[2])], dtype=np.float64)
    n_len = float(np.linalg.norm(n_vec))
    d_val = float(doc.get("d", float("nan")))
    cell_m = float(doc.get("cell_size_m", 0.015) or 0.015)
    if not (np.all(np.isfinite(n_vec)) and n_len > 0.5 and math.isfinite(d_val) and cell_m > 1e-4):
        return None
    n_vec /= n_len

    # Reconstruct 3D cell surface centers so BA/P2Pl deltas transform the local 2D bow map accurately.
    raw_cells = doc.get("cells")
    cell_pts_list: List[List[float]] = []
    if isinstance(raw_cells, list) and abs(float(n_vec[2])) > 0.2:
        for item in raw_cells:
            if not isinstance(item, list) or len(item) < 3:
                continue
            gx, gy, h_mm = int(item[0]), int(item[1]), float(item[2])
            if not math.isfinite(h_mm):
                continue
            cx = (gx + 0.5) * cell_m
            cy = (gy + 0.5) * cell_m
            h_m = h_mm * 0.001
            cz = (h_m - d_val - n_vec[0] * cx - n_vec[1] * cy) / n_vec[2]
            if math.isfinite(cz):
                cell_pts_list.append([cx, cy, cz])
    cell_pts = np.asarray(cell_pts_list, dtype=np.float64) if cell_pts_list else None

    n_tf, d_tf, cell_pts_tf = _apply_deltas_to_plane_and_points(n_vec, d_val, cell_pts, deltas)
    pre_cells: Dict[Tuple[int, int], float] = {}
    if cell_pts_tf is not None and len(cell_pts_tf) > 0:
        h_tf = cell_pts_tf @ n_tf + d_tf
        gxs = np.floor(cell_pts_tf[:, 0] / cell_m).astype(np.int64)
        gys = np.floor(cell_pts_tf[:, 1] / cell_m).astype(np.int64)
        for gx, gy, hv in zip(gxs, gys, h_tf):
            if math.isfinite(float(hv)):
                pre_cells[(int(gx), int(gy))] = float(np.clip(hv, -0.008, 0.008))

    return {
        "normal": n_tf,
        "d": d_tf,
        "cell_size_m": cell_m,
        "cells": pre_cells,
        "table_mad_mm": float(doc.get("table_mad_mm", 0.0) or 0.0),
        "point_count": int(doc.get("point_count", 0) or 0),
    }


def _pack_cell_keys(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    return (gx.astype(np.int64) << 32) ^ (gy.astype(np.int64) & np.int64(0xFFFFFFFF))


def isolate_object_only_points(
    xyz_m: np.ndarray,
    cam_m: Optional[np.ndarray],
    session_dir: Path,
    deltas: Optional[Union[np.ndarray, Sequence[np.ndarray]]] = None,
    scan_box_aabb6: Optional[List[float]] = None,
    in_footprint_min_h_m: float = 0.0008,
    out_footprint_min_h_m: float = 0.0070,
    seed_min_h_m: float = 0.0070,
    fp_cell_m: float = 0.0030,
    min_seed_pts_per_cell: int = 8,
) -> Optional[Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]]:
    """
    Non-destructive 2-Stage Footprint-Preserving Table Subtraction using `pre_scan_table.json`:
    1. Transforms the pre-scan table plane & 15 mm heightmap by BA/P2Pl deltas, then re-anchors
       the plane + 15 mm 2D local bow heightmap onto post-BA table points outside the object's
       shadow (falling back to transformed pre-scan cells underneath the object).
    2. Seeds the object XY footprint on a 3 mm grid strictly from `h_local >= 7.0 mm` (dilated by
       1 cell = ±3 mm) and keeps inside-footprint points down to `0.8 mm` (outside `>= 7.0 mm`).

    Returns `(obj_xyz_m, obj_cam_m, stats_dict)` or `None` if `pre_scan_table.json` is absent or
    fewer than 200 foreground points survive.
    """
    if xyz_m is None or len(xyz_m) < 200:
        return None
    tbl = load_pre_scan_table(session_dir, deltas=deltas)
    if tbl is None:
        return None

    pts = xyz_m.astype(np.float64, copy=False)
    n_prior: np.ndarray = tbl["normal"]
    d_prior: float = tbl["d"]
    cell_m: float = tbl["cell_size_m"]
    pre_cells: Dict[Tuple[int, int], float] = tbl["cells"]

    # Stage 0: Re-anchor pre-scan table plane & 15 mm local heightmap to crisp post-BA table points
    # strictly OUTSIDE the object's high-elevation shadow (removes any 1–2 mm VIO->BA residual shift!).
    h_prior = pts @ n_prior + d_prior
    n_tbl = n_prior
    d_tbl = d_prior
    reanchored = False

    hi_mask = h_prior >= 0.010
    shadow_keys = np.empty(0, dtype=np.int64)
    if int(np.count_nonzero(hi_mask)) >= 20:
        sh_gx = np.floor(pts[hi_mask, 0] / cell_m).astype(np.int64)
        sh_gy = np.floor(pts[hi_mask, 1] / cell_m).astype(np.int64)
        uniq_sh = np.unique(np.stack([sh_gx, sh_gy], axis=1), axis=0)
        sh_set = set()
        for cx_i, cy_i in uniq_sh:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    sh_set.add((int(cx_i + dx), int(cy_i + dy)))
        if sh_set:
            shadow_keys = np.array([(c[0] << 32) ^ (c[1] & 0xFFFFFFFF) for c in sh_set], dtype=np.int64)

    all_cgx = np.floor(pts[:, 0] / cell_m).astype(np.int64)
    all_cgy = np.floor(pts[:, 1] / cell_m).astype(np.int64)
    all_ckeys = _pack_cell_keys(all_cgx, all_cgy)
    not_shadow = ~np.isin(all_ckeys, shadow_keys) if len(shadow_keys) > 0 else np.ones(len(pts), dtype=bool)
    tbl_cand = not_shadow & (np.abs(h_prior) <= 0.012)

    if int(np.count_nonzero(tbl_cand)) >= 200:
        tpts = pts[tbl_cand]
        if len(tpts) > 60000:
            tpts = tpts[:: max(1, len(tpts) // 60000)]
        mu = np.mean(tpts, axis=0)
        _, _, vh = np.linalg.svd(tpts - mu, full_matrices=False)
        n_cand = vh[-1]
        if float(np.dot(n_cand, n_prior)) < 0.0:
            n_cand = -n_cand
        if float(np.dot(n_cand, n_prior)) >= 0.96:
            n_tbl = n_cand / max(1e-9, float(np.linalg.norm(n_cand)))
            d_tbl = -float(np.dot(n_tbl, mu))
            reanchored = True

    h_plane = pts @ n_tbl + d_tbl

    # Build combined 15 mm local table heightmap: post-BA table cells (outside object shadow) +
    # transformed pre-scan cells (fills underneath the object!).
    # Shift pre-scan cells by median offset between post-BA and pre-scan planes so both agree cleanly.
    cell_map: Dict[int, float] = {}
    if pre_cells:
        plane_shift = 0.0
        if reanchored and int(np.count_nonzero(tbl_cand)) >= 50:
            plane_shift = float(np.median(h_plane[tbl_cand] - h_prior[tbl_cand]))
        for (gx, gy), hv in pre_cells.items():
            ck = (int(gx) << 32) ^ (int(gy) & 0xFFFFFFFF)
            cell_map[ck] = float(np.clip(hv + plane_shift, -0.008, 0.008))

    post_tbl_mask = not_shadow & (np.abs(h_plane) <= 0.008)
    if int(np.count_nonzero(post_tbl_mask)) >= 50:
        t_keys = all_ckeys[post_tbl_mask]
        t_h = h_plane[post_tbl_mask]
        order = np.argsort(t_keys)
        sk = t_keys[order]
        sh = t_h[order]
        splits = np.flatnonzero(np.diff(sk) != 0) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [len(sk)]))
        for s_i, e_i in zip(starts, ends):
            if e_i - s_i >= 5:
                cell_map[int(sk[s_i])] = float(np.clip(np.median(sh[s_i:e_i]), -0.008, 0.008))

    # Vectorized local 2D table offset lookup (direct cell, then 8-neighbor average fallback).
    z_off = np.zeros(len(pts), dtype=np.float64)
    if cell_map:
        uniq_k, inv = np.unique(all_ckeys, return_inverse=True)
        uniq_off = np.zeros(len(uniq_k), dtype=np.float64)
        for ui, k_int in enumerate(uniq_k):
            ki = int(k_int)
            val = cell_map.get(ki)
            if val is not None:
                uniq_off[ui] = val
            else:
                gx = ki >> 32
                gy_u = ki & 0xFFFFFFFF
                gy = gy_u - 0x100000000 if (gy_u & 0x80000000) else gy_u
                nb_sum = 0.0
                nb_n = 0
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nk = ((gx + dx) << 32) ^ ((gy + dy) & 0xFFFFFFFF)
                        nv = cell_map.get(nk)
                        if nv is not None:
                            nb_sum += nv
                            nb_n += 1
                if nb_n > 0:
                    uniq_off[ui] = nb_sum / nb_n
        z_off = uniq_off[inv]

    h_local = h_plane - z_off
    tbl_mad_mm = (
        float(np.median(np.abs(h_local[post_tbl_mask])) * 1000.0)
        if int(np.count_nonzero(post_tbl_mask)) >= 50
        else float(tbl["table_mad_mm"])
    )

    in_box = np.ones(len(pts), dtype=bool)
    if scan_box_aabb6 and len(scan_box_aabb6) == 6:
        lo = np.array(scan_box_aabb6[:3], dtype=np.float64)
        hi = np.array(scan_box_aabb6[3:6], dtype=np.float64)
        in_box = np.all((pts >= lo[None, :]) & (pts <= hi[None, :]), axis=1)

    # Stage 1: Seed object XY footprint strictly from high foreground (h_local >= 7 mm) on 3 mm grid.
    fg_seed = in_box & (h_local >= seed_min_h_m)
    if int(np.count_nonzero(fg_seed)) < 30:
        return None
    fp_gx_seed = np.floor(pts[fg_seed, 0] / fp_cell_m).astype(np.int64)
    fp_gy_seed = np.floor(pts[fg_seed, 1] / fp_cell_m).astype(np.int64)
    uniq_fp, cnt_fp = np.unique(np.stack([fp_gx_seed, fp_gy_seed], axis=1), axis=0, return_counts=True)
    eff_min_seed = min(int(min_seed_pts_per_cell), max(2, len(pts) // 15000))
    valid_fp = uniq_fp[cnt_fp >= eff_min_seed]
    if len(valid_fp) == 0:
        return None

    fp_set = set()
    for cx_i, cy_i in valid_fp:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                fp_set.add((int(cx_i + dx), int(cy_i + dy)))

    # Filter out tiny disconnected stray table-edge curls (< 3% of kept points, e.g. distant bowed
    # edges) while keeping all genuine objects in multi-part scans.
    all_fp_gx = np.floor(pts[:, 0] / fp_cell_m).astype(np.int64)
    all_fp_gy = np.floor(pts[:, 1] / fp_cell_m).astype(np.int64)
    all_fp_keys = _pack_cell_keys(all_fp_gx, all_fp_gy)
    fp_keys_init = np.array([(c[0] << 32) ^ (c[1] & 0xFFFFFFFF) for c in fp_set], dtype=np.int64)
    in_fp_init = np.isin(all_fp_keys, fp_keys_init)
    keep_init = in_box & np.where(in_fp_init, h_local >= in_footprint_min_h_m, h_local >= out_footprint_min_h_m)

    if len(fp_set) > 1 and int(np.count_nonzero(keep_init)) >= 200:
        # Count points per 3 mm XY cell among initial kept points (also include outer high cells).
        kept_gx = all_fp_gx[keep_init]
        kept_gy = all_fp_gy[keep_init]
        u_kc, c_kc = np.unique(np.stack([kept_gx, kept_gy], axis=1), axis=0, return_counts=True)
        cell_pt_cnt: Dict[Tuple[int, int], int] = {
            (int(gx), int(gy)): int(cnt) for (gx, gy), cnt in zip(u_kc, c_kc)
        }
        all_cells = set(fp_set) | set(cell_pt_cnt.keys())
        visited: set = set()
        comps: List[Tuple[int, List[Tuple[int, int]]]] = []
        for seed in all_cells:
            if seed in visited:
                continue
            stack = [seed]
            visited.add(seed)
            comp_cells: List[Tuple[int, int]] = []
            comp_pts = 0
            while stack:
                cx_i, cy_i = stack.pop()
                comp_cells.append((cx_i, cy_i))
                comp_pts += cell_pt_cnt.get((cx_i, cy_i), 0)
                for dx in (-2, -1, 0, 1, 2):
                    for dy in (-2, -1, 0, 1, 2):
                        if dx == 0 and dy == 0:
                            continue
                        nb = (cx_i + dx, cy_i + dy)
                        if nb in all_cells and nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
            if comp_pts > 0:
                comps.append((comp_pts, comp_cells))
        if len(comps) > 1:
            comps.sort(key=lambda item: item[0], reverse=True)
            total_kept_init = sum(c[0] for c in comps)
            min_comp_pts = max(150, int(0.03 * total_kept_init))
            kept_cells: set = set()
            for idx_c, (c_pts, c_cells) in enumerate(comps):
                if idx_c == 0 or c_pts >= min_comp_pts:
                    kept_cells.update(c_cells)
            kept_cell_keys = np.array(
                [(c[0] << 32) ^ (c[1] & 0xFFFFFFFF) for c in kept_cells], dtype=np.int64
            )
            keep = keep_init & np.isin(all_fp_keys, kept_cell_keys)
            fp_set = fp_set & kept_cells
        else:
            keep = keep_init
    else:
        keep = keep_init

    kept_n = int(np.count_nonzero(keep))
    if kept_n < 200:
        return None

    obj_xyz = np.ascontiguousarray(xyz_m[keep], dtype=np.float32)
    obj_cam = np.ascontiguousarray(cam_m[keep], dtype=np.float32) if (cam_m is not None and len(cam_m) == len(xyz_m)) else None
    removed_n = int(len(pts) - kept_n)
    stats = {
        "total_points": int(len(pts)),
        "object_points": kept_n,
        "table_removed_points": removed_n,
        "table_removed_pct": round(100.0 * removed_n / max(1, len(pts)), 2),
        "local_table_mad_mm": round(tbl_mad_mm, 3),
        "footprint_cells": int(len(fp_set)),
        "reanchored_to_post_ba": reanchored,
        "in_footprint_min_mm": round(in_footprint_min_h_m * 1000.0, 2),
        "out_footprint_min_mm": round(out_footprint_min_h_m * 1000.0, 2),
    }
    return obj_xyz, obj_cam, stats


def write_laser_ply_from_xyz_m(
    xyz_m: np.ndarray,
    out_ply_path: Path,
    session_dir: Optional[Path] = None,
    cam_m: Optional[np.ndarray] = None,
    colorize_fusion_photos: bool = False,
    comment: str = "EasyScanner PC-CUDA metric point cloud (millimetres)",
) -> Dict[str, Any]:
    """Writes a height-colored (or photo-colored) metric binary little-endian PLY (mm) from world-metres xyz."""
    count = int(xyz_m.shape[0])
    z_lo = float(np.percentile(xyz_m[:, 2], 1.0))
    z_hi = float(np.percentile(xyz_m[:, 2], 99.0))
    z_span = max(1e-4, z_hi - z_lo)
    t = np.clip((xyz_m[:, 2] - z_lo) / z_span, 0.0, 1.0)
    rgb = np.empty((count, 3), dtype=np.uint8)
    rgb[:, 0] = np.clip(36.0 + 215.0 * t, 0, 255).astype(np.uint8)
    rgb[:, 1] = np.clip(190.0 + 50.0 * (1.0 - np.abs(2.0 * t - 1.0)), 0, 255).astype(np.uint8)
    rgb[:, 2] = np.clip(240.0 * (1.0 - t) + 30.0, 0, 255).astype(np.uint8)

    colored_from_photos = False
    if colorize_fusion_photos and session_dir is not None:
        photo_rgb = _colorize_from_photos(xyz_m, session_dir, world_cam_m=cam_m)
        if photo_rgb is not None:
            has_rgb = np.any(photo_rgb > 0, axis=1)
            rgb[has_rgb] = photo_rgb[has_rgb]
            colored_from_photos = True

    xyz_mm = (xyz_m * 1000.0).astype("<f4")
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    packed = np.empty(count, dtype=dtype)
    packed["x"] = xyz_mm[:, 0]
    packed["y"] = xyz_mm[:, 1]
    packed["z"] = xyz_mm[:, 2]
    packed["r"] = rgb[:, 0]
    packed["g"] = rgb[:, 1]
    packed["b"] = rgb[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"comment {comment}\n"
        f"element vertex {count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    out_ply_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_ply_path.with_suffix(".ply.tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        packed.tofile(f)
    os.replace(tmp, out_ply_path)
    return {
        "points": count,
        "size_bytes": out_ply_path.stat().st_size,
        "colored_from_photos": colored_from_photos,
    }


# ==============================================================================
# Multi-Camera Splat Manifest Helpers & Brown-Conrady Distortion Projection
# ==============================================================================
def build_splat_camera_lookup(manifest: Dict[str, Any]) -> Tuple[Dict[int, Dict], Dict[str, Dict], Dict]:
    """Builds `(by_index, by_label, fallback_cam)` maps from `splat_session.json`."""
    by_idx: Dict[int, Dict] = {}
    by_label: Dict[str, Dict] = {}
    for i, c in enumerate(manifest.get("cameras") or []):
        if not isinstance(c, dict):
            continue
        idx = int(c.get("index", i))
        by_idx[idx] = c
        lbl = str(c.get("label") or c.get("lens_role") or "").strip().lower()
        if lbl:
            by_label[lbl] = c
            if lbl in ("uw", "ultrawide", "ultra_wide"):
                by_label.setdefault("uw", c)
                by_label.setdefault("ultrawide", c)
            elif lbl in ("wide", "main", "primary"):
                by_label.setdefault("wide", c)
                by_label.setdefault("main", c)

    fallback = by_idx.get(0) or (next(iter(by_idx.values())) if by_idx else None)
    if fallback is None:
        cal = manifest.get("calibrated_intrinsics")
        if isinstance(cal, dict):
            fallback = cal
        else:
            fallback = {}
    return by_idx, by_label, fallback


def resolve_splat_camera(
    entry: Dict[str, Any],
    by_idx: Dict[int, Dict],
    by_label: Dict[str, Dict],
    fallback: Dict[str, Any],
) -> Dict[str, Any]:
    """Resolves camera metadata from `entry['camera']` or `entry['camera_index']` (int or string)."""
    raw_cam = entry.get("camera") if entry.get("camera") is not None else entry.get("camera_index", 0)
    if isinstance(raw_cam, (int, np.integer)):
        return by_idx.get(int(raw_cam)) or fallback
    if isinstance(raw_cam, str):
        s = raw_cam.strip().lower()
        if s.lstrip("-").isdigit():
            return by_idx.get(int(s)) or fallback
        if s in by_label:
            return by_label[s]
        if s in ("uw", "ultrawide", "ultra_wide"):
            return by_label.get("uw") or by_label.get("ultrawide") or by_idx.get(1) or fallback
        if s in ("wide", "main", "primary"):
            return by_label.get("wide") or by_label.get("main") or by_idx.get(0) or fallback
    return by_idx.get(0) or fallback


def _extract_dist5(entry: Dict[str, Any], cam: Dict[str, Any]) -> Optional[Tuple[float, float, float, float, float]]:
    raw = entry.get("dist")
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raw = cam.get("dist")
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        return None
    vals = [0.0, 0.0, 0.0, 0.0, 0.0]
    for i in range(min(5, len(raw))):
        try:
            v = float(raw[i])
            vals[i] = v if math.isfinite(v) else 0.0
        except Exception:
            vals[i] = 0.0
    if not any(abs(v) > 1e-12 for v in vals):
        return None
    return (vals[0], vals[1], vals[2], vals[3], vals[4])


def _project_brown_conrady(
    xn: np.ndarray,
    yn: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    dist5: Optional[Tuple[float, float, float, float, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Projects normalized rays `(xn, yn)` into raw photo pixel coordinates `(u, v)` using full
    5-parameter Brown-Conrady distortion `(k1, k2, p1, p2, k3)`.
    Returns `(u, v, valid_mask)`.
    """
    if dist5 is None:
        return fx * xn + cx, fy * yn + cy, np.ones(xn.shape, dtype=bool)
    k1, k2, p1, p2, k3 = dist5
    r2 = xn * xn + yn * yn
    rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    # Guard against extreme grazing angles where polynomial distortion can fold back.
    valid = (r2 <= 4.0) & (rad > 0.20) & (rad < 4.0)
    x2 = xn * xn
    y2 = yn * yn
    xy2 = 2.0 * xn * yn
    xd = xn * rad + p1 * xy2 + p2 * (r2 + 2.0 * x2)
    yd = yn * rad + p1 * (r2 + 2.0 * y2) + p2 * xy2
    return fx * xd + cx, fy * yd + cy, valid


# ==============================================================================
# Binary Little-Endian Metric PLY Export (mm, height-colored or Fusion RGB)
# ==============================================================================
def _colorize_from_photos(
    xyz_world_m: np.ndarray,
    session_dir: Path,
    normals_world: Optional[np.ndarray] = None,
    world_cam_m: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """
    Projects metric 3D points/vertices into captured HD Fusion photos (`splat_session.json` +
    `splat_photos/`) with:
      - exact Brown-Conrady distortion (`k1, k2, p1, p2, k3`)
      - per-photo dilated Z-buffer occlusion rejection (`z > z_buf + 8 mm`) to prevent front->back bleed
      - motion-smear filtering (`pixel_smear_px <= 4.0`)
      - sharpness + central-ray + camera-to-surface normal/view-facing weighting
    Falls back cleanly to None when photos/poses are unavailable.
    """
    manifest_path = session_dir / "splat_session.json"
    photos_dir = session_dir / "splat_photos"
    if not manifest_path.is_file() or not photos_dir.is_dir():
        return None
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
    except Exception:
        return None

    raw_frames = manifest.get("frames") or manifest.get("images") or []
    by_idx, by_label, fallback_cam = build_splat_camera_lookup(manifest)
    if not raw_frames or (not by_idx and not fallback_cam):
        return None

    # Filter out heavily motion-smeared views (> 4.0 px), keeping fallback if < 3 remain.
    crisp_frames = []
    for e in raw_frames:
        if not isinstance(e, dict):
            continue
        smear = e.get("pixel_smear_px")
        try:
            smear_f = float(smear) if smear is not None else 0.0
        except Exception:
            smear_f = 0.0
        if not math.isfinite(smear_f) or smear_f <= 4.0:
            crisp_frames.append(e)
    frames = crisp_frames if len(crisp_frames) >= 3 else [e for e in raw_frames if isinstance(e, dict)]
    if not frames:
        return None

    # Compute median sharpness for relative photo quality weighting.
    sharp_vals = []
    for e in frames:
        sh = e.get("sharpness")
        try:
            sh_f = float(sh) if sh is not None else 0.0
            if math.isfinite(sh_f) and sh_f > 0.0:
                sharp_vals.append(sh_f)
        except Exception:
            pass
    med_sharp = float(np.median(sharp_vals)) if sharp_vals else 0.0

    xyz_f32 = np.ascontiguousarray(xyz_world_m, dtype=np.float32)
    N = xyz_f32.shape[0]
    nrm_unit: Optional[np.ndarray] = None
    if normals_world is not None and normals_world.shape[0] == N:
        nf = np.ascontiguousarray(normals_world, dtype=np.float32)
        nlen = np.linalg.norm(nf, axis=1, keepdims=True)
        nrm_unit = np.where(nlen > 1e-6, nf / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)
    cam_ref_dir: Optional[np.ndarray] = None
    if nrm_unit is None and world_cam_m is not None and world_cam_m.shape[0] == N:
        dv = np.ascontiguousarray(world_cam_m, dtype=np.float32) - xyz_f32
        dlen = np.linalg.norm(dv, axis=1, keepdims=True)
        cam_ref_dir = np.where(dlen > 1e-6, dv / np.maximum(dlen, 1e-6), 0.0).astype(np.float32)

    r_sum = np.zeros(N, dtype=np.float32)
    g_sum = np.zeros(N, dtype=np.float32)
    b_sum = np.zeros(N, dtype=np.float32)
    w_sum = np.zeros(N, dtype=np.float32)

    # Cap to <= 36 evenly spaced crisp photos so coloring 2M points takes < 2.5 seconds.
    step = max(1, len(frames) // 36)
    used_photos = 0
    for entry in frames[::step]:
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

        cam = resolve_splat_camera(entry, by_idx, by_label, fallback_cam)
        fx = float(entry.get("fx") or cam.get("fx", 0.0))
        fy = float(entry.get("fy") or cam.get("fy", 0.0))
        cx = float(entry.get("cx") or cam.get("cx", 0.0))
        cy = float(entry.get("cy") or cam.get("cy", 0.0))
        # Entry-level fx/fy/cx/cy (if present) match entry width/height; cam-level match cam width/height.
        has_entry_k = bool(entry.get("fx") and entry.get("fy"))
        cw = float(entry.get("width", 0.0) if has_entry_k else cam.get("width", 0.0))
        ch = float(entry.get("height", 0.0) if has_entry_k else cam.get("height", 0.0))
        if fx <= 10.0 or fy <= 10.0:
            continue
        dist5 = _extract_dist5(entry, cam)

        img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        ih, iw = img.shape[:2]
        if cw > 10.0 and ch > 10.0 and (abs(cw - iw) > 2 or abs(ch - ih) > 2):
            sx = iw / cw
            sy = ih / ch
            fx *= sx
            fy *= sy
            cx *= sx
            cy *= sy

        # Transform world -> camera: P_c = R_cw @ P_w + t_cw
        R_cw = M[:3, :3].astype(np.float32)
        t_cw = M[:3, 3].astype(np.float32)
        P_c = xyz_f32 @ R_cw.T + t_cw[None, :]
        z = P_c[:, 2]
        valid = (z > 0.06) & (z < 2.2)
        if not np.any(valid):
            continue
        idx_v = np.nonzero(valid)[0]
        zv_f = z[idx_v]
        xn = P_c[idx_v, 0] / zv_f
        yn = P_c[idx_v, 1] / zv_f
        u, v, dist_ok = _project_brown_conrady(xn, yn, fx, fy, cx, cy, dist5)
        in_img = dist_ok & (u >= 2.0) & (u < iw - 2.0) & (v >= 2.0) & (v < ih - 2.0)
        if not np.any(in_img):
            continue
        idx_v = idx_v[in_img]
        zv_f = zv_f[in_img]
        ui = np.rint(u[in_img]).astype(np.int32)
        vi = np.rint(v[in_img]).astype(np.int32)

        # Coarse half-res Z-buffer + 3x3 minimum dilation to block occluded back-face bleed!
        ds = 2 if max(iw, ih) >= 640 else 1
        zw = (iw + ds - 1) // ds
        zh = (ih + ds - 1) // ds
        zu = np.clip(ui // ds, 0, zw - 1)
        zv = np.clip(vi // ds, 0, zh - 1)
        zbuf = np.full(zh * zw, np.inf, dtype=np.float32)
        np.minimum.at(zbuf, zv * zw + zu, zv_f)
        zbuf2d = zbuf.reshape(zh, zw)
        zp = np.pad(zbuf2d, 1, mode="constant", constant_values=np.inf)
        zbuf_dil = np.minimum.reduce(
            [
                zp[0:zh, 0:zw], zp[0:zh, 1:zw + 1], zp[0:zh, 2:zw + 2],
                zp[1:zh + 1, 0:zw], zp[1:zh + 1, 1:zw + 1], zp[1:zh + 1, 2:zw + 2],
                zp[2:zh + 2, 0:zw], zp[2:zh + 2, 1:zw + 1], zp[2:zh + 2, 2:zw + 2],
            ]
        )
        unoccluded = zv_f <= (zbuf_dil[zv, zu] + 0.008)
        if not np.any(unoccluded):
            continue
        idx_v = idx_v[unoccluded]
        ui = ui[unoccluded]
        vi = vi[unoccluded]

        # Weight by photo sharpness, low motion smear, central ray, and surface normal/view facing.
        photo_w = 1.0
        if med_sharp > 0.0:
            try:
                sh_v = float(entry.get("sharpness") or 0.0)
                if math.isfinite(sh_v) and sh_v > 0.0:
                    photo_w *= float(np.clip(sh_v / med_sharp, 0.35, 2.0))
            except Exception:
                pass
        try:
            sm_v = float(entry.get("pixel_smear_px") or 0.0)
            if math.isfinite(sm_v) and sm_v > 0.0:
                photo_w *= 1.0 / (1.0 + 0.25 * sm_v)
        except Exception:
            pass

        dx = (ui - iw * 0.5) / (iw * 0.5)
        dy = (vi - ih * 0.5) / (ih * 0.5)
        wt = (np.clip(1.2 - 0.5 * (dx * dx + dy * dy), 0.2, 1.2) * photo_w).astype(np.float32)

        if nrm_unit is not None or cam_ref_dir is not None:
            cam_w = (-R_cw.T @ t_cw).astype(np.float32)
            vdir = cam_w[None, :] - xyz_f32[idx_v]
            vlen = np.linalg.norm(vdir, axis=1, keepdims=True)
            vdir = vdir / np.maximum(vlen, 1e-6)
            if nrm_unit is not None:
                ndot = np.sum(nrm_unit[idx_v] * vdir, axis=1)
                facing = ndot > 0.05
                if not np.any(facing):
                    continue
                idx_v = idx_v[facing]
                ui = ui[facing]
                vi = vi[facing]
                wt = wt[facing] * np.power(np.clip(ndot[facing], 0.05, 1.0), 1.5).astype(np.float32)
            elif cam_ref_dir is not None:
                ldot = np.sum(cam_ref_dir[idx_v] * vdir, axis=1)
                facing = ldot > -0.15
                if not np.any(facing):
                    continue
                idx_v = idx_v[facing]
                ui = ui[facing]
                vi = vi[facing]
                wt = wt[facing] * np.clip(0.35 + 0.65 * np.maximum(ldot[facing], 0.0), 0.15, 1.0).astype(np.float32)

        rgb = img[vi, ui].astype(np.float32)
        r_sum[idx_v] += rgb[:, 0] * wt
        g_sum[idx_v] += rgb[:, 1] * wt
        b_sum[idx_v] += rgb[:, 2] * wt
        w_sum[idx_v] += wt
        used_photos += 1

    if used_photos == 0 or np.count_nonzero(w_sum > 0.0) < max(10, N // 15):
        return None
    out = np.zeros((N, 3), dtype=np.uint8)
    has = w_sum > 0.0
    out[has, 0] = np.clip(r_sum[has] / w_sum[has], 0, 255).astype(np.uint8)
    out[has, 1] = np.clip(g_sum[has] / w_sum[has], 0, 255).astype(np.uint8)
    out[has, 2] = np.clip(b_sum[has] / w_sum[has], 0, 255).astype(np.uint8)
    return out


def export_laser_ply(
    session_dir: Path,
    out_ply_path: Path,
    prefer_cnn_laser: bool = True,
    override_plane_4: Optional[List[float]] = None,
    colorize_fusion_photos: bool = False,
    core: Optional[Any] = None,
    wide_to_vio_td_shift_sec: float = 0.0,
    enable_reflection_clean: bool = True,
    clean_voxel_mm: float = 2.5,
    num_threads: int = 0,
    scan_box_aabb6: Optional[List[float]] = None,
    out_clean_xyz_f32: Optional[Path] = None,
    out_clean_cam_f32: Optional[Path] = None,
) -> Dict:
    """
    Accumulates all posed laser frames (with exact C++ rolling-shutter plane reprojection,
    optional `scan_box.json` AABB scoping, and multi-view dual-ray reflection/outlier cleaning
    when `core` is provided) into a metric binary little-endian PLY (millimetres, float xyz + uchar rgb)
    compatible with EasyScanner CloudView, TrioSlicer, CloudCompare, Blender, and MeshLab.

    When `out_clean_xyz_f32` / `out_clean_cam_f32` are supplied, retains those cleaned world-metres
    float32 point & camera-center files for downstream Screened Poisson meshing.
    """
    xyz_m: Optional[np.ndarray] = None
    cam_m: Optional[np.ndarray] = None
    frame_count = 0
    refl_meta: Optional[Dict] = None

    has_v2 = core is not None and hasattr(core, "lib") and hasattr(core.lib, "pc_export_clean_laser_cloud_v2")
    has_v1 = core is not None and hasattr(core, "lib") and hasattr(core.lib, "pc_export_clean_laser_cloud")

    # Preferred C++ native path: 1:1 rolling-shutter plane reprojection + scan_box ROI + C++ dual-ray reflection clean!
    if has_v2 or has_v1:
        keep_xyz = out_clean_xyz_f32 is not None
        keep_cam = out_clean_cam_f32 is not None
        tmp_f32 = out_clean_xyz_f32 if keep_xyz else (session_dir / "_pc_cleaned_world_m.f32")
        want_cam_file = keep_cam or (has_v2 and colorize_fusion_photos)
        tmp_cam_f32 = (
            out_clean_cam_f32
            if keep_cam
            else ((session_dir / "_pc_cleaned_cam_m.f32") if want_cam_file else None)
        )
        plane_arr = (
            (ctypes.c_double * 4)(*override_plane_4)
            if (override_plane_4 and len(override_plane_4) == 4)
            else None
        )
        aabb_arr = (
            (ctypes.c_float * 6)(*[float(v) for v in scan_box_aabb6])
            if (scan_box_aabb6 and len(scan_box_aabb6) == 6)
            else None
        )
        json_buf = ctypes.create_string_buffer(8192)
        try:
            if has_v2:
                n_kept = core.lib.pc_export_clean_laser_cloud_v2(
                    str(session_dir).encode("utf-8"),
                    ctypes.c_int(1 if prefer_cnn_laser else 0),
                    ctypes.c_double(wide_to_vio_td_shift_sec),
                    plane_arr,
                    aabb_arr,
                    ctypes.c_int(1 if enable_reflection_clean else 0),
                    ctypes.c_float(clean_voxel_mm),
                    ctypes.c_int(10),
                    ctypes.c_int(num_threads),
                    str(tmp_f32).encode("utf-8"),
                    str(tmp_cam_f32).encode("utf-8") if tmp_cam_f32 is not None else None,
                    json_buf,
                    len(json_buf),
                )
            else:
                n_kept = core.lib.pc_export_clean_laser_cloud(
                    str(session_dir).encode("utf-8"),
                    ctypes.c_int(1 if prefer_cnn_laser else 0),
                    ctypes.c_double(wide_to_vio_td_shift_sec),
                    plane_arr,
                    ctypes.c_int(1 if enable_reflection_clean else 0),
                    ctypes.c_float(clean_voxel_mm),
                    ctypes.c_int(10),
                    ctypes.c_int(num_threads),
                    str(tmp_f32).encode("utf-8"),
                    json_buf,
                    len(json_buf),
                )
            jraw = json_buf.value.decode("utf-8", errors="ignore")
            if jraw:
                try:
                    refl_meta = json.loads(jraw)
                except Exception:
                    refl_meta = None
            if n_kept > 0 and tmp_f32.is_file():
                raw = np.fromfile(str(tmp_f32), dtype=np.float32)
                n_actual = raw.size // 3
                if n_actual > 0:
                    xyz_m = raw[: n_actual * 3].reshape(n_actual, 3)
                    frame_count = int((refl_meta or {}).get("frames", 0))
                    if tmp_cam_f32 is not None and tmp_cam_f32.is_file():
                        raw_c = np.fromfile(str(tmp_cam_f32), dtype=np.float32)
                        if raw_c.size // 3 == n_actual:
                            cam_m = raw_c[: n_actual * 3].reshape(n_actual, 3)
        finally:
            if not keep_xyz:
                try:
                    if tmp_f32.is_file():
                        tmp_f32.unlink()
                except Exception:
                    pass
            if not keep_cam and tmp_cam_f32 is not None:
                try:
                    if tmp_cam_f32.is_file():
                        tmp_cam_f32.unlink()
                except Exception:
                    pass

    # Standalone Python fallback (also rolling-shutter aware!).
    if xyz_m is None:
        frames = load_session_laser_frames_py(session_dir, prefer_cnn_laser=prefer_cnn_laser, with_rs=True)
        if not frames:
            raise RuntimeError("No posed laser frames found in session")
        frame_count = len(frames)

        use_plane = False
        pl_n = None
        pl_neg_dm = 0.0
        if override_plane_4 is not None and len(override_plane_4) == 4:
            pn = np.array(override_plane_4[:3], dtype=np.float64)
            nlen = float(np.linalg.norm(pn))
            if nlen > 0.5 and abs(override_plane_4[3]) > 1.0:
                pl_n = pn / nlen
                pl_neg_dm = -float(override_plane_4[3]) * 0.001
                use_plane = True

        world_chunks: List[np.ndarray] = []
        cam_chunks: List[np.ndarray] = []
        for _, _, R_wc, p_wc, pts_c, rs in frames:
            pc = pts_c.astype(np.float64)
            if use_plane and pl_n is not None:
                p_tv, dt = _unwarp_rs_points(pc, rs)
                rays = np.ones_like(p_tv)
                rays[:, :2] = p_tv[:, :2] / np.maximum(p_tv[:, 2:3], 1e-6)
                denom = rays @ pl_n
                valid = denom > 0.025
                z_new = np.zeros(len(pc), dtype=np.float64)
                z_new[valid] = pl_neg_dm / denom[valid]
                keep = valid & (z_new >= 0.04) & (z_new <= 2.00)
                if not np.any(keep):
                    continue
                p_tv_new = rays[keep] * z_new[keep, None]
                if rs is not None:
                    dt_k = dt[keep]
                    pc = _rodrigues_rot_batch(dt_k[:, None] * rs["om"][None, :], p_tv_new) + dt_k[:, None] * rs["vel"][None, :]
                else:
                    pc = p_tv_new
            pw = (pc @ R_wc.T + p_wc[None, :]).astype(np.float32)
            world_chunks.append(pw)
            if out_clean_cam_f32 is not None or colorize_fusion_photos:
                cam_chunks.append(np.broadcast_to(p_wc.astype(np.float32), pw.shape).copy())

        if not world_chunks:
            raise RuntimeError("Laser cloud was empty after filtering")
        xyz_m = np.vstack(world_chunks)
        if cam_chunks:
            cam_m = np.vstack(cam_chunks)

        if scan_box_aabb6 and len(scan_box_aabb6) == 6:
            lo = np.array(scan_box_aabb6[:3], dtype=np.float32)
            hi = np.array(scan_box_aabb6[3:6], dtype=np.float32)
            in_box = np.all((xyz_m >= lo[None, :]) & (xyz_m <= hi[None, :]), axis=1)
            if int(np.count_nonzero(in_box)) >= max(200, len(xyz_m) // 5):
                xyz_m = xyz_m[in_box]
                if cam_m is not None:
                    cam_m = cam_m[in_box]

        if out_clean_xyz_f32 is not None:
            np.ascontiguousarray(xyz_m, dtype=np.float32).tofile(str(out_clean_xyz_f32))
        if out_clean_cam_f32 is not None and cam_m is not None:
            np.ascontiguousarray(cam_m, dtype=np.float32).tofile(str(out_clean_cam_f32))

    count = int(xyz_m.shape[0])

    # Height-colored cyan -> emerald -> gold ramp (exact match to LaserOnlyExporter.writeHeightColoredPlyMm).
    z_lo = float(np.percentile(xyz_m[:, 2], 1.0))
    z_hi = float(np.percentile(xyz_m[:, 2], 99.0))
    z_span = max(1e-4, z_hi - z_lo)
    t = np.clip((xyz_m[:, 2] - z_lo) / z_span, 0.0, 1.0)
    rgb = np.empty((count, 3), dtype=np.uint8)
    rgb[:, 0] = np.clip(36.0 + 215.0 * t, 0, 255).astype(np.uint8)
    rgb[:, 1] = np.clip(190.0 + 50.0 * (1.0 - np.abs(2.0 * t - 1.0)), 0, 255).astype(np.uint8)
    rgb[:, 2] = np.clip(240.0 * (1.0 - t) + 30.0, 0, 255).astype(np.uint8)

    colored_from_photos = False
    if colorize_fusion_photos:
        photo_rgb = _colorize_from_photos(xyz_m, session_dir, world_cam_m=cam_m)
        if photo_rgb is not None:
            # Keep height ramp for any unprojected back-face points.
            has_rgb = np.any(photo_rgb > 0, axis=1)
            rgb[has_rgb] = photo_rgb[has_rgb]
            colored_from_photos = True

    xyz_mm = (xyz_m * 1000.0).astype("<f4")
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    packed = np.empty(count, dtype=dtype)
    packed["x"] = xyz_mm[:, 0]
    packed["y"] = xyz_mm[:, 1]
    packed["z"] = xyz_mm[:, 2]
    packed["r"] = rgb[:, 0]
    packed["g"] = rgb[:, 1]
    packed["b"] = rgb[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment EasyScanner PC-CUDA metric point cloud (millimetres)\n"
        f"element vertex {count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    out_ply_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_ply_path.with_suffix(".ply.tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        packed.tofile(f)
    os.replace(tmp, out_ply_path)

    res_dict: Dict[str, Any] = {
        "points": count,
        "frames": frame_count,
        "size_bytes": out_ply_path.stat().st_size,
        "colored_from_photos": colored_from_photos,
        "scan_box_applied": bool(scan_box_aabb6 and len(scan_box_aabb6) == 6),
    }
    if refl_meta is not None:
        res_dict["reflection_clean"] = refl_meta
    return res_dict


# ==============================================================================
# Screened Poisson Surface Mesh Export & Z-Buffered Photo Vertex Colorization
# ==============================================================================
def _colorize_mesh_ply_in_place(mesh_ply_path: Path, session_dir: Path) -> bool:
    """
    Reads a binary little-endian mesh PLY (x, y, z, nx, ny, nz [, red, green, blue] + faces),
    assigns Z-buffered Brown-Conrady photo RGB using exact vertex normals, and rewrites the
    binary PLY atomically preserving all vertices, normals, and face indices verbatim.
    """
    if not mesh_ply_path.is_file():
        return False
    type_sizes = {
        "float": 4, "float32": 4, "double": 8, "float64": 8,
        "int": 4, "int32": 4, "uint": 4, "uint32": 4,
        "short": 2, "int16": 2, "ushort": 2, "uint16": 2,
        "uchar": 1, "uint8": 1, "char": 1, "int8": 1,
    }
    with open(mesh_ply_path, "rb") as f:
        is_binary = False
        n_verts = 0
        n_faces = 0
        cur_elem = ""
        v_props: List[Tuple[str, str, int]] = []
        v_stride = 0
        face_prop_lines: List[str] = []
        comments: List[str] = []
        while True:
            line = f.readline()
            if not line:
                return False
            s = line.decode("ascii", errors="ignore").strip()
            if s == "end_header":
                break
            if s.startswith("format "):
                is_binary = "binary_little_endian" in s
            elif s.startswith("comment "):
                comments.append(s)
            elif s.startswith("element "):
                parts = s.split()
                cur_elem = parts[1] if len(parts) >= 2 else ""
                if cur_elem == "vertex" and len(parts) >= 3:
                    n_verts = int(parts[2])
                elif cur_elem == "face" and len(parts) >= 3:
                    n_faces = int(parts[2])
            elif s.startswith("property "):
                if cur_elem == "vertex":
                    parts = s.split()
                    if len(parts) >= 3 and parts[1] != "list":
                        sz = type_sizes.get(parts[1], 0)
                        if sz > 0:
                            v_props.append((parts[2], parts[1], v_stride))
                            v_stride += sz
                elif cur_elem == "face":
                    face_prop_lines.append(s)

        if not is_binary or n_verts < 10 or v_stride < 12:
            return False
        v_raw = f.read(n_verts * v_stride)
        if len(v_raw) < n_verts * v_stride:
            return False
        f_raw = f.read()

    prop_map = {nm: (tp, off) for nm, tp, off in v_props}
    if not all(k in prop_map for k in ("x", "y", "z")):
        return False

    u8 = np.frombuffer(v_raw, dtype=np.uint8).reshape(n_verts, v_stride)

    def _read_f32(name: str) -> Optional[np.ndarray]:
        if name not in prop_map:
            return None
        tp, off = prop_map[name]
        if tp in ("float", "float32"):
            return u8[:, off:off + 4].copy().view("<f4")[:, 0]
        if tp in ("double", "float64"):
            return u8[:, off:off + 8].copy().view("<f8")[:, 0].astype(np.float32)
        return None

    x = _read_f32("x")
    y = _read_f32("y")
    z = _read_f32("z")
    if x is None or y is None or z is None:
        return False
    xyz_orig = np.stack([x, y, z], axis=1).astype("<f4")

    nx = _read_f32("nx")
    ny = _read_f32("ny")
    nz = _read_f32("nz")
    if nx is not None and ny is not None and nz is not None:
        normals = np.stack([nx, ny, nz], axis=1).astype("<f4")
    else:
        normals = np.zeros((n_verts, 3), dtype="<f4")
        normals[:, 2] = 1.0

    # Keep existing RGB as fallback for unprojected underside vertices.
    base_rgb = np.full((n_verts, 3), 204, dtype=np.uint8)
    for ci, cname in enumerate(("red", "green", "blue")):
        if cname in prop_map and prop_map[cname][0] in ("uchar", "uint8"):
            base_rgb[:, ci] = u8[:, prop_map[cname][1]]

    # Detect millimetres vs metres before projecting into metre-scale camera poses.
    comment_str = " ".join(comments).lower()
    is_mm = ("mm)" in comment_str or "millimet" in comment_str) or (float(np.max(np.ptp(xyz_orig, axis=0))) > 5.0)
    xyz_m = (xyz_orig * np.float32(1e-3)) if is_mm else xyz_orig

    photo_rgb = _colorize_from_photos(xyz_m, session_dir, normals_world=normals)
    if photo_rgb is None:
        return False

    has_rgb = np.any(photo_rgb > 0, axis=1)
    if int(np.count_nonzero(has_rgb)) < max(10, n_verts // 20):
        return False
    final_rgb = base_rgb
    final_rgb[has_rgb] = photo_rgb[has_rgb]

    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ])
    packed = np.empty(n_verts, dtype=dtype)
    packed["x"] = xyz_orig[:, 0]
    packed["y"] = xyz_orig[:, 1]
    packed["z"] = xyz_orig[:, 2]
    packed["nx"] = normals[:, 0]
    packed["ny"] = normals[:, 1]
    packed["nz"] = normals[:, 2]
    packed["r"] = final_rgb[:, 0]
    packed["g"] = final_rgb[:, 1]
    packed["b"] = final_rgb[:, 2]

    face_props = "\n".join(face_prop_lines) if face_prop_lines else "property list uchar int vertex_indices"
    comment_block = "".join(f"{c}\n" for c in comments) or "comment EasyScanner Screened Poisson mesh (photo-colored)\n"
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"{comment_block}"
        f"element vertex {n_verts}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {n_faces}\n"
        f"{face_props}\n"
        "end_header\n"
    ).encode("ascii")

    tmp = mesh_ply_path.with_suffix(".ply.tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        packed.tofile(f)
        f.write(f_raw)
    os.replace(tmp, mesh_ply_path)
    return True


def export_poisson_mesh_ply(
    core: Any,
    world_xyz_f32_path: Path,
    world_cam_f32_path: Path,
    point_count: int,
    out_mesh_ply_path: Path,
    session_dir: Optional[Path] = None,
    colorize_fusion_photos: bool = False,
    voxel_fuse_mm: float = 0.35,
    min_voxel_hits: int = 1,
    poisson_depth: int = 10,
    samples_per_node: float = 1.8,
    point_weight: float = 4.5,
    trim_level: float = 0.55,
    normal_smooth_passes: int = 2,
    num_threads: int = 0,
) -> Optional[Dict[str, Any]]:
    """
    Runs EasyScanner's native Screened Poisson surface mesher (`pc_build_poisson_mesh`) on cleaned
    world-metres laser points + camera centers and writes `out_mesh_ply_path`.
    In Fusion mode, re-colorizes mesh vertices from HD photos with Z-buffered Brown-Conrady projection.
    """
    if (
        core is None
        or not hasattr(core, "lib")
        or not hasattr(core.lib, "pc_build_poisson_mesh")
        or point_count < 100
        or not world_xyz_f32_path.is_file()
        or not world_cam_f32_path.is_file()
    ):
        return None

    out_mesh_ply_path.parent.mkdir(parents=True, exist_ok=True)
    json_buf = ctypes.create_string_buffer(8192)
    rc = core.lib.pc_build_poisson_mesh(
        str(world_xyz_f32_path).encode("utf-8"),
        str(world_cam_f32_path).encode("utf-8"),
        ctypes.c_int(int(point_count)),
        ctypes.c_float(float(voxel_fuse_mm)),
        ctypes.c_int(int(min_voxel_hits)),
        ctypes.c_int(int(poisson_depth)),
        ctypes.c_float(float(samples_per_node)),
        ctypes.c_float(float(point_weight)),
        ctypes.c_float(float(trim_level)),
        ctypes.c_int(int(normal_smooth_passes)),
        ctypes.c_int(int(num_threads)),
        str(out_mesh_ply_path).encode("utf-8"),
        json_buf,
        len(json_buf),
    )

    meta: Dict[str, Any] = {}
    jraw = json_buf.value.decode("utf-8", errors="ignore")
    if jraw:
        try:
            meta = json.loads(jraw)
        except Exception:
            meta = {}

    if rc <= 0 or not out_mesh_ply_path.is_file() or out_mesh_ply_path.stat().st_size < 64:
        return None

    colored = False
    if colorize_fusion_photos and session_dir is not None:
        try:
            colored = _colorize_mesh_ply_in_place(out_mesh_ply_path, session_dir)
        except Exception:
            colored = False

    meta["colored_from_photos"] = colored
    meta["size_bytes"] = out_mesh_ply_path.stat().st_size
    meta.setdefault("triangles", int(rc))
    return meta


# ==============================================================================
# Live Interactive Remeshing: Anti-Knot Cleaning (SOR + Planarity-Gated MLS),
# Volume-Preserving Taubin Smoothing & Mesh Cache
# ==============================================================================
def compute_f32_cloud_span_mm(xyz_f32_path: Path) -> float:
    """Returns the max axis bounding-box span in millimetres for a packed `[N, 3]` float32 metres cloud."""
    if not xyz_f32_path.is_file() or xyz_f32_path.stat().st_size < 24:
        return 0.0
    try:
        arr = np.fromfile(str(xyz_f32_path), dtype=np.float32)
        n = arr.size // 3
        if n < 2:
            return 0.0
        pts = arr[: n * 3].reshape(n, 3)
        step = max(1, n // 200_000)
        sub = pts[::step]
        ok = np.all(np.isfinite(sub), axis=1)
        if not np.any(ok):
            return 0.0
        sub = sub[ok]
        span_m = float(np.max(np.max(sub, axis=0) - np.min(sub, axis=0)))
        return round(span_m * 1000.0, 2)
    except Exception:
        return 0.0


def clean_cloud_anti_knot(
    world_xyz_f32_path: Path,
    world_cam_f32_path: Path,
    point_count: int,
    out_xyz_f32_path: Path,
    out_cam_f32_path: Path,
    voxel_fuse_mm: float = 0.55,
    min_voxel_hits: int = 2,
    sor_k: int = 16,
    sor_sigma: float = 1.5,
    mls_passes: int = 2,
    mls_radius_mm: float = 3.5,
    mls_max_shift_mm: float = 1.2,
    num_threads: int = 8,
) -> Dict[str, Any]:
    """
    Eliminates Poisson coral knots / double-walled noise blisters before normal estimation:
      1. Multi-hit voxel fusion (`min_voxel_hits`, with automatic fallback if a scan is sparse)
         drops single-hit off-wall halo points.
      2. Statistical Outlier Removal (SOR, MAD-based) prunes residual floating halo points.
      3. Planarity-gated Moving Least Squares (MLS) pull-to-middle collapses wall scatter onto
         the local mid-plane while gating by `(l1 - l0) / l2` and clamping shift to `<= 1.2 mm`
         so 90 deg corners, edges, and fine gaps stay sharp.
    """
    t0 = time.time()
    raw_x = np.fromfile(str(world_xyz_f32_path), dtype=np.float32)
    raw_c = np.fromfile(str(world_cam_f32_path), dtype=np.float32)
    n_avail = min(raw_x.size // 3, raw_c.size // 3)
    n_in = min(n_avail, int(point_count)) if point_count > 0 else n_avail
    if n_in < 16:
        raise ValueError(f"Too few points for anti-knot cleaning ({n_in})")

    xyz = raw_x[: n_in * 3].reshape(n_in, 3)
    cam = raw_c[: n_in * 3].reshape(n_in, 3)
    finite = np.all(np.isfinite(xyz), axis=1) & np.all(np.isfinite(cam), axis=1)
    pts = xyz[finite].astype(np.float64, copy=False)
    cams = cam[finite].astype(np.float64, copy=False)
    if len(pts) < 16:
        raise ValueError("Too few finite points for anti-knot cleaning")

    # 1. Multi-hit voxel fusion (averages duplicate hits & rejects sparse off-wall halo voxels).
    eff_hits = max(1, int(min_voxel_hits))
    vox_mm = float(voxel_fuse_mm)
    if vox_mm > 0.01:
        inv_vox = 1000.0 / max(0.10, min(10.0, vox_mm))
        ijk = np.floor(pts * inv_vox).astype(np.int64)
        ijk_min = ijk.min(axis=0)
        ijk_rel = ijk - ijk_min
        sy = int(ijk_rel[:, 1].max()) + 2
        sz = int(ijk_rel[:, 2].max()) + 2
        keys = (ijk_rel[:, 0] * sy + ijk_rel[:, 1]) * sz + ijk_rel[:, 2]
        _, inv_idx, counts = np.unique(keys, return_inverse=True, return_counts=True)

        min_keep_floor = max(400, int(0.03 * len(counts)))
        keep = counts >= eff_hits
        while eff_hits > 1 and int(np.count_nonzero(keep)) < min_keep_floor:
            eff_hits -= 1
            keep = counts >= eff_hits

        sx = np.bincount(inv_idx, weights=pts[:, 0])
        sy_w = np.bincount(inv_idx, weights=pts[:, 1])
        sz_w = np.bincount(inv_idx, weights=pts[:, 2])
        cx = np.bincount(inv_idx, weights=cams[:, 0])
        cy = np.bincount(inv_idx, weights=cams[:, 1])
        cz = np.bincount(inv_idx, weights=cams[:, 2])
        ck = counts[keep].astype(np.float64)
        pts = np.column_stack([sx[keep] / ck, sy_w[keep] / ck, sz_w[keep] / ck])
        cams = np.column_stack([cx[keep] / ck, cy[keep] / ck, cz[keep] / ck])
    else:
        pts = pts.copy()
        cams = cams.copy()

    after_vox = len(pts)
    sor_dropped = 0

    try:
        from scipy.spatial import cKDTree  # type: ignore
        has_kdtree = True
    except Exception:
        has_kdtree = False

    workers = max(1, min(8, int(num_threads) if num_threads > 0 else (os.cpu_count() or 4)))

    # 2. Robust MAD-based Statistical Outlier Removal (SOR).
    k_sor = int(sor_k)
    sig_sor = float(sor_sigma)
    if has_kdtree and k_sor > 0 and sig_sor > 0.0 and len(pts) > k_sor + 24:
        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=k_sor + 1, workers=workers)
        md = dists[:, 1:].mean(axis=1)
        med = float(np.median(md))
        mad = 1.4826 * float(np.median(np.abs(md - med))) + 1e-9
        thresh = med + sig_sor * mad
        keep_sor = md <= thresh
        if int(np.count_nonzero(keep_sor)) >= max(200, len(pts) // 2):
            sor_dropped = int(len(pts) - np.count_nonzero(keep_sor))
            pts = pts[keep_sor]
            cams = cams[keep_sor]

    # 3. Planarity-gated MLS pull-to-middle (chunked so large full-scene clouds stay low-RAM).
    passes = max(0, min(4, int(mls_passes)))
    r_m = max(0.001, min(0.015, float(mls_radius_mm) * 0.001))
    max_shift_m = max(0.0002, min(0.004, float(mls_max_shift_mm) * 0.001))
    if has_kdtree and passes > 0 and len(pts) > 64:
        k_mls = min(48, len(pts))
        sig2 = (0.5 * r_m) ** 2
        chunk_sz = 40_000
        for _ in range(passes):
            tree = cKDTree(pts)
            pts_next = pts.copy()
            for start in range(0, len(pts), chunk_sz):
                end = min(len(pts), start + chunk_sz)
                q_pts = pts[start:end]
                dists, idx_nb = tree.query(q_pts, k=k_mls, distance_upper_bound=r_m, workers=workers)
                valid = idx_nb < len(pts)
                safe_idx = np.where(valid, idx_nb, 0)
                nb_pts = pts[safe_idx]
                w = np.where(valid, np.exp(-0.5 * (dists * dists) / sig2), 0.0)
                wsum = w.sum(axis=1, keepdims=True)
                ok = wsum[:, 0] > 1e-6
                if not np.any(ok):
                    continue
                mu = (nb_pts * w[:, :, None]).sum(axis=1) / np.maximum(wsum, 1e-12)
                diff = nb_pts - mu[:, None, :]
                cov = np.einsum("nk,nki,nkj->nij", w, diff, diff) / np.maximum(wsum[:, :, None], 1e-12)
                evals, evecs = np.linalg.eigh(cov)
                nrm = evecs[:, :, 0]
                planarity = (evals[:, 1] - evals[:, 0]) / np.maximum(evals[:, 2], 1e-12)
                alpha = np.clip((planarity - 0.15) / 0.35, 0.0, 1.0) * 0.85
                dn = np.sum((q_pts - mu) * nrm, axis=1)
                shift = np.clip(dn, -max_shift_m, max_shift_m) * alpha
                pts_next[start:end][ok] = q_pts[ok] - shift[ok, None] * nrm[ok]
            pts = pts_next

    out_xyz_f32_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_x = out_xyz_f32_path.with_suffix(".f32.tmp")
    tmp_c = out_cam_f32_path.with_suffix(".f32.tmp")
    np.ascontiguousarray(pts, dtype=np.float32).tofile(str(tmp_x))
    np.ascontiguousarray(cams, dtype=np.float32).tofile(str(tmp_c))
    os.replace(tmp_x, out_xyz_f32_path)
    os.replace(tmp_c, out_cam_f32_path)

    return {
        "input_points": int(n_in),
        "after_voxel_points": int(after_vox),
        "output_points": int(len(pts)),
        "effective_min_hits": int(eff_hits),
        "sor_dropped": int(sor_dropped),
        "mls_passes": int(passes if has_kdtree else 0),
        "clean_ms": round((time.time() - t0) * 1000.0, 1),
    }


def taubin_smooth_mesh_ply(
    in_ply_path: Path,
    out_ply_path: Path,
    iterations: int = 3,
    lam: float = 0.50,
    mu: float = -0.53,
) -> Dict[str, Any]:
    """
    Applies fast vectorized volume-preserving Taubin (lambda/mu) mesh smoothing + smooth
    area-weighted vertex normal recomputation on a binary little-endian mesh PLY (x, y, z,
    nx, ny, nz [, red, green, blue] + triangle faces) without shrinking object dimensions.
    """
    t0 = time.time()
    iters = max(0, min(20, int(iterations)))
    if iters <= 0 or not in_ply_path.is_file():
        if in_ply_path != out_ply_path and in_ply_path.is_file():
            shutil.copy2(in_ply_path, out_ply_path)
        return {"taubin_iters": 0, "taubin_ms": 0.0}

    type_sizes = {
        "float": 4, "float32": 4, "double": 8, "float64": 8,
        "int": 4, "int32": 4, "uint": 4, "uint32": 4,
        "short": 2, "int16": 2, "ushort": 2, "uint16": 2,
        "uchar": 1, "uint8": 1, "char": 1, "int8": 1,
    }
    with open(in_ply_path, "rb") as f:
        is_binary = False
        n_verts = 0
        n_faces = 0
        cur_elem = ""
        v_props: List[Tuple[str, str, int]] = []
        v_stride = 0
        face_prop_lines: List[str] = []
        comments: List[str] = []
        while True:
            line = f.readline()
            if not line:
                return {"taubin_iters": 0, "taubin_ms": 0.0, "error": "eof_header"}
            s = line.decode("ascii", errors="ignore").strip()
            if s == "end_header":
                break
            if s.startswith("format "):
                is_binary = "binary_little_endian" in s
            elif s.startswith("comment "):
                comments.append(s)
            elif s.startswith("element "):
                parts = s.split()
                cur_elem = parts[1] if len(parts) >= 2 else ""
                if cur_elem == "vertex" and len(parts) >= 3:
                    n_verts = int(parts[2])
                elif cur_elem == "face" and len(parts) >= 3:
                    n_faces = int(parts[2])
            elif s.startswith("property "):
                if cur_elem == "vertex":
                    parts = s.split()
                    if len(parts) >= 3 and parts[1] != "list":
                        sz = type_sizes.get(parts[1], 0)
                        if sz > 0:
                            v_props.append((parts[2], parts[1], v_stride))
                            v_stride += sz
                elif cur_elem == "face":
                    face_prop_lines.append(s)

        if not is_binary or n_verts < 4 or n_faces < 1 or v_stride < 12:
            if in_ply_path != out_ply_path:
                shutil.copy2(in_ply_path, out_ply_path)
            return {"taubin_iters": 0, "taubin_ms": 0.0}
        v_raw = f.read(n_verts * v_stride)
        f_raw = f.read()

    # Fast path for standard triangle face payload (1 byte count=3 + 3x int32 = 13 bytes/face).
    if len(v_raw) < n_verts * v_stride or len(f_raw) < n_faces * 13:
        if in_ply_path != out_ply_path:
            shutil.copy2(in_ply_path, out_ply_path)
        return {"taubin_iters": 0, "taubin_ms": 0.0}

    face_dt = np.dtype([("cnt", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    faces_arr = np.frombuffer(f_raw[: n_faces * 13], dtype=face_dt)
    if not np.all(faces_arr["cnt"] == 3):
        if in_ply_path != out_ply_path:
            shutil.copy2(in_ply_path, out_ply_path)
        return {"taubin_iters": 0, "taubin_ms": 0.0}

    i0 = faces_arr["i0"]
    i1 = faces_arr["i1"]
    i2 = faces_arr["i2"]
    valid_f = (i0 >= 0) & (i0 < n_verts) & (i1 >= 0) & (i1 < n_verts) & (i2 >= 0) & (i2 < n_verts)
    i0, i1, i2 = i0[valid_f], i1[valid_f], i2[valid_f]

    prop_map = {nm: (tp, off) for nm, tp, off in v_props}
    u8 = np.frombuffer(v_raw, dtype=np.uint8).reshape(n_verts, v_stride)

    def _get_f32(name: str) -> Optional[np.ndarray]:
        if name not in prop_map:
            return None
        tp, off = prop_map[name]
        if tp in ("float", "float32"):
            return u8[:, off : off + 4].copy().view("<f4")[:, 0]
        return None

    x = _get_f32("x")
    y = _get_f32("y")
    z = _get_f32("z")
    if x is None or y is None or z is None:
        if in_ply_path != out_ply_path:
            shutil.copy2(in_ply_path, out_ply_path)
        return {"taubin_iters": 0, "taubin_ms": 0.0}

    pts = np.stack([x, y, z], axis=1).astype(np.float32)

    # Deduplicated undirected edge list (src, dst) for uniform umbrella Laplacian without double-counting.
    e_a = np.concatenate([i0, i1, i2])
    e_b = np.concatenate([i1, i2, i0])
    lo_e = np.minimum(e_a, e_b).astype(np.int64)
    hi_e = np.maximum(e_a, e_b).astype(np.int64)
    ekey = (lo_e << 32) | hi_e
    _, u_idx = np.unique(ekey, return_index=True)
    u_a = lo_e[u_idx].astype(np.int32)
    u_b = hi_e[u_idx].astype(np.int32)

    deg = np.zeros(n_verts, dtype=np.float32)
    np.add.at(deg, u_a, 1.0)
    np.add.at(deg, u_b, 1.0)
    has_nb = deg > 0.0
    inv_deg = np.zeros(n_verts, dtype=np.float32)
    inv_deg[has_nb] = 1.0 / deg[has_nb]

    def _laplacian_step(arr: np.ndarray, factor: float):
        acc = np.zeros_like(arr)
        np.add.at(acc, u_a, arr[u_b])
        np.add.at(acc, u_b, arr[u_a])
        mean_nb = acc * inv_deg[:, None]
        arr[has_nb] += float(factor) * (mean_nb[has_nb] - arr[has_nb])

    for _ in range(iters):
        _laplacian_step(pts, lam)
        _laplacian_step(pts, mu)

    # Recompute smooth area-weighted vertex normals so shading immediately reflects smoothed geometry.
    v0 = pts[i0]
    fn = np.cross(pts[i1] - v0, pts[i2] - v0)
    vnorm = np.zeros((n_verts, 3), dtype=np.float32)
    np.add.at(vnorm, i0, fn)
    np.add.at(vnorm, i1, fn)
    np.add.at(vnorm, i2, fn)
    nlen = np.linalg.norm(vnorm, axis=1, keepdims=True)
    ok_n = (nlen[:, 0] > 1e-12)
    vnorm[ok_n] /= nlen[ok_n]
    vnorm[~ok_n] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    has_rgb = all(c in prop_map and prop_map[c][0] in ("uchar", "uint8") for c in ("red", "green", "blue"))
    if has_rgb:
        rgb = np.stack([u8[:, prop_map[c][1]] for c in ("red", "green", "blue")], axis=1)
        out_dt = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ])
        packed = np.empty(n_verts, dtype=out_dt)
        packed["r"] = rgb[:, 0]
        packed["g"] = rgb[:, 1]
        packed["b"] = rgb[:, 2]
        rgb_hdr = "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    else:
        out_dt = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ])
        packed = np.empty(n_verts, dtype=out_dt)
        rgb_hdr = ""

    packed["x"] = pts[:, 0]
    packed["y"] = pts[:, 1]
    packed["z"] = pts[:, 2]
    packed["nx"] = vnorm[:, 0]
    packed["ny"] = vnorm[:, 1]
    packed["nz"] = vnorm[:, 2]

    face_props = "\n".join(face_prop_lines) if face_prop_lines else "property list uchar int vertex_indices"
    comment_block = "".join(f"{c}\n" for c in comments) or "comment EasyScanner Screened Poisson mesh (Taubin smoothed)\n"
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"{comment_block}"
        f"element vertex {n_verts}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        f"{rgb_hdr}"
        f"element face {n_faces}\n"
        f"{face_props}\n"
        "end_header\n"
    ).encode("ascii")

    out_ply_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_ply_path.with_suffix(".ply.tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        packed.tofile(f)
        f.write(f_raw)
    os.replace(tmp, out_ply_path)
    return {
        "taubin_iters": iters,
        "taubin_ms": round((time.time() - t0) * 1000.0, 1),
        "vertices": n_verts,
        "triangles": n_faces,
        "size_bytes": out_ply_path.stat().st_size,
    }
