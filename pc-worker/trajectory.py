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
    with_q8: bool = False,
) -> List[Tuple]:
    """
    Loads posed laser frames from frames.csv + laser_cnn/ (or laser/).
    Returns list of (frame_id, ts_sec, R_wc [3,3], p_wc [3], pts_cam_m [N,3] f32[, rs_dict][, q8 u8]).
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
            q8_arr = None
            if with_q8:
                qpath = fpath.with_suffix(".q8")
                if qpath.is_file() and qpath.stat().st_size >= n:
                    try:
                        q8_arr = np.fromfile(str(qpath), dtype=np.uint8)[:n][ok]
                    except Exception:
                        q8_arr = None
                if q8_arr is None:
                    q8_arr = np.full(int(np.count_nonzero(ok)), 128, dtype=np.uint8)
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
                if with_q8:
                    frames.append((fid, ts_ns * 1e-9, R_wc, p_wc, pts, rs_info, q8_arr))
                else:
                    frames.append((fid, ts_ns * 1e-9, R_wc, p_wc, pts, rs_info))
            else:
                if with_q8:
                    frames.append((fid, ts_ns * 1e-9, R_wc, p_wc, pts, q8_arr))
                else:
                    frames.append((fid, ts_ns * 1e-9, R_wc, p_wc, pts))
    return frames


def refine_laser_plane_post_ba(
    session_dir: Path,
    prefer_cnn_laser: bool = True,
    scan_box_aabb6: Optional[Sequence[float]] = None,
) -> Optional[Dict]:
    """
    Session-only rigid laser plane refinement anchored to BA 3D landmarks (`ba_object_points.ply`),
    with exact rolling-shutter compensation matching C++ `LaserPostBaRefiner`.
    First attempts the Zero-EIV 1-DoF BA-desk baseline refiner (locks calibrated normal `n0` and
    solves the exact ray-plane baseline offset on the dominant horizontal BA support plane so
    noisy 3D BA errors cannot induce EIV tilt or height drift). Falls back cleanly to the 3-DoF
    Cauchy-IRLS plane solver when no horizontal support plane is present or the laser mount moved
    by more than 3 mm. Never modifies phone calibration files.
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

    # 1b. Zero-EIV 1-DoF BA-Desk Baseline Refiner (`C4`):
    #     Auto-detects the dominant horizontal opaque support plane from BA landmarks (lowest 40% Z
    #     within the expanded scan box), intersects RS-unwarped camera rays onto that noise-free
    #     world plane, and estimates only the 1-DoF baseline shift along the calibrated normal `n0`.
    try:
        from scipy.spatial import cKDTree  # type: ignore

        if len(ba_pts) >= 120:
            bp = ba_pts
            if scan_box_aabb6 is not None and len(scan_box_aabb6) == 6:
                m_sb = (
                    (bp[:, 0] >= float(scan_box_aabb6[0]) - 0.15)
                    & (bp[:, 0] <= float(scan_box_aabb6[3]) + 0.15)
                    & (bp[:, 1] >= float(scan_box_aabb6[1]) - 0.15)
                    & (bp[:, 1] <= float(scan_box_aabb6[4]) + 0.15)
                    & (bp[:, 2] >= float(scan_box_aabb6[2]) - 0.06)
                    & (bp[:, 2] <= float(scan_box_aabb6[5]) + 0.06)
                )
                if int(np.count_nonzero(m_sb)) >= 120:
                    bp = bp[m_sb]

            z_cut = float(np.percentile(bp[:, 2], 40.0)) + 0.015
            low_bp = bp[bp[:, 2] <= z_cut]
            if len(low_bp) >= 80:
                rng = np.random.default_rng(42)
                best_cnt = 0
                best_pl = None
                sub_low = low_bp[:: max(1, len(low_bp) // 6000)]
                for _ in range(250):
                    p0, p1, p2 = sub_low[rng.choice(len(sub_low), 3, replace=False)]
                    n_c = np.cross(p1 - p0, p2 - p0)
                    ln = float(np.linalg.norm(n_c))
                    if ln < 1e-9:
                        continue
                    n_c /= ln
                    if n_c[2] < 0.0:
                        n_c = -n_c
                    if n_c[2] < 0.90:
                        continue
                    d_c = -float(np.dot(n_c, p0))
                    cnt = int(np.count_nonzero(np.abs(sub_low @ n_c + d_c) < 0.0030))
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_pl = (n_c, d_c)

                if best_pl is not None and best_cnt >= 60:
                    n_t, d_t = best_pl
                    pin = bp[np.abs(bp @ n_t + d_t) < 0.0035]
                    if len(pin) >= 60:
                        cin = pin.mean(axis=0)
                        _, _, vh = np.linalg.svd(pin - cin, full_matrices=False)
                        sup_n = vh[-1]
                        if sup_n[2] < 0.0:
                            sup_n = -sup_n
                        sup_d = -float(np.dot(sup_n, cin))
                        sup_tree = cKDTree(pin)

                        pf_vals: List[float] = []
                        n_pts_1dof = 0
                        for _, _, R_wc, p_wc, pts_c, rs in frames[::f_step]:
                            if len(pts_c) < 12:
                                continue
                            ptv, _ = _unwarp_rs_points(
                                pts_c[:: max(1, len(pts_c) // 160)].astype(np.float64), rs
                            )
                            ok = (
                                np.all(np.isfinite(ptv), axis=1)
                                & (ptv[:, 2] > 0.12)
                                & (ptv[:, 2] < 0.50)
                            )
                            if not np.any(ok):
                                continue
                            ptv = ptv[ok]
                            pw = ptv @ R_wc.T + p_wc[None, :]
                            nh = np.abs(pw @ sup_n + sup_d) < 0.008
                            if not np.any(nh):
                                continue
                            ptv = ptv[nh]
                            pw = pw[nh]
                            dists, _ = sup_tree.query(pw, k=1, distance_upper_bound=0.012)
                            nb = np.isfinite(dists) & (dists < 0.012)
                            if int(np.count_nonzero(nb)) < 4:
                                continue
                            ptv = ptv[nb]
                            dirs_w = (ptv / ptv[:, 2:3]) @ R_wc.T
                            denom = dirs_w @ sup_n
                            okr = np.abs(denom) > 0.18
                            if not np.any(okr):
                                continue
                            z_ba = -(float(np.dot(p_wc, sup_n)) + sup_d) / denom[okr]
                            okz = (z_ba > 0.12) & (z_ba < 0.52)
                            if not np.any(okz):
                                continue
                            ptv_ok = ptv[okr][okz]
                            p_ba = (ptv_ok / ptv_ok[:, 2:3]) * z_ba[okz, None]
                            r0 = (p_ba @ n0 + d0) * 1000.0
                            r0 = r0[np.abs(r0) < 4.0]
                            if len(r0) >= 3:
                                pf_vals.append(float(np.median(r0)))
                                n_pts_1dof += int(len(r0))

                        if len(pf_vals) >= 12 and n_pts_1dof >= 60:
                            pf_arr = np.asarray(pf_vals, dtype=np.float64)
                            pf_med = float(np.median(pf_arr))
                            pf_se = (
                                1.4826
                                * float(np.median(np.abs(pf_arr - pf_med)))
                                / math.sqrt(len(pf_arr))
                            )
                            if pf_se <= 0.35 and abs(pf_med) <= 3.0:
                                sig_thresh = max(0.03, 2.0 * pf_se)
                                if abs(pf_med) >= sig_thresh:
                                    d_new_mm = d0 * 1000.0 - pf_med
                                    d_delta_mm = abs(d_new_mm) - abs(d0 * 1000.0)
                                    return {
                                        "accepted": True,
                                        "method": "1dof_zero_eiv_desk",
                                        "plane4": [
                                            float(n0[0]),
                                            float(n0[1]),
                                            float(n0[2]),
                                            float(d_new_mm),
                                        ],
                                        "init_err_mm": round(abs(pf_med), 3),
                                        "final_err_mm": round(pf_se, 3),
                                        "tilt_deg": 0.0,
                                        "baseline_delta_mm": round(d_delta_mm, 3),
                                        "pf_med_mm": round(pf_med, 4),
                                        "pf_se_mm": round(pf_se, 4),
                                        "n_frames": int(len(pf_arr)),
                                        "anchors": int(n_pts_1dof),
                                        "summary": (
                                            f"Session 1-DoF BA-desk baseline refined: dB={d_delta_mm:+.2f} mm "
                                            f"(res={pf_med:+.2f}+/-{pf_se:.2f} mm, {n_pts_1dof} pts/{len(pf_arr)} frames)"
                                        ),
                                    }
                                return {
                                    "accepted": True,
                                    "method": "1dof_zero_eiv_desk_verified",
                                    "plane4": [
                                        float(n0[0]),
                                        float(n0[1]),
                                        float(n0[2]),
                                        float(d0 * 1000.0),
                                    ],
                                    "init_err_mm": round(abs(pf_med), 3),
                                    "final_err_mm": round(abs(pf_med), 3),
                                    "tilt_deg": 0.0,
                                    "baseline_delta_mm": 0.0,
                                    "pf_med_mm": round(pf_med, 4),
                                    "pf_se_mm": round(pf_se, 4),
                                    "n_frames": int(len(pf_arr)),
                                    "anchors": int(n_pts_1dof),
                                    "summary": (
                                        f"Session 1-DoF BA-desk baseline verified: dB=0.00 mm "
                                        f"(res={pf_med:+.2f}+/-{pf_se:.2f} mm, {n_pts_1dof} pts/{len(pf_arr)} frames)"
                                    ),
                                }
    except Exception:
        pass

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
    # strictly OUTSIDE the object's high-elevation shadow (removes any VIO->BA residual Z shift,
    # even 15-40 mm global Z shifts from 6-DoF BA!).
    h_prior = pts @ n_prior + d_prior
    n_tbl = n_prior
    d_tbl = d_prior
    reanchored = False

    # First estimate any global Z offset of the post-BA desk relative to the pre-scan table plane
    # from the lowest-elevation floor band (p08..p20) so a 15-30 mm Global BA shift doesn't make
    # `hi_mask` accidentally shadow the entire desk!
    z_floor_shift = 0.0
    if len(h_prior) >= 200:
        h_p12 = float(np.percentile(h_prior, 12.0))
        if abs(h_p12) <= 0.060:
            floor_band = h_prior[np.abs(h_prior - h_p12) <= 0.008]
            if len(floor_band) >= 100:
                z_floor_shift = float(np.median(floor_band))
    h_est = h_prior - z_floor_shift

    hi_mask = h_est >= 0.010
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
    tbl_cand = not_shadow & (np.abs(h_est) <= 0.012)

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
    # Note: `pre_cells` already store local surface bow relative to the plane (`hv` in metres),
    # and `n_tbl, d_tbl` already absorbed any global VIO->BA plane shift, so preserve `hv` directly!
    cell_map: Dict[int, float] = {}
    if pre_cells:
        for (gx, gy), hv in pre_cells.items():
            ck = (int(gx) << 32) ^ (int(gy) & 0xFFFFFFFF)
            cell_map[ck] = float(np.clip(hv, -0.008, 0.008))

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
            min_comp_pts = min(6000, max(150, int(0.03 * total_kept_init)))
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


def _apply_lens_dist4_rays(
    xn: np.ndarray,
    yn: np.ndarray,
    lens_dist4: Optional[Sequence[float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Applies residual Brown-Conrady (dk1, dk2, dp1, dp2) correction to normalized camera rays."""
    if lens_dist4 is None or len(lens_dist4) != 4:
        return xn, yn
    dk1, dk2, dp1, dp2 = [float(v) for v in lens_dist4]
    if max(abs(dk1), abs(dk2), abs(dp1), abs(dp2)) < 1e-8:
        return xn, yn
    r2 = xn * xn + yn * yn
    rad = 1.0 + r2 * (dk1 + r2 * dk2)
    xy2 = 2.0 * xn * yn
    xd = xn * rad + dp1 * xy2 + dp2 * (r2 + 2.0 * xn * xn)
    yd = yn * rad + dp1 * (r2 + 2.0 * yn * yn) + dp2 * xy2
    return xd, yd


def _build_lens_dist_overlay_dir(
    session_dir: Path,
    lens_dist4: Sequence[float],
    override_plane_4: Optional[Sequence[float]],
    prefer_cnn_laser: bool = True,
) -> Optional[Path]:
    """
    Creates a temporary session overlay directory whose `laser/f*.f32` files contain
    Brown-Conrady corrected, RS-exact camera-frame mm points so C++ `pc_export_clean_laser_cloud_v2`
    preserves 100% of dual-ray reflection cleaning & scan-box ROI without mutating raw input.
    """
    import tempfile

    frames = load_session_laser_frames_py(session_dir, prefer_cnn_laser=prefer_cnn_laser, with_rs=True)
    if not frames:
        return None

    use_plane = False
    pl_n = None
    pl_neg_dm = 0.0
    if override_plane_4 is not None and len(override_plane_4) == 4:
        pn = np.array(override_plane_4[:3], dtype=np.float64)
        nlen = float(np.linalg.norm(pn))
        if nlen > 0.5 and abs(float(override_plane_4[3])) > 1.0:
            pl_n = pn / nlen
            pl_neg_dm = -float(override_plane_4[3]) * 0.001
            use_plane = True

    ov_dir = Path(tempfile.mkdtemp(prefix="_lens_dist_ov_", dir=str(session_dir.parent)))
    try:
        las_dir = ov_dir / "laser"
        las_dir.mkdir(parents=True, exist_ok=True)
        for name in ("frames.csv", "laser_img", "auto_laser_plane.json", "laser_plane.json", "live_intrinsics.json"):
            src = session_dir / name
            if src.exists():
                os.symlink(str(src), str(ov_dir / name))

        written = 0
        for fid, _, _, _, pts_c, rs in frames:
            pc = pts_c.astype(np.float64)
            p_tv, dt = _unwarp_rs_points(pc, rs)
            z_old = p_tv[:, 2]
            ok_z = np.all(np.isfinite(p_tv), axis=1) & (z_old > 0.04)
            if not np.any(ok_z):
                continue
            xn = p_tv[ok_z, 0] / z_old[ok_z]
            yn = p_tv[ok_z, 1] / z_old[ok_z]
            xd, yd = _apply_lens_dist4_rays(xn, yn, lens_dist4)
            rays = np.column_stack([xd, yd, np.ones_like(xd)])
            if use_plane and pl_n is not None:
                denom = rays @ pl_n
                valid = denom > 0.025
                if not np.any(valid):
                    continue
                z_new = pl_neg_dm / denom[valid]
                keep = (z_new >= 0.04) & (z_new <= 2.00)
                if not np.any(keep):
                    continue
                p_tv_new = rays[valid][keep] * z_new[keep, None]
                dt_k = dt[ok_z][valid][keep] if rs is not None else None
            else:
                p_tv_new = rays * z_old[ok_z, None]
                dt_k = dt[ok_z] if rs is not None else None

            if rs is not None and dt_k is not None:
                p_cam_new = (
                    _rodrigues_rot_batch(dt_k[:, None] * rs["om"][None, :], p_tv_new)
                    + dt_k[:, None] * rs["vel"][None, :]
                )
            else:
                p_cam_new = p_tv_new
            out_mm = np.ascontiguousarray(p_cam_new * 1000.0, dtype=np.float32)
            out_mm.tofile(str(las_dir / f"f{int(fid):05d}.f32"))
            written += 1
        if written == 0:
            shutil.rmtree(ov_dir, ignore_errors=True)
            return None
        return ov_dir
    except Exception:
        shutil.rmtree(ov_dir, ignore_errors=True)
        return None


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
    lens_dist4: Optional[Sequence[float]] = None,
) -> Dict:
    """
    Accumulates all posed laser frames (with exact C++ rolling-shutter plane reprojection,
    optional `scan_box.json` AABB scoping, optional Brown-Conrady `lens_dist4` ray correction,
    and multi-view dual-ray reflection/outlier cleaning when `core` is provided) into a metric
    binary little-endian PLY (millimetres, float xyz + uchar rgb) compatible with EasyScanner
    CloudView, TrioSlicer, CloudCompare, Blender, and MeshLab.

    When `out_clean_xyz_f32` / `out_clean_cam_f32` are supplied, retains those cleaned world-metres
    float32 point & camera-center files for downstream Screened Poisson / MicroDisp meshing.
    """
    xyz_m: Optional[np.ndarray] = None
    cam_m: Optional[np.ndarray] = None
    frame_count = 0
    refl_meta: Optional[Dict] = None

    has_lens_dist = (
        lens_dist4 is not None
        and len(lens_dist4) == 4
        and max(abs(float(v)) for v in lens_dist4) > 1e-8
    )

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
        ov_dir: Optional[Path] = None
        cpp_session_dir = session_dir
        cpp_prefer_cnn = prefer_cnn_laser
        if has_lens_dist and lens_dist4 is not None:
            ov_dir = _build_lens_dist_overlay_dir(
                session_dir=session_dir,
                lens_dist4=lens_dist4,
                override_plane_4=override_plane_4,
                prefer_cnn_laser=prefer_cnn_laser,
            )
            if ov_dir is not None:
                cpp_session_dir = ov_dir
                cpp_prefer_cnn = False
        try:
            if has_v2:
                n_kept = core.lib.pc_export_clean_laser_cloud_v2(
                    str(cpp_session_dir).encode("utf-8"),
                    ctypes.c_int(1 if cpp_prefer_cnn else 0),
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
                    str(cpp_session_dir).encode("utf-8"),
                    ctypes.c_int(1 if cpp_prefer_cnn else 0),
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
            if ov_dir is not None:
                shutil.rmtree(ov_dir, ignore_errors=True)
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

    # Standalone Python fallback (also rolling-shutter + lens_dist4 aware!).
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
            if (use_plane and pl_n is not None) or has_lens_dist:
                p_tv, dt = _unwarp_rs_points(pc, rs)
                z_old = np.maximum(p_tv[:, 2], 1e-6)
                xn = p_tv[:, 0] / z_old
                yn = p_tv[:, 1] / z_old
                if has_lens_dist:
                    xn, yn = _apply_lens_dist4_rays(xn, yn, lens_dist4)
                rays = np.column_stack([xn, yn, np.ones_like(xn)])
                if use_plane and pl_n is not None:
                    denom = rays @ pl_n
                    valid = denom > 0.025
                    z_new = np.zeros(len(pc), dtype=np.float64)
                    z_new[valid] = pl_neg_dm / denom[valid]
                    keep = valid & (z_new >= 0.04) & (z_new <= 2.00)
                    if not np.any(keep):
                        continue
                    p_tv_new = rays[keep] * z_new[keep, None]
                    dt_k = dt[keep]
                else:
                    p_tv_new = rays * z_old[:, None]
                    dt_k = dt
                if rs is not None:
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


def map_q8_to_cloud_u8(
    xyz_f32_path: Path,
    session_dir: Path,
    out_q8_path: Path,
    max_match_mm: float = 3.0,
    num_threads: int = 8,
) -> bool:
    """
    Maps exact per-point laser stripe quality (`0..255` from `laser/fNNNNN.q8` sidecars) onto a
    cleaned packed `[N, 3]` float32 metres cloud using posed `frames.csv` trajectories.
    Returns True if `out_q8_path` was written with 1 byte per point, False if `.q8` sidecars are absent.
    """
    if not xyz_f32_path.is_file() or not (session_dir / "frames.csv").is_file():
        return False
    las_dir = session_dir / "laser"
    if not las_dir.is_dir():
        return False
    q8_files = list(las_dir.glob("f*.q8"))
    if not q8_files:
        return False
    try:
        from scipy.spatial import cKDTree  # type: ignore
    except Exception:
        return False

    raw_x = np.fromfile(str(xyz_f32_path), dtype=np.float32)
    n_pts = raw_x.size // 3
    if n_pts < 16:
        return False
    pts = raw_x[: n_pts * 3].reshape(n_pts, 3)
    finite = np.all(np.isfinite(pts), axis=1)
    if not np.any(finite):
        return False
    lo = pts[finite].min(axis=0) - 0.020
    hi = pts[finite].max(axis=0) + 0.020

    raw_p_list: List[np.ndarray] = []
    raw_q_list: List[np.ndarray] = []
    try:
        with open(session_dir / "frames.csv", "r", encoding="utf-8", errors="ignore") as f:
            rd = csv.reader(f)
            hdr = next(rd, None)
            if not hdr or "frame" not in hdr or "vio_pose16" not in hdr:
                return False
            i_fr = hdr.index("frame")
            i_vio = hdr.index("vio_pose16")
            for row in rd:
                if not row or len(row) <= max(i_fr, i_vio):
                    continue
                vstr = row[i_vio].strip()
                if len(vstr) < 20:
                    continue
                try:
                    fr = int(row[i_fr])
                except ValueError:
                    continue
                lf = las_dir / f"f{fr:05d}.f32"
                qf = las_dir / f"f{fr:05d}.q8"
                if not (lf.is_file() and qf.is_file()):
                    continue
                pc_raw = np.fromfile(str(lf), dtype=np.float32)
                n_pc = pc_raw.size // 3
                q8 = np.fromfile(str(qf), dtype=np.uint8)
                if n_pc <= 0 or q8.size != n_pc:
                    continue
                pc = pc_raw[: n_pc * 3].reshape(n_pc, 3).astype(np.float64) * 1e-3
                m16 = np.fromstring(vstr, sep=" ", dtype=np.float64)
                if m16.size != 16 or not np.all(np.isfinite(m16)):
                    continue
                M = m16.reshape(4, 4)
                R, t = M[:3, :3], M[:3, 3]
                pw = (pc - t[None, :]) @ R
                in_b = np.all((pw >= lo[None, :]) & (pw <= hi[None, :]), axis=1)
                if np.any(in_b):
                    raw_p_list.append(pw[in_b].astype(np.float32))
                    raw_q_list.append(q8[in_b])
    except Exception:
        return False

    if not raw_p_list:
        return False
    rp = np.vstack(raw_p_list)
    rq = np.concatenate(raw_q_list)
    # Subsample raw sweep index mildly if gigantic (> 4M pts) so KDTree stays fast & low-RAM
    if len(rp) > 4_000_000:
        stride = max(2, len(rp) // 4_000_000)
        rp = rp[::stride]
        rq = rq[::stride]
    workers = max(1, min(12, int(num_threads) if num_threads > 0 else (os.cpu_count() or 4)))
    tree = cKDTree(rp)
    d, idx = tree.query(pts, k=1, workers=workers)
    max_d_m = max(0.0005, float(max_match_mm) * 1e-3)
    out_q8 = np.where(d <= max_d_m, rq[np.minimum(idx, len(rq) - 1)], 128).astype(np.uint8)
    out_q8_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_q = out_q8_path.with_suffix(".u8.tmp")
    out_q8.tofile(str(tmp_q))
    os.replace(tmp_q, out_q8_path)
    return True


def map_frame_quality_to_cloud_f32(
    world_cam_f32_path: Path,
    session_dir: Path,
    out_wf_f32_path: Path,
    max_match_mm: float = 5.0,
    num_threads: int = 8,
) -> bool:
    """
    Maps exact per-frame object-quality weights (`w_frame` in `[0.03, 1.0]` written by
    `micro_lock_frames_6dof_post_p2pl` to `frame_quality_cam.npz`) onto a packed `[N, 3]`
    float32 camera-center array (`world_cam_f32_path`). Writes packed float32 `[N]` to
    `out_wf_f32_path` atomically. Returns True on success, False if quality weights are absent.
    """
    npz_path = session_dir / "frame_quality_cam.npz"
    if not world_cam_f32_path.is_file() or not npz_path.is_file():
        return False
    try:
        from scipy.spatial import cKDTree  # type: ignore
    except Exception:
        return False

    try:
        data = np.load(str(npz_path))
        cam_centers = np.asarray(data["cam_centers"], dtype=np.float64)
        w_frame = np.asarray(data["w_frame"], dtype=np.float32)
    except Exception:
        return False
    if cam_centers.ndim != 2 or cam_centers.shape[1] != 3 or len(cam_centers) < 2 or len(w_frame) != len(cam_centers):
        return False

    raw_c = np.fromfile(str(world_cam_f32_path), dtype=np.float32)
    n_pts = raw_c.size // 3
    if n_pts < 16:
        return False
    cams = raw_c[: n_pts * 3].reshape(n_pts, 3).astype(np.float64, copy=False)
    finite = np.all(np.isfinite(cams), axis=1)
    out_wf = np.ones(n_pts, dtype=np.float32)
    if np.any(finite):
        workers = max(1, min(12, int(num_threads) if num_threads > 0 else (os.cpu_count() or 4)))
        tree = cKDTree(cam_centers)
        max_m = max(0.0005, float(max_match_mm) * 1e-3)
        dists, idx = tree.query(cams[finite], k=1, distance_upper_bound=max_m, workers=workers)
        matched = np.isfinite(dists) & (idx < len(w_frame))
        fin_idx = np.nonzero(finite)[0]
        if np.any(matched):
            out_wf[fin_idx[matched]] = np.clip(w_frame[idx[matched]], 0.03, 1.0)

    out_wf_f32_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_wf_f32_path.with_suffix(".f32.tmp")
    np.ascontiguousarray(out_wf, dtype=np.float32).tofile(str(tmp_p))
    os.replace(tmp_p, out_wf_f32_path)
    return True


def estimate_visual_ba_sss_mm(
    session_dir: Path,
    ba_ply_path: Path,
    num_threads: int = 8,
) -> Dict[str, Any]:
    """
    Measures differential subsurface-scattering (SSS) laser penetration directly in the exact
    post-BA (pre-P2Pl) coordinate frame by comparing surface-only Visual-BA 3D landmarks against
    same-frame laser sweeps on the opaque supporting desk vs elevated object walls (`z > 5 mm`).
    Returns `sss_est_mm` clamped to `[0.0, 0.45]` (strictly `0.0` unless statistically confident
    at >= 2.0 sigma with `n_desk >= 80` and `n_wall >= 25`).
    """
    out: Dict[str, Any] = {
        "sss_est_mm": 0.0,
        "confident": False,
        "n_desk": 0,
        "n_wall": 0,
        "desk_med_mm": None,
        "wall_med_mm": None,
    }
    if not ba_ply_path.is_file() or not (session_dir / "frames.csv").is_file():
        return out
    las_dir = session_dir / "laser"
    if not las_dir.is_dir():
        return out
    try:
        from scipy.spatial import cKDTree  # type: ignore
    except Exception:
        return out

    try:
        ba_pts, _ = load_ba_points_with_cov_meters(ba_ply_path)
        if ba_pts is None or len(ba_pts) < 120:
            return out

        # Sample every Nth posed laser sweep (target ~700 sweeps for < 0.8 s runtime).
        rows_posed: List[Tuple[int, np.ndarray]] = []
        with open(session_dir / "frames.csv", "r", encoding="utf-8", errors="ignore") as f:
            rd = csv.reader(f)
            hdr = next(rd, None)
            if not hdr or "frame" not in hdr or "vio_pose16" not in hdr:
                return out
            i_fr, i_vio = hdr.index("frame"), hdr.index("vio_pose16")
            for row in rd:
                if not row or len(row) <= max(i_fr, i_vio):
                    continue
                vstr = row[i_vio].strip()
                if len(vstr) < 20:
                    continue
                try:
                    fr = int(row[i_fr])
                except ValueError:
                    continue
                if not (las_dir / f"f{fr:05d}.f32").is_file():
                    continue
                m16 = np.fromstring(vstr, sep=" ", dtype=np.float64)
                if m16.size == 16 and np.all(np.isfinite(m16)):
                    rows_posed.append((fr, m16.reshape(4, 4)))
        if len(rows_posed) < 20:
            return out
        stride = max(1, len(rows_posed) // 700)
        pts_l: List[np.ndarray] = []
        cam_l: List[np.ndarray] = []
        for fr, M in rows_posed[::stride]:
            pc_raw = np.fromfile(str(las_dir / f"f{fr:05d}.f32"), dtype=np.float32)
            n_pc = pc_raw.size // 3
            if n_pc <= 0:
                continue
            pc = pc_raw[: n_pc * 3].reshape(n_pc, 3).astype(np.float64) * 1e-3
            R, t = M[:3, :3], M[:3, 3]
            pw = (pc - t[None, :]) @ R
            cw = -R.T @ t
            pts_l.append(pw.astype(np.float32))
            cam_l.append(np.repeat(cw.astype(np.float32)[None, :], n_pc, axis=0))
        if not pts_l:
            return out
        raw_p = np.vstack(pts_l).astype(np.float64)
        raw_c = np.vstack(cam_l).astype(np.float64)

        # Voxel downsample to 1.0 mm (min 3 hits) for fast clean surface normal estimation.
        inv_v = 1000.0
        ijk = np.floor(raw_p * inv_v).astype(np.int64)
        ijkr = ijk - ijk.min(axis=0)
        sy = int(ijkr[:, 1].max()) + 2
        sz = int(ijkr[:, 2].max()) + 2
        keys = (ijkr[:, 0] * sy + ijkr[:, 1]) * sz + ijkr[:, 2]
        _, inv_i, cnts = np.unique(keys, return_inverse=True, return_counts=True)
        ok_v = cnts >= 3
        if int(np.count_nonzero(ok_v)) < 200:
            return out
        ck = cnts[ok_v].astype(np.float64)
        sp = np.column_stack([np.bincount(inv_i, weights=raw_p[:, c])[ok_v] / ck for c in range(3)])
        sc = np.column_stack([np.bincount(inv_i, weights=raw_c[:, c])[ok_v] / ck for c in range(3)])

        # Estimate dominant horizontal desk plane via RANSAC on lowest 35% of Z.
        z_cut = float(np.percentile(sp[:, 2], 35.0)) + 0.015
        low_pts = sp[sp[:, 2] <= z_cut]
        if len(low_pts) < 100:
            return out
        if len(low_pts) > 30_000:
            low_pts = low_pts[:: max(1, len(low_pts) // 30_000)]
        rng = np.random.default_rng(42)
        best_cnt = 0
        best_plane = None
        for _ in range(200):
            idx3 = rng.choice(len(low_pts), 3, replace=False)
            p0, p1, p2 = low_pts[idx3]
            n = np.cross(p1 - p0, p2 - p0)
            ln = float(np.linalg.norm(n))
            if ln < 1e-9:
                continue
            n /= ln
            if n[2] < 0.0:
                n = -n
            if n[2] < 0.90:
                continue
            d = -float(np.dot(n, p0))
            inl = np.abs(low_pts @ n + d) < 0.0020
            cnt = int(np.count_nonzero(inl))
            if cnt > best_cnt:
                best_cnt = cnt
                best_plane = (n, d, inl)
        if best_plane is None or best_cnt < 80:
            return out
        n_d, d_d, inl_d = best_plane
        pin = low_pts[inl_d]
        cin = pin.mean(axis=0)
        _, _, vh = np.linalg.svd(pin - cin, full_matrices=False)
        n_d = vh[-1]
        if n_d[2] < 0.0:
            n_d = -n_d
        d_d = -float(np.dot(n_d, cin))

        # Match BA landmarks within 6 mm of laser surface voxels and compute outward normals locally.
        workers = max(1, min(12, int(num_threads) if num_threads > 0 else (os.cpu_count() or 4)))
        stree = cKDTree(sp)
        dba, iba = stree.query(ba_pts, k=1, distance_upper_bound=0.006, workers=workers)
        valid_ba = np.nonzero(iba < len(sp))[0]
        if len(valid_ba) < 120:
            return out

        desk_d: List[float] = []
        wall_d: List[float] = []
        for bi in valid_ba:
            si = int(iba[bi])
            ps = sp[si]
            _, inb = stree.query(ps, k=24, distance_upper_bound=0.005)
            inb = inb[inb < len(sp)]
            if len(inb) < 10:
                continue
            nb = sp[inb]
            mu = nb.mean(axis=0)
            xc = nb - mu
            evals, evecs = np.linalg.eigh((xc.T @ xc) / len(nb))
            if evals[1] < 1e-10 or (evals[0] / evals[1]) > 0.18:
                continue
            n_out = evecs[:, 0]
            if float(np.dot(n_out, sc[si] - mu)) < 0.0:
                n_out = -n_out
            signed_mm = float(np.dot(n_out, ba_pts[bi] - mu) * 1000.0)
            if abs(signed_mm) > 4.5:
                continue
            z_mm = float((np.dot(ps, n_d) + d_d) * 1000.0)
            nz_abs = abs(float(np.dot(n_out, n_d)))
            if abs(z_mm) < 3.0 and nz_abs > 0.85:
                desk_d.append(signed_mm)
            elif z_mm > 5.0 and nz_abs < 0.45:
                wall_d.append(signed_mm)

        out["n_desk"] = len(desk_d)
        out["n_wall"] = len(wall_d)
        if len(desk_d) < 80 or len(wall_d) < 25:
            return out
        da = np.asarray(desk_d, dtype=np.float64)
        wa = np.asarray(wall_d, dtype=np.float64)
        d_med = float(np.median(da))
        w_med = float(np.median(wa))
        d_se = 1.4826 * float(np.median(np.abs(da - d_med))) / math.sqrt(len(da))
        w_se = 1.4826 * float(np.median(np.abs(wa - w_med))) / math.sqrt(len(wa))
        se_comb = math.hypot(d_se, w_se)
        diff = w_med - d_med
        out["desk_med_mm"] = round(d_med, 4)
        out["wall_med_mm"] = round(w_med, 4)
        out["se_mm"] = round(se_comb, 4)
        if diff >= max(0.08, 2.0 * se_comb):
            out["confident"] = True
            out["sss_est_mm"] = round(float(np.clip(diff, 0.0, 0.45)), 3)
        return out
    except Exception:
        return out


def estimate_post_p2pl_visual_ba_sss_mm(
    pts_m: np.ndarray,
    cam_m: np.ndarray,
    ba_ply_path: Path,
    num_threads: int = 8,
) -> Dict[str, Any]:
    """
    Post-P2Pl differential Visual-BA vs Laser subsurface scattering (SSS) penetration estimator.
    Measures signed normal penetration `(ba_pt - laser_surfel) · n_out` on the final P2Pl-aligned
    cloud against dense UW+Wide Global BA landmarks (`ba_object_points.ply`), subtracting the opaque
    horizontal desk bias (`wall_med - desk_med`) so residual pose/baseline offsets cancel cleanly.
    """
    out: Dict[str, Any] = {
        "sss_est_mm": 0.0,
        "raw_diff_mm": 0.0,
        "z_sigma": 0.0,
        "confident": False,
        "n_desk": 0,
        "n_wall": 0,
        "n_obj": 0,
        "desk_med_mm": None,
        "wall_med_mm": None,
        "obj_med_mm": None,
        "stage": "post_p2pl",
    }
    try:
        from scipy.spatial import cKDTree  # type: ignore

        if pts_m is None or cam_m is None or len(pts_m) < 200 or len(cam_m) != len(pts_m):
            return out
        ba_pts, _ = load_ba_points_with_cov_meters(ba_ply_path)
        if ba_pts is None or len(ba_pts) < 120:
            return out

        workers = max(1, min(12, int(num_threads) if num_threads > 0 else (os.cpu_count() or 4)))
        stride = max(1, len(pts_m) // 1_500_000)
        rp = pts_m[::stride].astype(np.float64, copy=False)
        rc = cam_m[::stride].astype(np.float64, copy=False)
        fin = np.all(np.isfinite(rp), axis=1) & np.all(np.isfinite(rc), axis=1)
        rp = rp[fin]
        rc = rc[fin]
        if len(rp) < 200:
            return out

        # 1.0 mm voxel surfels (min 3 hits)
        ijk = np.floor(rp * 1000.0).astype(np.int64)
        ijkr = ijk - ijk.min(axis=0)
        sy = int(ijkr[:, 1].max()) + 2
        sz = int(ijkr[:, 2].max()) + 2
        keys = (ijkr[:, 0] * sy + ijkr[:, 1]) * sz + ijkr[:, 2]
        _, inv_i, cnts = np.unique(keys, return_inverse=True, return_counts=True)
        ok = cnts >= 3
        if int(np.count_nonzero(ok)) < 200:
            return out
        ck = cnts[ok].astype(np.float64)
        sp = np.column_stack([np.bincount(inv_i, weights=rp[:, c])[ok] / ck for c in range(3)])
        sc = np.column_stack([np.bincount(inv_i, weights=rc[:, c])[ok] / ck for c in range(3)])

        # Dominant horizontal desk plane via RANSAC + SVD on lowest 35% Z
        z_cut = float(np.percentile(sp[:, 2], 35.0)) + 0.015
        low_p = sp[sp[:, 2] <= z_cut]
        if len(low_p) < 100:
            return out
        low_p = low_p[:: max(1, len(low_p) // 30_000)]
        rng = np.random.default_rng(42)
        best_cnt = 0
        best_pl = None
        for _ in range(200):
            p0, p1, p2 = low_p[rng.choice(len(low_p), 3, replace=False)]
            n = np.cross(p1 - p0, p2 - p0)
            ln = float(np.linalg.norm(n))
            if ln < 1e-9:
                continue
            n /= ln
            if n[2] < 0.0:
                n = -n
            if n[2] < 0.90:
                continue
            d = -float(np.dot(n, p0))
            inl = np.abs(low_p @ n + d) < 0.0025
            cnt = int(np.count_nonzero(inl))
            if cnt > best_cnt:
                best_cnt = cnt
                best_pl = (n, d, inl)
        if best_pl is None or best_cnt < 80:
            return out
        n_desk, d_desk, inl_d = best_pl
        pin = low_p[inl_d]
        cin = pin.mean(axis=0)
        _, _, vh = np.linalg.svd(pin - cin, full_matrices=False)
        n_desk = vh[-1]
        if n_desk[2] < 0.0:
            n_desk = -n_desk
        d_desk = -float(np.dot(n_desk, cin))

        # Vectorized local PCA surfel normals oriented toward cameras
        tree = cKDTree(sp)
        dn, inb = tree.query(sp, k=min(16, len(sp)), distance_upper_bound=0.0035, workers=workers)
        valid = (inb < len(sp)) & np.isfinite(dn)
        safe = np.where(valid, inb, 0)
        nb_p = sp[safe]
        w = valid.astype(np.float64)
        ws = np.maximum(w.sum(axis=1, keepdims=True), 1.0)
        mu = (nb_p * w[:, :, None]).sum(axis=1) / ws
        df = (nb_p - mu[:, None, :]) * w[:, :, None]
        cov = np.einsum("mki,mkj->mij", df, df) / ws[:, :, None]
        ev, vec = np.linalg.eigh(cov)
        nrm = vec[:, :, 0]
        nrm[np.sum(nrm * (sc - sp), axis=1) < 0.0] *= -1.0
        planarity = (ev[:, 1] - ev[:, 0]) / np.maximum(ev[:, 2], 1e-12)
        good_s = (valid.sum(axis=1) >= 8) & (planarity > 0.35)

        # Signed penetration (positive = laser penetrated INTO surface behind visual BA texture)
        dists, idx = tree.query(ba_pts, k=1, distance_upper_bound=0.0045, workers=workers)
        hit = np.isfinite(dists) & (idx < len(sp))
        if not np.any(hit):
            return out
        hit_idx = idx[hit]
        ok_h = good_s[hit_idx]
        if not np.any(ok_h):
            return out
        bp_h = ba_pts[hit][ok_h]
        sp_h = sp[hit_idx[ok_h]]
        nm_h = nrm[hit_idx[ok_h]]
        signed_mm = np.sum((bp_h - sp_h) * nm_h, axis=1) * 1000.0
        h_above_desk_mm = (sp_h @ n_desk + d_desk) * 1000.0
        nz_abs = np.abs(nm_h @ n_desk)
        in_r = np.abs(signed_mm) < 3.5

        m_desk = in_r & (np.abs(h_above_desk_mm) < 4.0) & (nz_abs > 0.85)
        m_wall = in_r & (h_above_desk_mm > 6.0) & (nz_abs < 0.45)
        m_obj = in_r & (h_above_desk_mm > 6.0)

        n_d = int(np.count_nonzero(m_desk))
        n_w = int(np.count_nonzero(m_wall))
        n_o = int(np.count_nonzero(m_obj))
        out["n_desk"] = n_d
        out["n_wall"] = n_w
        out["n_obj"] = n_o
        if n_d < 80 or n_w < 25:
            return out

        desk_med = float(np.median(signed_mm[m_desk]))
        wall_med = float(np.median(signed_mm[m_wall]))
        obj_med = float(np.median(signed_mm[m_obj])) if n_o >= 10 else wall_med
        desk_mad = float(np.median(np.abs(signed_mm[m_desk] - desk_med)))
        wall_mad = float(np.median(np.abs(signed_mm[m_wall] - wall_med)))
        diff_mm = wall_med - desk_med
        se_mm = math.hypot(
            1.4826 * desk_mad / math.sqrt(n_d),
            1.4826 * wall_mad / math.sqrt(n_w),
        )
        z_sig = diff_mm / max(se_mm, 1e-6)
        confident = (z_sig >= 2.0) and (diff_mm > 0.08)
        sss_est = float(np.clip(diff_mm, 0.0, 0.45)) if confident else 0.0

        out["sss_est_mm"] = round(sss_est, 4)
        out["raw_diff_mm"] = round(diff_mm, 4)
        out["z_sigma"] = round(z_sig, 2)
        out["se_mm"] = round(se_mm, 4)
        out["confident"] = bool(confident)
        out["desk_med_mm"] = round(desk_med, 4)
        out["wall_med_mm"] = round(wall_med, 4)
        out["obj_med_mm"] = round(obj_med, 4)
        return out
    except Exception:
        return out


_POP16_U64 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint16)


def _popcount_u64_pair(arr_nx2: np.ndarray) -> np.ndarray:
    """Fast vectorized exact popcount for an (N, 2) uint64 128-bit bitmask array."""
    return _POP16_U64[arr_nx2.view(np.uint16)].sum(axis=1, dtype=np.int32)


def clean_cloud_anti_knot(
    world_xyz_f32_path: Path,
    world_cam_f32_path: Path,
    point_count: int,
    out_xyz_f32_path: Path,
    out_cam_f32_path: Path,
    voxel_fuse_mm: float = 0.0,
    min_voxel_hits: int = 1,
    sor_k: int = 16,
    sor_sigma: float = 0.0,
    mls_passes: int = 2,
    mls_radius_mm: float = 2.2,
    mls_max_shift_mm: float = 1.2,
    num_threads: int = 8,
    world_q8_u8_path: Optional[Path] = None,
    albedo_step_filter: bool = False,
    sss_comp_mm: float = 0.0,
    sss_wall_only: bool = False,
    bilateral_sigma_d_mm: float = 1.00,
    bilateral_sigma_n_deg: float = 25.0,
    stripe_1d_filter: bool = True,
    quad_mls: bool = True,
    quad_reg: float = 0.03,
    quad_proxy_mm: float = 0.28,
    quad_k: int = 160,
    world_wf_f32_path: Optional[Path] = None,
    quad_flat_snr: float = 1.6,
    floater_cull_mm: float = 0.0,
    preview_stride: int = 1,
    out_nrm_f32_path: Optional[Path] = None,
    out_sdist_f32_path: Optional[Path] = None,
    aniso_iso_tukey: bool = False,
    aniso_scale_mult: float = 1.0,
    out_proxy_npz_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Zero-drop detail-preserving pure point-cloud denoiser (1D Stripe + QuadMLS-Ray + Uniform SSS):
      1. Optional voxel fusion / radius floater filter ONLY when explicitly enabled (`voxel_fuse_mm > 0`
         or `sor_sigma > 0`); default keeps 100% of input points (never hard-deletes shadowed `q8 < 75`
         groove points).
      2. Tight-break 1D edge-preserving bilateral filter along each single-frame laser stripe (breaks
         cleanly at depth steps >= 0.35 mm and 3D gaps >= 2.0 mm, moving strictly along each camera ray).
      3. Full-neighborhood 2nd-order Quadratic MLS strictly along camera viewing rays (`QuadMLS-Ray`,
         default `quad_mls=True`): fits a regularized local paraboloid `h(u, v)` per `0.28 mm` proxy cell
         over up to `k=160` bilateral neighbors (`spatial * depth * normal * cos^2(incidence) * sqrt(density)`),
         projecting every point strictly along its camera ray so curved details (1-2 mm bumps/grooves) and
         sharp 90 deg edges survive while translucent PLA laser speckle is averaged flat.
      4. Optional Visual-BA SSS outward compensation (`sss_comp_mm`) shifts surfaces uniformly outward
         along camera-oriented surface normals (walls and top when `sss_wall_only=False`, never modulating
         by `q8` intensity so zero brightness striping occurs).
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

    q_arr: Optional[np.ndarray] = None
    if world_q8_u8_path is not None and world_q8_u8_path.is_file():
        try:
            raw_q = np.fromfile(str(world_q8_u8_path), dtype=np.uint8)
            if raw_q.size >= n_in:
                q_arr = raw_q[:n_in][finite].astype(np.float64)
        except Exception:
            q_arr = None

    wf_arr: Optional[np.ndarray] = None
    if world_wf_f32_path is not None and world_wf_f32_path.is_file():
        try:
            raw_wf = np.fromfile(str(world_wf_f32_path), dtype=np.float32)
            if raw_wf.size >= n_in:
                wf_loaded = raw_wf[:n_in][finite].astype(np.float64)
                wf_arr = np.clip(np.nan_to_num(wf_loaded, nan=1.0), 0.03, 1.0)
        except Exception:
            wf_arr = None

    try:
        from scipy.spatial import cKDTree  # type: ignore
        has_kdtree = True
    except Exception:
        has_kdtree = False
    workers = max(1, min(12, int(num_threads) if num_threads > 0 else (os.cpu_count() or 4)))

    # 1-Fits-All Industrial Laser-Microscope Denoiser (Grazing-Gated Structure-Tensor Anisotropic
    # ISO 16610-31 Tukey-Biweight MLS with automatic physical scale & local density adaptation).
    # Activated strictly when `aniso_iso_tukey=True`; leaves `<= 2048` / standard path 100% untouched.
    if aniso_iso_tukey and has_kdtree and len(pts) >= 256:
        return _clean_cloud_aniso_iso_tukey(
            pts_in=pts,
            cams_in=cams,
            wf_in=wf_arr,
            n_in=n_in,
            out_xyz_f32_path=out_xyz_f32_path,
            out_cam_f32_path=out_cam_f32_path,
            out_nrm_f32_path=out_nrm_f32_path,
            out_sdist_f32_path=out_sdist_f32_path,
            out_proxy_npz_path=out_proxy_npz_path,
            scale_mult=float(aniso_scale_mult),
            sss_comp_mm=float(sss_comp_mm),
            sss_wall_only=bool(sss_wall_only),
            floater_cull_mm=float(floater_cull_mm),
            preview_stride=int(preview_stride),
            workers=workers,
            t0=t0,
        )

    # 0. Never hard-drop shadowed/dim `q8 < 75` points (Smart Albedo weighting below handles ink
    #    transitions softly while preserving 100% of shadowed micro-grooves and corners).
    q_edge_dropped = 0

    # 1. Optional multi-hit voxel fusion (off by default when `voxel_fuse_mm <= 0.01`).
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
        if q_arr is not None:
            sq = np.bincount(inv_idx, weights=q_arr)
            q_arr = sq[keep] / ck
        if wf_arr is not None:
            swf = np.bincount(inv_idx, weights=wf_arr)
            wf_arr = np.clip(swf[keep] / ck, 0.03, 1.0)
    else:
        pts = pts.copy()
        cams = cams.copy()
        if q_arr is not None:
            q_arr = q_arr.copy()
        if wf_arr is not None:
            wf_arr = wf_arr.copy()

    after_vox = len(pts)
    sor_dropped = 0

    # 2. Optional Local Radius Floater Filter (off by default when `sor_sigma <= 0.0`).
    sig_sor = float(sor_sigma)
    if has_kdtree and int(sor_k) > 0 and sig_sor > 0.0 and len(pts) > 32:
        base_rad_mm = max(2.5, 5.5 * max(0.35, vox_mm if vox_mm > 0.05 else 0.55))
        scale_r = float(np.clip(sig_sor / 1.5, 0.65, 2.0))
        rad_m = (base_rad_mm * scale_r) * 1e-3
        min_nb = 8
        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=min_nb + 1, workers=workers)
        keep_rf = dists[:, -1] <= rad_m
        if int(np.count_nonzero(keep_rf)) >= max(200, len(pts) // 2):
            sor_dropped = int(len(pts) - np.count_nonzero(keep_rf))
            pts = pts[keep_rf]
            cams = cams[keep_rf]
            if q_arr is not None:
                q_arr = q_arr[keep_rf]
            if wf_arr is not None:
                wf_arr = wf_arr[keep_rf]

    r_m = max(0.0005, min(0.015, float(mls_radius_mm) * 0.001))
    hi_res_detail = bool(quad_mls and r_m < 0.0015)

    # 2a. 1D Edge-Preserving Bilateral along each single-frame laser stripe (zero points dropped!).
    #     Operates along contiguous per-frame runs (identical camera origin) and breaks hard at any
    #     depth step or 3D jump so sharp corners and micro-grooves never blur.
    stripe_1d_applied = False
    if stripe_1d_filter and vox_mm <= 0.01 and sor_dropped == 0 and len(pts) >= 16:
        n_s = len(pts)
        vecs_s = pts - cams
        rs_s = np.linalg.norm(vecs_s, axis=1)
        dirs_s = vecs_s / np.maximum(1e-6, rs_s[:, None])
        same_cam = np.all(np.abs(np.diff(cams, axis=0)) < 1e-6, axis=1)
        step_d3 = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        step_dr = np.abs(np.diff(rs_s))
        if hi_res_detail:
            sub_break = (~same_cam) | (step_d3 > 0.0010) | (step_dr > 0.00022)
            offs_1d = (-2, -1, 1, 2)
            d3_mult, d3_cap, dr_cap, sig_off, sig_dr = 0.65, 1.6, 0.22, 1.1, 0.14
        elif quad_mls:
            sub_break = (~same_cam) | (step_d3 > 0.0020) | (step_dr > 0.00040)
            offs_1d = (-2, -1, 1, 2)
            d3_mult, d3_cap, dr_cap, sig_off, sig_dr = 1.5, 4.0, 0.35, 1.2, 0.25
        else:
            sub_break = (~same_cam) | (step_d3 > 0.0022) | (step_dr > 0.00055)
            offs_1d = (-4, -3, -2, -1, 1, 2, 3, 4)
            d3_mult, d3_cap, dr_cap, sig_off, sig_dr = 2.2, 4.5, 0.55, 2.0, 0.45
        seg_id = np.empty(n_s, dtype=np.int32)
        seg_id[0] = 0
        seg_id[1:] = np.cumsum(sub_break)
        r_acc = rs_s.copy()
        w_sum = np.ones(n_s, dtype=np.float64)
        for off in offs_1d:
            if off > 0:
                s0, s1 = slice(0, n_s - off), slice(off, n_s)
            else:
                s0, s1 = slice(-off, n_s), slice(0, n_s + off)
            same_seg = seg_id[s0] == seg_id[s1]
            if not np.any(same_seg):
                continue
            d3_mm = np.linalg.norm(pts[s1] - pts[s0], axis=1) * 1000.0
            dr_mm = np.abs(rs_s[s1] - rs_s[s0]) * 1000.0
            ok_1d = same_seg & (d3_mm < d3_mult * abs(off)) & (d3_mm < d3_cap) & (dr_mm < dr_cap)
            w_1d = np.where(
                ok_1d,
                np.exp(-0.5 * ((off / sig_off) ** 2) - 0.5 * ((dr_mm / sig_dr) ** 2)),
                0.0,
            )
            r_acc[s0] += w_1d * rs_s[s1]
            w_sum[s0] += w_1d
        pts = cams + dirs_s * (r_acc / w_sum)[:, None]
        stripe_1d_applied = True

    # Optional fast-preview uniform stride AFTER 1D stripe filter (keeps stripes unbroken while
    # speeding up live interactive preview 2-3x; exact/save mode always uses preview_stride=1).
    p_stride = max(1, min(6, int(preview_stride)))
    if p_stride > 1 and len(pts) >= 4096:
        pts = pts[::p_stride].copy()
        cams = cams[::p_stride].copy()
        if q_arr is not None:
            q_arr = q_arr[::p_stride].copy()
        if wf_arr is not None:
            wf_arr = wf_arr[::p_stride].copy()

    # 2b. Smart Albedo-Edge Soft Weighting (ZERO points dropped!):
    #     Downweights ink/albedo-contrast dipoles ONLY when surrounded by bright material
    #     (`q_med >= 82`), so uniform dark objects and shadowed micro-grooves stay w_alb = 1.0.
    w_alb = np.ones(len(pts), dtype=np.float64)
    albedo_weighted_pts = 0
    if has_kdtree and albedo_step_filter and q_arr is not None and len(pts) > 128:
        ijk_q = np.floor(pts * (1000.0 / 0.50)).astype(np.int64)
        ijk_qr = ijk_q - ijk_q.min(axis=0)
        sy_q = int(ijk_qr[:, 1].max()) + 2
        sz_q = int(ijk_qr[:, 2].max()) + 2
        keys_q = (ijk_qr[:, 0] * sy_q + ijk_qr[:, 1]) * sz_q + ijk_qr[:, 2]
        _, inv_q, cnts_q = np.unique(keys_q, return_inverse=True, return_counts=True)
        ck_q = cnts_q.astype(np.float64)
        q_ref_pts = np.column_stack([
            np.bincount(inv_q, weights=pts[:, 0]) / ck_q,
            np.bincount(inv_q, weights=pts[:, 1]) / ck_q,
            np.bincount(inv_q, weights=pts[:, 2]) / ck_q,
        ])
        q_ref_val = np.bincount(inv_q, weights=q_arr) / ck_q
        n_qr = len(q_ref_pts)
        tree_q = cKDTree(q_ref_pts)
        k_q = min(36, n_qr)
        _, inb_q = tree_q.query(q_ref_pts, k=k_q, distance_upper_bound=0.005, workers=workers)
        q_pad = np.append(q_ref_val, np.nan)
        q_nb = q_pad[np.minimum(inb_q, n_qr)]
        q_med_ref = np.nanmedian(q_nb, axis=1)
        q_iqr_ref = np.nanpercentile(q_nb, 75, axis=1) - np.nanpercentile(q_nb, 25, axis=1)
        q_med_pt = q_med_ref[inv_q]
        q_iqr_pt = q_iqr_ref[inv_q]
        q_dev = np.abs(q_arr - q_med_pt)
        sc = np.where(
            q_med_pt >= 82.0,
            np.maximum((q_dev - 14.0) / 16.0, (q_iqr_pt - 22.0) / 22.0),
            0.0,
        )
        sc = np.clip(np.nan_to_num(sc, nan=0.0), 0.0, 1.0)
        w_alb = np.exp(-3.0 * sc)
        albedo_weighted_pts = int(np.count_nonzero(sc > 0.25))

    # Combine smart-albedo weights with optional per-frame micro-lock quality weights (`w_frame`).
    w_pt = (w_alb * wf_arr) if wf_arr is not None else w_alb

    # 3. Ray-Direction MLS Denoiser (`QuadMLS-Ray` when `quad_mls=True`, legacy planar `RIMLS-Ray` otherwise):
    #    Moves every point strictly along its own camera viewing ray (zero lateral blurring),
    #    preserving razor-sharp 90 deg corners and curved 1-2 mm surface relief.
    passes = max(0, min(4, int(mls_passes)))
    max_shift_m = max(0.0002, min(0.004, float(mls_max_shift_mm) * 0.001))
    sig_d_mm = float(np.clip(float(bilateral_sigma_d_mm), 0.10, 2.0))
    sig_n_deg = float(np.clip(float(bilateral_sigma_n_deg), 5.0, 60.0))
    flat_snr = max(0.0, min(6.0, float(quad_flat_snr)))
    fcull_mm = max(0.0, min(5.0, float(floater_cull_mm)))
    out_nrm: Optional[np.ndarray] = None
    need_normals = (float(sss_comp_mm) > 0.01) or (out_nrm_f32_path is not None) or (hi_res_detail and fcull_mm > 0.01)
    eff_passes = max(passes, 1 if need_normals else 0)
    used_bitmask_ms = False
    if has_kdtree and eff_passes > 0 and len(pts) > 64:
        ray_vec = pts - cams
        ray_dir = ray_vec / np.maximum(1e-6, np.linalg.norm(ray_vec, axis=1, keepdims=True))
        sig_d2 = (sig_d_mm * 1e-3) ** 2
        sig_n2 = float((2.0 * np.sin(np.deg2rad(sig_n_deg * 0.5))) ** 2)
        if need_normals:
            out_nrm = np.zeros_like(pts)

        use_bitmask_ms = bool(hi_res_detail and p_stride == 1 and vox_mm <= 0.01 and passes >= 1)
        if use_bitmask_ms:
            # 128-bit Multi-View Consensus Unbiased Multi-Scale Cauchy-IRLS (strictly >2048 hi-res):
            # - Pass 0 fits with wide sig_d (1.0mm coarse / 0.65mm fine) so crossing single-stripe +-0.15mm
            #   waves average out instead of self-locking onto noisy cell centers!
            # - Pass 1 centers Cauchy IRLS (sigma=0.14mm) on Pass 0's unbiased multi-frame surface.
            # - Fuses silky r_coarse (~2.0mm, ~30 um flat walls) with crisp r_fine (~0.52mm, 0.25mm seams,
            #   scratches, 90 deg corners) strictly gated by 128-bit distinct 25mm viewpoint directional consensus.
            used_bitmask_ms = True
            r_mm_val = r_m * 1000.0
            r_coarse_mm = float(np.clip(r_mm_val * 1.82, 1.80, 2.40))
            r_fine_mm = float(np.clip(r_mm_val * 0.47, 0.42, 0.65))
            r_vote_m = float(np.clip(r_fine_mm * 0.70, 0.30, 0.42)) * 1e-3
            n_ms = len(pts)

            # Distinct 25mm 3D camera viewpoint buckets (~5 deg angular separation at 267mm)
            cam_q = np.floor(cams / 0.025).astype(np.int64)
            cam_q -= cam_q.min(axis=0)
            cy_s = int(cam_q[:, 1].max()) + 2
            cz_s = int(cam_q[:, 2].max()) + 2
            cam_keys = (cam_q[:, 0] * cy_s + cam_q[:, 1]) * cz_s + cam_q[:, 2]
            _, view_id = np.unique(cam_keys, return_inverse=True)
            view_id = view_id.astype(np.int32)
            min_views_gate = min(3, max(1, int(view_id.max()) + 1))

            def _solve_unbiased_irls_scale(
                cur_pts: np.ndarray,
                scale_r_mm: float,
                proxy_mm: float,
                scale_flat_snr: float,
                sig_d_init_mm: float,
                irls_sig_mm: float,
                kq_max: int,
                dc_pt_mm: Optional[np.ndarray] = None,
                vote_rad_m: float = 0.0,
            ):
                rm = scale_r_mm * 1e-3
                ss2 = (0.50 * rm) ** 2
                sd2 = (sig_d_init_mm * 1e-3) ** 2
                inv_p_s = 1000.0 / proxy_mm
                ijk_s = np.floor(cur_pts * inv_p_s).astype(np.int64)
                ijkr_s = ijk_s - ijk_s.min(axis=0)
                sy_s = int(ijkr_s[:, 1].max()) + 2
                sz_s = int(ijkr_s[:, 2].max()) + 2
                keys_s = (ijkr_s[:, 0] * sy_s + ijkr_s[:, 1]) * sz_s + ijkr_s[:, 2]
                _, inv_s, cnts_s = np.unique(keys_s, return_inverse=True, return_counts=True)
                ck_s = cnts_s.astype(np.float64)
                nr_s = len(cnts_s)

                wc_s = np.maximum(np.bincount(inv_s, weights=w_pt), 1e-9)
                pr_s = np.column_stack([np.bincount(inv_s, weights=cur_pts[:, c] * w_pt) / wc_s for c in range(3)])
                cr_s = np.column_stack([np.bincount(inv_s, weights=cams[:, c] * w_pt) / wc_s for c in range(3)])

                cv_key = (inv_s.astype(np.int64) << 24) | (view_id.astype(np.int64) & 0xFFFFFF)
                u_cv, inv_cv, cnt_cv = np.unique(cv_key, return_inverse=True, return_counts=True)
                cv_cell = (u_cv >> 24).astype(np.int32)
                cv_view = (u_cv & 0xFFFFFF).astype(np.int64)
                cnvw_s = np.bincount(cv_cell, minlength=nr_s).astype(np.float64)

                want_v = (dc_pt_mm is not None) and (vote_rad_m > 0.0)
                vm_all = vm_pos = vm_neg = None
                if want_v:
                    dc_cv = np.bincount(inv_cv, weights=dc_pt_mm) / np.maximum(cnt_cv, 1)
                    cv_slot = (cv_view * 2654435761) & 127
                    cv_word = (cv_slot >> 6).astype(np.int32)
                    cv_bit = np.uint64(1) << (cv_slot & 63).astype(np.uint64)
                    vm_all = np.zeros((nr_s, 2), dtype=np.uint64)
                    vm_pos = np.zeros((nr_s, 2), dtype=np.uint64)
                    vm_neg = np.zeros((nr_s, 2), dtype=np.uint64)
                    np.bitwise_or.at(vm_all, (cv_cell, cv_word), cv_bit)
                    mp_v = dc_cv > 0.045
                    mn_v = dc_cv < -0.045
                    if np.any(mp_v):
                        np.bitwise_or.at(vm_pos, (cv_cell[mp_v], cv_word[mp_v]), cv_bit[mp_v])
                    if np.any(mn_v):
                        np.bitwise_or.at(vm_neg, (cv_cell[mn_v], cv_word[mn_v]), cv_bit[mn_v])

                tr_s = cKDTree(pr_s)
                rn_s = min(0.0014, max(0.00038, 0.55 * rm))
                dn_s, inn_s = tr_s.query(pr_s, k=min(24, nr_s), distance_upper_bound=rn_s, workers=workers)
                vn_s = (inn_s < nr_s) & np.isfinite(dn_s)
                si_n = np.where(vn_s, inn_s, 0)
                wn_s = np.where(
                    vn_s,
                    np.exp(-0.5 * (np.minimum(dn_s, rn_s) ** 2) / ((0.55 * rn_s) ** 2)) * np.sqrt(np.maximum(cnvw_s[si_n], 1.0)),
                    0.0,
                )
                wns_s = np.maximum(wn_s.sum(axis=1, keepdims=True), 1e-12)
                mun_s = (pr_s[si_n] * wn_s[:, :, None]).sum(axis=1) / wns_s
                dfn_s = pr_s[si_n] - mun_s[:, None, :]
                covn_s = np.einsum("mk,mki,mkj->mij", wn_s, dfn_s, dfn_s) / wns_s[:, :, None]
                _, evn_s = np.linalg.eigh(covn_s)
                npr_s = evn_s[:, :, 0]
                npr_s[np.sum(npr_s * (cr_s - pr_s), axis=1) < 0.0] *= -1.0

                vc_s = cr_s - pr_s
                vc_s /= np.maximum(1e-6, np.linalg.norm(vc_s, axis=1, keepdims=True))
                cos_s = np.clip(np.sum(npr_s * vc_s, axis=1), 0.15, 1.0)
                wm_s = np.clip(wc_s / np.maximum(ck_s, 1.0), 0.03, 1.0)
                wrb_s = np.sqrt(np.maximum(cnvw_s, 1.0)) * wm_s * (cos_s ** 2)

                u_sc_s = max(0.20, scale_r_mm / 2.2)
                inv_u_s = 1.0 / u_sc_s
                qr_s = max(1e-4, float(quad_reg)) * (1.0 + 1.5 * scale_flat_snr * scale_flat_snr)
                regd_s = np.diag([1e-6, 1e-4, 1e-4, qr_s, qr_s, qr_s])[None, :, :]
                rege_s = np.eye(6, dtype=np.float64)[None, :, :] * 1e-9

                kq_s = min(kq_max, nr_s)
                pt1_s = np.zeros_like(pr_s)
                pt2_s = np.zeros_like(pr_s)
                pc_s = np.zeros((nr_s, 6), dtype=np.float64)
                pv_s = np.zeros(nr_s, dtype=bool)
                nfit_s = npr_s.copy()
                psig_s = np.full(nr_s, 0.10, dtype=np.float64)
                pna_s = np.zeros(nr_s, dtype=np.int32)
                pnp_s = np.zeros(nr_s, dtype=np.int32)
                pnn_s = np.zeros(nr_s, dtype=np.int32)
                z0_u = np.uint64(0)

                for st_i in range(0, nr_s, 12000):
                    en_i = min(nr_s, st_i + 12000)
                    qp = pr_s[st_i:en_i]
                    qn = npr_s[st_i:en_i]
                    dd, ii = tr_s.query(qp, k=kq_s, distance_upper_bound=rm, workers=workers)
                    vld = (ii < nr_s) & np.isfinite(dd)
                    ok = vld.sum(axis=1) >= 8
                    if not np.any(ok):
                        continue
                    vi = np.nonzero(ok)[0]
                    si = np.where(vld[vi], ii[vi], 0)
                    d_vi = dd[vi]
                    dp = pr_s[si] - qp[vi, None, :]
                    dh = np.sum(dp * qn[vi, None, :], axis=2)
                    dn2 = np.sum((npr_s[si] - qn[vi, None, :]) ** 2, axis=2)
                    wb = np.where(
                        vld[vi],
                        np.exp(-0.5 * (np.minimum(d_vi, rm) ** 2) / ss2 - 0.5 * (dh * dh) / sd2 - 0.5 * dn2 / sig_n2)
                        * wrb_s[si],
                        0.0,
                    )
                    good = wb.sum(axis=1) > 1e-6
                    if not np.any(good):
                        continue
                    gi = vi[good]
                    wb = wb[good]
                    dpg = dp[good]
                    qng = qn[gi]
                    si_g = si[good]
                    vg_m = vld[gi]
                    dg = d_vi[good]

                    ref_v = np.where(
                        (np.abs(qng[:, 2]) < 0.9)[:, None],
                        np.array([0.0, 0.0, 1.0]),
                        np.array([1.0, 0.0, 0.0]),
                    )
                    t1 = np.cross(qng, ref_v)
                    t1 /= np.maximum(1e-9, np.linalg.norm(t1, axis=1, keepdims=True))
                    t2 = np.cross(qng, t1)
                    ul = (np.sum(dpg * t1[:, None, :], axis=2) * 1000.0) * inv_u_s
                    vl = (np.sum(dpg * t2[:, None, :], axis=2) * 1000.0) * inv_u_s
                    hl = np.sum(dpg * qng[:, None, :], axis=2) * 1000.0
                    B = np.stack([np.ones_like(ul), ul, vl, ul * ul, ul * vl, vl * vl], axis=2)

                    wg = wb
                    for irls_it in range(2):
                        Bw = B * wg[:, :, None]
                        ATA = np.einsum("vki,vkj->vij", Bw, B)
                        wsg_v = np.maximum(wg.sum(axis=1), 1e-9)
                        reg = regd_s * wsg_v[:, None, None] + rege_s
                        ATy = np.einsum("vki,vk->vi", Bw, hl)
                        coef = np.linalg.solve(ATA + reg, ATy[:, :, None])[:, :, 0]
                        if irls_it == 0:
                            res0 = hl - np.einsum("vki,vi->vk", B, coef)
                            wg = wb / (1.0 + (res0 / irls_sig_mm) ** 2)

                    wsg_v = np.maximum(wg.sum(axis=1), 1e-9)
                    h_q = np.einsum("vki,vi->vk", B, coef)
                    rss_q = np.sum(wg * ((hl - h_q) ** 2), axis=1) / wsg_v
                    if scale_flat_snr > 0.01:
                        coef_lin = np.linalg.solve(ATA[:, :3, :3] + reg[:, :3, :3], ATy[:, :3, None])[:, :, 0]
                        h_l = np.einsum("vki,vi->vk", B[:, :, :3], coef_lin)
                        rss_l = np.sum(wg * ((hl - h_l) ** 2), axis=1) / wsg_v
                        gain_mm = np.sqrt(np.maximum(0.0, rss_l - rss_q))
                        noise_mm = np.sqrt(np.maximum(rss_q, 0.0020))
                        sr = np.minimum(
                            (gain_mm / np.maximum(noise_mm, 0.045)) / max(0.45 * scale_flat_snr, 1e-4),
                            gain_mm / max(0.040 * scale_flat_snr, 1e-4),
                        )
                        aq = np.clip((sr * sr - 1.0) / np.maximum(sr * sr, 1e-6), 0.0, 1.0)
                        cl6 = np.zeros_like(coef)
                        cl6[:, :3] = coef_lin
                        coef = (1.0 - aq[:, None]) * cl6 + aq[:, None] * coef

                    nq = qng - (coef[:, 1:2] * inv_u_s) * t1 - (coef[:, 2:3] * inv_u_s) * t2
                    nq /= np.maximum(1e-9, np.linalg.norm(nq, axis=1, keepdims=True))
                    idx_g = st_i + gi
                    pt1_s[idx_g] = t1
                    pt2_s[idx_g] = t2
                    pc_s[idx_g] = coef
                    pv_s[idx_g] = True
                    nfit_s[idx_g] = nq
                    psig_s[idx_g] = np.sqrt(np.maximum(rss_q, 0.0016))

                    if want_v and vm_all is not None and vm_pos is not None and vm_neg is not None:
                        in_v = vg_m & (dg <= vote_rad_m)
                        m_all = np.bitwise_or.reduce(np.where(in_v[:, :, None], vm_all[si_g], z0_u), axis=1)
                        m_pos = np.bitwise_or.reduce(np.where(in_v[:, :, None], vm_pos[si_g], z0_u), axis=1)
                        m_neg = np.bitwise_or.reduce(np.where(in_v[:, :, None], vm_neg[si_g], z0_u), axis=1)
                        pna_s[idx_g] = _popcount_u64_pair(m_all)
                        pnp_s[idx_g] = _popcount_u64_pair(m_pos & (~m_neg))
                        pnn_s[idx_g] = _popcount_u64_pair(m_neg & (~m_pos))

                sn_out = np.zeros(n_ms, dtype=np.float64)
                ok_pt = pv_s[inv_s]
                if np.any(ok_pt):
                    io = inv_s[ok_pt]
                    dpp = cur_pts[ok_pt] - pr_s[io]
                    up = (np.sum(dpp * pt1_s[io], axis=1) * 1000.0) * inv_u_s
                    vp = (np.sum(dpp * pt2_s[io], axis=1) * 1000.0) * inv_u_s
                    hp = np.sum(dpp * npr_s[io], axis=1) * 1000.0
                    cp = pc_s[io]
                    hs = (
                        cp[:, 0] + cp[:, 1] * up + cp[:, 2] * vp
                        + cp[:, 3] * up * up + cp[:, 4] * up * vp + cp[:, 5] * vp * vp
                    )
                    sn_out[ok_pt] = (hs - hp) * 1e-3
                return sn_out, npr_s[inv_s], nfit_s[inv_s], ok_pt, psig_s[inv_s], pna_s[inv_s], pnp_s[inv_s], pnn_s[inv_s]

            for p_i in range(eff_passes):
                do_shift = p_i < passes
                record_n = need_normals and (p_i == eff_passes - 1)
                s_c, n_c, nfit_c, ok_c, _, _, _, _ = _solve_unbiased_irls_scale(
                    pts, r_coarse_mm, 0.28, 1.6, 1.0, 0.14, 112,
                )
                dc_pt_mm = -s_c * 1000.0
                s_f, n_f, nfit_f, ok_f, sig_f, n_all, n_pos, n_neg = _solve_unbiased_irls_scale(
                    pts, r_fine_mm, 0.14, 0.0, 0.65, 0.14, 60, dc_pt_mm=dc_pt_mm, vote_rad_m=r_vote_m,
                )
                den_c = np.sum(n_c * ray_dir, axis=1)
                den_f = np.sum(n_f * ray_dir, axis=1)
                tc = np.clip(
                    np.where(np.abs(den_c) >= 0.35, s_c / np.where(np.abs(den_c) >= 0.35, den_c, -1.0), 0.0),
                    -max_shift_m, max_shift_m,
                )
                tf = np.clip(
                    np.where(np.abs(den_f) >= 0.35, s_f / np.where(np.abs(den_f) >= 0.35, den_f, -1.0), 0.0),
                    -max_shift_m, max_shift_m,
                )
                dp_fc = (tf - tc)[:, None] * ray_dir
                d_fc_signed_mm = np.sum(dp_fc * n_c, axis=1) * 1000.0
                diff_mm = np.linalg.norm(dp_fc, axis=1) * 1000.0

                n_ag = np.where(d_fc_signed_mm >= 0.0, n_pos, n_neg).astype(np.float64)
                n_op = np.where(d_fc_signed_mm >= 0.0, n_neg, n_pos).astype(np.float64)
                n_af = np.maximum(n_all.astype(np.float64), 1.0)
                cons = (n_ag - n_op) / n_af
                se_mv = np.maximum(sig_f, 0.075) / np.sqrt(n_af)
                t_mv = diff_mm / np.maximum(se_mv, 0.020)

                s_d = np.minimum(t_mv / 2.2, diff_mm / 0.060)
                a_d = np.clip((s_d * s_d - 1.0) / np.maximum(s_d * s_d, 1e-6), 0.0, 1.0)
                a_c = np.clip((cons - 0.35) / 0.33, 0.0, 1.0)
                a_c = a_c * a_c * (3.0 - 2.0 * a_c)
                alpha = np.where(ok_f & (n_all >= min_views_gate), a_d * a_c, 0.0)

                if do_shift:
                    t_blend = np.where(ok_c, (1.0 - alpha) * tc + alpha * tf, tf)
                    pts = pts + t_blend[:, None] * ray_dir
                if record_n and out_nrm is not None:
                    nb = (1.0 - alpha[:, None]) * nfit_c + alpha[:, None] * nfit_f
                    nb /= np.maximum(1e-9, np.linalg.norm(nb, axis=1, keepdims=True))
                    out_nrm[:] = nb
        elif quad_mls:
            sig_s2 = (0.48 * r_m) ** 2
            # Scale proxy cell size with `r_m` so `k=160` cells actually span the full `mls_radius_mm`
            # disk (prevents `k=160` from truncating `r=3.0-3.5 mm` back down to `~2.0 mm`!).
            r_mm_val = r_m * 1000.0
            eff_proxy_mm = float(np.clip(max(float(quad_proxy_mm), r_mm_val / 7.0), 0.10, 0.70))
            if p_stride > 1:
                eff_proxy_mm = max(eff_proxy_mm, 0.42)
                passes = min(passes, 1)
                eff_passes = max(passes, 1 if need_normals else 0)
            if vox_mm > eff_proxy_mm:
                eff_proxy_mm = float(np.clip(vox_mm, 0.28, 1.0))
            inv_proxy = 1000.0 / eff_proxy_mm
            r_n = min(0.0014, max(0.00035, 0.60 * r_m))
            # Normalize tangent coordinates by `u_scale = r_mm_val / 2.2` so `qreg` is 100% scale-invariant
            # across radii (fixes r^4 curvature crushing at 0.7-1.1 mm while staying bit-identical at 2.2 mm!).
            u_scale = max(0.20, r_mm_val / 2.2)
            inv_u_scale = 1.0 / u_scale
            qreg = max(1e-4, float(quad_reg)) * (1.0 + 1.5 * flat_snr * flat_snr)
            reg_diag = np.diag([1e-6, 1e-4, 1e-4, qreg, qreg, qreg])[None, :, :]
            reg_eps = np.eye(6, dtype=np.float64)[None, :, :] * 1e-9
            surf_off_mm = np.zeros(len(pts), dtype=np.float64)

            for p_i in range(eff_passes):
                do_shift = p_i < passes
                record_n = need_normals and (p_i == eff_passes - 1)
                ijk_p = np.floor(pts * inv_proxy).astype(np.int64)
                ijk_pr = ijk_p - ijk_p.min(axis=0)
                sy_p = int(ijk_pr[:, 1].max()) + 2
                sz_p = int(ijk_pr[:, 2].max()) + 2
                keys_p = (ijk_pr[:, 0] * sy_p + ijk_pr[:, 1]) * sz_p + ijk_pr[:, 2]
                _, inv_p, cnts_p = np.unique(keys_p, return_inverse=True, return_counts=True)
                ck_p = cnts_p.astype(np.float64)
                w_cell = np.bincount(inv_p, weights=w_pt)
                w_safe = np.maximum(w_cell, 1e-9)
                p_ref = np.column_stack([
                    np.bincount(inv_p, weights=pts[:, 0] * w_pt) / w_safe,
                    np.bincount(inv_p, weights=pts[:, 1] * w_pt) / w_safe,
                    np.bincount(inv_p, weights=pts[:, 2] * w_pt) / w_safe,
                ])
                c_ref = np.column_stack([
                    np.bincount(inv_p, weights=cams[:, 0] * w_pt) / w_safe,
                    np.bincount(inv_p, weights=cams[:, 1] * w_pt) / w_safe,
                    np.bincount(inv_p, weights=cams[:, 2] * w_pt) / w_safe,
                ])
                n_ref = len(p_ref)
                tree = cKDTree(p_ref)
                dn, inb_n = tree.query(p_ref, k=min(24, n_ref), distance_upper_bound=r_n, workers=workers)
                vn = (inb_n < n_ref) & np.isfinite(dn)
                safe_in = np.where(vn, inb_n, 0)
                nb_n_p = p_ref[safe_in]
                wn_sp = np.where(
                    vn,
                    np.exp(-0.5 * (np.minimum(dn, r_n) ** 2) / ((0.55 * r_n) ** 2)) * np.sqrt(w_safe[safe_in]),
                    0.0,
                )
                wnsum = np.maximum(wn_sp.sum(axis=1, keepdims=True), 1e-12)
                mu_n = (nb_n_p * wn_sp[:, :, None]).sum(axis=1) / wnsum
                df_n = nb_n_p - mu_n[:, None, :]
                cov_n = np.einsum("mk,mki,mkj->mij", wn_sp, df_n, df_n) / wnsum[:, :, None]
                _, ev_n = np.linalg.eigh(cov_n)
                n_proxy = ev_n[:, :, 0]
                n_proxy[np.sum(n_proxy * (c_ref - p_ref), axis=1) < 0.0] *= -1.0

                v_cam_ref = c_ref - p_ref
                v_cam_ref /= np.maximum(1e-6, np.linalg.norm(v_cam_ref, axis=1, keepdims=True))
                cos_ref = np.clip(np.sum(n_proxy * v_cam_ref, axis=1), 0.15, 1.0)
                w_mean = np.clip(w_cell / np.maximum(ck_p, 1.0), 0.03, 1.0)
                w_ref_base = np.sqrt(ck_p) * w_mean * (cos_ref ** 2)

                kq = min(max(24, int(quad_k if p_stride == 1 else min(quad_k, 72))), n_ref)
                ref_n_out = n_proxy.copy()
                p_t1 = np.zeros_like(p_ref)
                p_t2 = np.zeros_like(p_ref)
                p_coef = np.zeros((n_ref, 6), dtype=np.float64)
                p_valid = np.zeros(n_ref, dtype=bool)
                for st_i in range(0, n_ref, 12000):
                    en_i = min(n_ref, st_i + 12000)
                    qp = p_ref[st_i:en_i]
                    qn = n_proxy[st_i:en_i]
                    dists, idx_nb = tree.query(qp, k=kq, distance_upper_bound=r_m, workers=workers)
                    valid = (idx_nb < n_ref) & np.isfinite(dists)
                    ok = valid.sum(axis=1) >= 10
                    if not np.any(ok):
                        continue
                    vi = np.nonzero(ok)[0]
                    safe_i = np.where(valid[vi], idx_nb[vi], 0)
                    nb_p = p_ref[safe_i]
                    nb_n = n_proxy[safe_i]
                    dp = nb_p - qp[vi, None, :]
                    dh = np.sum(dp * qn[vi, None, :], axis=2)
                    dn2 = np.sum((nb_n - qn[vi, None, :]) ** 2, axis=2)
                    w = np.where(
                        valid[vi],
                        np.exp(
                            -0.5 * (np.minimum(dists[vi], r_m) ** 2) / sig_s2
                            - 0.5 * (dh * dh) / sig_d2
                            - 0.5 * dn2 / sig_n2
                        )
                        * w_ref_base[safe_i],
                        0.0,
                    )
                    wsum = w.sum(axis=1)
                    good = wsum > 1e-6
                    if not np.any(good):
                        continue
                    gi = vi[good]
                    wg = w[good]
                    dpg = dp[good]
                    qng = qn[gi]
                    ref = np.where(
                        (np.abs(qng[:, 2]) < 0.9)[:, None],
                        np.array([0.0, 0.0, 1.0]),
                        np.array([1.0, 0.0, 0.0]),
                    )
                    t1 = np.cross(qng, ref)
                    t1 /= np.maximum(1e-9, np.linalg.norm(t1, axis=1, keepdims=True))
                    t2 = np.cross(qng, t1)
                    ul = (np.sum(dpg * t1[:, None, :], axis=2) * 1000.0) * inv_u_scale
                    vl = (np.sum(dpg * t2[:, None, :], axis=2) * 1000.0) * inv_u_scale
                    hl = np.sum(dpg * qng[:, None, :], axis=2) * 1000.0
                    B = np.stack([np.ones_like(ul), ul, vl, ul * ul, ul * vl, vl * vl], axis=2)
                    Bw = B * wg[:, :, None]
                    ATA = np.einsum("vki,vkj->vij", Bw, B)
                    reg = reg_diag * wsum[good][:, None, None] + reg_eps
                    ATy = np.einsum("vki,vk->vi", Bw, hl)
                    coef = np.linalg.solve(ATA + reg, ATy[:, :, None])[:, :, 0]
                    # Direct curvature-to-noise shrinkage (independent of correlated proxy cell count):
                    # compares weighted RMS improvement of quadratic vs planar fit against local surface
                    # noise & a small scale floor (`0.035 * flat_snr` mm). Flat faces with ~0.04-0.06mm
                    # orange-peel bumps shrink cleanly to planar (`alpha_q=0`), while real curved features,
                    # grooves, and seams keep full quadratic fidelity.
                    if flat_snr > 0.01:
                        coef_lin = np.linalg.solve(
                            ATA[:, :3, :3] + reg[:, :3, :3],
                            ATy[:, :3, None],
                        )[:, :, 0]
                        h_q = np.einsum("vki,vi->vk", B, coef)
                        h_l = np.einsum("vki,vi->vk", B[:, :, :3], coef_lin)
                        wsg_v = wsum[good]
                        rss_q = np.sum(wg * ((hl - h_q) ** 2), axis=1) / wsg_v
                        rss_l = np.sum(wg * ((hl - h_l) ** 2), axis=1) / wsg_v
                        gain_mm = np.sqrt(np.maximum(0.0, rss_l - rss_q))
                        noise_mm = np.sqrt(np.maximum(rss_q, 0.0025))
                        snr_curv = gain_mm / np.maximum(noise_mm, 0.05)
                        thr_snr = 0.45 * flat_snr
                        thr_mm = 0.040 * flat_snr
                        s_ratio = np.minimum(snr_curv / max(thr_snr, 1e-4), gain_mm / max(thr_mm, 1e-4))
                        alpha_q = np.clip((s_ratio * s_ratio - 1.0) / np.maximum(s_ratio * s_ratio, 1e-6), 0.0, 1.0)
                        coef_l6 = np.zeros_like(coef)
                        coef_l6[:, :3] = coef_lin
                        coef = (1.0 - alpha_q[:, None]) * coef_l6 + alpha_q[:, None] * coef
                    nq = qng - (coef[:, 1:2] * inv_u_scale) * t1 - (coef[:, 2:3] * inv_u_scale) * t2
                    nq /= np.maximum(1e-9, np.linalg.norm(nq, axis=1, keepdims=True))
                    idx_g = st_i + gi
                    p_t1[idx_g] = t1
                    p_t2[idx_g] = t2
                    p_coef[idx_g] = coef
                    p_valid[idx_g] = True
                    ref_n_out[idx_g] = nq

                ok_pt = p_valid[inv_p]
                if do_shift and np.any(ok_pt):
                    inv_ok = inv_p[ok_pt]
                    dp_pt = pts[ok_pt] - p_ref[inv_ok]
                    t1_pt = p_t1[inv_ok]
                    t2_pt = p_t2[inv_ok]
                    n_pt = n_proxy[inv_ok]
                    c_pt = p_coef[inv_ok]
                    u_pt = (np.sum(dp_pt * t1_pt, axis=1) * 1000.0) * inv_u_scale
                    v_pt = (np.sum(dp_pt * t2_pt, axis=1) * 1000.0) * inv_u_scale
                    h_pt = np.sum(dp_pt * n_pt, axis=1) * 1000.0
                    h_surf = (
                        c_pt[:, 0]
                        + c_pt[:, 1] * u_pt
                        + c_pt[:, 2] * v_pt
                        + c_pt[:, 3] * u_pt * u_pt
                        + c_pt[:, 4] * u_pt * v_pt
                        + c_pt[:, 5] * v_pt * v_pt
                    )
                    s_n = (h_surf - h_pt) * 1e-3
                    den = np.sum(n_pt * ray_dir[ok_pt], axis=1)
                    safe_den = np.where(np.abs(den) >= 0.35, den, -1.0)
                    t_ray = np.where(np.abs(den) >= 0.35, s_n / safe_den, 0.0)
                    t_ray = np.clip(t_ray, -max_shift_m, max_shift_m)
                    pts[ok_pt] = pts[ok_pt] + t_ray[:, None] * ray_dir[ok_pt]
                    # Residual perpendicular distance (mm) remaining off the fitted MLS surface after shift!
                    if p_i == eff_passes - 1:
                        rem_n_mm = np.abs(s_n - t_ray * den) * 1000.0
                        surf_off_mm[:] = 2.5  # points without valid surface fit default to high offset
                        surf_off_mm[ok_pt] = rem_n_mm
                elif p_i == eff_passes - 1:
                    surf_off_mm[:] = 0.0
                if record_n and out_nrm is not None:
                    out_nrm[:] = ref_n_out[inv_p]
        else:
            sig_s2 = (0.50 * r_m) ** 2
            chunk_sz = 40_000
            proxy_mm = float(np.clip(float(mls_radius_mm) / 4.5, 0.22, 0.45))
            inv_proxy = 1000.0 / proxy_mm
            r_n = min(0.0015, max(0.0009, 0.80 * r_m))
            for p_i in range(eff_passes):
                do_shift = p_i < passes
                record_n = need_normals and (p_i == eff_passes - 1)
                ijk_p = np.floor(pts * inv_proxy).astype(np.int64)
                ijk_pr = ijk_p - ijk_p.min(axis=0)
                sy_p = int(ijk_pr[:, 1].max()) + 2
                sz_p = int(ijk_pr[:, 2].max()) + 2
                keys_p = (ijk_pr[:, 0] * sy_p + ijk_pr[:, 1]) * sz_p + ijk_pr[:, 2]
                _, inv_p, cnts_p = np.unique(keys_p, return_inverse=True, return_counts=True)
                ck_p = cnts_p.astype(np.float64)
                w_cell = np.bincount(inv_p, weights=w_pt)
                w_safe = np.maximum(w_cell, 1e-9)
                p_ref = np.column_stack([
                    np.bincount(inv_p, weights=pts[:, 0] * w_pt) / w_safe,
                    np.bincount(inv_p, weights=pts[:, 1] * w_pt) / w_safe,
                    np.bincount(inv_p, weights=pts[:, 2] * w_pt) / w_safe,
                ])
                c_ref = np.column_stack([
                    np.bincount(inv_p, weights=cams[:, 0] * w_pt) / w_safe,
                    np.bincount(inv_p, weights=cams[:, 1] * w_pt) / w_safe,
                    np.bincount(inv_p, weights=cams[:, 2] * w_pt) / w_safe,
                ])

                # Estimate tight local proxy normals on `r_n` so corners/grooves don't blur normals.
                n_ref = len(p_ref)
                tree = cKDTree(p_ref)
                dn, inb_n = tree.query(p_ref, k=min(24, n_ref), distance_upper_bound=r_n, workers=workers)
                vn = (inb_n < n_ref) & np.isfinite(dn)
                safe_in = np.where(vn, inb_n, 0)
                nb_n_p = p_ref[safe_in]
                wn_sp = np.where(
                    vn,
                    np.exp(-0.5 * (np.minimum(dn, r_n) ** 2) / ((0.55 * r_n) ** 2)) * np.sqrt(w_safe[safe_in]),
                    0.0,
                )
                wnsum = np.maximum(wn_sp.sum(axis=1, keepdims=True), 1e-12)
                mu_n = (nb_n_p * wn_sp[:, :, None]).sum(axis=1) / wnsum
                df_n = nb_n_p - mu_n[:, None, :]
                cov_n = np.einsum("mk,mki,mkj->mij", wn_sp, df_n, df_n) / wnsum[:, :, None]
                _, ev_n = np.linalg.eigh(cov_n)
                n_proxy = ev_n[:, :, 0]
                flip_n = np.sum(n_proxy * (c_ref - p_ref), axis=1) < 0.0
                n_proxy[flip_n] *= -1.0

                v_cam_ref = c_ref - p_ref
                v_cam_ref /= np.maximum(1e-6, np.linalg.norm(v_cam_ref, axis=1, keepdims=True))
                cos_ref = np.clip(np.sum(n_proxy * v_cam_ref, axis=1), 0.15, 1.0)
                w_mean = np.clip(w_cell / np.maximum(ck_p, 1.0), 0.03, 1.0)
                w_ref_base = np.sqrt(ck_p) * w_mean * (cos_ref ** 2)

                k_q = min(48, n_ref)
                pts_next = pts.copy() if do_shift else pts
                for start in range(0, len(pts), chunk_sz):
                    end = min(len(pts), start + chunk_sz)
                    q_pts = pts[start:end]
                    q_n = n_proxy[inv_p[start:end]]
                    q_ray = ray_dir[start:end]
                    dists, idx_nb = tree.query(q_pts, k=k_q, distance_upper_bound=r_m, workers=workers)
                    valid = (idx_nb < n_ref) & np.isfinite(dists)
                    ok = valid.sum(axis=1) >= 6
                    if not np.any(ok):
                        continue
                    vi = np.nonzero(ok)[0]
                    safe_idx = np.where(valid[vi], idx_nb[vi], 0)
                    nb_pts = p_ref[safe_idx]
                    nb_nrm = n_proxy[safe_idx]
                    dp = nb_pts - q_pts[vi, None, :]
                    dh = np.sum(dp * q_n[vi, None, :], axis=2)
                    dn2 = np.sum((nb_nrm - q_n[vi, None, :]) ** 2, axis=2)
                    w_sp = np.exp(-0.5 * (np.minimum(dists[vi], r_m) ** 2) / sig_s2)
                    w_dh = np.exp(-0.5 * (dh * dh) / sig_d2)
                    w_nr = np.exp(-0.5 * dn2 / sig_n2)
                    w = np.where(valid[vi], w_sp * w_dh * w_nr * w_ref_base[safe_idx], 0.0)
                    wsum = w.sum(axis=1)
                    good = wsum > 1e-6
                    if not np.any(good):
                        continue
                    gi = vi[good]
                    wg = w[good]
                    wsg = wsum[good]
                    nb_g = nb_pts[good]
                    mu_r = (nb_g * wg[:, :, None]).sum(axis=1) / wsg[:, None]
                    df_r = nb_g - mu_r[:, None, :]
                    cov_r = np.einsum("vk,vki,vkj->vij", wg, df_r, df_r) / wsg[:, None, None]
                    _, ev_r = np.linalg.eigh(cov_r)
                    n_r = ev_r[:, :, 0]
                    fl = np.sum(n_r * q_n[gi], axis=1) < 0.0
                    n_r[fl] *= -1.0
                    if record_n and out_nrm is not None:
                        out_nrm[start + gi] = n_r
                    if do_shift:
                        s_n = np.sum(n_r * (mu_r - q_pts[gi]), axis=1)
                        denom = np.sum(n_r * q_ray[gi], axis=1)
                        safe_den = np.where(np.abs(denom) >= 0.35, denom, -1.0)
                        t_ray = np.where(np.abs(denom) >= 0.35, s_n / safe_den, 0.0)
                        t_ray = np.clip(t_ray, -max_shift_m, max_shift_m)
                        pts_next[start + gi] = q_pts[gi] + t_ray[:, None] * q_ray[gi]
                if do_shift:
                    pts = pts_next

    # 3b. Compute perpendicular surface-normal offset & 3D support (`[eff_off_mm, local_nb]`)
    #     for safe floater dust culling: measuring perpendicular distance `|dot(p - p_core, n_core)|`
    #     to multi-hit core surface cells keeps 98%+ of real sparse walls/corners while cleanly
    #     removing floating grazing-angle dust specks hovering above a surface.
    sdist_arr: Optional[np.ndarray] = None
    floaters_dropped = 0
    if has_kdtree and (fcull_mm > 0.01 or out_sdist_f32_path is not None) and len(pts) > 64:
        inv_fc = 1000.0 / (0.35 if hi_res_detail else 0.50)
        ijk_f = np.floor(pts * inv_fc).astype(np.int64)
        ijk_fr = ijk_f - ijk_f.min(axis=0)
        sy_f = int(ijk_fr[:, 1].max()) + 2
        sz_f = int(ijk_fr[:, 2].max()) + 2
        keys_f = (ijk_fr[:, 0] * sy_f + ijk_fr[:, 1]) * sz_f + ijk_fr[:, 2]
        _, inv_f, cnts_f = np.unique(keys_f, return_inverse=True, return_counts=True)
        ck_f = cnts_f.astype(np.float64)
        c_pts = np.column_stack([
            np.bincount(inv_f, weights=pts[:, 0]) / ck_f,
            np.bincount(inv_f, weights=pts[:, 1]) / ck_f,
            np.bincount(inv_f, weights=pts[:, 2]) / ck_f,
        ])
        if out_nrm is not None:
            c_nrm = np.column_stack([
                np.bincount(inv_f, weights=out_nrm[:, 0]) / ck_f,
                np.bincount(inv_f, weights=out_nrm[:, 1]) / ck_f,
                np.bincount(inv_f, weights=out_nrm[:, 2]) / ck_f,
            ])
            cn_len = np.linalg.norm(c_nrm, axis=1, keepdims=True)
            c_nrm = np.where(cn_len > 1e-4, c_nrm / np.maximum(cn_len, 1e-6), np.array([0.0, 0.0, 1.0]))
        else:
            c_nrm = None

        dense_min = 2 if (vox_mm > 0.01 or p_stride > 1) else 4
        dense_mask = cnts_f >= dense_min
        if int(np.count_nonzero(dense_mask)) >= 32:
            dp_core = c_pts[dense_mask]
            tree_dn = cKDTree(dp_core)
            d3_m, ix_dn = tree_dn.query(pts, k=1, workers=workers)
            d3_mm = d3_m * 1000.0
            if c_nrm is not None:
                dn_core = c_nrm[dense_mask]
                perp_mm = np.abs(np.sum((pts - dp_core[ix_dn]) * dn_core[ix_dn], axis=1)) * 1000.0
                # Also catch far isolated 3D floaters (> 1.8 mm standard / > 1.25 mm 12 MP from core).
                eff_off_mm = np.maximum(perp_mm, np.maximum(0.0, d3_mm - (0.8 if hi_res_detail else 1.2)))
            else:
                eff_off_mm = d3_mm
        else:
            eff_off_mm = np.zeros(len(pts), dtype=np.float64)

        sdist_arr = np.column_stack([eff_off_mm, ck_f[inv_f]]).astype(np.float32)

        if fcull_mm > 0.01:
            keep_fl = eff_off_mm <= fcull_mm
            if int(np.count_nonzero(keep_fl)) >= max(200, len(pts) // 2):
                floaters_dropped = int(len(pts) - np.count_nonzero(keep_fl))
                pts = pts[keep_fl]
                cams = cams[keep_fl]
                if out_nrm is not None:
                    out_nrm = out_nrm[keep_fl]
                sdist_arr = sdist_arr[keep_fl]

    # 4. Uniform Visual-BA SSS outward compensation (ZERO `q8` intensity striping!).
    # When `sss_wall_only` is False (default), shifts walls AND top uniformly outward along surface
    # normals while guarding downward-facing normals (`out_nrm.z >= -0.2`) so nothing pushes into the desk.
    sss_mm_clamped = float(np.clip(float(sss_comp_mm), 0.0, 0.50))
    if sss_mm_clamped > 0.01 and out_nrm is not None:
        has_n = np.linalg.norm(out_nrm, axis=1) > 0.5
        if sss_wall_only:
            sss_w = np.clip((0.65 - np.abs(out_nrm[:, 2])) / 0.35, 0.0, 1.0) * has_n
        else:
            sss_w = np.where(has_n & (out_nrm[:, 2] >= -0.2), 1.0, 0.0)
        pts = pts + (sss_w * (sss_mm_clamped * 1e-3))[:, None] * out_nrm

    out_xyz_f32_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_x = out_xyz_f32_path.with_suffix(".f32.tmp")
    tmp_c = out_cam_f32_path.with_suffix(".f32.tmp")
    np.ascontiguousarray(pts, dtype=np.float32).tofile(str(tmp_x))
    np.ascontiguousarray(cams, dtype=np.float32).tofile(str(tmp_c))
    os.replace(tmp_x, out_xyz_f32_path)
    os.replace(tmp_c, out_cam_f32_path)
    if out_nrm_f32_path is not None:
        nrm_out = out_nrm if out_nrm is not None else np.zeros((len(pts), 3), dtype=np.float32)
        tmp_n = out_nrm_f32_path.with_suffix(".f32.tmp")
        np.ascontiguousarray(nrm_out, dtype=np.float32).tofile(str(tmp_n))
        os.replace(tmp_n, out_nrm_f32_path)
    if out_sdist_f32_path is not None:
        sd_out = sdist_arr if sdist_arr is not None else np.zeros((len(pts), 2), dtype=np.float32)
        tmp_s = out_sdist_f32_path.with_suffix(".f32.tmp")
        np.ascontiguousarray(sd_out, dtype=np.float32).tofile(str(tmp_s))
        os.replace(tmp_s, out_sdist_f32_path)

    return {
        "denoiser": (
            "1d_stripe_bitmask_multiscale_irls"
            if used_bitmask_ms
            else ("1d_stripe_quad_mls_ray" if quad_mls else "1d_stripe_rimls_ray_smart_albedo")
        ),
        "quad_mls": bool(quad_mls),
        "quad_flat_snr": round(flat_snr, 2),
        "floater_cull_mm": round(fcull_mm, 2),
        "floaters_dropped": int(floaters_dropped),
        "preview_stride": int(p_stride),
        "input_points": int(n_in),
        "q_edge_dropped": int(q_edge_dropped),
        "after_voxel_points": int(after_vox),
        "output_points": int(len(pts)),
        "effective_min_hits": int(eff_hits),
        "sor_dropped": int(sor_dropped),
        "stripe_1d_applied": bool(stripe_1d_applied),
        "albedo_bridged": int(albedo_weighted_pts),
        "bilateral_sigma_d_mm": round(sig_d_mm, 3),
        "bilateral_sigma_n_deg": round(sig_n_deg, 1),
        "sss_comp_mm": round(sss_mm_clamped, 3),
        "sss_wall_only": bool(sss_wall_only),
        "mls_passes": int(passes if has_kdtree else 0),
        "mls_radius_mm": round(float(mls_radius_mm), 2),
        "frame_quality_used": bool(wf_arr is not None),
        "clean_ms": round((time.time() - t0) * 1000.0, 1),
    }


def apply_cloud_post_sss_cull(
    base_xyz_f32_path: Path,
    base_cam_f32_path: Path,
    base_nrm_f32_path: Path,
    base_sdist_f32_path: Optional[Path],
    out_xyz_f32_path: Path,
    out_cam_f32_path: Path,
    sss_comp_mm: float = 0.0,
    sss_wall_only: bool = False,
    floater_cull_mm: float = 0.0,
) -> Dict[str, Any]:
    """
    Instant Level-2 point-cloud post-stage (~40-80 ms): applies density-gated floater dust cull
    and uniform outward Visual-BA SSS compensation onto cached post-MLS base arrays without
    re-running KDTree/QuadMLS.
    """
    t0 = time.time()
    pts = np.fromfile(str(base_xyz_f32_path), dtype=np.float32).reshape(-1, 3).astype(np.float64)
    cams = np.fromfile(str(base_cam_f32_path), dtype=np.float32).reshape(-1, 3).astype(np.float64)
    n_in = min(len(pts), len(cams))
    pts = pts[:n_in]
    cams = cams[:n_in]
    nrm: Optional[np.ndarray] = None
    if base_nrm_f32_path.is_file():
        raw_n = np.fromfile(str(base_nrm_f32_path), dtype=np.float32)
        if raw_n.size // 3 >= n_in:
            nrm = raw_n[: n_in * 3].reshape(n_in, 3).astype(np.float64)

    fcull_mm = max(0.0, min(5.0, float(floater_cull_mm)))
    floaters_dropped = 0
    if fcull_mm > 0.01 and base_sdist_f32_path is not None and base_sdist_f32_path.is_file():
        raw_sd = np.fromfile(str(base_sdist_f32_path), dtype=np.float32)
        if raw_sd.size // 2 >= n_in:
            sd = raw_sd[: n_in * 2].reshape(n_in, 2)
            keep = sd[:, 0] <= fcull_mm
            if int(np.count_nonzero(keep)) >= max(200, n_in // 2):
                floaters_dropped = int(n_in - np.count_nonzero(keep))
                pts = pts[keep]
                cams = cams[keep]
                if nrm is not None:
                    nrm = nrm[keep]

    sss_mm_clamped = float(np.clip(float(sss_comp_mm), 0.0, 0.50))
    if sss_mm_clamped > 0.01 and nrm is not None:
        has_n = np.linalg.norm(nrm, axis=1) > 0.5
        if sss_wall_only:
            sss_w = np.clip((0.65 - np.abs(nrm[:, 2])) / 0.35, 0.0, 1.0) * has_n
        else:
            sss_w = np.where(has_n & (nrm[:, 2] >= -0.2), 1.0, 0.0)
        pts = pts + (sss_w * (sss_mm_clamped * 1e-3))[:, None] * nrm

    out_xyz_f32_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_x = out_xyz_f32_path.with_suffix(".f32.tmp")
    tmp_c = out_cam_f32_path.with_suffix(".f32.tmp")
    np.ascontiguousarray(pts, dtype=np.float32).tofile(str(tmp_x))
    np.ascontiguousarray(cams, dtype=np.float32).tofile(str(tmp_c))
    os.replace(tmp_x, out_xyz_f32_path)
    os.replace(tmp_c, out_cam_f32_path)

    return {
        "input_points": int(n_in),
        "output_points": int(len(pts)),
        "floaters_dropped": int(floaters_dropped),
        "floater_cull_mm": round(fcull_mm, 2),
        "sss_comp_mm": round(sss_mm_clamped, 3),
        "sss_wall_only": bool(sss_wall_only),
        "post_ms": round((time.time() - t0) * 1000.0, 1),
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


# ==============================================================================
# 480 Hz IMU MAP Pose De-Teleporting & Post-P2Pl Wall-Balanced Submap Alignment
# ==============================================================================
def _so3_exp(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-10:
        return np.eye(3, dtype=np.float64)
    k = w / th
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _so3_log(R: np.ndarray) -> np.ndarray:
    tr = float(np.clip((float(np.trace(R)) - 1.0) * 0.5, -1.0, 1.0))
    th = math.acos(tr)
    if th < 1e-8:
        return np.zeros(3, dtype=np.float64)
    s = th / (2.0 * math.sin(th))
    return s * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q /= n
    if q[0] < 0.0:
        q = -q
    return q


def imu_deteleport_frames_csv(
    session_dir: Path,
    wide_to_vio_td_shift_sec: float = 0.0,
) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    """
    Fixed-interval two-sided MAP IMU pose de-teleporter (runs right after Global BA, before P2Pl).
    Uses exact camera-to-IMU extrinsics `(R_IC, t_IC)` from `vio_loop_trace.bin` and 480 Hz
    accel/gyro samples from `imu.csv` to eliminate frame-to-frame VIO jump teleports while
    strictly anchoring to Global BA poses via Huber IRLS (never open-loop extrapolates).
    Also refreshes `vel_x/y/z` and `omega_x/y/z` for accurate rolling-shutter unwarping.
    Returns `(stats_dict, deltas_6dof_or_none)`.
    """
    t0_wall = time.time()
    csv_path = session_dir / "frames.csv"
    imu_path = session_dir / "imu.csv"
    vltr_path = session_dir / "vio_loop_trace.bin"
    if not (csv_path.is_file() and imu_path.is_file() and vltr_path.is_file()):
        return {"applied": False, "reason": "missing_imu_or_trace"}, None
    if vltr_path.stat().st_size < 24 + 220 + 96:
        return {"applied": False, "reason": "trace_too_short"}, None
    try:
        import scipy.sparse as sp  # type: ignore
        import scipy.sparse.linalg as spla  # type: ignore
    except Exception:
        return {"applied": False, "reason": "scipy_unavailable"}, None

    try:
        with open(vltr_path, "rb") as f:
            f.seek(24 + 220)
            R_IC = np.array(struct.unpack("<9d", f.read(72)), dtype=np.float64).reshape(3, 3)
            t_IC = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
        if not (np.all(np.isfinite(R_IC)) and np.all(np.isfinite(t_IC))):
            return {"applied": False, "reason": "nonfinite_extrinsics"}, None
        det_r = float(np.linalg.det(R_IC))
        ortho_err = float(np.max(np.abs(R_IC.T @ R_IC - np.eye(3))))
        if det_r < 0.95 or ortho_err > 0.05 or float(np.linalg.norm(t_IC)) > 0.30:
            return {"applied": False, "reason": f"bad_extrinsics_det={det_r:.3f}"}, None

        acc_t_l: List[float] = []
        acc_v_l: List[List[float]] = []
        gyr_t_l: List[float] = []
        gyr_v_l: List[List[float]] = []
        with open(imu_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                p = line.split(",")
                if len(p) < 5:
                    continue
                tag = p[0]
                if tag == "a":
                    acc_t_l.append(int(p[1]) * 1e-9)
                    acc_v_l.append([float(p[2]), float(p[3]), float(p[4])])
                elif tag == "g":
                    gyr_t_l.append(int(p[1]) * 1e-9)
                    gyr_v_l.append([float(p[2]), float(p[3]), float(p[4])])
        if len(acc_t_l) < 200 or len(gyr_t_l) < 200:
            return {"applied": False, "reason": "insufficient_imu_samples"}, None
        acc_t = np.asarray(acc_t_l, dtype=np.float64)
        acc_v = np.asarray(acc_v_l, dtype=np.float64)
        gyr_t = np.asarray(gyr_t_l, dtype=np.float64)
        gyr_v = np.asarray(gyr_v_l, dtype=np.float64)
        ao = np.argsort(acc_t)
        acc_t, acc_v = acc_t[ao], acc_v[ao]
        go = np.argsort(gyr_t)
        gyr_t, gyr_v = gyr_t[go], gyr_v[go]

        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            rows = list(csv.reader(f))
        if len(rows) < 25:
            return {"applied": False, "reason": "too_few_frames"}, None
        hdr = rows[0]
        if "ts_ns" not in hdr or "vio_pose16" not in hdr:
            return {"applied": False, "reason": "missing_csv_cols"}, None
        i_ts = hdr.index("ts_ns")
        i_vio = hdr.index("vio_pose16")
        has_om = all(c in hdr for c in ("omega_x", "omega_y", "omega_z"))
        has_vel = all(c in hdr for c in ("vel_x", "vel_y", "vel_z"))
        if has_om:
            i_ox, i_oy, i_oz = hdr.index("omega_x"), hdr.index("omega_y"), hdr.index("omega_z")
        if has_vel:
            i_vx, i_vy, i_vz = hdr.index("vel_x"), hdr.index("vel_y"), hdr.index("vel_z")

        p_idx: List[int] = []
        ts_l: List[float] = []
        R_wcs: List[np.ndarray] = []
        p_wcs: List[np.ndarray] = []
        for ri in range(1, len(rows)):
            r = rows[ri]
            if len(r) <= max(i_ts, i_vio) or len(r[i_vio].strip()) < 20:
                continue
            m16 = np.fromstring(r[i_vio].strip(), sep=" ", dtype=np.float64)
            if m16.size != 16 or not np.all(np.isfinite(m16)):
                continue
            M = m16.reshape(4, 4)
            R_cw, t_cw = M[:3, :3], M[:3, 3]
            R_wc = R_cw.T
            p_wc = -(R_wc @ t_cw)
            p_idx.append(ri)
            ts_l.append(int(r[i_ts]) * 1e-9)
            R_wcs.append(R_wc)
            p_wcs.append(p_wc)
        N = len(ts_l)
        if N < 25:
            return {"applied": False, "reason": "too_few_posed_frames"}, None
        ts_f = np.asarray(ts_l, dtype=np.float64)
        R_ba = np.asarray(R_wcs, dtype=np.float64)
        p_ba = np.asarray(p_wcs, dtype=np.float64)

        # Estimate gyro bias and verify strong gyro-to-VIO angular velocity correlation.
        bg_samples: List[np.ndarray] = []
        w_imu_chk: List[np.ndarray] = []
        w_vio_chk: List[np.ndarray] = []
        for i in range(0, N - 12, 5):
            dt_s = ts_f[i + 10] - ts_f[i]
            if not (0.15 <= dt_s <= 0.65):
                continue
            i0 = int(np.searchsorted(gyr_t, ts_f[i]))
            i1 = int(np.searchsorted(gyr_t, ts_f[i + 10]))
            if i1 - i0 < 16:
                continue
            w_cam_vio = _so3_log(R_ba[i].T @ R_ba[i + 10]) / dt_s
            w_i_mean = gyr_v[i0:i1].mean(axis=0)
            bg_samples.append(w_i_mean - (R_IC @ w_cam_vio))
            w_imu_chk.append(R_IC.T @ w_i_mean)
            w_vio_chk.append(w_cam_vio)
        if len(bg_samples) < 8:
            return {"applied": False, "reason": "imu_clock_mismatch"}, None
        bg = np.median(np.asarray(bg_samples), axis=0)
        wi_arr = np.asarray(w_imu_chk) - (R_IC.T @ bg)[None, :]
        wv_arr = np.asarray(w_vio_chk)
        num_c = float(np.sum(wi_arr * wv_arr))
        den_c = float(np.linalg.norm(wi_arr) * np.linalg.norm(wv_arr))
        corr_g = num_c / max(den_c, 1e-12)
        if corr_g < 0.85:
            return {"applied": False, "reason": f"low_gyro_corr_{corr_g:.3f}"}, None

        # Preintegrate consecutive gyro increments between frames.
        dR_imu = [np.eye(3, dtype=np.float64)] * (N - 1)
        edge_ok = np.zeros(N - 1, dtype=bool)
        dts = np.diff(ts_f)
        for i in range(N - 1):
            if dts[i] <= 1e-4 or dts[i] > 0.25:
                continue
            i0 = int(np.searchsorted(gyr_t, ts_f[i]))
            i1 = int(np.searchsorted(gyr_t, ts_f[i + 1]))
            if i1 <= i0:
                continue
            R_inc = np.eye(3, dtype=np.float64)
            tp = ts_f[i]
            for k in range(i0, i1):
                dtk = gyr_t[k] - tp
                if dtk > 0.0:
                    R_inc = R_inc @ _so3_exp((gyr_v[k] - bg) * dtk)
                tp = gyr_t[k]
            if ts_f[i + 1] > tp:
                R_inc = R_inc @ _so3_exp((gyr_v[i1 - 1] - bg) * (ts_f[i + 1] - tp))
            dR_imu[i] = R_IC.T @ R_inc @ R_IC
            edge_ok[i] = True
        if int(np.count_nonzero(edge_ok)) < max(15, N // 3):
            return {"applied": False, "reason": "insufficient_gyro_edges"}, None

        # Stage 1: SO(3) Huber MAP rotation smoothing anchored to Global BA rotations.
        R_est = R_ba.copy()
        sig_r = math.radians(0.45)
        hub_r = math.radians(0.30)
        for _ in range(3):
            ra: List[int] = []
            ca: List[int] = []
            va: List[float] = []
            rhs: List[float] = []
            eq = 0
            for i in range(N):
                res = _so3_log(R_est[i].T @ R_ba[i])
                rn = float(np.linalg.norm(res))
                w = (1.0 if rn <= hub_r else math.sqrt(hub_r / max(rn, 1e-9))) / sig_r
                for c in range(3):
                    ra.append(eq); ca.append(3 * i + c); va.append(w); rhs.append(w * res[c]); eq += 1
            for i in range(N - 1):
                if not edge_ok[i]:
                    continue
                wg = 1.0 / (math.radians(0.020) * math.sqrt(max(0.01, float(dts[i])) / 0.03))
                err = _so3_log((R_est[i] @ dR_imu[i]).T @ R_est[i + 1])
                Ji = -dR_imu[i].T
                for r in range(3):
                    for c in range(3):
                        ra.append(eq); ca.append(3 * i + c); va.append(wg * Ji[r, c])
                    ra.append(eq); ca.append(3 * (i + 1) + r); va.append(wg); rhs.append(-wg * err[r]); eq += 1
            A = sp.csc_matrix((va, (ra, ca)), shape=(eq, 3 * N))
            dx = spla.spsolve((A.T @ A).tocsc(), A.T @ np.asarray(rhs, dtype=np.float64))
            if not np.all(np.isfinite(dx)):
                return {"applied": False, "reason": "so3_solve_failed"}, None
            for i in range(N):
                R_est[i] = R_est[i] @ _so3_exp(dx[3 * i: 3 * i + 3])

        # Stage 2: World-frame accel bias + gravity solve, then Huber MAP position de-teleporting.
        R_WI = np.einsum("nij,kj->nik", R_est, R_IC)
        a_f = np.zeros((N, 3), dtype=np.float64)
        av = np.zeros(N, dtype=bool)
        for i in range(N):
            i0 = int(np.searchsorted(acc_t, ts_f[i] - 0.015))
            i1 = int(np.searchsorted(acc_t, ts_f[i] + 0.015))
            if i1 > i0:
                a_f[i] = acc_v[i0:i1].mean(axis=0)
                av[i] = True
        if int(np.count_nonzero(av)) < max(15, N // 3):
            return {"applied": False, "reason": "insufficient_accel_samples"}, None
        Mgb = np.vstack([np.hstack([R_WI[i], np.eye(3)]) for i in range(0, N, 2) if av[i]])
        ygb = np.concatenate([R_WI[i] @ a_f[i] for i in range(0, N, 2) if av[i]])
        sgb, _, _, _ = np.linalg.lstsq(Mgb, ygb, rcond=None)
        g_norm = float(np.linalg.norm(sgb[3:6]))
        if not (8.5 <= g_norm <= 11.2):
            return {"applied": False, "reason": f"bad_gravity_{g_norm:.2f}"}, None
        a_W = np.einsum("nij,nj->ni", R_WI, a_f - sgb[:3][None, :]) - sgb[3:6][None, :]
        lev = np.einsum("nij,j->ni", R_WI, t_IC)
        pI_ba = p_ba - lev

        kr: List[int] = []
        kc: List[int] = []
        kv: List[float] = []
        arhs: List[np.ndarray] = []
        keq = 0
        for i in range(1, N - 1):
            dtm = float(ts_f[i] - ts_f[i - 1])
            dtp = float(ts_f[i + 1] - ts_f[i])
            if dtm <= 1e-4 or dtp <= 1e-4 or dtm > 0.15 or dtp > 0.15 or not av[i]:
                continue
            dtb = 0.5 * (dtm + dtp)
            wk = 1.0 / max(0.00008, 0.18 * dtb * dtb)
            cm, cp = dtb / dtm, dtb / dtp
            kr.extend([keq, keq, keq])
            kc.extend([i - 1, i, i + 1])
            kv.extend([wk * cm, -wk * (cm + cp), wk * cp])
            arhs.append(wk * (dtb * dtb) * a_W[i])
            keq += 1
        if keq < 10:
            return {"applied": False, "reason": "insufficient_kinematic_edges"}, None

        Km = sp.csc_matrix((kv, (kr, kc)), shape=(keq, N))
        KtK = (Km.T @ Km).tocsc()
        KtA = Km.T @ np.asarray(arhs, dtype=np.float64)
        pI = pI_ba.copy()
        for _ in range(4):
            rp = np.linalg.norm(pI - pI_ba, axis=1)
            wd_w = np.where(rp <= 0.0005, 1.0, 0.0005 / np.maximum(rp, 1e-9)) / (0.0012 ** 2)
            pI = spla.spsolve(KtK + sp.diags(wd_w, format="csc"), KtA + wd_w[:, None] * pI_ba)
        if not np.all(np.isfinite(pI)):
            return {"applied": False, "reason": "pos_solve_failed"}, None
        p_est = pI + lev

        # Safety sanity check on pose deltas before committing to frames.csv.
        pos_diff_mm = np.linalg.norm(p_est - p_ba, axis=1) * 1000.0
        med_sh = float(np.median(pos_diff_mm))
        max_sh = float(np.max(pos_diff_mm))
        rot_diff_deg = np.array([
            math.degrees(float(np.linalg.norm(_so3_log(R_est[i] @ R_ba[i].T)))) for i in range(N)
        ])
        med_rot = float(np.median(rot_diff_deg))
        max_rot = float(np.max(rot_diff_deg))
        if med_sh > 6.0 or max_sh > 35.0 or med_rot > 2.0:
            return {
                "applied": False,
                "reason": f"delta_out_of_bounds_med={med_sh:.2f}mm_max={max_sh:.2f}mm",
            }, None

        # Count raw jumps > 0.5 mm eliminated.
        dp_raw = np.linalg.norm(np.diff(p_ba, axis=0), axis=1)
        dp_est = np.linalg.norm(np.diff(p_est, axis=0), axis=1)
        jumps_before = int(np.count_nonzero(np.abs(dp_raw - dp_est) > 0.0005))

        vel_W = np.gradient(p_est, ts_f, axis=0)
        deltas_out = np.empty((N, 8), dtype=np.float64)
        for k, ri in enumerate(p_idx):
            R_cw = R_est[k].T
            t_cw = -(R_cw @ p_est[k])
            m16 = np.eye(4, dtype=np.float64)
            m16[:3, :3] = R_cw
            m16[:3, 3] = t_cw
            rows[ri][i_vio] = " ".join(f"{x:.9g}" for x in m16.ravel())
            if has_vel:
                vc = R_cw @ vel_W[k]
                rows[ri][i_vx] = f"{vc[0]:.5f}"
                rows[ri][i_vy] = f"{vc[1]:.5f}"
                rows[ri][i_vz] = f"{vc[2]:.5f}"
            if has_om:
                ig0 = int(np.searchsorted(gyr_t, ts_f[k] - 0.010))
                ig1 = int(np.searchsorted(gyr_t, ts_f[k] + 0.010))
                if ig1 > ig0:
                    oc = R_IC.T @ (gyr_v[ig0:ig1].mean(axis=0) - bg)
                    rows[ri][i_ox] = f"{oc[0]:.5f}"
                    rows[ri][i_oy] = f"{oc[1]:.5f}"
                    rows[ri][i_oz] = f"{oc[2]:.5f}"
            R_res = R_est[k] @ R_ba[k].T
            dt_res = p_est[k] - (R_res @ p_ba[k])
            q_res = _rotmat_to_quat(R_res)
            deltas_out[k, 0] = ts_f[k] + float(wide_to_vio_td_shift_sec)
            deltas_out[k, 1:5] = q_res
            deltas_out[k, 5:8] = dt_res

        tmp_csv = csv_path.with_suffix(".csv.tmp")
        with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        os.replace(tmp_csv, csv_path)

        stats = {
            "applied": True,
            "frames": N,
            "gyro_corr": round(corr_g, 4),
            "gravity_mps2": round(g_norm, 3),
            "jumps_gt_0p5mm_fixed": jumps_before,
            "med_shift_mm": round(med_sh, 3),
            "max_shift_mm": round(max_sh, 3),
            "max_rot_deg": round(max_rot, 3),
            "elapsed_s": round(time.time() - t0_wall, 2),
        }
        return stats, deltas_out
    except Exception as e:
        return {"applied": False, "reason": f"exception:{e}"}, None

def align_sweeps_post_p2pl_submap(
    session_dir: Path,
    override_plane_4: Optional[Sequence[float]] = None,
    scan_box_aabb6: Optional[Sequence[float]] = None,
    wide_to_vio_td_shift_sec: float = 0.0,
    prefer_cnn_laser: bool = False,
    num_threads: int = 8,
    hi_res_laser: bool = False,
) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    """
    Post-P2Pl Wall-Balanced Per-Sweep 6-DoF Rigid Submap Alignment (`S2`).
    Rebalances vertical object-wall surfels (`|n_z| < 0.72`) against horizontal desk surfels
    (which otherwise outnumber object walls 15-25:1 and provide zero horizontal X/Y constraint),
    then runs a coarse-to-fine Cauchy (`3.0 -> 0.4 mm`) 6-DoF joint sweep solve anchored with a
    soft BA pose/gravity prior so tangential nullspaces stay locked.
    Strictly gates acceptance on measurable wall-surfel alignment improvement.
    """
    t0_wall = time.time()
    csv_path = session_dir / "frames.csv"
    las_dir = session_dir / ("laser_cnn" if (prefer_cnn_laser and (session_dir / "laser_cnn").is_dir()) else "laser")
    if not (csv_path.is_file() and las_dir.is_dir()):
        return {"applied": False, "reason": "missing_frames_or_laser"}, None
    try:
        from scipy.spatial import cKDTree  # type: ignore
    except Exception:
        return {"applied": False, "reason": "scipy_unavailable"}, None

    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            rows = list(csv.reader(f))
        if len(rows) < 30:
            return {"applied": False, "reason": "too_few_frames"}, None
        hdr = rows[0]
        if not all(c in hdr for c in ("frame", "ts_ns", "vio_pose16")):
            return {"applied": False, "reason": "missing_csv_cols"}, None
        i_fr, i_ts, i_vio = hdr.index("frame"), hdr.index("ts_ns"), hdr.index("vio_pose16")
        rs_req = ("fy", "cy", "skew_s", "omega_x", "omega_y", "omega_z", "vel_x", "vel_y", "vel_z")
        rs_cols = [hdr.index(c) for c in rs_req] if all(c in hdr for c in rs_req) else None
        info_src_h = 0
        if rs_cols is not None:
            inf_p = session_dir / "laser_img" / "info.json"
            if inf_p.is_file():
                try:
                    info_src_h = int(json.loads(inf_p.read_text()).get("src_h", 0) or 0)
                except Exception:
                    info_src_h = 0

        p_idx: List[int] = []
        frs: List[int] = []
        ts_l: List[float] = []
        R_wcs_l: List[np.ndarray] = []
        p_wcs_l: List[np.ndarray] = []
        rs_l: List[Optional[Dict[str, Any]]] = []
        for ri in range(1, len(rows)):
            r = rows[ri]
            if len(r) <= max(i_fr, i_ts, i_vio) or len(r[i_vio].strip()) < 20:
                continue
            m16 = np.fromstring(r[i_vio].strip(), sep=" ", dtype=np.float64)
            if m16.size != 16 or not np.all(np.isfinite(m16)):
                continue
            M = m16.reshape(4, 4)
            R_cw, t_cw = M[:3, :3], M[:3, 3]
            R_wc = R_cw.T
            p_wc = -(R_wc @ t_cw)
            rs_info = None
            if rs_cols is not None and len(r) > max(rs_cols):
                try:
                    rf = [float(r[ci]) for ci in rs_cols]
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
            p_idx.append(ri)
            frs.append(int(r[i_fr]))
            ts_l.append(int(r[i_ts]) * 1e-9)
            R_wcs_l.append(R_wc)
            p_wcs_l.append(p_wc)
            rs_l.append(rs_info)
        N = len(ts_l)
        if N < 30:
            return {"applied": False, "reason": "too_few_posed_frames"}, None
        ts_f = np.asarray(ts_l, dtype=np.float64)
        R_wcs = np.asarray(R_wcs_l, dtype=np.float64)
        p_wcs = np.asarray(p_wcs_l, dtype=np.float64)

        # Segment trajectory into discrete ~2.0 s / 25 deg sweeps.
        sw_id = np.zeros(N, dtype=np.int32)
        cur = 0
        t0 = ts_f[0]
        R0 = R_wcs[0]
        tp = t0
        for i in range(N):
            ang = math.degrees(math.acos(float(np.clip((np.trace(R0.T @ R_wcs[i]) - 1.0) * 0.5, -1.0, 1.0))))
            if (ts_f[i] - tp) > 0.45 or (ts_f[i] - t0) > 2.0 or ang > 25.0:
                cur += 1
                t0 = ts_f[i]
                R0 = R_wcs[i]
            sw_id[i] = cur
            tp = ts_f[i]
        M_sw = cur + 1
        if M_sw < 4:
            return {"applied": False, "reason": "too_few_sweeps"}, None
        sw_t_mid = np.array([ts_f[sw_id == s].mean() for s in range(M_sw)], dtype=np.float64)
        sw_c_mid = np.array([p_wcs[sw_id == s].mean(axis=0) for s in range(M_sw)], dtype=np.float64)

        use_p4 = (
            override_plane_4 is not None
            and len(override_plane_4) == 4
            and abs(float(override_plane_4[3])) >= 15.0
        )
        pn = np.zeros(3, dtype=np.float64)
        ndm = 0.0
        if use_p4:
            pn = np.array(override_plane_4[:3], dtype=np.float64)
            pn /= max(1e-9, float(np.linalg.norm(pn)))
            ndm = -float(override_plane_4[3]) * 1e-3

        sbox = list(scan_box_aabb6) if (scan_box_aabb6 is not None and len(scan_box_aabb6) == 6) else None
        vox_m = 0.0024 if hi_res_laser else 0.0038
        inv_v = 1.0 / vox_m
        min_l1 = (vox_m * 0.14) ** 2 if hi_res_laser else 2.8e-7
        max_ev0 = 2.8e-7 if hi_res_laser else 4.5e-7

        s_pts_l: List[np.ndarray] = []
        s_nrm_l: List[np.ndarray] = []
        s_sw_l: List[int] = []
        s_ts_l: List[float] = []
        s_cnt_l: List[float] = []
        s_iswall_l: List[bool] = []
        for s in range(M_sw):
            f_ids = np.nonzero(sw_id == s)[0]
            pl: List[np.ndarray] = []
            cl: List[np.ndarray] = []
            fl: List[np.ndarray] = []
            for idx in f_ids:
                lf = las_dir / f"f{frs[idx]:05d}.f32"
                if not lf.is_file():
                    continue
                raw_p = np.fromfile(str(lf), dtype=np.float32)
                n_pc = raw_p.size // 3
                if n_pc < 4:
                    continue
                pc = raw_p[: n_pc * 3].reshape(n_pc, 3).astype(np.float64) * 1e-3
                if use_p4:
                    rs_i = rs_l[idx]
                    p_tv, dt_row = _unwarp_rs_points(pc, rs_i)
                    rays = np.ones_like(p_tv)
                    rays[:, :2] = p_tv[:, :2] / np.maximum(p_tv[:, 2:3], 1e-6)
                    den = rays @ pn
                    ok = np.all(np.isfinite(p_tv), axis=1) & (p_tv[:, 2] > 0.05) & (den > 0.025)
                    zn = np.zeros(len(pc), dtype=np.float64)
                    zn[ok] = ndm / den[ok]
                    kp = ok & (zn >= 0.05) & (zn <= 1.8)
                    if int(np.count_nonzero(kp)) < 4:
                        continue
                    p_tv_n = rays[kp] * zn[kp, None]
                    if rs_i is not None and dt_row is not None:
                        dt_k = dt_row[kp]
                        pc = (
                            p_tv_n
                            + np.cross(rs_i["om"][None, :] * dt_k[:, None], p_tv_n)
                            + rs_i["vel"][None, :] * dt_k[:, None]
                        )
                    else:
                        pc = p_tv_n
                pw = pc @ R_wcs[idx].T + p_wcs[idx][None, :]
                if sbox is not None:
                    inb = (
                        (pw[:, 0] >= sbox[0]) & (pw[:, 0] <= sbox[3])
                        & (pw[:, 1] >= sbox[1]) & (pw[:, 1] <= sbox[4])
                        & (pw[:, 2] >= sbox[2]) & (pw[:, 2] <= sbox[5])
                    )
                    if not np.any(inb):
                        continue
                    pw = pw[inb]
                pl.append(pw)
                cl.append(np.broadcast_to(p_wcs[idx], pw.shape))
                fl.append(np.full(len(pw), int(idx), dtype=np.int32))
            if not pl:
                continue
            P = np.vstack(pl)
            C = np.vstack(cl)
            F = np.concatenate(fl)
            if len(P) < 24:
                continue
            ijk = np.floor(P * inv_v).astype(np.int64)
            ijkr = ijk - ijk.min(axis=0)
            sy = int(ijkr[:, 1].max()) + 2
            sz = int(ijkr[:, 2].max()) + 2
            keys = (ijkr[:, 0] * sy + ijkr[:, 1]) * sz + ijkr[:, 2]
            order = np.argsort(keys)
            sk = keys[order]
            splits = np.flatnonzero(np.diff(sk) != 0) + 1
            for a, b in zip(np.r_[0, splits], np.r_[splits, len(sk)]):
                ii = order[a:b]
                if len(ii) < 10 or int(F[ii].max() - F[ii].min()) < 2:
                    continue
                sub = P[ii]
                mu = sub.mean(axis=0)
                xc = sub - mu
                evals, evecs = np.linalg.eigh((xc.T @ xc) / len(ii))
                if evals[1] < min_l1 or (evals[0] / max(evals[1], 1e-12)) > 0.10 or evals[0] > max_ev0:
                    continue
                n = evecs[:, 0]
                if float(np.dot(n, C[ii].mean(axis=0) - mu)) < 0.0:
                    n = -n
                s_pts_l.append(mu)
                s_nrm_l.append(n)
                s_sw_l.append(s)
                s_ts_l.append(float(sw_t_mid[s]))
                s_cnt_l.append(min(2.0, math.sqrt(len(ii) / 10.0)))
                s_iswall_l.append(abs(float(n[2])) < 0.72)

        if len(s_pts_l) < 200:
            return {"applied": False, "reason": "too_few_surfels"}, None
        S_p0 = np.asarray(s_pts_l, dtype=np.float64)
        S_n0 = np.asarray(s_nrm_l, dtype=np.float64)
        S_sw = np.asarray(s_sw_l, dtype=np.int32)
        S_ts = np.asarray(s_ts_l, dtype=np.float64)
        S_wall = np.asarray(s_iswall_l, dtype=bool)
        n_wall = int(np.count_nonzero(S_wall))
        n_desk = int(len(S_wall) - n_wall)
        if n_wall < 150:
            return {"applied": False, "reason": f"too_few_wall_surfels_{n_wall}"}, None

        # Adaptive vertical-wall rebalance factor (caps at 15x when flat desk dominates).
        wall_boost = float(np.clip((n_desk / max(1.0, float(n_wall))) * 0.65, 2.0, 15.0))
        S_w = np.asarray(s_cnt_l, dtype=np.float64) * np.where(S_wall, wall_boost, 1.0)

        R_sw = np.broadcast_to(np.eye(3, dtype=np.float64), (M_sw, 3, 3)).copy()
        t_sw = np.zeros((M_sw, 3), dtype=np.float64)

        def _tf_surfels() -> Tuple[np.ndarray, np.ndarray]:
            arm0 = S_p0 - sw_c_mid[S_sw]
            Pc = np.einsum("nij,nj->ni", R_sw[S_sw], arm0) + sw_c_mid[S_sw] + t_sw[S_sw]
            Nc = np.einsum("nij,nj->ni", R_sw[S_sw], S_n0)
            return Pc, Nc

        workers = max(1, min(12, int(num_threads) if num_threads > 0 else (os.cpu_count() or 6)))
        if hi_res_laser:
            schedule = [
                (0.0080, 0.0028, 0.00045),
                (0.0060, 0.0014, 0.00035),
                (0.0045, 0.0007, 0.00028),
                (0.0036, 0.00042, 0.00022),
                (0.0030, 0.00030, 0.00018),
                (0.0028, 0.00025, 0.00016),
            ]
        else:
            schedule = [
                (0.0085, 0.0030, 0.00050),
                (0.0070, 0.0016, 0.00040),
                (0.0055, 0.0008, 0.00030),
                (0.0045, 0.0005, 0.00025),
                (0.0040, 0.0004, 0.00022),
                (0.0038, 0.0004, 0.00022),
            ]
        inv_pr_t2 = 1.0 / (0.0035 ** 2)
        inv_pr_r2 = 1.0 / (math.radians(1.0) ** 2)
        inv_gr_r2 = 1.0 / (math.radians(0.35) ** 2)
        inv_od_t2 = 1.0 / (0.0020 ** 2)
        inv_od_r2 = 1.0 / (math.radians(0.60) ** 2)

        def _eval_wall_desk(rad_eval: float = 0.0045) -> Tuple[float, float, int]:
            Pc, Nc = _tf_surfels()
            tr = cKDTree(Pc)
            ds, ix = tr.query(Pc, k=min(12, len(Pc)), distance_upper_bound=rad_eval, workers=workers)
            pa_l, pb_l = [], []
            nS = len(Pc)
            for kc in range(1, ix.shape[1]):
                j = ix[:, kc]
                ok = (j < nS) & np.isfinite(ds[:, kc])
                if not np.any(ok):
                    continue
                ii = np.nonzero(ok)[0]; jj = j[ii]
                ok2 = (S_ts[jj] - S_ts[ii] >= 1.8) & (np.abs(S_sw[jj] - S_sw[ii]) >= 2)
                if not np.any(ok2):
                    continue
                ii = ii[ok2]; jj = jj[ok2]
                ok3 = np.sum(Nc[ii] * Nc[jj], axis=1) >= 0.88
                if not np.any(ok3):
                    continue
                ii = ii[ok3]; jj = jj[ok3]
                nm = Nc[ii] + Nc[jj]
                nm /= np.maximum(1e-9, np.linalg.norm(nm, axis=1, keepdims=True))
                rn = np.abs(np.sum(nm * (Pc[ii] - Pc[jj]), axis=1))
                ok4 = rn <= rad_eval * 0.85
                if np.any(ok4):
                    pa_l.append(ii[ok4]); pb_l.append(jj[ok4])
            if not pa_l:
                return float("nan"), float("nan"), 0
            IA = np.concatenate(pa_l); IB = np.concatenate(pb_l)
            _, fu = np.unique(IA, return_index=True)
            IA = IA[fu]; IB = IB[fu]
            nm = Nc[IA] + Nc[IB]
            nm /= np.maximum(1e-9, np.linalg.norm(nm, axis=1, keepdims=True))
            rn = np.abs(np.sum(nm * (Pc[IA] - Pc[IB]), axis=1)) * 1000.0
            wm = S_wall[IA]
            n_wp = int(np.count_nonzero(wm))
            wmed = float(np.median(rn[wm])) if n_wp >= 20 else float("nan")
            dmed = float(np.median(rn[~wm])) if int(np.count_nonzero(~wm)) >= 20 else 0.0
            return wmed, dmed, n_wp

        wall_med_init, desk_med_init, wall_pairs_init = _eval_wall_desk(0.0045)
        if not math.isfinite(wall_med_init) or wall_pairs_init < 120:
            return {"applied": False, "reason": f"insufficient_wall_pairs_{wall_pairs_init}"}, None

        Ndim = 6 * M_sw
        for rad_m, cau_m, sig_m in schedule:
            Pc, Nc = _tf_surfels()
            tree = cKDTree(Pc)
            dists, idxs = tree.query(Pc, k=min(12, len(Pc)), distance_upper_bound=rad_m, workers=workers)
            nS = len(Pc)
            pa_l, pb_l = [], []
            for kc in range(1, idxs.shape[1]):
                j = idxs[:, kc]
                ok = (j < nS) & np.isfinite(dists[:, kc])
                if not np.any(ok):
                    continue
                ii = np.nonzero(ok)[0]; jj = j[ii]
                ok2 = (S_ts[jj] - S_ts[ii] >= 1.8) & (np.abs(S_sw[jj] - S_sw[ii]) >= 2)
                if not np.any(ok2):
                    continue
                ii = ii[ok2]; jj = jj[ok2]
                ok3 = np.sum(Nc[ii] * Nc[jj], axis=1) >= 0.88
                if not np.any(ok3):
                    continue
                ii = ii[ok3]; jj = jj[ok3]
                nm = Nc[ii] + Nc[jj]
                nm /= np.maximum(1e-9, np.linalg.norm(nm, axis=1, keepdims=True))
                rn = np.abs(np.sum(nm * (Pc[ii] - Pc[jj]), axis=1))
                ok4 = rn <= rad_m * 0.85
                if np.any(ok4):
                    pa_l.append(ii[ok4]); pb_l.append(jj[ok4])
            if not pa_l:
                break
            IA = np.concatenate(pa_l); IB = np.concatenate(pb_l)
            _, fu = np.unique(IA, return_index=True)
            IA = IA[fu]; IB = IB[fu]

            for _ in range(3):
                Pc, Nc = _tf_surfels()
                nm = Nc[IA] + Nc[IB]
                nm /= np.maximum(1e-9, np.linalg.norm(nm, axis=1, keepdims=True))
                res = np.sum(nm * (Pc[IA] - Pc[IB]), axis=1)
                w_pair = (np.minimum(S_w[IA], S_w[IB]) / (sig_m * sig_m)) / (1.0 + (res / cau_m) ** 2)

                H = np.zeros((Ndim, Ndim), dtype=np.float64)
                g = np.zeros(Ndim, dtype=np.float64)
                swA = S_sw[IA]; swB = S_sw[IB]
                armA = Pc[IA] - sw_c_mid[swA]
                armB = Pc[IB] - sw_c_mid[swB]
                JA = np.hstack([np.cross(armA, nm), nm])
                JB = -np.hstack([np.cross(armB, nm), nm])
                wJA = JA * w_pair[:, None]
                wJB = JB * w_pair[:, None]

                for s in range(M_sw):
                    ma = swA == s
                    if np.any(ma):
                        H[6 * s: 6 * s + 6, 6 * s: 6 * s + 6] += wJA[ma].T @ JA[ma]
                        g[6 * s: 6 * s + 6] += (w_pair[ma] * res[ma]) @ JA[ma]
                    mb = swB == s
                    if np.any(mb):
                        H[6 * s: 6 * s + 6, 6 * s: 6 * s + 6] += wJB[mb].T @ JB[mb]
                        g[6 * s: 6 * s + 6] += (w_pair[mb] * res[mb]) @ JB[mb]

                pair_key = swA.astype(np.int64) * M_sw + swB.astype(np.int64)
                ord_p = np.argsort(pair_key)
                spk = pair_key[ord_p]
                sp_s = np.flatnonzero(np.diff(spk) != 0) + 1
                for a_i, b_i in zip(np.r_[0, sp_s], np.r_[sp_s, len(spk)]):
                    ii = ord_p[a_i:b_i]
                    sa = int(swA[ii[0]]); sb = int(swB[ii[0]])
                    B_ab = wJA[ii].T @ JB[ii]
                    H[6 * sa: 6 * sa + 6, 6 * sb: 6 * sb + 6] += B_ab
                    H[6 * sb: 6 * sb + 6, 6 * sa: 6 * sa + 6] += B_ab.T

                for s in range(M_sw):
                    rr = _so3_log(R_sw[s])
                    H[6 * s + 0, 6 * s + 0] += inv_gr_r2; g[6 * s + 0] += inv_gr_r2 * rr[0]
                    H[6 * s + 1, 6 * s + 1] += inv_gr_r2; g[6 * s + 1] += inv_gr_r2 * rr[1]
                    H[6 * s + 2, 6 * s + 2] += inv_pr_r2; g[6 * s + 2] += inv_pr_r2 * rr[2]
                    for c in range(3):
                        H[6 * s + 3 + c, 6 * s + 3 + c] += inv_pr_t2
                        g[6 * s + 3 + c] += inv_pr_t2 * t_sw[s, c]

                for s in range(M_sw - 1):
                    if sw_t_mid[s + 1] - sw_t_mid[s] > 4.0:
                        continue
                    dr = _so3_log(R_sw[s + 1] @ R_sw[s].T)
                    dt = t_sw[s + 1] - t_sw[s]
                    for c in range(3):
                        H[6 * s + c, 6 * s + c] += inv_od_r2; H[6 * (s + 1) + c, 6 * (s + 1) + c] += inv_od_r2
                        H[6 * s + c, 6 * (s + 1) + c] -= inv_od_r2; H[6 * (s + 1) + c, 6 * s + c] -= inv_od_r2
                        g[6 * s + c] -= inv_od_r2 * dr[c]; g[6 * (s + 1) + c] += inv_od_r2 * dr[c]
                        H[6 * s + 3 + c, 6 * s + 3 + c] += inv_od_t2; H[6 * (s + 1) + 3 + c, 6 * (s + 1) + 3 + c] += inv_od_t2
                        H[6 * s + 3 + c, 6 * (s + 1) + 3 + c] -= inv_od_t2; H[6 * (s + 1) + 3 + c, 6 * s + 3 + c] -= inv_od_t2
                        g[6 * s + 3 + c] -= inv_od_t2 * dt[c]; g[6 * (s + 1) + 3 + c] += inv_od_t2 * dt[c]

                H += np.eye(Ndim, dtype=np.float64) * 1e-4
                dx = np.linalg.solve(H, -g)
                if not np.all(np.isfinite(dx)):
                    return {"applied": False, "reason": "solve_nonfinite"}, None
                for s in range(M_sw):
                    dphi = dx[6 * s: 6 * s + 3]
                    dt_s = dx[6 * s + 3: 6 * s + 6]
                    dn_r = float(np.linalg.norm(dphi))
                    dn_t = float(np.linalg.norm(dt_s))
                    if dn_r > math.radians(1.0):
                        dphi = dphi * (math.radians(1.0) / dn_r)
                    if dn_t > 0.003:
                        dt_s = dt_s * (0.003 / dn_t)
                    R_sw[s] = _so3_exp(dphi) @ R_sw[s]
                    U_, _, Vt_ = np.linalg.svd(R_sw[s])
                    R_sw[s] = U_ @ Vt_
                    t_sw[s] += dt_s

        wall_med_fin, desk_med_fin, wall_pairs_fin = _eval_wall_desk(0.0045)
        max_t_mm = float(np.max(np.linalg.norm(t_sw, axis=1)) * 1000.0)
        max_r_deg = float(np.max([math.degrees(float(np.linalg.norm(_so3_log(R_sw[s])))) for s in range(M_sw)]))

        if (
            not math.isfinite(wall_med_fin)
            or wall_med_fin >= wall_med_init * 0.96
            or (desk_med_init > 0.01 and desk_med_fin > max(desk_med_init + 0.12, desk_med_init * 1.45))
            or max_t_mm > 20.0
            or max_r_deg > 5.0
        ):
            return {
                "applied": False,
                "reason": (
                    f"gate_rejected_wall={wall_med_init:.3f}->{wall_med_fin:.3f}mm"
                    f"_desk={desk_med_init:.3f}->{desk_med_fin:.3f}mm"
                    f"_maxT={max_t_mm:.1f}mm_maxR={max_r_deg:.2f}deg"
                ),
                "sweeps": M_sw,
                "wall_med_init_mm": round(wall_med_init, 3),
                "wall_med_final_mm": round(wall_med_fin, 3) if math.isfinite(wall_med_fin) else None,
            }, None

        # Interpolate per-sweep transforms smoothly to every frame and remove global rigid gauge drift.
        R_new_all = np.empty_like(R_wcs)
        p_new_all = np.empty_like(p_wcs)
        for k in range(N):
            tk = ts_f[k]
            if tk <= sw_t_mid[0]:
                Rk = R_sw[0]
                tk_sh = t_sw[0] + (np.eye(3) - R_sw[0]) @ sw_c_mid[0]
            elif tk >= sw_t_mid[-1]:
                Rk = R_sw[-1]
                tk_sh = t_sw[-1] + (np.eye(3) - R_sw[-1]) @ sw_c_mid[-1]
            else:
                hi = int(np.searchsorted(sw_t_mid, tk))
                lo = hi - 1
                u = (tk - sw_t_mid[lo]) / max(1e-9, sw_t_mid[hi] - sw_t_mid[lo])
                Rk = R_sw[lo] @ _so3_exp(u * _so3_log(R_sw[lo].T @ R_sw[hi]))
                c_int = (1.0 - u) * sw_c_mid[lo] + u * sw_c_mid[hi]
                t_int = (1.0 - u) * t_sw[lo] + u * t_sw[hi]
                tk_sh = t_int + (np.eye(3) - Rk) @ c_int
            R_new_all[k] = Rk @ R_wcs[k]
            p_new_all[k] = Rk @ p_wcs[k] + tk_sh

        # Exact Euclidean gauge lock relative to pre-submap trajectory (keeps pre-scan table/photos locked).
        c_init = p_wcs.mean(axis=0)
        c_fin = p_new_all.mean(axis=0)
        R_sum = np.einsum("nij,nkj->ik", R_wcs, R_new_all)
        Ug, _, Vtg = np.linalg.svd(R_sum)
        R_g = Ug @ Vtg
        if float(np.linalg.det(R_g)) < 0.0:
            Ug[:, 2] *= -1.0
            R_g = Ug @ Vtg
        t_g = c_init - (R_g @ c_fin)
        if np.all(np.isfinite(R_g)) and np.all(np.isfinite(t_g)):
            R_new_all = np.einsum("ij,njk->nik", R_g, R_new_all)
            p_new_all = (p_new_all @ R_g.T) + t_g[None, :]

        deltas_out = np.empty((N, 8), dtype=np.float64)
        for k, ri in enumerate(p_idx):
            R_cw = R_new_all[k].T
            t_cw = -(R_cw @ p_new_all[k])
            m16 = np.eye(4, dtype=np.float64)
            m16[:3, :3] = R_cw
            m16[:3, 3] = t_cw
            rows[ri][i_vio] = " ".join(f"{x:.9g}" for x in m16.ravel())
            R_res = R_new_all[k] @ R_wcs[k].T
            dt_res = p_new_all[k] - (R_res @ p_wcs[k])
            deltas_out[k, 0] = ts_f[k] + float(wide_to_vio_td_shift_sec)
            deltas_out[k, 1:5] = _rotmat_to_quat(R_res)
            deltas_out[k, 5:8] = dt_res

        tmp_csv = csv_path.with_suffix(".csv.tmp")
        with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        os.replace(tmp_csv, csv_path)

        stats = {
            "applied": True,
            "sweeps": M_sw,
            "wall_surfels": n_wall,
            "desk_surfels": n_desk,
            "wall_boost": round(wall_boost, 2),
            "wall_pairs": wall_pairs_fin,
            "wall_med_init_mm": round(wall_med_init, 3),
            "wall_med_final_mm": round(wall_med_fin, 3),
            "desk_med_init_mm": round(desk_med_init, 3),
            "desk_med_final_mm": round(desk_med_fin, 3),
            "max_shift_mm": round(max_t_mm, 2),
            "max_rot_deg": round(max_r_deg, 2),
            "elapsed_s": round(time.time() - t0_wall, 2),
        }
        return stats, deltas_out
    except Exception as e:
        return {"applied": False, "reason": f"exception:{e}"}, None


def micro_lock_frames_6dof_post_p2pl(
    session_dir: Path,
    override_plane_4: Optional[Sequence[float]] = None,
    scan_box_aabb6: Optional[Sequence[float]] = None,
    wide_to_vio_td_shift_sec: float = 0.0,
    prefer_cnn_laser: bool = False,
    num_threads: int = 8,
    hi_res_laser: bool = False,
    lens_dist4: Optional[Sequence[float]] = None,
    wide_baseline_hires: bool = False,
) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    """
    Post-P2Pl 6-DoF+ Coarse-to-Fine Per-Frame Rigid Micro-Lock (`S1+`).

    Eliminates residual short-term VIO pose wobble (e.g. slow-sweep 0.5-2.0 mm drift waves)
    by solving a coupled per-frame 6-DoF rigid point-to-plane lock against the iteratively
    refined weighted consensus surfel field:
      - 10:1 vertical/curved wall & 4:1 above-desk object balancing against dominant flat desk
      - Batched `(M, 6, 6)` inversion + 14 vectorized red-black Gauss-Seidel temporal sweeps
      - Object-only per-frame quality weighting `w_frame` in `[0.03, 1.0]` (never diluted by
        dominant flat desk points), saved to `frame_quality_cam.npz` for quality-weighted QuadMLS-Ray
      - Runs BEFORE C++ reflection cleaning (`export_laser_ply`) so reflection cleaning operates
        on the crisp micro-locked trajectory and preserves fine surface relief
      - Strictly improvement-gated on apples-to-apples multi-pass surface residual reduction
    """
    t0_wall = time.time()
    csv_path = session_dir / "frames.csv"
    if not csv_path.is_file() or not (session_dir / "laser").is_dir():
        return {"applied": False, "reason": "missing_frames_or_laser"}, None
    try:
        from scipy.spatial import cKDTree  # type: ignore
    except Exception:
        return {"applied": False, "reason": "scipy_unavailable"}, None

    try:
        frames = load_session_laser_frames_py(
            session_dir=session_dir,
            prefer_cnn_laser=prefer_cnn_laser,
            with_rs=True,
            with_q8=hi_res_laser,
        )
        if len(frames) < 30:
            return {"applied": False, "reason": f"too_few_laser_frames_{len(frames)}"}, None

        use_p4 = (
            override_plane_4 is not None
            and len(override_plane_4) == 4
            and abs(float(override_plane_4[3])) >= 15.0
        )
        pn = np.zeros(3, dtype=np.float64)
        ndm = 0.0
        if use_p4:
            pn = np.array(override_plane_4[:3], dtype=np.float64)
            pn /= max(1e-9, float(np.linalg.norm(pn)))
            ndm = -float(override_plane_4[3]) * 1e-3

        use_aabb = (
            scan_box_aabb6 is not None
            and len(scan_box_aabb6) == 6
            and all(math.isfinite(float(v)) for v in scan_box_aabb6)
        )
        if use_aabb:
            aabb_lo = np.array(scan_box_aabb6[:3], dtype=np.float64) - 0.015
            aabb_hi = np.array(scan_box_aabb6[3:], dtype=np.float64) + 0.015
        else:
            aabb_lo = None
            aabb_hi = None

        has_lens_dist = (
            hi_res_laser
            and lens_dist4 is not None
            and len(lens_dist4) == 4
            and max(abs(float(v)) for v in lens_dist4) > 1e-8
        )
        fr_pts_w: List[np.ndarray] = []
        fr_q_w: List[np.ndarray] = []
        fr_cam_w: List[np.ndarray] = []
        fr_fids: List[int] = []
        fr_ts: List[float] = []
        for fr_item in frames:
            if hi_res_laser:
                fid, ts, R_wc, p_wc, pts_c, rs, q8_c = fr_item
            else:
                fid, ts, R_wc, p_wc, pts_c, rs = fr_item
                q8_c = None
            if len(pts_c) < 8:
                continue
            pts_f64 = pts_c.astype(np.float64)
            q_cur = q8_c
            if use_p4:
                p_tv, dt_row = _unwarp_rs_points(pts_f64, rs)
                if has_lens_dist:
                    ok_z0 = np.all(np.isfinite(p_tv), axis=1) & (p_tv[:, 2] > 0.06)
                    if not np.any(ok_z0):
                        continue
                    xn = p_tv[ok_z0, 0] / p_tv[ok_z0, 2]
                    yn = p_tv[ok_z0, 1] / p_tv[ok_z0, 2]
                    xd, yd = _apply_lens_dist4_rays(xn, yn, lens_dist4)
                    rays = np.column_stack([xd, yd, np.ones_like(xd)])
                    denom = rays @ pn
                    ok_d = denom > 0.03
                    if not np.any(ok_d):
                        continue
                    z_new = ndm / denom[ok_d]
                    ok2 = (z_new >= 0.06) & (z_new <= 1.60)
                    if not np.any(ok2):
                        continue
                    p_tv = rays[ok_d][ok2] * z_new[ok2, None]
                    if q_cur is not None:
                        q_cur = q_cur[ok_z0][ok_d][ok2]
                    if rs is not None and dt_row is not None:
                        dt_ok = dt_row[ok_z0][ok_d][ok2]
                        p_cam = (
                            p_tv
                            + np.cross(rs["om"][None, :] * dt_ok[:, None], p_tv)
                            + rs["vel"][None, :] * dt_ok[:, None]
                        )
                    else:
                        p_cam = p_tv
                else:
                    denom = p_tv @ pn
                    ok = np.all(np.isfinite(p_tv), axis=1) & (p_tv[:, 2] > 0.06) & (np.abs(denom) > 1e-4)
                    if not np.any(ok):
                        continue
                    scale = ndm / denom[ok]
                    ok2 = (scale > 0.5) & (scale < 2.0)
                    if not np.any(ok2):
                        continue
                    p_tv = p_tv[ok][ok2] * scale[ok2, None]
                    if q_cur is not None:
                        q_cur = q_cur[ok][ok2]
                    if rs is not None and dt_row is not None:
                        dt_ok = dt_row[ok][ok2]
                        p_cam = (
                            p_tv
                            + np.cross(rs["om"][None, :] * dt_ok[:, None], p_tv)
                            + rs["vel"][None, :] * dt_ok[:, None]
                        )
                    else:
                        p_cam = p_tv
            else:
                p_cam = pts_f64
            pw = p_cam @ R_wc.T + p_wc[None, :]
            if aabb_lo is not None and aabb_hi is not None:
                in_roi = np.all((pw >= aabb_lo) & (pw <= aabb_hi), axis=1)
                if int(np.count_nonzero(in_roi)) < 6:
                    continue
                pw = pw[in_roi]
                if q_cur is not None:
                    q_cur = q_cur[in_roi]
            elif len(pw) < 6:
                continue
            fr_pts_w.append(pw)
            if hi_res_laser and q_cur is not None:
                fr_q_w.append(0.35 + 0.65 * np.clip(q_cur.astype(np.float64) / 120.0, 0.0, 1.0))
            fr_cam_w.append(p_wc.copy())
            fr_fids.append(int(fid))
            fr_ts.append(float(ts))

        n_fr = len(fr_pts_w)
        if n_fr < 30:
            return {"applied": False, "reason": f"too_few_roi_frames_{n_fr}"}, None

        # Ensure strict chronological frame order for temporal adjacency coupling.
        order_t = np.argsort(np.asarray(fr_ts, dtype=np.float64))
        fr_pts_w = [fr_pts_w[i] for i in order_t]
        if hi_res_laser and len(fr_q_w) == n_fr:
            fr_q_w = [fr_q_w[i] for i in order_t]
            all_q_w: Optional[np.ndarray] = np.concatenate(fr_q_w)
        else:
            all_q_w = None
        fr_cam_w = [fr_cam_w[i] for i in order_t]
        fr_fids_arr = np.asarray([fr_fids[i] for i in order_t], dtype=np.int32)
        fr_ts_arr = np.asarray([fr_ts[i] for i in order_t], dtype=np.float64)

        all_p = np.vstack(fr_pts_w)
        if len(all_p) < 500:
            return {"applied": False, "reason": f"too_few_roi_points_{len(all_p)}"}, None
        all_c = np.vstack([np.repeat(fr_cam_w[i][None, :], len(fr_pts_w[i]), axis=0) for i in range(n_fr)])
        all_fi = np.concatenate([np.full(len(fr_pts_w[i]), i, dtype=np.int32) for i in range(n_fr)])
        fr_cent = np.array([x.mean(axis=0) for x in fr_pts_w], dtype=np.float64)
        rel_p = all_p - fr_cent[all_fi]

        # Automatic dominant flat-table Z height (100% general 3D; used solely to separate
        # object surfaces from flat background table when balancing weights & scoring w_frame).
        z_desk_auto = float(np.percentile(all_p[:, 2], 25.0))
        low_z = all_p[all_p[:, 2] <= z_desk_auto + 0.015, 2]
        if len(low_z) > 1000:
            hb, edges = np.histogram(low_z, bins=60)
            z_desk_auto = float(0.5 * (edges[np.argmax(hb)] + edges[np.argmax(hb) + 1]))

        workers = max(1, min(12, int(num_threads) if num_threads > 0 else (os.cpu_count() or 6)))

        def _apply_6dof(xi_arr: np.ndarray) -> np.ndarray:
            dr = xi_arr[all_fi, :3]
            dt_v = xi_arr[all_fi, 3:]
            ang_n = np.linalg.norm(dr, axis=1, keepdims=True)
            small = ang_n[:, 0] < 1e-7
            k = np.where(small[:, None], 0.0, dr / np.maximum(ang_n, 1e-12))
            ca_r = np.cos(ang_n)
            sa_r = np.sin(ang_n)
            kxr = np.cross(k, rel_p)
            kdr = np.sum(k * rel_p, axis=1, keepdims=True)
            rot_rel = rel_p * ca_r + kxr * sa_r + k * kdr * (1.0 - ca_r)
            return fr_cent[all_fi] + rot_rel + dt_v

        def _build_consensus_surfels(cur_pts: np.ndarray, w_f_pt: np.ndarray, vox_mm: float):
            inv_v = 1000.0 / vox_mm
            ijk = np.floor(cur_pts * inv_v).astype(np.int64)
            ijkr = ijk - ijk.min(axis=0)
            sy = int(ijkr[:, 1].max()) + 2
            sz = int(ijkr[:, 2].max()) + 2
            keys = (ijkr[:, 0] * sy + ijkr[:, 1]) * sz + ijkr[:, 2]
            _, inv_vidx, cnts = np.unique(keys, return_inverse=True, return_counts=True)
            w_vox = np.bincount(inv_vidx, weights=w_f_pt)
            ok_v = (cnts >= 6) & (w_vox >= 1.5)
            if int(np.count_nonzero(ok_v)) < 40:
                return None, None
            ws_v = np.maximum(w_vox[ok_v], 1e-9)
            sp = np.column_stack([
                np.bincount(inv_vidx, weights=cur_pts[:, c] * w_f_pt)[ok_v] / ws_v for c in range(3)
            ])
            sc = np.column_stack([
                np.bincount(inv_vidx, weights=all_c[:, c] * w_f_pt)[ok_v] / ws_v for c in range(3)
            ])
            tree = cKDTree(sp)
            if hi_res_laser:
                r_pca = min(0.0040, max(0.0018, 2.2 * vox_mm * 1e-3))
                dn, inb = tree.query(sp, k=min(18, len(sp)), distance_upper_bound=r_pca, workers=workers)
                vn_m = (inb < len(sp)) & np.isfinite(dn)
                safe = np.where(vn_m, inb, 0)
                nb = sp[safe]
                sig_pca = 0.60 * r_pca
                w = np.where(vn_m, np.exp(-0.5 * (np.minimum(dn, r_pca) / sig_pca) ** 2), 0.0)
                ws = np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
                mu = (nb * w[:, :, None]).sum(axis=1) / ws
                df = nb - mu[:, None, :]
                cov = np.einsum("mk,mki,mkj->mij", w, df, df) / ws[:, :, None]
                ev, vec = np.linalg.eigh(cov)
                sn = vec[:, :, 0]
                sn[np.sum(sn * (sc - sp), axis=1) < 0.0] *= -1.0
                planarity = (ev[:, 1] - ev[:, 0]) / np.maximum(ev[:, 2], 1e-12)
                good_s = (vn_m.sum(axis=1) >= 8) & (planarity > 0.25)
            else:
                dn, inb = tree.query(sp, k=min(18, len(sp)), distance_upper_bound=0.0045, workers=workers)
                vn_m = (inb < len(sp)) & np.isfinite(dn)
                safe = np.where(vn_m, inb, 0)
                nb = sp[safe]
                w = vn_m.astype(np.float64)
                ws = np.maximum(w.sum(axis=1, keepdims=True), 1.0)
                mu = (nb * w[:, :, None]).sum(axis=1) / ws
                df = (nb - mu[:, None, :]) * w[:, :, None]
                cov = np.einsum("mki,mkj->mij", df, df) / ws[:, :, None]
                ev, vec = np.linalg.eigh(cov)
                sn = vec[:, :, 0]
                sn[np.sum(sn * (sc - sp), axis=1) < 0.0] *= -1.0
                planarity = (ev[:, 1] - ev[:, 0]) / np.maximum(ev[:, 2], 1e-12)
                good_s = (vn_m.sum(axis=1) >= 8) & (planarity > 0.35)
            if int(np.count_nonzero(good_s)) < 40:
                return None, None
            return sp[good_s], sn[good_s]

        def _eval_residuals_mm(cur_pts: np.ndarray, w_eval: np.ndarray) -> Tuple[float, float]:
            sp_e, sn_e = _build_consensus_surfels(cur_pts, w_eval, 1.0 if hi_res_laser else 1.4)
            if sp_e is None or sn_e is None:
                return float("nan"), float("nan")
            gt = cKDTree(sp_e)
            dm, im = gt.query(cur_pts, k=1, distance_upper_bound=0.0030, workers=workers)
            hm = np.isfinite(dm) & (im < len(sp_e))
            if int(np.count_nonzero(hm)) < 200:
                return float("nan"), float("nan")
            ih = im[hm]
            ph = cur_pts[hm]
            nh = sn_e[ih]
            rn_mm = np.abs(np.sum((ph - sp_e[ih]) * nh, axis=1)) * 1000.0
            all_med = float(np.median(rn_mm))
            is_o = (np.abs(nh[:, 2]) < 0.72) | (ph[:, 2] > z_desk_auto + 0.004)
            obj_med = float(np.median(rn_mm[is_o])) if int(np.count_nonzero(is_o)) >= 200 else all_med
            return all_med, obj_med

        xi = np.zeros((n_fr, 6), dtype=np.float64)
        w_frame = np.ones(n_fr, dtype=np.float64)
        fr_mad_obj_mm = np.full(n_fr, 0.14, dtype=np.float64)

        init_med_mm, init_obj_med_mm = _eval_residuals_mm(all_p, np.ones(len(all_p), dtype=np.float64))
        if not math.isfinite(init_med_mm) or init_med_mm <= 1e-4:
            return {"applied": False, "reason": "insufficient_consensus_surfels"}, None

        # Firmer temporal stiffness & fine final consensus voxel prevent frames from
        # self-locking onto speckle humps while still absorbing slow multi-frame drift.
        use_wb_hires = bool(hi_res_laser and (wide_baseline_hires or init_obj_med_mm < 0.12))
        if use_wb_hires:
            schedule = [
                (1.2, 0.35, 0.0022, 0.40, 0.014, 1.15, 0.030),
                (0.85, 0.14, 0.0014, 0.40, 0.014, 1.00, 0.026),
                (0.65, 0.075, 0.0010, 0.40, 0.014, 0.95, 0.024),
                (0.50, 0.052, 0.0008, 0.40, 0.014, 0.95, 0.024),
                (0.45, 0.045, 0.0007, 0.40, 0.014, 0.95, 0.024),
            ]
        elif hi_res_laser:
            schedule = [
                (2.2, 2.00, 0.0055, 0.40, 0.014, 1.10, 0.028),
                (1.8, 0.90, 0.0038, 0.35, 0.012, 0.95, 0.024),
                (1.5, 0.45, 0.0028, 0.30, 0.010, 0.85, 0.020),
                (1.3, 0.28, 0.0022, 0.30, 0.010, 0.80, 0.018),
                (1.1, 0.20, 0.0018, 0.30, 0.010, 0.75, 0.018),
                (1.0, 0.16, 0.0015, 0.30, 0.010, 0.75, 0.018),
                (0.9, 0.13, 0.0014, 0.30, 0.010, 0.75, 0.018),
                (0.9, 0.11, 0.0012, 0.30, 0.010, 0.75, 0.018),
            ]
        else:
            schedule = [
                (2.2, 2.00, 0.0055, 0.40, 0.014, 1.10, 0.028),
                (2.0, 1.10, 0.0042, 0.35, 0.012, 0.95, 0.024),
                (1.8, 0.60, 0.0032, 0.30, 0.010, 0.90, 0.022),
                (1.7, 0.38, 0.0025, 0.30, 0.010, 0.85, 0.020),
                (1.6, 0.26, 0.0020, 0.30, 0.010, 0.80, 0.020),
                (1.6, 0.22, 0.0018, 0.30, 0.010, 0.75, 0.018),
                (1.5, 0.20, 0.0018, 0.30, 0.010, 0.75, 0.018),
                (1.5, 0.18, 0.0016, 0.30, 0.010, 0.75, 0.018),
            ]

        adj_prev = np.zeros(n_fr, dtype=bool)
        if hi_res_laser:
            dt_fr = fr_ts_arr[1:] - fr_ts_arr[:-1]
            adj_prev[1:] = (dt_fr > 0.0) & (dt_fr < 0.14)
            w_adj_prev = np.zeros(n_fr, dtype=np.float64)
            w_adj_prev[1:] = np.where(adj_prev[1:], np.clip(0.033 / np.maximum(dt_fr, 0.02), 0.35, 1.25), 0.0)
            w_adj_next = np.zeros(n_fr, dtype=np.float64)
            w_adj_next[:-1] = w_adj_prev[1:]
            n_adj = w_adj_prev + w_adj_next
        else:
            adj_prev[1:] = (fr_ts_arr[1:] - fr_ts_arr[:-1]) < 0.05
            w_adj_prev = adj_prev.astype(np.float64)
            w_adj_next = np.zeros(n_fr, dtype=np.float64)
            w_adj_next[:-1] = w_adj_prev[1:]
            n_adj = w_adj_prev + w_adj_next
        adj_next = np.zeros(n_fr, dtype=bool)
        adj_next[:-1] = adj_prev[1:]
        idx_even = np.arange(0, n_fr, 2)
        idx_odd = np.arange(1, n_fr, 2)

        for it, (vox_mm, cau_mm, max_d, lam_t, lam_r, lam_st, lam_sr) in enumerate(schedule):
            cur_p = _apply_6dof(xi)
            w_f_pt = w_frame[all_fi]
            sp_g, sn_g = _build_consensus_surfels(cur_p, w_f_pt, vox_mm)
            if sp_g is None or sn_g is None:
                break
            gtree = cKDTree(sp_g)
            dist_m, idx_m = gtree.query(cur_p, k=1, distance_upper_bound=max_d, workers=workers)
            hit = np.isfinite(dist_m) & (idx_m < len(sp_g))
            if int(np.count_nonzero(hit)) < 200:
                break
            idx_h = idx_m[hit]
            p_h = cur_p[hit]
            n_h = sn_g[idx_h]
            fi_h = all_fi[hit]
            res_n = np.sum((p_h - sp_g[idx_h]) * n_h, axis=1)

            is_obj_pt = (np.abs(n_h[:, 2]) < 0.72) | (p_h[:, 2] > z_desk_auto + 0.004)
            if use_wb_hires:
                w_orient = np.where(
                    np.abs(n_h[:, 2]) < 0.72,
                    12.0,
                    np.where(p_h[:, 2] > z_desk_auto + 0.004, 24.0, 0.25),
                )
            else:
                w_orient = np.where(
                    np.abs(n_h[:, 2]) < 0.72,
                    10.0,
                    np.where(p_h[:, 2] > z_desk_auto + 0.004, 4.0, 1.0),
                )
            cvec = all_c[hit] - p_h
            cvec /= np.maximum(1e-6, np.linalg.norm(cvec, axis=1, keepdims=True))
            cos_i = np.clip(np.sum(n_h * cvec, axis=1), 0.12, 1.0)
            w_pt_h = w_orient * (cos_i ** 2) / (1.0 + (res_n / (cau_mm * 1e-3)) ** 2)
            if all_q_w is not None:
                w_pt_h = w_pt_h * all_q_w[hit]

            r_arm = p_h - (fr_cent[fi_h] + xi[fi_h, 3:])
            J = np.hstack([np.cross(r_arm, n_h), n_h])
            wJ = J * w_pt_h[:, None]

            H = np.zeros((n_fr, 6, 6), dtype=np.float64)
            g = np.zeros((n_fr, 6), dtype=np.float64)
            for a in range(6):
                g[:, a] = np.bincount(fi_h, weights=wJ[:, a] * res_n, minlength=n_fr)
                for b in range(a, 6):
                    hab = np.bincount(fi_h, weights=wJ[:, a] * J[:, b], minlength=n_fr)
                    H[:, a, b] = hab
                    if b != a:
                        H[:, b, a] = hab

            prior_vec = np.array([lam_r, lam_r, lam_r, lam_t, lam_t, lam_t], dtype=np.float64)
            smooth_vec = np.array([lam_sr, lam_sr, lam_sr, lam_st, lam_st, lam_st], dtype=np.float64)
            if hi_res_laser:
                prior_mat = np.zeros((n_fr, 6, 6), dtype=np.float64)
                for a in range(6):
                    prior_mat[:, a, a] = prior_vec[a]
                evt, vect = np.linalg.eigh(H[:, 3:6, 3:6])
                lmt = np.maximum(evt[:, 2:3], 1.0)
                null_pen = 150.0 / (1.0 + (np.maximum(evt, 0.0) / (0.015 * lmt)) ** 2)
                prior_mat[:, 3:6, 3:6] += np.einsum("nik,nk,njk->nij", vect, null_pen, vect)
                H_tot = H + prior_mat
                for a in range(6):
                    H_tot[:, a, a] += n_adj * smooth_vec[a]
                rhs_base = -(g + np.einsum("nij,nj->ni", prior_mat, xi))
            else:
                H_tot = H.copy()
                for a in range(6):
                    H_tot[:, a, a] += prior_vec[a] + n_adj * smooth_vec[a]
                rhs_base = -(g + xi * prior_vec[None, :])
            H_inv = np.linalg.inv(H_tot)
            if not np.all(np.isfinite(H_inv)):
                return {"applied": False, "reason": "solve_nonfinite"}, None

            # 14 vectorized red-black Gauss-Seidel relaxation sweeps across the temporal chain.
            dxi = np.zeros((n_fr, 6), dtype=np.float64)
            for _ in range(14):
                for sub_idx in (idx_even, idx_odd):
                    if len(sub_idx) == 0:
                        continue
                    r_sub = rhs_base[sub_idx].copy()
                    m_p = adj_prev[sub_idx]
                    if np.any(m_p):
                        ip = sub_idx[m_p]
                        r_sub[m_p] += (xi[ip - 1] + dxi[ip - 1] - xi[ip]) * (w_adj_prev[ip, None] * smooth_vec[None, :])
                    m_n = adj_next[sub_idx]
                    if np.any(m_n):
                        inxt = sub_idx[m_n]
                        r_sub[m_n] += (xi[inxt + 1] + dxi[inxt + 1] - xi[inxt]) * (w_adj_next[inxt, None] * smooth_vec[None, :])
                    dxi[sub_idx] = np.einsum("nij,nj->ni", H_inv[sub_idx], r_sub)
            if not np.all(np.isfinite(dxi)):
                return {"applied": False, "reason": "relax_nonfinite"}, None

            xi = xi + 0.85 * dxi
            rot_clip = math.radians(1.5 if use_wb_hires else 1.8)
            tr_clip = 0.0025 if use_wb_hires else 0.0035
            xi[:, :3] = np.clip(xi[:, :3], -rot_clip, rot_clip)
            xi[:, 3:] = np.clip(xi[:, 3:], -tr_clip, tr_clip)

            # Object-only per-frame quality weight `w_frame` (never masked by dominant flat desk).
            if it >= 1:
                cur_p2 = _apply_6dof(xi)
                res2_mm = np.abs(np.sum((cur_p2[hit] - sp_g[idx_h]) * n_h, axis=1)) * 1000.0
                use_obj = int(np.count_nonzero(is_obj_pt)) >= 200
                obj_f = fi_h[is_obj_pt] if use_obj else fi_h
                obj_r = res2_mm[is_obj_pt] if use_obj else res2_mm
                ord_o = np.argsort(obj_f)
                fo = obj_f[ord_o]
                ro = obj_r[ord_o]
                uq_o, st_o, cn_o = np.unique(fo, return_index=True, return_counts=True)
                fr_mad_obj_mm[:] = 0.14
                for uf, s_i, c_i in zip(uq_o, st_o, cn_o):
                    if c_i >= 10:
                        fr_mad_obj_mm[uf] = float(np.median(ro[s_i : s_i + c_i]))
                wf_knee = 0.055 if use_wb_hires else (0.08 if hi_res_laser else 0.13)
                wf_scale = 0.055 if use_wb_hires else (0.08 if hi_res_laser else 0.11)
                excess = np.maximum(0.0, fr_mad_obj_mm - wf_knee)
                w_frame = np.clip(1.0 / (1.0 + (excess / wf_scale) ** 2), 0.03, 1.0)

        # Lock global world anchor via w_frame-weighted zero-mean translation removal.
        w_sum_f = max(float(w_frame.sum()), 1e-6)
        xi[:, 3:] -= np.sum(xi[:, 3:] * w_frame[:, None], axis=0) / w_sum_f

        locked_p = _apply_6dof(xi)
        # Apples-to-apples evaluation with uniform weights so w_frame cannot game the metric.
        final_med_mm, final_obj_med_mm = _eval_residuals_mm(locked_p, np.ones(len(locked_p), dtype=np.float64))
        max_shift_mm = float(np.max(np.linalg.norm(xi[:, 3:], axis=1)) * 1000.0)
        max_rot_deg = float(np.max(np.linalg.norm(xi[:, :3], axis=1)) * (180.0 / math.pi))

        if (
            not math.isfinite(final_med_mm)
            or not math.isfinite(final_obj_med_mm)
            or final_med_mm >= init_med_mm * 0.96
            or final_obj_med_mm > init_obj_med_mm * 0.99
            or max_shift_mm > 5.0
            or max_rot_deg > 3.0
        ):
            return {
                "applied": False,
                "reason": (
                    f"gate_rejected_all={init_med_mm:.3f}->{final_med_mm:.3f}mm"
                    f"_obj={init_obj_med_mm:.3f}->{final_obj_med_mm:.3f}mm"
                    f"_maxT={max_shift_mm:.2f}mm_maxR={max_rot_deg:.2f}deg"
                ),
                "frames": n_fr,
                "init_med_mm": round(init_med_mm, 4),
                "final_med_mm": round(final_med_mm, 4) if math.isfinite(final_med_mm) else None,
                "init_obj_med_mm": round(init_obj_med_mm, 4),
                "final_obj_med_mm": round(final_obj_med_mm, 4) if math.isfinite(final_obj_med_mm) else None,
                "elapsed_s": round(time.time() - t0_wall, 2),
            }, None

        # Build per-frame SE(3) world deltas: p_new = R_d @ (p - c_f) + c_f + dt = R_d @ p + t_d
        fid_to_tf: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        deltas_out = np.empty((n_fr, 8), dtype=np.float64)
        cam_centers_new = np.empty((n_fr, 3), dtype=np.float64)
        for i in range(n_fr):
            R_d = _so3_exp(xi[i, :3])
            t_d = fr_cent[i] - (R_d @ fr_cent[i]) + xi[i, 3:]
            fid_i = int(fr_fids_arr[i])
            fid_to_tf[fid_i] = (R_d, t_d)
            cam_centers_new[i] = R_d @ fr_cam_w[i] + t_d
            deltas_out[i, 0] = fr_ts_arr[i] + float(wide_to_vio_td_shift_sec)
            deltas_out[i, 1:5] = _rotmat_to_quat(R_d)
            deltas_out[i, 5:8] = t_d

        # Atomically update frames.csv poses.
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            rows = list(csv.reader(f))
        if len(rows) < 2:
            return {"applied": False, "reason": "empty_frames_csv"}, None
        hdr = rows[0]
        i_fr, i_vio = hdr.index("frame"), hdr.index("vio_pose16")
        updated_rows = 0
        for ri in range(1, len(rows)):
            r = rows[ri]
            if len(r) <= max(i_fr, i_vio) or len(r[i_vio].strip()) < 20:
                continue
            try:
                fid = int(r[i_fr])
            except Exception:
                continue
            tf = fid_to_tf.get(fid)
            if tf is None:
                continue
            m16 = np.fromstring(r[i_vio].strip(), sep=" ", dtype=np.float64)
            if m16.size != 16 or not np.all(np.isfinite(m16)):
                continue
            R_d, t_d = tf
            M = m16.reshape(4, 4)
            R_wc = M[:3, :3].T
            p_wc = -(R_wc @ M[:3, 3])
            R_wc_n = R_d @ R_wc
            p_wc_n = R_d @ p_wc + t_d
            R_cw_n = R_wc_n.T
            t_cw_n = -(R_cw_n @ p_wc_n)
            M_n = np.eye(4, dtype=np.float64)
            M_n[:3, :3] = R_cw_n
            M_n[:3, 3] = t_cw_n
            r[i_vio] = " ".join(f"{v:.9g}" for v in M_n.ravel())
            updated_rows += 1

        tmp_csv = csv_path.with_suffix(".csv.tmp")
        with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        os.replace(tmp_csv, csv_path)

        # Persist post-lock camera centers + object-only w_frame for quality-weighted QuadMLS-Ray.
        tmp_npz = session_dir / "_tmp_frame_quality_cam.npz"
        final_npz = session_dir / "frame_quality_cam.npz"
        np.savez(
            str(tmp_npz),
            cam_centers=cam_centers_new.astype(np.float64),
            w_frame=w_frame.astype(np.float32),
            frame_ids=fr_fids_arr.astype(np.int32),
            fr_mad_obj_mm=fr_mad_obj_mm.astype(np.float32),
        )
        os.replace(tmp_npz, final_npz)

        wf_p5, wf_p25, wf_p50 = [round(float(v), 3) for v in np.percentile(w_frame, [5, 25, 50])]
        stats = {
            "applied": True,
            "frames": int(n_fr),
            "rows_updated": int(updated_rows),
            "auto_desk_z_mm": round(z_desk_auto * 1000.0, 2),
            "init_med_mm": round(init_med_mm, 4),
            "final_med_mm": round(final_med_mm, 4),
            "init_obj_med_mm": round(init_obj_med_mm, 4),
            "final_obj_med_mm": round(final_obj_med_mm, 4),
            "max_shift_mm": round(max_shift_mm, 3),
            "max_rot_deg": round(max_rot_deg, 3),
            "w_frame_p5": wf_p5,
            "w_frame_p25": wf_p25,
            "w_frame_p50": wf_p50,
            "w_frame_mean": round(float(w_frame.mean()), 3),
            "wide_baseline_hires": bool(use_wb_hires),
            "lens_dist_applied": bool(has_lens_dist),
            "elapsed_s": round(time.time() - t0_wall, 2),
        }
        return stats, deltas_out
    except Exception as e:
        return {"applied": False, "reason": f"exception:{e}"}, None


# ==============================================================================
# Industrial Laser-Microscope Stack (4K Wide-Baseline + 1-Fits-All Scale-Invariant):
#   1. Global-Desk Brown-Conrady Lens Self-Calibration (dk1, dk2, dp1, dp2 + 3-DoF plane)
#   2. 3D Keyence-NCC Tangential Sweep Stitching (surface-following KDTree + P2Pl re-lock)
#   3. 1-Fits-All Scale-Invariant Local-Density ISO 16610-31 Tukey-Biweight AnisoMLS
#   4. Watertight Direct Micro-Displacement Mesher + Vectorized Bilateral Normal Polish
# ==============================================================================
def calibrate_desk_lens_distortion_post_p2pl(
    session_dir: Path,
    override_plane_4: Optional[Sequence[float]] = None,
    scan_box_aabb6: Optional[Sequence[float]] = None,
    prefer_cnn_laser: bool = False,
) -> Tuple[Dict[str, Any], Optional[List[float]], Optional[List[float]]]:
    """
    Global-Desk Brown-Conrady Lens Self-Calibration (`dk1, dk2, dp1, dp2` + 3-DoF laser plane).
    Eliminates residual full-sensor 4K radial/tangential lens bow (`live_intrinsics.json` k1-only)
    against the scan's global RANSAC flat tabletop plane while holding `fx=1.0` strictly fixed
    so metric scale never drifts. Strictly improvement-gated (>=10% and >=15 um desk MAD drop).
    """
    t0 = time.time()
    try:
        from scipy.optimize import least_squares  # type: ignore
    except Exception:
        return {"applied": False, "reason": "scipy_unavailable"}, None, None

    try:
        frames = load_session_laser_frames_py(session_dir, prefer_cnn_laser=prefer_cnn_laser, with_rs=True)
        if len(frames) < 30:
            return {"applied": False, "reason": f"too_few_frames_{len(frames)}"}, None, None

        p4_in: Optional[Sequence[float]] = override_plane_4
        if p4_in is None or len(p4_in) != 4 or abs(float(p4_in[3])) < 15.0:
            for cand in ("auto_laser_plane.json", "laser_plane.json"):
                fp = session_dir / cand
                if fp.is_file():
                    try:
                        jd = json.loads(fp.read_text())
                        if "normal" in jd and "d_mm" in jd:
                            p4_in = [float(jd["normal"][0]), float(jd["normal"][1]), float(jd["normal"][2]), float(jd["d_mm"])]
                            break
                        if all(k in jd for k in ("nx", "ny", "nz", "d_mm")):
                            p4_in = [float(jd["nx"]), float(jd["ny"]), float(jd["nz"]), float(jd["d_mm"])]
                            break
                    except Exception:
                        pass
        if p4_in is None or len(p4_in) != 4 or abs(float(p4_in[3])) < 15.0:
            return {"applied": False, "reason": "missing_laser_plane"}, None, None

        pn0 = np.array(p4_in[:3], dtype=np.float64)
        pn0 /= max(1e-9, float(np.linalg.norm(pn0)))
        ndm0 = -float(p4_in[3]) * 1e-3

        use_aabb = (
            scan_box_aabb6 is not None
            and len(scan_box_aabb6) == 6
            and all(math.isfinite(float(v)) for v in scan_box_aabb6)
        )
        aabb_lo = (np.array(scan_box_aabb6[:3], dtype=np.float64) - 0.015) if use_aabb else None
        aabb_hi = (np.array(scan_box_aabb6[3:], dtype=np.float64) + 0.015) if use_aabb else None

        raw_fr = []
        pts_w_chunks = []
        for fid, ts, R_wc, p_wc, pts_c, rs in frames:
            if len(pts_c) < 8:
                continue
            p_tv, dt_row = _unwarp_rs_points(pts_c.astype(np.float64), rs)
            ok = np.all(np.isfinite(p_tv), axis=1) & (p_tv[:, 2] > 0.06)
            if int(np.count_nonzero(ok)) < 6:
                continue
            xn = p_tv[ok, 0] / p_tv[ok, 2]
            yn = p_tv[ok, 1] / p_tv[ok, 2]
            dt_k = dt_row[ok] if (rs is not None and dt_row is not None) else np.zeros(int(np.count_nonzero(ok)))
            rays = np.column_stack([xn, yn, np.ones_like(xn)])
            den = rays @ pn0
            ok_d = den > 0.03
            if not np.any(ok_d):
                continue
            z = ndm0 / den[ok_d]
            ok2 = (z >= 0.06) & (z <= 1.60)
            if not np.any(ok2):
                continue
            ptv_o = rays[ok_d][ok2] * z[ok2, None]
            dt_o = dt_k[ok_d][ok2]
            if rs is not None:
                pc = ptv_o + np.cross(rs["om"][None, :] * dt_o[:, None], ptv_o) + rs["vel"][None, :] * dt_o[:, None]
            else:
                pc = ptv_o
            pw = pc @ R_wc.T + p_wc[None, :]
            if aabb_lo is not None and aabb_hi is not None:
                in_roi = np.all((pw >= aabb_lo) & (pw <= aabb_hi), axis=1)
                if int(np.count_nonzero(in_roi)) < 6:
                    continue
                pts_w_chunks.append(pw[in_roi])
            else:
                pts_w_chunks.append(pw)
            raw_fr.append((xn[ok_d][ok2], yn[ok_d][ok2], dt_o, rs, R_wc, p_wc, pw))

        if len(raw_fr) < 25 or not pts_w_chunks:
            return {"applied": False, "reason": "insufficient_valid_frames"}, None, None

        P0 = np.vstack(pts_w_chunks)
        if len(P0) < 4000:
            return {"applied": False, "reason": "insufficient_points"}, None, None

        z_lo = float(np.percentile(P0[:, 2], 12.0))
        band = P0[np.abs(P0[:, 2] - z_lo) < 0.008]
        if len(band) < 2000:
            return {"applied": False, "reason": "no_flat_desk_band"}, None, None

        rng = np.random.default_rng(42)
        sub = band[:: max(1, len(band) // 4000)]
        best_in = -1
        best_n = np.array([0.0, 0.0, 1.0])
        best_mu = band.mean(axis=0)
        for _ in range(80):
            p0, p1, p2 = sub[rng.choice(len(sub), 3, replace=False)]
            n = np.cross(p1 - p0, p2 - p0)
            nl = float(np.linalg.norm(n))
            if nl < 1e-6:
                continue
            n /= nl
            if n[2] < 0:
                n = -n
            if n[2] < 0.90:
                continue
            cnt = int(np.sum(np.abs((sub - p0) @ n) < 0.0012))
            if cnt > best_in:
                best_in = cnt
                best_n = n
                best_mu = p0

        inl = band[np.abs((band - best_mu) @ best_n) < 0.0018]
        if len(inl) < 2000:
            return {"applied": False, "reason": "too_few_desk_inliers"}, None, None
        xy_span_mm = float(max(np.ptp(inl[:, 0]), np.ptp(inl[:, 1])) * 1000.0)
        if xy_span_mm < 55.0:
            return {"applied": False, "reason": f"desk_span_too_small_{xy_span_mm:.1f}mm"}, None, None

        mu_d = np.median(inl, axis=0)
        _, _, vtd = np.linalg.svd(inl[:: max(1, len(inl) // 20000)] - mu_d, full_matrices=False)
        nd_w = vtd[-1]
        if nd_w[2] < 0:
            nd_w = -nd_w

        ox_l, oy_l, odt_l, oom_l, ovel_l, oR_l, op_l = [], [], [], [], [], [], []
        fr_used = 0
        stride_f = max(1, len(raw_fr) // 700)
        for xn, yn, dt_o, rs, R_wc, p_wc, pw in raw_fr[::stride_f]:
            idx = np.flatnonzero(np.abs((pw - mu_d) @ nd_w) < 0.0022)
            if len(idx) < 4:
                continue
            step_p = max(1, len(idx) // 35)
            idx = idx[::step_p]
            fr_used += 1
            ox_l.append(xn[idx])
            oy_l.append(yn[idx])
            odt_l.append(dt_o[idx])
            oom_l.append(np.broadcast_to(rs["om"] if rs is not None else np.zeros(3), (len(idx), 3)))
            ovel_l.append(np.broadcast_to(rs["vel"] if rs is not None else np.zeros(3), (len(idx), 3)))
            oR_l.append(np.broadcast_to(R_wc, (len(idx), 3, 3)))
            op_l.append(np.broadcast_to(p_wc, (len(idx), 3)))

        if fr_used < 25 or not ox_l:
            return {"applied": False, "reason": f"too_few_desk_frames_{fr_used}"}, None, None

        ox = np.concatenate(ox_l)
        oy = np.concatenate(oy_l)
        odt = np.concatenate(odt_l)
        oom = np.vstack(oom_l)
        ovel = np.vstack(ovel_l)
        oR = np.vstack(oR_l)
        op = np.vstack(op_l)
        if len(ox) < 1500:
            return {"applied": False, "reason": f"too_few_desk_samples_{len(ox)}"}, None, None

        ref_a = np.array([0.0, 1.0, 0.0]) if abs(pn0[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(pn0, ref_a)
        e1 /= max(1e-9, float(np.linalg.norm(e1)))
        e2 = np.cross(pn0, e1)

        def _eval_desk_res_mm(params: np.ndarray) -> np.ndarray:
            dk1, dk2, dp1, dp2, a1, a2, dd_mm, dn_x, dn_y, d_off = params
            pn = pn0 + a1 * e1 + a2 * e2
            pn /= max(1e-9, float(np.linalg.norm(pn)))
            ndm = ndm0 + dd_mm * 1e-3
            r2 = ox * ox + oy * oy
            rad = 1.0 + r2 * (dk1 + r2 * dk2)
            xy2 = 2.0 * ox * oy
            xd = ox * rad + dp1 * xy2 + dp2 * (r2 + 2.0 * ox * ox)
            yd = oy * rad + dp1 * (r2 + 2.0 * oy * oy) + dp2 * xy2
            rays = np.column_stack([xd, yd, np.ones_like(xd)])
            z = ndm / np.maximum(0.03, rays @ pn)
            p_tv = rays * z[:, None]
            pc = p_tv + np.cross(oom * odt[:, None], p_tv) + ovel * odt[:, None]
            pw = np.einsum("nij,nj->ni", oR, pc) + op
            nd = nd_w + np.array([dn_x, dn_y, 0.0])
            nd /= max(1e-9, float(np.linalg.norm(nd)))
            return ((pw - mu_d) @ nd - d_off) * 1000.0

        r0 = _eval_desk_res_mm(np.zeros(10, dtype=np.float64))
        init_mad_mm = float(np.median(np.abs(r0 - np.median(r0))))

        def _resid(params: np.ndarray) -> np.ndarray:
            res = _eval_desk_res_mm(params)
            dk1, dk2, dp1, dp2 = params[:4]
            return np.concatenate([res, np.array([dk1 * 1.5, dk2 * 0.8, dp1 * 10.0, dp2 * 10.0])])

        sol = least_squares(_resid, np.zeros(10, dtype=np.float64), loss="soft_l1", f_scale=0.12, max_nfev=60)
        dk1, dk2, dp1, dp2, a1, a2, dd_mm = [float(v) for v in sol.x[:7]]
        rf = _eval_desk_res_mm(sol.x)
        final_mad_mm = float(np.median(np.abs(rf - np.median(rf))))
        pn_o = pn0 + a1 * e1 + a2 * e2
        pn_o /= max(1e-9, float(np.linalg.norm(pn_o)))
        tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(pn0, pn_o), -1.0, 1.0))))
        ndm_o = ndm0 + dd_mm * 1e-3

        if (
            not math.isfinite(final_mad_mm)
            or abs(dk1) > 0.15
            or abs(dk2) > 0.15
            or abs(dp1) > 0.04
            or abs(dp2) > 0.04
            or abs(dd_mm) > 4.0
            or tilt_deg > 1.5
            or final_mad_mm >= init_mad_mm * 0.90
            or (init_mad_mm - final_mad_mm) < 0.015
        ):
            return {
                "applied": False,
                "reason": (
                    f"gate_rejected_mad={init_mad_mm:.3f}->{final_mad_mm:.3f}mm"
                    f"_dk=({dk1:+.4f},{dk2:+.4f})_dB={dd_mm:+.2f}mm_tilt={tilt_deg:.2f}deg"
                ),
                "init_desk_mad_mm": round(init_mad_mm, 4),
                "final_desk_mad_mm": round(final_mad_mm, 4),
                "elapsed_s": round(time.time() - t0, 2),
            }, None, None

        refined_plane_4 = [float(pn_o[0]), float(pn_o[1]), float(pn_o[2]), float(-ndm_o * 1000.0)]
        lens_dist4 = [dk1, dk2, dp1, dp2]
        stats = {
            "applied": True,
            "desk_frames": int(fr_used),
            "desk_samples": int(len(ox)),
            "desk_xy_span_mm": round(xy_span_mm, 1),
            "init_desk_mad_mm": round(init_mad_mm, 4),
            "final_desk_mad_mm": round(final_mad_mm, 4),
            "dk1": round(dk1, 5),
            "dk2": round(dk2, 5),
            "dp1": round(dp1, 5),
            "dp2": round(dp2, 5),
            "plane_d_delta_mm": round(dd_mm, 3),
            "plane_tilt_deg": round(tilt_deg, 3),
            "refined_plane_4": [round(v, 6) for v in refined_plane_4],
            "lens_dist4": [round(v, 6) for v in lens_dist4],
            "elapsed_s": round(time.time() - t0, 2),
        }
        try:
            (session_dir / "lens_dist_selfcalib.json").write_text(json.dumps(stats, indent=2))
        except Exception:
            pass
        return stats, refined_plane_4, lens_dist4
    except Exception as e:
        return {"applied": False, "reason": f"exception:{e}"}, None, None


def stitch_sweeps_keyence_3d_ncc(
    pts_m: np.ndarray,
    cam_m: np.ndarray,
    wf_arr: Optional[np.ndarray] = None,
    q8_arr: Optional[np.ndarray] = None,
    num_threads: int = 8,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    3D Keyence-NCC Tangential Sweep Stitching (100% general 3D).
    Aligns continuous up-to-24-frame passes tangentially along their local surface relief via
    4-level pyramidal leave-one-out normalized cross-correlation, with normal-violation guarding,
    optional laser-intensity gradient (`|dq8|`) albedo suppression so flat printed ink never hijacks
    geometric relief, and a 1-step P2Pl normal re-lock so wall flatness never degrades.
    """
    t0 = time.time()
    n_pts = int(len(pts_m))
    if n_pts < 2000 or cam_m is None or len(cam_m) != n_pts:
        return pts_m, cam_m, {"applied": False, "reason": "insufficient_points"}
    try:
        from scipy.spatial import cKDTree  # type: ignore
    except Exception:
        return pts_m, cam_m, {"applied": False, "reason": "scipy_unavailable"}

    try:
        workers = max(1, min(12, int(num_threads) if num_threads > 0 else (os.cpu_count() or 6)))
        pts = pts_m.astype(np.float64, copy=True)
        cams = cam_m.astype(np.float64, copy=True)
        wf_in = (
            np.clip(np.nan_to_num(wf_arr.astype(np.float64), nan=1.0), 0.03, 1.0)
            if (wf_arr is not None and len(wf_arr) == n_pts)
            else np.ones(n_pts, dtype=np.float64)
        )

        same_c = np.all(np.abs(np.diff(cams, axis=0)) < 1e-6, axis=1)
        fid = np.empty(n_pts, dtype=np.int32)
        fid[0] = 0
        fid[1:] = np.cumsum(~same_c)
        n_fr = int(fid[-1]) + 1
        if n_fr < 12:
            return pts_m, cam_m, {"applied": False, "reason": f"too_few_frames_{n_fr}"}

        fr_start = np.r_[0, np.flatnonzero(~same_c) + 1]
        fr_cam = cams[fr_start]
        fr_cnt = np.bincount(fid, minlength=n_fr)
        fr_cent = np.column_stack([
            np.bincount(fid, weights=pts[:, c], minlength=n_fr) / np.maximum(1, fr_cnt) for c in range(3)
        ])

        sw_id_fr = np.zeros(n_fr, dtype=np.int32)
        cur_sw = 0
        cur_len = 1
        for i in range(1, n_fr):
            dc = float(np.linalg.norm(fr_cam[i] - fr_cam[i - 1]))
            ds = float(np.linalg.norm(fr_cent[i] - fr_cent[i - 1]))
            if dc > 0.025 or ds > 0.018 or cur_len >= 24:
                cur_sw += 1
                cur_len = 1
            else:
                cur_len += 1
            sw_id_fr[i] = cur_sw
        n_s = cur_sw + 1
        if n_s < 3:
            return pts_m, cam_m, {"applied": False, "reason": f"too_few_passes_{n_s}"}
        sw_of_pt = sw_id_fr[fid]

        w_albedo = np.ones(n_pts, dtype=np.float64)
        if q8_arr is not None and len(q8_arr) == n_pts:
            qf = q8_arr.astype(np.float64)
            dq = np.zeros(n_pts, dtype=np.float64)
            dq[1:] = np.where(same_c, np.abs(np.diff(qf)), 0.0)
            dq[:-1] = np.maximum(dq[:-1], np.where(same_c, np.abs(np.diff(qf)), 0.0))
            w_albedo = np.clip(np.exp(-0.5 * (dq / 28.0) ** 2), 0.15, 1.0)

        v0 = 0.00025
        ijk0 = np.floor(pts / v0).astype(np.int64)
        ijkr0 = ijk0 - ijk0.min(axis=0)
        sy0 = int(ijkr0[:, 1].max()) + 2
        sz0 = int(ijkr0[:, 2].max()) + 2
        _, inv0, cnt0 = np.unique((ijkr0[:, 0] * sy0 + ijkr0[:, 1]) * sz0 + ijkr0[:, 2], return_inverse=True, return_counts=True)
        nc0 = len(cnt0)
        wsum0 = np.maximum(np.bincount(inv0, weights=wf_in, minlength=nc0), 1e-9)
        pc0 = np.column_stack([np.bincount(inv0, weights=pts[:, c] * wf_in, minlength=nc0) / wsum0 for c in range(3)])
        cc0 = np.column_stack([np.bincount(inv0, weights=cams[:, c] * wf_in, minlength=nc0) / wsum0 for c in range(3)])
        tr0 = cKDTree(pc0)
        r_m = 0.0022
        dm, im = tr0.query(pc0, k=min(36, nc0), distance_upper_bound=r_m, workers=workers)
        vm = (im < nc0) & np.isfinite(dm)
        sim = np.where(vm, im, 0)
        wm = np.where(vm, np.exp(-0.5 * (np.minimum(dm, r_m) / (0.55 * r_m)) ** 2), 0.0)
        wms = np.maximum(wm.sum(axis=1, keepdims=True), 1e-12)
        mu_m = (pc0[sim] * wm[:, :, None]).sum(axis=1) / wms
        dfm = pc0[sim] - mu_m[:, None, :]
        covm = np.einsum("mk,mki,mkj->mij", wm, dfm, dfm) / wms[:, :, None]
        _, evec = np.linalg.eigh(covm)
        n_m = evec[:, :, 0]
        n_m[np.sum(n_m * (cc0 - pc0), axis=1) < 0] *= -1.0
        pt_n0 = n_m[inv0]
        h_pt0 = np.clip(np.sum((pts - mu_m[inv0]) * pt_n0, axis=1), -0.00055, 0.00055)
        vdir = cams - pts
        vdir /= np.maximum(1e-6, np.linalg.norm(vdir, axis=1, keepdims=True))
        cos_i0 = np.clip(np.sum(pt_n0 * vdir, axis=1), 0.05, 1.0)

        step3 = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        brk = (~same_c) | (step3 > 0.0006)
        seg = np.empty(n_pts, dtype=np.int32)
        seg[0] = 0
        seg[1:] = np.cumsum(brk)
        h_sm = h_pt0.copy()
        ws_sm = np.ones(n_pts, dtype=np.float64)
        for off in (-1, 1):
            s0, s1 = (slice(0, n_pts - off), slice(off, n_pts)) if off > 0 else (slice(-off, n_pts), slice(0, n_pts + off))
            ok = (seg[s0] == seg[s1]) & (np.abs(h_pt0[s1] - h_pt0[s0]) < 0.00018)
            w1 = np.where(ok, 0.65, 0.0)
            h_sm[s0] += w1 * h_pt0[s1]
            ws_sm[s0] += w1
        h_sm /= ws_sm

        sw_T1 = np.zeros((n_s, 3), dtype=np.float64)
        sw_T2 = np.zeros((n_s, 3), dtype=np.float64)
        sw_indices = [np.flatnonzero(sw_of_pt == k) for k in range(n_s)]
        for k, idx_k in enumerate(sw_indices):
            if len(idx_k) < 120:
                continue
            nk = pt_n0[idx_k]
            _, ev_k = np.linalg.eigh((nk.T @ nk) / len(idx_k))
            sw_T1[k] = ev_k[:, 0]
            sw_T2[k] = ev_k[:, 1]

        total_shift = np.zeros((n_s, 3), dtype=np.float64)
        passes = [
            (0.24, 0.14, 6, 0.18, 0.010, 0.95, 1.4),
            (0.16, 0.06, 5, 0.22, 0.006, 1.00, 1.8),
            (0.12, 0.03, 4, 0.25, 0.003, 1.05, 2.2),
            (0.10, 0.015, 4, 0.26, 0.002, 1.05, 2.5),
        ]
        total_moved = 0
        for vox_mm, step_mm, hn, min_r, min_gain, max_tot, lam_n in passes:
            v = vox_mm * 1e-3
            w_ref_pt = wf_in * w_albedo * (cos_i0 ** 6)
            ijk = np.floor(pts / v).astype(np.int64)
            ijkr = ijk - ijk.min(axis=0)
            sy = int(ijkr[:, 1].max()) + 2
            sz = int(ijkr[:, 2].max()) + 2
            _, inv_v, cnt_v = np.unique((ijkr[:, 0] * sy + ijkr[:, 1]) * sz + ijkr[:, 2], return_inverse=True, return_counts=True)
            nv = len(cnt_v)
            sum_w = np.bincount(inv_v, weights=w_ref_pt, minlength=nv)
            sum_wh = np.bincount(inv_v, weights=w_ref_pt * h_sm, minlength=nv)
            w_geo = np.maximum(np.bincount(inv_v, weights=wf_in, minlength=nv), 1e-9)
            ref_xyz = np.column_stack([np.bincount(inv_v, weights=pts[:, c] * wf_in, minlength=nv) / w_geo for c in range(3)])
            ref_n = np.column_stack([np.bincount(inv_v, weights=wf_in * pt_n0[:, c], minlength=nv) for c in range(3)])
            ref_n /= np.maximum(1e-9, np.linalg.norm(ref_n, axis=1, keepdims=True))
            tree_ref = cKDTree(ref_xyz)

            offs = np.arange(-hn, hn + 1) * (step_mm * 1e-3)
            g1, g2 = np.meshgrid(offs, offs, indexing="ij")
            g1f = g1.ravel()
            g2f = g2.ravel()
            idx_zero = int(np.argmin(g1f * g1f + g2f * g2f))

            d_shift_pass = np.zeros((n_s, 3), dtype=np.float64)
            moved = 0
            for k, idx_k in enumerate(sw_indices):
                if len(idx_k) < 250:
                    continue
                ik = idx_k[(cos_i0[idx_k] > 0.42) & (w_albedo[idx_k] > 0.35)]
                if len(ik) < 160:
                    continue
                hi_rel = ik[np.abs(h_sm[ik]) > 0.000025]
                if len(hi_rel) >= 350:
                    ik_s = np.unique(np.concatenate([hi_rel[:: max(1, len(hi_rel) // 600)], ik[:: max(1, len(ik) // 220)]]))
                else:
                    ik_s = ik[:: max(1, len(ik) // 800)]
                pk_s = pts[ik_s]
                hk_s = h_sm[ik_s]
                nk_s = pt_n0[ik_s]
                wk_s = wf_in[ik_s] * w_albedo[ik_s] * (cos_i0[ik_s] ** 2)
                M = len(ik_s)

                vk_all = inv_v[idx_k]
                wk_all = w_ref_pt[idx_k]
                uk_own, inv_own = np.unique(vk_all, return_inverse=True)
                sub_wh = np.bincount(inv_own, weights=wk_all * h_sm[idx_k])
                sub_w = np.bincount(inv_own, weights=wk_all)
                sum_wh[uk_own] -= sub_wh
                sum_w[uk_own] -= sub_w

                d_vecs = g1f[:, None] * sw_T1[k][None, :] + g2f[:, None] * sw_T2[k][None, :]
                nk_sub = pt_n0[idx_k[:: max(1, len(idx_k) // 500)]]
                norm_proj = nk_sub @ d_vecs.T
                norm_rms_mm = np.sqrt(np.mean(norm_proj * norm_proj, axis=0)) * 1000.0
                cand_ok = np.flatnonzero(norm_rms_mm <= 0.28)
                if len(cand_ok) < 2:
                    sum_wh[uk_own] += sub_wh
                    sum_w[uk_own] += sub_w
                    continue

                q_pts = (pk_s[None, :, :] + d_vecs[cand_ok, None, :]).reshape(-1, 3)
                dd, ii = tree_ref.query(q_pts, k=1, distance_upper_bound=2.4 * v, workers=workers)
                dd = dd.reshape(len(cand_ok), M)
                ii = ii.reshape(len(cand_ok), M)
                in_b = (ii < nv) & np.isfinite(dd)
                ii_c = np.where(in_b, ii, 0)
                hit = in_b & (sum_w[ii_c] > 1e-4) & (np.sum(ref_n[ii_c] * nk_s[None, :, :], axis=2) > 0.78)
                hr = np.where(hit, sum_wh[ii_c] / np.maximum(sum_w[ii_c], 1e-9), 0.0)
                w_m = np.where(hit, wk_s[None, :] * np.exp(-0.5 * (np.minimum(dd, 2.4 * v) / (1.1 * v)) ** 2), 0.0)
                w_cnt = hit.sum(axis=1)
                ws = np.maximum(w_m.sum(axis=1), 1e-9)
                mu_a = np.sum(w_m * hk_s[None, :], axis=1) / ws
                mu_b = np.sum(w_m * hr, axis=1) / ws
                da = np.where(hit, hk_s[None, :] - mu_a[:, None], 0.0)
                db = np.where(hit, hr - mu_b[:, None], 0.0)
                num = np.sum(w_m * da * db, axis=1)
                den = np.sqrt(np.maximum(1e-18, np.sum(w_m * da * da, axis=1) * np.sum(w_m * db * db, axis=1)))
                ncc_c = np.where(w_cnt >= max(50, int(0.20 * M)), num / den, -1.0)
                sum_wh[uk_own] += sub_wh
                sum_w[uk_own] += sub_w

                z_loc = int(np.argmin(np.abs(cand_ok - idx_zero)))
                sh_mm2 = (g1f[cand_ok] * 1e3) ** 2 + (g2f[cand_ok] * 1e3) ** 2
                score = ncc_c - lam_n * (norm_rms_mm[cand_ok] ** 2) - 0.010 * sh_mm2
                bi_loc = int(np.argmax(score))
                r0 = float(ncc_c[z_loc])
                rb = float(ncc_c[bi_loc])
                if rb >= min_r and (rb - r0) >= min_gain:
                    d_best = d_vecs[cand_ok[bi_loc]].copy()
                    if float(np.linalg.norm(total_shift[k] + d_best)) <= max_tot * 1e-3:
                        d_shift_pass[k] = 0.80 * d_best
                        moved += 1

            if moved > 0:
                total_moved += moved
                d_shift_pass -= np.mean(d_shift_pass, axis=0)
                total_shift += d_shift_pass
                pts += d_shift_pass[sw_of_pt]
                cams += d_shift_pass[sw_of_pt]

                dd_n, ii_n = tree_ref.query(pts, k=1, distance_upper_bound=0.0006, workers=workers)
                ok_n = (ii_n < nv) & np.isfinite(dd_n)
                ii_nc = np.where(ok_n, ii_n, 0)
                rn = np.where(ok_n, np.sum((pts - ref_xyz[ii_nc]) * ref_n[ii_nc], axis=1), 0.0)
                wn_r = np.where(ok_n & (np.abs(rn) < 0.00025), wf_in * (cos_i0 ** 2) / (1.0 + (rn / 0.00006) ** 2), 0.0)
                H3 = np.zeros((n_s, 3, 3), dtype=np.float64)
                g3 = np.zeros((n_s, 3), dtype=np.float64)
                rn_vec = ref_n[ii_nc]
                for a in range(3):
                    g3[:, a] = np.bincount(sw_of_pt, weights=wn_r * rn_vec[:, a] * rn, minlength=n_s)
                    for b in range(a, 3):
                        hab = np.bincount(sw_of_pt, weights=wn_r * rn_vec[:, a] * rn_vec[:, b], minlength=n_s)
                        H3[:, a, b] = hab
                        H3[:, b, a] = hab
                for a in range(3):
                    H3[:, a, a] += 50.0
                dt_n = np.clip(-np.linalg.solve(H3, g3[:, :, None])[:, :, 0], -0.00025, 0.00025)
                dt_n -= np.mean(dt_n, axis=0)
                pts += dt_n[sw_of_pt]
                cams += dt_n[sw_of_pt]

        if total_moved == 0:
            return pts_m, cam_m, {"applied": False, "reason": "no_passes_improved", "passes": n_s, "elapsed_s": round(time.time() - t0, 2)}

        sh_norms_mm = np.linalg.norm(total_shift, axis=1) * 1000.0
        nz = sh_norms_mm[sh_norms_mm > 1e-4]
        return pts.astype(np.float32), cams.astype(np.float32), {
            "applied": True,
            "passes": int(n_s),
            "passes_moved_total": int(total_moved),
            "med_shift_mm": round(float(np.median(nz)) if len(nz) > 0 else 0.0, 3),
            "max_shift_mm": round(float(np.max(sh_norms_mm)), 3),
            "q8_albedo_guard": bool(q8_arr is not None and len(q8_arr) == n_pts),
            "elapsed_s": round(time.time() - t0, 2),
        }
    except Exception as e:
        return pts_m, cam_m, {"applied": False, "reason": f"exception:{e}"}


def estimate_cloud_scale_and_noise(
    pts_m: np.ndarray,
    cams_m: np.ndarray,
    workers: int = 8,
) -> Dict[str, float]:
    """
    Measures a point cloud's exact physical sampling pitch (`d_k2_mm`, `d_k5_mm`),
    median camera standoff (`z_med_mm`), and empirical flat-patch depth noise floor
    (`sigma_raw_mm = 1.4826 * MAD`) in < 0.4 s for 1-fits-all scale-invariant denoising.
    """
    from scipy.spatial import cKDTree  # type: ignore

    t0 = time.time()
    n = len(pts_m)
    tr = cKDTree(pts_m)
    stride = max(1, n // 60000)
    sub = pts_m[::stride]
    d6, _ = tr.query(sub, k=min(6, n), workers=workers)
    d_k2_mm = float(np.median(d6[:, 1]) * 1000.0) if d6.shape[1] >= 2 else 0.15
    d_k5_mm = float(np.median(d6[:, min(4, d6.shape[1] - 1)]) * 1000.0)
    z_med_mm = float(np.median(np.linalg.norm(pts_m[::stride] - cams_m[::stride], axis=1)) * 1000.0)

    r_est = float(np.clip(4.5 * d_k5_mm, 0.25, 1.50)) * 1e-3
    stride_n = max(1, n // 25000)
    sub_n = pts_m[::stride_n]
    dn, inb = tr.query(sub_n, k=min(18, n), distance_upper_bound=r_est, workers=workers)
    vld = (inb < n) & np.isfinite(dn)
    ok = vld.sum(axis=1) >= 10
    sigma_raw_mm = max(0.015, 0.30 * d_k5_mm)
    if int(np.count_nonzero(ok)) >= 100:
        si = np.where(vld[ok], inb[ok], 0)
        nb = pts_m[si]
        w = vld[ok].astype(np.float64)
        ws = np.maximum(w.sum(axis=1, keepdims=True), 1.0)
        mu = (nb * w[:, :, None]).sum(axis=1) / ws
        df = (nb - mu[:, None, :]) * w[:, :, None]
        cov = np.einsum("mki,mkj->mij", df, df) / ws[:, :, None]
        ev, vec = np.linalg.eigh(cov)
        planarity = (ev[:, 1] - ev[:, 0]) / np.maximum(ev[:, 2], 1e-12)
        flat = planarity > 0.72
        if int(np.count_nonzero(flat)) >= 80:
            n_pl = vec[flat, :, 0]
            all_res_mm = np.abs(np.sum((nb[flat] - mu[flat, None, :]) * n_pl[:, None, :], axis=2)) * 1000.0
            mad_mm = float(np.median(all_res_mm[vld[ok][flat]]))
            sigma_raw_mm = float(np.clip(1.4826 * mad_mm, 0.008, 0.50))
    return {
        "d_k2_mm": d_k2_mm,
        "d_k5_mm": d_k5_mm,
        "z_med_mm": z_med_mm,
        "sigma_raw_mm": sigma_raw_mm,
        "est_s": round(time.time() - t0, 3),
    }


def derive_one_fits_all_aniso_params(
    stats: Dict[str, float],
    scale_mult: float = 1.0,
) -> Dict[str, Any]:
    """
    Derives every AnisoMLS + ISO 16610-31 Tukey + MicroDisp kernel from dimensionless ratios
    of `(d_k5_mm, sigma_raw_mm)` so closer macro scans automatically tighten down to ~35-40 um
    while coarser scans stay smooth without any pre-scan mode switch.
    """
    sm = float(np.clip(scale_mult, 0.50, 1.80))
    d_nn = float(stats["d_k5_mm"])
    sig = float(stats["sigma_raw_mm"])
    noise_fac = float(np.clip(math.sqrt(max(sig, 0.008) / 0.030), 0.55, 2.20))

    proxy_mm = float(np.clip(0.62 * d_nn, 0.035, 0.24))
    sig_flat = float(np.clip(3.20 * d_nn * noise_fac * sm, 0.14, 1.35))
    sig_along = float(max(sig_flat, np.clip(3.75 * d_nn * noise_fac * sm, 0.18, 1.50)))
    sig_across = float(np.clip(0.72 * d_nn * (0.75 + 0.25 * noise_fac) * sm, 0.038, 0.28))
    sig_corner = float(1.45 * sig_across)
    rn_macro_mm = float(np.clip(4.2 * d_nn, 0.22, 1.30))
    r_g_mm = float(np.clip(1.9 * d_nn, 0.11, 0.60))
    rst_mm = float(np.clip(3.1 * d_nn, 0.18, 0.90))
    s_ref = float(np.clip(0.055 * (0.70 + 0.30 * noise_fac), 0.032, 0.095))
    c_tukey_0 = float(np.clip(4.685 * sig, 0.055, 0.65))
    c_tukey_1 = float(0.68 * c_tukey_0)
    sd_0 = float(np.clip(6.5 * sig, 0.10, 0.85))
    sd_1 = float(0.68 * sd_0)
    sig_blend_mm = float(np.clip(0.95 * d_nn * sm, 0.045, 0.32))
    bilat_n = 2 if (noise_fac >= 0.85 and sm >= 0.85) else 1
    bilat_v = 2 if (noise_fac >= 0.85 and sm >= 0.85) else 1
    bilat_deg = float(np.clip(11.0 * (0.80 + 0.20 * noise_fac), 8.5, 16.0))
    return {
        "d_nn": d_nn,
        "sig": sig,
        "noise_fac": noise_fac,
        "scale_mult": sm,
        "proxy_mm": proxy_mm,
        "sig_flat": sig_flat,
        "sig_along": sig_along,
        "sig_across": sig_across,
        "sig_corner": sig_corner,
        "rn_macro_mm": rn_macro_mm,
        "r_g_mm": r_g_mm,
        "rst_mm": rst_mm,
        "s_ref": s_ref,
        "c_tukey_0": c_tukey_0,
        "c_tukey_1": c_tukey_1,
        "sd_0": sd_0,
        "sd_1": sd_1,
        "sig_blend_mm": sig_blend_mm,
        "bilat_n": bilat_n,
        "bilat_v": bilat_v,
        "bilat_deg": bilat_deg,
    }


def _clean_cloud_aniso_iso_tukey(
    pts_in: np.ndarray,
    cams_in: np.ndarray,
    wf_in: Optional[np.ndarray],
    n_in: int,
    out_xyz_f32_path: Path,
    out_cam_f32_path: Path,
    out_nrm_f32_path: Optional[Path],
    out_sdist_f32_path: Optional[Path],
    out_proxy_npz_path: Optional[Path],
    scale_mult: float,
    sss_comp_mm: float,
    sss_wall_only: bool,
    floater_cull_mm: float,
    preview_stride: int,
    workers: int,
    t0: float,
) -> Dict[str, Any]:
    """
    1-Fits-All Scale-Invariant Local-Density Grazing-Gated Structure-Tensor Anisotropic
    ISO 16610-31 Tukey-Biweight MLS denoiser with optional proxy-field persistence for
    direct Micro-Displacement surface meshing.
    """
    from scipy.spatial import cKDTree  # type: ignore

    p_stride = max(1, min(6, int(preview_stride)))
    pts_raw = pts_in[::p_stride].copy() if (p_stride > 1 and len(pts_in) >= 4096) else pts_in.copy()
    cams = cams_in[::p_stride].copy() if (p_stride > 1 and len(cams_in) >= 4096) else cams_in.copy()
    if wf_in is not None:
        w_pt = (wf_in[::p_stride].copy() if (p_stride > 1 and len(wf_in) >= 4096) else wf_in.copy())
    else:
        w_pt = np.ones(len(pts_raw), dtype=np.float64)

    stats = estimate_cloud_scale_and_noise(pts_raw, cams, workers=workers)
    cfg = derive_one_fits_all_aniso_params(stats, scale_mult=scale_mult)
    pts = pts_raw.copy()
    n_s = len(pts)

    vecs_s = pts - cams
    rs_s = np.linalg.norm(vecs_s, axis=1)
    dirs_s = vecs_s / np.maximum(1e-6, rs_s[:, None])
    same_cam = np.all(np.abs(np.diff(cams, axis=0)) < 1e-6, axis=1)
    step_d3 = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    step_dr = np.abs(np.diff(rs_s))
    max_1d_d3_mm = min(0.16, 1.4 * cfg["d_nn"])
    max_1d_dr_mm = float(np.clip(2.6 * cfg["sig"], 0.04, 0.30))
    sig_1d_dr_mm = 0.50 * max_1d_dr_mm
    sub_break = (~same_cam) | (step_d3 > max_1d_d3_mm * 1.25e-3) | (step_dr > max_1d_dr_mm * 1e-3)
    seg_id = np.empty(n_s, dtype=np.int32)
    seg_id[0] = 0
    seg_id[1:] = np.cumsum(sub_break)
    r_acc = rs_s.copy()
    w_sum = np.ones(n_s, dtype=np.float64)
    for off in (-1, 1):
        s0, s1 = (slice(0, n_s - off), slice(off, n_s)) if off > 0 else (slice(-off, n_s), slice(0, n_s + off))
        same_seg = seg_id[s0] == seg_id[s1]
        if not np.any(same_seg):
            continue
        d3_mm = np.linalg.norm(pts[s1] - pts[s0], axis=1) * 1000.0
        dr_mm = np.abs(rs_s[s1] - rs_s[s0]) * 1000.0
        ok_1d = same_seg & (d3_mm < max_1d_d3_mm) & (dr_mm < max_1d_dr_mm)
        w_1d = np.where(ok_1d, 0.40 * np.exp(-0.5 * ((dr_mm / max(1e-4, sig_1d_dr_mm)) ** 2)), 0.0)
        r_acc[s0] += w_1d * rs_s[s1]
        w_sum[s0] += w_1d
    pts = cams + dirs_s * (r_acc / w_sum)[:, None]

    gvox_m = float(np.clip(5.0 * cfg["d_nn"], 0.30, 1.50)) * 1e-3
    ijk0 = np.floor(pts / gvox_m).astype(np.int64)
    ijkr0 = ijk0 - ijk0.min(axis=0)
    sy0 = int(ijkr0[:, 1].max()) + 2
    sz0 = int(ijkr0[:, 2].max()) + 2
    _, inv0, cnt0 = np.unique((ijkr0[:, 0] * sy0 + ijkr0[:, 1]) * sz0 + ijkr0[:, 2], return_inverse=True, return_counts=True)
    nv0 = len(cnt0)
    p0 = np.column_stack([np.bincount(inv0, weights=pts[:, c], minlength=nv0) / cnt0 for c in range(3)])
    c0 = np.column_stack([np.bincount(inv0, weights=cams[:, c], minlength=nv0) / cnt0 for c in range(3)])
    tr0 = cKDTree(p0)
    d0, i0 = tr0.query(p0, k=min(20, nv0), distance_upper_bound=2.0 * gvox_m, workers=workers)
    v0 = (i0 < nv0) & np.isfinite(d0)
    si0 = np.where(v0, i0, 0)
    w0 = np.where(v0, 1.0, 0.0)
    ws0 = np.maximum(w0.sum(axis=1, keepdims=True), 1.0)
    m0 = (p0[si0] * w0[:, :, None]).sum(axis=1) / ws0
    df0 = p0[si0] - m0[:, None, :]
    cov0 = np.einsum("mk,mki,mkj->mij", w0, df0, df0) / ws0[:, :, None]
    _, ev0 = np.linalg.eigh(cov0)
    n0 = ev0[:, :, 0]
    n0[np.sum(n0 * (c0 - p0), axis=1) < 0] *= -1.0
    vdir = cams - pts
    vdir /= np.maximum(1e-6, np.linalg.norm(vdir, axis=1, keepdims=True))
    cos_pt = np.clip(np.sum(n0[inv0] * vdir, axis=1), 0.05, 1.0)
    cos_max_v = np.zeros(nv0, dtype=np.float64)
    np.maximum.at(cos_max_v, inv0, cos_pt)
    gap = np.maximum(0.0, cos_max_v[inv0] - cos_pt - 0.12)
    w_pt = w_pt * np.clip(np.exp(-0.5 * (gap / 0.10) ** 2), 0.12, 1.0)

    ray_dir = pts - cams
    ray_dir /= np.maximum(1e-6, np.linalg.norm(ray_dir, axis=1, keepdims=True))
    sig_n2 = float((2.0 * np.sin(np.deg2rad(22.0 * 0.5))) ** 2)
    cam_q = np.floor(cams / 0.020).astype(np.int64)
    cam_q -= cam_q.min(axis=0)
    cy_s = int(cam_q[:, 1].max()) + 2
    cz_s = int(cam_q[:, 2].max()) + 2
    _, view_id = np.unique((cam_q[:, 0] * cy_s + cam_q[:, 1]) * cz_s + cam_q[:, 2], return_inverse=True)
    view_id = view_id.astype(np.int32)

    proxy_mm = cfg["proxy_mm"]
    r_search_mm = float(np.clip(max(cfg["sig_flat"], cfg["sig_along"]) * 1.95 + 0.10, 0.35, 2.60))

    pr = npr = E_across = E_along = pc_s = pv_s = u_sc_arr = v_sc_arr = loc_scale = inv_s = None
    for p_i in range(2):
        c_tukey = cfg["c_tukey_0"] if p_i == 0 else cfg["c_tukey_1"]
        cur_s_flat = cfg["sig_flat"] * (1.0 if p_i == 0 else 0.85)
        cur_s_along = cfg["sig_along"] * (1.0 if p_i == 0 else 0.88)
        cur_s_across = cfg["sig_across"]
        cur_s_corner = cfg["sig_corner"]
        rm = r_search_mm * 1e-3
        sd2 = ((cfg["sd_0"] if p_i == 0 else cfg["sd_1"]) * 1e-3) ** 2

        ijk = np.floor(pts * (1000.0 / proxy_mm)).astype(np.int64)
        ijkr = ijk - ijk.min(axis=0)
        sy = int(ijkr[:, 1].max()) + 2
        sz = int(ijkr[:, 2].max()) + 2
        _, inv_s, cnts_s = np.unique((ijkr[:, 0] * sy + ijkr[:, 1]) * sz + ijkr[:, 2], return_inverse=True, return_counts=True)
        nr = len(cnts_s)
        ck = cnts_s.astype(np.float64)
        wc = np.maximum(np.bincount(inv_s, weights=w_pt), 1e-9)
        pr = np.column_stack([np.bincount(inv_s, weights=pts[:, c] * w_pt) / wc for c in range(3)])
        cr = np.column_stack([np.bincount(inv_s, weights=cams[:, c] * w_pt) / wc for c in range(3)])
        cv_key = (inv_s.astype(np.int64) << 24) | (view_id.astype(np.int64) & 0xFFFFFF)
        cnvw = np.bincount((np.unique(cv_key) >> 24).astype(np.int32), minlength=nr).astype(np.float64)

        tr = cKDTree(pr)
        rn_macro = cfg["rn_macro_mm"] * 1e-3
        dn, inn = tr.query(pr, k=min(28, nr), distance_upper_bound=rn_macro, workers=workers)
        vn = (inn < nr) & np.isfinite(dn)
        si_n = np.where(vn, inn, 0)
        wn = np.where(vn, np.exp(-0.5 * (np.minimum(dn, rn_macro) / (0.55 * rn_macro)) ** 2) * np.sqrt(np.maximum(cnvw[si_n], 1.0)), 0.0)
        wns = np.maximum(wn.sum(axis=1, keepdims=True), 1e-12)
        mun = (pr[si_n] * wn[:, :, None]).sum(axis=1) / wns
        dfn = pr[si_n] - mun[:, None, :]
        covn = np.einsum("mk,mki,mkj->mij", wn, dfn, dfn) / wns[:, :, None]
        _, evn = np.linalg.eigh(covn)
        npr = evn[:, :, 0]
        npr[np.sum(npr * (cr - pr), axis=1) < 0.0] *= -1.0

        d_loc = dn[:, min(5, dn.shape[1] - 1)]
        fin_l = np.isfinite(d_loc)
        d_med_l = float(np.median(d_loc[fin_l])) if np.any(fin_l) else rn_macro * 0.5
        z_loc_m = np.linalg.norm(pr - cr, axis=1)
        z_med_m = max(0.05, float(np.median(z_loc_m)))
        z_fac = np.clip(z_loc_m / z_med_m, 0.55, 1.60)
        dens_fac = np.where(fin_l, d_loc / max(1e-6, d_med_l), 1.0)
        loc_scale = np.clip(np.sqrt(np.clip(dens_fac, 0.45, 2.2) * z_fac), 0.55, 1.65)

        vc = cr - pr
        vc /= np.maximum(1e-6, np.linalg.norm(vc, axis=1, keepdims=True))
        wrb = np.sqrt(np.maximum(cnvw, 1.0)) * np.clip(wc / np.maximum(ck, 1.0), 0.03, 1.0) * (np.clip(np.sum(npr * vc, axis=1), 0.15, 1.0) ** 2)

        ref_v = np.where((np.abs(npr[:, 2]) < 0.9)[:, None], np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
        T1 = np.cross(npr, ref_v)
        T1 /= np.maximum(1e-9, np.linalg.norm(T1, axis=1, keepdims=True))
        T2 = np.cross(npr, T1)

        r_g = cfg["r_g_mm"] * 1e-3
        dg, ig = tr.query(pr, k=min(18, nr), distance_upper_bound=r_g, workers=workers)
        vg = (ig < nr) & np.isfinite(dg)
        sig_i = np.where(vg, ig, 0)
        dpg = pr[sig_i] - pr[:, None, :]
        ug = np.sum(dpg * T1[:, None, :], axis=2) * 1000.0
        vg_c = np.sum(dpg * T2[:, None, :], axis=2) * 1000.0
        hg = np.sum(dpg * npr[:, None, :], axis=2) * 1000.0
        w_g = np.where(vg, np.exp(-0.5 * (np.minimum(dg, r_g) / (0.55 * r_g)) ** 2) * wrb[sig_i], 0.0)
        Bg = np.stack([np.ones_like(ug), ug, vg_c], axis=2)
        Bgw = Bg * w_g[:, :, None]
        ATAg = np.einsum("mki,mkj->mij", Bgw, Bg)
        wsg = np.maximum(w_g.sum(axis=1), 1e-9)
        ATAg += np.diag([1e-6, 0.015, 0.015])[None, :, :] * wsg[:, None, None] + np.eye(3)[None] * 1e-9
        cg = np.linalg.solve(ATAg, np.einsum("mki,mk->mi", Bgw, hg)[:, :, None])[:, :, 0]
        grad3 = cg[:, 1:2] * T1 + cg[:, 2:3] * T2
        h0_dev = np.abs(np.sum((pr - mun) * npr, axis=1)) * 1000.0

        rst = cfg["rst_mm"] * 1e-3
        dst, ist = tr.query(pr, k=min(28, nr), distance_upper_bound=rst, workers=workers)
        vst = (ist < nr) & np.isfinite(dst)
        sist = np.where(vst, ist, 0)
        wst = np.where(vst, np.exp(-0.5 * (np.minimum(dst, rst) / (0.55 * rst)) ** 2) * wrb[sist], 0.0)
        wst_sum = np.maximum(wst.sum(axis=1), 1e-9)
        g_nb = grad3[sist]
        gu_nb = np.sum(g_nb * T1[:, None, :], axis=2)
        gv_nb = np.sum(g_nb * T2[:, None, :], axis=2)
        J11 = np.sum(wst * gu_nb * gu_nb, axis=1) / wst_sum
        J12 = np.sum(wst * gu_nb * gv_nb, axis=1) / wst_sum
        J22 = np.sum(wst * gv_nb * gv_nb, axis=1) / wst_sum
        trJ = J11 + J22
        det_term = np.sqrt(np.maximum(0.0, (J11 - J22) ** 2 + 4.0 * J12 * J12))
        lam1 = 0.5 * (trJ + det_term)
        lam2 = 0.5 * (trJ - det_term)
        ang_e1 = 0.5 * np.arctan2(2.0 * J12, J11 - J22)
        ca, sa = np.cos(ang_e1), np.sin(ang_e1)
        E_across = ca[:, None] * T1 + sa[:, None] * T2
        E_along = -sa[:, None] * T1 + ca[:, None] * T2

        s_ref2 = cfg["s_ref"] ** 2
        f1 = np.clip(lam1 / (lam1 + s_ref2), 0.0, 1.0)
        h_thr = 0.72 * cfg["sig"]
        f_h = np.clip((h0_dev - h_thr) / max(0.02, 1.6 * cfg["sig"]), 0.0, 1.0)
        f1 = np.maximum(f1, 0.78 * f_h)
        f2 = np.clip(lam2 / (lam2 + 1.8 * s_ref2), 0.0, 1.0)

        sig_acr_cell = (cur_s_flat * (1.0 - f1) + cur_s_across * f1) * loc_scale
        sig_aln_cell = ((cur_s_flat * (1.0 - f1) + cur_s_along * f1) * (1.0 - f2) + cur_s_corner * f2) * loc_scale

        kq = min(115, nr)
        pc_s = np.zeros((nr, 6), dtype=np.float64)
        pv_s = np.zeros(nr, dtype=bool)
        u_sc_arr = np.maximum(0.055, sig_acr_cell * 1.4)
        v_sc_arr = np.maximum(0.075, sig_aln_cell * 1.4)

        for st_i in range(0, nr, 10000):
            en_i = min(nr, st_i + 10000)
            qp = pr[st_i:en_i]
            qn = npr[st_i:en_i]
            ea = E_across[st_i:en_i]
            el = E_along[st_i:en_i]
            sa_c = sig_acr_cell[st_i:en_i]
            sl_c = sig_aln_cell[st_i:en_i]
            usc = u_sc_arr[st_i:en_i]
            vsc = v_sc_arr[st_i:en_i]
            dd, ii = tr.query(qp, k=kq, distance_upper_bound=rm, workers=workers)
            vld = (ii < nr) & np.isfinite(dd)
            ok = vld.sum(axis=1) >= 6
            if not np.any(ok):
                continue
            vi = np.nonzero(ok)[0]
            si = np.where(vld[vi], ii[vi], 0)
            dp = pr[si] - qp[vi, None, :]
            ua_mm = np.sum(dp * ea[vi, None, :], axis=2) * 1000.0
            vl_mm = np.sum(dp * el[vi, None, :], axis=2) * 1000.0
            dh_m = np.sum(dp * qn[vi, None, :], axis=2)
            dn2 = np.sum((npr[si] - qn[vi, None, :]) ** 2, axis=2)
            ell2 = (ua_mm / sa_c[vi, None]) ** 2 + (vl_mm / sl_c[vi, None]) ** 2
            wb = np.where(
                vld[vi] & (ell2 < 9.0),
                np.exp(-0.5 * np.minimum(ell2, 16.0) - 0.5 * (dh_m * dh_m) / sd2 - 0.5 * dn2 / sig_n2) * wrb[si],
                0.0,
            )
            good = wb.sum(axis=1) > 1e-6
            if not np.any(good):
                continue
            gi = vi[good]
            wb = wb[good]
            ul = ua_mm[good] / usc[gi, None]
            vl = vl_mm[good] / vsc[gi, None]
            hl = dh_m[good] * 1000.0
            B = np.stack([np.ones_like(ul), ul, vl, ul * ul, ul * vl, vl * vl], axis=2)
            f1_g = f1[st_i + gi]
            q_acr = 0.014 * (1.0 - 0.80 * f1_g) + 0.003 * f1_g
            q_aln = 0.045 * (1.0 - 0.50 * f1_g) + 0.025 * f1_g
            reg_vec = np.stack([
                np.full(len(gi), 1e-6),
                np.full(len(gi), 1e-4),
                np.full(len(gi), 1e-4),
                q_acr,
                0.5 * (q_acr + q_aln),
                q_aln,
            ], axis=1)
            wg = wb
            for irls_it in range(3):
                Bw = B * wg[:, :, None]
                ATA = np.einsum("vki,vkj->vij", Bw, B)
                wsg_v = np.maximum(wg.sum(axis=1), 1e-9)
                for c_d in range(6):
                    ATA[:, c_d, c_d] += reg_vec[:, c_d] * wsg_v + 1e-9
                coef = np.linalg.solve(ATA, np.einsum("vki,vk->vi", Bw, hl)[:, :, None])[:, :, 0]
                if irls_it < 2:
                    res0 = hl - np.einsum("vki,vi->vk", B, coef)
                    u_tk = np.abs(res0) / (c_tukey * (1.0 if irls_it == 0 else 0.82))
                    w_tk = np.where(u_tk < 1.0, (1.0 - u_tk * u_tk) ** 2, 0.005)
                    wg = wb * w_tk
            pc_s[st_i + gi] = coef
            pv_s[st_i + gi] = True

        ok_pt = pv_s[inv_s]
        if np.any(ok_pt):
            io = inv_s[ok_pt]
            dpp = pts[ok_pt] - pr[io]
            up = (np.sum(dpp * E_across[io], axis=1) * 1000.0) / u_sc_arr[io]
            vp = (np.sum(dpp * E_along[io], axis=1) * 1000.0) / v_sc_arr[io]
            hp = np.sum(dpp * npr[io], axis=1) * 1000.0
            cp = pc_s[io]
            hs = cp[:, 0] + cp[:, 1] * up + cp[:, 2] * vp + cp[:, 3] * up * up + cp[:, 4] * up * vp + cp[:, 5] * vp * vp
            sn_m = (hs - hp) * 1e-3
            den = np.sum(npr[io] * ray_dir[ok_pt], axis=1)
            max_ray = float(np.clip(14.0 * cfg["sig"], 0.25, 1.50)) * 1e-3
            t_ray = np.clip(np.where(np.abs(den) >= 0.35, sn_m / np.where(np.abs(den) >= 0.35, den, -1.0), 0.0), -max_ray, max_ray)
            pts[ok_pt] = pts[ok_pt] + t_ray[:, None] * ray_dir[ok_pt]

    out_nrm = npr[inv_s].astype(np.float32) if (npr is not None and inv_s is not None) else np.zeros((len(pts), 3), dtype=np.float32)

    if out_proxy_npz_path is not None and pr is not None and pv_s is not None:
        try:
            ok_pr = pv_s
            out_proxy_npz_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_npz = out_proxy_npz_path.with_suffix(".tmp.npz")
            np.savez(
                str(tmp_npz),
                pr=pr[ok_pr].astype(np.float32),
                npr=npr[ok_pr].astype(np.float32),
                ea=E_across[ok_pr].astype(np.float32),
                el=E_along[ok_pr].astype(np.float32),
                pc=pc_s[ok_pr].astype(np.float32),
                us=u_sc_arr[ok_pr].astype(np.float32),
                vs=v_sc_arr[ok_pr].astype(np.float32),
                ls=loc_scale[ok_pr].astype(np.float32),
                cfg_json=np.array(json.dumps(cfg)),
            )
            os.replace(tmp_npz, out_proxy_npz_path)
        except Exception:
            pass

    shift_mm = np.linalg.norm(pts - pts_raw, axis=1) * 1000.0
    sdist_arr = np.column_stack([shift_mm, np.full(len(pts), 6.0, dtype=np.float64)]).astype(np.float32)
    floaters_dropped = 0
    cull_thr_mm = float(floater_cull_mm) if floater_cull_mm > 0.01 else float(np.clip(9.0 * cfg["sig"], 0.16, 0.90))
    if floater_cull_mm > 0.01 or out_sdist_f32_path is None:
        keep_fl = shift_mm <= cull_thr_mm
        if int(np.count_nonzero(keep_fl)) >= int(0.90 * len(pts)):
            floaters_dropped = int(len(pts) - np.count_nonzero(keep_fl))
            pts = pts[keep_fl]
            cams = cams[keep_fl]
            out_nrm = out_nrm[keep_fl]
            sdist_arr = sdist_arr[keep_fl]

    sss_mm_clamped = float(np.clip(float(sss_comp_mm), 0.0, 0.50))
    if sss_mm_clamped > 0.01 and len(out_nrm) == len(pts):
        nrm64 = out_nrm.astype(np.float64)
        has_n = np.linalg.norm(nrm64, axis=1) > 0.5
        if sss_wall_only:
            sss_w = np.clip((0.65 - np.abs(nrm64[:, 2])) / 0.35, 0.0, 1.0) * has_n
        else:
            sss_w = np.where(has_n & (nrm64[:, 2] >= -0.2), 1.0, 0.0)
        pts = pts + (sss_w * (sss_mm_clamped * 1e-3))[:, None] * nrm64

    out_xyz_f32_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_x = out_xyz_f32_path.with_suffix(".f32.tmp")
    tmp_c = out_cam_f32_path.with_suffix(".f32.tmp")
    np.ascontiguousarray(pts, dtype=np.float32).tofile(str(tmp_x))
    np.ascontiguousarray(cams, dtype=np.float32).tofile(str(tmp_c))
    os.replace(tmp_x, out_xyz_f32_path)
    os.replace(tmp_c, out_cam_f32_path)
    if out_nrm_f32_path is not None:
        tmp_n = out_nrm_f32_path.with_suffix(".f32.tmp")
        np.ascontiguousarray(out_nrm, dtype=np.float32).tofile(str(tmp_n))
        os.replace(tmp_n, out_nrm_f32_path)
    if out_sdist_f32_path is not None:
        tmp_s = out_sdist_f32_path.with_suffix(".f32.tmp")
        np.ascontiguousarray(sdist_arr, dtype=np.float32).tofile(str(tmp_s))
        os.replace(tmp_s, out_sdist_f32_path)

    return {
        "denoiser": "1_fits_all_aniso_iso16610_tukey",
        "quad_mls": True,
        "aniso_iso_tukey": True,
        "aniso_scale_mult": round(cfg["scale_mult"], 3),
        "auto_d_k5_um": round(cfg["d_nn"] * 1000.0, 1),
        "auto_sigma_raw_um": round(cfg["sig"] * 1000.0, 1),
        "auto_proxy_um": round(cfg["proxy_mm"] * 1000.0, 1),
        "auto_sig_flat_um": round(cfg["sig_flat"] * 1000.0, 1),
        "auto_sig_across_um": round(cfg["sig_across"] * 1000.0, 1),
        "auto_tukey_um": round(cfg["c_tukey_0"] * 1000.0, 1),
        "floater_cull_mm": round(cull_thr_mm, 2),
        "floaters_dropped": int(floaters_dropped),
        "preview_stride": int(p_stride),
        "input_points": int(n_in),
        "after_voxel_points": int(n_s),
        "output_points": int(len(pts)),
        "sss_comp_mm": round(sss_mm_clamped, 3),
        "sss_wall_only": bool(sss_wall_only),
        "mls_passes": 2,
        "mls_radius_mm": round(cfg["sig_flat"], 2),
        "frame_quality_used": bool(wf_in is not None),
        "clean_ms": round((time.time() - t0) * 1000.0, 1),
    }


def _bilateral_normal_polish_arrays(
    V: np.ndarray,
    F: np.ndarray,
    normal_iters: int = 2,
    vertex_iters: int = 2,
    sig_n_deg: float = 11.0,
) -> np.ndarray:
    """Vectorized Zheng-style feature-preserving bilateral normal filter + vertex update."""
    if normal_iters <= 0 or vertex_iters <= 0 or len(F) < 4:
        return V.copy()
    V = V.astype(np.float64, copy=True)
    nF = len(F)
    nV = len(V)
    e01 = np.sort(F[:, [0, 1]], axis=1)
    e12 = np.sort(F[:, [1, 2]], axis=1)
    e20 = np.sort(F[:, [2, 0]], axis=1)
    all_e = np.vstack([e01, e12, e20])
    all_f = np.concatenate([np.arange(nF), np.arange(nF), np.arange(nF)])
    ek = all_e[:, 0].astype(np.int64) * nV + all_e[:, 1].astype(np.int64)
    ord_e = np.argsort(ek)
    ek = ek[ord_e]
    af = all_f[ord_e]
    same = ek[:-1] == ek[1:]
    f_a = af[:-1][same]
    f_b = af[1:][same]
    if len(f_a) == 0:
        return V
    e_fa = np.concatenate([f_a, f_b])
    e_fb = np.concatenate([f_b, f_a])
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * np.linalg.norm(fn, axis=1)
    fn /= np.maximum(1e-12, 2.0 * area[:, None])
    fc = (v0 + v1 + v2) / 3.0
    sig_s2 = (float(np.median(np.linalg.norm(fc[f_a] - fc[f_b], axis=1))) * 1.5) ** 2 + 1e-12
    sig_n2 = float((2.0 * np.sin(np.deg2rad(sig_n_deg * 0.5))) ** 2)
    nf = fn.copy()
    for _ in range(normal_iters):
        d2 = np.sum((fc[e_fa] - fc[e_fb]) ** 2, axis=1)
        dn2 = np.sum((nf[e_fa] - nf[e_fb]) ** 2, axis=1)
        w = area[e_fb] * np.exp(-0.5 * d2 / sig_s2 - 0.5 * dn2 / sig_n2)
        acc = nf * area[:, None]
        for c in range(3):
            acc[:, c] += np.bincount(e_fa, weights=w * nf[e_fb, c], minlength=nF)
        nf = acc / np.maximum(1e-12, np.linalg.norm(acc, axis=1, keepdims=True))
    fv_i = F.ravel()
    ff_i = np.repeat(np.arange(nF), 3)
    v_cnt = np.maximum(1.0, np.bincount(fv_i, minlength=nV).astype(np.float64))
    for _ in range(vertex_iters):
        fc_cur = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3.0
        dv = fc_cur[ff_i] - V[fv_i]
        proj = np.sum(dv * nf[ff_i], axis=1)[:, None] * nf[ff_i]
        step = np.zeros_like(V)
        for c in range(3):
            step[:, c] = np.bincount(fv_i, weights=proj[:, c], minlength=nV) / v_cnt
        V += 0.6 * step
    return V


def _read_binary_mesh_ply_vf(ply_path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Fast binary little-endian triangle mesh PLY reader returning (V_mm [N,3] f64, F [M,3] i32)."""
    type_sizes = {
        "float": 4, "float32": 4, "double": 8, "float64": 8,
        "int": 4, "int32": 4, "uint": 4, "uint32": 4,
        "short": 2, "int16": 2, "ushort": 2, "uint16": 2,
        "uchar": 1, "uint8": 1, "char": 1, "int8": 1,
    }
    with open(ply_path, "rb") as f:
        is_binary = False
        n_verts = n_faces = 0
        cur_elem = ""
        v_props: List[Tuple[str, str, int]] = []
        v_stride = 0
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
                cur_elem = parts[1] if len(parts) >= 2 else ""
                if cur_elem == "vertex" and len(parts) >= 3:
                    n_verts = int(parts[2])
                elif cur_elem == "face" and len(parts) >= 3:
                    n_faces = int(parts[2])
            elif s.startswith("property ") and cur_elem == "vertex":
                parts = s.split()
                if len(parts) >= 3 and parts[1] != "list":
                    sz = type_sizes.get(parts[1], 0)
                    if sz > 0:
                        v_props.append((parts[2], parts[1], v_stride))
                        v_stride += sz
        if not is_binary or n_verts < 4 or n_faces < 1 or v_stride < 12:
            return None, None
        v_raw = f.read(n_verts * v_stride)
        f_raw = f.read()

    if len(v_raw) < n_verts * v_stride or len(f_raw) < n_faces * 13:
        return None, None
    prop_map = {nm: (tp, off) for nm, tp, off in v_props}
    u8 = np.frombuffer(v_raw, dtype=np.uint8).reshape(n_verts, v_stride)
    coords = []
    for axis in ("x", "y", "z"):
        if axis not in prop_map:
            return None, None
        tp, off = prop_map[axis]
        if tp in ("float", "float32"):
            coords.append(u8[:, off : off + 4].copy().view("<f4")[:, 0].astype(np.float64))
        elif tp in ("double", "float64"):
            coords.append(u8[:, off : off + 8].copy().view("<f8")[:, 0])
        else:
            return None, None
    V = np.column_stack(coords)
    face_dt = np.dtype([("cnt", "u1"), ("idx", "<i4", (3,))])
    faces_arr = np.frombuffer(f_raw[: n_faces * 13], dtype=face_dt)
    if not np.all(faces_arr["cnt"] == 3):
        return None, None
    F = faces_arr["idx"].copy()
    return V, F


def export_microdisp_mesh_ply(
    core: Any,
    world_xyz_f32_path: Path,
    world_cam_f32_path: Path,
    point_count: int,
    proxy_npz_path: Path,
    out_mesh_ply_path: Path,
    session_dir: Optional[Path] = None,
    colorize_fusion_photos: bool = False,
    base_depth: int = 10,
    trim_level: float = 0.55,
    subdiv_passes: int = -1,
    num_threads: int = 8,
) -> Optional[Dict[str, Any]]:
    """
    Watertight-surface Direct Micro-Displacement Mesher (`UNIFORM d10x1`, 0 non-manifold edges,
    0 surface pinholes):
      1. Builds a clean Screened Poisson base mesh via `pc_build_poisson_mesh` (`base_depth=10`).
      2. Automatically applies `1x` uniform manifold 1-to-4 midpoint subdivision when base edge
         pitch exceeds `0.55 * d_nn` (and `4 * nF <= 7M` tris) — giving ~34 um triangles on a
         45 mm object or ~18 um on a 20 mm macro part with zero Red-Green transition blotches.
      3. Directly projects every mesh vertex onto the ISO 16610-31 Tukey-Biweight quadratic
         proxy surfaces (partition-of-unity blend with smooth cubic fade on unobserved regions).
      4. Runs vectorized feature-preserving bilateral normal polish and writes a standard binary
         little-endian PLY (`x, y, z, nx, ny, nz, red, green, blue` in mm + triangle faces),
         with optional Z-buffered Fusion photo colorization.
    """
    t0 = time.time()
    if not proxy_npz_path.is_file():
        return None
    try:
        from scipy.spatial import cKDTree  # type: ignore
    except Exception:
        return None

    workers = max(1, min(12, int(num_threads) if num_threads > 0 else (os.cpu_count() or 6)))
    tmp_base = out_mesh_ply_path.with_suffix(".base_d10.ply")
    try:
        base_meta = export_poisson_mesh_ply(
            core=core,
            world_xyz_f32_path=world_xyz_f32_path,
            world_cam_f32_path=world_cam_f32_path,
            point_count=point_count,
            out_mesh_ply_path=tmp_base,
            session_dir=None,
            colorize_fusion_photos=False,
            voxel_fuse_mm=0.0,
            min_voxel_hits=1,
            poisson_depth=int(max(7, min(11, base_depth))),
            samples_per_node=2.8,
            point_weight=4.5,
            trim_level=float(trim_level),
            normal_smooth_passes=2,
            num_threads=workers,
        )
        if base_meta is None or not tmp_base.is_file():
            return None

        V0_mm, F0 = _read_binary_mesh_ply_vf(tmp_base)
        if V0_mm is None or F0 is None or len(V0_mm) < 16 or len(F0) < 16:
            return None

        V0 = (V0_mm * 1e-3) if float(np.ptp(V0_mm[:, 0])) > 2.0 else V0_mm.copy()

        pz = np.load(str(proxy_npz_path), allow_pickle=False)
        pr_v = pz["pr"].astype(np.float64)
        npr_v = pz["npr"].astype(np.float64)
        ea_v = pz["ea"].astype(np.float64)
        el_v = pz["el"].astype(np.float64)
        pc_v = pz["pc"].astype(np.float64)
        us_v = pz["us"].astype(np.float64)
        vs_v = pz["vs"].astype(np.float64)
        ls_v = pz["ls"].astype(np.float64) if "ls" in pz else np.ones(len(pr_v), dtype=np.float64)
        cfg = json.loads(str(pz["cfg_json"].item())) if "cfg_json" in pz else {}
        if len(pr_v) < 16:
            return None

        d_nn_mm = float(cfg.get("d_nn", 0.117))
        sig_blend_mm = float(cfg.get("sig_blend_mm", 0.111))
        bilat_n = int(cfg.get("bilat_n", 2))
        bilat_v = int(cfg.get("bilat_v", 2))
        bilat_deg = float(cfg.get("bilat_deg", 11.0))

        e_sample = np.linalg.norm(V0[F0[:: max(1, len(F0) // 20000), 1]] - V0[F0[:: max(1, len(F0) // 20000), 0]], axis=1)
        base_edge_mm = float(np.median(e_sample) * 1000.0)
        if subdiv_passes < 0:
            do_subdiv = 1 if (base_edge_mm > 0.55 * d_nn_mm and len(F0) * 4 <= 7_000_000) else 0
        else:
            do_subdiv = 1 if (subdiv_passes >= 1 and len(F0) * 4 <= 8_000_000) else 0

        if do_subdiv == 1:
            nV0 = len(V0)
            nF0 = len(F0)
            e01 = np.sort(F0[:, [0, 1]], axis=1)
            e12 = np.sort(F0[:, [1, 2]], axis=1)
            e20 = np.sort(F0[:, [2, 0]], axis=1)
            all_e = np.vstack([e01, e12, e20])
            ek = all_e[:, 0].astype(np.int64) * nV0 + all_e[:, 1].astype(np.int64)
            _, uniq_idx, inv_e = np.unique(ek, return_index=True, return_inverse=True)
            ue = all_e[uniq_idx]
            V_u = np.vstack([V0, 0.5 * (V0[ue[:, 0]] + V0[ue[:, 1]])])
            m01 = nV0 + inv_e[:nF0]
            m12 = nV0 + inv_e[nF0 : 2 * nF0]
            m20 = nV0 + inv_e[2 * nF0 :]
            F_u = np.vstack([
                np.column_stack([F0[:, 0], m01, m20]),
                np.column_stack([m01, F0[:, 1], m12]),
                np.column_stack([m20, m12, F0[:, 2]]),
                np.column_stack([m01, m12, m20]),
            ]).astype(np.int32)
        else:
            V_u = V0.copy()
            F_u = F0.copy()

        v0u, v1u, v2u = V_u[F_u[:, 0]], V_u[F_u[:, 1]], V_u[F_u[:, 2]]
        fnu = np.cross(v1u - v0u, v2u - v0u)
        Vn_u = np.zeros_like(V_u)
        for k in range(3):
            for c in range(3):
                np.add.at(Vn_u[:, c], F_u[:, k], fnu[:, c])
        Vn_u /= np.maximum(1e-12, np.linalg.norm(Vn_u, axis=1, keepdims=True))

        tr_pr = cKDTree(pr_v)
        V_new = V_u.copy()
        sig_b0 = sig_blend_mm * 1e-3
        r_fade_hi = max(0.00110, 9.0 * sig_b0)
        r_fade_span = 0.42 * r_fade_hi
        max_dh_m = float(np.clip(14.0 * float(cfg.get("sig", 0.032)), 0.35, 1.20)) * 1e-3

        for st_i in range(0, len(V_u), 120000):
            en_i = min(len(V_u), st_i + 120000)
            qv = V_u[st_i:en_i]
            qn = Vn_u[st_i:en_i]
            dd, ii = tr_pr.query(qv, k=min(10, len(pr_v)), distance_upper_bound=r_fade_hi, workers=workers)
            vld = (ii < len(pr_v)) & np.isfinite(dd)
            any_v = vld.any(axis=1)
            if not np.any(any_v):
                continue
            vi = np.nonzero(any_v)[0]
            si = np.where(vld[vi], ii[vi], 0)
            t_f = np.clip((r_fade_hi - dd[vi, 0]) / r_fade_span, 0.0, 1.0)
            fade = t_f * t_f * (3.0 - 2.0 * t_f)
            n_dot = np.sum(npr_v[si] * qn[vi, None, :], axis=2)
            ok_n = vld[vi] & (n_dot > 0.60)
            dp = qv[vi, None, :] - pr_v[si]
            up = np.clip((np.sum(dp * ea_v[si], axis=2) * 1000.0) / us_v[si], -1.3, 1.3)
            vp = np.clip((np.sum(dp * el_v[si], axis=2) * 1000.0) / vs_v[si], -1.3, 1.3)
            hp = np.sum(dp * npr_v[si], axis=2) * 1000.0
            cp = pc_v[si]
            hs = (
                cp[:, :, 0]
                + cp[:, :, 1] * up
                + cp[:, :, 2] * vp
                + cp[:, :, 3] * up * up
                + cp[:, :, 4] * up * vp
                + cp[:, :, 5] * vp * vp
            )
            dh_m = np.clip((hs - hp) * 1e-3, -max_dh_m, max_dh_m)
            sig_b_loc = sig_b0 * ls_v[si]
            w = np.where(ok_n, np.exp(-0.5 * (np.minimum(dd[vi], r_fade_hi) / sig_b_loc) ** 2) * (n_dot ** 2), 0.0)
            ws = w.sum(axis=1)
            good = ws > 1e-6
            if not np.any(good):
                continue
            gi = vi[good]
            w_g = w[good] / ws[good, None]
            fd_g = fade[good]
            move_3d = np.sum((w_g * dh_m[good])[:, :, None] * npr_v[si[good]], axis=1)
            step_n = np.clip(np.sum(move_3d * qn[gi], axis=1), -0.90 * max_dh_m, 0.90 * max_dh_m) * fd_g
            V_new[st_i + gi] = qv[gi] + step_n[:, None] * qn[gi]

        V_mm = V_new * 1000.0
        if bilat_n > 0:
            V_mm = _bilateral_normal_polish_arrays(
                V_mm, F_u, normal_iters=bilat_n, vertex_iters=bilat_v, sig_n_deg=bilat_deg
            )

        nV = len(V_mm)
        nF = len(F_u)
        vf0, vf1, vf2 = V_mm[F_u[:, 0]], V_mm[F_u[:, 1]], V_mm[F_u[:, 2]]
        fn_f = np.cross(vf1 - vf0, vf2 - vf0)
        Vn_f = np.zeros((nV, 3), dtype=np.float64)
        for k in range(3):
            for c in range(3):
                np.add.at(Vn_f[:, c], F_u[:, k], fn_f[:, c])
        Vn_f /= np.maximum(1e-12, np.linalg.norm(Vn_f, axis=1, keepdims=True))

        v_dt = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ])
        v_buf = np.empty(nV, dtype=v_dt)
        v_buf["x"], v_buf["y"], v_buf["z"] = V_mm[:, 0].astype("<f4"), V_mm[:, 1].astype("<f4"), V_mm[:, 2].astype("<f4")
        v_buf["nx"], v_buf["ny"], v_buf["nz"] = Vn_f[:, 0].astype("<f4"), Vn_f[:, 1].astype("<f4"), Vn_f[:, 2].astype("<f4")
        v_buf["r"], v_buf["g"], v_buf["b"] = 204, 208, 214

        f_dt = np.dtype([("cnt", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
        f_buf = np.empty(nF, dtype=f_dt)
        f_buf["cnt"] = 3
        f_buf["i0"], f_buf["i1"], f_buf["i2"] = F_u[:, 0], F_u[:, 1], F_u[:, 2]

        final_edge_um = round((base_edge_mm / (2.0 if do_subdiv else 1.0)) * 1000.0, 1)
        hdr = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"comment EasyScanner PC-CUDA 1-Fits-All Industrial MicroDisp mesh ({final_edge_um:.0f}um, mm)\n"
            f"element vertex {nV}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property float nx\n"
            "property float ny\n"
            "property float nz\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            f"element face {nF}\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
        ).encode("ascii")

        out_mesh_ply_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_mesh_ply_path.with_suffix(".microdisp.tmp.ply")
        with open(tmp_out, "wb") as f:
            f.write(hdr)
            v_buf.tofile(f)
            f_buf.tofile(f)
        os.replace(tmp_out, out_mesh_ply_path)

        colored = False
        if colorize_fusion_photos and session_dir is not None:
            try:
                colored = _colorize_mesh_ply_in_place(out_mesh_ply_path, session_dir)
            except Exception:
                colored = False

        return {
            "mesher": "industrial_microdisp_uniform",
            "vertices": int(nV),
            "triangles": int(nF),
            "fused_points": int(len(pr_v)),
            "depth": int(base_depth),
            "subdiv_passes": int(do_subdiv),
            "edge_um": final_edge_um,
            "bilat_iters": int(bilat_n),
            "bilat_deg": round(bilat_deg, 1),
            "colored_from_photos": colored,
            "size_bytes": out_mesh_ply_path.stat().st_size,
            "elapsed_s": round(time.time() - t0, 2),
        }
    finally:
        tmp_base.unlink(missing_ok=True)
