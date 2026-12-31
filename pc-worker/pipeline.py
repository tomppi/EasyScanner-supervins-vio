"""
End-to-end EasyScanner PC CUDA Reconstruction Pipeline.

Drives EasyScanner's exact compiled C++ core (`libpc_worker_core.so`) with PyTorch CUDA
RaCo + ALIKED + Pure ALL-pairs LightGlue+, Upgrade #1 Full-Scan Laser Depth BA,
Session-Only 3-DoF Laser Plane Refinement, Upgrade #2 2-Stage Cross-Sweep Laser P2Pl,
metric binary `.ply` export (Laser-Only & Fusion), and `gsplat` CUDA 3DGS Splat training.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from models import CudaOfflineBaModels
from splat_trainer import HAS_GSPLAT, train_gaussian_splat_cuda
from trajectory import (
    align_sweeps_post_p2pl_submap,
    apply_cloud_post_sss_cull,
    calibrate_desk_lens_distortion_post_p2pl,
    clean_cloud_anti_knot,
    compute_f32_cloud_span_mm,
    estimate_post_p2pl_visual_ba_sss_mm,
    estimate_visual_ba_sss_mm,
    export_laser_ply,
    export_microdisp_mesh_ply,
    export_poisson_mesh_ply,
    imu_deteleport_frames_csv,
    isolate_object_only_points,
    load_deltas_6dof,
    load_scan_box_aabb_m,
    map_frame_quality_to_cloud_f32,
    map_q8_to_cloud_u8,
    micro_lock_frames_6dof_post_p2pl,
    polish_frames_csv,
    polish_splat_manifest,
    refine_laser_plane_post_ba,
    stitch_sweeps_keyence_3d_ncc,
    taubin_smooth_mesh_ply,
    write_laser_ply_from_xyz_m,
)

# C callback signatures matching pc_worker_core.cpp
EXTRACT_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
)

EXTRACT_CB_V2_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
)

MATCH_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
)

MATCH_CB_V2_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
)

PROGRESS_CB_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_char_p,
)


class NativeCore:
    def __init__(self, so_path: Path):
        self.so_path = Path(so_path)
        if not self.so_path.is_file():
            raise FileNotFoundError(
                f"Native core library not found: {self.so_path} (run pc-worker/native/build.sh)"
            )
        self.lib = ctypes.CDLL(str(self.so_path))
        self._bind()

    def _bind(self):
        self.lib.pc_ba_snapshot_info.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.pc_ba_snapshot_info.restype = ctypes.c_int

        self.lib.pc_run_global_ba.argtypes = [
            ctypes.c_char_p,  # snap_path
            ctypes.c_char_p,  # session_dir
            ctypes.c_double,  # wide_to_vio_td_shift_sec
            ctypes.c_int,     # prefer_cnn_laser
            ctypes.c_int,     # preserve_visual_scale_for_laser
            ctypes.c_int,     # max_kp
            ctypes.c_int,     # enable_zncc
            ctypes.c_char_p,  # backend_label
            EXTRACT_CB_TYPE,  # extract_cb
            MATCH_CB_TYPE,    # match_cb
            PROGRESS_CB_TYPE, # progress_cb
            ctypes.c_char_p,  # out_ply_path
            ctypes.c_char_p,  # out_deltas_path
            ctypes.c_char_p,  # out_json
            ctypes.c_int,     # out_json_cap
            ctypes.c_char_p,  # out_summary
            ctypes.c_int,     # out_summary_cap
        ]
        self.lib.pc_run_global_ba.restype = ctypes.c_int

        self.lib.pc_run_laser_p2pl.argtypes = [
            ctypes.c_char_p,                  # session_dir
            ctypes.c_int,                     # prefer_cnn_laser
            ctypes.c_double,                  # wide_to_vio_td_shift_sec
            ctypes.POINTER(ctypes.c_double),  # override_plane_4
            ctypes.c_int,                     # num_threads
            ctypes.c_char_p,                  # out_deltas_path
            ctypes.c_char_p,                  # out_json
            ctypes.c_int,                     # out_json_cap
            ctypes.c_char_p,                  # out_summary
            ctypes.c_int,                     # out_summary_cap
        ]
        self.lib.pc_run_laser_p2pl.restype = ctypes.c_int

        self.lib.pc_run_laser_p2pl_v2.argtypes = [
            ctypes.c_char_p,                  # session_dir
            ctypes.c_int,                     # prefer_cnn_laser
            ctypes.c_double,                  # wide_to_vio_td_shift_sec
            ctypes.POINTER(ctypes.c_double),  # override_plane_4
            ctypes.c_int,                     # global_ba_accepted
            ctypes.c_int,                     # enable_joint_plane
            ctypes.c_int,                     # init_plane_from_ba
            ctypes.c_int,                     # num_threads
            ctypes.c_char_p,                  # out_deltas_path
            ctypes.POINTER(ctypes.c_double),  # out_refined_plane_4
            ctypes.c_char_p,                  # out_json
            ctypes.c_int,                     # out_json_cap
            ctypes.c_char_p,                  # out_summary
            ctypes.c_int,                     # out_summary_cap
        ]
        self.lib.pc_run_laser_p2pl_v2.restype = ctypes.c_int

        self.lib.pc_export_clean_laser_cloud.argtypes = [
            ctypes.c_char_p,                  # session_dir
            ctypes.c_int,                     # prefer_cnn_laser
            ctypes.c_double,                  # wide_to_vio_td_shift_sec
            ctypes.POINTER(ctypes.c_double),  # override_plane_4
            ctypes.c_int,                     # enable_reflection_clean
            ctypes.c_float,                   # clean_voxel_mm
            ctypes.c_int,                     # sweep_bucket_frames
            ctypes.c_int,                     # num_threads
            ctypes.c_char_p,                  # out_world_f32_path
            ctypes.c_char_p,                  # out_json
            ctypes.c_int,                     # out_json_cap
        ]
        self.lib.pc_export_clean_laser_cloud.restype = ctypes.c_int

        # Optional v2 / Poisson exports (checked with hasattr so older .so never fails to load).
        self.has_global_ba_v2 = hasattr(self.lib, "pc_run_global_ba_v2")
        if self.has_global_ba_v2:
            self.lib.pc_run_global_ba_v2.argtypes = [
                ctypes.c_char_p,     # snap_path
                ctypes.c_char_p,     # session_dir
                ctypes.c_double,     # wide_to_vio_td_shift_sec
                ctypes.c_int,        # prefer_cnn_laser
                ctypes.c_int,        # preserve_visual_scale_for_laser
                ctypes.c_int,        # max_kp
                ctypes.c_int,        # enable_zncc
                ctypes.c_char_p,     # backend_label
                EXTRACT_CB_V2_TYPE,  # extract_cb_v2 (with out_rank)
                MATCH_CB_V2_TYPE,    # match_cb_v2 (with out_scores)
                PROGRESS_CB_TYPE,    # progress_cb
                ctypes.c_char_p,     # out_ply_path
                ctypes.c_char_p,     # out_deltas_path
                ctypes.c_char_p,     # out_json
                ctypes.c_int,        # out_json_cap
                ctypes.c_char_p,     # out_summary
                ctypes.c_int,        # out_summary_cap
            ]
            self.lib.pc_run_global_ba_v2.restype = ctypes.c_int

        self.has_global_ba_v3 = hasattr(self.lib, "pc_run_global_ba_v3")
        if self.has_global_ba_v3:
            self.lib.pc_run_global_ba_v3.argtypes = [
                ctypes.c_char_p,                  # snap_path
                ctypes.c_char_p,                  # session_dir
                ctypes.c_double,                  # wide_to_vio_td_shift_sec
                ctypes.c_int,                     # prefer_cnn_laser
                ctypes.c_int,                     # preserve_visual_scale_for_laser
                ctypes.c_int,                     # max_kp
                ctypes.c_int,                     # enable_zncc
                ctypes.c_char_p,                  # backend_label
                ctypes.POINTER(ctypes.c_double),  # ba_tuning_4
                EXTRACT_CB_V2_TYPE,               # extract_cb_v2
                MATCH_CB_V2_TYPE,                 # match_cb_v2
                PROGRESS_CB_TYPE,                 # progress_cb
                ctypes.c_char_p,                  # out_ply_path
                ctypes.c_char_p,                  # out_deltas_path
                ctypes.c_char_p,                  # out_json
                ctypes.c_int,                     # out_json_cap
                ctypes.c_char_p,                  # out_summary
                ctypes.c_int,                     # out_summary_cap
            ]
            self.lib.pc_run_global_ba_v3.restype = ctypes.c_int

        self.has_prescan_ba = hasattr(self.lib, "pc_run_prescan_ba")
        if self.has_prescan_ba:
            self.lib.pc_run_prescan_ba.argtypes = [
                ctypes.c_char_p,              # snap_path
                ctypes.c_int,                 # max_kp
                ctypes.c_int,                 # enable_zncc
                ctypes.c_char_p,              # backend_label
                EXTRACT_CB_V2_TYPE,           # extract_cb_v2
                MATCH_CB_V2_TYPE,             # match_cb_v2
                ctypes.c_char_p,              # out_lock_path
                ctypes.POINTER(ctypes.c_int), # out_counts2
                ctypes.c_char_p,              # out_json
                ctypes.c_int,                 # out_json_cap
                ctypes.c_char_p,              # out_summary
                ctypes.c_int,                 # out_summary_cap
            ]
            self.lib.pc_run_prescan_ba.restype = ctypes.c_int

        self.has_laser_p2pl_v3 = hasattr(self.lib, "pc_run_laser_p2pl_v3")
        if self.has_laser_p2pl_v3:
            self.lib.pc_run_laser_p2pl_v3.argtypes = [
                ctypes.c_char_p,                  # session_dir
                ctypes.c_int,                     # prefer_cnn_laser
                ctypes.c_double,                  # wide_to_vio_td_shift_sec
                ctypes.POINTER(ctypes.c_double),  # override_plane_4
                ctypes.c_int,                     # global_ba_accepted
                ctypes.c_int,                     # enable_joint_plane
                ctypes.c_int,                     # init_plane_from_ba
                ctypes.POINTER(ctypes.c_double),  # p2pl_tuning_7
                ctypes.c_int,                     # num_threads
                ctypes.c_char_p,                  # out_deltas_path
                ctypes.POINTER(ctypes.c_double),  # out_refined_plane_4
                ctypes.c_char_p,                  # out_json
                ctypes.c_int,                     # out_json_cap
                ctypes.c_char_p,                  # out_summary
                ctypes.c_int,                     # out_summary_cap
            ]
            self.lib.pc_run_laser_p2pl_v3.restype = ctypes.c_int

        self.has_export_clean_v2 = hasattr(self.lib, "pc_export_clean_laser_cloud_v2")
        if self.has_export_clean_v2:
            self.lib.pc_export_clean_laser_cloud_v2.argtypes = [
                ctypes.c_char_p,                  # session_dir
                ctypes.c_int,                     # prefer_cnn_laser
                ctypes.c_double,                  # wide_to_vio_td_shift_sec
                ctypes.POINTER(ctypes.c_double),  # override_plane_4
                ctypes.POINTER(ctypes.c_float),   # scan_box_aabb6
                ctypes.c_int,                     # enable_reflection_clean
                ctypes.c_float,                   # clean_voxel_mm
                ctypes.c_int,                     # sweep_bucket_frames
                ctypes.c_int,                     # num_threads
                ctypes.c_char_p,                  # out_world_f32_path
                ctypes.c_char_p,                  # out_cam_f32_path
                ctypes.c_char_p,                  # out_json
                ctypes.c_int,                     # out_json_cap
            ]
            self.lib.pc_export_clean_laser_cloud_v2.restype = ctypes.c_int

        self.has_poisson_mesh = hasattr(self.lib, "pc_build_poisson_mesh")
        if self.has_poisson_mesh:
            self.lib.pc_build_poisson_mesh.argtypes = [
                ctypes.c_char_p,  # world_xyz_f32_path
                ctypes.c_char_p,  # world_cam_f32_path
                ctypes.c_int,     # point_count
                ctypes.c_float,   # voxel_fuse_mm
                ctypes.c_int,     # min_voxel_hits
                ctypes.c_int,     # poisson_depth
                ctypes.c_float,   # samples_per_node
                ctypes.c_float,   # point_weight
                ctypes.c_float,   # trim_level
                ctypes.c_int,     # normal_smooth_passes
                ctypes.c_int,     # num_threads
                ctypes.c_char_p,  # out_ply_path
                ctypes.c_char_p,  # out_json
                ctypes.c_int,     # out_json_cap
            ]
            self.lib.pc_build_poisson_mesh.restype = ctypes.c_int


def _detect_job_mode(session_dir: Path, requested_mode: str, job_meta: Dict) -> str:
    mode = (job_meta.get("mode") or requested_mode or "").strip().lower()
    if mode in ("laser_only", "fusion", "splat"):
        return mode
    has_laser = (session_dir / "laser").is_dir() and any((session_dir / "laser").glob("f*.f32"))
    has_photos = (session_dir / "splat_photos").is_dir() and any((session_dir / "splat_photos").glob("*.jpg"))
    if has_laser and has_photos:
        return "fusion"
    if has_laser:
        return "laser_only"
    if has_photos or (session_dir / "splat_session.json").is_file():
        return "splat"
    return "laser_only"


def detect_laser_source_resolution(session_dir: Path) -> tuple[int, int, bool]:
    """
    Reads `laser_img/info.json` to detect high-resolution (>2048 px, e.g. 4000x3000 12 MP) laser
    captures cleanly. Returns `(src_w, src_h, is_hi_res_laser)` with `(0, 0, False)` fallback so
    `<= 2048` and legacy sessions stay 100% on the confirmed original defaults.
    """
    info_p = session_dir / "laser_img" / "info.json"
    if not info_p.is_file():
        return 0, 0, False
    try:
        doc = json.loads(info_p.read_text())
        sw = int(doc.get("src_w") or 0)
        sh = int(doc.get("src_h") or 0)
        return sw, sh, (max(sw, sh) > 2048)
    except Exception:
        return 0, 0, False


def derive_calib_autotune_params(session_dir: Path, job_meta: Dict) -> Dict:
    """
    Derives Tier 1 + Tier 2 physical auto-tuning parameters strictly from bundled calibration
    files (`auto_laser_plane.json`, `wide_focus_curve.json`, `live_intrinsics.json`, `imu.csv`,
    and scan laser standoff `laser/f*.f32`) with safe fallbacks whenever a file is absent.
    """
    src_w, src_h, is_hi_res_laser = detect_laser_source_resolution(session_dir)
    out: Dict = {
        "has_auto_plane": False,
        "has_focus_curve": False,
        "has_imu_noise": False,
        "laser_src_w": src_w,
        "laser_src_h": src_h,
        "is_hi_res_laser": is_hi_res_laser,
        "z_med_m": 0.25,
        # BA tuning (`[laser_min_m, laser_rel, grav_sigma_rad, pass2_huber_px]`; 0 -> C++ default)
        "ba_laser_min_mm": 0.0,
        "ba_laser_rel": 0.0,
        "ba_grav_sig_rad": 0.0,
        "ba_pass2_huber_px": 0.0,
        # P2Pl tuning (`[pl_d_m, pl_ang_deg, sig_a_m, sig_b_m, cau_a_m, cau_b_m, ba_anchor_w]`)
        "pl_d_mm": 0.0,
        "pl_ang_deg": 0.0,
        "p2pl_sig_a_mm": 0.35,
        "p2pl_sig_b_mm": 0.22,
        "p2pl_cau_a_mm": 0.60,
        "p2pl_cau_b_mm": 0.25,
        # Downstream cleaning & meshing defaults
        "refl_clean_voxel_mm": 0.85 if is_hi_res_laser else 2.5,
        "ak_voxel_mm": 0.28 if is_hi_res_laser else 0.55,
    }

    # 1. Scan median laser standoff Z_med from laser/f*.f32 (stride 20 for < 20 ms speed).
    las_dir = session_dir / "laser"
    if las_dir.is_dir():
        try:
            z_samples = []
            for lf in sorted(las_dir.glob("f*.f32"))[::20]:
                raw = np.fromfile(str(lf), dtype=np.float32)
                if raw.size >= 3:
                    pts = raw[: (raw.size // 3) * 3].reshape(-1, 3)
                    z = pts[:, 2]
                    z = z[np.isfinite(z) & (z > 40.0) & (z < 1800.0)]
                    if z.size > 0:
                        z_samples.append(z)
            if z_samples:
                z_med_m = float(np.median(np.concatenate(z_samples))) * 1e-3
                if math.isfinite(z_med_m) and 0.06 <= z_med_m <= 1.60:
                    out["z_med_m"] = round(z_med_m, 4)
                    if is_hi_res_laser:
                        out["refl_clean_voxel_mm"] = round(float(np.clip(z_med_m * 3.0, 0.75, 1.35)), 2)
                        out["ak_voxel_mm"] = round(float(np.clip(z_med_m * 1.0, 0.22, 0.45)), 2)
                    else:
                        out["refl_clean_voxel_mm"] = round(float(np.clip(z_med_m * 7.0, 1.4, 3.5)), 2)
                        out["ak_voxel_mm"] = round(float(np.clip(z_med_m * 2.2, 0.45, 0.80)), 2)
        except Exception:
            pass

    z_med_m = float(out["z_med_m"])

    # 2. Calibrated laser plane Fisher covariance from auto_laser_plane.json (Tier 1).
    ap_file = session_dir / "auto_laser_plane.json"
    if ap_file.is_file():
        try:
            ap = json.loads(ap_file.read_text())
            src = str(ap.get("source") or "").strip().lower()
            b_mm = abs(float(ap.get("baseline_mm") or ap.get("d_mm") or 0.0))
            plane_mad = float(ap.get("residual_mad_mm") or 0.0)
            if src in ("vio_guided_ba", "vio_surface") and b_mm >= 20.0 and 0.05 <= plane_mad <= 4.0:
                out["has_auto_plane"] = True
                sigma_perp = max(0.20, 1.4826 * plane_mad)
                raw_bias = ap.get("max_bin_bias_mm")
                bias_mm = abs(float(raw_bias)) if (raw_bias is not None and math.isfinite(float(raw_bias))) else (0.35 * plane_mad)
                sigma_perp_tot = math.hypot(sigma_perp, bias_mm)

                raw_sig_d = ap.get("sigma_d_mm")
                if raw_sig_d is not None and math.isfinite(float(raw_sig_d)) and float(raw_sig_d) > 0.0:
                    sig_dm = float(raw_sig_d)
                else:
                    n_eff = max(4.0, min(float(ap.get("frames_accepted") or 24.0), float(ap.get("active_bins") or 6) * 4.0))
                    sig_dm = sigma_perp / math.sqrt(n_eff)

                raw_yaw = ap.get("sigma_yaw_deg")
                raw_roll = ap.get("sigma_roll_deg")
                angs = [abs(float(x)) for x in (raw_yaw, raw_roll) if x is not None and math.isfinite(float(x)) and float(x) > 0.0]
                sig_ang = max(angs) if angs else 0.15

                pl_d_mm = float(np.clip(math.sqrt(sig_dm * sig_dm + bias_mm * bias_mm + (0.003 * b_mm) ** 2), 0.12, 3.0))
                pl_ang_deg = float(np.clip(math.hypot(sig_ang, 0.05), 0.05, 1.5))

                # Keep sigma_p2pl floored at 0.35 / 0.22 mm (E_best: optimal wall MAD without losing pull-in)
                sig_a = float(np.clip(1.2 * plane_mad * (z_med_m / 0.25), 0.35, 0.65))
                sig_b = float(np.clip(0.85 * plane_mad * (z_med_m / 0.25), 0.22, 0.45))

                out["pl_d_mm"] = round(pl_d_mm, 4)
                out["pl_ang_deg"] = round(pl_ang_deg, 4)
                out["ba_laser_min_mm"] = round(float(np.clip(2.5 * sigma_perp_tot, 0.80, 3.0)), 4)
                out["ba_laser_rel"] = round(float(np.clip(sigma_perp_tot / b_mm, 0.004, 0.025)), 5)
                out["p2pl_sig_a_mm"] = round(sig_a, 4)
                out["p2pl_sig_b_mm"] = round(sig_b, 4)
                out["p2pl_cau_a_mm"] = round(max(0.60, 2.0 * sig_a), 4)
                out["p2pl_cau_b_mm"] = round(max(0.25, 1.3 * sig_b), 4)
                out["plane_mad_mm"] = round(plane_mad, 4)
                out["plane_baseline_mm"] = round(b_mm, 2)
        except Exception:
            pass

    # 3. Empirical IMU accelerometer white noise floor from 480 Hz imu.csv -> grav_sigma_rad (Tier 2).
    imu_file = session_dir / "imu.csv"
    if imu_file.is_file():
        try:
            acc_rows = []
            with open(imu_file, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("a,"):
                        parts = line.split(",")
                        if len(parts) >= 5:
                            acc_rows.append((float(parts[2]), float(parts[3]), float(parts[4])))
            if len(acc_rows) >= 200:
                acc_arr = np.asarray(acc_rows, dtype=np.float64)
                da = np.diff(acc_arr, axis=0)
                acc_white_std = float(np.median(np.abs(da - np.median(da, axis=0))) / (math.sqrt(2.0) * 0.6745))
                if math.isfinite(acc_white_std) and acc_white_std > 1e-4:
                    out["has_imu_noise"] = True
                    out["acc_white_std_mps2"] = round(acc_white_std, 4)
                    out["ba_grav_sig_rad"] = round(float(np.clip(2.0 * acc_white_std / 9.81, 0.006, 0.020)), 5)
        except Exception:
            pass

    # 4. Camera reprojection RMS from wide_focus_curve.json (or live_intrinsics.json) -> pass2_huber_px (Tier 2).
    cal_rms_px = None
    fc_file = session_dir / "wide_focus_curve.json"
    if fc_file.is_file():
        try:
            wfc = json.loads(fc_file.read_text())
            fc_rms = [
                float(a["rms_px"])
                for a in (wfc.get("anchors") or [])
                if a.get("source") == "focus_curve" and a.get("rms_px") is not None and float(a["rms_px"]) > 0.0
            ]
            if fc_rms:
                cal_rms_px = float(np.median(fc_rms))
                out["has_focus_curve"] = True
        except Exception:
            pass
    if cal_rms_px is None:
        li_file = session_dir / "live_intrinsics.json"
        if li_file.is_file():
            try:
                li = json.loads(li_file.read_text())
                r = li.get("rms_px") or li.get("reproj_rms_px")
                if r is not None and float(r) > 0.0:
                    cal_rms_px = float(r)
            except Exception:
                pass
    if cal_rms_px is not None and math.isfinite(cal_rms_px):
        out["cal_rms_px"] = round(cal_rms_px, 4)
        out["ba_pass2_huber_px"] = round(float(np.clip(4.5 * cal_rms_px, 0.90, 1.80)), 3)

    return out


def run_reconstruction_job(
    session_dir: Path,
    output_dir: Path,
    core: NativeCore,
    models: CudaOfflineBaModels,
    requested_mode: str = "",
    progress_cb: Optional[Callable[[str, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict:
    """
    Runs full PC reconstruction on `session_dir`, writing final downloadable artifacts into `output_dir`.
    Returns a structured metrics + artifact report dict.
    """
    t_start = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Preserve untouched original phone poses once so any PC job can be cleanly reprocessed
    # in-place later without re-uploading 500+ MB of raw capture data.
    raw_frames_bak = session_dir / "frames_raw.csv"
    frames_csv_p = session_dir / "frames.csv"
    if frames_csv_p.is_file() and not raw_frames_bak.is_file():
        try:
            shutil.copy2(frames_csv_p, raw_frames_bak)
        except Exception:
            pass
    raw_splat_bak = session_dir / "splat_session_raw.json"
    splat_json_p = session_dir / "splat_session.json"
    if splat_json_p.is_file() and not raw_splat_bak.is_file():
        try:
            shutil.copy2(splat_json_p, raw_splat_bak)
        except Exception:
            pass

    def emit(stage: str, pct: int, detail: str):
        if progress_cb:
            progress_cb(stage, int(max(0, min(100, pct))), detail)

    def check_cancel():
        if cancel_check and cancel_check():
            raise RuntimeError("Job cancelled by user")

    # Read optional phone job metadata (`pc_job.json`).
    job_meta: Dict = {}
    meta_file = session_dir / "pc_job.json"
    if meta_file.is_file():
        try:
            job_meta = json.loads(meta_file.read_text())
        except Exception:
            job_meta = {}

    mode = _detect_job_mode(session_dir, requested_mode, job_meta)
    wide_td_shift = float(job_meta.get("wide_to_vio_td_shift_sec", 0.0) or 0.0)
    preserve_scale = bool(job_meta.get("preserve_scale_for_board_free", False))
    use_plane_refine = bool(job_meta.get("post_ba_plane_refine", True))
    prefer_cnn = bool(job_meta.get("prefer_cnn_laser", True))
    max_kp = int(job_meta.get("max_kp", 1536) or 1536)
    splat_steps = int(job_meta.get("splat_steps", 3500) or 3500)
    autotune = derive_calib_autotune_params(session_dir, job_meta)

    metrics: Dict = {
        "mode": mode,
        "device": models.device_label,
        "gpu": models.gpu_name,
        "global_ba_accepted": False,
        "p2pl_accepted": False,
        "autotune": autotune,
    }
    artifacts: List[Dict] = []

    def register_artifact(path: Path, kind: str):
        if path.is_file() and path.stat().st_size > 0:
            artifacts.append(
                {
                    "name": path.name,
                    "kind": kind,
                    "size_bytes": path.stat().st_size,
                }
            )

    # ── Stage 1: CUDA Global 6-DoF BA (when ba_snapshot.bin is present) ────────
    snap_path = session_dir / "ba_snapshot.bin"
    ba_accepted = False
    applied_deltas: List[np.ndarray] = []
    if snap_path.is_file() and snap_path.stat().st_size > 64:
        check_cancel()
        emit("loading_models", 8, f"Loading RaCo + ALIKED + LightGlue+ on {models.device_label}...")
        models.ensure_loaded()

        ba_ply_path = session_dir / "ba_object_points.ply"
        ba_deltas_path = session_dir / "ba_deltas_6dof.bin"
        json_buf = ctypes.create_string_buffer(65536)
        sum_buf = ctypes.create_string_buffer(1024)

        @PROGRESS_CB_TYPE
        def _prog_cb(stage_b, pct_i, detail_b):
            emit(
                stage_b.decode("utf-8", errors="ignore") if stage_b else "global_ba",
                int(pct_i),
                detail_b.decode("utf-8", errors="ignore") if detail_b else "",
            )

        backend_label = f"PC-{models.device_label} Pure-LG+".encode("utf-8")
        has_laser = (session_dir / "laser").is_dir()

        if hasattr(core.lib, "pc_run_global_ba_v2"):
            is_hi_res_ba = bool(autotune.get("is_hi_res_laser", False))

            @EXTRACT_CB_V2_TYPE
            def _extract_cb_v2(kf_idx, total_kfs, luma_ptr, w, h, kp_cap, out_kp, out_cov, out_desc, out_rank):
                if cancel_check and cancel_check():
                    return -1
                try:
                    img = np.ctypeslib.as_array(luma_ptr, shape=(h, w))
                    t_wh = None
                    r_pad = False
                    if is_hi_res_ba:
                        if w >= 1440 and h >= 1080:
                            # Exact-4:3 1536x1152 FP32 on 1920x1440 Wide KFs (+20% inliers, 0.85 hiPx!).
                            t_wh = (1536, 1152)
                        elif w == 960 and h == 720:
                            # Zero-resample native 960x720 UW (16px bottom reflect-pad to 960x736).
                            t_wh = (960, 720)
                            r_pad = True
                    kp, cov, desc, ranks = models.extract_keyframe_with_ranks(
                        img, max_kp=int(kp_cap), target_wh=t_wh, reflect_pad_exact=r_pad
                    )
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
                    print(f"[pc-worker] extract_cb_v2 error on KF {kf_idx}: {e}", flush=True)
                    return -1

            @MATCH_CB_V2_TYPE
            def _match_cb_v2(pair_idx, kp0_p, d0_p, n0, kp1_p, d1_p, n1, cam_w, cam_h, out_pairs_p, out_scores_p, max_pairs):
                if cancel_check and cancel_check():
                    return 0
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
                except Exception as e:
                    print(f"[pc-worker] match_cb_v2 error on pair {pair_idx}: {e}", flush=True)
                    return 0

            ba_tuning_arr = (ctypes.c_double * 4)(
                float(autotune["ba_laser_min_mm"]) * 1e-3,
                float(autotune["ba_laser_rel"]),
                float(autotune["ba_grav_sig_rad"]),
                float(autotune["ba_pass2_huber_px"]),
            )
            if getattr(core, "has_global_ba_v3", False):
                rc = core.lib.pc_run_global_ba_v3(
                    str(snap_path).encode("utf-8"),
                    str(session_dir).encode("utf-8") if has_laser else b"",
                    ctypes.c_double(wide_td_shift),
                    ctypes.c_int(1 if prefer_cnn else 0),
                    ctypes.c_int(1 if preserve_scale else 0),
                    ctypes.c_int(max_kp),
                    ctypes.c_int(1),
                    backend_label,
                    ba_tuning_arr,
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
                rc = core.lib.pc_run_global_ba_v2(
                    str(snap_path).encode("utf-8"),
                    str(session_dir).encode("utf-8") if has_laser else b"",
                    ctypes.c_double(wide_td_shift),
                    ctypes.c_int(1 if prefer_cnn else 0),
                    ctypes.c_int(1 if preserve_scale else 0),
                    ctypes.c_int(max_kp),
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
                if cancel_check and cancel_check():
                    return -1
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
                    print(f"[pc-worker] extract_cb error on KF {kf_idx}: {e}", flush=True)
                    return -1

            @MATCH_CB_TYPE
            def _match_cb(pair_idx, kp0_p, d0_p, n0, kp1_p, d1_p, n1, cam_w, cam_h, out_pairs_p, max_pairs):
                if cancel_check and cancel_check():
                    return 0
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
                except Exception as e:
                    print(f"[pc-worker] match_cb error on pair {pair_idx}: {e}", flush=True)
                    return 0

            rc = core.lib.pc_run_global_ba(
                str(snap_path).encode("utf-8"),
                str(session_dir).encode("utf-8") if has_laser else b"",
                ctypes.c_double(wide_td_shift),
                ctypes.c_int(1 if prefer_cnn else 0),
                ctypes.c_int(1 if preserve_scale else 0),
                ctypes.c_int(max_kp),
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
        ba_json_raw = json_buf.value.decode("utf-8", errors="ignore")
        metrics["global_ba_summary"] = ba_summary
        if ba_json_raw:
            try:
                metrics["global_raco_ba"] = json.loads(ba_json_raw)
            except Exception:
                pass

        if rc == 1 and ba_deltas_path.is_file():
            ba_accepted = True
            metrics["global_ba_accepted"] = True
            emit("polish_trajectory", 66, "Applying 6-DoF Global BA poses to session trajectory...")
            deltas = load_deltas_6dof(ba_deltas_path)
            if deltas.shape[0] > 0:
                applied_deltas.append(deltas)
            csv_upd, max_sh = polish_frames_csv(session_dir / "frames.csv", deltas, wide_td_shift)
            splat_upd = polish_splat_manifest(session_dir / "splat_session.json", deltas, wide_td_shift)
            metrics["ba_csv_rows_updated"] = csv_upd
            metrics["ba_splat_rows_updated"] = splat_upd
            metrics["ba_max_shift_mm"] = round(max_sh, 3)
        else:
            emit("global_ba", 66, f"Global BA skipped/rejected ({ba_summary}); continuing with VIO trajectory")
    else:
        emit("global_ba", 25, "No ba_snapshot.bin in bundle; refining recorded VIO trajectory directly")

    check_cancel()

    # Visual-BA vs Laser SSS penetration is measured post-P2Pl (right after reflection-cleaned
    # full cloud export) so every dense UW+Wide BA landmark compares against the final P2Pl surfels.
    visual_sss_info: Dict = {"sss_est_mm": 0.0, "confident": False}

    # Stage 1b: 480 Hz IMU MAP Pose De-Teleporter (eliminates frame-to-frame VIO jump teleports
    # before laser plane refinement & P2Pl while staying strictly anchored to Global BA poses).
    if (session_dir / "imu.csv").is_file() and (session_dir / "vio_loop_trace.bin").is_file():
        check_cancel()
        emit("imu_deteleport", 68, "De-teleporting trajectory with 480 Hz IMU MAP smoother...")
        imu_stats, imu_deltas = imu_deteleport_frames_csv(
            session_dir=session_dir,
            wide_to_vio_td_shift_sec=wide_td_shift,
        )
        metrics["imu_deteleport"] = imu_stats
        if imu_stats.get("applied") and imu_deltas is not None and imu_deltas.shape[0] > 0:
            applied_deltas.append(imu_deltas)
            try:
                polish_splat_manifest(session_dir / "splat_session.json", imu_deltas, wide_td_shift)
            except Exception:
                pass
            emit(
                "imu_deteleport",
                69,
                f"480 Hz IMU de-teleported {imu_stats.get('jumps_gt_0p5mm_fixed', 0)} jumps "
                f"(med {imu_stats.get('med_shift_mm', 0):.2f} mm, corr {imu_stats.get('gyro_corr', 0):.3f})",
            )

    # ── Stage 2: Mode-specific Reconstruction ──────────────────────────────────
    if mode in ("laser_only", "fusion"):
        # 2a. Session-only Zero-EIV 1-DoF BA-desk baseline (or 3-DoF fallback) laser plane refinement
        override_plane_4: Optional[List[float]] = None
        if use_plane_refine and ba_accepted:
            emit("plane_refine", 70, "Refining session laser plane against BA landmarks...")
            sbox_pre_plane = load_scan_box_aabb_m(
                session_dir, deltas=applied_deltas if applied_deltas else None
            )
            pref = refine_laser_plane_post_ba(
                session_dir, prefer_cnn_laser=prefer_cnn, scan_box_aabb6=sbox_pre_plane
            )
            if pref and pref.get("accepted"):
                override_plane_4 = pref["plane4"]
                metrics["plane_refinement"] = pref
                if pref.get("summary"):
                    emit("plane_refine", 72, str(pref["summary"]))

        check_cancel()

        # 2b. Upgrade #2: 2-Stage Cross-Sweep Laser P2Pl.
        # When Stage 2a locked the plane against BA landmarks, run P2Pl in pose-only mode (`C4`)
        # so the (yaw <-> baseline) nullspace cannot shrink object height.
        enable_joint_plane_p2pl = bool(use_plane_refine and override_plane_4 is None)
        emit(
            "laser_p2pl",
            74,
            "Running 6-DoF cross-sweep Laser P2Pl alignment (pose-only, BA-locked plane)..."
            if not enable_joint_plane_p2pl
            else "Running joint 3-DoF plane + 6-DoF cross-sweep Laser P2Pl alignment...",
        )
        p2pl_deltas_path = session_dir / "p2pl_deltas_6dof.bin"
        p2pl_json_buf = ctypes.create_string_buffer(32768)
        p2pl_sum_buf = ctypes.create_string_buffer(1024)
        plane_arr = (ctypes.c_double * 4)(*override_plane_4) if override_plane_4 else None
        refined_plane_arr = (ctypes.c_double * 4)(0.0, 0.0, 0.0, 0.0)
        p2pl_threads = min(12, max(4, os.cpu_count() or 6))

        p2pl_tuning_arr = (ctypes.c_double * 7)(
            float(autotune["pl_d_mm"]) * 1e-3,
            float(autotune["pl_ang_deg"]),
            float(autotune["p2pl_sig_a_mm"]) * 1e-3,
            float(autotune["p2pl_sig_b_mm"]) * 1e-3,
            float(autotune["p2pl_cau_a_mm"]) * 1e-3,
            float(autotune["p2pl_cau_b_mm"]) * 1e-3,
            -1.0,  # keep default ba_anchor_weight
        )
        if getattr(core, "has_laser_p2pl_v3", False):
            rc_p2pl = core.lib.pc_run_laser_p2pl_v3(
                str(session_dir).encode("utf-8"),
                ctypes.c_int(1 if prefer_cnn else 0),
                ctypes.c_double(wide_td_shift),
                plane_arr,
                ctypes.c_int(1 if ba_accepted else 0),
                ctypes.c_int(1 if enable_joint_plane_p2pl else 0),
                ctypes.c_int(1 if override_plane_4 is not None else 0),
                p2pl_tuning_arr,
                ctypes.c_int(p2pl_threads),
                str(p2pl_deltas_path).encode("utf-8"),
                refined_plane_arr,
                p2pl_json_buf,
                len(p2pl_json_buf),
                p2pl_sum_buf,
                len(p2pl_sum_buf),
            )
        else:
            rc_p2pl = core.lib.pc_run_laser_p2pl_v2(
                str(session_dir).encode("utf-8"),
                ctypes.c_int(1 if prefer_cnn else 0),
                ctypes.c_double(wide_td_shift),
                plane_arr,
                ctypes.c_int(1 if ba_accepted else 0),
                ctypes.c_int(1 if enable_joint_plane_p2pl else 0),
                ctypes.c_int(1 if override_plane_4 is not None else 0),
                ctypes.c_int(p2pl_threads),
                str(p2pl_deltas_path).encode("utf-8"),
                refined_plane_arr,
                p2pl_json_buf,
                len(p2pl_json_buf),
                p2pl_sum_buf,
                len(p2pl_sum_buf),
            )
        p2pl_summary = p2pl_sum_buf.value.decode("utf-8", errors="ignore")
        p2pl_json_raw = p2pl_json_buf.value.decode("utf-8", errors="ignore")
        metrics["p2pl_summary"] = p2pl_summary
        if p2pl_json_raw:
            try:
                metrics["laser_p2pl"] = json.loads(p2pl_json_raw)
            except Exception:
                pass
        if rc_p2pl == 1 and p2pl_deltas_path.is_file():
            metrics["p2pl_accepted"] = True
            p2pl_deltas = load_deltas_6dof(p2pl_deltas_path)
            if p2pl_deltas.shape[0] > 0:
                applied_deltas.append(p2pl_deltas)
            polish_frames_csv(session_dir / "frames.csv", p2pl_deltas, wide_td_shift)
            polish_splat_manifest(session_dir / "splat_session.json", p2pl_deltas, wide_td_shift)
            p2_meta = metrics.get("laser_p2pl") or {}
            if p2_meta.get("plane_refined") and abs(float(refined_plane_arr[3])) >= 15.0:
                override_plane_4 = [float(refined_plane_arr[i]) for i in range(4)]
                metrics["final_laser_plane_4"] = override_plane_4
            emit("laser_p2pl", 87, p2pl_summary)
        else:
            emit("laser_p2pl", 88, p2pl_summary or "Cross-sweep Laser P2Pl skipped")

        # 2b-ii. Post-P2Pl Wall-Balanced Per-Sweep 6-DoF Rigid Submap Alignment (S2):
        # Rebalances vertical object-wall surfels against dominant flat-desk surfels so
        # multi-pass horizontal drift on object walls locks tightly (~7-8 s, improvement-gated).
        # Runs independently of rc_p2pl so a skipped/rejected P2Pl never silently skips submap align.
        check_cancel()
        emit("submap_align", 88, "Running wall-balanced per-sweep 6-DoF submap alignment...")
        sbox_pre_sub = load_scan_box_aabb_m(session_dir, deltas=applied_deltas if applied_deltas else None)
        sub_stats, sub_deltas = align_sweeps_post_p2pl_submap(
            session_dir=session_dir,
            override_plane_4=override_plane_4,
            scan_box_aabb6=sbox_pre_sub,
            wide_to_vio_td_shift_sec=wide_td_shift,
            prefer_cnn_laser=prefer_cnn,
            num_threads=p2pl_threads,
            hi_res_laser=bool(autotune.get("is_hi_res_laser", False)),
        )
        metrics["post_p2pl_submap"] = sub_stats
        if sub_stats.get("applied") and sub_deltas is not None and sub_deltas.shape[0] > 0:
            applied_deltas.append(sub_deltas)
            try:
                polish_splat_manifest(session_dir / "splat_session.json", sub_deltas, wide_td_shift)
            except Exception:
                pass
            emit(
                "submap_align",
                89,
                f"Wall-balanced submap align: walls {sub_stats.get('wall_med_init_mm', 0):.2f}->"
                f"{sub_stats.get('wall_med_final_mm', 0):.2f} mm ({sub_stats.get('sweeps', 0)} sweeps, "
                f"{sub_stats.get('elapsed_s', 0):.1f} s)",
            )

        # 2b-ii-b. Global-Desk Brown-Conrady Lens Self-Calibration (4K / >2048 laser only):
        # Eliminates residual full-sensor radial/tangential lens bow against the scan's flat desk
        # plane (fx locked = 1.0, strictly gated on >=10% and >=15 um desk MAD reduction).
        is_hi_res_laser_stage = bool(autotune.get("is_hi_res_laser", False))
        lens_dist4: Optional[List[float]] = None
        if is_hi_res_laser_stage:
            check_cancel()
            emit("lens_calib", 89, "Running Global-Desk Brown-Conrady 4K lens self-calibration...")
            sbox_pre_lens = load_scan_box_aabb_m(session_dir, deltas=applied_deltas if applied_deltas else None)
            ld_stats, ld_plane4, ld_dist4 = calibrate_desk_lens_distortion_post_p2pl(
                session_dir=session_dir,
                override_plane_4=override_plane_4,
                scan_box_aabb6=sbox_pre_lens,
                prefer_cnn_laser=prefer_cnn,
            )
            metrics["desk_lens_calib"] = ld_stats
            if ld_stats.get("applied") and ld_plane4 is not None and ld_dist4 is not None:
                override_plane_4 = ld_plane4
                lens_dist4 = ld_dist4
                metrics["final_laser_plane_4"] = override_plane_4
                emit(
                    "lens_calib",
                    89,
                    f"4K lens self-calib: desk MAD {ld_stats.get('init_desk_mad_mm', 0)*1e3:.0f}->"
                    f"{ld_stats.get('final_desk_mad_mm', 0)*1e3:.0f} um ({ld_stats.get('elapsed_s', 0):.1f} s)",
                )

        plane_baseline_mm = float(
            abs(float(override_plane_4[3]))
            if (override_plane_4 is not None and len(override_plane_4) == 4 and abs(float(override_plane_4[3])) > 10.0)
            else (autotune.get("plane_baseline_mm") or 0.0)
        )
        wide_baseline_hires = bool(is_hi_res_laser_stage and plane_baseline_mm >= 100.0)

        # 2b-iii. Post-P2Pl 6-DoF+ Coarse-to-Fine Per-Frame Rigid Micro-Lock (S1+):
        # Cancels remaining short-term VIO pose wobble per frame against the multi-pass
        # weighted consensus surface BEFORE C++ reflection cleaning, and persists object-only
        # per-frame quality weights (`frame_quality_cam.npz`) for quality-weighted QuadMLS-Ray.
        check_cancel()
        emit("micro_lock", 89, "Running 6-DoF+ per-frame rigid micro-lock...")
        sbox_pre_ml = load_scan_box_aabb_m(session_dir, deltas=applied_deltas if applied_deltas else None)
        ml_stats, ml_deltas = micro_lock_frames_6dof_post_p2pl(
            session_dir=session_dir,
            override_plane_4=override_plane_4,
            scan_box_aabb6=sbox_pre_ml,
            wide_to_vio_td_shift_sec=wide_td_shift,
            prefer_cnn_laser=prefer_cnn,
            num_threads=p2pl_threads,
            hi_res_laser=is_hi_res_laser_stage,
            lens_dist4=lens_dist4,
            wide_baseline_hires=wide_baseline_hires,
        )
        metrics["per_frame_micro_lock"] = ml_stats
        if ml_stats.get("applied") and ml_deltas is not None and ml_deltas.shape[0] > 0:
            # Global world anchor is locked (weighted zero-mean translation), so do NOT append
            # per-frame micro-deltas to `applied_deltas` (pre-scan table/box timestamps precede
            # frame 0 and would otherwise inherit frame 0's local shift). Still polish splat poses.
            try:
                polish_splat_manifest(session_dir / "splat_session.json", ml_deltas, wide_td_shift)
            except Exception:
                pass
            emit(
                "micro_lock",
                90,
                f"6-DoF+ per-frame micro-lock: res {ml_stats.get('init_med_mm', 0):.3f}->"
                f"{ml_stats.get('final_med_mm', 0):.3f} mm (obj {ml_stats.get('init_obj_med_mm', 0):.3f}->"
                f"{ml_stats.get('final_obj_med_mm', 0):.3f} mm, {ml_stats.get('frames', 0)} frames, "
                f"{ml_stats.get('elapsed_s', 0):.1f} s)",
            )

        check_cancel()

        # 2c. Export crisp metric binary .ply + Screened Poisson mesh (`laser-mesh.ply`)
        is_fusion = mode == "fusion"
        primary_name = "fusion-cloud.ply" if is_fusion else "laser-only.ply"
        out_ply = output_dir / primary_name
        scan_box_aabb6 = load_scan_box_aabb_m(session_dir, deltas=applied_deltas if applied_deltas else None)
        if scan_box_aabb6 is not None:
            metrics["scan_box_aabb_m"] = [round(v, 4) for v in scan_box_aabb6]

        # Leave surface meshing up to Live Mesh Studio by default (user controls depth/anti-knot/SSS
        # interactively instead of auto-baking fixed-setting laser-mesh.ply / object-mesh.ply).
        # Still always populate mesh_cache/{full,object}_{xyz,cam,q8} so Live Mesh Studio opens instantly!
        want_poisson_mesh = (job_meta.get("export_poisson_mesh") is True) and core.has_poisson_mesh
        has_pre_scan_table = (session_dir / "pre_scan_table.json").is_file()
        need_clean_f32 = True
        mesh_cache_dir = output_dir.parent / "mesh_cache"
        mesh_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_full_xyz = mesh_cache_dir / "full_xyz.f32"
        cache_full_cam = mesh_cache_dir / "full_cam.f32"
        cache_full_q8 = mesh_cache_dir / "full_q8.u8"
        cache_full_wf = mesh_cache_dir / "full_wf.f32"
        cache_obj_xyz = mesh_cache_dir / "object_xyz.f32"
        cache_obj_cam = mesh_cache_dir / "object_cam.f32"
        cache_obj_q8 = mesh_cache_dir / "object_q8.u8"
        cache_obj_wf = mesh_cache_dir / "object_wf.f32"
        full_cached_pts = 0
        obj_cached_pts = 0

        # Auto-tuned Anti-Knot MLS max shift from P2Pl final cross-sweep residual (clamped [0.55..1.80] mm).
        p2_fin_med = float((metrics.get("laser_p2pl") or {}).get("final_p2pl_med_mm") or 0.0)
        auto_mls_max_shift_mm = round(float(np.clip(3.0 * p2_fin_med, 0.55, 1.80)), 2) if p2_fin_med > 0.05 else 1.20
        auto_ak_voxel_mm = float(autotune.get("ak_voxel_mm") or 0.55)
        auto_sss_comp_mm = float(visual_sss_info.get("sss_est_mm") or 0.0) if visual_sss_info.get("confident") else 0.0
        autotune["mls_max_shift_mm"] = auto_mls_max_shift_mm
        autotune["auto_sss_comp_mm"] = auto_sss_comp_mm

        emit("export_ply", 91, f"Cleaning reflections & exporting metric binary {primary_name}...")
        ply_stats = export_laser_ply(
            session_dir=session_dir,
            out_ply_path=out_ply,
            prefer_cnn_laser=prefer_cnn,
            override_plane_4=override_plane_4,
            colorize_fusion_photos=is_fusion,
            core=core,
            wide_to_vio_td_shift_sec=wide_td_shift,
            enable_reflection_clean=True,
            clean_voxel_mm=float(autotune.get("refl_clean_voxel_mm") or 2.5),
            num_threads=p2pl_threads,
            scan_box_aabb6=scan_box_aabb6,
            out_clean_xyz_f32=cache_full_xyz if need_clean_f32 else None,
            out_clean_cam_f32=cache_full_cam if need_clean_f32 else None,
            lens_dist4=lens_dist4,
        )
        metrics["ply"] = ply_stats
        register_artifact(out_ply, "ply")
        if cache_full_xyz.is_file() and cache_full_cam.is_file():
            full_cached_pts = min(cache_full_xyz.stat().st_size, cache_full_cam.stat().st_size) // 12
            try:
                map_q8_to_cloud_u8(cache_full_xyz, session_dir, cache_full_q8, num_threads=p2pl_threads)
            except Exception:
                pass
            try:
                map_frame_quality_to_cloud_f32(cache_full_cam, session_dir, cache_full_wf, num_threads=p2pl_threads)
            except Exception:
                pass
            # Post-P2Pl differential Visual-BA vs Laser SSS penetration measurement on the aligned cloud.
            if ba_accepted and full_cached_pts >= 200 and (session_dir / "ba_object_points.ply").is_file():
                try:
                    raw_x_sss = np.fromfile(str(cache_full_xyz), dtype=np.float32)
                    raw_c_sss = np.fromfile(str(cache_full_cam), dtype=np.float32)
                    n_sss = min(raw_x_sss.size // 3, raw_c_sss.size // 3)
                    if n_sss >= 200:
                        visual_sss_info = estimate_post_p2pl_visual_ba_sss_mm(
                            pts_m=raw_x_sss[: n_sss * 3].reshape(n_sss, 3),
                            cam_m=raw_c_sss[: n_sss * 3].reshape(n_sss, 3),
                            ba_ply_path=session_dir / "ba_object_points.ply",
                            num_threads=p2pl_threads,
                        )
                        metrics["visual_ba_sss"] = visual_sss_info
                        auto_sss_comp_mm = (
                            float(visual_sss_info.get("sss_est_mm") or 0.0)
                            if visual_sss_info.get("confident")
                            else 0.0
                        )
                        autotune["auto_sss_comp_mm"] = auto_sss_comp_mm
                except Exception:
                    pass

        if (
            want_poisson_mesh
            and cache_full_xyz.is_file()
            and cache_full_cam.is_file()
            and int(ply_stats.get("points", 0)) >= 200
        ):
            check_cancel()
            out_mesh_ply = output_dir / "laser-mesh.ply"
            emit("poisson_mesh", 94, "Building knot-free Screened Poisson surface mesh (laser-mesh.ply)...")
            clean_full_xyz = mesh_cache_dir / "_tmp_clean_full_xyz.f32"
            clean_full_cam = mesh_cache_dir / "_tmp_clean_full_cam.f32"
            try:
                ak_full = clean_cloud_anti_knot(
                    world_xyz_f32_path=cache_full_xyz,
                    world_cam_f32_path=cache_full_cam,
                    point_count=int(ply_stats["points"]),
                    out_xyz_f32_path=clean_full_xyz,
                    out_cam_f32_path=clean_full_cam,
                    voxel_fuse_mm=0.55,
                    min_voxel_hits=2,
                    sor_k=16,
                    sor_sigma=1.5,
                    mls_passes=2,
                    mls_radius_mm=3.5,
                    num_threads=p2pl_threads,
                    world_wf_f32_path=cache_full_wf if cache_full_wf.is_file() else None,
                )
                mesh_stats = export_poisson_mesh_ply(
                    core=core,
                    world_xyz_f32_path=clean_full_xyz,
                    world_cam_f32_path=clean_full_cam,
                    point_count=int(ak_full["output_points"]),
                    out_mesh_ply_path=out_mesh_ply,
                    session_dir=session_dir,
                    colorize_fusion_photos=is_fusion,
                    voxel_fuse_mm=0.0,
                    min_voxel_hits=1,
                    poisson_depth=10,
                    samples_per_node=2.2,
                    point_weight=4.5,
                    trim_level=0.55,
                    normal_smooth_passes=3,
                    num_threads=p2pl_threads,
                )
                if mesh_stats is not None:
                    taubin_smooth_mesh_ply(out_mesh_ply, out_mesh_ply, iterations=2)
                    mesh_stats["anti_knot"] = ak_full
                    mesh_stats["taubin_iters"] = 2
                    mesh_stats["size_bytes"] = out_mesh_ply.stat().st_size
            except Exception:
                mesh_stats = export_poisson_mesh_ply(
                    core=core,
                    world_xyz_f32_path=cache_full_xyz,
                    world_cam_f32_path=cache_full_cam,
                    point_count=int(ply_stats["points"]),
                    out_mesh_ply_path=out_mesh_ply,
                    session_dir=session_dir,
                    colorize_fusion_photos=is_fusion,
                    num_threads=p2pl_threads,
                )
            finally:
                clean_full_xyz.unlink(missing_ok=True)
                clean_full_cam.unlink(missing_ok=True)
            if mesh_stats is not None:
                metrics["poisson_mesh"] = mesh_stats
                register_artifact(out_mesh_ply, "mesh_ply")

        # Non-destructive Clean Object-Only isolation (table removed via pre_scan_table.json
        # 2D heightmap + 2-stage footprint subtraction; full laser-only.ply stays 100% untouched!).
        if has_pre_scan_table and cache_full_xyz.is_file() and int(ply_stats.get("points", 0)) >= 200:
            check_cancel()
            emit("object_isolation", 96, "Subtracting pre-scanned table for clean object-only.ply...")
            try:
                raw_xyz = np.fromfile(str(cache_full_xyz), dtype=np.float32)
                n_all = raw_xyz.size // 3
                xyz_all = raw_xyz[: n_all * 3].reshape(n_all, 3)
                cam_all = None
                if cache_full_cam.is_file():
                    raw_cam = np.fromfile(str(cache_full_cam), dtype=np.float32)
                    if raw_cam.size // 3 == n_all:
                        cam_all = raw_cam[: n_all * 3].reshape(n_all, 3)
                iso = isolate_object_only_points(
                    xyz_m=xyz_all,
                    cam_m=cam_all,
                    session_dir=session_dir,
                    deltas=applied_deltas if applied_deltas else None,
                    scan_box_aabb6=scan_box_aabb6,
                )
                # Adaptive object isolation height threshold from local post-BA desk noise (`2.5 * table_mad`)
                is_hi_res_laser = bool(autotune.get("is_hi_res_laser", False))
                tbl_mad_mm = 0.0
                if iso is not None:
                    tbl_mad_mm = float(iso[2].get("local_table_mad_mm") or iso[2].get("table_mad_mm") or 0.0)
                    if tbl_mad_mm > 0.0:
                        adapt_lo_m = 0.00025 if is_hi_res_laser else 0.0006
                        adapt_hi_m = 0.0018 if is_hi_res_laser else 0.0020
                        adapt_in_fp_m = float(np.clip(2.5 * tbl_mad_mm * 1e-3, adapt_lo_m, adapt_hi_m))
                        if abs(adapt_in_fp_m - 0.0008) >= 0.00005:
                            iso2 = isolate_object_only_points(
                                xyz_m=xyz_all,
                                cam_m=cam_all,
                                session_dir=session_dir,
                                deltas=applied_deltas if applied_deltas else None,
                                scan_box_aabb6=scan_box_aabb6,
                                in_footprint_min_h_m=adapt_in_fp_m,
                            )
                            if iso2 is not None:
                                iso = iso2
                                iso[2]["adaptive_in_footprint_min_h_mm"] = round(adapt_in_fp_m * 1000.0, 3)
                                autotune["in_footprint_min_h_mm"] = round(adapt_in_fp_m * 1000.0, 3)
                is_industrial_hires = bool(is_hi_res_laser and (wide_baseline_hires or (0.0 < tbl_mad_mm < 0.08)))
                if iso is not None:
                    obj_xyz, obj_cam, iso_stats = iso
                    if obj_cam is not None and len(obj_xyz) >= 200:
                        np.ascontiguousarray(obj_xyz, dtype=np.float32).tofile(str(cache_obj_xyz))
                        np.ascontiguousarray(obj_cam, dtype=np.float32).tofile(str(cache_obj_cam))
                        obj_cached_pts = int(len(obj_xyz))
                        try:
                            map_q8_to_cloud_u8(cache_obj_xyz, session_dir, cache_obj_q8, num_threads=p2pl_threads)
                        except Exception:
                            pass
                        try:
                            map_frame_quality_to_cloud_f32(cache_obj_cam, session_dir, cache_obj_wf, num_threads=p2pl_threads)
                        except Exception:
                            pass
                        # Stage 2d-ii: 3D Keyence-NCC Tangential Sweep Stitching (strictly 4K Industrial regime)
                        if is_industrial_hires and obj_cached_pts >= 2000:
                            check_cancel()
                            emit("keyence_ncc", 96, "Running 3D Keyence-NCC tangential sweep stitching...")
                            wf_ncc = (
                                np.fromfile(str(cache_obj_wf), dtype=np.float32)
                                if cache_obj_wf.is_file()
                                else None
                            )
                            q8_ncc = (
                                np.fromfile(str(cache_obj_q8), dtype=np.uint8)
                                if cache_obj_q8.is_file()
                                else None
                            )
                            obj_xyz_st, obj_cam_st, ncc_stats = stitch_sweeps_keyence_3d_ncc(
                                pts_m=obj_xyz,
                                cam_m=obj_cam,
                                wf_arr=wf_ncc,
                                q8_arr=q8_ncc,
                                num_threads=p2pl_threads,
                            )
                            metrics["keyence_ncc_stitch"] = ncc_stats
                            if ncc_stats.get("applied"):
                                obj_xyz = obj_xyz_st
                                obj_cam = obj_cam_st
                                np.ascontiguousarray(obj_xyz, dtype=np.float32).tofile(str(cache_obj_xyz))
                                np.ascontiguousarray(obj_cam, dtype=np.float32).tofile(str(cache_obj_cam))
                                emit(
                                    "keyence_ncc",
                                    97,
                                    f"3D Keyence-NCC stitched {ncc_stats.get('passes', 0)} passes "
                                    f"(med {ncc_stats.get('med_shift_mm', 0):.3f} mm, {ncc_stats.get('elapsed_s', 0):.1f} s)",
                                )

                    out_obj_ply = output_dir / "object-only.ply"
                    obj_ply_stats = write_laser_ply_from_xyz_m(
                        xyz_m=obj_xyz,
                        out_ply_path=out_obj_ply,
                        session_dir=session_dir,
                        cam_m=obj_cam,
                        colorize_fusion_photos=is_fusion,
                        comment="EasyScanner PC-CUDA clean object-only point cloud (pre-scan table removed, mm)",
                    )
                    iso_stats["size_bytes"] = obj_ply_stats["size_bytes"]
                    iso_stats["colored_from_photos"] = obj_ply_stats["colored_from_photos"]
                    metrics["object_isolation"] = iso_stats
                    register_artifact(out_obj_ply, "object_ply")

                    if obj_cam is not None and len(obj_xyz) >= 200:
                        # Always produce a zero-drop detail-preserving denoised point cloud (`object-clean.ply`,
                        # 1-Fits-All ISO 16610-31 Tukey AnisoMLS on 4K Industrial, or QuadMLS-Ray on <=2048).
                        clean_obj_ready = False
                        tmp_clean_obj_xyz = mesh_cache_dir / "_tmp_obj_clean_xyz.f32"
                        tmp_clean_obj_cam = mesh_cache_dir / "_tmp_obj_clean_cam.f32"
                        cache_obj_proxy = mesh_cache_dir / "object_aniso_proxy.npz"
                        try:
                            check_cancel()
                            emit(
                                "object_clean_cloud",
                                97,
                                "Denoising object-clean.ply (1-Fits-All ISO-16610 Tukey AnisoMLS)..."
                                if is_industrial_hires
                                else "Denoising object-clean.ply (zero-drop 1D + QuadMLS-Ray)...",
                            )
                            cl_meta = clean_cloud_anti_knot(
                                world_xyz_f32_path=cache_obj_xyz,
                                world_cam_f32_path=cache_obj_cam,
                                point_count=obj_cached_pts,
                                out_xyz_f32_path=tmp_clean_obj_xyz,
                                out_cam_f32_path=tmp_clean_obj_cam,
                                voxel_fuse_mm=0.0,
                                min_voxel_hits=1,
                                sor_k=16,
                                sor_sigma=0.0,
                                mls_passes=2,
                                mls_radius_mm=1.10 if is_hi_res_laser else 2.2,
                                mls_max_shift_mm=1.2,
                                num_threads=p2pl_threads,
                                world_q8_u8_path=cache_obj_q8 if cache_obj_q8.is_file() else None,
                                albedo_step_filter=False,
                                sss_comp_mm=auto_sss_comp_mm,
                                sss_wall_only=False,
                                bilateral_sigma_d_mm=0.35 if is_hi_res_laser else 1.00,
                                bilateral_sigma_n_deg=25.0,
                                stripe_1d_filter=True,
                                quad_mls=True,
                                quad_proxy_mm=0.17 if is_hi_res_laser else 0.28,
                                world_wf_f32_path=cache_obj_wf if cache_obj_wf.is_file() else None,
                                quad_flat_snr=1.0 if is_hi_res_laser else 1.6,
                                floater_cull_mm=0.0 if is_industrial_hires else (0.45 if is_hi_res_laser else 0.60),
                                aniso_iso_tukey=is_industrial_hires,
                                aniso_scale_mult=1.0,
                                out_proxy_npz_path=cache_obj_proxy if is_industrial_hires else None,
                            )
                            cl_xyz = np.fromfile(str(tmp_clean_obj_xyz), dtype=np.float32).reshape(-1, 3)
                            cl_cam = np.fromfile(str(tmp_clean_obj_cam), dtype=np.float32).reshape(-1, 3)
                            out_obj_clean_ply = output_dir / "object-clean.ply"
                            cl_ply_stats = write_laser_ply_from_xyz_m(
                                xyz_m=cl_xyz,
                                out_ply_path=out_obj_clean_ply,
                                session_dir=session_dir,
                                cam_m=cl_cam,
                                colorize_fusion_photos=is_fusion,
                                comment=(
                                    "EasyScanner PC-CUDA 1-Fits-All ISO-16610 Tukey AnisoMLS object cloud (mm)"
                                    if is_industrial_hires
                                    else "EasyScanner PC-CUDA zero-drop QuadMLS-Ray denoised object point cloud (100% pts kept, mm)"
                                ),
                            )
                            cl_meta["size_bytes"] = cl_ply_stats["size_bytes"]
                            metrics["object_clean_cloud"] = cl_meta
                            register_artifact(out_obj_clean_ply, "object_clean_ply")
                            clean_obj_ready = (int(cl_meta.get("output_points", 0)) >= 200)
                        except Exception as e_cl:
                            print(f"[pc-worker] Zero-drop object-clean.ply skipped: {e_cl}", flush=True)
                        try:
                            if want_poisson_mesh:
                                check_cancel()
                                emit("object_mesh", 98, "Building clean knot-free mesh (object-mesh.ply)...")
                                out_obj_mesh = output_dir / "object-mesh.ply"
                                clean_obj_xyz = mesh_cache_dir / "_tmp_clean_obj_xyz.f32"
                                clean_obj_cam = mesh_cache_dir / "_tmp_clean_obj_cam.f32"
                                try:
                                    if is_industrial_hires and clean_obj_ready and tmp_clean_obj_xyz.is_file() and cache_obj_proxy.is_file():
                                        obj_mesh_stats = export_microdisp_mesh_ply(
                                            core=core,
                                            world_xyz_f32_path=tmp_clean_obj_xyz,
                                            world_cam_f32_path=tmp_clean_obj_cam,
                                            point_count=int(cl_meta["output_points"]),
                                            proxy_npz_path=cache_obj_proxy,
                                            out_mesh_ply_path=out_obj_mesh,
                                            session_dir=session_dir,
                                            colorize_fusion_photos=is_fusion,
                                            base_depth=10,
                                            trim_level=0.55,
                                            num_threads=p2pl_threads,
                                        )
                                        if obj_mesh_stats is not None:
                                            obj_mesh_stats["anti_knot"] = cl_meta
                                            obj_mesh_stats["taubin_iters"] = 0
                                            obj_mesh_stats["size_bytes"] = out_obj_mesh.stat().st_size
                                    elif is_hi_res_laser and clean_obj_ready and tmp_clean_obj_xyz.is_file():
                                        obj_span_mm = compute_f32_cloud_span_mm(tmp_clean_obj_xyz)
                                        auto_depth = int(np.clip(
                                            math.ceil(math.log2(max(1.0, obj_span_mm * 1.15 / 0.10))),
                                            10, 11,
                                        )) if obj_span_mm > 5.0 else 10
                                        obj_mesh_stats = export_poisson_mesh_ply(
                                            core=core,
                                            world_xyz_f32_path=tmp_clean_obj_xyz,
                                            world_cam_f32_path=tmp_clean_obj_cam,
                                            point_count=int(cl_meta["output_points"]),
                                            out_mesh_ply_path=out_obj_mesh,
                                            session_dir=session_dir,
                                            colorize_fusion_photos=is_fusion,
                                            voxel_fuse_mm=0.0,
                                            min_voxel_hits=1,
                                            poisson_depth=auto_depth,
                                            samples_per_node=3.0,
                                            point_weight=5.5,
                                            trim_level=0.60,
                                            normal_smooth_passes=2,
                                            num_threads=p2pl_threads,
                                        )
                                        if obj_mesh_stats is not None:
                                            obj_mesh_stats["anti_knot"] = cl_meta
                                            obj_mesh_stats["taubin_iters"] = 0
                                            obj_mesh_stats["size_bytes"] = out_obj_mesh.stat().st_size
                                    else:
                                        ak_obj = clean_cloud_anti_knot(
                                            world_xyz_f32_path=cache_obj_xyz,
                                            world_cam_f32_path=cache_obj_cam,
                                            point_count=obj_cached_pts,
                                            out_xyz_f32_path=clean_obj_xyz,
                                            out_cam_f32_path=clean_obj_cam,
                                            voxel_fuse_mm=0.55,
                                            min_voxel_hits=2,
                                            sor_k=16,
                                            sor_sigma=1.5,
                                            mls_passes=2,
                                            mls_radius_mm=3.5,
                                            num_threads=p2pl_threads,
                                            world_wf_f32_path=cache_obj_wf if cache_obj_wf.is_file() else None,
                                        )
                                        obj_mesh_stats = export_poisson_mesh_ply(
                                            core=core,
                                            world_xyz_f32_path=clean_obj_xyz,
                                            world_cam_f32_path=clean_obj_cam,
                                            point_count=int(ak_obj["output_points"]),
                                            out_mesh_ply_path=out_obj_mesh,
                                            session_dir=session_dir,
                                            colorize_fusion_photos=is_fusion,
                                            voxel_fuse_mm=0.0,
                                            min_voxel_hits=1,
                                            poisson_depth=9,
                                            samples_per_node=2.5,
                                            point_weight=4.5,
                                            trim_level=0.55,
                                            normal_smooth_passes=3,
                                            num_threads=p2pl_threads,
                                        )
                                        if obj_mesh_stats is not None:
                                            taubin_smooth_mesh_ply(out_obj_mesh, out_obj_mesh, iterations=2)
                                            obj_mesh_stats["anti_knot"] = ak_obj
                                            obj_mesh_stats["taubin_iters"] = 2
                                            obj_mesh_stats["size_bytes"] = out_obj_mesh.stat().st_size
                                except Exception:
                                    obj_mesh_stats = export_poisson_mesh_ply(
                                        core=core,
                                        world_xyz_f32_path=cache_obj_xyz,
                                        world_cam_f32_path=cache_obj_cam,
                                        point_count=obj_cached_pts,
                                        out_mesh_ply_path=out_obj_mesh,
                                        session_dir=session_dir,
                                        colorize_fusion_photos=is_fusion,
                                        num_threads=p2pl_threads,
                                    )
                                finally:
                                    clean_obj_xyz.unlink(missing_ok=True)
                                    clean_obj_cam.unlink(missing_ok=True)
                                if obj_mesh_stats is not None:
                                    metrics["object_poisson_mesh"] = obj_mesh_stats
                                    register_artifact(out_obj_mesh, "object_mesh_ply")
                        finally:
                            tmp_clean_obj_xyz.unlink(missing_ok=True)
                            tmp_clean_obj_cam.unlink(missing_ok=True)
            except Exception as e:
                print(f"[pc-worker] Non-destructive object isolation failed (raw cloud intact): {e}", flush=True)

        # Save mesh_cache/meta.json for Live PC Mesh Studio.
        if full_cached_pts >= 200 or obj_cached_pts >= 200:
            try:
                meta_tbl_mad = float((metrics.get("object_isolation") or {}).get("local_table_mad_mm") or (metrics.get("object_isolation") or {}).get("table_mad_mm") or 0.0)
                meta_is_ind = bool(is_hi_res_laser_stage and (wide_baseline_hires or (0.0 < meta_tbl_mad < 0.08)))
                (mesh_cache_dir / "meta.json").write_text(json.dumps({
                    "has_full": full_cached_pts >= 200,
                    "full_points": full_cached_pts,
                    "full_span_mm": compute_f32_cloud_span_mm(cache_full_xyz) if full_cached_pts >= 200 else 0.0,
                    "has_object": obj_cached_pts >= 200,
                    "object_points": obj_cached_pts,
                    "object_span_mm": compute_f32_cloud_span_mm(cache_obj_xyz) if obj_cached_pts >= 200 else 0.0,
                    "default_source": "object" if obj_cached_pts >= 200 else "full",
                    "is_fusion": is_fusion,
                    "is_hi_res_laser": is_hi_res_laser_stage,
                    "is_industrial_hires": meta_is_ind,
                    "plane_baseline_mm": round(plane_baseline_mm, 2),
                    "lens_dist4": [round(v, 6) for v in lens_dist4] if lens_dist4 is not None else None,
                    "auto_ak_voxel_mm": round(auto_ak_voxel_mm, 2),
                    "auto_mls_max_shift_mm": round(auto_mls_max_shift_mm, 2),
                    "auto_sss_comp_mm": round(auto_sss_comp_mm, 3),
                }, indent=2))
            except Exception:
                pass

        # Also copy BA landmarks if produced.
        ba_ply = session_dir / "ba_object_points.ply"
        if ba_ply.is_file():
            dst_ba = output_dir / "ba_object_points.ply"
            shutil.copy2(ba_ply, dst_ba)
            register_artifact(dst_ba, "ba_ply")

    elif mode == "splat":
        # Unload RaCo/ALIKED/LightGlue+ from VRAM so RTX 3060 Ti has full 8 GB for gsplat.
        models.unload()
        if not HAS_GSPLAT:
            raise RuntimeError(
                "Splat mode requires gsplat on the CUDA GPU box (use /home/tomppix/worldmirror/venv)"
            )
        # If the session contains laser sweeps but no cleaned laser PLY yet, build a temporary
        # cleaned laser cloud so 3DGS gets metric laser seeding + RGB+ED depth supervision!
        laser_seed_ply: Optional[Path] = None
        tmp_splat_laser: Optional[Path] = None
        for cand_d in (output_dir, session_dir):
            for nm in ("fusion-cloud.ply", "laser-only.ply"):
                cp = cand_d / nm
                if cp.is_file() and cp.stat().st_size >= 64:
                    laser_seed_ply = cp
                    break
            if laser_seed_ply is not None:
                break
        if (
            laser_seed_ply is None
            and (session_dir / "laser").is_dir()
            and any((session_dir / "laser").glob("f*.f32"))
            and (session_dir / "frames.csv").is_file()
        ):
            try:
                tmp_splat_laser = session_dir / "_splat_laser_seed.ply"
                scan_box_aabb6 = load_scan_box_aabb_m(session_dir, deltas=applied_deltas if applied_deltas else None)
                export_laser_ply(
                    session_dir=session_dir,
                    out_ply_path=tmp_splat_laser,
                    prefer_cnn_laser=prefer_cnn,
                    colorize_fusion_photos=False,
                    core=core,
                    wide_to_vio_td_shift_sec=wide_td_shift,
                    enable_reflection_clean=True,
                    scan_box_aabb6=scan_box_aabb6,
                )
                if tmp_splat_laser.is_file() and tmp_splat_laser.stat().st_size >= 64:
                    laser_seed_ply = tmp_splat_laser
            except Exception:
                laser_seed_ply = None

        out_ply = output_dir / "splat.ply"
        out_splat = output_dir / "scene.splat"
        try:
            splat_stats = train_gaussian_splat_cuda(
                session_dir=session_dir,
                out_ply_path=out_ply,
                out_splat_path=out_splat,
                steps=splat_steps,
                progress_cb=lambda pct, msg: emit("train_splat", pct, msg),
                cancel_check=cancel_check,
                laser_ply_path=laser_seed_ply,
            )
        finally:
            if tmp_splat_laser is not None:
                try:
                    if tmp_splat_laser.is_file():
                        tmp_splat_laser.unlink()
                except Exception:
                    pass
        metrics["splat"] = splat_stats
        register_artifact(out_ply, "splat_ply")
        register_artifact(out_splat, "splat")

    # Write combined reconstruction report JSON as downloadable artifact too.
    metrics["elapsed_s"] = round(time.time() - t_start, 2)
    report_path = output_dir / "pc_reconstruction_report.json"
    report_path.write_text(json.dumps(metrics, indent=2))
    register_artifact(report_path, "report")

    emit("done", 100, _format_done_summary(mode, metrics))
    return {"metrics": metrics, "artifacts": artifacts}


def _format_done_summary(mode: str, metrics: Dict) -> str:
    parts = []
    if mode in ("laser_only", "fusion") and "ply" in metrics:
        pts = metrics["ply"]["points"]
        fr = metrics["ply"]["frames"]
        col = " (RGB photo-colored)" if metrics["ply"].get("colored_from_photos") else ""
        parts.append(f"{pts:,} pts ({fr} sweeps{col})")
    elif mode == "splat" and "splat" in metrics:
        sp = metrics["splat"]
        parts.append(f"{sp['gaussians']:,} Gaussians ({sp['psnr_db']:.1f} dB)")
    if metrics.get("global_ba_accepted"):
        ba = metrics.get("global_raco_ba") or {}
        if "rms_final_px" in ba:
            parts.append(f"BA {ba['rms_final_px']:.2f} px")
        else:
            parts.append("6-DoF BA OK")
    if (metrics.get("imu_deteleport") or {}).get("applied"):
        parts.append("IMU de-tel")
    if metrics.get("p2pl_accepted"):
        p2 = metrics.get("laser_p2pl") or {}
        if "init_p2pl_med_mm" in p2 and "final_p2pl_med_mm" in p2:
            pl_note = ""
            if p2.get("plane_refined"):
                pl_note = f", dB={p2.get('plane_baseline_delta_mm', 0.0):+.2f}mm"
            parts.append(f"P2Pl {p2['init_p2pl_med_mm']:.2f}->{p2['final_p2pl_med_mm']:.2f} mm{pl_note}")
    sub_m = metrics.get("post_p2pl_submap") or {}
    if sub_m.get("applied"):
        parts.append(
            f"submap {sub_m.get('wall_med_init_mm', 0.0):.2f}->{sub_m.get('wall_med_final_mm', 0.0):.2f}mm"
        )
    ld_m = metrics.get("desk_lens_calib") or {}
    if ld_m.get("applied"):
        parts.append(
            f"lens {ld_m.get('init_desk_mad_mm', 0.0)*1e3:.0f}->{ld_m.get('final_desk_mad_mm', 0.0)*1e3:.0f}um"
        )
    ncc_m = metrics.get("keyence_ncc_stitch") or {}
    if ncc_m.get("applied"):
        parts.append(f"NCC {ncc_m.get('med_shift_mm', 0.0):.2f}mm")
    rc = (metrics.get("ply") or {}).get("reflection_clean") or {}
    if rc.get("clean_applied") and rc.get("dropped_points", 0) > 0:
        parts.append(f"-{rc['dropped_points']:,} refl")
    pm = metrics.get("poisson_mesh") or {}
    if pm.get("triangles", 0) > 0:
        parts.append(f"mesh {pm['triangles']:,} tris")
    oi = metrics.get("object_isolation") or {}
    if oi.get("object_points", 0) > 0:
        parts.append(f"obj {oi['object_points']:,} pts (-{oi.get('table_removed_pct', 0):.0f}% tbl)")
    parts.append(f"{metrics.get('elapsed_s', 0):.1f} s on {metrics.get('gpu', 'PC')}")
    return " · ".join(parts)


def ensure_job_mesh_cache(job_dir: Path, core: NativeCore) -> Dict:
    """
    Ensures `job_dir/mesh_cache/{full,object}_{xyz,cam}.f32` exists so Live PC Mesh Studio works
    instantaneously on both brand-new jobs AND older completed jobs without re-running BA/P2Pl.
    """
    cache_dir = job_dir / "mesh_cache"
    meta_path = cache_dir / "meta.json"
    full_xyz = cache_dir / "full_xyz.f32"
    full_cam = cache_dir / "full_cam.f32"
    obj_xyz = cache_dir / "object_xyz.f32"
    obj_cam = cache_dir / "object_cam.f32"

    if meta_path.is_file() and (full_xyz.is_file() or obj_xyz.is_file()):
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("has_full") or meta.get("has_object"):
                dirty = False
                if meta.get("has_full") and not meta.get("full_span_mm"):
                    meta["full_span_mm"] = compute_f32_cloud_span_mm(full_xyz)
                    dirty = True
                if meta.get("has_object") and not meta.get("object_span_mm"):
                    meta["object_span_mm"] = compute_f32_cloud_span_mm(obj_xyz)
                    dirty = True
                if dirty:
                    meta_path.write_text(json.dumps(meta, indent=2))
                return meta
        except Exception:
            pass

    sess_dir = job_dir / "input"
    out_dir = job_dir / "output"
    if not sess_dir.is_dir() or not (sess_dir / "frames.csv").is_file():
        raise FileNotFoundError("Session input frames not found for live remeshing")

    cache_dir.mkdir(parents=True, exist_ok=True)
    report: Dict = {}
    rep_p = out_dir / "pc_reconstruction_report.json"
    if rep_p.is_file():
        try:
            report = json.loads(rep_p.read_text())
        except Exception:
            report = {}
    job_meta: Dict = {}
    jm_p = sess_dir / "pc_job.json"
    if jm_p.is_file():
        try:
            job_meta = json.loads(jm_p.read_text())
        except Exception:
            job_meta = {}

    override_plane_4 = report.get("final_laser_plane_4")
    if override_plane_4 is None and isinstance(report.get("plane_refinement"), dict):
        override_plane_4 = report["plane_refinement"].get("plane4")
    scan_box_aabb6 = report.get("scan_box_aabb_m")
    wide_td_shift = float(job_meta.get("wide_to_vio_td_shift_sec", 0.0) or 0.0)
    prefer_cnn = bool(job_meta.get("prefer_cnn_laser", False))
    is_fusion = str(report.get("mode") or job_meta.get("mode") or "").lower() == "fusion"

    dummy_ply = cache_dir / "_tmp_rebuild.ply"
    try:
        export_laser_ply(
            session_dir=sess_dir,
            out_ply_path=dummy_ply,
            prefer_cnn_laser=prefer_cnn,
            override_plane_4=override_plane_4,
            colorize_fusion_photos=False,
            core=core,
            wide_to_vio_td_shift_sec=wide_td_shift,
            enable_reflection_clean=True,
            num_threads=min(12, max(4, os.cpu_count() or 6)),
            scan_box_aabb6=scan_box_aabb6,
            out_clean_xyz_f32=full_xyz,
            out_clean_cam_f32=full_cam,
        )
    finally:
        dummy_ply.unlink(missing_ok=True)

    full_pts = min(full_xyz.stat().st_size, full_cam.stat().st_size) // 12 if (full_xyz.is_file() and full_cam.is_file()) else 0
    obj_pts = 0

    # Also build cached object-only cloud if pre_scan_table.json (or an existing object-only.ply) is present!
    if full_pts >= 200 and ((sess_dir / "pre_scan_table.json").is_file() or (out_dir / "object-only.ply").is_file()):
        try:
            xyz_all = np.fromfile(str(full_xyz), dtype=np.float32).reshape(full_pts, 3)
            cam_all = np.fromfile(str(full_cam), dtype=np.float32).reshape(full_pts, 3)
            iso_dir = sess_dir
            tmp_tbl_dir = None
            if not (sess_dir / "pre_scan_table.json").is_file():
                # Synthesize table prior for legacy job that already had object-only.ply generated.
                z_p30 = float(np.percentile(xyz_all[:, 2], 30))
                cand = xyz_all[xyz_all[:, 2] <= z_p30 + 0.015][::10].astype(np.float64)
                if len(cand) >= 50:
                    mu = cand.mean(axis=0)
                    _, _, vh = np.linalg.svd(cand - mu, full_matrices=False)
                    n = vh[-1]
                    if n[2] < 0:
                        n = -n
                    tmp_tbl_dir = cache_dir / "_legacy_tbl"
                    tmp_tbl_dir.mkdir(exist_ok=True)
                    (tmp_tbl_dir / "pre_scan_table.json").write_text(json.dumps({
                        "schema": "easyscanner.pre_scan_table.v1",
                        "units": "m", "frame": "z_up",
                        "normal": n.tolist(), "d": -float(np.dot(n, mu)),
                        "cell_size_m": 0.015, "table_mad_mm": 0.8, "point_count": len(cand),
                        "from_pre_scan_sweep": False, "cells": [],
                    }))
                    iso_dir = tmp_tbl_dir
            iso = isolate_object_only_points(
                xyz_m=xyz_all, cam_m=cam_all, session_dir=iso_dir, scan_box_aabb6=scan_box_aabb6,
            )
            if tmp_tbl_dir is not None:
                shutil.rmtree(tmp_tbl_dir, ignore_errors=True)
            if iso is not None:
                ox, oc, _ = iso
                if oc is not None and len(ox) >= 200:
                    np.ascontiguousarray(ox, dtype=np.float32).tofile(str(obj_xyz))
                    np.ascontiguousarray(oc, dtype=np.float32).tofile(str(obj_cam))
                    obj_pts = int(len(ox))
        except Exception as e:
            print(f"[pc-worker] Lazy object mesh_cache build skipped: {e}", flush=True)

    meta = {
        "has_full": full_pts >= 200,
        "full_points": full_pts,
        "full_span_mm": compute_f32_cloud_span_mm(full_xyz) if full_pts >= 200 else 0.0,
        "has_object": obj_pts >= 200,
        "object_points": obj_pts,
        "object_span_mm": compute_f32_cloud_span_mm(obj_xyz) if obj_pts >= 200 else 0.0,
        "default_source": "object" if obj_pts >= 200 else "full",
        "is_fusion": is_fusion,
        "is_hi_res_laser": detect_laser_source_resolution(sess_dir)[2],
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def remesh_job_live(
    job_dir: Path,
    core: NativeCore,
    params: Dict,
) -> tuple[Path, Dict]:
    """
    Runs interactive Screened Poisson remeshing with optional live Anti-Knot cleaning
    (multi-hit voxel filter + MAD SOR + planarity-gated MLS pull-to-middle) and
    volume-preserving Taubin smoothing directly from `job_dir/mesh_cache`.
    Uses a 3-level cache (cleaned cloud -> Poisson mesh -> Taubin output) so:
      - Changing only `taubin_iters` takes < 0.25 s
      - Changing only Poisson params reuses the Anti-Knot cleaned cloud (0 ms clean overhead)
      - Toggling `anti_knot` ON/OFF streams live in ~1-3 s while keeping camera orbit locked.
    """
    if not core.has_poisson_mesh:
        raise RuntimeError("Native core lacks pc_build_poisson_mesh")

    info = ensure_job_mesh_cache(job_dir, core)
    cache_dir = job_dir / "mesh_cache"
    sess_dir = job_dir / "input"
    out_dir = job_dir / "output"

    req_src = str(params.get("source") or info.get("default_source") or "full").strip().lower()
    if req_src == "object" and info.get("has_object"):
        src = "object"
        xyz_p = cache_dir / "object_xyz.f32"
        cam_p = cache_dir / "object_cam.f32"
        q8_p = cache_dir / "object_q8.u8"
        wf_p = cache_dir / "object_wf.f32"
        n_pts = int(info["object_points"])
        span_mm = float(info.get("object_span_mm") or 0.0)
    elif info.get("has_full"):
        src = "full"
        xyz_p = cache_dir / "full_xyz.f32"
        cam_p = cache_dir / "full_cam.f32"
        q8_p = cache_dir / "full_q8.u8"
        wf_p = cache_dir / "full_wf.f32"
        n_pts = int(info["full_points"])
        span_mm = float(info.get("full_span_mm") or 0.0)
    else:
        raise RuntimeError("No cached point cloud available for live remeshing")

    # Lazily map per-point q8 and micro-lock frame quality weights for legacy caches.
    threads = min(12, max(4, os.cpu_count() or 6))
    if not q8_p.is_file() and (sess_dir / "laser").is_dir():
        try:
            map_q8_to_cloud_u8(xyz_p, sess_dir, q8_p, num_threads=threads)
        except Exception:
            pass
    use_q8_p = q8_p if q8_p.is_file() else None
    if not wf_p.is_file() and (sess_dir / "frame_quality_cam.npz").is_file():
        try:
            map_frame_quality_to_cloud_f32(cam_p, sess_dir, wf_p, num_threads=threads)
        except Exception:
            pass
    use_wf_p = wf_p if wf_p.is_file() else None

    is_hi_res_laser = bool(info.get("is_hi_res_laser", False)) or detect_laser_source_resolution(sess_dir)[2]
    is_industrial_hires = bool(info.get("is_industrial_hires", False))
    anti_knot = bool(params.get("anti_knot", True))
    use_industrial_microdisp = bool(
        params.get("microdisp", is_industrial_hires and src == "object")
        and anti_knot
    )
    aniso_scale_mult = float(np.clip(float(params.get("crispness", params.get("aniso_scale_mult", 1.0))), 0.50, 1.80))
    if is_hi_res_laser and src == "object" and span_mm > 5.0:
        default_depth = 10 if use_industrial_microdisp else int(np.clip(math.ceil(math.log2(max(1.0, span_mm * 1.15 / 0.10))), 10, 11))
    else:
        default_depth = 9 if src == "object" else 10
    default_mls_shift = float(info.get("auto_mls_max_shift_mm") or 1.20)
    depth = int(max(6, min(12, int(params.get("poisson_depth", default_depth)))))
    spn = float(max(1.0, min(25.0, float(params.get("samples_per_node", 3.0 if is_hi_res_laser else (2.0 if anti_knot else 1.8))))))
    pw = float(max(0.0, min(16.0, float(params.get("point_weight", 5.5 if anti_knot else 4.5)))))
    trim = float(max(0.0, min(0.95, float(params.get("trim_level", 0.55 if use_industrial_microdisp else (0.60 if is_hi_res_laser else 0.55))))))
    nsmooth = int(max(0, min(6, int(params.get("normal_smooth_passes", 2)))))
    vfuse = float(max(0.0, min(2.0, float(params.get("voxel_fuse_mm", 0.0)))))
    min_hits = int(max(1, min(6, int(params.get("min_voxel_hits", 1 if vfuse <= 0.02 else 2)))))
    mls_passes = int(max(0, min(4, int(params.get("mls_passes", 2 if anti_knot else 0))))) if anti_knot else 0
    default_mls_r = (1.10 if vfuse <= 0.02 else 1.25) if is_hi_res_laser else (2.2 if vfuse <= 0.02 else 2.5)
    mls_radius_mm = float(max(0.5, min(5.0, float(params.get("mls_radius_mm", default_mls_r)))))
    sor_sigma = float(max(0.0, min(5.0, float(params.get("sor_sigma", 0.0 if vfuse <= 0.02 else 1.5))))) if anti_knot else 0.0
    albedo_step_filter = bool(params.get("albedo_step_filter", False)) if anti_knot else False
    bilateral_sigma_d_mm = float(max(0.10, min(2.0, float(params.get("bilateral_sigma_d_mm", 0.35 if is_hi_res_laser else 1.00)))))
    bilateral_sigma_n_deg = float(max(5.0, min(60.0, float(params.get("bilateral_sigma_n_deg", 25.0)))))
    sss_comp_mm = float(max(0.0, min(0.50, float(params.get("sss_comp_mm", info.get("auto_sss_comp_mm", 0.0) or 0.0)))))
    sss_wall_only = bool(params.get("sss_wall_only", False))
    quad_mls = bool(params.get("quad_mls", True))
    quad_proxy_mm = 0.17 if (is_hi_res_laser or mls_radius_mm < 1.5) else 0.28
    quad_flat_snr = float(max(0.0, min(6.0, float(params.get("quad_flat_snr", 1.0 if is_hi_res_laser else 1.6)))))
    floater_cull_mm = float(max(0.0, min(5.0, float(params.get("floater_cull_mm", 0.0 if use_industrial_microdisp else (0.45 if is_hi_res_laser else 0.0))))))
    taubin_iters = int(max(0, min(15, int(params.get("taubin_iters", 0 if is_hi_res_laser else (1 if anti_knot else 0))))))
    colorize = bool(params.get("colorize", False)) and bool(info.get("is_fusion", False))

    use_ak_stage = (
        use_industrial_microdisp
        or (anti_knot and (mls_passes > 0 or sor_sigma > 0.0 or albedo_step_filter))
        or (sss_comp_mm > 0.01)
        or (floater_cull_mm > 0.01)
    )

    poisson_key = json.dumps({
        "v": 10, "src": src, "depth": depth, "spn": round(spn, 2), "pw": round(pw, 2),
        "trim": round(trim, 3), "nsmooth": nsmooth, "vfuse": round(vfuse, 3),
        "min_hits": min_hits, "anti_knot": use_ak_stage, "mls": mls_passes,
        "mls_r": round(mls_radius_mm, 2), "qpx": round(quad_proxy_mm, 2),
        "albedo": albedo_step_filter, "qmls": quad_mls,
        "ind_md": use_industrial_microdisp, "crisp": round(aniso_scale_mult, 2),
        "fsnr": round(quad_flat_snr, 2), "fcull": round(floater_cull_mm, 2),
        "sig_d": round(bilateral_sigma_d_mm, 3), "sig_n": round(bilateral_sigma_n_deg, 1),
        "sor": round(sor_sigma, 2), "sss": round(sss_comp_mm, 3),
        "sss_wo": sss_wall_only, "q8": bool(use_q8_p is not None),
        "wf": bool(use_wf_p is not None), "colorize": colorize,
    }, sort_keys=True)

    last_key_p = cache_dir / "_live_poisson_key.txt"
    last_raw_ply = cache_dir / "_live_poisson_raw.ply"
    last_raw_meta_p = cache_dir / "_live_poisson_meta.json"
    out_live_ply = cache_dir / "_live_out.ply"

    cache_hit = False
    clean_ms = 0.0
    clean_cache_hit = False
    meta: Dict = {}
    if last_key_p.is_file() and last_raw_ply.is_file() and last_raw_meta_p.is_file():
        try:
            if last_key_p.read_text().strip() == poisson_key:
                meta = json.loads(last_raw_meta_p.read_text())
                cache_hit = True
        except Exception:
            cache_hit = False

    if not cache_hit:
        solve_xyz_p = xyz_p
        solve_cam_p = cam_p
        solve_n_pts = n_pts
        solve_vfuse = vfuse
        solve_min_hits = min_hits
        c_proxy_p = cache_dir / "_live_clean_proxy.npz"

        # Level 1 cache: 1-Fits-All ISO-16610 Tukey AnisoMLS (Industrial) or QuadMLS-Ray (standard).
        if use_ak_stage:
            clean_key = json.dumps({
                "v": 10, "src": src, "vfuse": round(vfuse, 3), "min_hits": min_hits,
                "mls": mls_passes, "mls_r": round(mls_radius_mm, 2), "qpx": round(quad_proxy_mm, 2),
                "qmls": quad_mls, "ind_md": use_industrial_microdisp, "crisp": round(aniso_scale_mult, 2),
                "fsnr": round(quad_flat_snr, 2), "fcull": round(floater_cull_mm, 2),
                "sig_d": round(bilateral_sigma_d_mm, 3), "sig_n": round(bilateral_sigma_n_deg, 1),
                "sor": round(sor_sigma, 2), "albedo": albedo_step_filter,
                "mls_max": round(default_mls_shift, 2),
                "sss": round(sss_comp_mm, 3), "sss_wo": sss_wall_only,
                "q8": bool(use_q8_p is not None), "wf": bool(use_wf_p is not None),
            }, sort_keys=True)
            c_key_p = cache_dir / "_live_clean_key.txt"
            c_xyz_p = cache_dir / "_live_clean_xyz.f32"
            c_cam_p = cache_dir / "_live_clean_cam.f32"
            c_meta_p = cache_dir / "_live_clean_meta.json"
            if (
                c_key_p.is_file()
                and c_xyz_p.is_file()
                and c_cam_p.is_file()
                and c_meta_p.is_file()
                and (not use_industrial_microdisp or c_proxy_p.is_file())
            ):
                try:
                    if c_key_p.read_text().strip() == clean_key:
                        cmeta = json.loads(c_meta_p.read_text())
                        if int(cmeta.get("output_points", 0)) >= 64:
                            solve_xyz_p = c_xyz_p
                            solve_cam_p = c_cam_p
                            solve_n_pts = int(cmeta["output_points"])
                            solve_vfuse = 0.0
                            solve_min_hits = 1
                            clean_cache_hit = True
                except Exception:
                    clean_cache_hit = False

            if not clean_cache_hit:
                cmeta = clean_cloud_anti_knot(
                    world_xyz_f32_path=xyz_p,
                    world_cam_f32_path=cam_p,
                    point_count=n_pts,
                    out_xyz_f32_path=c_xyz_p,
                    out_cam_f32_path=c_cam_p,
                    voxel_fuse_mm=vfuse,
                    min_voxel_hits=min_hits,
                    sor_k=16,
                    sor_sigma=sor_sigma,
                    mls_passes=mls_passes,
                    mls_radius_mm=mls_radius_mm,
                    mls_max_shift_mm=default_mls_shift,
                    num_threads=threads,
                    world_q8_u8_path=use_q8_p,
                    albedo_step_filter=albedo_step_filter,
                    sss_comp_mm=sss_comp_mm,
                    sss_wall_only=sss_wall_only,
                    bilateral_sigma_d_mm=bilateral_sigma_d_mm,
                    bilateral_sigma_n_deg=bilateral_sigma_n_deg,
                    quad_mls=quad_mls,
                    quad_proxy_mm=quad_proxy_mm,
                    world_wf_f32_path=use_wf_p,
                    quad_flat_snr=quad_flat_snr,
                    floater_cull_mm=floater_cull_mm,
                    aniso_iso_tukey=use_industrial_microdisp,
                    aniso_scale_mult=aniso_scale_mult,
                    out_proxy_npz_path=c_proxy_p if use_industrial_microdisp else None,
                )
                clean_ms = float(cmeta.get("clean_ms", 0.0))
                solve_xyz_p = c_xyz_p
                solve_cam_p = c_cam_p
                solve_n_pts = int(cmeta["output_points"])
                solve_vfuse = 0.0
                solve_min_hits = 1
                c_key_p.write_text(clean_key)
                c_meta_p.write_text(json.dumps(cmeta))

        if use_industrial_microdisp and c_proxy_p.is_file():
            mstats = export_microdisp_mesh_ply(
                core=core,
                world_xyz_f32_path=solve_xyz_p,
                world_cam_f32_path=solve_cam_p,
                point_count=solve_n_pts,
                proxy_npz_path=c_proxy_p,
                out_mesh_ply_path=last_raw_ply,
                session_dir=sess_dir if colorize else None,
                colorize_fusion_photos=colorize,
                base_depth=depth,
                trim_level=trim,
                num_threads=threads,
            )
        else:
            mstats = export_poisson_mesh_ply(
                core=core,
                world_xyz_f32_path=solve_xyz_p,
                world_cam_f32_path=solve_cam_p,
                point_count=solve_n_pts,
                out_mesh_ply_path=last_raw_ply,
                session_dir=sess_dir if colorize else None,
                colorize_fusion_photos=colorize,
                voxel_fuse_mm=solve_vfuse,
                min_voxel_hits=solve_min_hits,
                poisson_depth=depth,
                samples_per_node=spn,
                point_weight=pw,
                trim_level=trim,
                normal_smooth_passes=nsmooth,
                num_threads=threads,
            )
        if mstats is None or not last_raw_ply.is_file():
            raise RuntimeError("Poisson remesh failed (try lower trim or lower min hits)")
        meta = dict(mstats)
        last_key_p.write_text(poisson_key)
        last_raw_meta_p.write_text(json.dumps(meta))

    taubin_ms = 0.0
    if taubin_iters > 0:
        t_res = taubin_smooth_mesh_ply(last_raw_ply, out_live_ply, iterations=taubin_iters)
        taubin_ms = float(t_res.get("taubin_ms", 0.0))
        final_ply = out_live_ply
    else:
        final_ply = last_raw_ply

    cell_mm = round((span_mm * 1.15) / float(1 << depth), 3) if span_mm > 0.0 else 0.0
    meta["source"] = src
    meta["span_mm"] = round(span_mm, 1)
    meta["cell_mm"] = cell_mm
    meta["anti_knot"] = use_ak_stage
    meta["sss_comp_mm"] = round(sss_comp_mm, 3)
    meta["sss_wall_only"] = bool(sss_wall_only)
    meta["mls_passes"] = mls_passes
    meta["mls_radius_mm"] = round(mls_radius_mm, 2)
    meta["albedo_step_filter"] = bool(albedo_step_filter)
    meta["voxel_fuse_mm"] = round(vfuse, 3)
    meta["clean_ms"] = round(clean_ms, 1)
    meta["clean_cache_hit"] = clean_cache_hit
    meta["cache_hit"] = cache_hit
    meta["taubin_iters"] = taubin_iters
    meta["taubin_ms"] = round(taubin_ms, 1)
    meta["size_bytes"] = final_ply.stat().st_size

    save_name = str(params.get("save_as") or "").strip()
    if save_name and all(c.isalnum() or c in "._-" for c in save_name) and save_name.endswith(".ply"):
        dst = out_dir / save_name
        shutil.copy2(final_ply, dst)
        meta["saved_artifact"] = save_name

    return final_ply, meta


def reclean_cloud_live(
    job_dir: Path,
    core: Optional[NativeCore],
    params: Dict,
) -> tuple[Path, Dict]:
    """
    Runs interactive Live Cloud Studio denoising on a completed job's cached point cloud with
    two-level caching:
      - Level 1 (`_live_cbase_*`): 1D Stripe + Voxel Fuse + SNR-Gated Quality-Weighted QuadMLS-Ray
        (saving post-MLS normals & surface-support distance sidecars, before SSS/floater cull).
      - Level 2 (`_live_cloud_out.ply`): instant (<0.3s) density-gated floater dust cull + uniform
        outward Visual-BA SSS + metric binary PLY export (height-colored or Fusion photo RGB).
    Also populates `_live_clean_*` when `preview_stride == 1` so switching to Live Mesh mode
    reuses the exact tuned point cloud without re-denoising.
    """
    t0 = time.time()
    info = ensure_job_mesh_cache(job_dir, core)
    cache_dir = job_dir / "mesh_cache"
    sess_dir = job_dir / "input"
    out_dir = job_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    req_src = str(params.get("source") or info.get("default_source") or "full").strip().lower()
    if req_src == "object" and info.get("has_object"):
        src = "object"
        xyz_p = cache_dir / "object_xyz.f32"
        cam_p = cache_dir / "object_cam.f32"
        q8_p = cache_dir / "object_q8.u8"
        wf_p = cache_dir / "object_wf.f32"
        n_pts = int(info["object_points"])
        span_mm = float(info.get("object_span_mm") or 0.0)
    elif info.get("has_full"):
        src = "full"
        xyz_p = cache_dir / "full_xyz.f32"
        cam_p = cache_dir / "full_cam.f32"
        q8_p = cache_dir / "full_q8.u8"
        wf_p = cache_dir / "full_wf.f32"
        n_pts = int(info["full_points"])
        span_mm = float(info.get("full_span_mm") or 0.0)
    else:
        raise RuntimeError("No cached point cloud available for live cloud studio")

    threads = min(12, max(4, os.cpu_count() or 6))
    if not q8_p.is_file() and (sess_dir / "laser").is_dir():
        try:
            map_q8_to_cloud_u8(xyz_p, sess_dir, q8_p, num_threads=threads)
        except Exception:
            pass
    use_q8_p = q8_p if q8_p.is_file() else None
    if not wf_p.is_file() and (sess_dir / "frame_quality_cam.npz").is_file():
        try:
            map_frame_quality_to_cloud_f32(cam_p, sess_dir, wf_p, num_threads=threads)
        except Exception:
            pass
    use_wf_p = wf_p if wf_p.is_file() else None

    is_hi_res_laser = bool(info.get("is_hi_res_laser", False)) or detect_laser_source_resolution(sess_dir)[2]
    anti_knot = bool(params.get("anti_knot", True))
    default_mls_shift = max(1.0, float(info.get("auto_mls_max_shift_mm") or 1.20))
    vfuse = float(max(0.0, min(2.0, float(params.get("voxel_fuse_mm", 0.0)))))
    min_hits = int(max(1, min(6, int(params.get("min_voxel_hits", 1 if vfuse <= 0.02 else 2)))))
    mls_passes = int(max(0, min(4, int(params.get("mls_passes", 2 if anti_knot else 0))))) if anti_knot else 0
    mls_radius_mm = float(max(0.5, min(5.0, float(params.get("mls_radius_mm", 1.10 if is_hi_res_laser else 2.2)))))
    sor_sigma = float(max(0.0, min(5.0, float(params.get("sor_sigma", 0.0 if vfuse <= 0.02 else 1.5))))) if anti_knot else 0.0
    albedo_step_filter = bool(params.get("albedo_step_filter", False)) if anti_knot else False
    bilateral_sigma_d_mm = float(max(0.10, min(2.0, float(params.get("bilateral_sigma_d_mm", 0.35 if is_hi_res_laser else 1.00)))))
    bilateral_sigma_n_deg = float(max(5.0, min(60.0, float(params.get("bilateral_sigma_n_deg", 25.0)))))
    quad_mls = bool(params.get("quad_mls", True))
    quad_proxy_mm = 0.17 if (is_hi_res_laser or mls_radius_mm < 1.5) else 0.28
    quad_flat_snr = float(max(0.0, min(6.0, float(params.get("quad_flat_snr", 1.0 if is_hi_res_laser else 1.6)))))
    floater_cull_mm = float(max(0.0, min(5.0, float(params.get("floater_cull_mm", 0.45 if is_hi_res_laser else 0.0)))))
    sss_comp_mm = float(max(0.0, min(0.50, float(params.get("sss_comp_mm", info.get("auto_sss_comp_mm", 0.0) or 0.0)))))
    sss_wall_only = bool(params.get("sss_wall_only", False))
    preview_stride = int(max(1, min(6, int(params.get("preview_stride", 1)))))
    if params.get("save_as"):
        preview_stride = 1
    colorize = bool(params.get("colorize", False)) and bool(info.get("is_fusion", False))

    use_base_stage = (
        (anti_knot and (mls_passes > 0 or sor_sigma > 0.0 or albedo_step_filter or vfuse > 0.01))
        or (sss_comp_mm > 0.01)
        or (floater_cull_mm > 0.01)
        or (preview_stride > 1)
    )

    cloud_key = json.dumps({
        "v": 9, "src": src, "stride": preview_stride, "vfuse": round(vfuse, 3), "min_hits": min_hits,
        "ak": anti_knot, "mls": mls_passes, "mls_r": round(mls_radius_mm, 2), "qpx": round(quad_proxy_mm, 2),
        "qmls": quad_mls, "fsnr": round(quad_flat_snr, 2), "fcull": round(floater_cull_mm, 2),
        "sig_d": round(bilateral_sigma_d_mm, 3), "sig_n": round(bilateral_sigma_n_deg, 1),
        "sor": round(sor_sigma, 2), "albedo": albedo_step_filter, "mls_max": round(default_mls_shift, 2),
        "sss": round(sss_comp_mm, 3), "sss_wo": sss_wall_only,
        "q8": bool(use_q8_p is not None), "wf": bool(use_wf_p is not None), "colorize": colorize,
    }, sort_keys=True)

    out_cloud_ply = cache_dir / "_live_cloud_out.ply"
    out_cloud_key_p = cache_dir / "_live_cloud_key.txt"
    out_cloud_meta_p = cache_dir / "_live_cloud_meta.json"

    cache_hit = False
    base_cache_hit = False
    clean_ms = 0.0
    meta: Dict = {}
    if out_cloud_key_p.is_file() and out_cloud_ply.is_file() and out_cloud_meta_p.is_file():
        try:
            if out_cloud_key_p.read_text().strip() == cloud_key:
                meta = json.loads(out_cloud_meta_p.read_text())
                cache_hit = True
                base_cache_hit = True
        except Exception:
            cache_hit = False

    if not cache_hit:
        if not use_base_stage:
            # Pure raw cloud pass-through (zero MLS/SSS/floater cull).
            raw_xyz = np.fromfile(str(xyz_p), dtype=np.float32).reshape(-1, 3)[:n_pts]
            raw_cam = np.fromfile(str(cam_p), dtype=np.float32).reshape(-1, 3)[:n_pts]
            wstats = write_laser_ply_from_xyz_m(
                xyz_m=raw_xyz,
                out_ply_path=out_cloud_ply,
                session_dir=sess_dir if colorize else None,
                cam_m=raw_cam,
                colorize_fusion_photos=colorize,
                comment="EasyScanner Live Cloud Studio raw point cloud (mm)",
            )
            meta = {
                "input_points": int(n_pts),
                "output_points": int(len(raw_xyz)),
                "floaters_dropped": 0,
                "size_bytes": int(wstats.get("size_bytes", 0)),
            }
        else:
            # Level-1 base cache: denoised geometry + normals + floater distances (NO SSS, NO floater cull).
            base_key = json.dumps({
                "v": 9, "src": src, "stride": preview_stride, "vfuse": round(vfuse, 3), "min_hits": min_hits,
                "ak": anti_knot, "mls": mls_passes, "mls_r": round(mls_radius_mm, 2), "qpx": round(quad_proxy_mm, 2),
                "qmls": quad_mls, "fsnr": round(quad_flat_snr, 2), "sig_d": round(bilateral_sigma_d_mm, 3),
                "sig_n": round(bilateral_sigma_n_deg, 1), "sor": round(sor_sigma, 2),
                "albedo": albedo_step_filter, "mls_max": round(default_mls_shift, 2),
                "q8": bool(use_q8_p is not None), "wf": bool(use_wf_p is not None),
            }, sort_keys=True)
            b_key_p = cache_dir / "_live_cbase_key.txt"
            b_xyz_p = cache_dir / "_live_cbase_xyz.f32"
            b_cam_p = cache_dir / "_live_cbase_cam.f32"
            b_nrm_p = cache_dir / "_live_cbase_nrm.f32"
            b_sd_p = cache_dir / "_live_cbase_sdist.f32"
            b_meta_p = cache_dir / "_live_cbase_meta.json"

            bmeta: Dict = {}
            if (
                b_key_p.is_file()
                and b_xyz_p.is_file()
                and b_cam_p.is_file()
                and b_nrm_p.is_file()
                and b_sd_p.is_file()
                and b_meta_p.is_file()
            ):
                try:
                    if b_key_p.read_text().strip() == base_key:
                        bmeta = json.loads(b_meta_p.read_text())
                        if int(bmeta.get("output_points", 0)) >= 64:
                            base_cache_hit = True
                except Exception:
                    base_cache_hit = False

            if not base_cache_hit:
                bmeta = clean_cloud_anti_knot(
                    world_xyz_f32_path=xyz_p,
                    world_cam_f32_path=cam_p,
                    point_count=n_pts,
                    out_xyz_f32_path=b_xyz_p,
                    out_cam_f32_path=b_cam_p,
                    voxel_fuse_mm=vfuse,
                    min_voxel_hits=min_hits,
                    sor_k=16,
                    sor_sigma=sor_sigma,
                    mls_passes=mls_passes,
                    mls_radius_mm=mls_radius_mm,
                    mls_max_shift_mm=default_mls_shift,
                    num_threads=threads,
                    world_q8_u8_path=use_q8_p,
                    albedo_step_filter=albedo_step_filter,
                    sss_comp_mm=0.0,
                    sss_wall_only=False,
                    bilateral_sigma_d_mm=bilateral_sigma_d_mm,
                    bilateral_sigma_n_deg=bilateral_sigma_n_deg,
                    stripe_1d_filter=(mls_passes > 0 or anti_knot),
                    quad_mls=quad_mls,
                    quad_proxy_mm=quad_proxy_mm,
                    world_wf_f32_path=use_wf_p,
                    quad_flat_snr=quad_flat_snr,
                    floater_cull_mm=0.0,
                    preview_stride=preview_stride,
                    out_nrm_f32_path=b_nrm_p,
                    out_sdist_f32_path=b_sd_p,
                )
                clean_ms = float(bmeta.get("clean_ms", 0.0))
                b_key_p.write_text(base_key)
                b_meta_p.write_text(json.dumps(bmeta))

            # Level-2 instant post stage (~50ms): density-gated floater cull + outward SSS.
            post_xyz_p = cache_dir / "_live_cloud_post_xyz.f32"
            post_cam_p = cache_dir / "_live_cloud_post_cam.f32"
            pmeta = apply_cloud_post_sss_cull(
                base_xyz_f32_path=b_xyz_p,
                base_cam_f32_path=b_cam_p,
                base_nrm_f32_path=b_nrm_p,
                base_sdist_f32_path=b_sd_p,
                out_xyz_f32_path=post_xyz_p,
                out_cam_f32_path=post_cam_p,
                sss_comp_mm=sss_comp_mm,
                sss_wall_only=sss_wall_only,
                floater_cull_mm=floater_cull_mm,
            )
            cl_xyz = np.fromfile(str(post_xyz_p), dtype=np.float32).reshape(-1, 3)
            cl_cam = np.fromfile(str(post_cam_p), dtype=np.float32).reshape(-1, 3)
            wstats = write_laser_ply_from_xyz_m(
                xyz_m=cl_xyz,
                out_ply_path=out_cloud_ply,
                session_dir=sess_dir if colorize else None,
                cam_m=cl_cam,
                colorize_fusion_photos=colorize,
                comment="EasyScanner Live Cloud Studio tuned point cloud (mm)",
            )
            meta = dict(bmeta)
            meta.update(pmeta)
            meta["size_bytes"] = int(wstats.get("size_bytes", 0))

            # Share full-resolution tuned cloud with Live Mesh Studio's Level-1 cache so
            # flipping Cloud -> Mesh skips re-denoising completely!
            if preview_stride == 1 and int(pmeta.get("output_points", 0)) >= 64:
                try:
                    mesh_clean_key = json.dumps({
                        "v": 9, "src": src, "vfuse": round(vfuse, 3), "min_hits": min_hits,
                        "mls": mls_passes, "mls_r": round(mls_radius_mm, 2), "qpx": round(quad_proxy_mm, 2),
                        "qmls": quad_mls, "fsnr": round(quad_flat_snr, 2), "fcull": round(floater_cull_mm, 2),
                        "sig_d": round(bilateral_sigma_d_mm, 3), "sig_n": round(bilateral_sigma_n_deg, 1),
                        "sor": round(sor_sigma, 2), "albedo": albedo_step_filter,
                        "mls_max": round(default_mls_shift, 2),
                        "sss": round(sss_comp_mm, 3), "sss_wo": sss_wall_only,
                        "q8": bool(use_q8_p is not None), "wf": bool(use_wf_p is not None),
                    }, sort_keys=True)
                    shutil.copy2(post_xyz_p, cache_dir / "_live_clean_xyz.f32")
                    shutil.copy2(post_cam_p, cache_dir / "_live_clean_cam.f32")
                    (cache_dir / "_live_clean_key.txt").write_text(mesh_clean_key)
                    (cache_dir / "_live_clean_meta.json").write_text(json.dumps(meta))
                except Exception:
                    pass

        out_cloud_key_p.write_text(cloud_key)
        out_cloud_meta_p.write_text(json.dumps(meta))

    meta["source"] = src
    meta["span_mm"] = round(span_mm, 1)
    meta["anti_knot"] = anti_knot and mls_passes > 0
    meta["mls_passes"] = mls_passes
    meta["mls_radius_mm"] = round(mls_radius_mm, 2)
    meta["quad_flat_snr"] = round(quad_flat_snr, 2)
    meta["floater_cull_mm"] = round(floater_cull_mm, 2)
    meta["sss_comp_mm"] = round(sss_comp_mm, 3)
    meta["sss_wall_only"] = bool(sss_wall_only)
    meta["voxel_fuse_mm"] = round(vfuse, 3)
    meta["preview_stride"] = int(preview_stride)
    meta["clean_ms"] = round(clean_ms, 1)
    meta["base_cache_hit"] = base_cache_hit
    meta["cache_hit"] = cache_hit
    meta["solve_ms"] = round((time.time() - t0) * 1000.0, 1)
    meta["size_bytes"] = out_cloud_ply.stat().st_size

    save_name = str(params.get("save_as") or "").strip()
    if save_name and all(c.isalnum() or c in "._-" for c in save_name) and save_name.endswith(".ply"):
        dst = out_dir / save_name
        shutil.copy2(out_cloud_ply, dst)
        meta["saved_artifact"] = save_name

    return out_cloud_ply, meta


def solve_prescan_ba_cuda(
    snap_path: Path,
    core: NativeCore,
    models: CudaOfflineBaModels,
    max_kp: int = 768,
) -> Dict:
    """
    Fast live-latency PC-CUDA Pre-Scan 6-DoF BA Lock (`POST /prescan_ba`).
    Runs RaCo + ALIKED-n16 + ALL-pairs LightGlue+ + Wide + ZNCC + Laser-Metric BA on the
    pre-scan keyframe snapshot, projects converged high-accuracy landmarks back onto the
    phone's live NPU keypoint indices, and returns the compact `ESPL0001` lock blob as base64.
    """
    import base64

    t0 = time.time()
    if not getattr(core, "has_prescan_ba", False):
        raise RuntimeError("Native core does not export pc_run_prescan_ba")
    if not snap_path.is_file():
        raise FileNotFoundError(f"Missing ba_snapshot.bin: {snap_path}")

    models.ensure_loaded()
    lock_path = snap_path.parent / "prescan_ba_lock.bin"
    json_buf = ctypes.create_string_buffer(32768)
    sum_buf = ctypes.create_string_buffer(1024)
    counts_arr = (ctypes.c_int * 2)(0, 0)
    backend_label = f"PC-CUDA PreScan: {models.device_label}".encode("utf-8")

    @EXTRACT_CB_V2_TYPE
    def _extract_cb_v2(kf_idx, total_kfs, luma_ptr, w, h, kp_cap, out_kp, out_cov, out_desc, out_rank):
        try:
            img = np.ctypeslib.as_array(luma_ptr, shape=(h, w))
            t_wh = None
            r_pad = False
            if w >= 1440 and h >= 1080:
                t_wh = (960, 720)
            elif w == 960 and h == 720:
                t_wh = (960, 720)
                r_pad = True
            kp, cov, desc, ranks = models.extract_keyframe_with_ranks(
                img, max_kp=int(kp_cap), target_wh=t_wh, reflect_pad_exact=r_pad
            )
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
            print(f"[pc-worker] prescan extract_cb_v2 error on KF {kf_idx}: {e}", flush=True)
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
        except Exception as e:
            print(f"[pc-worker] prescan match_cb_v2 error on pair {pair_idx}: {e}", flush=True)
            return 0

    rc = core.lib.pc_run_prescan_ba(
        str(snap_path).encode("utf-8"),
        ctypes.c_int(int(max_kp)),
        ctypes.c_int(1),
        backend_label,
        _extract_cb_v2,
        _match_cb_v2,
        str(lock_path).encode("utf-8"),
        counts_arr,
        json_buf,
        len(json_buf),
        sum_buf,
        len(sum_buf),
    )
    summary = sum_buf.value.decode("utf-8", errors="ignore")
    raw_json = json_buf.value.decode("utf-8", errors="ignore")
    ba_meta = {}
    if raw_json:
        try:
            ba_meta = json.loads(raw_json)
        except Exception:
            pass
    if rc <= 0 or not lock_path.is_file():
        raise RuntimeError(f"PC Pre-Scan BA rejected (rc={rc}): {summary or ba_meta.get('reason', 'unknown')}")

    blob = lock_path.read_bytes()
    elapsed_s = round(time.time() - t0, 2)
    return {
        "ok": True,
        "locked_kfs": int(counts_arr[0]),
        "locked_points": int(counts_arr[1]),
        "blob_bytes": len(blob),
        "lock_blob_b64": base64.b64encode(blob).decode("ascii"),
        "summary": summary,
        "metrics": ba_meta,
        "gpu": models.gpu_name or models.device_label,
        "elapsed_s": elapsed_s,
    }
