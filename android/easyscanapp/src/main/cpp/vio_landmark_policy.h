#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "supervins/utility/landmark_quality.h"

namespace supervins {

/// Per-feature multi-solve 3D world stability state tracked on the VIO backend thread.
struct StableLandmarkEntry {
  Eigen::Vector3d p_w_raw = Eigen::Vector3d::Zero();
  Eigen::Vector3d p_w_locked = Eigen::Vector3d::Zero();
  int stable_solves = 0;
  uint64_t last_seen_frame = 0;
};

/// Single source of truth for all three post-Ceres landmark export tiers:
///  1. `strict_calib`: pure multi-view (>= 3.5 deg) landmarks for `VioSurfaceLaserCalibrator`.
///  2. `live_mv` / `live_stereo`: active 3D landmarks for `VIO POINTS` live dots & 3D Scan Box gate.
///  3. `loop_hq_mv` / `loop_hq_stereo`: saved Tier-2 map anchors in `VioLoopCloser` keyframes.
struct VioLandmarkGatePolicy {
  LandmarkQualityConfig strict_calib;
  LandmarkQualityConfig live_mv;
  LandmarkQualityConfig live_stereo;
  LandmarkQualityConfig loop_hq_mv;
  LandmarkQualityConfig loop_hq_stereo;

  static VioLandmarkGatePolicy forFocalPx(double cam0_focal_px) {
    VioLandmarkGatePolicy p;

    // 1) Strict multi-view calibration landmarks (`getWorldLandmarks`, >= 3.5 deg parallax)
    //    kept 100% pure for `VioSurfaceLaserCalibrator` flat-desk refitting.
    p.strict_calib.min_obs = 4;
    p.strict_calib.min_obs_high_parallax = 3;
    p.strict_calib.min_parallax_deg = 3.5;
    p.strict_calib.high_parallax_deg = 5.0;
    p.strict_calib.max_rms_reproj_px = 1.5;
    p.strict_calib.max_single_reproj_px = 2.8;
    p.strict_calib.focal_px = cam0_focal_px;

    // 2) Active Ceres 3D landmarks (`getLiveLandmarks` for `VIO POINTS` live green dots +
    //    `updateBackendTrack3DGate` 3D Scan Box background rejection).
    p.live_mv = p.strict_calib;
    p.live_mv.min_obs = 3;
    p.live_mv.min_obs_high_parallax = 2;
    p.live_mv.min_parallax_deg = 0.75;
    p.live_mv.high_parallax_deg = 1.40;
    p.live_mv.max_rms_reproj_px = 1.80;
    p.live_mv.max_single_reproj_px = 3.20;
    p.live_mv.max_depth_m = 4.50;

    p.live_stereo = p.strict_calib;
    p.live_stereo.min_obs = 2;
    p.live_stereo.min_obs_high_parallax = 2;
    p.live_stereo.min_parallax_deg = 0.0;
    p.live_stereo.high_parallax_deg = 0.0;
    p.live_stereo.max_rms_reproj_px = 1.80;
    p.live_stereo.max_single_reproj_px = 3.20;
    p.live_stereo.max_depth_m = 3.20;

    // 3) Saved Tier-2 map anchors for `VioLoopCloser` keyframes (`mem` points).
    //    Multi-view anchors require genuine camera baseline (>= 1.8 deg); close-range stereo-only
    //    anchors are capped at 0.75 m so 14.92 mm baseline disparity noise (sigma_Z ~ Z^2 / fB)
    //    cannot freeze noisy 1-2.5 m background points into the saved map before motion parallax.
    p.loop_hq_mv = p.strict_calib;
    p.loop_hq_mv.min_obs = 3;
    p.loop_hq_mv.min_obs_high_parallax = 3;
    p.loop_hq_mv.min_parallax_deg = 1.80;
    p.loop_hq_mv.high_parallax_deg = 1.80;
    p.loop_hq_mv.max_rms_reproj_px = 1.35;
    p.loop_hq_mv.max_single_reproj_px = 2.40;
    p.loop_hq_mv.max_depth_m = 3.50;

    p.loop_hq_stereo = p.loop_hq_mv;
    p.loop_hq_stereo.min_obs = 3;
    p.loop_hq_stereo.min_obs_high_parallax = 3;
    p.loop_hq_stereo.min_parallax_deg = 0.0;
    p.loop_hq_stereo.high_parallax_deg = 0.0;
    p.loop_hq_stereo.max_rms_reproj_px = 1.25;
    p.loop_hq_stereo.max_single_reproj_px = 2.20;
    p.loop_hq_stereo.max_depth_m = 0.75;

    return p;
  }

  /// Cross-ray lateral screen tolerance (metres) at camera-to-point distance `ray_dist_m`.
  static double lateralToleranceM(double ray_dist_m) {
    const double d = std::max(0.10, ray_dist_m);
    return std::clamp(0.014 * d, 0.0050, 0.0280);
  }

  /// Along-ray axial depth convergence tolerance (metres), matching physical `Z^2 / (f * B)` scaling.
  static double axialToleranceM(double ray_dist_m) {
    const double d = std::max(0.10, ray_dist_m);
    return std::clamp(0.020 * d + 0.055 * d * d, 0.0100, 0.1600);
  }

  /// Updates multi-solve stability by decomposing step & lock drift into cross-ray lateral shift
  /// (rejects moving/shimmering points) vs along-ray depth convergence (preserves lock while
  /// Ceres refines range along the viewing ray). Returns updated `sl.stable_solves`.
  static int updateStability(
      StableLandmarkEntry &sl,
      const Eigen::Vector3d &p_w_cand,
      const Eigen::Vector3d &cam_center_cur,
      uint64_t cur_bf) {
    const Eigen::Vector3d ray_vec = p_w_cand - cam_center_cur;
    const double ray_dist = std::max(0.10, ray_vec.norm());
    const Eigen::Vector3d ray_unit =
        (ray_vec.norm() > 1e-6) ? (ray_vec / ray_vec.norm()) : Eigen::Vector3d(0.0, 0.0, 1.0);
    const double lat_tol_m = lateralToleranceM(ray_dist);
    const double ax_tol_m = axialToleranceM(ray_dist);

    if (sl.stable_solves == 0) {
      sl.p_w_raw = p_w_cand;
      sl.p_w_locked = p_w_cand;
      sl.stable_solves = 1;
    } else {
      const Eigen::Vector3d dp_step = p_w_cand - sl.p_w_raw;
      const double step_ax = std::fabs(dp_step.dot(ray_unit));
      const double step_lat = (dp_step - dp_step.dot(ray_unit) * ray_unit).norm();
      const Eigen::Vector3d dp_lock = p_w_cand - sl.p_w_locked;
      const double lock_ax = std::fabs(dp_lock.dot(ray_unit));
      const double lock_lat = (dp_lock - dp_lock.dot(ray_unit) * ray_unit).norm();
      if (step_lat <= lat_tol_m && step_ax <= ax_tol_m &&
          lock_lat <= 2.4 * lat_tol_m && lock_ax <= 2.4 * ax_tol_m) {
        sl.p_w_raw = p_w_cand;
        sl.stable_solves = std::min(sl.stable_solves + 1, 1000);
        const double beta = (sl.stable_solves >= 6) ? 0.12 : 0.25;
        sl.p_w_locked = (1.0 - beta) * sl.p_w_locked + beta * p_w_cand;
      } else {
        sl.p_w_raw = p_w_cand;
        sl.p_w_locked = p_w_cand;
        sl.stable_solves = 1;
      }
    }
    sl.last_seen_frame = cur_bf;
    return sl.stable_solves;
  }

  /// Minimum consecutive solves required for a Tier-2 saved loop anchor.
  static int requiredAnchorSolves(int stereo_obs_cnt, int n_obs) {
    return (n_obs >= 5 && stereo_obs_cnt >= 2) ? 2 : 3;
  }

  /// Whether a stereo-observed feature qualifies for the `loop_hq_stereo` Tier-2 anchor path.
  static bool stereoQualifiesForAnchor(
      bool stereo_active, int stereo_obs_cnt, int n_obs, double depth_m,
      const LandmarkQualityConfig &st_cfg) {
    return stereo_active &&
           stereo_obs_cnt >= 2 &&
           n_obs >= st_cfg.min_obs &&
           depth_m <= st_cfg.max_depth_m;
  }
};

}  // namespace supervins
