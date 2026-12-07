#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>

namespace supervins {

/// Multi-view triangulation quality gate for exported VIO 3D landmarks and loop-closure anchors.
///
/// Rejects:
///  - 1-frame / 2-frame short-baseline (15 mm) stereo-only depths,
///  - pure-rotation or hovering features with insufficient triangulation parallax angle,
///  - tracks with poor multi-frame reprojection error or negative/out-of-range depth in any view.
struct LandmarkQualityConfig {
  int min_obs = 4;                   // Standard minimum multi-view observations in sliding window
  int min_obs_high_parallax = 3;     // Minimum observations allowed when parallax >= high_parallax_deg
  double min_parallax_deg = 3.5;     // Minimum pairwise 3D ray angle across observing camera centers
  double high_parallax_deg = 5.0;    // Parallax angle required to accept min_obs_high_parallax
  double max_rms_reproj_px = 1.5;    // Max RMS reprojection error across all observations (px)
  double max_single_reproj_px = 2.8; // Max single-frame reprojection error (px)
  double min_depth_m = 0.08;         // Minimum valid depth in every observing camera frame (m)
  double max_depth_m = 8.0;          // Maximum valid depth in every observing camera frame (m)
  double focal_px = 450.0;           // cam0 focal length (px) for normalized-plane -> pixel scaling
};

struct LandmarkQualityResult {
  bool ok = false;
  int obs_count = 0;
  double max_parallax_deg = 0.0;
  double rms_reproj_px = 0.0;
  double max_reproj_px = 0.0;
  double quality_score = 0.0;
  Eigen::Vector3d p_w = Eigen::Vector3d::Zero();
};

inline double landmarkClamp(double v, double lo, double hi) {
  return (v < lo) ? lo : ((v > hi) ? hi : v);
}

/// Evaluates whether a converged sliding-window feature has genuine multi-view triangulation
/// geometry (track length, 3D ray parallax angle, and multi-frame reprojection accuracy).
///
/// @param start_frame   First sliding-window slot observing this feature (`f.start_frame`)
/// @param max_slot      Highest valid sliding-window slot (`min(WINDOW_SIZE, frame_count)`)
/// @param estimated_depth Converged depth in `start_frame` cam0 (`f.estimated_depth`, metres)
/// @param obs_rays      Observed undistorted rays `(x_n, y_n, 1)` per frame (`f.feature_per_frame[k].point`)
/// @param Rs            Sliding-window IMU->World rotations `R_WI[0..max_slot]`
/// @param Ps            Sliding-window IMU->World positions `p_IinW[0..max_slot]`
/// @param R_IC          cam0->IMU rotation `ric[0]`
/// @param t_IC          cam0->IMU translation `tic[0]`
/// @param cfg           Quality gate thresholds
inline LandmarkQualityResult evaluateMultiViewLandmark(
    int start_frame,
    int max_slot,
    double estimated_depth,
    const std::vector<Eigen::Vector3d> &obs_rays,
    const Eigen::Matrix3d *Rs,
    const Eigen::Vector3d *Ps,
    const Eigen::Matrix3d &R_IC,
    const Eigen::Vector3d &t_IC,
    const LandmarkQualityConfig &cfg) {
  LandmarkQualityResult res;
  if (!Rs || !Ps || start_frame < 0 || start_frame > max_slot) return res;
  if (!std::isfinite(estimated_depth) || estimated_depth < cfg.min_depth_m || estimated_depth > cfg.max_depth_m) {
    return res;
  }
  if (!R_IC.allFinite() || !t_IC.allFinite()) return res;

  const int req_min_obs = std::max(2, std::min(cfg.min_obs, cfg.min_obs_high_parallax));
  const int n_raw = static_cast<int>(obs_rays.size());
  if (n_raw < req_min_obs) return res;
  if (!Rs[start_frame].allFinite() || !Ps[start_frame].allFinite()) return res;
  if (!obs_rays[0].allFinite()) return res;

  // Triangulated world position from the anchor observation (identical to Estimator convention).
  const Eigen::Vector3d p_cam_0 = estimated_depth * obs_rays[0];
  const Eigen::Vector3d p_w = Rs[start_frame] * (R_IC * p_cam_0 + t_IC) + Ps[start_frame];
  if (!p_w.allFinite()) return res;

  const double focal = (std::isfinite(cfg.focal_px) && cfg.focal_px > 50.0) ? cfg.focal_px : 450.0;
  const Eigen::Matrix3d R_IC_T = R_IC.transpose();

  // Fixed-capacity stack arrays (sliding window is <= 11 frames) for zero heap allocations.
  constexpr int MAX_SLOTS = 16;
  Eigen::Vector3d unit_rays[MAX_SLOTS];
  int valid_obs = 0;
  double sum_err2_px = 0.0;
  double max_err_px = 0.0;

  for (int k = 0; k < n_raw && valid_obs < MAX_SLOTS; ++k) {
    const int slot = start_frame + k;
    if (slot < 0 || slot > max_slot) break;
    if (!Rs[slot].allFinite() || !Ps[slot].allFinite() || !obs_rays[k].allFinite()) return res;

    // Project p_w into cam0 at window slot `slot`.
    const Eigen::Vector3d p_cam = R_IC_T * (Rs[slot].transpose() * (p_w - Ps[slot]) - t_IC);
    if (!p_cam.allFinite() || p_cam.z() < cfg.min_depth_m || p_cam.z() > cfg.max_depth_m) {
      return res;
    }

    const double obs_z = (std::fabs(obs_rays[k].z()) > 1e-6) ? obs_rays[k].z() : 1.0;
    const double ox = obs_rays[k].x() / obs_z;
    const double oy = obs_rays[k].y() / obs_z;
    const double px = p_cam.x() / p_cam.z();
    const double py = p_cam.y() / p_cam.z();
    const double err_px = std::hypot(px - ox, py - oy) * focal;
    if (!std::isfinite(err_px) || err_px > cfg.max_single_reproj_px) {
      return res;
    }
    sum_err2_px += err_px * err_px;
    if (err_px > max_err_px) max_err_px = err_px;

    // Camera center in world -> unit ray to landmark p_w (immune to pure rotation).
    const Eigen::Vector3d cam_center_w = Ps[slot] + Rs[slot] * t_IC;
    const Eigen::Vector3d diff = p_w - cam_center_w;
    const double dist = diff.norm();
    if (!std::isfinite(dist) || dist < cfg.min_depth_m) return res;
    unit_rays[valid_obs++] = diff / dist;
  }

  if (valid_obs < req_min_obs) return res;

  const double rms_px = std::sqrt(sum_err2_px / static_cast<double>(valid_obs));
  if (!std::isfinite(rms_px) || rms_px > cfg.max_rms_reproj_px) return res;

  // Maximum pairwise triangulation angle across all observing camera centers.
  double min_dot = 1.0;
  for (int a = 0; a < valid_obs; ++a) {
    for (int b = a + 1; b < valid_obs; ++b) {
      const double d = landmarkClamp(unit_rays[a].dot(unit_rays[b]), -1.0, 1.0);
      if (d < min_dot) min_dot = d;
    }
  }
  constexpr double RAD_TO_DEG = 57.295779513082320876;
  const double max_parallax_deg = std::acos(min_dot) * RAD_TO_DEG;

  const bool passes_obs_parallax =
      (valid_obs >= cfg.min_obs && max_parallax_deg >= cfg.min_parallax_deg) ||
      (valid_obs >= cfg.min_obs_high_parallax && max_parallax_deg >= cfg.high_parallax_deg);
  if (!passes_obs_parallax) return res;

  res.ok = true;
  res.obs_count = valid_obs;
  res.max_parallax_deg = max_parallax_deg;
  res.rms_reproj_px = rms_px;
  res.max_reproj_px = max_err_px;
  res.quality_score = std::min(max_parallax_deg, 25.0) / (0.35 + rms_px);
  res.p_w = p_w;
  return res;
}

}  // namespace supervins
