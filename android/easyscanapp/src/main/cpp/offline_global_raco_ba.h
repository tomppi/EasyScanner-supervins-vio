#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifndef GLOBAL_RACO_BA_NO_POSELIB
#include <PoseLib/misc/decompositions.h>
#include <PoseLib/robust.h>
#include <PoseLib/robust/ransac_impl.h>
#include <PoseLib/robust/sampling.h>
#include <PoseLib/robust/utils.h>
#include <PoseLib/solvers/p4pf.h>
#include <PoseLib/solvers/relpose_upright_3pt.h>
#endif

#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)
#include "vk_compute_hub.h"
#endif

#if defined(__ANDROID__) && !defined(GLOBAL_RACO_BA_HOST_TEST) && !defined(VIO_LOOP_HOST_TEST)
#include <android/log.h>
#define GBALOG(...) __android_log_print(ANDROID_LOG_INFO, "GlobalRacoBa", __VA_ARGS__)
#define GBALOGW(...) __android_log_print(ANDROID_LOG_WARN, "GlobalRacoBa", __VA_ARGS__)
#else
#define GBALOG(...) do { std::printf("[GlobalRacoBa] "); std::printf(__VA_ARGS__); std::printf("\n"); } while (0)
#define GBALOGW(...) do { std::printf("[GlobalRacoBa WARN] "); std::printf(__VA_ARGS__); std::printf("\n"); } while (0)
#endif

namespace supervins {

/// Offline Global RaCo-C + LighterGlue 6-DoF Bundle Adjustment engine.
///
/// Reuses the RaCo-C keypoints, 2x2 anisotropic covariances, and 64-D XFeat descriptors that
/// `VioLoopCloser` already captured in RAM during the scan (0 extra NPU feature extraction!),
/// discovers all spatially covisible sequential + 360-deg loop pairs across the full session,
/// geometrically verifies matches with calibrated 5-pt LO-RANSAC (PoseLib), builds global
/// multi-view feature tracks, and runs a 2-pass Sparse Schur-Complement 6-DoF LM Bundle
/// Adjustment with:
///   1. Anisotropic RaCo 2x2 covariance-whitened Huber reprojection terms,
///   2. Relative SE(3) VIO odometry edge priors (preserving true metric scale & bridging
///      low-texture segments without absolute rubber-banding),
///   3. Per-keyframe IMU gravity priors, and
///   4. Fixed-anchor pinning for 2-World Splat-Locked keyframes.
///
/// Exports exact per-knot 6-DoF SE(3) residual corrections `[ts, qw, qx, qy, qz, dtx, dty, dtz]`
/// (composing final BA world transform with `live_drift(ts)^{-1}`) so `VioLoopTrajectoryPolisher`
/// upgrades every 60 Hz laser sweep in `frames.csv` and every photo in `splat_session.json`.
class OfflineGlobalRacoBa {
public:
  static constexpr int kDescDim = 64;
  static constexpr int kMaxBaKfs = 400;
  static constexpr int kMaxPairs = 2500;
  static constexpr int kMaxBaPoints = 20000;
  // Minimum multi-view geometric quality required before locking a BA landmark as a fixed 3D
  // anchor in PersistentVioMap / VioLoopCloser (prunes noisy 2-view / low-parallax depth tails
  // and aperture-degenerate 1D edges with >25 mm worst-axis 3D uncertainty).
  static constexpr int kLockMinObs = 3;
  static constexpr float kLockMinParallaxDeg = 6.0f;
  static constexpr float kLockMaxRmsReprojPx = 1.8f;
  static constexpr float kLockMaxSigma3dM = 0.025f;
  // Compact 15x15 bilinear-centered high-res (960x720) patches for multi-view photometric BA.
  static constexpr int kPatchRadius = 7;
  static constexpr int kPatchSize = 2 * kPatchRadius + 1;      // 15
  static constexpr int kPatchArea = kPatchSize * kPatchSize;   // 225
  // Sparse 21x21 bilinear-centered Wide (1920x1440, 3x scale) patches for sub-pixel Wide BA factors.
  static constexpr int kWidePatchRadius = 10;
  static constexpr int kWidePatchSize = 2 * kWidePatchRadius + 1;        // 21
  static constexpr int kWidePatchArea = kWidePatchSize * kWidePatchSize; // 441
  static constexpr int kMaxWideBaPoints = 16000;

  struct Camera {
    double fx = 432.0;
    double fy = 432.0;
    double cx = 320.0;
    double cy = 240.0;
    int width = 640;
    int height = 480;
    double k1 = 0.0;
    double k2 = 0.0;
    double p1 = 0.0;
    double p2 = 0.0;

    /// Returns per-frame focus-breathing / VCM principal-point corrected intrinsics.
    Camera withFocusCorrection(double fx_sc, double fy_sc, double dcx, double dcy) const {
      Camera c = *this;
      if (std::isfinite(fx_sc) && fx_sc >= 0.90 && fx_sc <= 1.10) c.fx *= fx_sc;
      if (std::isfinite(fy_sc) && fy_sc >= 0.90 && fy_sc <= 1.10) c.fy *= fy_sc;
      if (std::isfinite(dcx) && std::fabs(dcx) <= 20.0) c.cx += dcx;
      if (std::isfinite(dcy) && std::fabs(dcy) <= 20.0) c.cy += dcy;
      return c;
    }

    /// Exact iterative Brown-Conrady undistortion (matches supervins::CameraModel::undistort).
    Eigen::Vector2d undistort(double u, double v) const {
      const double x0 = (u - cx) / fx;
      const double y0 = (v - cy) / fy;
      if (k1 == 0.0 && k2 == 0.0 && p1 == 0.0 && p2 == 0.0) {
        return Eigen::Vector2d(x0, y0);
      }
      double x = x0;
      double y = y0;
      for (int iter = 0; iter < 12; ++iter) {
        const double r2 = x * x + y * y;
        if (r2 > 9.0) break;
        const double rad = 1.0 + r2 * (k1 + r2 * k2);
        const double dRad = k1 + 2.0 * r2 * k2;
        const double fxv = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - x0;
        const double fyv = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - y0;
        if (fxv * fxv + fyv * fyv < 1e-20) break;
        const double j00 = rad + 2.0 * x * x * dRad + 2.0 * p1 * y + 6.0 * p2 * x;
        const double j01 = 2.0 * x * y * dRad + 2.0 * p1 * x + 2.0 * p2 * y;
        const double j11 = rad + 2.0 * y * y * dRad + 2.0 * p2 * x + 6.0 * p1 * y;
        const double det = j00 * j11 - j01 * j01;
        if (std::fabs(det) < 1e-12 || !std::isfinite(det)) break;
        x -= (j11 * fxv - j01 * fyv) / det;
        y -= (-j01 * fxv + j00 * fyv) / det;
      }
      return Eigen::Vector2d(x, y);
    }

    /// Forward Brown-Conrady projection from normalized ray (x, y) to distorted pixel (u, v).
    Eigen::Vector2d projectNormalized(double x, double y) const {
      if (k1 == 0.0 && k2 == 0.0 && p1 == 0.0 && p2 == 0.0) {
        return Eigen::Vector2d(fx * x + cx, fy * y + cy);
      }
      const double r2 = x * x + y * y;
      const double rad = 1.0 + r2 * (k1 + r2 * k2);
      const double xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
      const double yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
      return Eigen::Vector2d(fx * xd + cx, fy * yd + cy);
    }

    /// Exact 2x2 Jacobian d(xd, yd) / d(x, y) of forward Brown-Conrady lens distortion.
    Eigen::Matrix2d distortJacobian(double x, double y) const {
      if (k1 == 0.0 && k2 == 0.0 && p1 == 0.0 && p2 == 0.0) {
        return Eigen::Matrix2d::Identity();
      }
      const double r2 = x * x + y * y;
      const double rad = 1.0 + r2 * (k1 + r2 * k2);
      const double dRad = k1 + 2.0 * r2 * k2;
      Eigen::Matrix2d J;
      J(0, 0) = rad + 2.0 * x * x * dRad + 2.0 * p1 * y + 6.0 * p2 * x;
      J(0, 1) = 2.0 * x * y * dRad + 2.0 * p1 * x + 2.0 * p2 * y;
      J(1, 0) = J(0, 1);
      J(1, 1) = rad + 2.0 * y * y * dRad + 2.0 * p2 * x + 6.0 * p1 * y;
      return J;
    }
  };

  struct LiveDriftKnot {
    double ts = 0.0;
    double yaw = 0.0;
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
    bool has_rot6 = false;

    Eigen::Matrix3d rotation() const {
      return has_rot6 ? q.normalized().toRotationMatrix() : rotZ(yaw);
    }
  };

  struct Keyframe {
    double ts = 0.0;
    // Raw VIO camera-to-world pose at capture (world frame W_vio).
    Eigen::Matrix3d R_WC_vio = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_CinW_vio = Eigen::Vector3d::Zero();
    // Initial camera-to-world pose from 4-DoF PoseGraph4DoF (starting point for 6-DoF BA).
    Eigen::Matrix3d R_WC_init = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_CinW_init = Eigen::Vector3d::Zero();
    // True when captured while 2-World Splat Lock or Pre-Scan Global BA locked this keyframe.
    bool is_fixed_anchor = false;
    // True specifically for Pre-Scan Global BA anchors so scan keyframes keep >= 2/3 of the BA budget.
    bool is_prescan_anchor = false;
    bool roi_active = false;

    int n_kp = 0;
    int desc_dim = kDescDim;      // 64 for live XFeat; 128 for offline FP16 ALIKED
    std::vector<float> kp;        // 2 * n_kp (640x480 px)
    std::vector<float> un;        // 2 * n_kp (undistorted normalized ray x/z, y/z)
    std::vector<float> cov;       // 3 * n_kp (RaCo sxx, sxy, syy in 640x480 px^2; optional)
    std::vector<float> desc;      // desc_dim * n_kp (L2-normalized 64-D XFeat or 128-D ALIKED)
    std::vector<float> kp_rank;   // optional per-keypoint RaCo ranker score (>0; weights global_desc_vec)
    std::vector<uint8_t> in_roi;
    std::vector<uint8_t> has_3d;
    std::vector<Eigen::Vector3f> p3d_cam;
    std::vector<float> laser_z_m; // n_kp calibrated camera-frame laser depth (meters; 0 if unavailable)
    float patch_scale = 0.0f;     // patch_px / cam_px (e.g. 1.5 for 960x720 patches vs 640x480 cam)
    std::vector<uint8_t> patches; // kPatchArea * n_kp bilinear-centered grayscale patches (optional)
    std::vector<uint8_t> patch_valid; // n_kp flags (1 if full 15x15 patch was strictly inside frame)
    // Optional per-KF cam0 focus-breathing / VCM principal-point intrinsics correction
    // (identity for fixed-focus UW stereo; active for monocular autofocus Wide VIO).
    float cam0_fx_sc = 1.0f;
    float cam0_fy_sc = 1.0f;
    float cam0_dcx = 0.0f;
    float cam0_dcy = 0.0f;
    // Optional sparse 21x21 Wide (cam1, e.g. 1920x1440) patches + exact per-KF async cam0->cam1 rig.
    bool has_wide = false;
    Eigen::Matrix3d wide_R_10 = Eigen::Matrix3d::Identity();
    Eigen::Vector3d wide_t_10 = Eigen::Vector3d::Zero();
    float wide_fx_sc = 1.0f;
    float wide_fy_sc = 1.0f;
    float wide_dcx = 0.0f;
    float wide_dcy = 0.0f;
    float wide_patch_scale = 0.0f;       // e.g. 3.0 for 1920x1440 vs 640x480 canonical cam1
    std::vector<int16_t> wide_patch_idx; // n_kp (-1 if absent, else 0..N_wp-1 into packed wide arrays)
    std::vector<float> wide_seed_uv;     // 2 * N_wp canonical 640x480 (u1, v1) patch centers
    std::vector<uint8_t> wide_patches;   // kWidePatchArea * N_wp bilinear-centered grayscale patches
    float global_desc[kDescDim] = {};
    std::vector<float> global_desc_vec; // optional arbitrary-dim (e.g. 128-D ALIKED) global descriptor

    // Full-resolution grayscale Y8 luma images (zero-copy shared_ptr; optional fallback to 15x15/21x21 patches)
    std::shared_ptr<const std::vector<uint8_t>> uw_luma;
    int uw_luma_w = 0;
    int uw_luma_h = 0;
    float uw_luma_scale = 0.0f;

    std::shared_ptr<const std::vector<uint8_t>> wide_luma;
    int wide_luma_w = 0;
    int wide_luma_h = 0;
    float wide_luma_scale = 0.0f;
  };

  struct OptPointObs {
    int kf_orig = -1; // index into Snapshot::kfs
    int kp = -1;      // keypoint index inside working keyframe (-1 if projected from Wide)
    float u = -1.0f;  // canonical 640x480 UW x coordinate (valid even after offline re-extraction)
    float v = -1.0f;  // canonical 640x480 UW y coordinate
  };

  /// Multi-view bundle-adjusted 3D object landmark exported by `solve()`.
  struct OptPoint {
    Eigen::Vector3d p_w = Eigen::Vector3d::Zero();
    Eigen::Vector3f view_dirs[4] = {
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
    };
    uint8_t num_views = 0;
    float desc[kDescDim] = {};
    bool has_xfeat_desc = true; // false in offline 128-D ALIKED mode until stamped with 64-D XFeat
    float cov_xx = 1.0f;
    float cov_xy = 0.0f;
    float cov_yy = 1.0f;
    // Propagated world-frame 3x3 3D landmark covariance Sigma_3D = H_pp^{-1} (m^2),
    // computed from per-view anisotropic RaCo 2x2 covariances + laser depth factors.
    // Symmetric upper triangle: [xx, xy, xz, yy, yz, zz].
    bool has_cov3d = false;
    float cov3d_w[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sigma3d_max_m = 0.0f; // worst-axis 1-sigma 3D std sqrt(lambda_max(Sigma_3D)) in metres
    int obs_count = 0;
    float max_parallax_deg = 0.0f;
    float rms_reproj_px = -1.0f;
    bool in_roi = false;
    bool spans_loop = false;
    bool has_laser_depth = false;
    std::vector<OptPointObs> obs;
  };

  /// True when a bundle-adjusted 3D landmark has enough multi-view parallax, sub-pixel
  /// reprojection tightness, and bounded RaCo-propagated 3D uncertainty (not an aperture-blind
  /// 1D edge stretched along the sweep direction) to be locked as a fixed 3D anchor.
  static bool isHighAccuracyAnchor(const OptPoint& op) {
    if (!op.p_w.allFinite() || op.num_views == 0 ||
        !std::isfinite(op.max_parallax_deg) || !std::isfinite(op.rms_reproj_px)) {
      return false;
    }
    if (op.rms_reproj_px < 0.0f || op.rms_reproj_px > kLockMaxRmsReprojPx) return false;
    if (op.has_cov3d && (!std::isfinite(op.sigma3d_max_m) || op.sigma3d_max_m > kLockMaxSigma3dM)) {
      return false;
    }
    if (op.has_laser_depth && op.obs_count >= 2) return true;
    return op.obs_count >= kLockMinObs && op.max_parallax_deg >= kLockMinParallaxDeg;
  }

  struct ImuSample {
    double ts = 0.0;
    Eigen::Vector3d val = Eigen::Vector3d::Zero();
  };

  struct ImuStreamData {
    std::vector<ImuSample> acc;
    std::vector<ImuSample> gyr;
    Eigen::Matrix3d R_IC = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_IC = Eigen::Vector3d::Zero();
    bool has_extrinsics = false;
  };

  struct Snapshot {
    using Kf = Keyframe;
    Camera cam;
    Camera cam1;
    bool has_cam1 = false;
    std::vector<Keyframe> kfs;
    std::vector<LiveDriftKnot> live_drift_log;
  };

  /// Match callback signature (matches `sp_loop_lightglue_match` / offline FP16 `LightGlue+`).
  /// Returns number of matched pairs written to `out_pairs` as `[a0, b0, a1, b1, ...]`.
  using MatchFn = std::function<int(
      const float* kp0, const float* desc0, int n0,
      const float* kp1, const float* desc1, int n1,
      int* out_pairs, int max_pairs)>;

  /// Optional scored match callback returning per-match confidence scores in `out_scores` ([0, 1]).
  /// Takes precedence over `MatchFn` when populated on `Options::match_with_scores_fn`.
  using MatchWithScoresFn = std::function<int(
      const float* kp0, const float* desc0, int n0,
      const float* kp1, const float* desc1, int n1,
      int* out_pairs, float* out_scores, int max_pairs)>;

  /// Optional offline per-keyframe re-extractor (e.g., high-res FP16 RaCo + 128-D ALIKED).
  /// Populates a cloned working Keyframe `dst` from `src` (never mutating the input Snapshot).
  using OfflineExtractFn = std::function<bool(const Keyframe& src, const Camera& cam, Keyframe& dst)>;
  using OfflineWideExtractFn = std::function<bool(const Keyframe& src, const Camera& cam1, Keyframe& dst_wide)>;

  /// Optional full-scan laser depth tagger invoked after Pass-1 visual BA + UW ZNCC track
  /// refinement/completion, populating `io_laser_z[kf][obs]` (camera-frame metres; 0 if unavailable)
  /// for ALL refined & completed observations in `work_un` using Pass-1's 6-DoF poses before Pass-2.
  using PostPass1LaserDepthFn = std::function<void(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam,
      const std::vector<std::vector<float>>& work_un,
      const std::vector<Eigen::Matrix3d>& R_cw_p1,
      const std::vector<Eigen::Vector3d>& t_cw_p1,
      std::vector<std::vector<float>>& io_laser_z)>;

  struct Options {
    int max_kfs = kMaxBaKfs;
    int max_pairs = kMaxPairs;
    int max_points = kMaxBaPoints;
    int pass1_iters = 16;
    int pass2_iters = 20;
    double pass1_huber_px = 3.0;
    double pass2_huber_px = 1.2;
    double ransac_epi_px = 2.5;
    int min_seq_inliers = 14;
    int min_loop_inliers = 16;
    double min_tri_angle_deg = 1.2;
    double grav_sigma_rad = 0.012;     // ~0.69 deg IMU gravity prior
    double odom_rot_base_rad = 0.008;  // ~0.46 deg relative rotation floor
    double odom_rot_rel = 0.04;
    double odom_pos_base_m = 0.0025;   // 2.5 mm relative step floor
    double odom_pos_rel = 0.030;       // 3.0% of step length
    double max_accept_rms_px = 2.2;
    double min_scale_ratio = 0.92;
    double max_scale_ratio = 1.08;
    double max_grav_delta_deg = 4.0;
    bool use_aniso_cov = true;
    bool use_laser_depth = true;
    bool use_patch_refine = true;             // Multi-view 960x720 photometric patch alignment before Pass 2
    bool use_wide_patch_ba = true;            // Multi-view 1920x1440 Wide photometric factors in Pass 2
    double wide_obs_weight = 1.50;            // Residual scale in canonical 640x480 cam1 px (~2x angular leverage vs UW 960x720)
    double laser_depth_sigma_min_m = 0.005;   // 5 mm floor for calibrated laser metric depth
    double laser_depth_sigma_rel = 0.015;     // 1.5% relative laser depth sigma
    // Phase 1 desktop-grade full-frame parallel workstation BA options:
    bool use_hybrid_cpu_gpu_matcher = true;
    int max_lg_fallback_pairs = 240;
    bool enable_full_img_zncc_completion = true;
    bool include_wide_points_in_output = true;
    int max_ba_points = kMaxBaPoints;
    int max_wide_ba_points = kMaxWideBaPoints;
    // Solver concurrency & sparse Schur threshold (0 = auto min(5, hw_threads), M > 64 -> SimplicialLDLT):
    int ba_num_threads = 0;
    int sparse_schur_min_kfs = 65;
    // Offline FP16 RaCo (1024-2048 kp) + ALIKED (128-D) + LightGlue+ upgrade options:
    OfflineExtractFn offline_extract_fn = nullptr;
    OfflineWideExtractFn offline_wide_extract_fn = nullptr;
    PostPass1LaserDepthFn post_pass1_laser_depth_fn = nullptr;
    int max_lg_upgrade_pairs = 0;          // When > 0, also upgrade weak/loop MNN pairs with LightGlue+
    int lg_upgrade_inlier_thresh = 180;    // Upgrade verified pairs with fewer inliers than this
    bool unfreeze_prescan_anchors = false; // Post-Scan BA: use Pre-Scan BA poses as init guess, not frozen pins
    // When true (board-free laser plane on calibrated protected-baseline Stereo-UW rig), scale-align
    // Pass-2 laser depths by the Pass-1 median ratio so a biased auto-plane never stretches true
    // Stereo-UW visual scale before Post-BA 3-DoF laser-plane refinement runs.
    bool preserve_visual_scale_for_laser = false;
    int laser_frames_loaded = 0;           // Diagnostic: session laser frames loaded for post-Pass-1 tagging
    std::string offline_backend_label;
    // Phase 1/2 PoseLib geometric verification & score weighting:
    bool use_upright_relpose = true;            // Fast upright 3-pt gravity RANSAC + 6-DoF TR-IRLS polish
    bool use_planar_homography_fallback = true; // Homography + motion_from_homography for flat-desk pairs
    MatchWithScoresFn match_with_scores_fn = nullptr;
    // Phase 5A True Visual-Inertial Global BA (raw 480 Hz IMU stream + exact R_IC, t_IC):
    std::shared_ptr<ImuStreamData> imu_data;
  };

  struct Result {
    bool accepted = false;
    std::string reject_reason;
    bool used_offline_fp16 = false;
    std::string offline_backend;
    double reextract_ms = 0.0;
    int offline_kfs_reextracted = 0;
    int offline_avg_kp = 0;
    int lg_upgraded_pairs = 0;
    int kfs_total = 0;
    int kfs_used = 0;
    int fixed_anchors = 0;
    int prescan_anchors = 0;
    int pairs_tried = 0;
    int seq_pairs_verified = 0;
    int loop_pairs_verified = 0;
    int tracks_built = 0;
    int points_final = 0;
    int laser_depth_terms = 0;
    int laser_frames_loaded = 0;
    int laser_obs_tagged = 0;
    int laser_gate_n = 0;
    double laser_gate_med = 1.0;
    double laser_gate_iqr = 0.0;
    bool laser_gate_skipped = false;
    int patch_tracks_refined = 0;
    int patch_obs_refined = 0;
    int uw_obs_completed = 0;
    int wide_tracks_added = 0;
    int wide_obs_added = 0;
    int wide_points_exported = 0;
    int wide_coupled_tracks = 0;
    double wide_p4pf_focal_scale = 1.0;
    bool imu_viba_used = false;
    double imu_bg_mrad[3] = {0.0, 0.0, 0.0};
    double imu_ba_mps2[3] = {0.0, 0.0, 0.0};
    int imu_gyro_pairs = 0;
    int imu_grav_kfs = 0;
    bool used_gpu_mnn = false;
    bool used_gpu_zncc = false;
    int lg_fallback_calls = 0;
    double init_rms_px = 0.0;
    double final_rms_px = 0.0;
    double wide_final_rms_px = 0.0;           // Final Wide reprojection RMS in native patch px (e.g. 1920x1440)
    double scale_ratio = 1.0;
    double max_shift_mm = 0.0;
    double max_rot_deg = 0.0;
    double max_grav_delta_deg = 0.0;
    double mnn_ms = 0.0;
    double lg_ms = 0.0;
    double match_ms = 0.0;
    double patch_ms = 0.0;
    double wide_patch_ms = 0.0;
    double ba_ms = 0.0;
    double total_ms = 0.0;
    // Packed 8 doubles per knot: [ts, qw, qx, qy, qz, dtx, dty, dtz]
    std::vector<double> deltas_6dof;
    // Optimized camera-to-world poses for the selected keyframes (diagnostics / tests / Pre-Scan Lock).
    std::vector<int> selected_indices;
    std::vector<Eigen::Matrix3d> opt_R_WC;
    std::vector<Eigen::Vector3d> opt_p_CinW;
    // Exported multi-view bundle-adjusted 3D object landmarks (for Pre-Scan BA Lock & PLY export).
    std::vector<OptPoint> opt_points;
    std::string summary;
    std::string json_report;
  };

  static Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
    Eigen::Matrix3d S;
    S << 0.0, -v.z(), v.y(),
         v.z(), 0.0, -v.x(),
        -v.y(), v.x(), 0.0;
    return S;
  }

  static Eigen::Matrix3d expSO3(const Eigen::Vector3d& w) {
    const double th = w.norm();
    if (th < 1e-8) {
      return Eigen::Matrix3d::Identity() + skew(w);
    }
    const Eigen::Vector3d u = w / th;
    const Eigen::Matrix3d K = skew(u);
    return Eigen::Matrix3d::Identity() + std::sin(th) * K + (1.0 - std::cos(th)) * (K * K);
  }

  static Eigen::Vector3d logSO3(const Eigen::Matrix3d& R) {
    const double cos_th = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
    const double th = std::acos(cos_th);
    if (th < 1e-7) {
      return 0.5 * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    }
    const double s = std::sin(th);
    if (std::fabs(s) < 1e-7) {
      Eigen::AngleAxisd aa(R);
      return aa.axis() * aa.angle();
    }
    const double scale = th / (2.0 * s);
    return scale * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  }

  static Eigen::Matrix3d rotZ(double a) {
    const double c = std::cos(a), s = std::sin(a);
    Eigen::Matrix3d R;
    R << c, -s, 0.0,
         s,  c, 0.0,
         0.0, 0.0, 1.0;
    return R;
  }

  static double wrapAngle(double a) {
    while (a > M_PI) a -= 2.0 * M_PI;
    while (a < -M_PI) a += 2.0 * M_PI;
    return a;
  }

  /// Builds an L2-normalized global descriptor from `kf.desc`, weighting each keypoint by
  /// `rank / sqrt(tr(cov))` when `kf.kp_rank` is populated (uniform sum otherwise).
  static bool buildWeightedGlobalDesc(const Keyframe& kf, std::vector<float>& out_gdesc) {
    const int n = kf.n_kp;
    const int d = kf.desc_dim;
    if (n <= 0 || (d != 64 && d != 128) || (int)kf.desc.size() < n * d) return false;
    const bool has_rank = ((int)kf.kp_rank.size() >= n);
    const bool has_cov = ((int)kf.cov.size() >= n * 3);
    out_gdesc.assign((size_t)d, 0.0f);
    for (int i = 0; i < n; ++i) {
      float w = 1.0f;
      if (has_rank) {
        const float rk = (std::isfinite(kf.kp_rank[(size_t)i]) && kf.kp_rank[(size_t)i] > 0.0f)
            ? kf.kp_rank[(size_t)i] : 0.1f;
        float tr_cov = 1.0f;
        if (has_cov) {
          const float sxx = kf.cov[(size_t)i * 3 + 0];
          const float syy = kf.cov[(size_t)i * 3 + 2];
          if (std::isfinite(sxx) && std::isfinite(syy) && sxx > 0.0f && syy > 0.0f) {
            tr_cov = std::max(0.25f, sxx + syy);
          }
        }
        w = std::clamp(rk / std::sqrt(tr_cov), 0.05f, 20.0f);
      }
      const float* desc_i = kf.desc.data() + (size_t)i * (size_t)d;
      for (int c = 0; c < d; ++c) out_gdesc[(size_t)c] += w * desc_i[c];
    }
    double gn2 = 0.0;
    for (int c = 0; c < d; ++c) gn2 += double(out_gdesc[(size_t)c]) * double(out_gdesc[(size_t)c]);
    if (!std::isfinite(gn2) || gn2 <= 1e-12) return false;
    const float inv = static_cast<float>(1.0 / std::sqrt(gn2));
    for (int c = 0; c < d; ++c) out_gdesc[(size_t)c] *= inv;
    return true;
  }

  static bool computeRacoWhitening(
      float sxx_f, float sxy_f, float syy_f,
      double& W00, double& W01, double& W11) {
    W00 = 1.0; W01 = 0.0; W11 = 1.0;
    const double sxx0 = double(sxx_f);
    const double sxy0 = double(sxy_f);
    const double syy0 = double(syy_f);
    if (!std::isfinite(sxx0) || !std::isfinite(sxy0) || !std::isfinite(syy0) ||
        sxx0 <= 1e-6 || syy0 <= 1e-6) {
      return false;
    }
    constexpr double kRefVar = 1.5;
    constexpr double kMinEig = 0.35;
    constexpr double kMaxEig = 6.0;
    const double a = (sxx0 + 0.25) / kRefVar;
    const double b = sxy0 / kRefVar;
    const double d = (syy0 + 0.25) / kRefVar;
    const double tr = a + d;
    const double diff = a - d;
    const double disc = std::hypot(diff, 2.0 * b);
    const double lamMax = std::clamp(0.5 * (tr + disc), kMinEig, kMaxEig);
    const double lamMin = std::clamp(0.5 * (tr - disc), kMinEig, kMaxEig);
    double cxx, cxy, cyy;
    if (disc > 1e-12) {
      const double th = 0.5 * std::atan2(2.0 * b, diff);
      const double c = std::cos(th), sn = std::sin(th);
      cxx = lamMax * c * c + lamMin * sn * sn;
      cxy = (lamMax - lamMin) * c * sn;
      cyy = lamMax * sn * sn + lamMin * c * c;
    } else {
      cxx = cyy = lamMax;
      cxy = 0.0;
    }
    const double det = std::max(cxx * cyy - cxy * cxy, 1e-9);
    const double ixx = cyy / det;
    const double ixy = -cxy / det;
    const double iyy = cxx / det;
    W00 = std::sqrt(std::max(ixx, 1e-6));
    W01 = ixy / W00;
    W11 = std::sqrt(std::max(iyy - W01 * W01, 1e-6));
    return std::isfinite(W00) && std::isfinite(W01) && std::isfinite(W11);
  }

  /// Fast D-dimensional L2-normalized dot product (ARM64 NEON FMA + scalar fallback).
  template <int D>
  static inline float dotDFast(const float* a, const float* b) {
    static_assert((D % 8) == 0, "Descriptor dimension must be a multiple of 8");
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    for (int c = 0; c < D; c += 8) {
      s0 = vfmaq_f32(s0, vld1q_f32(a + c), vld1q_f32(b + c));
      s1 = vfmaq_f32(s1, vld1q_f32(a + c + 4), vld1q_f32(b + c + 4));
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int c = 0; c < D; c += 4) {
      s0 += a[c + 0] * b[c + 0];
      s1 += a[c + 1] * b[c + 1];
      s2 += a[c + 2] * b[c + 2];
      s3 += a[c + 3] * b[c + 3];
    }
    return (s0 + s1) + (s2 + s3);
#endif
  }

  static inline float dot64Fast(const float* a, const float* b) {
    return dotDFast<64>(a, b);
  }

  static inline float dot128Fast(const float* a, const float* b) {
    return dotDFast<128>(a, b);
  }

  /// ARM64 NEON-accelerated D-dimensional L2-normalized Mutual Nearest Neighbor matcher with
  /// symmetric cosine-distance Lowe ratio test + 4-way unrolled scalar fallback.
  template <int D>
  static int matchMnnD(
      const float* desc0, int n0,
      const float* desc1, int n1,
      int* out_pairs, int max_pairs,
      float min_dot = 0.78f, float max_ratio = 0.90f) {
    if (!desc0 || !desc1 || !out_pairs || n0 <= 0 || n1 <= 0 || max_pairs <= 0) return 0;
    const float ratio2 = max_ratio * max_ratio;
    std::vector<int> best01((size_t)n0, -1);
    std::vector<float> best01_d((size_t)n0, -2.0f);
    std::vector<int> best10((size_t)n1, -1);
    std::vector<float> best10_d1((size_t)n1, -2.0f);
    std::vector<float> best10_d2((size_t)n1, -2.0f);

    for (int i = 0; i < n0; ++i) {
      const float* a = desc0 + (size_t)i * D;
      int b1 = -1;
      float d1 = -2.0f, d2 = -2.0f;

      auto updatePair = [&](int j, float dot) {
        if (dot > d1) {
          d2 = d1;
          d1 = dot;
          b1 = j;
        } else if (dot > d2) {
          d2 = dot;
        }
        if (dot > best10_d1[j]) {
          best10_d2[j] = best10_d1[j];
          best10_d1[j] = dot;
          best10[j] = i;
        } else if (dot > best10_d2[j]) {
          best10_d2[j] = dot;
        }
      };

      int j = 0;
      for (; j + 3 < n1; j += 4) {
        const float* b0_p = desc1 + (size_t)(j + 0) * D;
        const float* b1_p = desc1 + (size_t)(j + 1) * D;
        const float* b2_p = desc1 + (size_t)(j + 2) * D;
        const float* b3_p = desc1 + (size_t)(j + 3) * D;
#if defined(__aarch64__)
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        for (int c = 0; c < D; c += 4) {
          const float32x4_t va = vld1q_f32(a + c);
          acc0 = vfmaq_f32(acc0, va, vld1q_f32(b0_p + c));
          acc1 = vfmaq_f32(acc1, va, vld1q_f32(b1_p + c));
          acc2 = vfmaq_f32(acc2, va, vld1q_f32(b2_p + c));
          acc3 = vfmaq_f32(acc3, va, vld1q_f32(b3_p + c));
        }
        const float dots[4] = {
            vaddvq_f32(acc0), vaddvq_f32(acc1), vaddvq_f32(acc2), vaddvq_f32(acc3)};
#else
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int c = 0; c < D; ++c) {
          const float va = a[c];
          acc0 += va * b0_p[c];
          acc1 += va * b1_p[c];
          acc2 += va * b2_p[c];
          acc3 += va * b3_p[c];
        }
        const float dots[4] = {acc0, acc1, acc2, acc3};
#endif
        updatePair(j + 0, dots[0]);
        updatePair(j + 1, dots[1]);
        updatePair(j + 2, dots[2]);
        updatePair(j + 3, dots[3]);
      }
      for (; j < n1; ++j) {
        const float* bp = desc1 + (size_t)j * D;
        updatePair(j, dotDFast<D>(a, bp));
      }

      if (b1 >= 0 && std::isfinite(d1) && d1 >= min_dot) {
        const float dist1 = std::max(0.0f, 1.0f - d1);
        const float dist2 = std::max(1e-6f, 1.0f - d2);
        if (dist1 <= ratio2 * dist2) {
          best01[i] = b1;
          best01_d[i] = d1;
        }
      }
    }

    int cnt = 0;
    for (int i = 0; i < n0 && cnt < max_pairs; ++i) {
      const int j = best01[i];
      if (j < 0 || best10[j] != i) continue;
      // Symmetric reverse cosine-distance Lowe ratio test rejects repetitive features.
      const float rd1 = best10_d1[j];
      const float rd2 = best10_d2[j];
      if (!std::isfinite(rd1) || rd1 < min_dot) continue;
      const float rdist1 = std::max(0.0f, 1.0f - rd1);
      const float rdist2 = std::max(1e-6f, 1.0f - rd2);
      if (rdist1 > ratio2 * rdist2) continue;
      out_pairs[cnt * 2 + 0] = i;
      out_pairs[cnt * 2 + 1] = j;
      ++cnt;
    }
    return cnt;
  }

  static int matchMnn64(
      const float* desc0, int n0,
      const float* desc1, int n1,
      int* out_pairs, int max_pairs,
      float min_dot = 0.78f, float max_ratio = 0.90f) {
    return matchMnnD<64>(desc0, n0, desc1, n1, out_pairs, max_pairs, min_dot, max_ratio);
  }

  static int matchMnn128(
      const float* desc0, int n0,
      const float* desc1, int n1,
      int* out_pairs, int max_pairs,
      float min_dot = 0.72f, float max_ratio = 0.90f) {
    return matchMnnD<128>(desc0, n0, desc1, n1, out_pairs, max_pairs, min_dot, max_ratio);
  }

  /// Precomputed 37-pixel rotationally symmetric circular ZNCC template (dx^2 + dy^2 <= 10)
  /// with exact unit-sphere tangent-space Jacobians and inverted 2x2 Gauss-Newton Hessian.
  static constexpr int kPatchTplN = 37;
  struct PatchTemplate {
    double T0[kPatchTplN] = {};
    double gx[kPatchTplN] = {};
    double gy[kPatchTplN] = {};
    Eigen::Matrix2d H_inv = Eigen::Matrix2d::Identity();
    double lam_min = 0.0;
    double lam_max = 0.0;
    double std_dev = 0.0;
  };

  static const int8_t* patchTplDx() {
    static constexpr int8_t kDx[kPatchTplN] = {
        -1,  0,  1,
        -2, -1,  0,  1,  2,
        -3, -2, -1,  0,  1,  2,  3,
        -3, -2, -1,  0,  1,  2,  3,
        -3, -2, -1,  0,  1,  2,  3,
        -2, -1,  0,  1,  2,
        -1,  0,  1
    };
    return kDx;
  }

  static const int8_t* patchTplDy() {
    static constexpr int8_t kDy[kPatchTplN] = {
        -3, -3, -3,
        -2, -2, -2, -2, -2,
        -1, -1, -1, -1, -1, -1, -1,
         0,  0,  0,  0,  0,  0,  0,
         1,  1,  1,  1,  1,  1,  1,
         2,  2,  2,  2,  2,
         3,  3,  3
    };
    return kDy;
  }

  /// Bilinear sample on a 15x15 patch (center = (7, 7), valid domain [0, 14] x [0, 14]).
  static bool samplePatchBilinear(const uint8_t* patch225, double x, double y, double& out) {
    if (!patch225 || !std::isfinite(x) || !std::isfinite(y) ||
        x < 0.0 || y < 0.0 || x > double(kPatchSize - 1) || y > double(kPatchSize - 1)) {
      return false;
    }
    const int ix = std::min(static_cast<int>(std::floor(x)), kPatchSize - 2);
    const int iy = std::min(static_cast<int>(std::floor(y)), kPatchSize - 2);
    const double fx = x - double(ix);
    const double fy = y - double(iy);
    const uint8_t* r0 = patch225 + iy * kPatchSize + ix;
    const uint8_t* r1 = r0 + kPatchSize;
    const double v0 = (1.0 - fx) * double(r0[0]) + fx * double(r0[1]);
    const double v1 = (1.0 - fx) * double(r1[0]) + fx * double(r1[1]);
    out = (1.0 - fy) * v0 + fy * v1;
    return true;
  }

  /// Builds a contrast- and 2D-cornerness-gated circular ZNCC template from a reference 15x15 patch.
  /// Rejects flat/low-contrast patches (std < 6.0), pure linear ramps, and 1D edges (anisotropy > 25).
  static bool buildPatchTemplate(const uint8_t* patch225, PatchTemplate& out) {
    if (!patch225) return false;
    const int8_t* kDx = patchTplDx();
    const int8_t* kDy = patchTplDy();
    double T[kPatchTplN];
    double Tx[kPatchTplN];
    double Ty[kPatchTplN];
    double sum_T = 0.0;
    double sum_Tx = 0.0;
    double sum_Ty = 0.0;
    for (int k = 0; k < kPatchTplN; ++k) {
      const int cx = kPatchRadius + int(kDx[k]);
      const int cy = kPatchRadius + int(kDy[k]);
      const int idx = cy * kPatchSize + cx;
      const double v = double(patch225[idx]);
      const double vx = 0.5 * (double(patch225[idx + 1]) - double(patch225[idx - 1]));
      const double vy = 0.5 * (double(patch225[idx + kPatchSize]) - double(patch225[idx - kPatchSize]));
      T[k] = v;
      Tx[k] = vx;
      Ty[k] = vy;
      sum_T += v;
      sum_Tx += vx;
      sum_Ty += vy;
    }
    const double inv_n = 1.0 / double(kPatchTplN);
    const double mean_T = sum_T * inv_n;
    double norm2_T = 0.0;
    for (int k = 0; k < kPatchTplN; ++k) {
      const double d = T[k] - mean_T;
      norm2_T += d * d;
    }
    const double std_T = std::sqrt(norm2_T * inv_n);
    if (!std::isfinite(std_T) || std_T < 6.0) return false;
    const double inv_norm_T = 1.0 / std::sqrt(norm2_T);

    const double mean_Tx = sum_Tx * inv_n;
    const double mean_Ty = sum_Ty * inv_n;
    double dot_x = 0.0;
    double dot_y = 0.0;
    for (int k = 0; k < kPatchTplN; ++k) {
      out.T0[k] = (T[k] - mean_T) * inv_norm_T;
      out.gx[k] = (Tx[k] - mean_Tx) * inv_norm_T;
      out.gy[k] = (Ty[k] - mean_Ty) * inv_norm_T;
      dot_x += out.gx[k] * out.T0[k];
      dot_y += out.gy[k] * out.T0[k];
    }
    // Project derivatives onto the tangent space of the unit sphere (exact ZNCC Jacobian).
    double h00 = 0.0, h01 = 0.0, h11 = 0.0;
    for (int k = 0; k < kPatchTplN; ++k) {
      out.gx[k] -= dot_x * out.T0[k];
      out.gy[k] -= dot_y * out.T0[k];
      h00 += out.gx[k] * out.gx[k];
      h01 += out.gx[k] * out.gy[k];
      h11 += out.gy[k] * out.gy[k];
    }
    const double tr = h00 + h11;
    const double diff = h00 - h11;
    const double disc = std::hypot(diff, 2.0 * h01);
    const double lam_max = 0.5 * (tr + disc);
    const double lam_min = 0.5 * (tr - disc);
    if (!std::isfinite(lam_min) || !std::isfinite(lam_max) ||
        lam_min < 0.015 || lam_max > 25.0 * lam_min) {
      return false;
    }
    const double det = h00 * h11 - h01 * h01;
    if (!std::isfinite(det) || det <= 1e-12) return false;
    out.H_inv(0, 0) = h11 / det;
    out.H_inv(0, 1) = -h01 / det;
    out.H_inv(1, 0) = -h01 / det;
    out.H_inv(1, 1) = h00 / det;
    out.lam_min = lam_min;
    out.lam_max = lam_max;
    out.std_dev = std_T;
    return out.H_inv.allFinite();
  }

  /// Inverse-compositional ZNCC Gauss-Newton alignment of target 15x15 patch `tgt225` onto `tpl`
  /// under the geometrically predicted 2x2 affine warp `A` (`q_ref -> p_tgt = delta + A * q_ref`).
  /// Returns true iff final ZNCC >= 0.82 and `||out_delta|| <= 2.0` patch pixels.
  static bool alignPatchPairZncc(
      const PatchTemplate& tpl,
      const uint8_t* tgt225,
      const Eigen::Matrix2d& A,
      const Eigen::Vector2d& init_hint,
      bool use_hint,
      Eigen::Vector2d& out_delta,
      double& out_zncc,
      double& out_zncc0) {
    out_delta.setZero();
    out_zncc = -1.0;
    out_zncc0 = -1.0;
    if (!tgt225 || !A.allFinite()) return false;

    const int8_t* kDx = patchTplDx();
    const int8_t* kDy = patchTplDy();
    const double a00 = A(0, 0), a01 = A(0, 1);
    const double a10 = A(1, 0), a11 = A(1, 1);

    auto evalAt = [&](const Eigen::Vector2d& delta, double W0[kPatchTplN], double& zncc_out) -> bool {
      double W[kPatchTplN];
      double sum_W = 0.0;
      const double cx0 = double(kPatchRadius) + delta.x();
      const double cy0 = double(kPatchRadius) + delta.y();
      for (int k = 0; k < kPatchTplN; ++k) {
        const double qx = double(kDx[k]);
        const double qy = double(kDy[k]);
        double val = 0.0;
        if (!samplePatchBilinear(tgt225, cx0 + a00 * qx + a01 * qy, cy0 + a10 * qx + a11 * qy, val)) {
          return false;
        }
        W[k] = val;
        sum_W += val;
      }
      const double inv_n = 1.0 / double(kPatchTplN);
      const double mean_W = sum_W * inv_n;
      double norm2_W = 0.0;
      for (int k = 0; k < kPatchTplN; ++k) {
        const double d = W[k] - mean_W;
        norm2_W += d * d;
      }
      if (!std::isfinite(norm2_W) || norm2_W < double(kPatchTplN) * 16.0) {
        return false;  // target std < 4.0 (flat or saturated occlusion)
      }
      const double inv_norm_W = 1.0 / std::sqrt(norm2_W);
      double dot = 0.0;
      for (int k = 0; k < kPatchTplN; ++k) {
        W0[k] = (W[k] - mean_W) * inv_norm_W;
        dot += W0[k] * tpl.T0[k];
      }
      if (!std::isfinite(dot)) return false;
      zncc_out = dot;
      return true;
    };

    double cur_W0[kPatchTplN];
    double zncc0 = -1.0;
    if (!evalAt(Eigen::Vector2d::Zero(), cur_W0, zncc0)) return false;

    Eigen::Vector2d cur_delta = Eigen::Vector2d::Zero();
    double cur_zncc = zncc0;
    Eigen::Vector2d best_delta = Eigen::Vector2d::Zero();
    double best_zncc = zncc0;

    if (use_hint && init_hint.allFinite()) {
      const double hn = init_hint.norm();
      if (hn > 0.05 && hn <= 1.6) {
        double hint_W0[kPatchTplN];
        double z_hint = -1.0;
        if (evalAt(init_hint, hint_W0, z_hint) && z_hint > cur_zncc) {
          cur_delta = init_hint;
          cur_zncc = z_hint;
          std::memcpy(cur_W0, hint_W0, sizeof(cur_W0));
          best_delta = init_hint;
          best_zncc = z_hint;
        }
      }
    }

    double cand_W0[kPatchTplN];
    for (int iter = 0; iter < 8; ++iter) {
      double b0 = 0.0, b1 = 0.0;
      for (int k = 0; k < kPatchTplN; ++k) {
        const double r = cur_W0[k] - tpl.T0[k];
        b0 += tpl.gx[k] * r;
        b1 += tpl.gy[k] * r;
      }
      const Eigen::Vector2d dq = -tpl.H_inv * Eigen::Vector2d(b0, b1);
      Eigen::Vector2d ddelta = A * dq;
      if (!ddelta.allFinite()) break;
      const double step_norm = ddelta.norm();
      if (step_norm < 0.012) break;
      if (step_norm > 0.75) {
        ddelta *= (0.75 / step_norm);
      }

      bool improved = false;
      for (int ls = 0; ls < 2; ++ls) {
        const double alpha = (ls == 0) ? 1.0 : 0.5;
        const Eigen::Vector2d cand = cur_delta + alpha * ddelta;
        if (cand.norm() > 2.2) continue;
        double cand_z = -1.0;
        if (evalAt(cand, cand_W0, cand_z) && cand_z > cur_zncc) {
          cur_delta = cand;
          cur_zncc = cand_z;
          std::memcpy(cur_W0, cand_W0, sizeof(cur_W0));
          if (cand_z > best_zncc && cand.norm() <= 2.0) {
            best_zncc = cand_z;
            best_delta = cand;
          }
          improved = true;
          break;
        }
      }
      if (!improved) break;
    }

    out_delta = best_delta;
    out_zncc = best_zncc;
    out_zncc0 = zncc0;
    return best_zncc >= 0.82 && best_delta.norm() <= 2.0;
  }

  /// Bilinear sample on a general P x P patch (valid domain [0, P-1] x [0, P-1]).
  static bool samplePatchBilinearN(const uint8_t* patch, int P, double x, double y, double& out) {
    if (!patch || P < 9 || !std::isfinite(x) || !std::isfinite(y) ||
        x < 0.0 || y < 0.0 || x > double(P - 1) || y > double(P - 1)) {
      return false;
    }
    const int ix = std::min(static_cast<int>(std::floor(x)), P - 2);
    const int iy = std::min(static_cast<int>(std::floor(y)), P - 2);
    const double fx = x - double(ix);
    const double fy = y - double(iy);
    const uint8_t* r0 = patch + iy * P + ix;
    const uint8_t* r1 = r0 + P;
    const double v0 = (1.0 - fx) * double(r0[0]) + fx * double(r0[1]);
    const double v1 = (1.0 - fx) * double(r1[0]) + fx * double(r1[1]);
    out = (1.0 - fy) * v0 + fy * v1;
    return true;
  }

  /// Builds a contrast- and 2D-cornerness-gated circular ZNCC template centered at arbitrary
  /// sub-pixel `(cx, cy)` inside a P x P grayscale patch.
  static bool buildPatchTemplateAt(const uint8_t* patch, int P, double cx, double cy, PatchTemplate& out) {
    if (!patch || P < 11 || !std::isfinite(cx) || !std::isfinite(cy) ||
        cx < 4.0 || cx > double(P - 5) || cy < 4.0 || cy > double(P - 5)) {
      return false;
    }
    const int8_t* kDx = patchTplDx();
    const int8_t* kDy = patchTplDy();
    double T[kPatchTplN];
    double Tx[kPatchTplN];
    double Ty[kPatchTplN];
    double sum_T = 0.0;
    double sum_Tx = 0.0;
    double sum_Ty = 0.0;
    for (int k = 0; k < kPatchTplN; ++k) {
      const double px = cx + double(kDx[k]);
      const double py = cy + double(kDy[k]);
      double v = 0.0, vx_p = 0.0, vx_m = 0.0, vy_p = 0.0, vy_m = 0.0;
      if (!samplePatchBilinearN(patch, P, px, py, v) ||
          !samplePatchBilinearN(patch, P, px + 1.0, py, vx_p) ||
          !samplePatchBilinearN(patch, P, px - 1.0, py, vx_m) ||
          !samplePatchBilinearN(patch, P, px, py + 1.0, vy_p) ||
          !samplePatchBilinearN(patch, P, px, py - 1.0, vy_m)) {
        return false;
      }
      const double vx = 0.5 * (vx_p - vx_m);
      const double vy = 0.5 * (vy_p - vy_m);
      T[k] = v;
      Tx[k] = vx;
      Ty[k] = vy;
      sum_T += v;
      sum_Tx += vx;
      sum_Ty += vy;
    }
    const double inv_n = 1.0 / double(kPatchTplN);
    const double mean_T = sum_T * inv_n;
    double norm2_T = 0.0;
    for (int k = 0; k < kPatchTplN; ++k) {
      const double d = T[k] - mean_T;
      norm2_T += d * d;
    }
    const double std_T = std::sqrt(norm2_T * inv_n);
    if (!std::isfinite(std_T) || std_T < 6.0) return false;
    const double inv_norm_T = 1.0 / std::sqrt(norm2_T);

    const double mean_Tx = sum_Tx * inv_n;
    const double mean_Ty = sum_Ty * inv_n;
    double dot_x = 0.0;
    double dot_y = 0.0;
    for (int k = 0; k < kPatchTplN; ++k) {
      out.T0[k] = (T[k] - mean_T) * inv_norm_T;
      out.gx[k] = (Tx[k] - mean_Tx) * inv_norm_T;
      out.gy[k] = (Ty[k] - mean_Ty) * inv_norm_T;
      dot_x += out.gx[k] * out.T0[k];
      dot_y += out.gy[k] * out.T0[k];
    }
    double h00 = 0.0, h01 = 0.0, h11 = 0.0;
    for (int k = 0; k < kPatchTplN; ++k) {
      out.gx[k] -= dot_x * out.T0[k];
      out.gy[k] -= dot_y * out.T0[k];
      h00 += out.gx[k] * out.gx[k];
      h01 += out.gx[k] * out.gy[k];
      h11 += out.gy[k] * out.gy[k];
    }
    const double tr = h00 + h11;
    const double diff = h00 - h11;
    const double disc = std::hypot(diff, 2.0 * h01);
    const double lam_max = 0.5 * (tr + disc);
    const double lam_min = 0.5 * (tr - disc);
    if (!std::isfinite(lam_min) || !std::isfinite(lam_max) ||
        lam_min < 0.005 || lam_max > 25.0 * lam_min) {
      return false;
    }
    const double det = h00 * h11 - h01 * h01;
    if (!std::isfinite(det) || det <= 1e-12) return false;
    out.H_inv(0, 0) = h11 / det;
    out.H_inv(0, 1) = -h01 / det;
    out.H_inv(1, 0) = -h01 / det;
    out.H_inv(1, 1) = h00 / det;
    out.lam_min = lam_min;
    out.lam_max = lam_max;
    out.std_dev = std_T;
    return out.H_inv.allFinite();
  }

  /// Inverse-compositional ZNCC Gauss-Newton alignment on a general P x P patch starting at
  /// `init_center` under local 2x2 affine warp `A` (`q_ref -> p_tgt = center + A * q_ref`).
  static bool alignPatchPairZnccAt(
      const PatchTemplate& tpl,
      const uint8_t* tgt_patch,
      int P,
      const Eigen::Matrix2d& A,
      const Eigen::Vector2d& init_center,
      double max_shift_px,
      double min_zncc,
      Eigen::Vector2d& out_center,
      double& out_zncc,
      double& out_zncc0) {
    out_center = init_center;
    out_zncc = -1.0;
    out_zncc0 = -1.0;
    if (!tgt_patch || P < 11 || !A.allFinite() || !init_center.allFinite()) return false;

    const int8_t* kDx = patchTplDx();
    const int8_t* kDy = patchTplDy();
    const double a00 = A(0, 0), a01 = A(0, 1);
    const double a10 = A(1, 0), a11 = A(1, 1);

    auto evalAt = [&](const Eigen::Vector2d& delta, double W0[kPatchTplN], double& zncc_out) -> bool {
      double W[kPatchTplN];
      double sum_W = 0.0;
      const double cx0 = init_center.x() + delta.x();
      const double cy0 = init_center.y() + delta.y();
      for (int k = 0; k < kPatchTplN; ++k) {
        const double qx = double(kDx[k]);
        const double qy = double(kDy[k]);
        double val = 0.0;
        if (!samplePatchBilinearN(tgt_patch, P, cx0 + a00 * qx + a01 * qy, cy0 + a10 * qx + a11 * qy, val)) {
          return false;
        }
        W[k] = val;
        sum_W += val;
      }
      const double inv_n = 1.0 / double(kPatchTplN);
      const double mean_W = sum_W * inv_n;
      double norm2_W = 0.0;
      for (int k = 0; k < kPatchTplN; ++k) {
        const double d = W[k] - mean_W;
        norm2_W += d * d;
      }
      if (!std::isfinite(norm2_W) || norm2_W < double(kPatchTplN) * 16.0) return false;
      const double inv_norm_W = 1.0 / std::sqrt(norm2_W);
      double dot = 0.0;
      for (int k = 0; k < kPatchTplN; ++k) {
        W0[k] = (W[k] - mean_W) * inv_norm_W;
        dot += W0[k] * tpl.T0[k];
      }
      if (!std::isfinite(dot)) return false;
      zncc_out = dot;
      return true;
    };

    double cur_W0[kPatchTplN];
    double zncc0 = -1.0;
    bool have_cur = evalAt(Eigen::Vector2d::Zero(), cur_W0, zncc0);
    if (!have_cur && max_shift_px < 2.5) return false;

    Eigen::Vector2d cur_delta = Eigen::Vector2d::Zero();
    double cur_zncc = have_cur ? zncc0 : -2.0;
    Eigen::Vector2d best_delta = Eigen::Vector2d::Zero();
    double best_zncc = have_cur ? zncc0 : -2.0;
    const double hard_lim = max_shift_px + 0.25;

    // Coarse +-2 / +-3 / +-4 px seed when initial alignment is off-center or clips the patch edge
    // (e.g. 1920x1440 Wide patches where a 1.5-2.0 mm depth residual shifts 3-5.5 hi-res pixels).
    double cand_W0[kPatchTplN];
    if ((!have_cur || zncc0 < 0.88) && max_shift_px >= 2.5) {
      static constexpr double kCoarseOff[20][2] = {
          {-2.0, 0.0}, {2.0, 0.0}, {0.0, -2.0}, {0.0, 2.0},
          {-2.0, -2.0}, {2.0, -2.0}, {-2.0, 2.0}, {2.0, 2.0},
          {-3.0, 0.0}, {3.0, 0.0}, {0.0, -3.0}, {0.0, 3.0},
          {-3.0, -3.0}, {3.0, -3.0}, {-3.0, 3.0}, {3.0, 3.0},
          {-4.0, 0.0}, {4.0, 0.0}, {0.0, -4.0}, {0.0, 4.0}
      };
      const int n_probes = (max_shift_px >= 4.5) ? 20 : ((max_shift_px >= 4.0) ? 12 : 8);
      for (int c = 0; c < n_probes; ++c) {
        const Eigen::Vector2d probe(kCoarseOff[c][0], kCoarseOff[c][1]);
        if (probe.norm() > max_shift_px) continue;
        double pz = -1.0;
        if (evalAt(probe, cand_W0, pz) && (!have_cur || pz > cur_zncc)) {
          have_cur = true;
          cur_delta = probe;
          cur_zncc = pz;
          std::memcpy(cur_W0, cand_W0, sizeof(cur_W0));
          if (pz > best_zncc) {
            best_zncc = pz;
            best_delta = probe;
          }
        }
      }
    }
    if (!have_cur) return false;

    for (int iter = 0; iter < 8; ++iter) {
      double b0 = 0.0, b1 = 0.0;
      for (int k = 0; k < kPatchTplN; ++k) {
        const double r = cur_W0[k] - tpl.T0[k];
        b0 += tpl.gx[k] * r;
        b1 += tpl.gy[k] * r;
      }
      const Eigen::Vector2d dq = -tpl.H_inv * Eigen::Vector2d(b0, b1);
      Eigen::Vector2d ddelta = A * dq;
      if (!ddelta.allFinite()) break;
      const double step_norm = ddelta.norm();
      if (step_norm < 0.012) break;
      if (step_norm > 0.75) ddelta *= (0.75 / step_norm);

      bool improved = false;
      for (int ls = 0; ls < 2; ++ls) {
        const double alpha = (ls == 0) ? 1.0 : 0.5;
        const Eigen::Vector2d cand = cur_delta + alpha * ddelta;
        if (cand.norm() > hard_lim) continue;
        double cand_z = -1.0;
        if (evalAt(cand, cand_W0, cand_z) && cand_z > cur_zncc) {
          cur_delta = cand;
          cur_zncc = cand_z;
          std::memcpy(cur_W0, cand_W0, sizeof(cur_W0));
          if (cand_z > best_zncc && cand.norm() <= max_shift_px) {
            best_zncc = cand_z;
            best_delta = cand;
          }
          improved = true;
          break;
        }
      }
      if (!improved) break;
    }

    out_center = init_center + best_delta;
    out_zncc = best_zncc;
    out_zncc0 = zncc0;
    return best_zncc >= min_zncc && best_delta.norm() <= max_shift_px;
  }

  /// Bilinear sample on a full-resolution grayscale Y8 luma image (`w x h`, row-major).
  static inline bool sampleImageBilinear(
      const uint8_t* luma, int w, int h, double x, double y, double& out) {
    if (!luma || w < 2 || h < 2 || !std::isfinite(x) || !std::isfinite(y) ||
        x < 0.0 || y < 0.0 || x > double(w - 1) || y > double(h - 1)) {
      return false;
    }
    const int ix = std::min(static_cast<int>(std::floor(x)), w - 2);
    const int iy = std::min(static_cast<int>(std::floor(y)), h - 2);
    const double fx = x - double(ix);
    const double fy = y - double(iy);
    const uint8_t* r0 = luma + static_cast<size_t>(iy) * static_cast<size_t>(w) + ix;
    const uint8_t* r1 = r0 + w;
    const double v0 = (1.0 - fx) * double(r0[0]) + fx * double(r0[1]);
    const double v1 = (1.0 - fx) * double(r1[0]) + fx * double(r1[1]);
    out = (1.0 - fy) * v0 + fy * v1;
    return true;
  }

  /// Builds a contrast- and 2D-cornerness-gated 37-tap circular ZNCC template directly on a
  /// full-resolution grayscale image at sub-pixel `(u, v)` with template tap spacing `tpl_scale`.
  /// Gradients `gx, gy` are expressed per template-tap unit so cornerness gates are scale-invariant
  /// and Gauss-Newton steps map via `ddelta = (tpl_scale * A) * dq`.
  static bool buildPatchTemplateFromImage(
      const uint8_t* luma, int w, int h,
      float u, float v, float tpl_scale,
      PatchTemplate& out) {
    if (!luma || w < 16 || h < 16 ||
        !std::isfinite(u) || !std::isfinite(v) ||
        !std::isfinite(tpl_scale) || tpl_scale < 0.5f || tpl_scale > 4.0f) {
      return false;
    }
    const double s = double(tpl_scale);
    const double cx = double(u);
    const double cy = double(v);
    const double margin = 4.0 * s;
    if (cx < margin || cx > double(w - 1) - margin ||
        cy < margin || cy > double(h - 1) - margin) {
      return false;
    }

    const int8_t* kDx = patchTplDx();
    const int8_t* kDy = patchTplDy();
    double T[kPatchTplN];
    double Tx[kPatchTplN];
    double Ty[kPatchTplN];
    double sum_T = 0.0;
    double sum_Tx = 0.0;
    double sum_Ty = 0.0;
    for (int k = 0; k < kPatchTplN; ++k) {
      const double px = cx + s * double(kDx[k]);
      const double py = cy + s * double(kDy[k]);
      double val = 0.0, vx_p = 0.0, vx_m = 0.0, vy_p = 0.0, vy_m = 0.0;
      if (!sampleImageBilinear(luma, w, h, px, py, val) ||
          !sampleImageBilinear(luma, w, h, px + s, py, vx_p) ||
          !sampleImageBilinear(luma, w, h, px - s, py, vx_m) ||
          !sampleImageBilinear(luma, w, h, px, py + s, vy_p) ||
          !sampleImageBilinear(luma, w, h, px, py - s, vy_m)) {
        return false;
      }
      const double vx = 0.5 * (vx_p - vx_m);
      const double vy = 0.5 * (vy_p - vy_m);
      T[k] = val;
      Tx[k] = vx;
      Ty[k] = vy;
      sum_T += val;
      sum_Tx += vx;
      sum_Ty += vy;
    }
    const double inv_n = 1.0 / double(kPatchTplN);
    const double mean_T = sum_T * inv_n;
    double norm2_T = 0.0;
    for (int k = 0; k < kPatchTplN; ++k) {
      const double d = T[k] - mean_T;
      norm2_T += d * d;
    }
    const double std_T = std::sqrt(norm2_T * inv_n);
    if (!std::isfinite(std_T) || std_T < 6.0) return false;
    const double inv_norm_T = 1.0 / std::sqrt(norm2_T);

    const double mean_Tx = sum_Tx * inv_n;
    const double mean_Ty = sum_Ty * inv_n;
    double dot_x = 0.0;
    double dot_y = 0.0;
    for (int k = 0; k < kPatchTplN; ++k) {
      out.T0[k] = (T[k] - mean_T) * inv_norm_T;
      out.gx[k] = (Tx[k] - mean_Tx) * inv_norm_T;
      out.gy[k] = (Ty[k] - mean_Ty) * inv_norm_T;
      dot_x += out.gx[k] * out.T0[k];
      dot_y += out.gy[k] * out.T0[k];
    }
    double h00 = 0.0, h01 = 0.0, h11 = 0.0;
    for (int k = 0; k < kPatchTplN; ++k) {
      out.gx[k] -= dot_x * out.T0[k];
      out.gy[k] -= dot_y * out.T0[k];
      h00 += out.gx[k] * out.gx[k];
      h01 += out.gx[k] * out.gy[k];
      h11 += out.gy[k] * out.gy[k];
    }
    const double tr = h00 + h11;
    const double diff = h00 - h11;
    const double disc = std::hypot(diff, 2.0 * h01);
    const double lam_max = 0.5 * (tr + disc);
    const double lam_min = 0.5 * (tr - disc);
    if (!std::isfinite(lam_min) || !std::isfinite(lam_max) ||
        lam_min < 0.005 || lam_max > 25.0 * lam_min) {
      return false;
    }
    const double det = h00 * h11 - h01 * h01;
    if (!std::isfinite(det) || det <= 1e-12) return false;
    out.H_inv(0, 0) = h11 / det;
    out.H_inv(0, 1) = -h01 / det;
    out.H_inv(1, 0) = -h01 / det;
    out.H_inv(1, 1) = h00 / det;
    out.lam_min = lam_min;
    out.lam_max = lam_max;
    out.std_dev = std_T;
    return out.H_inv.allFinite();
  }

  /// Coarse-to-fine 37-tap circular affine ZNCC alignment directly on a full-resolution grayscale
  /// target image `(tgt_luma, w, h)` around initial `(tgt_u, tgt_v)` under exact local 2x2
  /// homography `A` (`q_ref_px -> p_tgt_px = tgt + delta + A * q_ref_px`).
  /// When `max_shift_px > 2.5f`, runs a 2D coarse grid search over `[-max_shift_px, +max_shift_px]`
  /// followed by 8-iter inverse-compositional Gauss-Newton from `(0, 0)` and top coarse seeds.
  static bool alignPatchPairZnccCoarseToFineOnImage(
      const PatchTemplate& tpl,
      const uint8_t* tgt_luma,
      int w,
      int h,
      float tgt_u,
      float tgt_v,
      const Eigen::Matrix2d& A,
      float max_shift_px,
      float min_zncc,
      float tpl_scale,
      Eigen::Vector2d& out_delta,
      double& out_zncc,
      double& out_zncc0) {
    out_delta.setZero();
    out_zncc = -1.0;
    out_zncc0 = -1.0;
    if (!tgt_luma || w < 16 || h < 16 || !A.allFinite() ||
        !std::isfinite(tgt_u) || !std::isfinite(tgt_v) ||
        !std::isfinite(max_shift_px) || max_shift_px <= 0.0f ||
        !std::isfinite(tpl_scale) || tpl_scale < 0.5f || tpl_scale > 4.0f) {
      return false;
    }

    const int8_t* kDx = patchTplDx();
    const int8_t* kDy = patchTplDy();
    const double s = double(tpl_scale);
    const double a00 = A(0, 0) * s, a01 = A(0, 1) * s;
    const double a10 = A(1, 0) * s, a11 = A(1, 1) * s;
    const double u0 = double(tgt_u);
    const double v0 = double(tgt_v);
    const double max_sh = double(max_shift_px);
    const double hard_lim = max_sh + 0.35;
    const double max_step = std::max(0.75, 0.75 * s);

    auto evalAt = [&](const Eigen::Vector2d& delta, double W0[kPatchTplN], double& zncc_out) -> bool {
      double W[kPatchTplN];
      double sum_W = 0.0;
      const double cx0 = u0 + delta.x();
      const double cy0 = v0 + delta.y();
      for (int k = 0; k < kPatchTplN; ++k) {
        const double qx = double(kDx[k]);
        const double qy = double(kDy[k]);
        double val = 0.0;
        if (!sampleImageBilinear(tgt_luma, w, h,
                                 cx0 + a00 * qx + a01 * qy,
                                 cy0 + a10 * qx + a11 * qy, val)) {
          return false;
        }
        W[k] = val;
        sum_W += val;
      }
      const double inv_n = 1.0 / double(kPatchTplN);
      const double mean_W = sum_W * inv_n;
      double norm2_W = 0.0;
      for (int k = 0; k < kPatchTplN; ++k) {
        const double d = W[k] - mean_W;
        norm2_W += d * d;
      }
      if (!std::isfinite(norm2_W) || norm2_W < double(kPatchTplN) * 16.0) {
        return false;  // flat or saturated target region (std < 4.0)
      }
      const double inv_norm_W = 1.0 / std::sqrt(norm2_W);
      double dot = 0.0;
      for (int k = 0; k < kPatchTplN; ++k) {
        W0[k] = (W[k] - mean_W) * inv_norm_W;
        dot += W0[k] * tpl.T0[k];
      }
      if (!std::isfinite(dot)) return false;
      zncc_out = dot;
      return true;
    };

    double zero_W0[kPatchTplN];
    double zncc0 = -1.0;
    const bool have_zero = evalAt(Eigen::Vector2d::Zero(), zero_W0, zncc0);

    bool have_best = false;
    Eigen::Vector2d best_delta = Eigen::Vector2d::Zero();
    double best_zncc = -2.0;

    auto runGnFrom = [&](const Eigen::Vector2d& init_d, const double init_W0[kPatchTplN], double init_z) {
      Eigen::Vector2d cur_d = init_d;
      double cur_z = init_z;
      double cur_W0[kPatchTplN];
      std::memcpy(cur_W0, init_W0, sizeof(cur_W0));
      if (cur_d.norm() <= max_sh && (!have_best || cur_z > best_zncc)) {
        have_best = true;
        best_delta = cur_d;
        best_zncc = cur_z;
      }
      double cand_W0[kPatchTplN];
      for (int iter = 0; iter < 8; ++iter) {
        double b0 = 0.0, b1 = 0.0;
        for (int k = 0; k < kPatchTplN; ++k) {
          const double r = cur_W0[k] - tpl.T0[k];
          b0 += tpl.gx[k] * r;
          b1 += tpl.gy[k] * r;
        }
        const Eigen::Vector2d dq = -tpl.H_inv * Eigen::Vector2d(b0, b1);
        Eigen::Vector2d ddelta(a00 * dq.x() + a01 * dq.y(),
                               a10 * dq.x() + a11 * dq.y());
        if (!ddelta.allFinite()) break;
        const double step_norm = ddelta.norm();
        if (step_norm < 0.012) break;
        if (step_norm > max_step) {
          ddelta *= (max_step / step_norm);
        }
        bool improved = false;
        for (int ls = 0; ls < 2; ++ls) {
          const double alpha = (ls == 0) ? 1.0 : 0.5;
          const Eigen::Vector2d cand = cur_d + alpha * ddelta;
          if (cand.norm() > hard_lim) continue;
          double cand_z = -1.0;
          if (evalAt(cand, cand_W0, cand_z) && cand_z > cur_z) {
            cur_d = cand;
            cur_z = cand_z;
            std::memcpy(cur_W0, cand_W0, sizeof(cur_W0));
            if (cand.norm() <= max_sh && (!have_best || cand_z > best_zncc)) {
              have_best = true;
              best_delta = cand;
              best_zncc = cand_z;
            }
            improved = true;
            break;
          }
        }
        if (!improved) break;
      }
    };

    if (have_zero) {
      runGnFrom(Eigen::Vector2d::Zero(), zero_W0, zncc0);
    }

    // Coarse 2D grid search over [-max_shift_px, +max_shift_px] when large drift pull-in is requested
    // and (0, 0) did not already converge cleanly to a sharp global peak.
    if (max_sh > 2.5 && (!have_best || best_zncc < 0.94)) {
      const double coarse_step = std::clamp(1.25 * s, 1.25, 2.0);
      const int ng = std::max(1, static_cast<int>(std::ceil(max_sh / coarse_step)));
      const double probe_lim = max_sh + 0.5 * coarse_step;
      const double sep_min = 1.5 * coarse_step;

      struct CoarseSeed {
        Eigen::Vector2d d = Eigen::Vector2d::Zero();
        double z = -2.0;
        double W0[kPatchTplN] = {};
        bool valid = false;
      };
      CoarseSeed top[3];
      double probe_W0[kPatchTplN];
      for (int gy = -ng; gy <= ng; ++gy) {
        for (int gx = -ng; gx <= ng; ++gx) {
          if (gx == 0 && gy == 0) continue;
          const Eigen::Vector2d probe(double(gx) * coarse_step, double(gy) * coarse_step);
          if (probe.norm() > probe_lim) continue;
          double pz = -1.0;
          if (!evalAt(probe, probe_W0, pz)) continue;
          int near_slot = -1;
          for (int si = 0; si < 3; ++si) {
            if (top[si].valid && (top[si].d - probe).norm() < sep_min) {
              near_slot = si;
              break;
            }
          }
          if (near_slot >= 0) {
            if (pz > top[near_slot].z) {
              top[near_slot].d = probe;
              top[near_slot].z = pz;
              std::memcpy(top[near_slot].W0, probe_W0, sizeof(probe_W0));
              for (int k = near_slot; k > 0 && (!top[k - 1].valid || top[k].z > top[k - 1].z); --k) {
                std::swap(top[k], top[k - 1]);
              }
            }
          } else {
            for (int si = 0; si < 3; ++si) {
              if (!top[si].valid || pz > top[si].z) {
                for (int k = 2; k > si; --k) top[k] = top[k - 1];
                top[si].valid = true;
                top[si].d = probe;
                top[si].z = pz;
                std::memcpy(top[si].W0, probe_W0, sizeof(probe_W0));
                break;
              }
            }
          }
        }
      }
      for (int si = 0; si < 3; ++si) {
        if (!top[si].valid) continue;
        if (si > 0 && top[si].z < top[0].z - 0.25) continue;
        runGnFrom(top[si].d, top[si].W0, top[si].z);
      }
    }

    if (!have_best) return false;
    out_delta = best_delta;
    out_zncc = best_zncc;
    out_zncc0 = zncc0;
    return best_zncc >= double(min_zncc) && best_delta.norm() <= max_sh;
  }

  /// Exact analytical residual & Jacobians of a Wide (cam1) reprojection observation coupled to
  /// cam0's left-perturbed pose `(R_cw0, t_cw0)` via per-KF async rig transform `(R_10, t_10)`:
  ///   x_c0 = R_cw0 * X + t_cw0,  x_c1 = R_10 * x_c0 + t_10.
  /// Exposed publicly so host unit tests can finite-difference verify the exact BA Jacobian path.
  /// Anisotropic RaCo-whitened residual & left-perturbed SE(3) Jacobian for Wide (cam1) tracks
  /// (generalizes `evalWideResidualAndJacobian` with upper-triangular Cholesky whitening `W00,W01,W11`).
  static bool evalWideResidualAndJacobianAniso(
      const Eigen::Matrix3d& R_cw0,
      const Eigen::Vector3d& t_cw0,
      const Eigen::Matrix3d& R_10,
      const Eigen::Vector3d& t_10,
      const Eigen::Vector3d& X_w,
      double fx1, double fy1,
      double un1_x, double un1_y,
      double W00, double W01, double W11,
      Eigen::Vector2d& out_r,
      Eigen::Matrix<double, 2, 6>& out_Jc,
      Eigen::Matrix<double, 2, 3>& out_Jp) {
    const Eigen::Vector3d xc0 = R_cw0 * X_w + t_cw0;
    const Eigen::Vector3d xc1 = R_10 * xc0 + t_10;
    if (!xc1.allFinite() || xc1.z() <= 1e-3) return false;
    const double iz = 1.0 / xc1.z();
    const double xn = xc1.x() * iz;
    const double yn = xc1.y() * iz;
    const double du = fx1 * (xn - un1_x);
    const double dv = fy1 * (yn - un1_y);
    out_r(0) = W00 * du + W01 * dv;
    out_r(1) = W11 * dv;

    Eigen::Matrix<double, 2, 3> J_proj;
    J_proj(0, 0) = fx1 * iz;
    J_proj(0, 1) = 0.0;
    J_proj(0, 2) = -fx1 * xn * iz;
    J_proj(1, 0) = 0.0;
    J_proj(1, 1) = fy1 * iz;
    J_proj(1, 2) = -fy1 * yn * iz;

    Eigen::Matrix2d W;
    W << W00, W01, 0.0, W11;
    const Eigen::Matrix<double, 2, 3> J_xc1 = W * J_proj;
    const Eigen::Matrix<double, 2, 3> J_xc0 = J_xc1 * R_10;
    out_Jp = J_xc0 * R_cw0;
    out_Jc.leftCols<3>() = -J_xc0 * skew(xc0);
    out_Jc.rightCols<3>() = J_xc0;
    return true;
  }

  static bool evalWideResidualAndJacobian(
      const Eigen::Matrix3d& R_cw0,
      const Eigen::Vector3d& t_cw0,
      const Eigen::Matrix3d& R_10,
      const Eigen::Vector3d& t_10,
      const Eigen::Vector3d& X_w,
      double fx1, double fy1,
      double un1_x, double un1_y,
      double weight,
      Eigen::Vector2d& out_r,
      Eigen::Matrix<double, 2, 6>& out_Jc,
      Eigen::Matrix<double, 2, 3>& out_Jp) {
    const Eigen::Vector3d xc0 = R_cw0 * X_w + t_cw0;
    const Eigen::Vector3d xc1 = R_10 * xc0 + t_10;
    if (!xc1.allFinite() || xc1.z() <= 1e-3) return false;
    const double iz = 1.0 / xc1.z();
    const double xn = xc1.x() * iz;
    const double yn = xc1.y() * iz;
    out_r(0) = weight * fx1 * (xn - un1_x);
    out_r(1) = weight * fy1 * (yn - un1_y);

    Eigen::Matrix<double, 2, 3> J_xc1;
    J_xc1(0, 0) = weight * fx1 * iz;
    J_xc1(0, 1) = 0.0;
    J_xc1(0, 2) = -weight * fx1 * xn * iz;
    J_xc1(1, 0) = 0.0;
    J_xc1(1, 1) = weight * fy1 * iz;
    J_xc1(1, 2) = -weight * fy1 * yn * iz;

    const Eigen::Matrix<double, 2, 3> J_xc0 = J_xc1 * R_10;
    out_Jp = J_xc0 * R_cw0;
    out_Jc.leftCols<3>() = -J_xc0 * skew(xc0);
    out_Jc.rightCols<3>() = J_xc0;
    return true;
  }

  /// Exact analytical residual & 2x6 left-perturbed SE(3) Jacobian for the reverse Wide (cam1)
  /// relative-pose loop factor: transforms `p3_cur` (in cur cam0) via inverse `(R_co, t_co)` into
  /// old cam0 (`p0 = R_co^T * (p3_cur - t_co)`) and then via old's async rig `(R_10_old, t_10_old)`
  /// into old cam1 (`p1 = R_10_old * p0 + t_10_old`).
  static bool evalWideRelPoseRev(
      const Eigen::Matrix3d& R_co,
      const Eigen::Vector3d& t_co,
      const Eigen::Matrix3d& R_10_old,
      const Eigen::Vector3d& t_10_old,
      const Eigen::Vector3d& p3_cur,
      double fx1, double fy1,
      double un1_old_x, double un1_old_y,
      double weight,
      Eigen::Vector2d& out_r,
      Eigen::Matrix<double, 2, 6>& out_Jc) {
    const Eigen::Matrix3d R_oc = R_co.transpose();
    const Eigen::Vector3d p0 = R_oc * (p3_cur - t_co);
    const Eigen::Vector3d p1 = R_10_old * p0 + t_10_old;
    if (!p1.allFinite() || p1.z() <= 1e-3) return false;
    const double iz = 1.0 / p1.z();
    const double xn = p1.x() * iz;
    const double yn = p1.y() * iz;
    out_r(0) = weight * fx1 * (xn - un1_old_x);
    out_r(1) = weight * fy1 * (yn - un1_old_y);

    Eigen::Matrix<double, 2, 3> J_p1;
    J_p1(0, 0) = weight * fx1 * iz;
    J_p1(0, 1) = 0.0;
    J_p1(0, 2) = -weight * fx1 * xn * iz;
    J_p1(1, 0) = 0.0;
    J_p1(1, 1) = weight * fy1 * iz;
    J_p1(1, 2) = -weight * fy1 * yn * iz;

    const Eigen::Matrix<double, 2, 3> J_p0R = J_p1 * R_10_old * R_oc;
    out_Jc.leftCols<3>() = J_p0R * skew(p3_cur);
    out_Jc.rightCols<3>() = -J_p0R;
    return true;
  }

  /// Main entry point: runs full offline Global RaCo-C + LighterGlue 6-DoF BA on `snap`.
  static Result solve(const Snapshot& snap, const MatchFn& match_fn) {
    return solve(snap, match_fn, Options{});
  }

  static Result solve(const Snapshot& snap, const MatchFn& match_fn, const Options& opt) {
    const auto t_start = std::chrono::steady_clock::now();
    Result res;
    res.kfs_total = (int)snap.kfs.size();

    auto finalizeReport = [&]() {
      res.total_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_start).count();
      const bool has_any_match_fn = bool(opt.match_with_scores_fn) || bool(match_fn);
      const char* match_backend = res.used_offline_fp16
          ? (res.used_gpu_mnn ? "fp16AlikedGpuMnn+lg+" : "fp16AlikedCpuMnn+lg+")
          : (opt.use_hybrid_cpu_gpu_matcher
                 ? (res.used_gpu_mnn ? "gpuMnn" : "cpuMnn")
                 : (has_any_match_fn ? "lg" : "cpuMnn"));
      char jbuf[4096];
      std::snprintf(
          jbuf, sizeof(jbuf),
          "{\"accepted\":%s,\"reason\":\"%s\",\"offline_fp16\":%s,\"offline_backend\":\"%s\","
          "\"reextract_ms\":%.1f,\"offline_kfs\":%d,\"offline_avg_kp\":%d,\"lg_upgraded\":%d,"
          "\"kfs_total\":%d,\"kfs_used\":%d,"
          "\"fixed_anchors\":%d,\"prescan_anchors\":%d,\"pairs_tried\":%d,\"seq_pairs\":%d,\"loop_pairs\":%d,"
          "\"match_backend\":\"%s\",\"mnn_ms\":%.1f,\"lg_calls\":%d,\"lg_ms\":%.1f,"
          "\"tracks\":%d,\"points\":%d,\"laser_terms\":%d,"
          "\"laser_frames_loaded\":%d,\"laser_obs_tagged\":%d,\"laser_gate_n\":%d,"
          "\"laser_gate_med\":%.4f,\"laser_gate_iqr\":%.4f,\"laser_gate_skipped\":%s,"
          "\"patch_tracks\":%d,\"patch_obs\":%d,\"uw_obs_completed\":%d,\"patch_ms\":%.1f,"
          "\"wide_tracks\":%d,\"wide_obs\":%d,\"wide_points_exported\":%d,\"wide_coupled_tracks\":%d,"
          "\"wide_p4pf_focal_scale\":%.5f,\"wide_ms\":%.1f,\"wide_rms_hi_px\":%.3f,"
          "\"imu_viba_used\":%s,\"imu_bg_mrad\":[%.3f,%.3f,%.3f],\"imu_ba_mps2\":[%.4f,%.4f,%.4f],"
          "\"imu_gyro_pairs\":%d,\"imu_grav_kfs\":%d,"
          "\"used_gpu_zncc\":%s,"
          "\"init_rms_px\":%.3f,\"final_rms_px\":%.3f,"
          "\"scale_ratio\":%.4f,\"max_shift_mm\":%.2f,\"max_rot_deg\":%.3f,"
          "\"max_grav_delta_deg\":%.3f,\"match_ms\":%.1f,\"ba_ms\":%.1f,\"total_ms\":%.1f}",
          res.accepted ? "true" : "false",
          res.reject_reason.c_str(),
          res.used_offline_fp16 ? "true" : "false",
          res.offline_backend.c_str(),
          res.reextract_ms, res.offline_kfs_reextracted, res.offline_avg_kp, res.lg_upgraded_pairs,
          res.kfs_total, res.kfs_used, res.fixed_anchors, res.prescan_anchors,
          res.pairs_tried, res.seq_pairs_verified, res.loop_pairs_verified,
          match_backend, res.mnn_ms, res.lg_fallback_calls, res.lg_ms,
          res.tracks_built, res.points_final, res.laser_depth_terms,
          res.laser_frames_loaded, res.laser_obs_tagged, res.laser_gate_n,
          res.laser_gate_med, res.laser_gate_iqr, res.laser_gate_skipped ? "true" : "false",
          res.patch_tracks_refined, res.patch_obs_refined, res.uw_obs_completed, res.patch_ms,
          res.wide_tracks_added, res.wide_obs_added, res.wide_points_exported, res.wide_coupled_tracks,
          res.wide_p4pf_focal_scale, res.wide_patch_ms, res.wide_final_rms_px,
          res.imu_viba_used ? "true" : "false",
          res.imu_bg_mrad[0], res.imu_bg_mrad[1], res.imu_bg_mrad[2],
          res.imu_ba_mps2[0], res.imu_ba_mps2[1], res.imu_ba_mps2[2],
          res.imu_gyro_pairs, res.imu_grav_kfs,
          res.used_gpu_zncc ? "true" : "false",
          res.init_rms_px, res.final_rms_px,
          res.scale_ratio, res.max_shift_mm, res.max_rot_deg, res.max_grav_delta_deg,
          res.match_ms, res.ba_ms, res.total_ms);
      res.json_report = jbuf;
      if (res.accepted) {
        const bool is_fp32 = res.offline_backend.find("FP32") != std::string::npos;
        const char* title = res.used_offline_fp16
            ? (is_fp32 ? "FP32 RaCo+ALIKED+LG+ 6-DoF BA" : "FP16 RaCo+ALIKED+LG+ 6-DoF BA")
            : "RaCo 6-DoF Global BA";
        char sbuf[256];
        if (res.laser_depth_terms > 0) {
          std::snprintf(
              sbuf, sizeof(sbuf),
              "%s: %d KFs · %d loops · %d pts (%d laser) (%.2f→%.2f px · max %.1f mm / %.2f°)",
              title, res.kfs_used, res.loop_pairs_verified, res.points_final, res.laser_depth_terms,
              res.init_rms_px, res.final_rms_px, res.max_shift_mm, res.max_rot_deg);
        } else {
          std::snprintf(
              sbuf, sizeof(sbuf),
              "%s: %d KFs · %d loops · %d pts (%.2f→%.2f px · max %.1f mm / %.2f°)",
              title, res.kfs_used, res.loop_pairs_verified, res.points_final,
              res.init_rms_px, res.final_rms_px, res.max_shift_mm, res.max_rot_deg);
        }
        res.summary = sbuf;
      }
    };

    if ((int)snap.kfs.size() < 6) {
      res.reject_reason = "too_few_keyframes";
      finalizeReport();
      return res;
    }

    const int num_threads = resolveNumThreads(opt);

    // 1. Select well-spaced keyframes covering the full capture (up to opt.max_kfs).
    const std::vector<int> sel = selectKeyframes(snap.kfs, opt.max_kfs);
    const int M = (int)sel.size();
    if (M < 6) {
      res.reject_reason = "too_few_selected_kfs";
      finalizeReport();
      return res;
    }
    res.kfs_used = M;
    res.selected_indices = sel;

    std::vector<const Keyframe*> kfs((size_t)M);
    int fixed_cnt = 0;
    int prescan_cnt = 0;
    for (int i = 0; i < M; ++i) {
      kfs[i] = &snap.kfs[sel[i]];
      if (kfs[i]->is_fixed_anchor) ++fixed_cnt;
      if (kfs[i]->is_prescan_anchor) ++prescan_cnt;
    }
    res.fixed_anchors = fixed_cnt;
    res.prescan_anchors = prescan_cnt;

    // 1b. Optional Offline Unquantized FP16 Re-Extraction (high-res RaCo 1024-2048 kp + 128-D ALIKED).
    // Runs on cloned working copies so the input Snapshot & live VIO loop map are NEVER mutated.
    std::vector<Keyframe> offline_work_kfs;
    int active_desc_dim = kDescDim;
    if (opt.offline_extract_fn) {
      const auto t_re0 = std::chrono::steady_clock::now();
      offline_work_kfs.resize((size_t)M);
      int ok_cnt = 0;
      int kp_sum = 0;
      int detected_dim = 0;
      for (int i = 0; i < M; ++i) {
        if (opt.offline_extract_fn(*kfs[i], snap.cam, offline_work_kfs[i]) &&
            offline_work_kfs[i].n_kp >= 14 &&
            (offline_work_kfs[i].desc_dim == 64 || offline_work_kfs[i].desc_dim == 128) &&
            (int)offline_work_kfs[i].desc.size() >= offline_work_kfs[i].n_kp * offline_work_kfs[i].desc_dim) {
          if (detected_dim == 0) detected_dim = offline_work_kfs[i].desc_dim;
          if (offline_work_kfs[i].desc_dim == detected_dim) {
            ++ok_cnt;
            kp_sum += offline_work_kfs[i].n_kp;
          } else {
            offline_work_kfs[i].n_kp = 0;
            offline_work_kfs[i].desc.clear();
          }
        } else {
          // Keep metadata/poses/luma, mark 0 kp so descriptor dimensions stay 100% consistent.
          offline_work_kfs[i] = *kfs[i];
          offline_work_kfs[i].n_kp = 0;
          offline_work_kfs[i].kp.clear();
          offline_work_kfs[i].un.clear();
          offline_work_kfs[i].cov.clear();
          offline_work_kfs[i].desc.clear();
          offline_work_kfs[i].in_roi.clear();
          offline_work_kfs[i].has_3d.clear();
          offline_work_kfs[i].p3d_cam.clear();
          offline_work_kfs[i].laser_z_m.clear();
          offline_work_kfs[i].patches.clear();
          offline_work_kfs[i].patch_valid.clear();
          offline_work_kfs[i].wide_patch_idx.clear();
        }
      }
      res.reextract_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_re0).count();
      if (ok_cnt >= std::max(6, (M * 4) / 5) && (detected_dim == 64 || detected_dim == 128)) {
        active_desc_dim = detected_dim;
        for (int i = 0; i < M; ++i) {
          offline_work_kfs[i].desc_dim = active_desc_dim;
          kfs[i] = &offline_work_kfs[i];
        }
        res.used_offline_fp16 = true;
        res.offline_kfs_reextracted = ok_cnt;
        res.offline_avg_kp = (ok_cnt > 0) ? (kp_sum / ok_cnt) : 0;
        res.offline_backend = opt.offline_backend_label;
      } else {
        offline_work_kfs.clear();
      }
    } else if (M > 0 && kfs[0]->desc_dim == 128) {
      active_desc_dim = 128;
    }

    // 2. Discover sequential + covisible loop candidate pairs.
    const std::vector<CandPair> cand_pairs = discoverPairs(kfs, opt.max_pairs);
    res.pairs_tried = (int)cand_pairs.size();
    if (cand_pairs.empty()) {
      res.reject_reason = "no_candidate_pairs";
      finalizeReport();
      return res;
    }

    // 3. Hybrid GPU FP16 / Parallel CPU NEON MNN64 + Parallel PoseLib 5-pt LO-RANSAC +
    //    Selective HTP LighterGlue Fallback (or legacy match_fn path when hybrid disabled).
    const auto t_m0 = std::chrono::steady_clock::now();
    std::vector<VerifiedPair> verified;
    verified.reserve(cand_pairs.size());

    auto verifyOnePair = [&](const CandPair& cp,
                             const std::vector<std::pair<int, int>>& raw_m,
                             std::vector<std::pair<int, int>>& out_inl,
                             const std::vector<float>* raw_scores = nullptr,
                             std::vector<float>* out_inl_scores = nullptr) -> bool {
      const Keyframe& A = *kfs[cp.a];
      const Keyframe& B = *kfs[cp.b];
      const int min_req = cp.is_loop ? opt.min_loop_inliers : opt.min_seq_inliers;
      if ((int)raw_m.size() < min_req) return false;

      Eigen::Matrix3d R_ba_est = Eigen::Matrix3d::Identity();
      if (!verifyPairGeometry(A, B, snap.cam, raw_m, opt.ransac_epi_px, min_req, out_inl, R_ba_est,
                              opt.use_upright_relpose, opt.use_planar_homography_fallback,
                              raw_scores, out_inl_scores)) {
        return false;
      }
      // Gravity consistency gate on non-sequential loop pairs: IMU gravity in A & B must agree
      // under the recovered relative rotation R_ba_est (rejects repetitive-texture false loops!).
      if (cp.is_loop) {
        const Eigen::Vector3d g_a = A.R_WC_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
        const Eigen::Vector3d g_b = B.R_WC_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
        const double g_cos = std::clamp((R_ba_est * g_a).dot(g_b), -1.0, 1.0);
        const double g_err_deg = std::acos(g_cos) * (180.0 / M_PI);
        if (!std::isfinite(g_err_deg) || g_err_deg > 4.5) {
          out_inl.clear();
          if (out_inl_scores) out_inl_scores->clear();
          return false;
        }
      }
      return true;
    };

    const bool has_match_cb = bool(opt.match_with_scores_fn) || bool(match_fn);
    auto invokeMatchCb = [&](const Keyframe& A, const Keyframe& B,
                             int* pair_buf, float* score_buf, int max_p,
                             bool& out_has_scores) -> int {
      if (opt.match_with_scores_fn) {
        out_has_scores = true;
        return opt.match_with_scores_fn(A.kp.data(), A.desc.data(), A.n_kp,
                                        B.kp.data(), B.desc.data(), B.n_kp,
                                        pair_buf, score_buf, max_p);
      }
      out_has_scores = false;
      if (match_fn) {
        return match_fn(A.kp.data(), A.desc.data(), A.n_kp,
                        B.kp.data(), B.desc.data(), B.n_kp,
                        pair_buf, max_p);
      }
      return 0;
    };

    const int n_cand = (int)cand_pairs.size();
    std::vector<int> valid_cand_idx;
    valid_cand_idx.reserve((size_t)n_cand);
    for (int p = 0; p < n_cand; ++p) {
      const Keyframe& A = *kfs[cand_pairs[p].a];
      const Keyframe& B = *kfs[cand_pairs[p].b];
      if (A.n_kp < 14 || B.n_kp < 14) continue;
      if ((int)A.desc.size() < A.n_kp * active_desc_dim ||
          (int)B.desc.size() < B.n_kp * active_desc_dim) continue;
      valid_cand_idx.push_back(p);
    }

    const int max_pair_matches = (active_desc_dim == 128) ? 1200 : 800;
    const float mnn_min_dot = (active_desc_dim == 128) ? 0.72f : 0.78f;

    if (opt.use_hybrid_cpu_gpu_matcher) {
      std::vector<std::vector<std::pair<int, int>>> raw_mnn((size_t)n_cand);
      const auto t_mnn0 = std::chrono::steady_clock::now();

      // Stage A: Batched GPU Vulkan MNN64/MNN128 (Android) or Parallel CPU NEON MNN across all pairs.
      bool gpu_mnn_ok = false;
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)
      if (!valid_cand_idx.empty() && VkComputeHub::instance().isAvailable()) {
        std::vector<int> kf_desc_offsets((size_t)M, 0);
        std::vector<int> kf_desc_counts((size_t)M, 0);
        int total_descs = 0;
        for (int i = 0; i < M; ++i) {
          kf_desc_offsets[i] = total_descs;
          const int cnt = ((int)kfs[i]->desc.size() >= kfs[i]->n_kp * active_desc_dim) ? kfs[i]->n_kp : 0;
          kf_desc_counts[i] = cnt;
          total_descs += cnt;
        }
        std::vector<float> all_descs((size_t)total_descs * (size_t)active_desc_dim);
        for (int i = 0; i < M; ++i) {
          if (kf_desc_counts[i] > 0) {
            std::memcpy(all_descs.data() + (size_t)kf_desc_offsets[i] * (size_t)active_desc_dim,
                        kfs[i]->desc.data(),
                        (size_t)kf_desc_counts[i] * (size_t)active_desc_dim * sizeof(float));
          }
        }
        std::vector<std::pair<int, int>> pair_ids;
        pair_ids.reserve(valid_cand_idx.size());
        for (int p : valid_cand_idx) {
          pair_ids.emplace_back(cand_pairs[p].a, cand_pairs[p].b);
        }
        std::vector<std::vector<int>> gpu_matches;
        const bool gpu_call_ok = (active_desc_dim == 128)
            ? VkComputeHub::instance().matchMnn128Batch(
                  all_descs.data(), total_descs,
                  kf_desc_offsets.data(), kf_desc_counts.data(),
                  pair_ids, mnn_min_dot, 0.90f, max_pair_matches, gpu_matches)
            : VkComputeHub::instance().matchMnn64Batch(
                  all_descs.data(), total_descs,
                  kf_desc_offsets.data(), kf_desc_counts.data(),
                  pair_ids, mnn_min_dot, 0.90f, max_pair_matches, gpu_matches);
        if (gpu_call_ok && gpu_matches.size() == valid_cand_idx.size()) {
          for (size_t vi = 0; vi < valid_cand_idx.size(); ++vi) {
            const int p = valid_cand_idx[vi];
            const Keyframe& A = *kfs[cand_pairs[p].a];
            const Keyframe& B = *kfs[cand_pairs[p].b];
            const auto& gm = gpu_matches[vi];
            const size_t nm = gm.size() / 2;
            auto& dst = raw_mnn[p];
            dst.reserve(nm);
            for (size_t k = 0; k < nm; ++k) {
              const int ia = gm[k * 2 + 0];
              const int ib = gm[k * 2 + 1];
              if (ia >= 0 && ia < A.n_kp && ib >= 0 && ib < B.n_kp) {
                dst.emplace_back(ia, ib);
              }
            }
          }
          gpu_mnn_ok = true;
          res.used_gpu_mnn = true;
        }
      }
      if (!gpu_mnn_ok && !valid_cand_idx.empty()) {
        __android_log_print(
            ANDROID_LOG_ERROR, "GlobalRacoBa",
            "Vulkan GPU MNN%d FAILED for %zu pairs (%zu KFs) — CPU fallback disabled on Android!",
            active_desc_dim, valid_cand_idx.size(), kfs.size());
        res.accepted = false;
        res.reject_reason = "gpu_mnn_failed";
        finalizeReport();
        return res;
      }
#else
      if (!gpu_mnn_ok && !valid_cand_idx.empty()) {
        const int n_valid = (int)valid_cand_idx.size();
        const int n_w = (num_threads > 1 && n_valid >= 4) ? std::min(num_threads, n_valid) : 1;
        std::atomic<int> next_vi{0};
        auto worker = [&]() {
          std::vector<int> local_buf((size_t)max_pair_matches * 2);
          while (true) {
            const int vi = next_vi.fetch_add(1, std::memory_order_relaxed);
            if (vi >= n_valid) break;
            const int p = valid_cand_idx[(size_t)vi];
            const Keyframe& A = *kfs[cand_pairs[p].a];
            const Keyframe& B = *kfs[cand_pairs[p].b];
            const int nm = (active_desc_dim == 128)
                ? matchMnn128(A.desc.data(), A.n_kp, B.desc.data(), B.n_kp,
                              local_buf.data(), max_pair_matches, mnn_min_dot, 0.90f)
                : matchMnn64(A.desc.data(), A.n_kp, B.desc.data(), B.n_kp,
                             local_buf.data(), max_pair_matches, mnn_min_dot, 0.90f);
            auto& dst = raw_mnn[p];
            dst.reserve((size_t)std::max(0, nm));
            for (int k = 0; k < nm; ++k) {
              const int ia = local_buf[k * 2 + 0];
              const int ib = local_buf[k * 2 + 1];
              if (ia >= 0 && ia < A.n_kp && ib >= 0 && ib < B.n_kp) {
                dst.emplace_back(ia, ib);
              }
            }
          }
        };
        if (n_w == 1) {
          worker();
        } else {
          std::vector<std::thread> threads;
          threads.reserve((size_t)(n_w - 1));
          for (int t = 1; t < n_w; ++t) threads.emplace_back(worker);
          worker();
          for (auto& th : threads) th.join();
        }
      }
#endif
      res.mnn_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_mnn0).count();

      // Stage B: Parallel multi-threaded PoseLib LO-RANSAC across all pairs with >= min_req MNN matches.
      std::vector<uint8_t> stage_verified((size_t)n_cand, 0u);
      std::vector<std::vector<std::pair<int, int>>> stage_inliers((size_t)n_cand);
      std::vector<std::vector<float>> stage_inlier_scores((size_t)n_cand);
      {
        std::vector<int> ransac_idx;
        ransac_idx.reserve(valid_cand_idx.size());
        for (int p : valid_cand_idx) {
          const int min_raw = cand_pairs[p].is_loop ? std::max(16, opt.min_loop_inliers) : opt.min_seq_inliers;
          if ((int)raw_mnn[p].size() >= min_raw) {
            ransac_idx.push_back(p);
          }
        }
        const int n_r = (int)ransac_idx.size();
        const int n_w = (num_threads > 1 && n_r >= 4) ? std::min(num_threads, n_r) : 1;
        std::atomic<int> next_ri{0};
        auto worker = [&]() {
          while (true) {
            const int ri = next_ri.fetch_add(1, std::memory_order_relaxed);
            if (ri >= n_r) break;
            const int p = ransac_idx[(size_t)ri];
            std::vector<std::pair<int, int>> inl;
            if (verifyOnePair(cand_pairs[p], raw_mnn[p], inl)) {
              stage_verified[p] = 1u;
              stage_inliers[p] = std::move(inl);
            }
          }
        };
        if (n_w == 1) {
          worker();
        } else {
          std::vector<std::thread> threads;
          threads.reserve((size_t)(n_w - 1));
          for (int t = 1; t < n_w; ++t) threads.emplace_back(worker);
          worker();
          for (auto& th : threads) th.join();
        }
      }

      // Stage C: LightGlue+ / LighterGlue matching for failed pairs AND (when max_lg_upgrade_pairs > 0)
      // upgrading loop & sparse sequential pairs by merging LightGlue+ cross-attention matches with
      // non-conflicting high-index MNN128 matches and taking the richer PoseLib-verified inlier set.
      const int lg_total_budget = std::max(opt.max_lg_fallback_pairs, opt.max_lg_upgrade_pairs);
      if (has_match_cb && lg_total_budget > 0) {
        const auto t_lg0 = std::chrono::steady_clock::now();
        std::vector<int> fallback_idx;
        std::vector<int> upgrade_idx;
        fallback_idx.reserve(valid_cand_idx.size());
        upgrade_idx.reserve(valid_cand_idx.size());
        for (int p : valid_cand_idx) {
          if (!stage_verified[p]) {
            fallback_idx.push_back(p);
          } else if (opt.max_lg_upgrade_pairs > 0 &&
                     (int)stage_inliers[p].size() < opt.lg_upgrade_inlier_thresh) {
            upgrade_idx.push_back(p);
          }
        }
        std::sort(fallback_idx.begin(), fallback_idx.end(),
                  [&](int lhs, int rhs) {
                    const auto& a = cand_pairs[lhs];
                    const auto& b = cand_pairs[rhs];
                    if (a.is_loop != b.is_loop) return !a.is_loop;  // sequential links first
                    if (a.score != b.score) return a.score > b.score;
                    if (a.a != b.a) return a.a < b.a;
                    return a.b < b.b;
                  });
        if (!upgrade_idx.empty()) {
          std::sort(upgrade_idx.begin(), upgrade_idx.end(),
                    [&](int lhs, int rhs) {
                      const auto& a = cand_pairs[lhs];
                      const auto& b = cand_pairs[rhs];
                      // Prioritize loop closures & sparser pairs for LightGlue+ cross-attention lift!
                      if (a.is_loop != b.is_loop) return a.is_loop;
                      if (stage_inliers[lhs].size() != stage_inliers[rhs].size()) {
                        return stage_inliers[lhs].size() < stage_inliers[rhs].size();
                      }
                      if (a.score != b.score) return a.score > b.score;
                      return a.a < b.a;
                    });
          if ((int)upgrade_idx.size() > opt.max_lg_upgrade_pairs) {
            upgrade_idx.resize((size_t)opt.max_lg_upgrade_pairs);
          }
        }
        std::vector<int> lg_queue;
        lg_queue.reserve(fallback_idx.size() + upgrade_idx.size());
        for (int p : fallback_idx) lg_queue.push_back(p);
        for (int p : upgrade_idx) lg_queue.push_back(p);
        if ((int)lg_queue.size() > lg_total_budget) {
          lg_queue.resize((size_t)lg_total_budget);
        }

        std::vector<int> pair_buf((size_t)max_pair_matches * 2);
        std::vector<float> score_buf((size_t)max_pair_matches, 1.0f);
        std::vector<uint8_t> used_a, used_b;
        for (int p : lg_queue) {
          const auto& cp = cand_pairs[p];
          const Keyframe& A = *kfs[cp.a];
          const Keyframe& B = *kfs[cp.b];
          bool has_scores = false;
          const int nm = invokeMatchCb(A, B, pair_buf.data(), score_buf.data(), max_pair_matches, has_scores);
          ++res.lg_fallback_calls;
          const int min_req = cp.is_loop ? opt.min_loop_inliers : opt.min_seq_inliers;
          if (nm <= 0) continue;

          std::vector<std::pair<int, int>> raw_lg;
          std::vector<float> raw_lg_scores;
          raw_lg.reserve((size_t)nm + raw_mnn[p].size());
          if (has_scores) raw_lg_scores.reserve((size_t)nm + raw_mnn[p].size());
          used_a.assign((size_t)A.n_kp, 0u);
          used_b.assign((size_t)B.n_kp, 0u);
          for (int k = 0; k < nm; ++k) {
            const int ia = pair_buf[k * 2 + 0];
            const int ib = pair_buf[k * 2 + 1];
            if (ia >= 0 && ia < A.n_kp && ib >= 0 && ib < B.n_kp && !used_a[ia] && !used_b[ib]) {
              used_a[ia] = 1u;
              used_b[ib] = 1u;
              raw_lg.emplace_back(ia, ib);
              if (has_scores) {
                const float sc = std::isfinite(score_buf[k]) ? std::clamp(score_buf[k], 0.0f, 1.5f) : 1.0f;
                raw_lg_scores.push_back(sc);
              }
            }
          }
          // Augment with non-conflicting MNN matches (e.g. high-index RaCo+ALIKED kp 1024..1535)
          if (res.used_offline_fp16 && !raw_mnn[p].empty()) {
            for (const auto& mp : raw_mnn[p]) {
              if (mp.first >= 0 && mp.first < A.n_kp && mp.second >= 0 && mp.second < B.n_kp &&
                  !used_a[mp.first] && !used_b[mp.second]) {
                used_a[mp.first] = 1u;
                used_b[mp.second] = 1u;
                raw_lg.emplace_back(mp.first, mp.second);
                if (has_scores) raw_lg_scores.push_back(0.75f);
              }
            }
          }
          if ((int)raw_lg.size() < min_req) continue;
          std::vector<std::pair<int, int>> inl;
          std::vector<float> inl_sc;
          if (verifyOnePair(cp, raw_lg, inl, has_scores ? &raw_lg_scores : nullptr,
                            has_scores ? &inl_sc : nullptr)) {
            if (!stage_verified[p] || inl.size() > stage_inliers[p].size()) {
              if (stage_verified[p]) ++res.lg_upgraded_pairs;
              stage_verified[p] = 1u;
              stage_inliers[p] = std::move(inl);
              stage_inlier_scores[p] = std::move(inl_sc);
            }
          }
        }
        res.lg_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_lg0).count();
      }

      for (int p = 0; p < n_cand; ++p) {
        if (!stage_verified[p]) continue;
        const auto& cp = cand_pairs[p];
        if (cp.is_loop) res.loop_pairs_verified++;
        else res.seq_pairs_verified++;
        verified.push_back({cp.a, cp.b, cp.is_loop,
                            std::move(stage_inliers[p]), std::move(stage_inlier_scores[p])});
      }
    } else {
      // Pure matcher path (used by PC-CUDA ALL-pairs LightGlue+ or legacy non-hybrid mode).
      std::vector<int> pair_buf((size_t)max_pair_matches * 2);
      std::vector<float> score_buf((size_t)max_pair_matches, 1.0f);
      for (int p : valid_cand_idx) {
        const auto& cp = cand_pairs[p];
        const Keyframe& A = *kfs[cp.a];
        const Keyframe& B = *kfs[cp.b];
        int nm = 0;
        bool has_scores = false;
        if (has_match_cb) {
          nm = invokeMatchCb(A, B, pair_buf.data(), score_buf.data(), max_pair_matches, has_scores);
          ++res.lg_fallback_calls;
        } else if (active_desc_dim == 128) {
          nm = matchMnn128(A.desc.data(), A.n_kp, B.desc.data(), B.n_kp, pair_buf.data(), max_pair_matches);
        } else {
          nm = matchMnn64(A.desc.data(), A.n_kp, B.desc.data(), B.n_kp, pair_buf.data(), max_pair_matches);
        }
        const int min_req = cp.is_loop ? opt.min_loop_inliers : opt.min_seq_inliers;
        if (nm < min_req) continue;
        std::vector<std::pair<int, int>> raw_m;
        std::vector<float> raw_sc;
        raw_m.reserve((size_t)nm);
        if (has_scores) raw_sc.reserve((size_t)nm);
        for (int k = 0; k < nm; ++k) {
          const int ia = pair_buf[k * 2 + 0];
          const int ib = pair_buf[k * 2 + 1];
          if (ia >= 0 && ia < A.n_kp && ib >= 0 && ib < B.n_kp) {
            raw_m.emplace_back(ia, ib);
            if (has_scores) {
              const float sc = std::isfinite(score_buf[k]) ? std::clamp(score_buf[k], 0.0f, 1.5f) : 1.0f;
              raw_sc.push_back(sc);
            }
          }
        }
        std::vector<std::pair<int, int>> inl;
        std::vector<float> inl_sc;
        if (!verifyOnePair(cp, raw_m, inl, has_scores ? &raw_sc : nullptr,
                           has_scores ? &inl_sc : nullptr)) continue;
        if (cp.is_loop) res.loop_pairs_verified++;
        else res.seq_pairs_verified++;
        verified.push_back({cp.a, cp.b, cp.is_loop, std::move(inl), std::move(inl_sc)});
      }
    }
    res.match_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_m0).count();

    if (res.seq_pairs_verified + res.loop_pairs_verified < std::max(3, M / 2)) {
      res.reject_reason = "insufficient_verified_pairs";
      finalizeReport();
      return res;
    }

    // 4. Build multi-view feature tracks via Union-Find (at most 1 observation per keyframe).
    const auto t_ba0 = std::chrono::steady_clock::now();
    std::vector<BaPoint> points = buildTracksAndTriangulate(kfs, snap.cam, verified, opt);
    res.tracks_built = (int)points.size();
    int valid_init = 0;
    for (const auto& p : points) if (p.valid) ++valid_init;
    if (valid_init < 40) {
      res.ba_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_ba0).count();
      res.reject_reason = "too_few_triangulated_points";
      finalizeReport();
      return res;
    }

    // 5. Run 2-pass 6-DoF Parallel Sparse Schur-Complement LM Bundle Adjustment.
    // Parameterization: world-to-camera (R_cw, t_cw) so X_c = R_cw * X_w + t_cw.
    std::vector<Eigen::Matrix3d> R_cw((size_t)M), R_cw_vio((size_t)M);
    std::vector<Eigen::Vector3d> t_cw((size_t)M), t_cw_vio((size_t)M);
    std::vector<uint8_t> is_fixed((size_t)M, 0);
    int eff_fixed_cnt = 0;
    for (int i = 0; i < M; ++i) {
      R_cw[i] = kfs[i]->R_WC_init.transpose();
      t_cw[i] = -R_cw[i] * kfs[i]->p_CinW_init;
      R_cw_vio[i] = kfs[i]->R_WC_vio.transpose();
      t_cw_vio[i] = -R_cw_vio[i] * kfs[i]->p_CinW_vio;
      const bool keep_fixed = kfs[i]->is_fixed_anchor &&
          !(opt.unfreeze_prescan_anchors && kfs[i]->is_prescan_anchor);
      is_fixed[i] = keep_fixed ? 1 : 0;
      if (keep_fixed) ++eff_fixed_cnt;
    }
    // When no external board anchors remain fixed (`eff_fixed_cnt == 0`), pick the gauge anchor
    // right after `prepareImuViBaPriors` below so we anchor an IMU-grounded scan KF rather than
    // a pre-scan KF 0 that has no IMU gravity prior.
    int n_var = 0;
    for (int i = 0; i < M; ++i) if (!is_fixed[i]) ++n_var;
    if (eff_fixed_cnt == 0 && M <= 1) {
      n_var = 0;
    }
    if (n_var == 0) {
      res.ba_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_ba0).count();
      res.reject_reason = "all_keyframes_fixed";
      finalizeReport();
      return res;
    }

    // Lightweight mutable working rays so photometric refinement & track completion never mutate `snap`.
    std::vector<std::vector<float>> work_un((size_t)M);
    std::vector<std::vector<uint8_t>> work_refined((size_t)M);
    for (int i = 0; i < M; ++i) {
      work_un[i] = kfs[i]->un;
      work_refined[i].assign((size_t)std::max(0, kfs[i]->n_kp), 0u);
    }

    const double init_path_len = computePathLength(R_cw, t_cw);
    res.init_rms_px = computeRawRmsPx(work_un, snap.cam, R_cw, t_cw, points, &kfs);

    // Phase 5A: Optional True Visual-Inertial Global BA priors (joint bg + ba bias estimation,
    // 480 Hz bias-corrected gyro pre-integration, and unbiased raw accel gravity directions).
    ImuViBaPriors imu_priors;
    if (opt.imu_data && opt.imu_data->has_extrinsics &&
        opt.imu_data->gyr.size() >= 200 && opt.imu_data->acc.size() >= 200) {
      imu_priors = prepareImuViBaPriors(kfs, R_cw_vio, *opt.imu_data);
      if (imu_priors.active) {
        res.imu_viba_used = true;
        for (int a = 0; a < 3; ++a) {
          res.imu_bg_mrad[a] = imu_priors.bg[a] * 1000.0;
          res.imu_ba_mps2[a] = imu_priors.ba[a];
        }
        res.imu_gyro_pairs = imu_priors.gyro_pairs;
        res.imu_grav_kfs = imu_priors.grav_kfs;
        GBALOG("True VI-BA active: bg=[%.2f,%.2f,%.2f] mrad/s, ba=[%.3f,%.3f,%.3f] m/s^2, gyro_edges=%d/%d, grav_kfs=%d/%d",
               res.imu_bg_mrad[0], res.imu_bg_mrad[1], res.imu_bg_mrad[2],
               res.imu_ba_mps2[0], res.imu_ba_mps2[1], res.imu_ba_mps2[2],
               res.imu_gyro_pairs, M - 1, res.imu_grav_kfs, M);
      }
    }
    const ImuViBaPriors* imu_priors_ptr = imu_priors.active ? &imu_priors : nullptr;
    if (eff_fixed_cnt == 0) {
      int best_anc = 0;
      if (imu_priors.active) {
        int first_imu = -1;
        int last_imu = -1;
        for (int i = 0; i < M; ++i) {
          if (imu_priors.has_grav_prior[(size_t)i]) {
            if (first_imu < 0) first_imu = i;
            last_imu = i;
          }
        }
        if (first_imu >= 0) {
          const int mid_imu = (first_imu + last_imu) / 2;
          double best_score = 1e9;
          for (int i = 0; i < M; ++i) {
            if (!imu_priors.has_grav_prior[(size_t)i]) continue;
            const Eigen::Vector3d g_cur = R_cw[i] * Eigen::Vector3d(0.0, 0.0, 1.0);
            const double g_ang = std::acos(std::clamp(g_cur.dot(imu_priors.grav_cam[(size_t)i]), -1.0, 1.0)) * (180.0 / M_PI);
            const double sc = g_ang + 0.002 * std::abs(i - mid_imu);
            if (sc < best_score) {
              best_score = sc;
              best_anc = i;
            }
          }
          // Align the single gauge KF's roll/pitch to unbiased 480 Hz accel gravity so a tilted
          // initial VIO pose never forces a global gravity twist across the whole reconstruction.
          const Eigen::Vector3d g_cur = R_cw[best_anc] * Eigen::Vector3d(0.0, 0.0, 1.0);
          const Eigen::Vector3d g_imu = imu_priors.grav_cam[(size_t)best_anc];
          const Eigen::Vector3d axis = g_cur.cross(g_imu);
          const double sin_a = axis.norm();
          const double cos_a = std::clamp(g_cur.dot(g_imu), -1.0, 1.0);
          if (sin_a > 1e-8) {
            const Eigen::Matrix3d dR_g = expSO3((axis / sin_a) * std::atan2(sin_a, cos_a));
            R_cw[best_anc] = dR_g * R_cw[best_anc];
            t_cw[best_anc] = -R_cw[best_anc] * kfs[best_anc]->p_CinW_init;
          }
          GBALOG("Gauge anchor: IMU-grounded KF %d/%d (score=%.3f deg, aligned to 480 Hz gravity)",
                 best_anc, M, best_score);
        }
      }
      is_fixed[best_anc] = 1;
      n_var = 0;
      for (int i = 0; i < M; ++i) if (!is_fixed[i]) ++n_var;
    }

    // Optional True Stereo Dual-Camera Wide (cam1) RaCo + ALIKED + LightGlue+ tracks (PC-CUDA):
    // Runs in BOTH Pass 1 and Pass 2 alongside UW tracks via exact per-KF `(wide_R_10, wide_t_10)`
    // and focus-breathing `cam1_kf`, providing 30k-45k native Wide tracks instead of ~1.1k ZNCC!
    std::vector<WideBaPoint> wide_aliked_points;
    double wide_aliked_ms = 0.0;
    const bool use_wide_aliked =
        opt.use_wide_patch_ba && opt.offline_wide_extract_fn &&
        snap.has_cam1 && snap.cam1.fx > 10.0 && snap.cam1.fy > 10.0;
    if (use_wide_aliked) {
      const auto t_wa0 = std::chrono::steady_clock::now();
      int wk_ext = 0, wp_tr = 0, ws_v = 0, wl_v = 0;
      buildWideAlikedTracks(kfs, snap.cam1, R_cw, t_cw, opt, match_fn, num_threads,
                            wide_aliked_points, wk_ext, wp_tr, ws_v, wl_v);
      wide_aliked_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_wa0).count();
    }

    // Pass 1: pull loop-drifted segments together with generous Huber knee.
    // When full-scan laser depth tagging (`post_pass1_laser_depth_fn`) is active, run Pass 1
    // purely visually so uncleaned 4.5-px live nearest-neighbor laser depths never corrupt Pass 1.
    Options opt_p1 = opt;
    if (opt.use_laser_depth && opt.post_pass1_laser_depth_fn) {
      opt_p1.use_laser_depth = false;
    }
    runSchurLmPass(kfs, work_un, work_refined, snap.cam, R_cw_vio, t_cw_vio, is_fixed,
                   R_cw, t_cw, points, opt.pass1_iters, opt.pass1_huber_px, opt_p1,
                   wide_aliked_points.empty() ? nullptr : &wide_aliked_points,
                   (wide_aliked_points.empty() || !snap.has_cam1) ? nullptr : &snap.cam1,
                   nullptr, imu_priors_ptr, nullptr);

    // Re-triangulate & prune bad observations / behind-camera points.
    retriangulateAndPrune(work_un, snap.cam, R_cw, t_cw, points, 3.8, opt.min_tri_angle_deg, &kfs);
    if (!wide_aliked_points.empty() && snap.has_cam1) {
      const double wide_f_scale_p1 = std::clamp(snap.cam1.fx / std::max(100.0, snap.cam.fx), 1.0, 2.5);
      retriangulateAndPruneWide(kfs, snap.cam1, R_cw, t_cw, wide_aliked_points,
                                3.0 * wide_f_scale_p1, opt.min_tri_angle_deg);
    }

    // Snapshot Pass-1 state for strict Pass-2 rollback guard.
    const std::vector<Eigen::Matrix3d> R_cw_p1 = R_cw;
    const std::vector<Eigen::Vector3d> t_cw_p1 = t_cw;
    const std::vector<BaPoint> points_p1 = points;
    const std::vector<WideBaPoint> wide_points_p1 = wide_aliked_points;
    const std::vector<std::vector<float>> work_un_p1 = work_un;
    const std::vector<std::vector<uint8_t>> work_refined_p1 = work_refined;
    const double rms_p1 = computeRawRmsPx(work_un_p1, snap.cam, R_cw_p1, t_cw_p1, points_p1, &kfs);
    int valid_p1 = 0;
    for (const auto& p : points_p1) if (p.valid) ++valid_p1;

    int full_uw_kfs = 0;
    int full_wide_kfs = 0;
    for (int i = 0; i < M; ++i) {
      if (hasFullUwLuma(*kfs[i])) ++full_uw_kfs;
      if (hasFullWideLuma(*kfs[i])) ++full_wide_kfs;
    }

    // Multi-view UW photometric refinement + full-image coarse-to-fine ZNCC track completion
    // (or legacy 15x15 patch fallback when full-resolution uw_luma is absent).
    // Runs BEFORE full-scan laser depth tagging so ZNCC-refined sub-pixel rays AND newly
    // completed UW observations both receive exact metric laser depths!
    bool used_full_or_wide = false;
    if (opt.use_patch_refine) {
      const auto t_p0 = std::chrono::steady_clock::now();
      if (opt.enable_full_img_zncc_completion && full_uw_kfs >= 2) {
        bool uw_gpu = false;
        refineAndCompleteUwTracksFullImage(
            kfs, snap.cam, R_cw, t_cw, points,
            work_un, work_refined, num_threads,
            res.patch_tracks_refined, res.patch_obs_refined, res.uw_obs_completed, uw_gpu);
        if (uw_gpu) res.used_gpu_zncc = true;
        if (res.patch_obs_refined > 0 || res.uw_obs_completed > 0) used_full_or_wide = true;
      } else {
        refineTracksPhotometric(kfs, snap.cam, R_cw, t_cw, points,
                                work_un, work_refined,
                                res.patch_tracks_refined, res.patch_obs_refined);
        if (res.patch_obs_refined > 0) used_full_or_wide = true;
      }
      res.patch_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_p0).count();
    }

    res.laser_frames_loaded = opt.laser_frames_loaded;
    // Optional full-scan laser depth tagging onto ALL observations in `work_un` (both original
    // ZNCC-refined keypoints AND newly completed UW observations) using Pass-1's 6-DoF poses.
    // Initialize to all zeros so stale live 4.5-px edge-jumped / reflection depths NEVER leak!
    std::vector<std::vector<float>> work_laser_z;
    if (opt.use_laser_depth && opt.post_pass1_laser_depth_fn) {
      work_laser_z.resize((size_t)M);
      for (int i = 0; i < M; ++i) {
        const size_t n_obs_kf = std::max(work_un[i].size() / 2, static_cast<size_t>(std::max(0, kfs[i]->n_kp)));
        work_laser_z[i].assign(n_obs_kf, 0.0f);
      }
      opt.post_pass1_laser_depth_fn(kfs, snap.cam, work_un, R_cw_p1, t_cw_p1, work_laser_z);
      int tagged_cnt = 0;
      for (int i = 0; i < M; ++i) {
        for (float rz : work_laser_z[i]) {
          if (std::isfinite(rz) && rz >= 0.06f && rz <= 2.50f) ++tagged_cnt;
        }
      }
      res.laser_obs_tagged = tagged_cnt;
    }
    Options opt_p2 = opt;
    const std::vector<std::vector<float>>* laser_z_ptr =
        work_laser_z.empty() ? nullptr : &work_laser_z;

    // Always trust the user's calibrated laser plane & seeded laser points in Pass-2 BA
    // (mounts without a Z lock naturally shift baseline between calibrations, so never reject
    // valid calibrated laser depth based on visual-vs-laser scale ratio or IQR).
    // Still compute visual-vs-laser overlap ratio strictly as read-only diagnostic telemetry.
    if (opt_p2.use_laser_depth) {
      bool has_any_laser_z = false;
      for (int i = 0; i < M && !has_any_laser_z; ++i) {
        const std::vector<float>& lz_vec =
            (laser_z_ptr && i < (int)laser_z_ptr->size() && !(*laser_z_ptr)[i].empty())
                ? (*laser_z_ptr)[i]
                : kfs[i]->laser_z_m;
        for (float rz : lz_vec) {
          if (std::isfinite(rz) && rz >= 0.06f && rz <= 2.50f) {
            has_any_laser_z = true;
            break;
          }
        }
      }
      if (!has_any_laser_z) {
        opt_p2.use_laser_depth = false;
        laser_z_ptr = nullptr;
      } else {
        std::vector<Camera> cam0_kf_gate((size_t)M, snap.cam);
        for (int i = 0; i < M; ++i) {
          cam0_kf_gate[i] = snap.cam.withFocusCorrection(
              kfs[i]->cam0_fx_sc, kfs[i]->cam0_fy_sc, kfs[i]->cam0_dcx, kfs[i]->cam0_dcy);
        }
        std::vector<double> z_ratios_hq;
        std::vector<double> z_ratios_all;
        z_ratios_hq.reserve(points.size() * 2);
        z_ratios_all.reserve(points.size() * 2);
        for (const auto& pt : points) {
          if (!pt.valid || !pt.X.allFinite() || pt.obs.size() < 2) continue;
          const bool multi_view = (pt.obs.size() >= 3);
          for (const auto& ob : pt.obs) {
            if (ob.kf < 0 || ob.kf >= M || ob.kp < 0) continue;
            const std::vector<float>& lz_vec =
                (laser_z_ptr && ob.kf < (int)laser_z_ptr->size() && !(*laser_z_ptr)[ob.kf].empty())
                    ? (*laser_z_ptr)[ob.kf]
                    : kfs[ob.kf]->laser_z_m;
            if (ob.kp >= (int)lz_vec.size()) continue;
            const float raw_z = lz_vec[ob.kp];
            if (!std::isfinite(raw_z) || raw_z < 0.06f || raw_z > 2.50f) continue;
            const Eigen::Vector3d xc = R_cw_p1[ob.kf] * pt.X + t_cw_p1[ob.kf];
            if (!xc.allFinite() || xc.z() <= 0.05) continue;
            double reproj_px = 0.0;
            if (ob.kp * 2 + 1 < (int)work_un[ob.kf].size()) {
              const double ux = double(work_un[ob.kf][ob.kp * 2 + 0]);
              const double uy = double(work_un[ob.kf][ob.kp * 2 + 1]);
              reproj_px = std::hypot(
                  cam0_kf_gate[ob.kf].fx * (xc.x() / xc.z() - ux),
                  cam0_kf_gate[ob.kf].fy * (xc.y() / xc.z() - uy));
            }
            const double r = xc.z() / double(raw_z);
            if (r >= 0.50 && r <= 2.00) {
              if (reproj_px <= 3.5) {
                z_ratios_all.push_back(r);
              }
              if (multi_view && raw_z <= 1.20f && reproj_px <= 2.5) {
                z_ratios_hq.push_back(r);
              }
            }
          }
        }
        auto& z_ratios = (z_ratios_hq.size() >= 24) ? z_ratios_hq : z_ratios_all;
        if (!z_ratios.empty()) {
          std::sort(z_ratios.begin(), z_ratios.end());
          const size_t n = z_ratios.size();
          const double med = z_ratios[n / 2];
          const double p25 = z_ratios[n / 4];
          const double p75 = z_ratios[(3 * n) / 4];
          const double rel_iqr = (p75 - p25) / std::max(med, 1e-6);
          res.laser_gate_n = static_cast<int>(n);
          res.laser_gate_med = med;
          res.laser_gate_iqr = rel_iqr;
          GBALOG("Pass-2 calibrated laser depth active (trusted; diag n=%zu med=%.4f rel_iqr=%.4f hq=%zu)",
                 n, med, rel_iqr, z_ratios_hq.size());
        } else {
          GBALOG("Pass-2 calibrated laser depth active (trusted; diag overlap n=0)");
        }
        res.laser_gate_skipped = false;
      }
    }

    if (opt_p2.use_laser_depth && laser_z_ptr) {
      for (auto& pt : points) {
        if (!pt.valid) continue;
        pt.has_laser_depth = false;
        for (const auto& ob : pt.obs) {
          if (ob.kf >= 0 && ob.kf < M && ob.kp >= 0 &&
              ob.kp < (int)(*laser_z_ptr)[ob.kf].size()) {
            const float rz = (*laser_z_ptr)[ob.kf][ob.kp];
            if (std::isfinite(rz) && rz >= 0.06f && rz <= 2.50f) {
              pt.has_laser_depth = true;
              break;
            }
          }
        }
      }
    }

    // Multi-view Wide (cam1) tracks: use True Stereo Wide ALIKED+LG+ tracks when extracted above
    // (PC-CUDA), otherwise fall back to full-image/21x21 ZNCC photometric track transfer (Android).
    std::vector<WideBaPoint> wide_points;
    const int max_wide_pts = effectiveMaxWideBaPoints(opt);
    if (!wide_aliked_points.empty()) {
      wide_points = std::move(wide_aliked_points);
      double wide_extra_ms = 0.0;
      if (opt.use_patch_refine && opt.enable_full_img_zncc_completion &&
          snap.has_cam1 && snap.cam1.fx > 10.0 && snap.cam1.fy > 10.0 && full_wide_kfs >= 2) {
        const auto t_wp0 = std::chrono::steady_clock::now();
        bool wp_gpu = false;
        int wp_tr = 0, wp_obs = 0, wp_pruned = 0;
        polishWideAlikedTracksZncc(
            kfs, snap.cam1, R_cw, t_cw, wide_points, num_threads,
            wp_tr, wp_obs, wp_pruned, wp_gpu);
        if (wp_gpu) res.used_gpu_zncc = true;
        int n_coupled = 0;
        std::vector<uint8_t> uw_claimed;
        coupleWideTracksToUwPoints(
            kfs, work_un, snap.cam, snap.cam1, R_cw, t_cw, points, wide_points,
            uw_claimed, n_coupled);
        // Supplement with direct UW->Wide ZNCC stereo-coupled tracks on in_roi/laser UW landmarks
        // not already claimed by a Wide ALIKED track so Pass-2 Schur-LM gets rich stereo coupling!
        if (n_coupled < 2000 && max_wide_pts > 0) {
          std::vector<WideBaPoint> extra_wide;
          bool ew_gpu = false;
          const int extra_cap = std::min(max_wide_pts, 2500);
          buildWidePhotometricTracksFullImage(
              kfs, snap.cam, snap.cam1, R_cw, t_cw, points, extra_cap, num_threads,
              extra_wide, ew_gpu);
          if (ew_gpu) res.used_gpu_zncc = true;
          int extra_added = 0;
          for (auto& ewp : extra_wide) {
            if (!ewp.valid || ewp.obs.size() < 2) continue;
            if (ewp.parent_pt_idx >= 0 && ewp.parent_pt_idx < (int)uw_claimed.size() &&
                uw_claimed[(size_t)ewp.parent_pt_idx]) {
              continue;
            }
            for (auto& wob : ewp.obs) wob.zncc_refined = true;
            if (ewp.parent_pt_idx >= 0 && ewp.parent_pt_idx < (int)uw_claimed.size()) {
              uw_claimed[(size_t)ewp.parent_pt_idx] = 1u;
            }
            wide_points.push_back(std::move(ewp));
            ++extra_added;
          }
          if (extra_added > 0) {
            GBALOG("Wide stereo coupling supplement: +%d coupled UW->Wide ZNCC tracks (ALIKED coupled=%d)",
                   extra_added, n_coupled);
          }
        }
        wide_extra_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_wp0).count();
      }
      res.wide_patch_ms = wide_aliked_ms + wide_extra_ms;
      int w_valid = 0, wobs = 0;
      for (const auto& wp : wide_points) {
        if (!wp.valid) continue;
        ++w_valid;
        wobs += (int)wp.obs.size();
      }
      res.wide_tracks_added = w_valid;
      res.wide_obs_added = wobs;
      if (w_valid > 0) used_full_or_wide = true;
    } else if (opt.use_wide_patch_ba && max_wide_pts > 0 &&
               snap.has_cam1 && snap.cam1.fx > 10.0 && snap.cam1.fy > 10.0) {
      const auto t_w0 = std::chrono::steady_clock::now();
      if (opt.enable_full_img_zncc_completion && full_wide_kfs >= 2) {
        bool wide_gpu = false;
        buildWidePhotometricTracksFullImage(
            kfs, snap.cam, snap.cam1, R_cw, t_cw, points, max_wide_pts, num_threads,
            wide_points, wide_gpu);
        if (wide_gpu) res.used_gpu_zncc = true;
      } else {
        buildWidePhotometricTracks(kfs, snap.cam, snap.cam1, R_cw, t_cw, points, max_wide_pts, wide_points);
      }
      res.wide_patch_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_w0).count();
      res.wide_tracks_added = (int)wide_points.size();
      int wobs = 0;
      for (const auto& wp : wide_points) wobs += (int)wp.obs.size();
      res.wide_obs_added = wobs;
      if (!wide_points.empty()) used_full_or_wide = true;
    }

    // Pass 2: tight sub-pixel 6-DoF polish (joint coupled UW + Wide + calibrated laser depth + VI-BA).
    res.laser_depth_terms = runSchurLmPass(
        kfs, work_un, work_refined, snap.cam, R_cw_vio, t_cw_vio, is_fixed,
        R_cw, t_cw, points, opt.pass2_iters, opt.pass2_huber_px, opt_p2,
        wide_points.empty() ? nullptr : &wide_points,
        snap.has_cam1 ? &snap.cam1 : nullptr,
        laser_z_ptr,
        imu_priors_ptr,
        &res.wide_coupled_tracks);

    // Re-triangulate surviving UW & Wide tracks before final metrics & export.
    retriangulateAndPrune(work_un, snap.cam, R_cw, t_cw, points, 3.0, opt.min_tri_angle_deg, &kfs);
    if (!wide_points.empty() && snap.has_cam1) {
      const double wide_f_scale = std::clamp(snap.cam1.fx / std::max(100.0, snap.cam.fx), 1.0, 2.5);
      retriangulateAndPruneWide(kfs, snap.cam1, R_cw, t_cw, wide_points, 2.0 * wide_f_scale, opt.min_tri_angle_deg);
      int wv2 = 0, wo2 = 0;
      for (const auto& wp : wide_points) {
        if (!wp.valid) continue;
        ++wv2;
        wo2 += (int)wp.obs.size();
      }
      res.wide_tracks_added = wv2;
      res.wide_obs_added = wo2;
    }

    // Strict Pass-2 rollback guard: if Pass-2 degraded RMS vs Pass-1, broke pose finiteness,
    // or pushed scale/gravity outside acceptance bounds that Pass-1 satisfied, cleanly roll back
    // ZNCC/Wide/Laser terms to the verified Pass-1 state and polish cleanly.
    auto posesFinite = [](const std::vector<Eigen::Matrix3d>& Rv,
                          const std::vector<Eigen::Vector3d>& tv) -> bool {
      for (size_t i = 0; i < Rv.size(); ++i) {
        if (!Rv[i].allFinite() || !tv[i].allFinite()) return false;
      }
      return true;
    };
    const bool use_imu_grav_gate = (imu_priors.active && imu_priors.grav_kfs >= 6);
    auto gravStats = [&](const std::vector<Eigen::Matrix3d>& Rv, double& out_p95, double& out_max) {
      std::vector<double> gds;
      gds.reserve((size_t)M);
      double mg = 0.0;
      for (int i = 0; i < M; ++i) {
        if (use_imu_grav_gate && !imu_priors.has_grav_prior[(size_t)i]) continue;
        const Eigen::Vector3d gm = use_imu_grav_gate
            ? imu_priors.grav_cam[(size_t)i]
            : (R_cw_vio[i] * Eigen::Vector3d(0.0, 0.0, 1.0));
        const Eigen::Vector3d go = Rv[i] * Eigen::Vector3d(0.0, 0.0, 1.0);
        const double gd = std::acos(std::clamp(gm.dot(go), -1.0, 1.0)) * (180.0 / M_PI);
        gds.push_back(gd);
        if (gd > mg) mg = gd;
      }
      out_max = mg;
      if (gds.empty()) {
        out_p95 = 0.0;
      } else {
        std::sort(gds.begin(), gds.end());
        const size_t idx95 = std::min(gds.size() - 1, (size_t)std::floor(0.95 * (double)(gds.size() - 1)));
        out_p95 = gds[idx95];
      }
    };
    const double grav_p95_lim = use_imu_grav_gate
        ? opt.max_grav_delta_deg
        : std::max(8.0, opt.max_grav_delta_deg * 2.0);
    const double grav_max_lim = use_imu_grav_gate
        ? std::max(7.5, opt.max_grav_delta_deg * 1.85)
        : std::max(12.0, opt.max_grav_delta_deg * 3.0);
    const bool has_metric_scale_confirm =
        (res.wide_tracks_added >= 500 && snap.has_cam1) ||
        (res.laser_depth_terms >= 200 && res.laser_gate_n >= 24 &&
         std::fabs(res.laser_gate_med - 1.0) <= 0.08);
    const double eff_min_scale = has_metric_scale_confirm
        ? std::min(opt.min_scale_ratio, 0.84)
        : opt.min_scale_ratio;
    const double eff_max_scale = has_metric_scale_confirm
        ? std::max(opt.max_scale_ratio, 1.16)
        : opt.max_scale_ratio;
    const double scale_p1 = (init_path_len > 0.05) ? (computePathLength(R_cw_p1, t_cw_p1) / init_path_len) : 1.0;
    double grav_p1_p95 = 0.0, grav_p1 = 0.0;
    gravStats(R_cw_p1, grav_p1_p95, grav_p1);
    const double scale_p2 = (init_path_len > 0.05) ? (computePathLength(R_cw, t_cw) / init_path_len) : 1.0;
    double grav_p2_p95 = 0.0, grav_p2 = 0.0;
    gravStats(R_cw, grav_p2_p95, grav_p2);
    const bool p1_scale_ok = (scale_p1 >= eff_min_scale && scale_p1 <= eff_max_scale);
    const bool p2_scale_broke = p1_scale_ok && (scale_p2 < eff_min_scale || scale_p2 > eff_max_scale);
    const bool p1_grav_ok = (grav_p1_p95 <= grav_p95_lim && grav_p1 <= grav_max_lim);
    const bool p2_grav_broke = p1_grav_ok && (grav_p2_p95 > grav_p95_lim || grav_p2 > grav_max_lim);
    const bool used_pass2_laser = (res.laser_depth_terms > 0);
    const bool used_pass2_extras = used_full_or_wide || used_pass2_laser;

    int valid_final = 0;
    for (const auto& p : points) if (p.valid) ++valid_final;
    double rms_p2 = computeRawRmsPx(work_un, snap.cam, R_cw, t_cw, points, &kfs);
    const bool p2_bad =
        !posesFinite(R_cw, t_cw) ||
        valid_final < std::min(40, valid_p1) ||
        !std::isfinite(rms_p2) || rms_p2 <= 0.0 ||
        (used_pass2_extras && (p2_scale_broke || p2_grav_broke ||
         (std::isfinite(rms_p1) && rms_p1 > 0.0 &&
          rms_p2 > std::max(rms_p1 * 1.15, rms_p1 + 0.25) && rms_p2 > 0.40)));
    if (p2_bad && used_pass2_extras) {
      GBALOGW("Pass-2 ZNCC/Wide/Laser rollback triggered (rms %.3f->%.3f px, scale %.4f->%.4f, grav %.2f->%.2f deg, pts %d->%d, laser=%d); retrying clean Pass-2",
              rms_p1, rms_p2, scale_p1, scale_p2, grav_p1, grav_p2, valid_p1, valid_final, res.laser_depth_terms);
      R_cw = R_cw_p1;
      t_cw = t_cw_p1;
      points = points_p1;
      work_un = work_un_p1;
      work_refined = work_refined_p1;
      wide_points = wide_points_p1;
      res.patch_tracks_refined = 0;
      res.patch_obs_refined = 0;
      res.uw_obs_completed = 0;
      res.wide_tracks_added = 0;
      res.wide_obs_added = 0;
      res.wide_coupled_tracks = 0;
      for (const auto& wp : wide_points) {
        if (!wp.valid) continue;
        ++res.wide_tracks_added;
        res.wide_obs_added += (int)wp.obs.size();
      }
      laser_z_ptr = nullptr;
      Options opt_rollback = opt;
      opt_rollback.use_laser_depth = false;
      res.laser_depth_terms = runSchurLmPass(
          kfs, work_un, work_refined, snap.cam, R_cw_vio, t_cw_vio, is_fixed,
          R_cw, t_cw, points, opt.pass2_iters, opt.pass2_huber_px, opt_rollback,
          wide_points.empty() ? nullptr : &wide_points,
          (wide_points.empty() || !snap.has_cam1) ? nullptr : &snap.cam1,
          nullptr, imu_priors_ptr, nullptr);
      retriangulateAndPrune(work_un, snap.cam, R_cw, t_cw, points, 3.0, opt.min_tri_angle_deg, &kfs);
      valid_final = 0;
      for (const auto& p : points) if (p.valid) ++valid_final;
      rms_p2 = computeRawRmsPx(work_un, snap.cam, R_cw, t_cw, points, &kfs);
      const double scale_rb = (init_path_len > 0.05) ? (computePathLength(R_cw, t_cw) / init_path_len) : 1.0;
      double grav_rb_p95 = 0.0, grav_rb = 0.0;
      gravStats(R_cw, grav_rb_p95, grav_rb);
      const bool rb_scale_broke = p1_scale_ok && (scale_rb < eff_min_scale || scale_rb > eff_max_scale);
      const bool rb_grav_broke = p1_grav_ok && (grav_rb_p95 > grav_p95_lim || grav_rb > grav_max_lim);
      if (!posesFinite(R_cw, t_cw) || !std::isfinite(rms_p2) ||
          rb_scale_broke || rb_grav_broke ||
          (std::isfinite(rms_p1) && rms_p1 > 0.0 && rms_p2 > rms_p1 * 1.15 && rms_p2 > 0.40)) {
        R_cw = R_cw_p1;
        t_cw = t_cw_p1;
        points = points_p1;
        wide_points = wide_points_p1;
        work_un = work_un_p1;
        work_refined = work_refined_p1;
        valid_final = valid_p1;
        rms_p2 = rms_p1;
      }
    }

    res.points_final = valid_final;
    res.final_rms_px = rms_p2;
    if (!wide_points.empty() && snap.has_cam1) {
      res.wide_final_rms_px = computeWideRawRmsHiPx(kfs, snap.cam1, R_cw, t_cw, wide_points);
      res.wide_p4pf_focal_scale = estimateWideP4pfFocalScale(kfs, snap.cam1, R_cw, t_cw, wide_points);
    }
    res.ba_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_ba0).count();

    // 6. Strict physical & geometric acceptance gate (rollback on any anomaly).
    const double final_path_len = computePathLength(R_cw, t_cw);
    res.scale_ratio = (init_path_len > 0.05) ? (final_path_len / init_path_len) : 1.0;

    res.opt_R_WC.resize((size_t)M);
    res.opt_p_CinW.resize((size_t)M);
    bool all_finite = true;
    double max_grav_deg = 0.0;
    double p95_grav_deg = 0.0;
    std::vector<double> final_gds;
    final_gds.reserve((size_t)M);
    double max_shift_m = 0.0;
    double max_rot_deg = 0.0;

    for (int i = 0; i < M; ++i) {
      // Re-orthonormalize R_cw via SVD to guarantee exact SO(3).
      Eigen::JacobiSVD<Eigen::Matrix3d> svd(R_cw[i], Eigen::ComputeFullU | Eigen::ComputeFullV);
      Eigen::Matrix3d R_orth = svd.matrixU() * svd.matrixV().transpose();
      if (R_orth.determinant() < 0.0) {
        Eigen::Matrix3d U = svd.matrixU();
        U.col(2) *= -1.0;
        R_orth = U * svd.matrixV().transpose();
      }
      R_cw[i] = R_orth;
      res.opt_R_WC[i] = R_cw[i].transpose();
      res.opt_p_CinW[i] = -res.opt_R_WC[i] * t_cw[i];
      if (!res.opt_R_WC[i].allFinite() || !res.opt_p_CinW[i].allFinite()) {
        all_finite = false;
        break;
      }
      // Check gravity tilt deviation strictly against real 480 Hz IMU accel gravity when VI-BA
      // has >= 6 gravity KFs (never mix drifted live VIO gravity from non-IMU KFs into the
      // strict IMU gravity gate, otherwise fixing >4 deg of VIO tilt trips p95 on non-IMU KFs).
      if (!use_imu_grav_gate || imu_priors.has_grav_prior[(size_t)i]) {
        const Eigen::Vector3d g_meas = use_imu_grav_gate
            ? imu_priors.grav_cam[(size_t)i]
            : (R_cw_vio[i] * Eigen::Vector3d(0.0, 0.0, 1.0));
        const Eigen::Vector3d g_opt = R_cw[i] * Eigen::Vector3d(0.0, 0.0, 1.0);
        const double g_deg = std::acos(std::clamp(g_meas.dot(g_opt), -1.0, 1.0)) * (180.0 / M_PI);
        final_gds.push_back(g_deg);
        if (g_deg > max_grav_deg) max_grav_deg = g_deg;
      }

      // Measure shift relative to starting (PoseGraph4DoF) pose.
      const double dp = (res.opt_p_CinW[i] - kfs[i]->p_CinW_init).norm();
      const double dr_deg = logSO3(res.opt_R_WC[i] * kfs[i]->R_WC_init.transpose()).norm() * (180.0 / M_PI);
      if (dp > max_shift_m) max_shift_m = dp;
      if (dr_deg > max_rot_deg) max_rot_deg = dr_deg;
    }
    if (!final_gds.empty()) {
      std::sort(final_gds.begin(), final_gds.end());
      const size_t idx95 = std::min(final_gds.size() - 1, (size_t)std::floor(0.95 * (double)(final_gds.size() - 1)));
      p95_grav_deg = final_gds[idx95];
    }
    res.max_grav_delta_deg = max_grav_deg;
    res.max_shift_mm = max_shift_m * 1000.0;
    res.max_rot_deg = max_rot_deg;

    if (!all_finite) {
      res.reject_reason = "non_finite_pose";
    } else if (valid_final < 40) {
      res.reject_reason = "too_few_final_points";
    } else if (!std::isfinite(res.final_rms_px) || res.final_rms_px <= 0.0 || res.final_rms_px > opt.max_accept_rms_px) {
      res.reject_reason = "high_final_rms";
    } else if (std::isfinite(res.init_rms_px) && res.init_rms_px > 0.85 && res.final_rms_px > res.init_rms_px * 1.02) {
      res.reject_reason = "rms_did_not_improve";
    } else if (res.scale_ratio < eff_min_scale || res.scale_ratio > eff_max_scale) {
      res.reject_reason = "scale_ratio_out_of_bounds";
    } else if (p95_grav_deg > grav_p95_lim || max_grav_deg > grav_max_lim) {
      res.reject_reason = "gravity_tilt_exceeded";
    } else {
      res.accepted = true;
      res.reject_reason = "ok";
    }

    // 7. Export exact per-knot 6-DoF residual transforms mapping recorded poses -> BA poses,
    //    plus all globally bundle-adjusted 3D object landmarks (UW + optional converged Wide)
    //    for Pre-Scan BA Lock & PLY export.
    if (res.accepted) {
      res.deltas_6dof = buildResidualDeltas6DoF(kfs, res.opt_R_WC, res.opt_p_CinW, snap.live_drift_log);
      res.opt_points = exportOptimizedPoints(
          kfs, work_un, snap.cam, sel, R_cw, t_cw, res.opt_p_CinW, points,
          opt,
          (opt.include_wide_points_in_output && snap.has_cam1 && !wide_points.empty()) ? &wide_points : nullptr,
          snap.has_cam1 ? &snap.cam1 : nullptr,
          &res.wide_points_exported,
          laser_z_ptr);
      // Recompute max_shift_mm / max_rot_deg of the exported residual deltas for accurate UI summary.
      double exp_max_mm = 0.0;
      double exp_max_deg = 0.0;
      const size_t nk = res.deltas_6dof.size() / 8;
      for (size_t i = 0; i < nk; ++i) {
        const double qw = std::clamp(std::fabs(res.deltas_6dof[i * 8 + 1]), 0.0, 1.0);
        const double ang_deg = 2.0 * std::acos(qw) * (180.0 / M_PI);
        const double tx = res.deltas_6dof[i * 8 + 5];
        const double ty = res.deltas_6dof[i * 8 + 6];
        const double tz = res.deltas_6dof[i * 8 + 7];
        const double mm = std::sqrt(tx * tx + ty * ty + tz * tz) * 1000.0;
        if (mm > exp_max_mm) exp_max_mm = mm;
        if (ang_deg > exp_max_deg) exp_max_deg = ang_deg;
      }
      res.max_shift_mm = std::max(res.max_shift_mm, exp_max_mm);
      res.max_rot_deg = std::max(res.max_rot_deg, exp_max_deg);
    }

    finalizeReport();
    const char* match_tag = res.used_offline_fp16
        ? (res.used_gpu_mnn ? "gpuMnn128+lg+" : "cpuMnn128+lg+")
        : (opt.use_hybrid_cpu_gpu_matcher
               ? (res.used_gpu_mnn ? "gpuMnn" : "cpuMnn")
               : (has_match_cb ? "lg" : "cpuMnn"));
    GBALOG("accepted=%d (%s) fp16=%d(%s,reext=%.0fms,avgKp=%d) kfs=%d/%d(anc=%d,pre=%d) pairs=%d(seq=%d,loop=%d) pts=%d(laser=%d) patch=%d/%d(+%dcomp,%.0fms) wide=%d/%d(exp=%d,%.2fhiPx,%.0fms) gpuZncc=%d rms=%.2f->%.2fpx scale=%.4f grav=%.2fdeg shift=%.1fmm/%.2fdeg t=%.0fms(m=%.0fms(%s=%.0f + lg=%d(+%dupg):%.0f),ba=%.0fms)",
           res.accepted ? 1 : 0, res.reject_reason.c_str(),
           res.used_offline_fp16 ? 1 : 0, res.offline_backend.c_str(), res.reextract_ms, res.offline_avg_kp,
           res.kfs_used, res.kfs_total, res.fixed_anchors, res.prescan_anchors,
           res.pairs_tried, res.seq_pairs_verified, res.loop_pairs_verified,
           res.points_final, res.laser_depth_terms,
           res.patch_tracks_refined, res.patch_obs_refined, res.uw_obs_completed, res.patch_ms,
           res.wide_tracks_added, res.wide_obs_added, res.wide_points_exported, res.wide_final_rms_px, res.wide_patch_ms,
           res.used_gpu_zncc ? 1 : 0,
           res.init_rms_px, res.final_rms_px, res.scale_ratio,
           res.max_grav_delta_deg, res.max_shift_mm, res.max_rot_deg,
           res.total_ms, res.match_ms, match_tag, res.mnn_ms, res.lg_fallback_calls, res.lg_upgraded_pairs, res.lg_ms, res.ba_ms);
    return res;
  }

private:
  static int resolveNumThreads(const Options& opt) {
    if (opt.ba_num_threads > 0) return std::clamp(opt.ba_num_threads, 1, 16);
    const unsigned int hw = std::thread::hardware_concurrency();
    const int n = hw > 0 ? static_cast<int>(hw) : 4;
    return std::clamp(n, 1, 5);
  }

  static int effectiveMaxBaPoints(const Options& opt) {
    if (opt.max_ba_points <= 0 || opt.max_points <= 0) return std::numeric_limits<int>::max();
    if (opt.max_ba_points != kMaxBaPoints) return std::max(1, opt.max_ba_points);
    if (opt.max_points != kMaxBaPoints) return std::max(1, opt.max_points);
    return kMaxBaPoints;
  }

  static int effectiveMaxWideBaPoints(const Options& opt) {
    if (opt.max_wide_ba_points <= 0) return std::numeric_limits<int>::max();
    return std::max(0, opt.max_wide_ba_points);
  }

  static bool hasFullUwLuma(const Keyframe& kf) {
    return kf.uw_luma && kf.uw_luma_w >= 32 && kf.uw_luma_h >= 32 &&
           std::isfinite(kf.uw_luma_scale) && kf.uw_luma_scale >= 0.5f &&
           kf.uw_luma->size() >= static_cast<size_t>(kf.uw_luma_w) * static_cast<size_t>(kf.uw_luma_h);
  }

  static bool hasFullWideLuma(const Keyframe& kf) {
    return kf.has_wide && kf.wide_luma && kf.wide_luma_w >= 32 && kf.wide_luma_h >= 32 &&
           std::isfinite(kf.wide_luma_scale) && kf.wide_luma_scale >= 1.0f &&
           kf.wide_luma->size() >= static_cast<size_t>(kf.wide_luma_w) * static_cast<size_t>(kf.wide_luma_h) &&
           kf.wide_R_10.allFinite() && kf.wide_t_10.allFinite();
  }

  struct CandPair {
    int a, b;
    bool is_loop;
    double score;
  };

  struct VerifiedPair {
    int a, b;
    bool is_loop;
    std::vector<std::pair<int, int>> inliers;
    std::vector<float> inlier_scores;
  };

  struct TrackObs {
    int kf;
    int kp;
    float match_score = 1.0f;
  };

  struct ImuViBaPriors {
    bool active = false;
    Eigen::Vector3d bg = Eigen::Vector3d::Zero();
    Eigen::Vector3d ba = Eigen::Vector3d::Zero();
    int gyro_pairs = 0;
    int grav_kfs = 0;
    std::vector<uint8_t> has_gyro_edge;
    std::vector<Eigen::Matrix3d> R_ji_imu;
    std::vector<uint8_t> has_grav_prior;
    std::vector<Eigen::Vector3d> grav_cam;
  };

  /// Phase 5A: Joint (bg, ba) bias estimation + 480 Hz gyro pre-integration + unbiased accel gravity priors.
  static ImuViBaPriors prepareImuViBaPriors(
      const std::vector<const Keyframe*>& kfs,
      const std::vector<Eigen::Matrix3d>& R_cw_vio,
      const ImuStreamData& imu) {
    ImuViBaPriors out;
    const int M = (int)kfs.size();
    if (M < 2 || !imu.has_extrinsics || imu.gyr.size() < 200 || imu.acc.size() < 200) return out;
    if (!imu.R_IC.allFinite()) return out;

    // Ensure exact SO(3) camera-to-IMU rotation R_IC (R_WC = R_WI * R_IC).
    Eigen::JacobiSVD<Eigen::Matrix3d> svd_ic(imu.R_IC, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d R_IC = svd_ic.matrixU() * svd_ic.matrixV().transpose();
    if (R_IC.determinant() < 0.0) {
      Eigen::Matrix3d U = svd_ic.matrixU();
      U.col(2) *= -1.0;
      R_IC = U * svd_ic.matrixV().transpose();
    }

    auto ensureSorted = [](const std::vector<ImuSample>& src, std::vector<ImuSample>& buf) -> const std::vector<ImuSample>& {
      bool sorted = true;
      for (size_t i = 1; i < src.size(); ++i) {
        if (src[i].ts < src[i - 1].ts) { sorted = false; break; }
      }
      if (sorted) return src;
      buf = src;
      std::sort(buf.begin(), buf.end(), [](const ImuSample& a, const ImuSample& b) { return a.ts < b.ts; });
      return buf;
    };
    std::vector<ImuSample> gyr_buf, acc_buf;
    const auto& gyr = ensureSorted(imu.gyr, gyr_buf);
    const auto& acc = ensureSorted(imu.acc, acc_buf);

    auto lowerBoundTs = [](const std::vector<ImuSample>& v, double ts) -> size_t {
      auto it = std::lower_bound(v.begin(), v.end(), ts,
                                 [](const ImuSample& s, double t) { return s.ts < t; });
      return static_cast<size_t>(it - v.begin());
    };

    // Midpoint gyro pre-integration on [ta, tb] with exact Forster Jacobian J_bg = d(log(dR))/d(bg).
    auto integrateGyro = [&](double ta, double tb, const Eigen::Vector3d& bg,
                             Eigen::Matrix3d& out_dR, Eigen::Matrix3d& out_J_bg) -> int {
      out_dR.setIdentity();
      out_J_bg.setZero();
      if (tb <= ta + 0.004 || tb - ta > 3.5) return 0;
      const size_t ia = lowerBoundTs(gyr, ta);
      const size_t ib = lowerBoundTs(gyr, tb);
      if (ib <= ia + 2 || ia >= gyr.size()) return 0;
      int steps = 0;
      // Optional left boundary partial step [ta, gyr[ia].ts]
      if (ia > 0 && gyr[ia].ts > ta && (gyr[ia].ts - gyr[ia - 1].ts) < 0.025) {
        const double dt = gyr[ia].ts - ta;
        if (dt > 1e-6 && dt < 0.025) {
          const double alpha = (ta - gyr[ia - 1].ts) / std::max(gyr[ia].ts - gyr[ia - 1].ts, 1e-9);
          const Eigen::Vector3d w_ta = (1.0 - alpha) * gyr[ia - 1].val + alpha * gyr[ia].val;
          const Eigen::Vector3d w = 0.5 * (w_ta + gyr[ia].val) - bg;
          const Eigen::Matrix3d dR_s = expSO3(w * dt);
          out_dR = out_dR * dR_s;
          out_J_bg = dR_s.transpose() * out_J_bg - Eigen::Matrix3d::Identity() * dt;
          ++steps;
        }
      }
      for (size_t s = ia; s + 1 < ib; ++s) {
        const double dt = gyr[s + 1].ts - gyr[s].ts;
        if (dt <= 0.0 || dt >= 0.025) continue;
        const Eigen::Vector3d w = 0.5 * (gyr[s].val + gyr[s + 1].val) - bg;
        const Eigen::Matrix3d dR_s = expSO3(w * dt);
        out_dR = out_dR * dR_s;
        out_J_bg = dR_s.transpose() * out_J_bg - Eigen::Matrix3d::Identity() * dt;
        ++steps;
      }
      // Optional right boundary partial step [gyr[ib-1].ts, tb]
      if (ib < gyr.size() && ib > ia && tb > gyr[ib - 1].ts && (gyr[ib].ts - gyr[ib - 1].ts) < 0.025) {
        const double dt = tb - gyr[ib - 1].ts;
        if (dt > 1e-6 && dt < 0.025) {
          const double alpha = (tb - gyr[ib - 1].ts) / std::max(gyr[ib].ts - gyr[ib - 1].ts, 1e-9);
          const Eigen::Vector3d w_tb = (1.0 - alpha) * gyr[ib - 1].val + alpha * gyr[ib].val;
          const Eigen::Vector3d w = 0.5 * (gyr[ib - 1].val + w_tb) - bg;
          const Eigen::Matrix3d dR_s = expSO3(w * dt);
          out_dR = out_dR * dR_s;
          out_J_bg = dR_s.transpose() * out_J_bg - Eigen::Matrix3d::Identity() * dt;
          ++steps;
        }
      }
      return steps;
    };

    // 1. Estimate constant gyroscope bias bg against consecutive VIO IMU rotations.
    struct GyroPairObs {
      int edge_idx;
      double ta, tb;
      Eigen::Matrix3d dR_vio_imu;
    };
    std::vector<GyroPairObs> g_pairs;
    g_pairs.reserve((size_t)M);
    std::vector<double> bx_s, by_s, bz_s;
    for (int i = 0; i + 1 < M; ++i) {
      const double ta = kfs[i]->ts;
      const double tb = kfs[i + 1]->ts;
      if (tb <= ta + 0.01 || tb - ta > 2.5) continue;
      // R_WI[i]^T * R_WI[i+1] = R_IC * (R_cw_vio[i] * R_cw_vio[i+1]^T) * R_IC^T
      const Eigen::Matrix3d dR_vio_imu = R_IC * (R_cw_vio[i] * R_cw_vio[i + 1].transpose()) * R_IC.transpose();
      Eigen::Matrix3d dR_raw, J_dummy;
      if (integrateGyro(ta, tb, Eigen::Vector3d::Zero(), dR_raw, J_dummy) < 4) continue;
      const Eigen::Vector3d dw = logSO3(dR_vio_imu.transpose() * dR_raw) / std::max(tb - ta, 0.05);
      if (dw.allFinite() && dw.norm() < 0.12) {
        bx_s.push_back(dw.x());
        by_s.push_back(dw.y());
        bz_s.push_back(dw.z());
      }
      g_pairs.push_back({i, ta, tb, dR_vio_imu});
    }

    Eigen::Vector3d bg = Eigen::Vector3d::Zero();
    auto medianVec = [](std::vector<double>& v) -> double {
      if (v.empty()) return 0.0;
      const size_t mid = v.size() / 2;
      std::nth_element(v.begin(), v.begin() + mid, v.end());
      return v[mid];
    };
    if (bx_s.size() >= 3) {
      bg = Eigen::Vector3d(medianVec(bx_s), medianVec(by_s), medianVec(bz_s));
      if (bg.norm() > 0.10) bg *= (0.10 / bg.norm());
    }
    if (g_pairs.size() >= 3) {
      constexpr double kBgHuberRad = 0.015;  // ~0.86 deg Huber knee
      for (int it = 0; it < 4; ++it) {
        Eigen::Matrix3d H = Eigen::Matrix3d::Identity() * 1e-2;
        Eigen::Vector3d g = Eigen::Vector3d::Zero();
        for (const auto& gp : g_pairs) {
          Eigen::Matrix3d dR_int, J_bg;
          if (integrateGyro(gp.ta, gp.tb, bg, dR_int, J_bg) < 4) continue;
          const Eigen::Vector3d err = logSO3(gp.dR_vio_imu.transpose() * dR_int);
          const double en = err.norm();
          if (!std::isfinite(en) || en > 0.20) continue;
          const double w = huberWeight(en, kBgHuberRad);
          H.noalias() += w * (J_bg.transpose() * J_bg);
          g.noalias() += w * (J_bg.transpose() * err);
        }
        const Eigen::Vector3d dbg = H.ldlt().solve(-g);
        if (!dbg.allFinite()) break;
        bg += dbg;
        if (bg.norm() > 0.10) bg *= (0.10 / bg.norm());
        if (dbg.norm() < 1e-6) break;
      }
    }
    out.bg = bg;

    // 2. Pre-integrate final bias-corrected gyro relative rotations (camera frame) with 8-deg sanity gate.
    out.has_gyro_edge.assign((size_t)(M - 1), 0u);
    out.R_ji_imu.assign((size_t)(M - 1), Eigen::Matrix3d::Identity());
    constexpr double kMaxGyroVioDiffRad = 8.0 * M_PI / 180.0;
    for (int i = 0; i + 1 < M; ++i) {
      const double ta = kfs[i]->ts;
      const double tb = kfs[i + 1]->ts;
      Eigen::Matrix3d dR_imu, J_dummy;
      if (integrateGyro(ta, tb, bg, dR_imu, J_dummy) < 4) continue;
      // Convert IMU i->i+1 rotation into camera R_ji = R_cw[i+1] * R_cw[i]^T = R_IC^T * dR_imu^T * R_IC
      const Eigen::Matrix3d R_ji_imu = R_IC.transpose() * dR_imu.transpose() * R_IC;
      const Eigen::Matrix3d R_ji_vio = R_cw_vio[i + 1] * R_cw_vio[i].transpose();
      const double diff_rad = logSO3(R_ji_imu.transpose() * R_ji_vio).norm();
      if (std::isfinite(diff_rad) && diff_rad < kMaxGyroVioDiffRad) {
        out.has_gyro_edge[(size_t)i] = 1u;
        out.R_ji_imu[(size_t)i] = R_ji_imu;
        ++out.gyro_pairs;
      }
    }

    // 3. Jointly estimate accelerometer bias ba over low-acceleration KFs (CRITICAL: raw accel has ~0.25 m/s^2 bias!).
    struct AccelKfObs {
      int kf_idx;
      Eigen::Vector3d a_mean;
      Eigen::Vector3d g_vio_imu;
    };
    std::vector<AccelKfObs> acc_obs;
    acc_obs.reserve((size_t)M);
    for (int i = 0; i < M; ++i) {
      const double ts = kfs[i]->ts;
      const size_t ia = lowerBoundTs(acc, ts - 0.04);
      const size_t ib = lowerBoundTs(acc, ts + 0.04);
      if (ib <= ia + 3 || ia >= acc.size()) continue;
      Eigen::Vector3d a_sum = Eigen::Vector3d::Zero();
      int cnt = 0;
      for (size_t s = ia; s < ib; ++s) {
        if (acc[s].val.allFinite()) {
          a_sum += acc[s].val;
          ++cnt;
        }
      }
      if (cnt < 4) continue;
      const Eigen::Vector3d a_mean = a_sum / double(cnt);
      const double an = a_mean.norm();
      if (!std::isfinite(an) || std::fabs(an - 9.81) >= 1.2) continue;
      const Eigen::Vector3d g_vio_imu = (R_IC * (R_cw_vio[i] * Eigen::Vector3d(0.0, 0.0, 1.0))).normalized();
      if (!g_vio_imu.allFinite()) continue;
      // Quick sign sanity check (ensure accelerometer specific force aligns with +g_world)
      if ((a_mean / an).dot(g_vio_imu) < 0.85) continue;
      acc_obs.push_back({i, a_mean, g_vio_imu});
    }

    out.has_grav_prior.assign((size_t)M, 0u);
    out.grav_cam.assign((size_t)M, Eigen::Vector3d::UnitZ());
    Eigen::Vector3d ba = Eigen::Vector3d::Zero();
    if (acc_obs.size() >= 6) {
      constexpr double kInvSigDir2 = 1.0 / (0.015 * 0.015);
      constexpr double kInvSigMag2 = 1.0 / (0.15 * 0.15);
      constexpr double kInvSigPrior2 = 1.0 / (0.50 * 0.50);
      for (int it = 0; it < 8; ++it) {
        Eigen::Matrix3d H = Eigen::Matrix3d::Identity() * kInvSigPrior2;
        Eigen::Vector3d g = kInvSigPrior2 * ba;
        for (const auto& ao : acc_obs) {
          const Eigen::Vector3d v = ao.a_mean - ba;
          const double n = v.norm();
          if (n < 5.0) continue;
          const Eigen::Vector3d u = v / n;
          // Direction factor: (a - ba)/||a - ba|| - g_vio_imu
          const Eigen::Vector3d r_dir = u - ao.g_vio_imu;
          const double wd = huberWeight(r_dir.norm(), 0.04) * kInvSigDir2;
          const Eigen::Matrix3d J_dir = -(Eigen::Matrix3d::Identity() - u * u.transpose()) / n;
          H.noalias() += wd * (J_dir.transpose() * J_dir);
          g.noalias() += wd * (J_dir.transpose() * r_dir);
          // Magnitude prior: ||a - ba|| - 9.81
          const double r_mag = n - 9.81;
          const double wm = huberWeight(std::fabs(r_mag), 0.40) * kInvSigMag2;
          const Eigen::RowVector3d J_mag = -u.transpose();
          H.noalias() += wm * (J_mag.transpose() * J_mag);
          g.noalias() += (wm * r_mag) * J_mag.transpose();
        }
        const Eigen::Vector3d dba = H.ldlt().solve(-g);
        if (!dba.allFinite()) break;
        ba += dba;
        if (ba.norm() > 0.80) ba *= (0.80 / ba.norm());
        if (dba.norm() < 1e-6) break;
      }

      // Verify unbiased gravity directions agree cleanly with VIO before activating accel priors.
      std::vector<double> ang_errs_deg;
      ang_errs_deg.reserve(acc_obs.size());
      for (const auto& ao : acc_obs) {
        const Eigen::Vector3d v = ao.a_mean - ba;
        const double n = v.norm();
        if (n < 5.0) continue;
        const double ang = std::acos(std::clamp((v / n).dot(ao.g_vio_imu), -1.0, 1.0)) * (180.0 / M_PI);
        if (std::isfinite(ang)) ang_errs_deg.push_back(ang);
      }
      const double med_ang = medianVec(ang_errs_deg);
      if (ang_errs_deg.size() >= 6 && std::isfinite(med_ang) && med_ang < 3.5) {
        out.ba = ba;
        for (const auto& ao : acc_obs) {
          const Eigen::Vector3d v = ao.a_mean - ba;
          const double n = v.norm();
          if (std::fabs(n - 9.81) >= 0.65) continue;
          const Eigen::Vector3d u = v / n;
          const double ang = std::acos(std::clamp(u.dot(ao.g_vio_imu), -1.0, 1.0)) * (180.0 / M_PI);
          if (!std::isfinite(ang) || ang >= 5.5) continue;
          out.has_grav_prior[(size_t)ao.kf_idx] = 1u;
          out.grav_cam[(size_t)ao.kf_idx] = (R_IC.transpose() * u).normalized();
          ++out.grav_kfs;
        }
      }
    }

    out.active = (out.gyro_pairs >= 3 || out.grav_kfs >= 6);
    return out;
  }

  struct BaPoint {
    Eigen::Vector3d X = Eigen::Vector3d::Zero();
    std::vector<TrackObs> obs;
    bool valid = false;
    bool spans_loop = false;
    bool in_roi = false;
    bool has_laser_depth = false;
  };

  struct WideObs {
    int kf = -1;
    double un_x = 0.0;
    double un_y = 0.0;
    bool in_roi = false;
    float cov_xx = 1.0f;
    float cov_xy = 0.0f;
    float cov_yy = 1.0f;
    float match_score = 1.0f;
    bool has_aniso_cov = false;
    bool zncc_refined = false;
  };

  struct WideBaPoint {
    Eigen::Vector3d X = Eigen::Vector3d::Zero();
    std::vector<WideObs> obs;
    bool valid = false;
    int parent_pt_idx = -1;
    bool in_roi = false;
    bool spans_loop = false;
    bool has_laser_depth = false;
  };

  struct ZnccImageView {
    const uint8_t* luma = nullptr;
    int width = 0;
    int height = 0;
  };

  struct ZnccBatchJob {
    int ref_img_idx = -1;
    int tgt_img_idx = -1;
    float ref_u = 0.0f;
    float ref_v = 0.0f;
    float tgt_u = 0.0f;
    float tgt_v = 0.0f;
    float a00 = 1.0f, a01 = 0.0f, a10 = 0.0f, a11 = 1.0f;
    float max_shift_px = 6.0f;
    float min_zncc = 0.82f;
    float tpl_scale = 1.0f;
    int tpl_id = -1;  // optional index into prebuilt CPU PatchTemplate array
  };

  struct ZnccBatchResult {
    float du = 0.0f;
    float dv = 0.0f;
    float zncc = -1.0f;
    float zncc0 = -1.0f;
    int32_t valid = 0;
  };

  /// Dispatches a full-image coarse-to-fine ZNCC batch to Android Vulkan `VkComputeHub` when
  /// available, falling back seamlessly to parallel multi-threaded CPU evaluation.
  static void runZnccBatch(
      const std::vector<ZnccImageView>& images,
      const std::vector<ZnccBatchJob>& jobs,
      const std::vector<PatchTemplate>* prebuilt_tpls,
      int num_threads,
      std::vector<ZnccBatchResult>& out_results,
      bool& out_used_gpu) {
    out_used_gpu = false;
    out_results.assign(jobs.size(), ZnccBatchResult{});
    if (jobs.empty() || images.empty()) return;

#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)
    if (VkComputeHub::instance().isAvailable()) {
      std::vector<VkComputeHub::FullImageView> vk_imgs;
      vk_imgs.reserve(images.size());
      for (const auto& iv : images) {
        vk_imgs.push_back(VkComputeHub::FullImageView{iv.luma, iv.width, iv.height});
      }
      std::vector<VkComputeHub::ZnccJob> vk_jobs;
      vk_jobs.reserve(jobs.size());
      for (const auto& jb : jobs) {
        VkComputeHub::ZnccJob vj;
        vj.ref_img_idx = jb.ref_img_idx;
        vj.tgt_img_idx = jb.tgt_img_idx;
        vj.ref_u = jb.ref_u;
        vj.ref_v = jb.ref_v;
        vj.tgt_u = jb.tgt_u;
        vj.tgt_v = jb.tgt_v;
        vj.a00 = jb.a00;
        vj.a01 = jb.a01;
        vj.a10 = jb.a10;
        vj.a11 = jb.a11;
        vj.max_shift_px = jb.max_shift_px;
        vj.min_zncc = jb.min_zncc;
        vj.tpl_scale = jb.tpl_scale;
        vk_jobs.push_back(vj);
      }
      std::vector<VkComputeHub::ZnccResult> vk_res;
      if (VkComputeHub::instance().alignZnccBatch(vk_imgs, vk_jobs, vk_res) &&
          vk_res.size() == jobs.size()) {
        for (size_t i = 0; i < jobs.size(); ++i) {
          out_results[i].du = vk_res[i].du;
          out_results[i].dv = vk_res[i].dv;
          out_results[i].zncc = vk_res[i].zncc;
          out_results[i].zncc0 = vk_res[i].zncc0;
          out_results[i].valid = vk_res[i].valid;
        }
        out_used_gpu = true;
        return;
      }
    }
    __android_log_print(
        ANDROID_LOG_ERROR, "GlobalRacoBa",
        "Vulkan GPU ZNCC FAILED for %zu jobs (%zu images) — CPU fallback disabled on Android!",
        jobs.size(), images.size());
    out_used_gpu = false;
    return;
#else

    // Host-only CPU coarse-to-fine ZNCC path (non-Android unit tests only).
    const int n_jobs = (int)jobs.size();
    const int n_w = (num_threads > 1 && n_jobs >= 32) ? std::min(num_threads, n_jobs) : 1;
    auto runRange = [&](int j0, int j1) {
      PatchTemplate local_tpl;
      for (int ji = j0; ji < j1; ++ji) {
        const auto& jb = jobs[(size_t)ji];
        if (jb.ref_img_idx < 0 || jb.ref_img_idx >= (int)images.size() ||
            jb.tgt_img_idx < 0 || jb.tgt_img_idx >= (int)images.size()) {
          continue;
        }
        const PatchTemplate* tpl_ptr = nullptr;
        if (prebuilt_tpls && jb.tpl_id >= 0 && jb.tpl_id < (int)prebuilt_tpls->size()) {
          tpl_ptr = &(*prebuilt_tpls)[(size_t)jb.tpl_id];
        } else {
          const auto& rimg = images[(size_t)jb.ref_img_idx];
          if (!buildPatchTemplateFromImage(
                  rimg.luma, rimg.width, rimg.height,
                  jb.ref_u, jb.ref_v, jb.tpl_scale, local_tpl)) {
            continue;
          }
          tpl_ptr = &local_tpl;
        }
        const auto& timg = images[(size_t)jb.tgt_img_idx];
        Eigen::Matrix2d A;
        A << double(jb.a00), double(jb.a01),
             double(jb.a10), double(jb.a11);
        Eigen::Vector2d delta;
        double zncc = -1.0, zncc0 = -1.0;
        if (alignPatchPairZnccCoarseToFineOnImage(
                *tpl_ptr, timg.luma, timg.width, timg.height,
                jb.tgt_u, jb.tgt_v, A, jb.max_shift_px, jb.min_zncc, jb.tpl_scale,
                delta, zncc, zncc0)) {
          auto& r = out_results[(size_t)ji];
          r.du = static_cast<float>(delta.x());
          r.dv = static_cast<float>(delta.y());
          r.zncc = static_cast<float>(zncc);
          r.zncc0 = static_cast<float>(zncc0);
          r.valid = 1;
        }
      }
    };
    if (n_w == 1) {
      runRange(0, n_jobs);
    } else {
      std::vector<std::thread> threads;
      threads.reserve((size_t)(n_w - 1));
      for (int t = 1; t < n_w; ++t) {
        const int a = (int)(((int64_t)t * (int64_t)n_jobs) / (int64_t)n_w);
        const int b = (int)(((int64_t)(t + 1) * (int64_t)n_jobs) / (int64_t)n_w);
        if (a < b) threads.emplace_back(runRange, a, b);
      }
      runRange(0, (int)((int64_t)n_jobs / (int64_t)n_w));
      for (auto& th : threads) th.join();
    }
#endif
  }

  static std::vector<int> selectKeyframes(const std::vector<Keyframe>& kfs, int max_kfs) {
    const int N = (int)kfs.size();
    if (max_kfs <= 0 || N <= std::max(6, max_kfs)) {
      // `max_kfs <= 0` = UNLIMITED: optimize 100% of captured keyframes with zero subsampling.
      std::vector<int> all((size_t)N);
      std::iota(all.begin(), all.end(), 0);
      return all;
    }
    const int cap = std::max(6, max_kfs);
    std::vector<uint8_t> keep((size_t)N, 0);
    keep[0] = 1;
    keep[N - 1] = 1;
    int kept = 2;

    // Preserve fixed 2-World / Pre-Scan BA anchors without harshly truncating them when scan_idx
    // doesn't need 2/3 of the budget, while ensuring non-fixed scan KFs keep up to 2/3 when huge.
    std::vector<int> fixed_idx;
    std::vector<int> scan_idx;
    for (int i = 1; i < N - 1; ++i) {
      if (kfs[i].is_fixed_anchor || kfs[i].is_prescan_anchor) fixed_idx.push_back(i);
      else scan_idx.push_back(i);
    }
    const int avail = std::max(0, cap - kept);
    const int scan_reserved = std::min((int)scan_idx.size(), (avail * 2) / 3);
    const int fixed_budget = std::min((int)fixed_idx.size(), std::max(avail / 3, avail - scan_reserved));
    if (fixed_budget > 0) {
      for (int k = 0; k < fixed_budget; ++k) {
        const int idx = fixed_idx[(size_t)((k * (int)fixed_idx.size()) / fixed_budget)];
        if (!keep[idx]) {
          keep[idx] = 1;
          ++kept;
        }
      }
    }

    // Arc-length + rotation uniform sampling exclusively across non-fixed scan keyframes first
    // (falling back to all remaining keyframes only if scan_idx is smaller than rem).
    const std::vector<int>& pool = ((int)scan_idx.size() >= std::max(1, cap - kept)) ? scan_idx : std::vector<int>{};
    if (!pool.empty()) {
      std::vector<double> cum(pool.size(), 0.0);
      for (size_t pi = 1; pi < pool.size(); ++pi) {
        const int prev = pool[pi - 1];
        const int cur = pool[pi];
        const double dp = (kfs[cur].p_CinW_init - kfs[prev].p_CinW_init).norm();
        const double dr = logSO3(kfs[cur].R_WC_init * kfs[prev].R_WC_init.transpose()).norm();
        cum[pi] = cum[pi - 1] + dp + 0.25 * dr + 1e-4;
      }
      const double total_arc = cum.back();
      const int rem = std::max(0, cap - kept);
      for (int k = 1; k <= rem; ++k) {
        const double target = total_arc * (double(k) / double(rem + 1));
        auto it = std::lower_bound(cum.begin(), cum.end(), target);
        int pi = (int)std::distance(cum.begin(), it);
        pi = std::clamp(pi, 0, (int)pool.size() - 1);
        int idx = pool[(size_t)pi];
        if (keep[idx]) {
          int best = -1;
          for (int off = 1; off < (int)pool.size(); ++off) {
            if (pi + off < (int)pool.size() && !keep[pool[(size_t)(pi + off)]]) { best = pool[(size_t)(pi + off)]; break; }
            if (pi - off >= 0 && !keep[pool[(size_t)(pi - off)]]) { best = pool[(size_t)(pi - off)]; break; }
          }
          if (best >= 0) idx = best;
        }
        if (!keep[idx]) {
          keep[idx] = 1;
          ++kept;
        }
      }
    } else {
      // Keep every non-fixed scan keyframe, then fill any leftover slots by uniform arc length.
      for (int idx : scan_idx) {
        if (kept >= cap) break;
        if (!keep[idx]) {
          keep[idx] = 1;
          ++kept;
        }
      }
      if (kept < cap) {
        std::vector<double> cum((size_t)N, 0.0);
        for (int i = 1; i < N; ++i) {
          const double dp = (kfs[i].p_CinW_init - kfs[i - 1].p_CinW_init).norm();
          const double dr = logSO3(kfs[i].R_WC_init * kfs[i - 1].R_WC_init.transpose()).norm();
          cum[i] = cum[i - 1] + dp + 0.25 * dr + 1e-4;
        }
        const double total_arc = cum.back();
        const int rem = std::max(0, cap - kept);
        for (int k = 1; k <= rem; ++k) {
          const double target = total_arc * (double(k) / double(rem + 1));
          auto it = std::lower_bound(cum.begin(), cum.end(), target);
          int idx = (int)std::distance(cum.begin(), it);
          idx = std::clamp(idx, 1, N - 2);
          if (keep[idx]) {
            int best = -1;
            for (int off = 1; off < N; ++off) {
              if (idx + off < N - 1 && !keep[idx + off]) { best = idx + off; break; }
              if (idx - off > 0 && !keep[idx - off]) { best = idx - off; break; }
            }
            if (best >= 0) idx = best;
          }
          if (!keep[idx]) {
            keep[idx] = 1;
            ++kept;
          }
        }
      }
    }

    std::vector<int> out;
    out.reserve((size_t)kept);
    for (int i = 0; i < N; ++i) if (keep[i]) out.push_back(i);
    return out;
  }

  static std::vector<CandPair> discoverPairs(const std::vector<const Keyframe*>& kfs, int max_pairs) {
    const int M = (int)kfs.size();
    std::vector<CandPair> seq;
    std::vector<CandPair> loops;
    seq.reserve((size_t)M * 3);

    // 1. Sequential overlap pairs (k+1, k+2, k+3).
    for (int i = 0; i < M; ++i) {
      for (int step = 1; step <= 3 && i + step < M; ++step) {
        seq.push_back({i, i + step, false, 10.0 - double(step)});
      }
    }

    // 2. Non-sequential revisit & cross-pass loop pairs (top 4 per keyframe).
    std::vector<Eigen::Vector3d> look((size_t)M);
    std::vector<std::vector<float>> rank_gdesc((size_t)M);
    for (int i = 0; i < M; ++i) {
      look[i] = kfs[i]->R_WC_init.col(2).normalized();
      if (kfs[i]->global_desc_vec.empty() && !kfs[i]->kp_rank.empty()) {
        buildWeightedGlobalDesc(*kfs[i], rank_gdesc[(size_t)i]);
      }
    }

    for (int i = 0; i < M; ++i) {
      const std::vector<float>& gvi =
          !kfs[i]->global_desc_vec.empty() ? kfs[i]->global_desc_vec : rank_gdesc[(size_t)i];
      std::vector<CandPair> row;
      for (int j = i + 4; j < M; ++j) {
        const double dot = look[i].dot(look[j]);
        if (dot < 0.25) continue;
        const double dist = (kfs[j]->p_CinW_init - kfs[i]->p_CinW_init).norm();
        double gsim = 0.0;
        const std::vector<float>& gvj =
            !kfs[j]->global_desc_vec.empty() ? kfs[j]->global_desc_vec : rank_gdesc[(size_t)j];
        if (!gvi.empty() && gvi.size() == gvj.size()) {
          const size_t gd = gvi.size();
          for (size_t c = 0; c < gd; ++c) {
            gsim += double(gvi[c]) * double(gvj[c]);
          }
        } else {
          for (int c = 0; c < kDescDim; ++c) {
            gsim += double(kfs[i]->global_desc[c]) * double(kfs[j]->global_desc[c]);
          }
        }
        const bool spatial_hit = (dist <= 0.70 && dot >= 0.45 && gsim >= 0.48);
        const bool visual_hit = (gsim >= 0.70 && dot >= 0.25);
        if (spatial_hit || visual_hit) {
          const bool cross_anchor =
              (kfs[i]->is_fixed_anchor || kfs[i]->is_prescan_anchor) !=
              (kfs[j]->is_fixed_anchor || kfs[j]->is_prescan_anchor);
          const double sc = gsim + 0.35 * std::max(0.0, dot) - 0.45 * std::min(dist, 1.5) +
                            (cross_anchor ? 0.35 : 0.0);
          row.push_back({i, j, true, sc});
        }
      }
      if (row.size() > 6) {
        std::partial_sort(row.begin(), row.begin() + 6, row.end(),
                          [](const CandPair& x, const CandPair& y) { return x.score > y.score; });
        row.resize(6);
      }
      loops.insert(loops.end(), row.begin(), row.end());
    }

    std::sort(loops.begin(), loops.end(),
              [](const CandPair& x, const CandPair& y) { return x.score > y.score; });

    std::sort(seq.begin(), seq.end(),
              [](const CandPair& x, const CandPair& y) {
                if (x.score != y.score) return x.score > y.score;
                return x.a < y.a;
              });

    if (max_pairs <= 0) {
      // `max_pairs <= 0` = UNLIMITED: keep all sequential (k+1..k+3) + all top-6 loop pairs per KF.
      std::vector<CandPair> out;
      out.reserve(seq.size() + loops.size());
      out.insert(out.end(), seq.begin(), seq.end());
      out.insert(out.end(), loops.begin(), loops.end());
      return out;
    }

    // Always keep sequential links (prioritizing step 1, then 2, then 3) + top loop pairs within cap.
    std::vector<CandPair> out;
    out.reserve((size_t)std::min(max_pairs, (int)(seq.size() + loops.size())));
    const int loop_budget = std::min((int)loops.size(), std::max(40, max_pairs / 2));
    const int seq_budget = std::max(M - 1, max_pairs - loop_budget);
    for (int i = 0; i < (int)seq.size() && (int)out.size() < seq_budget; ++i) out.push_back(seq[i]);
    for (int i = 0; i < loop_budget && (int)out.size() < max_pairs; ++i) out.push_back(loops[i]);
    return out;
  }

#ifndef GLOBAL_RACO_BA_NO_POSELIB
  /// PoseLib custom estimator for fast Upright 3-pt Gravity LO-RANSAC (3 minimal points instead of 5),
  /// paired with PROSAC progressive sampling + full 6-DoF TR-IRLS local refinement!
  class UprightRelPoseEstimator {
  public:
    UprightRelPoseEstimator(const poselib::RansacOptions& opt,
                            const std::vector<Eigen::Vector2d>& x1,
                            const std::vector<Eigen::Vector2d>& x2,
                            const Eigen::Vector3d& g1,
                            const Eigen::Vector3d& g2)
        : num_data(x1.size()), opt_(opt), x1_(x1), x2_(x2),
          g1_(g1.normalized()), g2_(g2.normalized()),
          sampler_(num_data, sample_sz, opt.seed, opt.progressive_sampling,
                   static_cast<int>(opt.max_prosac_iterations)) {
      u1_.resize(num_data);
      u2_.resize(num_data);
      for (size_t k = 0; k < num_data; ++k) {
        u1_[k] = x1_[k].homogeneous().normalized();
        u2_[k] = x2_[k].homogeneous().normalized();
      }
      x1s_.resize(sample_sz);
      x2s_.resize(sample_sz);
      sample_.resize(sample_sz);
    }

    void generate_models(std::vector<poselib::CameraPose>* models) {
      sampler_.generate_sample(&sample_);
      for (size_t k = 0; k < sample_sz; ++k) {
        x1s_[k] = u1_[sample_[k]];
        x2s_[k] = u2_[sample_[k]];
      }
      poselib::relpose_upright_3pt(x1s_, x2s_, g1_, g2_, models);
    }

    double score_model(const poselib::CameraPose& pose, size_t* inlier_count) const {
      return poselib::compute_sampson_msac_score(
          pose, x1_, x2_, opt_.max_epipolar_error * opt_.max_epipolar_error, inlier_count);
    }

    void refine_model(poselib::CameraPose* pose) const {
      std::vector<char> approx;
      const int n_app = poselib::get_inliers(
          *pose, x1_, x2_, 5.0 * opt_.max_epipolar_error * opt_.max_epipolar_error, &approx);
      if (n_app <= 5) return;
      x1_inl_.clear();
      x2_inl_.clear();
      x1_inl_.reserve(static_cast<size_t>(n_app));
      x2_inl_.reserve(static_cast<size_t>(n_app));
      for (size_t k = 0; k < num_data; ++k) {
        if (approx[k]) {
          x1_inl_.push_back(x1_[k]);
          x2_inl_.push_back(x2_[k]);
        }
      }
      poselib::BundleOptions bopt;
      bopt.loss_type = poselib::BundleOptions::TRUNCATED_LE_ZACH;
      bopt.loss_scale = opt_.max_epipolar_error;
      bopt.max_iterations = 25;
      poselib::refine_relpose(x1_inl_, x2_inl_, pose, bopt);
    }

    const size_t sample_sz = 3;
    const size_t num_data;

  private:
    const poselib::RansacOptions& opt_;
    const std::vector<Eigen::Vector2d>& x1_;
    const std::vector<Eigen::Vector2d>& x2_;
    std::vector<Eigen::Vector3d> u1_, u2_;
    Eigen::Vector3d g1_, g2_;
    poselib::RandomSampler sampler_;
    std::vector<Eigen::Vector3d> x1s_, x2s_;
    std::vector<size_t> sample_;
    mutable std::vector<Eigen::Vector2d> x1_inl_, x2_inl_;
  };
#endif

  static bool verifyPairGeometry(
      const Keyframe& A,
      const Keyframe& B,
      const Camera& cam,
      const std::vector<std::pair<int, int>>& raw_m,
      double epi_px,
      int min_inliers,
      std::vector<std::pair<int, int>>& out_inliers,
      Eigen::Matrix3d& out_R_ba,
      bool use_upright_relpose = true,
      bool use_planar_homography_fallback = true,
      const std::vector<float>* raw_scores = nullptr,
      std::vector<float>* out_inlier_scores = nullptr) {
    out_inliers.clear();
    if (out_inlier_scores) out_inlier_scores->clear();
    if ((int)raw_m.size() < std::max(5, min_inliers)) return false;

    // Sort correspondence indices descending by match score for PoseLib PROSAC progressive sampling!
    const bool have_scores = (raw_scores != nullptr && raw_scores->size() == raw_m.size());
    std::vector<size_t> order(raw_m.size());
    std::iota(order.begin(), order.end(), 0);
    if (have_scores) {
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return (*raw_scores)[a] > (*raw_scores)[b];
      });
    }

#ifndef GLOBAL_RACO_BA_NO_POSELIB
    const size_t N = raw_m.size();
    std::vector<poselib::Point2D> x1_norm, x2_norm;
    std::vector<poselib::Point2D> ptsA, ptsB;
    x1_norm.reserve(N);
    x2_norm.reserve(N);
    ptsA.reserve(N);
    ptsB.reserve(N);
    for (size_t k = 0; k < N; ++k) {
      const auto& pr = raw_m[order[k]];
      const double ax = double(A.un[pr.first * 2]);
      const double ay = double(A.un[pr.first * 2 + 1]);
      const double bx = double(B.un[pr.second * 2]);
      const double by = double(B.un[pr.second * 2 + 1]);
      x1_norm.emplace_back(ax, ay);
      x2_norm.emplace_back(bx, by);
      ptsA.emplace_back(cam.fx * ax + cam.cx, cam.fy * ay + cam.cy);
      ptsB.emplace_back(cam.fx * bx + cam.cx, cam.fy * by + cam.cy);
    }

    const Eigen::Matrix3d R_ba_init = B.R_WC_init.transpose() * A.R_WC_init;
    const Eigen::Vector3d t_ba_init = B.R_WC_init.transpose() * (A.p_CinW_init - B.p_CinW_init);
    const double t_init_norm = t_ba_init.norm();
    const bool has_valid_init_rot = R_ba_init.allFinite() &&
        std::fabs(R_ba_init.determinant() - 1.0) < 0.05;
    const bool has_valid_init_pose = has_valid_init_rot && t_init_norm >= 1e-4;

    const Eigen::Vector3d g_A = A.R_WC_init.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
    const Eigen::Vector3d g_B = B.R_WC_init.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
    const bool has_valid_grav = has_valid_init_rot &&
        g_A.allFinite() && g_B.allFinite() && g_A.norm() > 0.9 && g_B.norm() > 0.9;

    const double epi_norm = epi_px * 0.5 * (1.0 / std::max(1.0, cam.fx) + 1.0 / std::max(1.0, cam.fy));
    const double epi_norm_sq = epi_norm * epi_norm;

    int best_inl = 0;
    double best_msac = std::numeric_limits<double>::max();
    Eigen::Matrix3d best_R = Eigen::Matrix3d::Identity();
    std::vector<char> best_mask;

    // 1. Fast Upright 3-pt Gravity LO-RANSAC (PROSAC + score_initial_model + full 6-DoF TR-IRLS polish)
    if (use_upright_relpose && has_valid_grav) {
      poselib::RansacOptions rOptUp;
      rOptUp.max_iterations = 300;
      rOptUp.min_iterations = 20;
      rOptUp.success_prob = 0.999;
      rOptUp.max_epipolar_error = epi_norm;
      rOptUp.progressive_sampling = true;
      rOptUp.max_prosac_iterations = 200;
      rOptUp.score_initial_model = has_valid_init_pose;
      rOptUp.seed = 42;

      poselib::CameraPose rel_up;
      if (has_valid_init_pose) {
        rel_up.q = poselib::rotmat_to_quat(R_ba_init);
        rel_up.t = t_ba_init / t_init_norm;
      }
      UprightRelPoseEstimator est_up(rOptUp, x1_norm, x2_norm, g_A, g_B);
      poselib::ransac(est_up, rOptUp, &rel_up);

      std::vector<char> mask_up;
      int inl_up = poselib::get_inliers(rel_up, x1_norm, x2_norm, epi_norm_sq, &mask_up);
      if (inl_up > 5) {
        std::vector<poselib::Point2D> x1_i, x2_i;
        x1_i.reserve((size_t)inl_up);
        x2_i.reserve((size_t)inl_up);
        for (size_t k = 0; k < N; ++k) {
          if (mask_up[k]) {
            x1_i.push_back(x1_norm[k]);
            x2_i.push_back(x2_norm[k]);
          }
        }
        poselib::BundleOptions bOptUp;
        bOptUp.max_iterations = 25;
        bOptUp.loss_type = poselib::BundleOptions::TRUNCATED_LE_ZACH;
        bOptUp.loss_scale = epi_norm;
        poselib::refine_relpose(x1_i, x2_i, &rel_up, bOptUp);
        inl_up = poselib::get_inliers(rel_up, x1_norm, x2_norm, epi_norm_sq, &mask_up);
      }
      if (inl_up > 0 && rel_up.R().allFinite() && mask_up.size() == N) {
        size_t cnt_tmp = 0;
        const double sc_up = poselib::compute_sampson_msac_score(rel_up, x1_norm, x2_norm, epi_norm_sq, &cnt_tmp);
        best_inl = inl_up;
        best_msac = sc_up;
        best_R = rel_up.R();
        best_mask = std::move(mask_up);
      }
    }

    // 2. Standard 5-pt Essential LO-RANSAC (PROSAC + score_initial_model + TR-IRLS) if upright wasn't run
    //    or found fewer than 60% inliers / < min_inliers.
    if (!use_upright_relpose || !has_valid_grav ||
        best_inl < min_inliers || best_inl < static_cast<int>(N * 0.60)) {
      poselib::Camera pl_cam("PINHOLE", {cam.fx, cam.fy, cam.cx, cam.cy}, cam.width, cam.height);
      poselib::RansacOptions rOpt5;
      rOpt5.max_iterations = 400;
      rOpt5.min_iterations = 30;
      rOpt5.success_prob = 0.999;
      rOpt5.max_epipolar_error = epi_px;
      rOpt5.progressive_sampling = true;
      rOpt5.max_prosac_iterations = 200;
      rOpt5.score_initial_model = has_valid_init_pose;
      rOpt5.seed = 42;
      poselib::BundleOptions bOpt5;
      bOpt5.max_iterations = 25;
      bOpt5.loss_type = poselib::BundleOptions::TRUNCATED_LE_ZACH;
      bOpt5.loss_scale = epi_px;

      poselib::CameraPose rel5;
      if (has_valid_init_pose) {
        rel5.q = poselib::rotmat_to_quat(R_ba_init);
        rel5.t = t_ba_init / t_init_norm;
      }
      std::vector<char> mask5;
      poselib::estimate_relative_pose(ptsA, ptsB, pl_cam, pl_cam, rOpt5, bOpt5, &rel5, &mask5);
      if (mask5.size() == N && rel5.R().allFinite()) {
        int inl5 = 0;
        for (char c : mask5) if (c) ++inl5;
        size_t cnt_tmp = 0;
        const double sc5 = poselib::compute_sampson_msac_score(rel5, x1_norm, x2_norm, epi_norm_sq, &cnt_tmp);
        if (inl5 > best_inl || (inl5 == best_inl && sc5 < best_msac)) {
          best_inl = inl5;
          best_msac = sc5;
          best_R = rel5.R();
          best_mask = std::move(mask5);
        }
      }
    }

    // 3. Planar Homography Fallback (flat-desk board-free calibration / degenerate small parallax):
    //    Run homography RANSAC + motion_from_homography, disambiguate against R_ba_init & gravity,
    //    and accept iff it yields strictly more inliers and a valid consistent rotation!
    const bool low_parallax = has_valid_init_rot && (t_init_norm < 0.015);
    if (use_planar_homography_fallback &&
        (best_inl < min_inliers || best_inl < static_cast<int>(N * 0.55) || low_parallax)) {
      poselib::RansacOptions rOptH;
      rOptH.max_iterations = 300;
      rOptH.min_iterations = 25;
      rOptH.success_prob = 0.999;
      rOptH.max_reproj_error = std::max(epi_px, 2.5);
      rOptH.progressive_sampling = true;
      rOptH.max_prosac_iterations = 200;
      rOptH.seed = 42;
      poselib::BundleOptions bOptH;
      bOptH.max_iterations = 20;
      bOptH.loss_type = poselib::BundleOptions::TRUNCATED_LE_ZACH;
      bOptH.loss_scale = rOptH.max_reproj_error;

      Eigen::Matrix3d H = Eigen::Matrix3d::Identity();
      std::vector<char> maskH;
      poselib::estimate_homography(ptsA, ptsB, rOptH, bOptH, &H, &maskH);
      int inlH = 0;
      if (maskH.size() == N) {
        for (char c : maskH) if (c) ++inlH;
      }
      if (inlH > best_inl && inlH >= min_inliers && H.allFinite()) {
        Eigen::Matrix3d K, K_inv;
        K << cam.fx, 0.0, cam.cx,
             0.0, cam.fy, cam.cy,
             0.0, 0.0, 1.0;
        K_inv << 1.0 / cam.fx, 0.0, -cam.cx / cam.fx,
                 0.0, 1.0 / cam.fy, -cam.cy / cam.fy,
                 0.0, 0.0, 1.0;
        const Eigen::Matrix3d Hn = K_inv * H * K;
        if (Hn.allFinite() && std::fabs(Hn.determinant()) > 1e-12) {
          std::vector<poselib::CameraPose> h_poses;
          std::vector<Eigen::Vector3d> h_normals;
          poselib::motion_from_homography(Hn, &h_poses, &h_normals);
          int best_hi = -1;
          double best_h_cost = 1e18;
          double best_h_gerr = 0.0;
          double best_h_rerr = 0.0;
          for (size_t hi = 0; hi < h_poses.size(); ++hi) {
            const Eigen::Matrix3d R_cand = h_poses[hi].R();
            if (!R_cand.allFinite()) continue;
            if (hi < h_normals.size() && h_normals[hi].norm() > 0.5 && h_normals[hi].z() < -1e-6) {
              continue;  // Prefer positive-depth plane normal facing cam1
            }
            const double r_err = has_valid_init_rot
                ? logSO3(R_cand.transpose() * R_ba_init).norm() : 0.0;
            const double g_err = has_valid_grav
                ? std::acos(std::clamp((R_cand * g_A.normalized()).dot(g_B.normalized()), -1.0, 1.0))
                : 0.0;
            const double cost = r_err + 2.0 * g_err;
            if (cost < best_h_cost) {
              best_h_cost = cost;
              best_hi = (int)hi;
              best_h_gerr = g_err;
              best_h_rerr = r_err;
            }
          }
          const bool h_rot_ok = (best_hi >= 0) &&
              (!has_valid_grav || best_h_gerr < 12.0 * M_PI / 180.0) &&
              (!has_valid_init_rot || best_h_rerr < 45.0 * M_PI / 180.0);
          if (h_rot_ok) {
            best_inl = inlH;
            best_R = h_poses[(size_t)best_hi].R();
            best_mask = std::move(maskH);
          }
        }
      }
    }

    if (best_inl < min_inliers || best_mask.size() != N || !best_R.allFinite()) return false;
    out_R_ba = best_R;
    out_inliers.reserve((size_t)best_inl);
    if (out_inlier_scores && have_scores) out_inlier_scores->reserve((size_t)best_inl);
    for (size_t k = 0; k < N; ++k) {
      if (best_mask[k]) {
        const size_t orig_idx = order[k];
        out_inliers.push_back(raw_m[orig_idx]);
        if (out_inlier_scores && have_scores) {
          out_inlier_scores->push_back((*raw_scores)[orig_idx]);
        }
      }
    }
    return (int)out_inliers.size() >= min_inliers;
#else
    // Lightweight calibrated Sampson epipolar check seeded from initial relative pose (host test fallback).
    (void)use_upright_relpose;
    (void)use_planar_homography_fallback;
    const Eigen::Matrix3d R_ba = B.R_WC_init.transpose() * A.R_WC_init;
    const Eigen::Vector3d t_ba = B.R_WC_init.transpose() * (A.p_CinW_init - B.p_CinW_init);
    out_R_ba = R_ba;
    const double t_norm = t_ba.norm();
    const double f_avg = 0.5 * (cam.fx + cam.fy);
    const double gate = std::max(epi_px * 3.0, 8.0);
    if (t_norm > 1e-3) {
      const Eigen::Matrix3d E = skew(t_ba / t_norm) * R_ba;
      for (size_t k = 0; k < raw_m.size(); ++k) {
        const size_t idx = order[k];
        const auto& pr = raw_m[idx];
        const Eigen::Vector3d x1(A.un[pr.first * 2], A.un[pr.first * 2 + 1], 1.0);
        const Eigen::Vector3d x2(B.un[pr.second * 2], B.un[pr.second * 2 + 1], 1.0);
        const Eigen::Vector3d Ex1 = E * x1;
        const Eigen::Vector3d Etx2 = E.transpose() * x2;
        const double num = x2.dot(Ex1);
        const double den = Ex1.x() * Ex1.x() + Ex1.y() * Ex1.y() + Etx2.x() * Etx2.x() + Etx2.y() * Etx2.y();
        if (den > 1e-12 && (std::fabs(num) / std::sqrt(den)) * f_avg <= gate) {
          out_inliers.push_back(pr);
          if (out_inlier_scores && have_scores) out_inlier_scores->push_back((*raw_scores)[idx]);
        }
      }
    } else {
      for (size_t k = 0; k < raw_m.size(); ++k) {
        const size_t idx = order[k];
        const auto& pr = raw_m[idx];
        const Eigen::Vector3d r2 = R_ba * Eigen::Vector3d(A.un[pr.first * 2], A.un[pr.first * 2 + 1], 1.0);
        if (r2.z() > 0.1) {
          const double e = std::hypot(r2.x() / r2.z() - B.un[pr.second * 2],
                                      r2.y() / r2.z() - B.un[pr.second * 2 + 1]) * f_avg;
          if (e <= gate) {
            out_inliers.push_back(pr);
            if (out_inlier_scores && have_scores) out_inlier_scores->push_back((*raw_scores)[idx]);
          }
        }
      }
    }
    return (int)out_inliers.size() >= min_inliers;
#endif
  }

  static bool triangulateTwoView(
      const Eigen::Matrix3d& R_cw0, const Eigen::Vector3d& t_cw0, const Eigen::Vector2d& u0,
      const Eigen::Matrix3d& R_cw1, const Eigen::Vector3d& t_cw1, const Eigen::Vector2d& u1,
      Eigen::Vector3d& out_X) {
    Eigen::Matrix<double, 4, 4> A;
    const Eigen::Matrix<double, 3, 4> P0 = (Eigen::Matrix<double, 3, 4>() << R_cw0, t_cw0).finished();
    const Eigen::Matrix<double, 3, 4> P1 = (Eigen::Matrix<double, 3, 4>() << R_cw1, t_cw1).finished();
    A.row(0) = u0.x() * P0.row(2) - P0.row(0);
    A.row(1) = u0.y() * P0.row(2) - P0.row(1);
    A.row(2) = u1.x() * P1.row(2) - P1.row(0);
    A.row(3) = u1.y() * P1.row(2) - P1.row(1);
    Eigen::JacobiSVD<Eigen::Matrix<double, 4, 4>> svd(A, Eigen::ComputeFullV);
    const Eigen::Vector4d h = svd.matrixV().col(3);
    if (std::fabs(h(3)) < 1e-9 || !h.allFinite()) return false;
    out_X = h.head<3>() / h(3);
    if (!out_X.allFinite()) return false;
    const double z0 = (R_cw0 * out_X + t_cw0).z();
    const double z1 = (R_cw1 * out_X + t_cw1).z();
    return z0 >= 0.06 && z0 <= 12.0 && z1 >= 0.06 && z1 <= 12.0;
  }

  static double parallaxDeg(const Eigen::Vector3d& X, const Eigen::Vector3d& C0, const Eigen::Vector3d& C1) {
    const Eigen::Vector3d r0 = X - C0;
    const Eigen::Vector3d r1 = X - C1;
    const double n0 = r0.norm(), n1 = r1.norm();
    if (n0 < 1e-6 || n1 < 1e-6) return 0.0;
    return std::acos(std::clamp(r0.dot(r1) / (n0 * n1), -1.0, 1.0)) * (180.0 / M_PI);
  }

  static bool triangulateTrackRobust(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      const std::vector<TrackObs>& obs,
      double max_reproj_px,
      double min_angle_deg,
      Eigen::Vector3d& out_X) {
    if (obs.size() < 2) return false;

    // 1. Pick the best candidate 3D point across widest-baseline local & global pairs
    //    (plus any SuperVINS backend converged 3D anchor if present) so loop-drifted tracks
    //    still initialize cleanly near the true landmark before BA closes the loop!
    std::vector<Eigen::Vector3d> cands;
    cands.reserve(8);

    // Candidate A: earliest-pass widest pair (within 10 KFs, zero loop drift between them).
    int best_la = -1, best_lb = -1;
    double best_lbase = 0.0;
    // Candidate B: overall widest baseline pair.
    int best_ga = -1, best_gb = -1;
    double best_gbase = 0.0;

    for (size_t i = 0; i < obs.size(); ++i) {
      const Eigen::Vector3d Ci = -R_cw[obs[i].kf].transpose() * t_cw[obs[i].kf];
      for (size_t j = i + 1; j < obs.size(); ++j) {
        const Eigen::Vector3d Cj = -R_cw[obs[j].kf].transpose() * t_cw[obs[j].kf];
        const double b = (Cj - Ci).norm();
        if (b > best_gbase) {
          best_gbase = b;
          best_ga = (int)i;
          best_gb = (int)j;
        }
        if (std::abs(obs[j].kf - obs[i].kf) <= 10 && b > best_lbase) {
          best_lbase = b;
          best_la = (int)i;
          best_lb = (int)j;
        }
      }
    }

    auto pushPairCand = [&](int a, int b) {
      if (a < 0 || b < 0) return;
      const int ka = obs[a].kf, kb = obs[b].kf;
      const Eigen::Vector2d ua(kfs[ka]->un[obs[a].kp * 2], kfs[ka]->un[obs[a].kp * 2 + 1]);
      const Eigen::Vector2d ub(kfs[kb]->un[obs[b].kp * 2], kfs[kb]->un[obs[b].kp * 2 + 1]);
      Eigen::Vector3d X;
      if (triangulateTwoView(R_cw[ka], t_cw[ka], ua, R_cw[kb], t_cw[kb], ub, X)) {
        cands.push_back(X);
      }
    };
    pushPairCand(best_la, best_lb);
    if (best_ga != best_la || best_gb != best_lb) pushPairCand(best_ga, best_gb);

    // Candidate C: converged SuperVINS backend 3D depth on the first observation that has one.
    for (const auto& ob : obs) {
      const Keyframe& kf = *kfs[ob.kf];
      if (ob.kp < (int)kf.has_3d.size() && kf.has_3d[ob.kp] > 0 && ob.kp < (int)kf.p3d_cam.size()) {
        const Eigen::Vector3d pc = kf.p3d_cam[ob.kp].cast<double>();
        if (pc.allFinite() && pc.z() >= 0.08 && pc.z() <= 8.0) {
          const Eigen::Vector3d Xw = R_cw[ob.kf].transpose() * (pc - t_cw[ob.kf]);
          if (Xw.allFinite()) {
            cands.push_back(Xw);
            break;
          }
        }
      }
    }

    if (cands.empty()) return false;

    // Score each candidate by robust Huber reprojection error across all track observations.
    double best_score = 1e30;
    Eigen::Vector3d best_X = cands[0];
    int best_inl = 0;
    for (const auto& X : cands) {
      double score = 0.0;
      int inl = 0;
      for (const auto& ob : obs) {
        const Eigen::Vector3d xc = R_cw[ob.kf] * X + t_cw[ob.kf];
        if (xc.z() <= 0.05) {
          score += 50.0;
          continue;
        }
        const double du = cam.fx * (xc.x() / xc.z() - double(kfs[ob.kf]->un[ob.kp * 2]));
        const double dv = cam.fy * (xc.y() / xc.z() - double(kfs[ob.kf]->un[ob.kp * 2 + 1]));
        const double e = std::hypot(du, dv);
        score += std::min(e, max_reproj_px * 1.5);
        if (e <= max_reproj_px) ++inl;
      }
      if (inl > best_inl || (inl == best_inl && score < best_score)) {
        best_inl = inl;
        best_score = score;
        best_X = X;
      }
    }
    if (best_inl < 2) return false;

    // Check max parallax angle across inlier cameras.
    double max_ang = 0.0;
    for (size_t i = 0; i < obs.size(); ++i) {
      const Eigen::Vector3d Ci = -R_cw[obs[i].kf].transpose() * t_cw[obs[i].kf];
      for (size_t j = i + 1; j < obs.size(); ++j) {
        const Eigen::Vector3d Cj = -R_cw[obs[j].kf].transpose() * t_cw[obs[j].kf];
        const double a = parallaxDeg(best_X, Ci, Cj);
        if (a > max_ang) max_ang = a;
      }
    }
    if (max_ang < min_angle_deg) return false;

    out_X = best_X;
    return true;
  }

  static std::vector<BaPoint> buildTracksAndTriangulate(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam,
      const std::vector<VerifiedPair>& verified,
      const Options& opt) {
    const int M = (int)kfs.size();
    std::vector<int> offset((size_t)M + 1, 0);
    for (int i = 0; i < M; ++i) offset[i + 1] = offset[i] + kfs[i]->n_kp;
    const int total_nodes = offset.back();
    std::vector<int> parent((size_t)total_nodes);
    std::iota(parent.begin(), parent.end(), 0);
    auto findRoot = [&](int x) {
      while (parent[x] != x) x = parent[x] = parent[parent[x]];
      return x;
    };

    std::vector<int> active_id((size_t)total_nodes, -1);
    std::vector<uint8_t> node_in_loop((size_t)total_nodes, 0);
    int num_active = 0;
    for (const auto& vp : verified) {
      for (const auto& m : vp.inliers) {
        const int u = offset[vp.a] + m.first;
        const int v = offset[vp.b] + m.second;
        if (active_id[u] < 0) active_id[u] = num_active++;
        if (active_id[v] < 0) active_id[v] = num_active++;
      }
    }

    // Conflict-guarded Union-Find: refuse any merge whose two tracks already share a keyframe.
    // Without this guard, dense LightGlue+ loop matches snowball distinct tracks together via
    // occasional transitive epipolar collisions, causing the 1-obs-per-KF check to wipe out
    // 40%+ of all 3D landmarks and laser-depth factors.
    const size_t n_words = (size_t)((M + 63) / 64);
    std::vector<uint64_t> kf_bits((size_t)num_active * n_words, 0ULL);
    std::vector<int> comp_size((size_t)total_nodes, 1);
    for (int i = 0; i < M; ++i) {
      const size_t wi = (size_t)(i >> 6);
      const uint64_t bit = 1ULL << (i & 63);
      for (int k = 0; k < kfs[i]->n_kp; ++k) {
        const int aid = active_id[offset[i] + k];
        if (aid >= 0) kf_bits[(size_t)aid * n_words + wi] = bit;
      }
    }

    // Merge cleanest short-baseline sequential links first, then loop closures by descending
    // PoseLib inlier count so strong geometric links win every tie deterministically.
    std::vector<size_t> pair_order(verified.size());
    std::iota(pair_order.begin(), pair_order.end(), 0);
    std::stable_sort(pair_order.begin(), pair_order.end(), [&](size_t a, size_t b) {
      if (verified[a].is_loop != verified[b].is_loop) return !verified[a].is_loop;
      return verified[a].inliers.size() > verified[b].inliers.size();
    });

    std::vector<float> node_score_sum((size_t)total_nodes, 0.0f);
    std::vector<int> node_score_cnt((size_t)total_nodes, 0);
    int conflict_merges_skipped = 0;
    for (size_t pi : pair_order) {
      const auto& vp = verified[pi];
      const bool vp_scored = (vp.inlier_scores.size() == vp.inliers.size());
      for (size_t mi = 0; mi < vp.inliers.size(); ++mi) {
        const auto& m = vp.inliers[mi];
        const int u = offset[vp.a] + m.first;
        const int v = offset[vp.b] + m.second;
        int ru = findRoot(u), rv = findRoot(v);
        if (ru != rv) {
          const uint64_t* bu = kf_bits.data() + (size_t)active_id[ru] * n_words;
          const uint64_t* bv = kf_bits.data() + (size_t)active_id[rv] * n_words;
          bool conflict = false;
          for (size_t w = 0; w < n_words; ++w) {
            if ((bu[w] & bv[w]) != 0ULL) {
              conflict = true;
              break;
            }
          }
          if (conflict) {
            ++conflict_merges_skipped;
            continue;
          }
          if (comp_size[ru] < comp_size[rv]) std::swap(ru, rv);
          parent[rv] = ru;
          comp_size[ru] += comp_size[rv];
          uint64_t* dst_b = kf_bits.data() + (size_t)active_id[ru] * n_words;
          const uint64_t* src_b = kf_bits.data() + (size_t)active_id[rv] * n_words;
          for (size_t w = 0; w < n_words; ++w) dst_b[w] |= src_b[w];
        }
        if (vp_scored) {
          const float sc = vp.inlier_scores[mi];
          if (std::isfinite(sc) && sc > 0.0f) {
            node_score_sum[(size_t)u] += sc;
            node_score_cnt[(size_t)u]++;
            node_score_sum[(size_t)v] += sc;
            node_score_cnt[(size_t)v]++;
          }
        }
        if (vp.is_loop) {
          node_in_loop[u] = 1;
          node_in_loop[v] = 1;
        }
      }
    }
    if (conflict_merges_skipped > 0) {
      GBALOG("Track Union-Find: guarded %d conflicting keyframe merges across %zu verified pairs",
             conflict_merges_skipped, verified.size());
    }

    struct RawCluster {
      std::vector<TrackObs> obs;
      bool spans_loop = false;
    };
    std::unordered_map<int, RawCluster> clusters;
    clusters.reserve((size_t)num_active / 3 + 64);
    for (int i = 0; i < M; ++i) {
      for (int k = 0; k < kfs[i]->n_kp; ++k) {
        const int node = offset[i] + k;
        if (active_id[node] < 0) continue;
        const int r = findRoot(node);
        auto& cl = clusters[r];
        const float avg_sc = (node_score_cnt[(size_t)node] > 0)
            ? (node_score_sum[(size_t)node] / float(node_score_cnt[(size_t)node]))
            : 1.0f;
        cl.obs.push_back({i, k, avg_sc});
        if (node_in_loop[node]) cl.spans_loop = true;
      }
    }

    // Prepare initial (R_cw, t_cw) for triangulation.
    std::vector<Eigen::Matrix3d> R_cw((size_t)M);
    std::vector<Eigen::Vector3d> t_cw((size_t)M);
    for (int i = 0; i < M; ++i) {
      R_cw[i] = kfs[i]->R_WC_init.transpose();
      t_cw[i] = -R_cw[i] * kfs[i]->p_CinW_init;
    }

    const int max_pts = effectiveMaxBaPoints(opt);
    std::vector<BaPoint> out;
    out.reserve(std::min<size_t>(clusters.size(), (size_t)max_pts * 2));
    for (auto& kv : clusters) {
      auto& obs = kv.second.obs;
      if (obs.size() < 2) continue;
      // Enforce at most 1 observation per keyframe (drop keyframes with duplicate conflicting matches).
      std::sort(obs.begin(), obs.end(),
                [](const TrackObs& a, const TrackObs& b) { return a.kf < b.kf; });
      std::vector<TrackObs> clean;
      clean.reserve(obs.size());
      for (size_t idx = 0; idx < obs.size(); ) {
        size_t end = idx + 1;
        while (end < obs.size() && obs[end].kf == obs[idx].kf) ++end;
        if (end == idx + 1) clean.push_back(obs[idx]);
        idx = end;
      }
      if (clean.size() < 2) continue;

      Eigen::Vector3d X;
      // Generous 18 px initial gate so loop-drifted tracks (20-40 mm before BA!) survive into Pass 1.
      if (!triangulateTrackRobust(kfs, cam, R_cw, t_cw, clean, 18.0, opt.min_tri_angle_deg, X)) {
        continue;
      }
      BaPoint bp;
      bp.X = X;
      bp.obs = std::move(clean);
      bp.valid = true;
      bp.spans_loop = kv.second.spans_loop;
      for (const auto& ob : bp.obs) {
        const Keyframe& kf = *kfs[ob.kf];
        if (kf.roi_active && ob.kp < (int)kf.in_roi.size() && kf.in_roi[ob.kp] != 0) {
          bp.in_roi = true;
        }
        if (ob.kp < (int)kf.laser_z_m.size() &&
            std::isfinite(kf.laser_z_m[ob.kp]) &&
            kf.laser_z_m[ob.kp] >= 0.06f && kf.laser_z_m[ob.kp] <= 2.50f) {
          bp.has_laser_depth = true;
        }
      }
      out.push_back(std::move(bp));
    }

    // Keep up to max_pts, prioritizing in_roi (3D Scan Box) and has_laser_depth tracks over
    // background clutter so object/laser landmarks are never evicted!
    if ((int)out.size() > max_pts) {
      auto rankScore = [](const BaPoint& p) -> int {
        int sc = (int)p.obs.size() * 10;
        if (p.in_roi) sc += 10000;
        if (p.has_laser_depth) sc += 8000;
        if (p.spans_loop) sc += 4000;
        return sc;
      };
      std::nth_element(
          out.begin(), out.begin() + max_pts, out.end(),
          [&](const BaPoint& a, const BaPoint& b) {
            return rankScore(a) > rankScore(b);
          });
      out.resize((size_t)max_pts);
    }
    return out;
  }

  /// Multi-view 960x720 photometric patch alignment (Option B):
  /// Uses Pass-1 6-DoF BA poses & 3D points to predict the exact local 2x2 fronto-parallel affine
  /// warp (including Brown-Conrady distortion Jacobian) from each track's sharpest central view
  /// `ref` to every covisible view `j`, then runs inverse-compositional ZNCC Gauss-Newton on a
  /// rotationally-invariant 37-px circular template to remove RaCo-C 384x288 detector quantization.
  static void refineTracksPhotometric(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      const std::vector<BaPoint>& points,
      std::vector<std::vector<float>>& work_un,
      std::vector<std::vector<uint8_t>>& work_refined,
      int& out_tracks_refined,
      int& out_obs_refined) {
    out_tracks_refined = 0;
    out_obs_refined = 0;
    const int M = (int)kfs.size();
    int kfs_with_patches = 0;
    for (int i = 0; i < M; ++i) {
      const Keyframe& kf = *kfs[i];
      if (kf.n_kp > 0 && kf.patch_scale > 0.5f && std::isfinite(kf.patch_scale) &&
          (int)kf.patches.size() >= kf.n_kp * kPatchArea &&
          (int)kf.patch_valid.size() >= kf.n_kp &&
          (int)kf.kp.size() >= kf.n_kp * 2) {
        ++kfs_with_patches;
      }
    }
    if (kfs_with_patches < 2) return;

    std::vector<Eigen::Vector3d> C_w((size_t)M);
    for (int i = 0; i < M; ++i) {
      C_w[i] = -R_cw[i].transpose() * t_cw[i];
    }

    struct CandObs {
      int kf;
      int kp;
      Eigen::Vector3d X_c;
      Eigen::Vector3d view_w;  // unit vector from X toward camera center C_w[kf]
      double reproj_err;
      double ref_score;
    };
    std::vector<CandObs> cands;
    cands.reserve(32);

    for (const auto& pt : points) {
      if (!pt.valid || !pt.X.allFinite() || pt.obs.size() < 2) continue;
      cands.clear();
      Eigen::Vector3d v_sum = Eigen::Vector3d::Zero();
      for (const auto& ob : pt.obs) {
        if (ob.kf < 0 || ob.kf >= M) continue;
        const Keyframe& kf = *kfs[ob.kf];
        if (ob.kp < 0 || ob.kp >= kf.n_kp) continue;
        if (kf.patch_scale <= 0.5f || !std::isfinite(kf.patch_scale)) continue;
        if ((int)kf.patch_valid.size() <= ob.kp || kf.patch_valid[ob.kp] == 0) continue;
        if ((int)kf.patches.size() < (ob.kp + 1) * kPatchArea) continue;
        if ((int)kf.kp.size() < (ob.kp + 1) * 2) continue;
        if ((int)work_un[ob.kf].size() < (ob.kp + 1) * 2) continue;

        const Eigen::Vector3d X_c = R_cw[ob.kf] * pt.X + t_cw[ob.kf];
        if (!X_c.allFinite() || X_c.z() < 0.06 || X_c.z() > 8.0) continue;
        const Eigen::Vector3d dv = C_w[ob.kf] - pt.X;
        const double dnorm = dv.norm();
        if (!std::isfinite(dnorm) || dnorm < 0.05) continue;
        const Eigen::Vector3d vw = dv / dnorm;
        const double x_n = X_c.x() / X_c.z();
        const double y_n = X_c.y() / X_c.z();
        const double rerr = std::hypot(
            cam.fx * (x_n - double(work_un[ob.kf][ob.kp * 2])),
            cam.fy * (y_n - double(work_un[ob.kf][ob.kp * 2 + 1])));
        if (!std::isfinite(rerr) || rerr > 4.0) continue;
        v_sum += vw;
        cands.push_back({ob.kf, ob.kp, X_c, vw, rerr, 0.0});
      }
      if (cands.size() < 2) continue;
      const double vs_norm = v_sum.norm();
      if (!std::isfinite(vs_norm) || vs_norm < 1e-6) continue;
      const Eigen::Vector3d n_w = v_sum / vs_norm;

      // Rank candidates closest to mean viewing direction with low Pass-1 reprojection error.
      for (auto& c : cands) {
        c.ref_score = c.view_w.dot(n_w) / (1.0 + 0.25 * c.reproj_err);
      }
      std::sort(cands.begin(), cands.end(),
                [](const CandObs& a, const CandObs& b) { return a.ref_score > b.ref_score; });

      int ref_slot = -1;
      PatchTemplate tpl;
      for (size_t ci = 0; ci < cands.size(); ++ci) {
        if (cands[ci].view_w.dot(n_w) < 0.5) continue;
        const Keyframe& kf_r = *kfs[cands[ci].kf];
        const uint8_t* p_ref = kf_r.patches.data() + (size_t)cands[ci].kp * kPatchArea;
        if (buildPatchTemplate(p_ref, tpl)) {
          ref_slot = (int)ci;
          break;
        }
      }
      if (ref_slot < 0) continue;

      const CandObs& ref = cands[(size_t)ref_slot];
      const Keyframe& kf_ref = *kfs[ref.kf];
      const double Z_ref = ref.X_c.z();
      const double x_ref = ref.X_c.x() / Z_ref;
      const double y_ref = ref.X_c.y() / Z_ref;
      if (x_ref * x_ref + y_ref * y_ref > 4.0) continue;

      // Fronto-parallel plane tangent basis in camera `ref` (m_ref points away from camera).
      const Eigen::Vector3d m_ref = -(R_cw[ref.kf] * n_w);
      const double D_ref = m_ref.dot(ref.X_c);
      if (!std::isfinite(D_ref) || D_ref <= 0.1 * ref.X_c.norm()) continue;
      Eigen::Matrix<double, 3, 2> dP_ref;
      dP_ref.col(0) = Eigen::Vector3d(Z_ref, 0.0, 0.0) - (Z_ref / D_ref) * m_ref.x() * ref.X_c;
      dP_ref.col(1) = Eigen::Vector3d(0.0, Z_ref, 0.0) - (Z_ref / D_ref) * m_ref.y() * ref.X_c;

      const Camera c_ref = cam.withFocusCorrection(kf_ref.cam0_fx_sc, kf_ref.cam0_fy_sc, kf_ref.cam0_dcx, kf_ref.cam0_dcy);
      const Eigen::Matrix2d Jd_ref = c_ref.distortJacobian(x_ref, y_ref);
      Eigen::Matrix2d K_hi_ref;
      K_hi_ref.row(0) = (c_ref.fx * double(kf_ref.patch_scale)) * Jd_ref.row(0);
      K_hi_ref.row(1) = (c_ref.fy * double(kf_ref.patch_scale)) * Jd_ref.row(1);
      const double det_kref = K_hi_ref.determinant();
      if (!std::isfinite(det_kref) || std::fabs(det_kref) < 1e-6) continue;
      const Eigen::Matrix2d K_hi_ref_inv = K_hi_ref.inverse();

      int track_hits = 0;
      bool track_verified = false;
      for (size_t ci = 0; ci < cands.size(); ++ci) {
        if ((int)ci == ref_slot) continue;
        const CandObs& tgt = cands[ci];
        if (tgt.view_w.dot(n_w) < 0.5) continue;
        if (ref.view_w.dot(tgt.view_w) < 0.707) continue;  // <= 45 deg view angle

        const Keyframe& kf_j = *kfs[tgt.kf];
        const double Z_j = tgt.X_c.z();
        const double x_j = tgt.X_c.x() / Z_j;
        const double y_j = tgt.X_c.y() / Z_j;
        if (x_j * x_j + y_j * y_j > 4.0) continue;

        const Eigen::Matrix3d R_j_ref = R_cw[tgt.kf] * R_cw[ref.kf].transpose();
        const Eigen::Matrix<double, 3, 2> dP_j = R_j_ref * dP_ref;
        const double iz_j = 1.0 / Z_j;
        Eigen::Matrix<double, 2, 3> J_proj_j;
        J_proj_j << iz_j, 0.0, -x_j * iz_j,
                    0.0, iz_j, -y_j * iz_j;
        const Eigen::Matrix2d H_norm = J_proj_j * dP_j;
        const Camera c_j = cam.withFocusCorrection(kf_j.cam0_fx_sc, kf_j.cam0_fy_sc, kf_j.cam0_dcx, kf_j.cam0_dcy);
        const Eigen::Matrix2d Jd_j = c_j.distortJacobian(x_j, y_j);
        Eigen::Matrix2d K_hi_j;
        K_hi_j.row(0) = (c_j.fx * double(kf_j.patch_scale)) * Jd_j.row(0);
        K_hi_j.row(1) = (c_j.fy * double(kf_j.patch_scale)) * Jd_j.row(1);
        const Eigen::Matrix2d A = K_hi_j * H_norm * K_hi_ref_inv;

        // Require orientation-preserving & well-conditioned local warp (0.55 <= sv <= 1.65).
        const double detA = A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0);
        if (!std::isfinite(detA) || detA <= 0.0) continue;
        const double s1 = A.squaredNorm();
        const double discA = std::sqrt(std::max(0.0, s1 * s1 - 4.0 * detA * detA));
        const double sv_max = std::sqrt(0.5 * (s1 + discA));
        const double sv_min = std::sqrt(std::max(0.0, 0.5 * (s1 - discA)));
        if (!std::isfinite(sv_max) || !std::isfinite(sv_min) ||
            sv_min < 0.55 || sv_max > 1.65) {
          continue;
        }

        const Eigen::Vector2d un_orig{static_cast<double>(work_un[tgt.kf][tgt.kp * 2]),
                                      static_cast<double>(work_un[tgt.kf][tgt.kp * 2 + 1])};
        const Eigen::Vector2d uv_proj = c_j.projectNormalized(x_j, y_j);
        const Eigen::Vector2d uv_orig = c_j.projectNormalized(un_orig.x(), un_orig.y());
        const Eigen::Vector2d delta_reproj = (uv_proj - uv_orig) * double(kf_j.patch_scale);

        const uint8_t* p_tgt = kf_j.patches.data() + (size_t)tgt.kp * kPatchArea;
        Eigen::Vector2d best_delta;
        double best_zncc = -1.0;
        double zncc0 = -1.0;
        if (!alignPatchPairZncc(tpl, p_tgt, A, delta_reproj, true, best_delta, best_zncc, zncc0)) {
          continue;
        }

        const double dnorm = best_delta.norm();
        if (dnorm < 0.01) {
          if (best_zncc >= 0.88) {
            work_refined[tgt.kf][tgt.kp] = 1u;
            track_verified = true;
          }
          continue;
        }
        if (best_zncc < zncc0 + 1e-4) continue;

        const double u0 = double(kf_j.kp[tgt.kp * 2]);
        const double v0 = double(kf_j.kp[tgt.kp * 2 + 1]);
        const double du640 = best_delta.x() / double(kf_j.patch_scale);
        const double dv640 = best_delta.y() / double(kf_j.patch_scale);
        const Eigen::Vector2d un_new =
            un_orig + (c_j.undistort(u0 + du640, v0 + dv640) - c_j.undistort(u0, v0));
        if (!un_new.allFinite()) continue;

        const double err_new = std::hypot(c_j.fx * (x_j - un_new.x()),
                                          c_j.fy * (y_j - un_new.y()));
        if (!std::isfinite(err_new) || err_new > std::max(3.5, tgt.reproj_err + 1.5)) continue;

        work_un[tgt.kf][tgt.kp * 2] = static_cast<float>(un_new.x());
        work_un[tgt.kf][tgt.kp * 2 + 1] = static_cast<float>(un_new.y());
        work_refined[tgt.kf][tgt.kp] = 1u;
        ++track_hits;
        ++out_obs_refined;
      }

      if (track_hits > 0 || track_verified) {
        work_refined[ref.kf][ref.kp] = 1u;
      }
      if (track_hits > 0) {
        ++out_tracks_refined;
      }
    }
  }

  /// Full-resolution UW (e.g. 960x720) multi-view photometric refinement & track completion:
  ///   1. Refines existing UW observations directly on full `uw_luma` (coarse-to-fine pull-in
  ///      up to ~5+ canonical px, zero 15x15 patch-edge clipping!).
  ///   2. Projects every converged Pass-1 3D point (prioritizing 2-view, ROI & laser tracks) into
  ///      ALL covisible selected KFs carrying `uw_luma` (<= 45 deg viewing angle, depth 0.08..2.5 m,
  ///      >= 12 px margin, not already in `pt.obs`), dispatches ONE batched GPU Vulkan / parallel
  ///      CPU ZNCC pass, re-triangulates `pt.X`, and appends verified (`zncc >= 0.82`, post-align
  ///      reprojection `< 2.5 px`) observations to `pt.obs`!
  static void refineAndCompleteUwTracksFullImage(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      std::vector<BaPoint>& points,
      std::vector<std::vector<float>>& work_un,
      std::vector<std::vector<uint8_t>>& work_refined,
      int num_threads,
      int& out_tracks_refined,
      int& out_obs_refined,
      int& out_obs_completed,
      bool& out_used_gpu) {
    out_tracks_refined = 0;
    out_obs_refined = 0;
    out_obs_completed = 0;
    out_used_gpu = false;

    const int M = (int)kfs.size();
    std::vector<ZnccImageView> images;
    std::vector<int> kf_to_img((size_t)M, -1);
    std::vector<Eigen::Vector3d> C_w((size_t)M, Eigen::Vector3d::Zero());
    std::vector<Camera> cam0_kf((size_t)M, cam);
    images.reserve((size_t)M);
    for (int i = 0; i < M; ++i) {
      C_w[i] = -R_cw[i].transpose() * t_cw[i];
      cam0_kf[i] = cam.withFocusCorrection(
          kfs[i]->cam0_fx_sc, kfs[i]->cam0_fy_sc, kfs[i]->cam0_dcx, kfs[i]->cam0_dcy);
      if (hasFullUwLuma(*kfs[i])) {
        kf_to_img[i] = (int)images.size();
        images.push_back(ZnccImageView{kfs[i]->uw_luma->data(), kfs[i]->uw_luma_w, kfs[i]->uw_luma_h});
      }
    }
    if (images.size() < 2) return;

    // Prioritize in_roi, laser-depth, foreground scan-range, 2-view, and loop-spanning tracks first.
    std::vector<int> pt_order;
    pt_order.reserve(points.size());
    for (int pi = 0; pi < (int)points.size(); ++pi) {
      if (points[pi].valid && points[pi].X.allFinite() && points[pi].obs.size() >= 2) {
        pt_order.push_back(pi);
      }
    }
    auto trackPrio = [&](int pi) -> int {
      const auto& p = points[pi];
      int sc = std::min(100, (int)p.obs.size());
      if (p.in_roi) sc += 10000;
      if (p.has_laser_depth) sc += 8000;
      if (!p.obs.empty() && p.obs[0].kf >= 0 && p.obs[0].kf < M) {
        if ((p.X - C_w[p.obs[0].kf]).squaredNorm() <= 1.44) sc += 4000;
      }
      if (p.obs.size() <= 3) sc += 5000;
      if (p.spans_loop) sc += 3000;
      return sc;
    };
    std::stable_sort(pt_order.begin(), pt_order.end(),
                     [&](int a, int b) { return trackPrio(a) > trackPrio(b); });

    struct TrackPlan {
      int pt_idx = -1;
      int ref_kf = -1;
      int ref_kp = -1;
      Eigen::Vector2d ref_un = Eigen::Vector2d::Zero();
      int job_begin = 0;
      int job_end = 0;
    };
    struct JobMeta {
      int track_slot = -1;
      int kf = -1;
      int kp = -1;            // existing kp index, or -1 for track completion
      bool is_completion = false;
      double orig_rerr = 0.0;
      double sc_j = 1.0;
    };

    // Generous job budget (larger when GPU Vulkan is available on Android).
    bool gpu_hint = false;
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)
    gpu_hint = VkComputeHub::instance().isAvailable();
#endif
    const int kMaxTotalJobs = gpu_hint ? 160000 : 80000;
    const int kMaxCompPerTrack = 16;

    std::vector<PatchTemplate> prebuilt_tpls;
    std::vector<ZnccBatchJob> jobs;
    std::vector<JobMeta> metas;
    std::vector<TrackPlan> plans;
    prebuilt_tpls.reserve(pt_order.size());
    jobs.reserve(std::min<size_t>(pt_order.size() * 8, (size_t)kMaxTotalJobs));
    metas.reserve(jobs.capacity());
    plans.reserve(pt_order.size());

    struct ExistCand {
      int kf;
      int kp;
      Eigen::Vector3d X_c;
      Eigen::Vector3d vw;
      double rerr;
      double ref_u;
      double ref_v;
      double ref_score;
    };
    std::vector<ExistCand> cands;
    cands.reserve(32);
    std::vector<uint8_t> kf_in_track((size_t)M, 0u);
    std::vector<int> comp_kfs;
    comp_kfs.reserve((size_t)M);

    for (int pi : pt_order) {
      if ((int)jobs.size() >= kMaxTotalJobs) break;
      const BaPoint& pt = points[pi];
      cands.clear();
      Eigen::Vector3d v_sum = Eigen::Vector3d::Zero();

      for (const auto& ob : pt.obs) {
        if (ob.kf < 0 || ob.kf >= M || kf_to_img[ob.kf] < 0) continue;
        if (ob.kp < 0 || ob.kp * 2 + 1 >= (int)work_un[ob.kf].size()) continue;
        const Keyframe& kf = *kfs[ob.kf];
        const Eigen::Vector3d X_c = R_cw[ob.kf] * pt.X + t_cw[ob.kf];
        if (!X_c.allFinite() || X_c.z() < 0.06 || X_c.z() > 8.0) continue;
        const Eigen::Vector3d dv = C_w[ob.kf] - pt.X;
        const double dnorm = dv.norm();
        if (!std::isfinite(dnorm) || dnorm < 0.05) continue;
        const Eigen::Vector3d vw = dv / dnorm;
        const double x_n = X_c.x() / X_c.z();
        const double y_n = X_c.y() / X_c.z();
        const double un_x = double(work_un[ob.kf][ob.kp * 2]);
        const double un_y = double(work_un[ob.kf][ob.kp * 2 + 1]);
        const double rerr = std::hypot(cam0_kf[ob.kf].fx * (x_n - un_x), cam0_kf[ob.kf].fy * (y_n - un_y));
        if (!std::isfinite(rerr) || rerr > 6.0) continue;

        const Eigen::Vector2d uv_obs = cam0_kf[ob.kf].projectNormalized(un_x, un_y);
        const double sc = double(kf.uw_luma_scale);
        const double u_hi = (uv_obs.x() + 0.5) * sc - 0.5;
        const double v_hi = (uv_obs.y() + 0.5) * sc - 0.5;
        v_sum += vw;
        cands.push_back({ob.kf, ob.kp, X_c, vw, rerr, u_hi, v_hi, 0.0});
      }
      if (cands.empty()) continue;
      const double vs_norm = v_sum.norm();
      if (!std::isfinite(vs_norm) || vs_norm < 1e-6) continue;
      const Eigen::Vector3d n_w = v_sum / vs_norm;

      for (auto& c : cands) {
        c.ref_score = c.vw.dot(n_w) / (1.0 + 0.25 * c.rerr);
      }
      std::sort(cands.begin(), cands.end(),
                [](const ExistCand& a, const ExistCand& b) { return a.ref_score > b.ref_score; });

      int ref_slot = -1;
      PatchTemplate tpl;
      for (size_t ci = 0; ci < cands.size(); ++ci) {
        if (cands[ci].vw.dot(n_w) < 0.5) continue;
        const Keyframe& kf_r = *kfs[cands[ci].kf];
        if (buildPatchTemplateFromImage(
                kf_r.uw_luma->data(), kf_r.uw_luma_w, kf_r.uw_luma_h,
                static_cast<float>(cands[ci].ref_u), static_cast<float>(cands[ci].ref_v),
                1.0f, tpl)) {
          ref_slot = (int)ci;
          break;
        }
      }
      if (ref_slot < 0) continue;

      const ExistCand& ref = cands[(size_t)ref_slot];
      const Keyframe& kf_ref = *kfs[ref.kf];
      const double Z_ref = ref.X_c.z();
      const double x_ref = ref.X_c.x() / Z_ref;
      const double y_ref = ref.X_c.y() / Z_ref;
      if (x_ref * x_ref + y_ref * y_ref > 4.0) continue;

      const Eigen::Vector3d m_ref = -(R_cw[ref.kf] * n_w);
      const double D_ref = m_ref.dot(ref.X_c);
      if (!std::isfinite(D_ref) || D_ref <= 0.1 * ref.X_c.norm()) continue;
      Eigen::Matrix<double, 3, 2> dP_ref;
      dP_ref.col(0) = Eigen::Vector3d(Z_ref, 0.0, 0.0) - (Z_ref / D_ref) * m_ref.x() * ref.X_c;
      dP_ref.col(1) = Eigen::Vector3d(0.0, Z_ref, 0.0) - (Z_ref / D_ref) * m_ref.y() * ref.X_c;

      const Eigen::Matrix2d Jd_ref = cam0_kf[ref.kf].distortJacobian(x_ref, y_ref);
      Eigen::Matrix2d K_hi_ref;
      K_hi_ref.row(0) = (cam0_kf[ref.kf].fx * double(kf_ref.uw_luma_scale)) * Jd_ref.row(0);
      K_hi_ref.row(1) = (cam0_kf[ref.kf].fy * double(kf_ref.uw_luma_scale)) * Jd_ref.row(1);
      const double det_kref = K_hi_ref.determinant();
      if (!std::isfinite(det_kref) || std::fabs(det_kref) < 1e-6) continue;
      const Eigen::Matrix2d K_hi_ref_inv = K_hi_ref.inverse();

      auto computeLocalWarp = [&](int tgt_kf, const Eigen::Vector3d& X_c_j, Eigen::Matrix2d& out_A) -> bool {
        const double Z_j = X_c_j.z();
        const double x_j = X_c_j.x() / Z_j;
        const double y_j = X_c_j.y() / Z_j;
        if (x_j * x_j + y_j * y_j > 4.0) return false;
        const Keyframe& kf_j = *kfs[tgt_kf];
        const Eigen::Matrix3d R_j_ref = R_cw[tgt_kf] * R_cw[ref.kf].transpose();
        const Eigen::Matrix<double, 3, 2> dP_j = R_j_ref * dP_ref;
        const double iz_j = 1.0 / Z_j;
        Eigen::Matrix<double, 2, 3> J_proj_j;
        J_proj_j << iz_j, 0.0, -x_j * iz_j,
                    0.0, iz_j, -y_j * iz_j;
        const Eigen::Matrix2d H_norm = J_proj_j * dP_j;
        const Eigen::Matrix2d Jd_j = cam0_kf[tgt_kf].distortJacobian(x_j, y_j);
        Eigen::Matrix2d K_hi_j;
        K_hi_j.row(0) = (cam0_kf[tgt_kf].fx * double(kf_j.uw_luma_scale)) * Jd_j.row(0);
        K_hi_j.row(1) = (cam0_kf[tgt_kf].fy * double(kf_j.uw_luma_scale)) * Jd_j.row(1);
        out_A = K_hi_j * H_norm * K_hi_ref_inv;
        const double detA = out_A(0, 0) * out_A(1, 1) - out_A(0, 1) * out_A(1, 0);
        if (!std::isfinite(detA) || detA <= 0.0) return false;
        const double s1 = out_A.squaredNorm();
        const double discA = std::sqrt(std::max(0.0, s1 * s1 - 4.0 * detA * detA));
        const double sv_max = std::sqrt(0.5 * (s1 + discA));
        const double sv_min = std::sqrt(std::max(0.0, 0.5 * (s1 - discA)));
        return std::isfinite(sv_max) && std::isfinite(sv_min) && sv_min >= 0.55 && sv_max <= 1.65;
      };

      const int tpl_id = (int)prebuilt_tpls.size();
      const int track_slot = (int)plans.size();
      const int j_begin = (int)jobs.size();

      // Mark KFs already observing this track.
      for (const auto& ob : pt.obs) {
        if (ob.kf >= 0 && ob.kf < M) kf_in_track[ob.kf] = 1u;
      }

      // A1: Refine all existing observations on full `uw_luma` (coarse-to-fine, zero 15x15 edge clipping!).
      for (size_t ci = 0; ci < cands.size(); ++ci) {
        if ((int)ci == ref_slot) continue;
        if ((int)jobs.size() >= kMaxTotalJobs) break;
        const ExistCand& tgt = cands[ci];
        if (tgt.vw.dot(n_w) < 0.5) continue;
        if (ref.vw.dot(tgt.vw) < 0.707) continue;  // <= 45 deg
        Eigen::Matrix2d A;
        if (!computeLocalWarp(tgt.kf, tgt.X_c, A)) continue;

        const Keyframe& kf_j = *kfs[tgt.kf];
        const double sc_j = double(kf_j.uw_luma_scale);
        const Eigen::Vector2d uv_proj = cam0_kf[tgt.kf].projectNormalized(tgt.X_c.x() / tgt.X_c.z(),
                                                              tgt.X_c.y() / tgt.X_c.z());
        const double tgt_u = (uv_proj.x() + 0.5) * sc_j - 0.5;
        const double tgt_v = (uv_proj.y() + 0.5) * sc_j - 0.5;
        if (!std::isfinite(tgt_u) || !std::isfinite(tgt_v) ||
            tgt_u < 6.0 || tgt_u > double(kf_j.uw_luma_w - 7) ||
            tgt_v < 6.0 || tgt_v > double(kf_j.uw_luma_h - 7)) {
          continue;
        }
        const float max_sh = std::clamp(5.5f * float(sc_j), 5.0f, 9.0f);
        ZnccBatchJob jb;
        jb.ref_img_idx = kf_to_img[ref.kf];
        jb.tgt_img_idx = kf_to_img[tgt.kf];
        jb.ref_u = static_cast<float>(ref.ref_u);
        jb.ref_v = static_cast<float>(ref.ref_v);
        jb.tgt_u = static_cast<float>(tgt_u);
        jb.tgt_v = static_cast<float>(tgt_v);
        jb.a00 = static_cast<float>(A(0, 0));
        jb.a01 = static_cast<float>(A(0, 1));
        jb.a10 = static_cast<float>(A(1, 0));
        jb.a11 = static_cast<float>(A(1, 1));
        jb.max_shift_px = max_sh;
        jb.min_zncc = 0.82f;
        jb.tpl_scale = 1.0f;
        jb.tpl_id = tpl_id;
        jobs.push_back(jb);
        metas.push_back(JobMeta{track_slot, tgt.kf, tgt.kp, false, tgt.rerr, sc_j});
      }

      // A2: Track completion into ALL covisible selected KFs not already in `pt.obs`
      // (viewing angle <= 45 deg of ref, depth 0.08..2.5 m, >= 12 px inside image).
      comp_kfs.clear();
      for (int k = 0; k < M; ++k) {
        if (kf_in_track[k] || kf_to_img[k] < 0) continue;
        const Eigen::Vector3d X_c = R_cw[k] * pt.X + t_cw[k];
        if (!X_c.allFinite() || X_c.z() < 0.08 || X_c.z() > 2.5) continue;
        const Eigen::Vector3d dv = C_w[k] - pt.X;
        const double dnorm = dv.norm();
        if (!std::isfinite(dnorm) || dnorm < 0.05) continue;
        const Eigen::Vector3d vw = dv / dnorm;
        if (vw.dot(n_w) < 0.5 || ref.vw.dot(vw) < 0.707) continue;  // <= 45 deg

        const Keyframe& kf_j = *kfs[k];
        const double x_j = X_c.x() / X_c.z();
        const double y_j = X_c.y() / X_c.z();
        if (x_j * x_j + y_j * y_j > 4.0) continue;
        const Eigen::Vector2d uv_proj = cam0_kf[k].projectNormalized(x_j, y_j);
        const double sc_j = double(kf_j.uw_luma_scale);
        const double tgt_u = (uv_proj.x() + 0.5) * sc_j - 0.5;
        const double tgt_v = (uv_proj.y() + 0.5) * sc_j - 0.5;
        if (!std::isfinite(tgt_u) || !std::isfinite(tgt_v) ||
            tgt_u < 12.0 || tgt_u > double(kf_j.uw_luma_w - 13) ||
            tgt_v < 12.0 || tgt_v > double(kf_j.uw_luma_h - 13)) {
          continue;
        }
        comp_kfs.push_back(k);
      }

      if ((int)comp_kfs.size() > kMaxCompPerTrack) {
        // Uniformly subsample across KF indices to maximize multi-view parallax coverage.
        std::vector<int> sub;
        sub.reserve((size_t)kMaxCompPerTrack);
        for (int s = 0; s < kMaxCompPerTrack; ++s) {
          const size_t idx = (size_t)((s * (int)comp_kfs.size()) / kMaxCompPerTrack);
          sub.push_back(comp_kfs[idx]);
        }
        comp_kfs.swap(sub);
      }

      for (int k : comp_kfs) {
        if ((int)jobs.size() >= kMaxTotalJobs) break;
        const Eigen::Vector3d X_c = R_cw[k] * pt.X + t_cw[k];
        Eigen::Matrix2d A;
        if (!computeLocalWarp(k, X_c, A)) continue;
        const Keyframe& kf_j = *kfs[k];
        const double sc_j = double(kf_j.uw_luma_scale);
        const Eigen::Vector2d uv_proj = cam0_kf[k].projectNormalized(X_c.x() / X_c.z(), X_c.y() / X_c.z());
        const double tgt_u = (uv_proj.x() + 0.5) * sc_j - 0.5;
        const double tgt_v = (uv_proj.y() + 0.5) * sc_j - 0.5;
        const float max_sh = std::clamp(5.5f * float(sc_j), 5.0f, 9.0f);
        ZnccBatchJob jb;
        jb.ref_img_idx = kf_to_img[ref.kf];
        jb.tgt_img_idx = kf_to_img[k];
        jb.ref_u = static_cast<float>(ref.ref_u);
        jb.ref_v = static_cast<float>(ref.ref_v);
        jb.tgt_u = static_cast<float>(tgt_u);
        jb.tgt_v = static_cast<float>(tgt_v);
        jb.a00 = static_cast<float>(A(0, 0));
        jb.a01 = static_cast<float>(A(0, 1));
        jb.a10 = static_cast<float>(A(1, 0));
        jb.a11 = static_cast<float>(A(1, 1));
        jb.max_shift_px = max_sh;
        jb.min_zncc = 0.82f;
        jb.tpl_scale = 1.0f;
        jb.tpl_id = tpl_id;
        jobs.push_back(jb);
        metas.push_back(JobMeta{track_slot, k, -1, true, 0.0, sc_j});
      }

      for (const auto& ob : pt.obs) {
        if (ob.kf >= 0 && ob.kf < M) kf_in_track[ob.kf] = 0u;
      }

      if ((int)jobs.size() > j_begin) {
        prebuilt_tpls.push_back(tpl);
        TrackPlan tp;
        tp.pt_idx = pi;
        tp.ref_kf = ref.kf;
        tp.ref_kp = ref.kp;
        tp.ref_un = Eigen::Vector2d(double(work_un[ref.kf][ref.kp * 2]),
                                    double(work_un[ref.kf][ref.kp * 2 + 1]));
        tp.job_begin = j_begin;
        tp.job_end = (int)jobs.size();
        plans.push_back(tp);
      }
    }

    if (jobs.empty()) return;

    std::vector<ZnccBatchResult> results;
    runZnccBatch(images, jobs, &prebuilt_tpls, num_threads, results, out_used_gpu);

    struct AlignedHit {
      int job_idx;
      Eigen::Vector2d un_meas;
      double zncc;
    };
    std::vector<AlignedHit> hits;
    hits.reserve(32);

    for (const auto& tp : plans) {
      BaPoint& pt = points[tp.pt_idx];
      hits.clear();
      bool has_completion_hit = false;
      for (int ji = tp.job_begin; ji < tp.job_end; ++ji) {
        const auto& r = results[(size_t)ji];
        if (!r.valid || !std::isfinite(r.du) || !std::isfinite(r.dv) || r.zncc < 0.82f) continue;
        const auto& jb = jobs[(size_t)ji];
        const auto& jm = metas[(size_t)ji];
        const double u_hi = double(jb.tgt_u) + double(r.du);
        const double v_hi = double(jb.tgt_v) + double(r.dv);
        const double u640 = (u_hi + 0.5) / jm.sc_j - 0.5;
        const double v640 = (v_hi + 0.5) / jm.sc_j - 0.5;
        const Eigen::Vector2d un_meas = cam0_kf[jm.kf].undistort(u640, v640);
        if (!un_meas.allFinite()) continue;
        hits.push_back({ji, un_meas, double(r.zncc)});
        if (jm.is_completion) has_completion_hit = true;
      }
      if (hits.empty()) continue;

      // Re-triangulate `X_check` across (ref + all high-ZNCC aligned hits) via widest-baseline
      // two-view DLT initialization + 5-iter Huber 3x3 GN so 2-view depth-drifted points snap
      // immediately to the true 3D surface before gating post-align reprojection < 2.5 px!
      Eigen::Vector3d X_check = pt.X;
      if (has_completion_hit || hits.size() >= 2) {
        auto scoreCandX = [&](const Eigen::Vector3d& Xc) -> double {
          double sc = 0.0;
          auto addOne = [&](int kf_idx, const Eigen::Vector2d& un_obs) {
            const Eigen::Vector3d xc = R_cw[kf_idx] * Xc + t_cw[kf_idx];
            if (xc.z() <= 0.05) { sc += 50.0; return; }
            const double e = std::hypot(cam0_kf[kf_idx].fx * (xc.x() / xc.z() - un_obs.x()),
                                        cam0_kf[kf_idx].fy * (xc.y() / xc.z() - un_obs.y()));
            sc += huberCost(e, 2.5);
          };
          addOne(tp.ref_kf, tp.ref_un);
          for (const auto& h : hits) addOne(metas[(size_t)h.job_idx].kf, h.un_meas);
          return sc;
        };

        Eigen::Vector3d X_gn = pt.X;
        double best_sc = scoreCandX(X_gn);
        int best_far = -1;
        double best_base = 0.0;
        for (size_t hi = 0; hi < hits.size(); ++hi) {
          const double b = (C_w[metas[(size_t)hits[hi].job_idx].kf] - C_w[tp.ref_kf]).norm();
          if (b > best_base) { best_base = b; best_far = (int)hi; }
        }
        if (best_far >= 0 && best_base > 1e-3) {
          const int fkf = metas[(size_t)hits[(size_t)best_far].job_idx].kf;
          Eigen::Vector3d X_dlt;
          if (triangulateTwoView(R_cw[tp.ref_kf], t_cw[tp.ref_kf], tp.ref_un,
                                 R_cw[fkf], t_cw[fkf], hits[(size_t)best_far].un_meas, X_dlt)) {
            const double dlt_sc = scoreCandX(X_dlt);
            if (std::isfinite(dlt_sc) && dlt_sc < best_sc) {
              X_gn = X_dlt;
              best_sc = dlt_sc;
            }
          }
        }

        bool gn_ok = true;
        for (int gn = 0; gn < 5; ++gn) {
          Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
          Eigen::Vector3d g = Eigen::Vector3d::Zero();
          auto accumObs = [&](int kf_idx, const Eigen::Vector2d& un_obs) {
            const Eigen::Vector3d xc = R_cw[kf_idx] * X_gn + t_cw[kf_idx];
            if (xc.z() <= 0.05) return;
            const double iz = 1.0 / xc.z();
            const double xn = xc.x() * iz;
            const double yn = xc.y() * iz;
            const Eigen::Vector2d res2(cam0_kf[kf_idx].fx * (xn - un_obs.x()), cam0_kf[kf_idx].fy * (yn - un_obs.y()));
            const double wh = huberWeight(res2.norm(), 2.5);
            Eigen::Matrix<double, 2, 3> Jp;
            Jp << cam0_kf[kf_idx].fx * iz, 0.0, -cam0_kf[kf_idx].fx * xn * iz,
                  0.0, cam0_kf[kf_idx].fy * iz, -cam0_kf[kf_idx].fy * yn * iz;
            const Eigen::Matrix<double, 2, 3> J = Jp * R_cw[kf_idx];
            H.noalias() += wh * (J.transpose() * J);
            g.noalias() += wh * (J.transpose() * res2);
          };
          accumObs(tp.ref_kf, tp.ref_un);
          for (const auto& h : hits) {
            accumObs(metas[(size_t)h.job_idx].kf, h.un_meas);
          }
          H.diagonal().array() += 1e-6;
          const Eigen::Vector3d dX = H.ldlt().solve(-g);
          if (!dX.allFinite() || dX.norm() > 0.25) {
            gn_ok = false;
            break;
          }
          X_gn += dX;
          if (dX.norm() < 1e-6) break;
        }
        if (gn_ok && X_gn.allFinite()) {
          const Eigen::Vector3d xc_ref = R_cw[tp.ref_kf] * X_gn + t_cw[tp.ref_kf];
          if (xc_ref.z() >= 0.06 && xc_ref.z() <= 8.0) {
            const double ref_err = std::hypot(
                cam0_kf[tp.ref_kf].fx * (xc_ref.x() / xc_ref.z() - tp.ref_un.x()),
                cam0_kf[tp.ref_kf].fy * (xc_ref.y() / xc_ref.z() - tp.ref_un.y()));
            if (std::isfinite(ref_err) && ref_err <= 2.5) {
              X_check = X_gn;
            }
          }
        }
      }

      int track_hits = 0;
      int track_comp = 0;
      for (const auto& h : hits) {
        const auto& jm = metas[(size_t)h.job_idx];
        const Eigen::Vector3d xc = R_cw[jm.kf] * X_check + t_cw[jm.kf];
        if (!xc.allFinite() || xc.z() < 0.06 || xc.z() > 8.0) continue;
        const double err_new = std::hypot(
            cam0_kf[jm.kf].fx * (xc.x() / xc.z() - h.un_meas.x()),
            cam0_kf[jm.kf].fy * (xc.y() / xc.z() - h.un_meas.y()));
        if (!std::isfinite(err_new)) continue;

        if (jm.is_completion) {
          if (xc.z() < 0.08 || xc.z() > 2.5 || err_new >= 2.5) continue;
          const int new_kp = (int)(work_un[jm.kf].size() / 2);
          work_un[jm.kf].push_back(static_cast<float>(h.un_meas.x()));
          work_un[jm.kf].push_back(static_cast<float>(h.un_meas.y()));
          work_refined[jm.kf].push_back(1u);
          pt.obs.push_back(TrackObs{jm.kf, new_kp});
          ++track_comp;
          ++out_obs_completed;
          ++track_hits;
        } else {
          if (err_new > std::max(3.5, jm.orig_rerr + 1.5)) continue;
          work_un[jm.kf][jm.kp * 2] = static_cast<float>(h.un_meas.x());
          work_un[jm.kf][jm.kp * 2 + 1] = static_cast<float>(h.un_meas.y());
          work_refined[jm.kf][jm.kp] = 1u;
          ++out_obs_refined;
          ++track_hits;
        }
      }

      if (track_hits > 0) {
        work_refined[tp.ref_kf][tp.ref_kp] = 1u;
        ++out_tracks_refined;
        if (track_comp > 0) {
          // Keep newly triangulated multi-view 3D position as Pass-2 starting point.
          pt.X = X_check;
        }
      }
    }
  }

  /// Builds independent multi-view high-resolution Wide (1920x1440, cam1) photometric 3D tracks
  /// seeded from Pass-1 Ultrawide tracks. Uses exact per-KF async stereo extrinsics `(wide_R_10,
  /// wide_t_10)` + per-frame focus-breathing intrinsics + 2x2 local homography affine ZNCC, then
  /// triangulates each Wide track purely from its Wide rays and gates the batch against extrinsic
  /// miscalibration before Pass 2 couples them onto the shared 6-DoF camera trajectory.
  static void buildWidePhotometricTracks(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam0,
      const Camera& cam1,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      const std::vector<BaPoint>& points,
      int max_wide_pts,
      std::vector<WideBaPoint>& out_wide_points) {
    out_wide_points.clear();
    if (kfs.size() < 2 || max_wide_pts <= 0 || cam1.fx <= 10.0 || cam1.fy <= 10.0) return;
    const double focal_ratio = std::clamp(cam1.fx / std::max(100.0, cam0.fx), 1.0, 2.5);

    const int M = (int)kfs.size();
    std::vector<Eigen::Matrix3d> R_1w((size_t)M, Eigen::Matrix3d::Identity());
    std::vector<Eigen::Vector3d> t_1w((size_t)M, Eigen::Vector3d::Zero());
    std::vector<Eigen::Vector3d> C1_w((size_t)M, Eigen::Vector3d::Zero());
    std::vector<Camera> cam1_kf((size_t)M, cam1);
    std::vector<uint8_t> kf_has_wide((size_t)M, 0);
    int wide_kf_cnt = 0;
    for (int i = 0; i < M; ++i) {
      const Keyframe& kf = *kfs[i];
      if (!kf.has_wide || !std::isfinite(kf.wide_patch_scale) || kf.wide_patch_scale < 1.5f) continue;
      if (kf.wide_patches.empty() || kf.wide_seed_uv.empty() ||
          (int)kf.wide_patch_idx.size() < kf.n_kp) continue;
      if (!kf.wide_R_10.allFinite() || !kf.wide_t_10.allFinite()) continue;
      const Eigen::Matrix3d r1w = kf.wide_R_10 * R_cw[i];
      const Eigen::Vector3d t1w = kf.wide_R_10 * t_cw[i] + kf.wide_t_10;
      if (!r1w.allFinite() || !t1w.allFinite()) continue;
      R_1w[i] = r1w;
      t_1w[i] = t1w;
      C1_w[i] = -r1w.transpose() * t1w;
      cam1_kf[i] = cam1.withFocusCorrection(kf.wide_fx_sc, kf.wide_fy_sc, kf.wide_dcx, kf.wide_dcy);
      kf_has_wide[i] = 1;
      ++wide_kf_cnt;
    }
    if (wide_kf_cnt < 2) return;

    struct WideCand {
      int kf = -1;
      int kp = -1;
      int wi = -1;
      bool in_roi = false;
      Eigen::Vector3d X_c1 = Eigen::Vector3d::Zero();
      Eigen::Vector3d view_w = Eigen::Vector3d::Zero();
      Eigen::Vector2d uv1_proj = Eigen::Vector2d::Zero();
      Eigen::Vector2d uv1_seed = Eigen::Vector2d::Zero();
      Eigen::Vector2d center_hi = Eigen::Vector2d::Zero();
      double ref_score = 0.0;
    };

    struct AlignedObs {
      int kf = -1;
      Eigen::Vector2d un1 = Eigen::Vector2d::Zero();
      bool in_roi = false;
      double zncc = 1.0;
      double shift_640 = 0.0;
      bool is_ref = false;
    };

    std::vector<WideBaPoint> cand_tracks;
    cand_tracks.reserve(std::min((int)points.size(), max_wide_pts));
    std::vector<double> tri_rms_list;
    std::vector<double> cross_shift_list;
    std::vector<double> dx_m_list;
    tri_rms_list.reserve(1024);
    cross_shift_list.reserve(2048);
    dx_m_list.reserve(1024);

    std::vector<WideCand> cands;
    std::vector<AlignedObs> aligned;
    cands.reserve(24);
    aligned.reserve(24);

    constexpr double kMaxWideShiftHiPx = 5.5; // ~1.83 canonical 640-scale px at 1920x1440 (3x)
    constexpr double kMinWideZncc = 0.78;     // tolerates shallow-DOF f/1.8 focus spread at 13-25 cm

    for (int pt_idx = 0; pt_idx < (int)points.size(); ++pt_idx) {
      const auto& pt = points[pt_idx];
      if ((int)cand_tracks.size() >= max_wide_pts) break;
      if (!pt.valid || !pt.X.allFinite() || pt.obs.size() < 2) continue;

      cands.clear();
      Eigen::Vector3d n_sum = Eigen::Vector3d::Zero();
      for (const auto& ob : pt.obs) {
        if (ob.kf < 0 || ob.kf >= M || !kf_has_wide[ob.kf]) continue;
        const Keyframe& kf = *kfs[ob.kf];
        if (ob.kp < 0 || ob.kp >= (int)kf.wide_patch_idx.size()) continue;
        const int wi = (int)kf.wide_patch_idx[ob.kp];
        if (wi < 0) continue;
        if ((size_t)(wi + 1) * kWidePatchArea > kf.wide_patches.size() ||
            (size_t)(wi + 1) * 2 > kf.wide_seed_uv.size()) continue;

        const Eigen::Vector3d X_c1 = R_1w[ob.kf] * pt.X + t_1w[ob.kf];
        if (!X_c1.allFinite() || X_c1.z() < 0.08 || X_c1.z() > 3.5) continue;
        const double x1 = X_c1.x() / X_c1.z();
        const double y1 = X_c1.y() / X_c1.z();
        if (x1 * x1 + y1 * y1 > 2.25) continue;

        const Camera& c1 = cam1_kf[ob.kf];
        const Eigen::Vector2d uv1_proj = c1.projectNormalized(x1, y1);
        const Eigen::Vector2d uv1_seed(double(kf.wide_seed_uv[(size_t)wi * 2]),
                                       double(kf.wide_seed_uv[(size_t)wi * 2 + 1]));
        const double sc = double(kf.wide_patch_scale);
        const Eigen::Vector2d center_hi(
            double(kWidePatchRadius) + (uv1_proj.x() - uv1_seed.x()) * sc,
            double(kWidePatchRadius) + (uv1_proj.y() - uv1_seed.y()) * sc);
        // Allow up to +-8.5 hi-res px (~2.8 canonical Wide px at 3x) for target candidates so
        // close-range Pass-1 residuals don't drop valid patches; ref selection still requires [4.05..15.95].
        if (!center_hi.allFinite() ||
            std::fabs(center_hi.x() - double(kWidePatchRadius)) > 8.5 ||
            std::fabs(center_hi.y() - double(kWidePatchRadius)) > 8.5) {
          continue;
        }

        const Eigen::Vector3d dv = C1_w[ob.kf] - pt.X;
        const double dnorm = dv.norm();
        if (!std::isfinite(dnorm) || dnorm < 0.05) continue;
        const Eigen::Vector3d vw = dv / dnorm;
        n_sum += vw;

        const double seed_dist_hi = (center_hi - Eigen::Vector2d(kWidePatchRadius, kWidePatchRadius)).norm();
        const bool in_roi = kf.roi_active && ob.kp < (int)kf.in_roi.size() && kf.in_roi[ob.kp] != 0;
        WideCand wc;
        wc.kf = ob.kf;
        wc.kp = ob.kp;
        wc.wi = wi;
        wc.in_roi = in_roi;
        wc.X_c1 = X_c1;
        wc.view_w = vw;
        wc.uv1_proj = uv1_proj;
        wc.uv1_seed = uv1_seed;
        wc.center_hi = center_hi;
        wc.ref_score = 1.0 / (X_c1.z() * (1.0 + 0.12 * seed_dist_hi));
        cands.push_back(wc);
      }
      if (cands.size() < 2) continue;

      const double nlen = n_sum.norm();
      if (!std::isfinite(nlen) || nlen < 1e-4) continue;
      const Eigen::Vector3d n_w = n_sum / nlen;

      for (auto& c : cands) {
        c.ref_score *= std::max(0.1, c.view_w.dot(n_w));
      }
      std::sort(cands.begin(), cands.end(),
                [](const WideCand& a, const WideCand& b) { return a.ref_score > b.ref_score; });

      int ref_slot = -1;
      PatchTemplate tpl;
      for (size_t ci = 0; ci < cands.size(); ++ci) {
        if (cands[ci].view_w.dot(n_w) < 0.5) continue;
        if (cands[ci].center_hi.x() < 4.05 || cands[ci].center_hi.x() > double(kWidePatchSize) - 5.05 ||
            cands[ci].center_hi.y() < 4.05 || cands[ci].center_hi.y() > double(kWidePatchSize) - 5.05) {
          continue;
        }
        const Keyframe& kf_r = *kfs[cands[ci].kf];
        const uint8_t* p_ref = kf_r.wide_patches.data() + (size_t)cands[ci].wi * kWidePatchArea;
        if (buildPatchTemplateAt(p_ref, kWidePatchSize,
                                 cands[ci].center_hi.x(), cands[ci].center_hi.y(), tpl)) {
          ref_slot = (int)ci;
          break;
        }
      }
      if (ref_slot < 0) continue;

      const WideCand& ref = cands[(size_t)ref_slot];
      const Keyframe& kf_ref = *kfs[ref.kf];
      const Camera& c1_ref = cam1_kf[ref.kf];
      const double Z_ref = ref.X_c1.z();
      const double x_ref = ref.X_c1.x() / Z_ref;
      const double y_ref = ref.X_c1.y() / Z_ref;

      const Eigen::Vector3d m_ref = -(R_1w[ref.kf] * n_w);
      const double D_ref = m_ref.dot(ref.X_c1);
      if (!std::isfinite(D_ref) || D_ref <= 0.1 * ref.X_c1.norm()) continue;
      Eigen::Matrix<double, 3, 2> dP_ref;
      dP_ref.col(0) = Eigen::Vector3d(Z_ref, 0.0, 0.0) - (Z_ref / D_ref) * m_ref.x() * ref.X_c1;
      dP_ref.col(1) = Eigen::Vector3d(0.0, Z_ref, 0.0) - (Z_ref / D_ref) * m_ref.y() * ref.X_c1;

      const Eigen::Matrix2d Jd_ref = c1_ref.distortJacobian(x_ref, y_ref);
      Eigen::Matrix2d K_hi_ref;
      K_hi_ref.row(0) = (c1_ref.fx * double(kf_ref.wide_patch_scale)) * Jd_ref.row(0);
      K_hi_ref.row(1) = (c1_ref.fy * double(kf_ref.wide_patch_scale)) * Jd_ref.row(1);
      const double det_kref = K_hi_ref.determinant();
      if (!std::isfinite(det_kref) || std::fabs(det_kref) < 1e-6) continue;
      const Eigen::Matrix2d K_hi_ref_inv = K_hi_ref.inverse();

      aligned.clear();
      aligned.push_back({ref.kf, Eigen::Vector2d(x_ref, y_ref), ref.in_roi, 1.0, 0.0, true});

      for (size_t ci = 0; ci < cands.size(); ++ci) {
        if ((int)ci == ref_slot) continue;
        const WideCand& tgt = cands[ci];
        if (tgt.view_w.dot(n_w) < 0.5) continue;
        if (ref.view_w.dot(tgt.view_w) < 0.707) continue;  // <= 45 deg view angle

        const Keyframe& kf_j = *kfs[tgt.kf];
        const Camera& c1_j = cam1_kf[tgt.kf];
        const double Z_j = tgt.X_c1.z();
        const double x_j = tgt.X_c1.x() / Z_j;
        const double y_j = tgt.X_c1.y() / Z_j;

        const Eigen::Matrix3d R_j_ref = R_1w[tgt.kf] * R_1w[ref.kf].transpose();
        const Eigen::Matrix<double, 3, 2> dP_j = R_j_ref * dP_ref;
        const double iz_j = 1.0 / Z_j;
        Eigen::Matrix<double, 2, 3> J_proj_j;
        J_proj_j << iz_j, 0.0, -x_j * iz_j,
                    0.0, iz_j, -y_j * iz_j;
        const Eigen::Matrix2d H_norm = J_proj_j * dP_j;
        const Eigen::Matrix2d Jd_j = c1_j.distortJacobian(x_j, y_j);
        Eigen::Matrix2d K_hi_j;
        K_hi_j.row(0) = (c1_j.fx * double(kf_j.wide_patch_scale)) * Jd_j.row(0);
        K_hi_j.row(1) = (c1_j.fy * double(kf_j.wide_patch_scale)) * Jd_j.row(1);
        const Eigen::Matrix2d A = K_hi_j * H_norm * K_hi_ref_inv;

        const double detA = A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0);
        if (!std::isfinite(detA) || detA <= 0.0) continue;
        const double s1 = A.squaredNorm();
        const double discA = std::sqrt(std::max(0.0, s1 * s1 - 4.0 * detA * detA));
        const double sv_max = std::sqrt(0.5 * (s1 + discA));
        const double sv_min = std::sqrt(std::max(0.0, 0.5 * (s1 - discA)));
        if (!std::isfinite(sv_max) || !std::isfinite(sv_min) ||
            sv_min < 0.55 || sv_max > 1.65) {
          continue;
        }

        const uint8_t* p_tgt = kf_j.wide_patches.data() + (size_t)tgt.wi * kWidePatchArea;
        const Eigen::Vector2d c_t_seed_raw =
            Eigen::Vector2d(double(kWidePatchRadius), double(kWidePatchRadius)) +
            A * (ref.center_hi - Eigen::Vector2d(double(kWidePatchRadius), double(kWidePatchRadius)));
        const Eigen::Vector2d c_t_seed(
            std::clamp(c_t_seed_raw.x(), 5.0, double(kWidePatchSize) - 6.0),
            std::clamp(c_t_seed_raw.y(), 5.0, double(kWidePatchSize) - 6.0));
        const bool proj_in_patch =
            tgt.center_hi.x() >= 4.5 && tgt.center_hi.x() <= double(kWidePatchSize) - 5.5 &&
            tgt.center_hi.y() >= 4.5 && tgt.center_hi.y() <= double(kWidePatchSize) - 5.5;
        Eigen::Vector2d out_center;
        double best_zncc = -1.0;
        double zncc0 = -1.0;
        bool aligned_ok = alignPatchPairZnccAt(
            tpl, p_tgt, kWidePatchSize, A, proj_in_patch ? tgt.center_hi : c_t_seed,
            kMaxWideShiftHiPx, kMinWideZncc, out_center, best_zncc, zncc0);
        if (proj_in_patch && (!aligned_ok || best_zncc < 0.92) &&
            (tgt.center_hi - c_t_seed).norm() > 1.5) {
          Eigen::Vector2d out_c2;
          double best_z2 = -1.0, z02 = -1.0;
          if (alignPatchPairZnccAt(tpl, p_tgt, kWidePatchSize, A, c_t_seed,
                                   kMaxWideShiftHiPx, kMinWideZncc, out_c2, best_z2, z02) &&
              (!aligned_ok || best_z2 > best_zncc)) {
            out_center = out_c2;
            best_zncc = best_z2;
            aligned_ok = true;
          }
        }
        if (!aligned_ok) continue;

        const double sc_j = double(kf_j.wide_patch_scale);
        const Eigen::Vector2d uv1_meas(
            tgt.uv1_seed.x() + (out_center.x() - double(kWidePatchRadius)) / sc_j,
            tgt.uv1_seed.y() + (out_center.y() - double(kWidePatchRadius)) / sc_j);
        const Eigen::Vector2d un1_meas = c1_j.undistort(uv1_meas.x(), uv1_meas.y());
        if (!un1_meas.allFinite()) continue;

        const double shift_640 = (out_center - tgt.center_hi).norm() / sc_j;
        if (!std::isfinite(shift_640) || shift_640 > 2.6 * focal_ratio) continue;
        aligned.push_back({tgt.kf, un1_meas, tgt.in_roi, best_zncc, shift_640, false});
      }
      if (aligned.size() < 2) continue;

      // Triangulate an independent Wide 3D point purely from Wide rays using widest-baseline pair,
      // then run 4 exact 3x3 Gauss-Newton steps across all aligned Wide observations.
      int ba = -1, bb = -1;
      double best_base = 0.0;
      for (size_t i = 0; i < aligned.size(); ++i) {
        for (size_t j = i + 1; j < aligned.size(); ++j) {
          const double b = (C1_w[aligned[j].kf] - C1_w[aligned[i].kf]).norm();
          if (b > best_base) {
            best_base = b;
            ba = (int)i;
            bb = (int)j;
          }
        }
      }
      if (ba < 0 || bb < 0 || best_base < 1e-3) continue;

      Eigen::Vector3d X_w;
      if (!triangulateTwoView(R_1w[aligned[ba].kf], t_1w[aligned[ba].kf], aligned[ba].un1,
                              R_1w[aligned[bb].kf], t_1w[aligned[bb].kf], aligned[bb].un1, X_w)) {
        continue;
      }

      for (int gn = 0; gn < 4; ++gn) {
        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
        Eigen::Vector3d g = Eigen::Vector3d::Zero();
        for (const auto& ao : aligned) {
          const Eigen::Vector3d xc = R_1w[ao.kf] * X_w + t_1w[ao.kf];
          if (xc.z() <= 0.05) continue;
          const Camera& ci = cam1_kf[ao.kf];
          const double iz = 1.0 / xc.z();
          const double xn = xc.x() * iz;
          const double yn = xc.y() * iz;
          const Eigen::Vector2d r(ci.fx * (xn - ao.un1.x()), ci.fy * (yn - ao.un1.y()));
          Eigen::Matrix<double, 2, 3> Jp;
          Jp << ci.fx * iz, 0.0, -ci.fx * xn * iz,
                0.0, ci.fy * iz, -ci.fy * yn * iz;
          const Eigen::Matrix<double, 2, 3> J = Jp * R_1w[ao.kf];
          H.noalias() += J.transpose() * J;
          g.noalias() += J.transpose() * r;
        }
        H.diagonal().array() += 1e-6;
        const Eigen::Vector3d dX = H.ldlt().solve(-g);
        if (!dX.allFinite() || dX.norm() > 0.15) break;
        X_w += dX;
        if (dX.norm() < 1e-6) break;
      }
      if (!X_w.allFinite()) continue;

      // Prune inconsistent Wide observations & check strict 2-view vs 3+-view acceptance gates.
      const double max_err_640 = (aligned.size() >= 3) ? 1.25 : 0.85;
      std::vector<AlignedObs> kept;
      kept.reserve(aligned.size());
      double se = 0.0;
      double min_tgt_zncc = 1.0;
      for (const auto& ao : aligned) {
        const Eigen::Vector3d xc = R_1w[ao.kf] * X_w + t_1w[ao.kf];
        if (!xc.allFinite() || xc.z() < 0.06 || xc.z() > 4.0) continue;
        const Camera& ci = cam1_kf[ao.kf];
        const double du = ci.fx * (xc.x() / xc.z() - ao.un1.x());
        const double dv = ci.fy * (xc.y() / xc.z() - ao.un1.y());
        const double err = std::hypot(du, dv);
        if (!std::isfinite(err) || err > max_err_640) continue;
        se += du * du + dv * dv;
        if (!ao.is_ref && ao.zncc < min_tgt_zncc) min_tgt_zncc = ao.zncc;
        kept.push_back(ao);
      }
      if (kept.size() < 2) continue;

      double max_para = 0.0;
      for (size_t i = 0; i < kept.size(); ++i) {
        for (size_t j = i + 1; j < kept.size(); ++j) {
          const double a = parallaxDeg(X_w, C1_w[kept[i].kf], C1_w[kept[j].kf]);
          if (a > max_para) max_para = a;
        }
      }
      const double dx_m = (X_w - pt.X).norm();
      if (kept.size() >= 3) {
        if (max_para < 3.0 || dx_m > 0.035) continue;
      } else {
        if (max_para < 8.0 || min_tgt_zncc < 0.84 || dx_m > 0.025) continue;
      }

      const Eigen::Vector3d Xw_c1_ref = R_1w[ref.kf] * X_w + t_1w[ref.kf];
      const double z_ratio = Xw_c1_ref.z() / Z_ref;
      if (!std::isfinite(z_ratio) || z_ratio < 0.85 || z_ratio > 1.18) continue;

      WideBaPoint wp;
      wp.X = X_w;
      wp.valid = true;
      wp.parent_pt_idx = pt_idx;
      wp.in_roi = pt.in_roi;
      wp.spans_loop = pt.spans_loop;
      wp.has_laser_depth = pt.has_laser_depth;
      wp.obs.reserve(kept.size());
      for (const auto& ao : kept) {
        wp.obs.push_back({ao.kf, ao.un1.x(), ao.un1.y(), ao.in_roi});
        if (ao.in_roi) wp.in_roi = true;
        if (!ao.is_ref) cross_shift_list.push_back(ao.shift_640);
      }
      tri_rms_list.push_back(std::sqrt(se / double(kept.size())));
      dx_m_list.push_back(dx_m);
      cand_tracks.push_back(std::move(wp));
    }

    if (cand_tracks.size() < 12 || tri_rms_list.empty() || cross_shift_list.empty() || dx_m_list.empty()) {
      return;
    }

    auto medianOf = [](std::vector<double>& v) -> double {
      const size_t mid = v.size() / 2;
      std::nth_element(v.begin(), v.begin() + mid, v.end());
      return v[mid];
    };
    const double med_tri_rms = medianOf(tri_rms_list);
    const double med_cross_shift = medianOf(cross_shift_list);
    const double med_dx_m = medianOf(dx_m_list);
    const double max_cross_shift = 1.6 * focal_ratio;  // ~3.07 canonical Wide px (~1.6 px UW equiv)
    if (!std::isfinite(med_tri_rms) || !std::isfinite(med_cross_shift) || !std::isfinite(med_dx_m) ||
        med_tri_rms > 1.0 * focal_ratio || med_cross_shift > max_cross_shift || med_dx_m > 0.012) {
      GBALOGW("Wide 1920x1440 BA safety gate skipped %zu tracks (medTri=%.2fpx medShift=%.2fpx/%.2f medDx=%.1fmm)",
              cand_tracks.size(), med_tri_rms, med_cross_shift, max_cross_shift, med_dx_m * 1000.0);
      return;
    }

    out_wide_points = std::move(cand_tracks);
  }

  /// True Stereo Dual-Camera Wide (cam1) RaCo + ALIKED + LightGlue+ track builder:
  /// Extracts features directly from `wide_luma`, discovers Wide-FOV covisible pairs,
  /// matches with LightGlue+, verifies via parallel PoseLib Upright 3-pt / 5-pt LO-RANSAC +
  /// 4.5 deg gravity gate using exact per-KF `(wide_R_10, wide_t_10)` and focus-corrected `cam1_kf`,
  /// and runs conflict-guarded Union-Find + robust multi-view triangulation.
  static void buildWideAlikedTracks(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam1,
      const std::vector<Eigen::Matrix3d>& R_cw_cur,
      const std::vector<Eigen::Vector3d>& t_cw_cur,
      const Options& opt,
      const MatchFn& match_fn,
      int num_threads,
      std::vector<WideBaPoint>& out_wide_points,
      int& out_wide_kfs_extracted,
      int& out_wide_pairs_tried,
      int& out_wide_seq_ver,
      int& out_wide_loop_ver) {
    out_wide_points.clear();
    out_wide_kfs_extracted = 0;
    out_wide_pairs_tried = 0;
    out_wide_seq_ver = 0;
    out_wide_loop_ver = 0;
    const int M = (int)kfs.size();
    if (M < 2 || !opt.offline_wide_extract_fn || cam1.fx <= 10.0 || cam1.fy <= 10.0) return;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Keyframe> wide_kfs((size_t)M);
    std::vector<const Keyframe*> wide_ptrs((size_t)M, nullptr);
    int kp_sum = 0;
    for (int i = 0; i < M; ++i) {
      const Keyframe& src = *kfs[i];
      Keyframe& wk = wide_kfs[(size_t)i];
      wk.ts = src.ts;
      wk.is_fixed_anchor = src.is_fixed_anchor;
      wk.is_prescan_anchor = src.is_prescan_anchor;
      wk.roi_active = src.roi_active;
      if (hasFullWideLuma(src)) {
        const Eigen::Matrix3d R_1w = src.wide_R_10 * R_cw_cur[(size_t)i];
        const Eigen::Vector3d t_1w = src.wide_R_10 * t_cw_cur[(size_t)i] + src.wide_t_10;
        const Eigen::Matrix3d R_WC1 = R_1w.transpose();
        const Eigen::Vector3d p_C1inW = -R_WC1 * t_1w;
        const Eigen::Matrix3d R_WC1_vio = src.R_WC_vio * src.wide_R_10.transpose();
        const Eigen::Vector3d p_C1inW_vio = src.p_CinW_vio - R_WC1_vio * src.wide_t_10;

        wk.R_WC_init = R_WC1;
        wk.p_CinW_init = p_C1inW;
        wk.R_WC_vio = R_WC1_vio;
        wk.p_CinW_vio = p_C1inW_vio;
        wk.cam0_fx_sc = src.wide_fx_sc;
        wk.cam0_fy_sc = src.wide_fy_sc;
        wk.cam0_dcx = src.wide_dcx;
        wk.cam0_dcy = src.wide_dcy;

        if (opt.offline_wide_extract_fn(src, cam1, wk) &&
            wk.n_kp >= 14 && wk.desc_dim == 128 &&
            (int)wk.desc.size() >= wk.n_kp * 128 &&
            (int)wk.un.size() >= wk.n_kp * 2) {
          wk.R_WC_init = R_WC1;
          wk.p_CinW_init = p_C1inW;
          wk.R_WC_vio = R_WC1_vio;
          wk.p_CinW_vio = p_C1inW_vio;
          wk.cam0_fx_sc = src.wide_fx_sc;
          wk.cam0_fy_sc = src.wide_fy_sc;
          wk.cam0_dcx = src.wide_dcx;
          wk.cam0_dcy = src.wide_dcy;
          ++out_wide_kfs_extracted;
          kp_sum += wk.n_kp;
        } else {
          wk.n_kp = 0;
          wk.kp.clear();
          wk.un.clear();
          wk.cov.clear();
          wk.desc.clear();
          wk.global_desc_vec.clear();
        }
      }
      wide_ptrs[(size_t)i] = &wk;
    }
    const double t_ext_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_wide_kfs_extracted < 4) return;

    const std::vector<CandPair> cand_pairs = discoverPairs(wide_ptrs, opt.max_pairs);
    std::vector<int> valid_idx;
    valid_idx.reserve(cand_pairs.size());
    for (int p = 0; p < (int)cand_pairs.size(); ++p) {
      const Keyframe& A = *wide_ptrs[cand_pairs[p].a];
      const Keyframe& B = *wide_ptrs[cand_pairs[p].b];
      if (A.n_kp < 14 || B.n_kp < 14) continue;
      if ((int)A.desc.size() < A.n_kp * 128 || (int)B.desc.size() < B.n_kp * 128) continue;
      valid_idx.push_back(p);
    }
    out_wide_pairs_tried = (int)valid_idx.size();
    if (valid_idx.empty()) return;

    const auto t_m0 = std::chrono::steady_clock::now();
    constexpr int max_pair_matches = 1200;
    struct RawWideMatch {
      int cp_idx = -1;
      std::vector<std::pair<int, int>> raw_m;
      std::vector<float> raw_sc;
      bool has_scores = false;
    };
    std::vector<RawWideMatch> raw_matches;
    raw_matches.reserve(valid_idx.size());
    {
      std::vector<int> pair_buf((size_t)max_pair_matches * 2);
      std::vector<float> score_buf((size_t)max_pair_matches, 1.0f);
      for (int p : valid_idx) {
        const auto& cp = cand_pairs[p];
        const Keyframe& A = *wide_ptrs[cp.a];
        const Keyframe& B = *wide_ptrs[cp.b];
        int nm = 0;
        bool has_scores = false;
        if (opt.match_with_scores_fn) {
          has_scores = true;
          nm = opt.match_with_scores_fn(A.kp.data(), A.desc.data(), A.n_kp,
                                        B.kp.data(), B.desc.data(), B.n_kp,
                                        pair_buf.data(), score_buf.data(), max_pair_matches);
        } else if (match_fn) {
          nm = match_fn(A.kp.data(), A.desc.data(), A.n_kp,
                        B.kp.data(), B.desc.data(), B.n_kp,
                        pair_buf.data(), max_pair_matches);
        } else {
          nm = matchMnn128(A.desc.data(), A.n_kp, B.desc.data(), B.n_kp, pair_buf.data(), max_pair_matches);
        }
        const int min_req = cp.is_loop ? opt.min_loop_inliers : opt.min_seq_inliers;
        if (nm < min_req) continue;
        RawWideMatch rm;
        rm.cp_idx = p;
        rm.has_scores = has_scores;
        rm.raw_m.reserve((size_t)nm);
        if (has_scores) rm.raw_sc.reserve((size_t)nm);
        for (int k = 0; k < nm; ++k) {
          const int ia = pair_buf[k * 2 + 0];
          const int ib = pair_buf[k * 2 + 1];
          if (ia >= 0 && ia < A.n_kp && ib >= 0 && ib < B.n_kp) {
            rm.raw_m.emplace_back(ia, ib);
            if (has_scores) {
              const float sc = std::isfinite(score_buf[k]) ? std::clamp(score_buf[k], 0.0f, 1.5f) : 1.0f;
              rm.raw_sc.push_back(sc);
            }
          }
        }
        if ((int)rm.raw_m.size() >= min_req) {
          raw_matches.push_back(std::move(rm));
        }
      }
    }
    const double t_lg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_m0).count();

    const auto t_r0 = std::chrono::steady_clock::now();
    const int n_rm = (int)raw_matches.size();
    std::vector<uint8_t> ver_ok((size_t)n_rm, 0u);
    std::vector<VerifiedPair> ver_slots((size_t)n_rm);
    {
      const int n_w = (num_threads > 1 && n_rm >= 4) ? std::min(num_threads, n_rm) : 1;
      std::atomic<int> next_i{0};
      auto worker = [&]() {
        while (true) {
          const int idx = next_i.fetch_add(1, std::memory_order_relaxed);
          if (idx >= n_rm) break;
          const auto& rm = raw_matches[(size_t)idx];
          const auto& cp = cand_pairs[(size_t)rm.cp_idx];
          const Keyframe& A = *wide_ptrs[cp.a];
          const Keyframe& B = *wide_ptrs[cp.b];
          const int min_req = cp.is_loop ? opt.min_loop_inliers : opt.min_seq_inliers;
          std::vector<std::pair<int, int>> inl;
          std::vector<float> inl_sc;
          Eigen::Matrix3d R_ba_est = Eigen::Matrix3d::Identity();
          if (!verifyPairGeometry(A, B, cam1, rm.raw_m, opt.ransac_epi_px, min_req, inl, R_ba_est,
                                  opt.use_upright_relpose, opt.use_planar_homography_fallback,
                                  rm.has_scores ? &rm.raw_sc : nullptr,
                                  rm.has_scores ? &inl_sc : nullptr)) {
            continue;
          }
          if (cp.is_loop) {
            const Eigen::Vector3d g_a = A.R_WC_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
            const Eigen::Vector3d g_b = B.R_WC_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
            const double g_cos = std::clamp((R_ba_est * g_a).dot(g_b), -1.0, 1.0);
            const double g_err_deg = std::acos(g_cos) * (180.0 / M_PI);
            if (!std::isfinite(g_err_deg) || g_err_deg > 4.5) continue;
          }
          ver_ok[(size_t)idx] = 1u;
          ver_slots[(size_t)idx] = {cp.a, cp.b, cp.is_loop, std::move(inl), std::move(inl_sc)};
        }
      };
      if (n_w == 1) {
        worker();
      } else {
        std::vector<std::thread> ths;
        ths.reserve((size_t)(n_w - 1));
        for (int t = 1; t < n_w; ++t) ths.emplace_back(worker);
        worker();
        for (auto& th : ths) th.join();
      }
    }
    std::vector<VerifiedPair> verified;
    verified.reserve((size_t)n_rm);
    for (int i = 0; i < n_rm; ++i) {
      if (!ver_ok[(size_t)i]) continue;
      if (ver_slots[(size_t)i].is_loop) ++out_wide_loop_ver;
      else ++out_wide_seq_ver;
      verified.push_back(std::move(ver_slots[(size_t)i]));
    }
    const double t_ran_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r0).count();
    if (verified.empty()) return;

    const auto t_tr0 = std::chrono::steady_clock::now();
    Options wopt = opt;
    wopt.max_points = 0;
    wopt.max_ba_points = 0;
    std::vector<BaPoint> raw_pts = buildTracksAndTriangulate(wide_ptrs, cam1, verified, wopt);
    const double t_tri_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tr0).count();

    out_wide_points.reserve(raw_pts.size());
    size_t total_obs = 0;
    for (const auto& bp : raw_pts) {
      if (!bp.valid || !bp.X.allFinite() || bp.obs.size() < 2) continue;
      WideBaPoint wp;
      wp.X = bp.X;
      wp.valid = true;
      wp.parent_pt_idx = -1;
      wp.in_roi = bp.in_roi;
      wp.spans_loop = bp.spans_loop;
      wp.has_laser_depth = false;
      wp.obs.reserve(bp.obs.size());
      for (const auto& ob : bp.obs) {
        const Keyframe& wk = *wide_ptrs[(size_t)ob.kf];
        if (ob.kp < 0 || ob.kp * 2 + 1 >= (int)wk.un.size()) continue;
        WideObs wo;
        wo.kf = ob.kf;
        wo.un_x = double(wk.un[(size_t)ob.kp * 2 + 0]);
        wo.un_y = double(wk.un[(size_t)ob.kp * 2 + 1]);
        wo.in_roi = bp.in_roi;
        wo.match_score = ob.match_score;
        if (opt.use_aniso_cov && ob.kp * 3 + 2 < (int)wk.cov.size()) {
          wo.cov_xx = wk.cov[(size_t)ob.kp * 3 + 0];
          wo.cov_xy = wk.cov[(size_t)ob.kp * 3 + 1];
          wo.cov_yy = wk.cov[(size_t)ob.kp * 3 + 2];
          wo.has_aniso_cov = true;
        }
        wp.obs.push_back(wo);
      }
      if (wp.obs.size() >= 2) {
        total_obs += wp.obs.size();
        out_wide_points.push_back(std::move(wp));
      }
    }
    GBALOG("Stereo Wide ALIKED+LG+: kfs=%d avgKp=%d pairs=%d (seq=%d loop=%d) tracks=%zu obs=%zu (ext=%.1fs lg=%.1fs ransac=%.1fs tri=%.1fs)",
           out_wide_kfs_extracted, out_wide_kfs_extracted > 0 ? kp_sum / out_wide_kfs_extracted : 0,
           out_wide_pairs_tried, out_wide_seq_ver, out_wide_loop_ver,
           out_wide_points.size(), total_obs,
           t_ext_ms * 0.001, t_lg_ms * 0.001, t_ran_ms * 0.001, t_tri_ms * 0.001);
  }

  /// Sub-pixel native-resolution (1920x1440) ZNCC polish for Wide ALIKED+LG+ tracks:
  /// RaCo+ALIKED extracts Wide keypoints on downsampled 896x672 (~2.8 px RMS on 1920x1440).
  /// After Pass-1 poses converge, this builds a fronto-parallel affine-warped PatchTemplate on
  /// each track's cleanest `wide_luma` reference KF and runs parallel coarse-to-fine ZNCC across
  /// all covisible observations of that track, upgrading observations to true 1920x1440 sub-pixel
  /// precision, re-triangulating `wp.X` with Huber GN, and pruning >4.0 px unpolished outliers.
  static void polishWideAlikedTracksZncc(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam1,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      std::vector<WideBaPoint>& wide_points,
      int num_threads,
      int& out_tracks_polished,
      int& out_obs_polished,
      int& out_obs_pruned,
      bool& out_used_gpu) {
    out_tracks_polished = 0;
    out_obs_polished = 0;
    out_obs_pruned = 0;
    out_used_gpu = false;
    if (kfs.size() < 2 || wide_points.empty() || cam1.fx <= 10.0 || cam1.fy <= 10.0) return;

    const auto t0 = std::chrono::steady_clock::now();
    const double rms_before = computeWideRawRmsHiPx(kfs, cam1, R_cw, t_cw, wide_points);

    const int M = (int)kfs.size();
    std::vector<Eigen::Matrix3d> R_1w((size_t)M, Eigen::Matrix3d::Identity());
    std::vector<Eigen::Vector3d> t_1w((size_t)M, Eigen::Vector3d::Zero());
    std::vector<Eigen::Vector3d> C1_w((size_t)M, Eigen::Vector3d::Zero());
    std::vector<Camera> cam1_kf((size_t)M, cam1);
    std::vector<int> kf_to_img((size_t)M, -1);
    std::vector<ZnccImageView> images;
    images.reserve((size_t)M);
    for (int i = 0; i < M; ++i) {
      const Keyframe& kf = *kfs[i];
      if (!hasFullWideLuma(kf)) continue;
      const Eigen::Matrix3d r1w = kf.wide_R_10 * R_cw[i];
      const Eigen::Vector3d t1w = kf.wide_R_10 * t_cw[i] + kf.wide_t_10;
      if (!r1w.allFinite() || !t1w.allFinite()) continue;
      R_1w[i] = r1w;
      t_1w[i] = t1w;
      C1_w[i] = -r1w.transpose() * t1w;
      cam1_kf[i] = cam1.withFocusCorrection(kf.wide_fx_sc, kf.wide_fy_sc, kf.wide_dcx, kf.wide_dcy);
      kf_to_img[i] = (int)images.size();
      images.push_back(ZnccImageView{kf.wide_luma->data(), kf.wide_luma_w, kf.wide_luma_h});
    }
    if (images.size() < 2) return;

    // Prioritize in_roi, loop-spanning, foreground, and rich multi-view Wide tracks.
    std::vector<int> wp_order;
    wp_order.reserve(wide_points.size());
    for (int wi = 0; wi < (int)wide_points.size(); ++wi) {
      const auto& wp = wide_points[wi];
      if (wp.valid && wp.X.allFinite() && wp.obs.size() >= 2) {
        wp_order.push_back(wi);
      }
    }
    auto trackPrio = [&](int wi) -> int {
      const auto& wp = wide_points[wi];
      int sc = std::min(100, (int)wp.obs.size()) * 10;
      if (wp.in_roi) sc += 10000;
      if (wp.spans_loop) sc += 5000;
      const int k0 = wp.obs[0].kf;
      if (k0 >= 0 && k0 < M && kf_to_img[k0] >= 0) {
        if ((wp.X - C1_w[k0]).squaredNorm() <= 1.44) sc += 4000;
      }
      return sc;
    };
    std::stable_sort(wp_order.begin(), wp_order.end(),
                     [&](int a, int b) { return trackPrio(a) > trackPrio(b); });

    const int kMaxPolishJobs = 450000;
    struct WideObsCand {
      int obs_idx = -1;
      int kf = -1;
      Eigen::Vector3d X_c1 = Eigen::Vector3d::Zero();
      Eigen::Vector3d vw = Eigen::Vector3d::Zero();
      double x1_proj = 0.0, y1_proj = 0.0;
      double u_obs_hi = 0.0, v_obs_hi = 0.0;
      double u_proj_hi = 0.0, v_proj_hi = 0.0;
      double sc = 3.0;
      float tpl_scale = 1.5f;
      double rerr_hi = 0.0;
      double ref_score = 0.0;
    };
    struct WidePolishPlan {
      int wp_idx = -1;
      int ref_obs_idx = -1;
      int ref_kf = -1;
      Eigen::Vector2d ref_un = Eigen::Vector2d::Zero();
      int job_begin = 0;
      int job_end = 0;
    };
    struct WidePolishMeta {
      int obs_idx = -1;
      int kf = -1;
      double sc = 3.0;
      double orig_u_hi = 0.0;
      double orig_v_hi = 0.0;
      double orig_rerr_hi = 0.0;
    };

    std::vector<PatchTemplate> prebuilt_tpls;
    std::vector<ZnccBatchJob> jobs;
    std::vector<WidePolishMeta> metas;
    std::vector<WidePolishPlan> plans;
    prebuilt_tpls.reserve(wp_order.size());
    jobs.reserve(std::min<size_t>(wp_order.size() * 10, (size_t)kMaxPolishJobs));
    metas.reserve(jobs.capacity());
    plans.reserve(wp_order.size());

    std::vector<WideObsCand> cands;
    cands.reserve(64);

    for (int wi : wp_order) {
      if ((int)jobs.size() >= kMaxPolishJobs) break;
      const WideBaPoint& wp = wide_points[wi];
      cands.clear();
      Eigen::Vector3d v_sum = Eigen::Vector3d::Zero();

      for (int oi = 0; oi < (int)wp.obs.size(); ++oi) {
        const WideObs& ob = wp.obs[oi];
        if (ob.kf < 0 || ob.kf >= M || kf_to_img[ob.kf] < 0) continue;
        const Keyframe& kf = *kfs[ob.kf];
        const Eigen::Vector3d X_c1 = R_1w[ob.kf] * wp.X + t_1w[ob.kf];
        if (!X_c1.allFinite() || X_c1.z() < 0.06 || X_c1.z() > 6.0) continue;
        const Eigen::Vector3d dv = C1_w[ob.kf] - wp.X;
        const double dn = dv.norm();
        if (!std::isfinite(dn) || dn < 0.05) continue;
        const Eigen::Vector3d vw = dv / dn;
        const double x1 = X_c1.x() / X_c1.z();
        const double y1 = X_c1.y() / X_c1.z();
        if (x1 * x1 + y1 * y1 > 2.25) continue;

        const Camera& c1 = cam1_kf[ob.kf];
        const double sc = double(kf.wide_luma_scale);
        const double rerr_hi = std::hypot(c1.fx * sc * (x1 - ob.un_x), c1.fy * sc * (y1 - ob.un_y));
        if (!std::isfinite(rerr_hi) || rerr_hi > 14.0) continue;

        const Eigen::Vector2d uv_obs = c1.projectNormalized(ob.un_x, ob.un_y);
        const Eigen::Vector2d uv_proj = c1.projectNormalized(x1, y1);
        const double u_obs_hi = (uv_obs.x() + 0.5) * sc - 0.5;
        const double v_obs_hi = (uv_obs.y() + 0.5) * sc - 0.5;
        const double u_proj_hi = (uv_proj.x() + 0.5) * sc - 0.5;
        const double v_proj_hi = (uv_proj.y() + 0.5) * sc - 0.5;
        const float t_sc = std::clamp(kf.wide_luma_scale / 2.0f, 1.0f, 1.75f);
        const double margin = std::max(12.0, 4.0 * double(t_sc) + 2.0);
        if (!std::isfinite(u_obs_hi) || !std::isfinite(v_obs_hi) ||
            !std::isfinite(u_proj_hi) || !std::isfinite(v_proj_hi) ||
            u_obs_hi < margin || u_obs_hi > double(kf.wide_luma_w - 1) - margin ||
            v_obs_hi < margin || v_obs_hi > double(kf.wide_luma_h - 1) - margin ||
            u_proj_hi < margin || u_proj_hi > double(kf.wide_luma_w - 1) - margin ||
            v_proj_hi < margin || v_proj_hi > double(kf.wide_luma_h - 1) - margin) {
          continue;
        }
        v_sum += vw;
        WideObsCand wc;
        wc.obs_idx = oi;
        wc.kf = ob.kf;
        wc.X_c1 = X_c1;
        wc.vw = vw;
        wc.x1_proj = x1;
        wc.y1_proj = y1;
        wc.u_obs_hi = u_obs_hi;
        wc.v_obs_hi = v_obs_hi;
        wc.u_proj_hi = u_proj_hi;
        wc.v_proj_hi = v_proj_hi;
        wc.sc = sc;
        wc.tpl_scale = t_sc;
        wc.rerr_hi = rerr_hi;
        cands.push_back(wc);
      }
      if (cands.size() < 2) continue;
      const double vlen = v_sum.norm();
      if (!std::isfinite(vlen) || vlen < 1e-5) continue;
      const Eigen::Vector3d n_w = v_sum / vlen;

      for (auto& c : cands) {
        c.ref_score = c.vw.dot(n_w) / (1.0 + 0.15 * c.rerr_hi);
      }
      std::sort(cands.begin(), cands.end(),
                [](const WideObsCand& a, const WideObsCand& b) { return a.ref_score > b.ref_score; });

      int ref_slot = -1;
      PatchTemplate tpl;
      for (size_t ci = 0; ci < cands.size(); ++ci) {
        if (cands[ci].vw.dot(n_w) < 0.45) continue;
        const Keyframe& kf_r = *kfs[cands[ci].kf];
        if (buildPatchTemplateFromImage(
                kf_r.wide_luma->data(), kf_r.wide_luma_w, kf_r.wide_luma_h,
                static_cast<float>(cands[ci].u_obs_hi), static_cast<float>(cands[ci].v_obs_hi),
                cands[ci].tpl_scale, tpl)) {
          ref_slot = (int)ci;
          break;
        }
      }
      if (ref_slot < 0) continue;

      const WideObsCand& ref = cands[(size_t)ref_slot];
      const Camera& c1_ref = cam1_kf[ref.kf];
      const double Z_ref = ref.X_c1.z();
      const Eigen::Vector3d m_ref = -(R_1w[ref.kf] * n_w);
      const double D_ref = m_ref.dot(ref.X_c1);
      if (!std::isfinite(D_ref) || D_ref <= 0.1 * ref.X_c1.norm()) continue;
      Eigen::Matrix<double, 3, 2> dP_ref;
      dP_ref.col(0) = Eigen::Vector3d(Z_ref, 0.0, 0.0) - (Z_ref / D_ref) * m_ref.x() * ref.X_c1;
      dP_ref.col(1) = Eigen::Vector3d(0.0, Z_ref, 0.0) - (Z_ref / D_ref) * m_ref.y() * ref.X_c1;

      const Eigen::Matrix2d Jd_ref = c1_ref.distortJacobian(ref.x1_proj, ref.y1_proj);
      Eigen::Matrix2d K_hi_ref;
      K_hi_ref.row(0) = (c1_ref.fx * ref.sc) * Jd_ref.row(0);
      K_hi_ref.row(1) = (c1_ref.fy * ref.sc) * Jd_ref.row(1);
      const double det_kref = K_hi_ref.determinant();
      if (!std::isfinite(det_kref) || std::fabs(det_kref) < 1e-6) continue;
      const Eigen::Matrix2d K_hi_ref_inv = K_hi_ref.inverse();

      const int tpl_id = (int)prebuilt_tpls.size();
      const int j_begin = (int)jobs.size();
      for (size_t ci = 0; ci < cands.size(); ++ci) {
        if ((int)ci == ref_slot) continue;
        if ((int)jobs.size() >= kMaxPolishJobs) break;
        const WideObsCand& tgt = cands[ci];
        if (tgt.vw.dot(n_w) < 0.45 || ref.vw.dot(tgt.vw) < 0.669) continue;  // <= 48 deg

        const Camera& c1_j = cam1_kf[tgt.kf];
        const double Z_j = tgt.X_c1.z();
        const Eigen::Matrix3d R_j_ref = R_1w[tgt.kf] * R_1w[ref.kf].transpose();
        const Eigen::Matrix<double, 3, 2> dP_j = R_j_ref * dP_ref;
        const double iz_j = 1.0 / Z_j;
        Eigen::Matrix<double, 2, 3> J_proj_j;
        J_proj_j << iz_j, 0.0, -tgt.x1_proj * iz_j,
                    0.0, iz_j, -tgt.y1_proj * iz_j;
        const Eigen::Matrix2d H_norm = J_proj_j * dP_j;
        const Eigen::Matrix2d Jd_j = c1_j.distortJacobian(tgt.x1_proj, tgt.y1_proj);
        Eigen::Matrix2d K_hi_j;
        K_hi_j.row(0) = (c1_j.fx * tgt.sc) * Jd_j.row(0);
        K_hi_j.row(1) = (c1_j.fy * tgt.sc) * Jd_j.row(1);
        const Eigen::Matrix2d A = K_hi_j * H_norm * K_hi_ref_inv;

        const double detA = A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0);
        if (!std::isfinite(detA) || detA <= 0.0) continue;
        const double s1 = A.squaredNorm();
        const double discA = std::sqrt(std::max(0.0, s1 * s1 - 4.0 * detA * detA));
        const double sv_max = std::sqrt(0.5 * (s1 + discA));
        const double sv_min = std::sqrt(std::max(0.0, 0.5 * (s1 - discA)));
        if (!std::isfinite(sv_max) || !std::isfinite(sv_min) ||
            sv_min < 0.50 || sv_max > 1.85) {
          continue;
        }

        const float max_sh = std::clamp(3.0f * float(tgt.sc), 5.0f, 9.0f);
        ZnccBatchJob jb;
        jb.ref_img_idx = kf_to_img[ref.kf];
        jb.tgt_img_idx = kf_to_img[tgt.kf];
        jb.ref_u = static_cast<float>(ref.u_obs_hi);
        jb.ref_v = static_cast<float>(ref.v_obs_hi);
        jb.tgt_u = static_cast<float>(tgt.u_proj_hi);
        jb.tgt_v = static_cast<float>(tgt.v_proj_hi);
        jb.a00 = static_cast<float>(A(0, 0));
        jb.a01 = static_cast<float>(A(0, 1));
        jb.a10 = static_cast<float>(A(1, 0));
        jb.a11 = static_cast<float>(A(1, 1));
        jb.max_shift_px = max_sh;
        jb.min_zncc = 0.80f;
        jb.tpl_scale = ref.tpl_scale;
        jb.tpl_id = tpl_id;
        jobs.push_back(jb);
        metas.push_back(WidePolishMeta{tgt.obs_idx, tgt.kf, tgt.sc, tgt.u_obs_hi, tgt.v_obs_hi, tgt.rerr_hi});
      }

      if ((int)jobs.size() > j_begin) {
        prebuilt_tpls.push_back(tpl);
        plans.push_back(WidePolishPlan{
            wi, ref.obs_idx, ref.kf,
            Eigen::Vector2d(wp.obs[ref.obs_idx].un_x, wp.obs[ref.obs_idx].un_y),
            j_begin, (int)jobs.size()});
      }
    }

    if (jobs.empty()) return;

    std::vector<ZnccBatchResult> results;
    runZnccBatch(images, jobs, &prebuilt_tpls, num_threads, results, out_used_gpu);

    struct PolishedHit {
      int job_idx;
      Eigen::Vector2d un_meas;
      double shift_from_orig_hi;
    };
    std::vector<PolishedHit> hits;
    hits.reserve(64);
    std::vector<double> shift_list;
    shift_list.reserve(jobs.size() / 2);

    for (const auto& tp : plans) {
      WideBaPoint& wp = wide_points[tp.wp_idx];
      hits.clear();
      for (int ji = tp.job_begin; ji < tp.job_end; ++ji) {
        const auto& r = results[(size_t)ji];
        if (!r.valid || !std::isfinite(r.du) || !std::isfinite(r.dv) || r.zncc < 0.80f) continue;
        const auto& jb = jobs[(size_t)ji];
        const auto& jm = metas[(size_t)ji];
        const double u_hi = double(jb.tgt_u) + double(r.du);
        const double v_hi = double(jb.tgt_v) + double(r.dv);
        const double sh_orig = std::hypot(u_hi - jm.orig_u_hi, v_hi - jm.orig_v_hi);
        if (!std::isfinite(sh_orig) || sh_orig > 8.0) continue;
        const double u640 = (u_hi + 0.5) / jm.sc - 0.5;
        const double v640 = (v_hi + 0.5) / jm.sc - 0.5;
        const Eigen::Vector2d un_meas = cam1_kf[jm.kf].undistort(u640, v640);
        if (!un_meas.allFinite()) continue;
        hits.push_back({ji, un_meas, sh_orig});
      }
      if (hits.empty()) continue;

      // 5-iter Huber 3x3 GN over (ref + ZNCC hits) so wp.X snaps to native 1920x1440 sub-pixel truth.
      Eigen::Vector3d X_check = wp.X;
      bool gn_ok = true;
      for (int gn = 0; gn < 5; ++gn) {
        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
        Eigen::Vector3d g = Eigen::Vector3d::Zero();
        auto accumObs = [&](int kf_idx, const Eigen::Vector2d& un_obs) {
          const Eigen::Vector3d xc = R_1w[kf_idx] * X_check + t_1w[kf_idx];
          if (xc.z() <= 0.05) return;
          const Camera& c1 = cam1_kf[kf_idx];
          const double iz = 1.0 / xc.z();
          const double xn = xc.x() * iz;
          const double yn = xc.y() * iz;
          const Eigen::Vector2d r2(c1.fx * (xn - un_obs.x()), c1.fy * (yn - un_obs.y()));
          const double wh = huberWeight(r2.norm(), 1.5);
          Eigen::Matrix<double, 2, 3> Jp;
          Jp << c1.fx * iz, 0.0, -c1.fx * xn * iz,
                0.0, c1.fy * iz, -c1.fy * yn * iz;
          const Eigen::Matrix<double, 2, 3> J = Jp * R_1w[kf_idx];
          H.noalias() += wh * (J.transpose() * J);
          g.noalias() += wh * (J.transpose() * r2);
        };
        accumObs(tp.ref_kf, tp.ref_un);
        for (const auto& h : hits) accumObs(metas[(size_t)h.job_idx].kf, h.un_meas);
        H.diagonal().array() += 1e-6;
        const Eigen::Vector3d dX = H.ldlt().solve(-g);
        if (!dX.allFinite() || dX.norm() > 0.15) { gn_ok = false; break; }
        X_check += dX;
        if (dX.norm() < 1e-6) break;
      }
      if (!gn_ok || !X_check.allFinite() || (X_check - wp.X).norm() > 0.05) {
        X_check = wp.X;
      }

      int track_accepted = 0;
      for (const auto& h : hits) {
        const auto& jm = metas[(size_t)h.job_idx];
        const Eigen::Vector3d xc = R_1w[jm.kf] * X_check + t_1w[jm.kf];
        if (!xc.allFinite() || xc.z() < 0.06 || xc.z() > 6.0) continue;
        const Camera& c1 = cam1_kf[jm.kf];
        const double err_hi = std::hypot(c1.fx * jm.sc * (xc.x() / xc.z() - h.un_meas.x()),
                                         c1.fy * jm.sc * (xc.y() / xc.z() - h.un_meas.y()));
        if (!std::isfinite(err_hi) || (err_hi > 2.8 && err_hi > jm.orig_rerr_hi * 0.90)) continue;
        WideObs& wo = wp.obs[(size_t)jm.obs_idx];
        wo.un_x = h.un_meas.x();
        wo.un_y = h.un_meas.y();
        wo.has_aniso_cov = false;
        wo.zncc_refined = true;
        shift_list.push_back(h.shift_from_orig_hi);
        ++track_accepted;
      }

      if (track_accepted > 0) {
        WideObs& wref = wp.obs[(size_t)tp.ref_obs_idx];
        wref.has_aniso_cov = false;
        wref.zncc_refined = true;
        ++out_tracks_polished;
        out_obs_polished += track_accepted + 1;
        if (track_accepted >= 2) {
          wp.X = X_check;
          // Prune unpolished ALIKED outlier obs (>4.0 px hi-res) on ZNCC-verified tracks.
          std::vector<WideObs> cleaned;
          cleaned.reserve(wp.obs.size());
          for (const auto& ob : wp.obs) {
            if (ob.zncc_refined || ob.kf < 0 || ob.kf >= M || kf_to_img[ob.kf] < 0) {
              cleaned.push_back(ob);
              continue;
            }
            const Eigen::Vector3d xc = R_1w[ob.kf] * wp.X + t_1w[ob.kf];
            if (!xc.allFinite() || xc.z() <= 0.05) { ++out_obs_pruned; continue; }
            const Camera& c1 = cam1_kf[ob.kf];
            const double sc = double(kfs[ob.kf]->wide_luma_scale);
            const double err_hi = std::hypot(c1.fx * sc * (xc.x() / xc.z() - ob.un_x),
                                             c1.fy * sc * (xc.y() / xc.z() - ob.un_y));
            if (std::isfinite(err_hi) && err_hi <= 4.0) {
              cleaned.push_back(ob);
            } else {
              ++out_obs_pruned;
            }
          }
          if (cleaned.size() >= 2) {
            wp.obs = std::move(cleaned);
          }
        }
      }
    }

    double med_shift = 0.0;
    if (!shift_list.empty()) {
      const size_t mid = shift_list.size() / 2;
      std::nth_element(shift_list.begin(), shift_list.begin() + mid, shift_list.end());
      med_shift = shift_list[mid];
    }
    const double rms_after = computeWideRawRmsHiPx(kfs, cam1, R_cw, t_cw, wide_points);
    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    GBALOG("Wide ALIKED 1920x1440 ZNCC polish: tracks=%d/%zu obs=%d/%zu pruned=%d medShift=%.2fpx rmsHi=%.3f->%.3fpx (%.2fs)",
           out_tracks_polished, wp_order.size(), out_obs_polished, jobs.size(), out_obs_pruned,
           med_shift, rms_before, rms_after, dt_s);
  }

  /// Strict 1-to-1 3D spatial-hash + mutual reprojection coupling between Wide tracks and UW BaPoints.
  /// Couples `wp.parent_pt_idx = best_uw` ONLY when BOTH `||wp.X - uw.X|| <= 8 mm`, they share >= 1 KF,
  /// AND mutual median reprojection error (`uw.X -> Wide` and `wp.X -> UW`) is <= 1.35 canonical px.
  static void coupleWideTracksToUwPoints(
      const std::vector<const Keyframe*>& kfs,
      const std::vector<std::vector<float>>& work_un,
      const Camera& cam0,
      const Camera& cam1,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      const std::vector<BaPoint>& points,
      std::vector<WideBaPoint>& wide_points,
      std::vector<uint8_t>& out_uw_claimed,
      int& out_coupled) {
    out_coupled = 0;
    out_uw_claimed.assign(points.size(), 0u);
    if (kfs.empty() || points.empty() || wide_points.empty() || cam1.fx <= 10.0) return;

    const int M = (int)kfs.size();
    std::vector<Camera> cam0_kf((size_t)M, cam0);
    std::vector<Camera> cam1_kf((size_t)M, cam1);
    std::vector<Eigen::Matrix3d> R_1w((size_t)M, Eigen::Matrix3d::Identity());
    std::vector<Eigen::Vector3d> t_1w((size_t)M, Eigen::Vector3d::Zero());
    for (int i = 0; i < M; ++i) {
      const Keyframe& kf = *kfs[i];
      cam0_kf[i] = cam0.withFocusCorrection(kf.cam0_fx_sc, kf.cam0_fy_sc, kf.cam0_dcx, kf.cam0_dcy);
      if (kf.has_wide) {
        R_1w[i] = kf.wide_R_10 * R_cw[i];
        t_1w[i] = kf.wide_R_10 * t_cw[i] + kf.wide_t_10;
        cam1_kf[i] = cam1.withFocusCorrection(kf.wide_fx_sc, kf.wide_fy_sc, kf.wide_dcx, kf.wide_dcy);
      }
    }

    constexpr double kCellM = 0.008;  // 8 mm spatial hash cells
    constexpr double kInvCell = 1.0 / kCellM;
    auto hashCell = [](int64_t ix, int64_t iy, int64_t iz) -> uint64_t {
      return (uint64_t(ix) * 73856093ULL) ^ (uint64_t(iy) * 19349663ULL) ^ (uint64_t(iz) * 83492791ULL);
    };

    std::unordered_map<uint64_t, std::vector<int>> grid;
    grid.reserve(points.size() * 2);
    for (int pi = 0; pi < (int)points.size(); ++pi) {
      const auto& pt = points[pi];
      if (!pt.valid || !pt.X.allFinite() || pt.obs.size() < 2) continue;
      const int64_t ix = (int64_t)std::floor(pt.X.x() * kInvCell);
      const int64_t iy = (int64_t)std::floor(pt.X.y() * kInvCell);
      const int64_t iz = (int64_t)std::floor(pt.X.z() * kInvCell);
      grid[hashCell(ix, iy, iz)].push_back(pi);
    }

    std::vector<uint8_t> wp_kf_seen((size_t)M, 0u);
    std::vector<double> errs;
    errs.reserve(32);

    auto medianErr = [&](std::vector<double>& v) -> double {
      if (v.empty()) return 1e9;
      const size_t mid = v.size() / 2;
      std::nth_element(v.begin(), v.begin() + mid, v.end());
      return v[mid];
    };

    for (auto& wp : wide_points) {
      if (!wp.valid || !wp.X.allFinite() || wp.obs.size() < 2 || wp.parent_pt_idx >= 0) continue;
      const int64_t cx = (int64_t)std::floor(wp.X.x() * kInvCell);
      const int64_t cy = (int64_t)std::floor(wp.X.y() * kInvCell);
      const int64_t cz = (int64_t)std::floor(wp.X.z() * kInvCell);

      for (const auto& ob : wp.obs) {
        if (ob.kf >= 0 && ob.kf < M) wp_kf_seen[(size_t)ob.kf] = 1u;
      }

      int best_pi = -1;
      double best_score = 1e9;
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dz = -1; dz <= 1; ++dz) {
            auto it = grid.find(hashCell(cx + dx, cy + dy, cz + dz));
            if (it == grid.end()) continue;
            for (int pi : it->second) {
              if (out_uw_claimed[(size_t)pi]) continue;
              const BaPoint& pt = points[pi];
              const double d3 = (wp.X - pt.X).norm();
              if (d3 > 0.008) continue;

              int shared_kfs = 0;
              for (const auto& uob : pt.obs) {
                if (uob.kf >= 0 && uob.kf < M && wp_kf_seen[(size_t)uob.kf]) ++shared_kfs;
              }
              if (shared_kfs < 1) continue;

              // Forward check: UW landmark projects within <= 1.35 canonical px of Wide obs.
              errs.clear();
              for (const auto& wob : wp.obs) {
                if (wob.kf < 0 || wob.kf >= M || !kfs[wob.kf]->has_wide) continue;
                const Eigen::Vector3d xc1 = R_1w[wob.kf] * pt.X + t_1w[wob.kf];
                if (xc1.z() <= 0.05) continue;
                const Camera& c1 = cam1_kf[wob.kf];
                const double e = std::hypot(c1.fx * (xc1.x() / xc1.z() - wob.un_x),
                                            c1.fy * (xc1.y() / xc1.z() - wob.un_y));
                if (std::isfinite(e)) errs.push_back(e);
              }
              if (errs.size() < 2) continue;
              const double med_w = medianErr(errs);
              if (med_w > 1.35) continue;

              // Reverse check: Wide landmark projects within <= 1.35 canonical px of UW obs.
              errs.clear();
              for (const auto& uob : pt.obs) {
                if (uob.kf < 0 || uob.kf >= M || uob.kp < 0 || uob.kp * 2 + 1 >= (int)work_un[uob.kf].size()) continue;
                const Eigen::Vector3d xc0 = R_cw[uob.kf] * wp.X + t_cw[uob.kf];
                if (xc0.z() <= 0.05) continue;
                const Camera& c0 = cam0_kf[uob.kf];
                const double e = std::hypot(c0.fx * (xc0.x() / xc0.z() - double(work_un[uob.kf][uob.kp * 2])),
                                            c0.fy * (xc0.y() / xc0.z() - double(work_un[uob.kf][uob.kp * 2 + 1])));
                if (std::isfinite(e)) errs.push_back(e);
              }
              if (errs.size() < 2) continue;
              const double med_u = medianErr(errs);
              if (med_u > 1.35) continue;

              const double sc = med_w + med_u + 100.0 * d3;
              if (sc < best_score) {
                best_score = sc;
                best_pi = pi;
              }
            }
          }
        }
      }

      for (const auto& ob : wp.obs) {
        if (ob.kf >= 0 && ob.kf < M) wp_kf_seen[(size_t)ob.kf] = 0u;
      }

      if (best_pi >= 0) {
        wp.parent_pt_idx = best_pi;
        out_uw_claimed[(size_t)best_pi] = 1u;
        ++out_coupled;
      }
    }
    GBALOG("Wide<->UW 3D stereo coupling: %d Wide ALIKED tracks coupled onto UW landmarks", out_coupled);
  }

  /// Full-resolution Wide (1920x1440, cam1) dense multi-view ZNCC track building:
  /// Projects ALL converged Pass-1 3D points (not just keypoints that had live stereo depth at
  /// capture!) into EVERY viewing Wide KF carrying `wide_luma` (<= 45 deg, depth 0.08..2.5 m),
  /// batches all `ZnccJob`s through Vulkan `VkComputeHub::alignZnccBatch` (or parallel CPU
  /// coarse-to-fine fallback with `max_shift_px = 9.0f` at 3x scale & `tpl_scale = clamp(scale/2, 1, 1.75)`),
  /// triangulates dense high-precision Wide tracks up to `max_wide_pts`, and enforces the strict
  /// batch extrinsic/median-shift safety gate.
  static void buildWidePhotometricTracksFullImage(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam0,
      const Camera& cam1,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      const std::vector<BaPoint>& points,
      int max_wide_pts,
      int num_threads,
      std::vector<WideBaPoint>& out_wide_points,
      bool& out_used_gpu) {
    out_wide_points.clear();
    out_used_gpu = false;
    if (kfs.size() < 2 || max_wide_pts <= 0 || cam1.fx <= 10.0 || cam1.fy <= 10.0) return;
    const double focal_ratio = std::clamp(cam1.fx / std::max(100.0, cam0.fx), 1.0, 2.5);

    const int M = (int)kfs.size();
    std::vector<Eigen::Matrix3d> R_1w((size_t)M, Eigen::Matrix3d::Identity());
    std::vector<Eigen::Vector3d> t_1w((size_t)M, Eigen::Vector3d::Zero());
    std::vector<Eigen::Vector3d> C0_w((size_t)M, Eigen::Vector3d::Zero());
    std::vector<Eigen::Vector3d> C1_w((size_t)M, Eigen::Vector3d::Zero());
    std::vector<Camera> cam1_kf((size_t)M, cam1);
    std::vector<int> kf_to_img((size_t)M, -1);
    std::vector<ZnccImageView> images;
    images.reserve((size_t)M);

    for (int i = 0; i < M; ++i) {
      C0_w[i] = -R_cw[i].transpose() * t_cw[i];
      const Keyframe& kf = *kfs[i];
      if (!hasFullWideLuma(kf)) continue;
      const Eigen::Matrix3d r1w = kf.wide_R_10 * R_cw[i];
      const Eigen::Vector3d t1w = kf.wide_R_10 * t_cw[i] + kf.wide_t_10;
      if (!r1w.allFinite() || !t1w.allFinite()) continue;
      R_1w[i] = r1w;
      t_1w[i] = t1w;
      C1_w[i] = -r1w.transpose() * t1w;
      cam1_kf[i] = cam1.withFocusCorrection(kf.wide_fx_sc, kf.wide_fy_sc, kf.wide_dcx, kf.wide_dcy);
      kf_to_img[i] = (int)images.size();
      images.push_back(ZnccImageView{kf.wide_luma->data(), kf.wide_luma_w, kf.wide_luma_h});
    }
    if (images.size() < 2) return;

    // Prioritize in_roi, laser-depth, loop-spanning, and rich multi-view Pass-1 points.
    std::vector<int> pt_order;
    pt_order.reserve(points.size());
    for (int pi = 0; pi < (int)points.size(); ++pi) {
      if (points[pi].valid && points[pi].X.allFinite() && points[pi].obs.size() >= 2) {
        pt_order.push_back(pi);
      }
    }
    auto ptPrio = [&](int pi) -> int {
      const auto& p = points[pi];
      int sc = std::min(100, (int)p.obs.size()) * 10;
      if (p.in_roi) sc += 10000;
      if (p.has_laser_depth) sc += 8000;
      if (p.spans_loop) sc += 4000;
      return sc;
    };
    std::stable_sort(pt_order.begin(), pt_order.end(),
                     [&](int a, int b) { return ptPrio(a) > ptPrio(b); });

    bool gpu_hint = false;
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)
    gpu_hint = VkComputeHub::instance().isAvailable();
#endif
    const int kMaxTotalJobs = gpu_hint ? 200000 : 90000;
    const int kMaxTargetsPerTrack = 14;

    struct WideViewCand {
      int kf = -1;
      Eigen::Vector3d X_c1 = Eigen::Vector3d::Zero();
      Eigen::Vector3d vw = Eigen::Vector3d::Zero();
      double x1 = 0.0, y1 = 0.0;
      double u_hi = 0.0, v_hi = 0.0;
      double sc = 3.0;
      float tpl_scale = 1.5f;
      double ref_score = 0.0;
    };
    struct WideTrackPlan {
      int pt_idx = -1;
      int ref_kf = -1;
      double ref_x1 = 0.0, ref_y1 = 0.0;
      double Z_ref = 0.0;
      int job_begin = 0;
      int job_end = 0;
    };
    struct WideJobMeta {
      int kf = -1;
      double sc = 3.0;
    };

    std::vector<PatchTemplate> prebuilt_tpls;
    std::vector<ZnccBatchJob> jobs;
    std::vector<WideJobMeta> metas;
    std::vector<WideTrackPlan> plans;
    prebuilt_tpls.reserve(std::min<size_t>(pt_order.size(), (size_t)max_wide_pts));
    jobs.reserve(std::min<size_t>(pt_order.size() * 8, (size_t)kMaxTotalJobs));
    metas.reserve(jobs.capacity());
    plans.reserve(prebuilt_tpls.capacity());

    std::vector<WideViewCand> cands;
    std::vector<int> tgt_indices;
    cands.reserve((size_t)M);
    tgt_indices.reserve((size_t)M);

    for (int pi : pt_order) {
      if ((int)plans.size() >= max_wide_pts || (int)jobs.size() >= kMaxTotalJobs) break;
      const BaPoint& pt = points[pi];

      // Mean viewing direction from UW observations defines the local fronto-parallel plane.
      Eigen::Vector3d n_sum = Eigen::Vector3d::Zero();
      for (const auto& ob : pt.obs) {
        if (ob.kf < 0 || ob.kf >= M) continue;
        const Eigen::Vector3d dv = C0_w[ob.kf] - pt.X;
        const double dn = dv.norm();
        if (std::isfinite(dn) && dn >= 0.05) n_sum += dv / dn;
      }
      const double nlen = n_sum.norm();
      if (!std::isfinite(nlen) || nlen < 1e-4) continue;
      const Eigen::Vector3d n_w = n_sum / nlen;

      cands.clear();
      for (int k = 0; k < M; ++k) {
        if (kf_to_img[k] < 0) continue;
        const Keyframe& kf = *kfs[k];
        const Eigen::Vector3d X_c1 = R_1w[k] * pt.X + t_1w[k];
        if (!X_c1.allFinite() || X_c1.z() < 0.08 || X_c1.z() > 2.5) continue;
        const double x1 = X_c1.x() / X_c1.z();
        const double y1 = X_c1.y() / X_c1.z();
        if (x1 * x1 + y1 * y1 > 2.25) continue;

        const Eigen::Vector3d dv = C1_w[k] - pt.X;
        const double dn = dv.norm();
        if (!std::isfinite(dn) || dn < 0.05) continue;
        const Eigen::Vector3d vw = dv / dn;
        const double vdot = vw.dot(n_w);
        if (vdot < 0.5) continue;

        const Eigen::Vector2d uv1 = cam1_kf[k].projectNormalized(x1, y1);
        const double sc = double(kf.wide_luma_scale);
        const double u_hi = (uv1.x() + 0.5) * sc - 0.5;
        const double v_hi = (uv1.y() + 0.5) * sc - 0.5;
        const float t_sc = std::clamp(kf.wide_luma_scale / 2.0f, 1.0f, 1.75f);
        const double margin = std::max(14.0, 4.0 * double(t_sc) + 2.0);
        if (!std::isfinite(u_hi) || !std::isfinite(v_hi) ||
            u_hi < margin || u_hi > double(kf.wide_luma_w - 1) - margin ||
            v_hi < margin || v_hi > double(kf.wide_luma_h - 1) - margin) {
          continue;
        }
        WideViewCand wc;
        wc.kf = k;
        wc.X_c1 = X_c1;
        wc.vw = vw;
        wc.x1 = x1;
        wc.y1 = y1;
        wc.u_hi = u_hi;
        wc.v_hi = v_hi;
        wc.sc = sc;
        wc.tpl_scale = t_sc;
        wc.ref_score = vdot / X_c1.z();
        cands.push_back(wc);
      }
      if (cands.size() < 2) continue;

      std::sort(cands.begin(), cands.end(),
                [](const WideViewCand& a, const WideViewCand& b) { return a.ref_score > b.ref_score; });

      int ref_slot = -1;
      PatchTemplate tpl;
      for (size_t ci = 0; ci < cands.size(); ++ci) {
        const Keyframe& kf_r = *kfs[cands[ci].kf];
        if (buildPatchTemplateFromImage(
                kf_r.wide_luma->data(), kf_r.wide_luma_w, kf_r.wide_luma_h,
                static_cast<float>(cands[ci].u_hi), static_cast<float>(cands[ci].v_hi),
                cands[ci].tpl_scale, tpl)) {
          ref_slot = (int)ci;
          break;
        }
      }
      if (ref_slot < 0) continue;

      const WideViewCand& ref = cands[(size_t)ref_slot];
      const Camera& c1_ref = cam1_kf[ref.kf];
      const double Z_ref = ref.X_c1.z();
      const Eigen::Vector3d m_ref = -(R_1w[ref.kf] * n_w);
      const double D_ref = m_ref.dot(ref.X_c1);
      if (!std::isfinite(D_ref) || D_ref <= 0.1 * ref.X_c1.norm()) continue;
      Eigen::Matrix<double, 3, 2> dP_ref;
      dP_ref.col(0) = Eigen::Vector3d(Z_ref, 0.0, 0.0) - (Z_ref / D_ref) * m_ref.x() * ref.X_c1;
      dP_ref.col(1) = Eigen::Vector3d(0.0, Z_ref, 0.0) - (Z_ref / D_ref) * m_ref.y() * ref.X_c1;

      const Eigen::Matrix2d Jd_ref = c1_ref.distortJacobian(ref.x1, ref.y1);
      Eigen::Matrix2d K_hi_ref;
      K_hi_ref.row(0) = (c1_ref.fx * ref.sc) * Jd_ref.row(0);
      K_hi_ref.row(1) = (c1_ref.fy * ref.sc) * Jd_ref.row(1);
      const double det_kref = K_hi_ref.determinant();
      if (!std::isfinite(det_kref) || std::fabs(det_kref) < 1e-6) continue;
      const Eigen::Matrix2d K_hi_ref_inv = K_hi_ref.inverse();

      tgt_indices.clear();
      for (size_t ci = 0; ci < cands.size(); ++ci) {
        if ((int)ci == ref_slot) continue;
        if (ref.vw.dot(cands[ci].vw) < 0.707) continue;  // <= 45 deg
        tgt_indices.push_back((int)ci);
      }
      if (tgt_indices.empty()) continue;

      // Sort by KF index before uniform subsampling so target views span the widest baseline.
      std::sort(tgt_indices.begin(), tgt_indices.end(),
                [&](int a, int b) { return cands[(size_t)a].kf < cands[(size_t)b].kf; });
      if ((int)tgt_indices.size() > kMaxTargetsPerTrack) {
        std::vector<int> sub;
        sub.reserve((size_t)kMaxTargetsPerTrack);
        for (int s = 0; s < kMaxTargetsPerTrack; ++s) {
          sub.push_back(tgt_indices[(size_t)((s * (int)tgt_indices.size()) / kMaxTargetsPerTrack)]);
        }
        tgt_indices.swap(sub);
      }

      const int tpl_id = (int)prebuilt_tpls.size();
      const int j_begin = (int)jobs.size();
      for (int ci : tgt_indices) {
        if ((int)jobs.size() >= kMaxTotalJobs) break;
        const WideViewCand& tgt = cands[(size_t)ci];
        const Camera& c1_j = cam1_kf[tgt.kf];
        const double Z_j = tgt.X_c1.z();
        const Eigen::Matrix3d R_j_ref = R_1w[tgt.kf] * R_1w[ref.kf].transpose();
        const Eigen::Matrix<double, 3, 2> dP_j = R_j_ref * dP_ref;
        const double iz_j = 1.0 / Z_j;
        Eigen::Matrix<double, 2, 3> J_proj_j;
        J_proj_j << iz_j, 0.0, -tgt.x1 * iz_j,
                    0.0, iz_j, -tgt.y1 * iz_j;
        const Eigen::Matrix2d H_norm = J_proj_j * dP_j;
        const Eigen::Matrix2d Jd_j = c1_j.distortJacobian(tgt.x1, tgt.y1);
        Eigen::Matrix2d K_hi_j;
        K_hi_j.row(0) = (c1_j.fx * tgt.sc) * Jd_j.row(0);
        K_hi_j.row(1) = (c1_j.fy * tgt.sc) * Jd_j.row(1);
        const Eigen::Matrix2d A = K_hi_j * H_norm * K_hi_ref_inv;

        const double detA = A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0);
        if (!std::isfinite(detA) || detA <= 0.0) continue;
        const double s1 = A.squaredNorm();
        const double discA = std::sqrt(std::max(0.0, s1 * s1 - 4.0 * detA * detA));
        const double sv_max = std::sqrt(0.5 * (s1 + discA));
        const double sv_min = std::sqrt(std::max(0.0, 0.5 * (s1 - discA)));
        if (!std::isfinite(sv_max) || !std::isfinite(sv_min) ||
            sv_min < 0.55 || sv_max > 1.65) {
          continue;
        }

        const float max_sh = std::clamp(3.0f * float(tgt.sc), 5.0f, 9.0f);
        ZnccBatchJob jb;
        jb.ref_img_idx = kf_to_img[ref.kf];
        jb.tgt_img_idx = kf_to_img[tgt.kf];
        jb.ref_u = static_cast<float>(ref.u_hi);
        jb.ref_v = static_cast<float>(ref.v_hi);
        jb.tgt_u = static_cast<float>(tgt.u_hi);
        jb.tgt_v = static_cast<float>(tgt.v_hi);
        jb.a00 = static_cast<float>(A(0, 0));
        jb.a01 = static_cast<float>(A(0, 1));
        jb.a10 = static_cast<float>(A(1, 0));
        jb.a11 = static_cast<float>(A(1, 1));
        jb.max_shift_px = max_sh;
        jb.min_zncc = 0.82f;
        jb.tpl_scale = ref.tpl_scale;
        jb.tpl_id = tpl_id;
        jobs.push_back(jb);
        metas.push_back(WideJobMeta{tgt.kf, tgt.sc});
      }

      if ((int)jobs.size() > j_begin) {
        prebuilt_tpls.push_back(tpl);
        plans.push_back(WideTrackPlan{pi, ref.kf, ref.x1, ref.y1, Z_ref, j_begin, (int)jobs.size()});
      }
    }

    if (jobs.empty()) return;

    std::vector<ZnccBatchResult> results;
    runZnccBatch(images, jobs, &prebuilt_tpls, num_threads, results, out_used_gpu);

    struct AlignedWide {
      int kf = -1;
      Eigen::Vector2d un1 = Eigen::Vector2d::Zero();
      double zncc = 1.0;
      double shift_640 = 0.0;
      bool is_ref = false;
    };

    std::vector<WideBaPoint> cand_tracks;
    cand_tracks.reserve(plans.size());
    std::vector<double> tri_rms_list;
    std::vector<double> cross_shift_list;
    std::vector<double> dx_m_list;
    tri_rms_list.reserve(plans.size());
    cross_shift_list.reserve(plans.size() * 4);
    dx_m_list.reserve(plans.size());

    std::vector<AlignedWide> aligned;
    std::vector<AlignedWide> kept;
    aligned.reserve(24);
    kept.reserve(24);

    for (const auto& tp : plans) {
      const BaPoint& pt = points[tp.pt_idx];
      aligned.clear();
      aligned.push_back(AlignedWide{tp.ref_kf, Eigen::Vector2d(tp.ref_x1, tp.ref_y1), 1.0, 0.0, true});

      for (int ji = tp.job_begin; ji < tp.job_end; ++ji) {
        const auto& r = results[(size_t)ji];
        if (!r.valid || !std::isfinite(r.du) || !std::isfinite(r.dv) || r.zncc < 0.82f) continue;
        const auto& jb = jobs[(size_t)ji];
        const auto& jm = metas[(size_t)ji];
        const double u_hi_meas = double(jb.tgt_u) + double(r.du);
        const double v_hi_meas = double(jb.tgt_v) + double(r.dv);
        const double u640_meas = (u_hi_meas + 0.5) / jm.sc - 0.5;
        const double v640_meas = (v_hi_meas + 0.5) / jm.sc - 0.5;
        const Eigen::Vector2d un1_meas = cam1_kf[jm.kf].undistort(u640_meas, v640_meas);
        if (!un1_meas.allFinite()) continue;
        const double shift_640 = std::hypot(double(r.du), double(r.dv)) / jm.sc;
        if (!std::isfinite(shift_640) || shift_640 > 3.5 * focal_ratio) continue;
        aligned.push_back(AlignedWide{jm.kf, un1_meas, double(r.zncc), shift_640, false});
      }
      if (aligned.size() < 2) continue;

      // Triangulate independent Wide 3D point from widest-baseline aligned pair + 4-iter 3x3 GN.
      int ba = -1, bb = -1;
      double best_base = 0.0;
      for (size_t i = 0; i < aligned.size(); ++i) {
        for (size_t j = i + 1; j < aligned.size(); ++j) {
          const double b = (C1_w[aligned[j].kf] - C1_w[aligned[i].kf]).norm();
          if (b > best_base) {
            best_base = b;
            ba = (int)i;
            bb = (int)j;
          }
        }
      }
      if (ba < 0 || bb < 0 || best_base < 1e-3) continue;

      Eigen::Vector3d X_w;
      if (!triangulateTwoView(R_1w[aligned[ba].kf], t_1w[aligned[ba].kf], aligned[ba].un1,
                              R_1w[aligned[bb].kf], t_1w[aligned[bb].kf], aligned[bb].un1, X_w)) {
        continue;
      }

      for (int gn = 0; gn < 4; ++gn) {
        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
        Eigen::Vector3d g = Eigen::Vector3d::Zero();
        for (const auto& ao : aligned) {
          const Eigen::Vector3d xc = R_1w[ao.kf] * X_w + t_1w[ao.kf];
          if (xc.z() <= 0.05) continue;
          const Camera& ci = cam1_kf[ao.kf];
          const double iz = 1.0 / xc.z();
          const double xn = xc.x() * iz;
          const double yn = xc.y() * iz;
          const Eigen::Vector2d r2(ci.fx * (xn - ao.un1.x()), ci.fy * (yn - ao.un1.y()));
          Eigen::Matrix<double, 2, 3> Jp;
          Jp << ci.fx * iz, 0.0, -ci.fx * xn * iz,
                0.0, ci.fy * iz, -ci.fy * yn * iz;
          const Eigen::Matrix<double, 2, 3> J = Jp * R_1w[ao.kf];
          H.noalias() += J.transpose() * J;
          g.noalias() += J.transpose() * r2;
        }
        H.diagonal().array() += 1e-6;
        const Eigen::Vector3d dX = H.ldlt().solve(-g);
        if (!dX.allFinite() || dX.norm() > 0.15) break;
        X_w += dX;
        if (dX.norm() < 1e-6) break;
      }
      if (!X_w.allFinite()) continue;

      const double max_err_640 = (aligned.size() >= 3) ? 1.25 : 0.85;
      kept.clear();
      double se = 0.0;
      double min_tgt_zncc = 1.0;
      for (const auto& ao : aligned) {
        const Eigen::Vector3d xc = R_1w[ao.kf] * X_w + t_1w[ao.kf];
        if (!xc.allFinite() || xc.z() < 0.06 || xc.z() > 4.0) continue;
        const Camera& ci = cam1_kf[ao.kf];
        const double du = ci.fx * (xc.x() / xc.z() - ao.un1.x());
        const double dv = ci.fy * (xc.y() / xc.z() - ao.un1.y());
        const double err = std::hypot(du, dv);
        if (!std::isfinite(err) || err > max_err_640) continue;
        se += du * du + dv * dv;
        if (!ao.is_ref && ao.zncc < min_tgt_zncc) min_tgt_zncc = ao.zncc;
        kept.push_back(ao);
      }
      if (kept.size() < 2) continue;

      double max_para = 0.0;
      for (size_t i = 0; i < kept.size(); ++i) {
        for (size_t j = i + 1; j < kept.size(); ++j) {
          const double a = parallaxDeg(X_w, C1_w[kept[i].kf], C1_w[kept[j].kf]);
          if (a > max_para) max_para = a;
        }
      }
      const double dx_m = (X_w - pt.X).norm();
      if (kept.size() >= 3) {
        if (max_para < 3.0 || dx_m > 0.035) continue;
      } else {
        if (max_para < 8.0 || min_tgt_zncc < 0.84 || dx_m > 0.025) continue;
      }

      const Eigen::Vector3d Xw_c1_ref = R_1w[tp.ref_kf] * X_w + t_1w[tp.ref_kf];
      const double z_ratio = Xw_c1_ref.z() / tp.Z_ref;
      if (!std::isfinite(z_ratio) || z_ratio < 0.85 || z_ratio > 1.18) continue;

      WideBaPoint wp;
      wp.X = X_w;
      wp.valid = true;
      wp.parent_pt_idx = tp.pt_idx;
      wp.in_roi = pt.in_roi;
      wp.spans_loop = pt.spans_loop;
      wp.has_laser_depth = pt.has_laser_depth;
      wp.obs.reserve(kept.size());
      for (const auto& ao : kept) {
        wp.obs.push_back({ao.kf, ao.un1.x(), ao.un1.y(), pt.in_roi});
        if (!ao.is_ref) cross_shift_list.push_back(ao.shift_640);
      }
      tri_rms_list.push_back(std::sqrt(se / double(kept.size())));
      dx_m_list.push_back(dx_m);
      cand_tracks.push_back(std::move(wp));
    }

    if (cand_tracks.size() < 12 || tri_rms_list.empty() || cross_shift_list.empty() || dx_m_list.empty()) {
      return;
    }

    auto medianOf = [](std::vector<double>& v) -> double {
      const size_t mid = v.size() / 2;
      std::nth_element(v.begin(), v.begin() + mid, v.end());
      return v[mid];
    };
    const double med_tri_rms = medianOf(tri_rms_list);
    const double med_cross_shift = medianOf(cross_shift_list);
    const double med_dx_m = medianOf(dx_m_list);
    const double max_cross_shift = 1.0 * focal_ratio;
    const double max_tri_rms = 0.55 * focal_ratio;
    if (!std::isfinite(med_tri_rms) || !std::isfinite(med_cross_shift) || !std::isfinite(med_dx_m) ||
        med_tri_rms > max_tri_rms || med_cross_shift > max_cross_shift || med_dx_m > 0.006) {
      GBALOGW("Wide 1920x1440 FullImg BA safety gate skipped %zu tracks (medTri=%.2fpx/%.2f medShift=%.2fpx/%.2f medDx=%.1fmm/6.0mm)",
              cand_tracks.size(), med_tri_rms, max_tri_rms, med_cross_shift, max_cross_shift, med_dx_m * 1000.0);
      return;
    }

    out_wide_points = std::move(cand_tracks);
  }

  /// Computes final raw Wide reprojection RMS in native Wide hi-res pixels (e.g. 1920x1440 px).
  static double computeWideRawRmsHiPx(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam1,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      const std::vector<WideBaPoint>& wide_points) {
    double se = 0.0;
    int cnt = 0;
    for (const auto& wp : wide_points) {
      if (!wp.valid) continue;
      for (const auto& ob : wp.obs) {
        const Keyframe& kf = *kfs[ob.kf];
        const Eigen::Vector3d xc0 = R_cw[ob.kf] * wp.X + t_cw[ob.kf];
        const Eigen::Vector3d xc1 = kf.wide_R_10 * xc0 + kf.wide_t_10;
        if (xc1.z() <= 1e-4) continue;
        const Camera c1 = cam1.withFocusCorrection(kf.wide_fx_sc, kf.wide_fy_sc, kf.wide_dcx, kf.wide_dcy);
        const double sc = (kf.wide_luma_scale > 0.5f) ? double(kf.wide_luma_scale)
                          : ((kf.wide_patch_scale > 0.5f) ? double(kf.wide_patch_scale) : 3.0);
        const double du = c1.fx * sc * (xc1.x() / xc1.z() - ob.un_x);
        const double dv = c1.fy * sc * (xc1.y() / xc1.z() - ob.un_y);
        se += du * du + dv * dv;
        ++cnt;
      }
    }
    return cnt > 0 ? std::sqrt(se / double(cnt)) : 0.0;
  }

  /// Phase 5C: Lightweight PoseLib p4pf focal-breathing diagnostic on up to 8 well-observed Wide KFs.
  /// Returns median recovered `f_est / f_nom` (1.0 when unavailable or < 2 valid Wide KFs).
  static double estimateWideP4pfFocalScale(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam1,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      const std::vector<WideBaPoint>& wide_points) {
#ifndef GLOBAL_RACO_BA_NO_POSELIB
    const int M = (int)kfs.size();
    if (M < 2 || wide_points.empty() || cam1.fx <= 10.0 || cam1.fy <= 10.0) return 1.0;

    std::vector<std::vector<std::pair<Eigen::Vector2d, Eigen::Vector3d>>> kf_obs((size_t)M);
    for (const auto& wp : wide_points) {
      if (!wp.valid || !wp.X.allFinite()) continue;
      for (const auto& ob : wp.obs) {
        if (ob.kf < 0 || ob.kf >= M || !kfs[ob.kf]->has_wide) continue;
        if (!std::isfinite(ob.un_x) || !std::isfinite(ob.un_y)) continue;
        kf_obs[(size_t)ob.kf].emplace_back(Eigen::Vector2d(ob.un_x, ob.un_y), wp.X);
      }
    }

    std::vector<int> rich_kfs;
    for (int k = 0; k < M; ++k) {
      if (kf_obs[(size_t)k].size() >= 12) rich_kfs.push_back(k);
    }
    if (rich_kfs.size() < 2) return 1.0;

    // Sample up to 8 evenly spaced rich Wide KFs across the capture.
    std::vector<int> sampled;
    const int max_kfs = 8;
    if ((int)rich_kfs.size() <= max_kfs) {
      sampled = rich_kfs;
    } else {
      for (int s = 0; s < max_kfs; ++s) {
        sampled.push_back(rich_kfs[(size_t)((s * (int)rich_kfs.size()) / max_kfs)]);
      }
    }

    std::vector<double> focal_scales;
    focal_scales.reserve(sampled.size());
    for (int k : sampled) {
      const Keyframe& kf = *kfs[k];
      const Camera c1 = cam1.withFocusCorrection(kf.wide_fx_sc, kf.wide_fy_sc, kf.wide_dcx, kf.wide_dcy);
      const double f_nom = 0.5 * (c1.fx + c1.fy);
      if (!std::isfinite(f_nom) || f_nom <= 10.0) continue;
      const Eigen::Matrix3d R_1w = kf.wide_R_10 * R_cw[k];

      const auto& obs = kf_obs[(size_t)k];
      const size_t n_use = std::min<size_t>(obs.size(), 48);
      std::vector<Eigen::Vector2d> x(n_use);
      std::vector<Eigen::Vector3d> X(n_use);
      for (size_t i = 0; i < n_use; ++i) {
        const size_t src_i = (i * obs.size()) / n_use;
        x[i] = Eigen::Vector2d(f_nom * obs[src_i].first.x(), f_nom * obs[src_i].first.y());
        X[i] = obs[src_i].second;
      }

      double best_f = f_nom;
      int best_inl = -1;
      for (int it = 0; it < 24; ++it) {
        std::vector<Eigen::Vector2d> xs(4);
        std::vector<Eigen::Vector3d> Xs(4);
        bool distinct = true;
        size_t idxs[4];
        for (int c = 0; c < 4; ++c) {
          idxs[c] = (static_cast<size_t>(it) * 7 + static_cast<size_t>(c) * 5 + static_cast<size_t>(c * c)) % n_use;
          for (int p = 0; p < c; ++p) if (idxs[p] == idxs[c]) distinct = false;
          xs[c] = x[idxs[c]];
          Xs[c] = X[idxs[c]];
        }
        if (!distinct) continue;
        std::vector<poselib::CameraPose> poses;
        std::vector<double> focals;
        poselib::p4pf(xs, Xs, &poses, &focals, true);
        for (size_t s = 0; s < poses.size() && s < focals.size(); ++s) {
          if (!std::isfinite(focals[s]) || focals[s] < f_nom * 0.80 || focals[s] > f_nom * 1.20) continue;
          const Eigen::Matrix3d R_est = poses[s].R();
          if (!R_est.allFinite()) continue;
          const double r_err = logSO3(R_est.transpose() * R_1w).norm();
          if (!std::isfinite(r_err) || r_err > 10.0 * M_PI / 180.0) continue;
          int inl = 0;
          for (size_t i = 0; i < n_use; ++i) {
            const Eigen::Vector3d q = R_est * X[i] + poses[s].t;
            if (q.z() <= 0.05) continue;
            const double du = focals[s] * (q.x() / q.z()) - x[i].x();
            const double dv = focals[s] * (q.y() / q.z()) - x[i].y();
            if (du * du + dv * dv < 6.25) ++inl;
          }
          if (inl > best_inl) {
            best_inl = inl;
            best_f = focals[s];
          }
        }
      }
      if (best_inl >= std::max(8, (int)(n_use / 2))) {
        focal_scales.push_back(best_f / f_nom);
      }
    }
    if (focal_scales.size() < 2) return 1.0;
    std::sort(focal_scales.begin(), focal_scales.end());
    return focal_scales[focal_scales.size() / 2];
#else
    (void)kfs; (void)cam1; (void)R_cw; (void)t_cw; (void)wide_points;
    return 1.0;
#endif
  }

  static void retriangulateAndPrune(
      const std::vector<std::vector<float>>& work_un,
      const Camera& cam,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      std::vector<BaPoint>& points,
      double max_reproj_px,
      double min_angle_deg,
      const std::vector<const Keyframe*>* kfs_opt = nullptr) {
    const int M = (int)R_cw.size();
    std::vector<Eigen::Vector3d> C_w((size_t)M);
    std::vector<Camera> cam0_kf((size_t)M, cam);
    for (int i = 0; i < M; ++i) {
      C_w[i] = -R_cw[i].transpose() * t_cw[i];
      if (kfs_opt && i < (int)kfs_opt->size() && (*kfs_opt)[i]) {
        const auto& kf = *(*kfs_opt)[i];
        cam0_kf[i] = cam.withFocusCorrection(kf.cam0_fx_sc, kf.cam0_fy_sc, kf.cam0_dcx, kf.cam0_dcy);
      }
    }

    for (auto& pt : points) {
      if (!pt.valid) continue;
      std::vector<TrackObs> kept;
      kept.reserve(pt.obs.size());
      double se_before = 0.0;
      for (const auto& ob : pt.obs) {
        const Eigen::Vector3d xc = R_cw[ob.kf] * pt.X + t_cw[ob.kf];
        if (xc.z() < 0.05 || xc.z() > 12.0) continue;
        const Camera& c0 = cam0_kf[ob.kf];
        const double du = c0.fx * (xc.x() / xc.z() - double(work_un[ob.kf][ob.kp * 2]));
        const double dv = c0.fy * (xc.y() / xc.z() - double(work_un[ob.kf][ob.kp * 2 + 1]));
        const double err = std::hypot(du, dv);
        if (std::isfinite(err) && err <= max_reproj_px) {
          kept.push_back(ob);
          se_before += du * du + dv * dv;
        }
      }
      if (kept.size() < 2) {
        pt.valid = false;
        continue;
      }

      const bool pruned = (kept.size() < pt.obs.size());
      const double rms_before = std::sqrt(se_before / double(kept.size()));
      // Actually re-triangulate surviving tracks whenever an outlier was pruned or RMS is loose.
      if (pruned || rms_before > 0.8) {
        Eigen::Vector3d X_cand = pt.X;
        if (rms_before > 2.5) {
          int ba = -1, bb = -1;
          double best_b = 0.0;
          for (size_t i = 0; i < kept.size(); ++i) {
            for (size_t j = i + 1; j < kept.size(); ++j) {
              const double b = (C_w[kept[j].kf] - C_w[kept[i].kf]).norm();
              if (b > best_b) { best_b = b; ba = (int)i; bb = (int)j; }
            }
          }
          if (ba >= 0 && bb >= 0) {
            const Eigen::Vector2d ua(work_un[kept[ba].kf][kept[ba].kp * 2],
                                     work_un[kept[ba].kf][kept[ba].kp * 2 + 1]);
            const Eigen::Vector2d ub(work_un[kept[bb].kf][kept[bb].kp * 2],
                                     work_un[kept[bb].kf][kept[bb].kp * 2 + 1]);
            Eigen::Vector3d X_dlt;
            if (triangulateTwoView(R_cw[kept[ba].kf], t_cw[kept[ba].kf], ua,
                                   R_cw[kept[bb].kf], t_cw[kept[bb].kf], ub, X_dlt)) {
              X_cand = X_dlt;
            }
          }
        }
        bool gn_ok = true;
        for (int gn = 0; gn < 4; ++gn) {
          Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
          Eigen::Vector3d g = Eigen::Vector3d::Zero();
          for (const auto& ob : kept) {
            const Eigen::Vector3d xc = R_cw[ob.kf] * X_cand + t_cw[ob.kf];
            if (xc.z() <= 0.05) continue;
            const Camera& c0 = cam0_kf[ob.kf];
            const double iz = 1.0 / xc.z();
            const double xn = xc.x() * iz;
            const double yn = xc.y() * iz;
            const Eigen::Vector2d r2(
                c0.fx * (xn - double(work_un[ob.kf][ob.kp * 2])),
                c0.fy * (yn - double(work_un[ob.kf][ob.kp * 2 + 1])));
            Eigen::Matrix<double, 2, 3> Jp;
            Jp << c0.fx * iz, 0.0, -c0.fx * xn * iz,
                  0.0, c0.fy * iz, -c0.fy * yn * iz;
            const Eigen::Matrix<double, 2, 3> J = Jp * R_cw[ob.kf];
            H.noalias() += J.transpose() * J;
            g.noalias() += J.transpose() * r2;
          }
          H.diagonal().array() += 1e-6;
          const Eigen::Vector3d dX = H.ldlt().solve(-g);
          if (!dX.allFinite() || dX.norm() > 0.25) { gn_ok = false; break; }
          X_cand += dX;
          if (dX.norm() < 1e-6) break;
        }
        if (gn_ok && X_cand.allFinite()) {
          std::vector<TrackObs> kept_new;
          kept_new.reserve(kept.size());
          double se_after = 0.0;
          for (const auto& ob : kept) {
            const Eigen::Vector3d xc = R_cw[ob.kf] * X_cand + t_cw[ob.kf];
            if (xc.z() < 0.05 || xc.z() > 12.0) continue;
            const Camera& c0 = cam0_kf[ob.kf];
            const double du = c0.fx * (xc.x() / xc.z() - double(work_un[ob.kf][ob.kp * 2]));
            const double dv = c0.fy * (xc.y() / xc.z() - double(work_un[ob.kf][ob.kp * 2 + 1]));
            const double err = std::hypot(du, dv);
            if (std::isfinite(err) && err <= max_reproj_px) {
              kept_new.push_back(ob);
              se_after += du * du + dv * dv;
            }
          }
          if (kept_new.size() >= 2) {
            const double rms_after = std::sqrt(se_after / double(kept_new.size()));
            if (std::isfinite(rms_after) &&
                (rms_after <= rms_before + 1e-6 || (pruned && rms_after <= max_reproj_px))) {
              pt.X = X_cand;
              kept = std::move(kept_new);
            }
          }
        }
      }

      double max_ang = 0.0;
      for (size_t i = 0; i < kept.size(); ++i) {
        for (size_t j = i + 1; j < kept.size(); ++j) {
          const double a = parallaxDeg(pt.X, C_w[kept[i].kf], C_w[kept[j].kf]);
          if (a > max_ang) max_ang = a;
        }
      }
      if (max_ang < min_angle_deg) {
        pt.valid = false;
        continue;
      }
      pt.obs = std::move(kept);
    }
  }

  /// Re-triangulates and prunes Wide 1920x1440 tracks after Pass 2 before RMS evaluation & export.
  static void retriangulateAndPruneWide(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam1,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      std::vector<WideBaPoint>& wide_points,
      double max_reproj_640,
      double min_angle_deg) {
    const int M = (int)kfs.size();
    std::vector<Eigen::Matrix3d> R_1w((size_t)M, Eigen::Matrix3d::Identity());
    std::vector<Eigen::Vector3d> t_1w((size_t)M, Eigen::Vector3d::Zero());
    std::vector<Eigen::Vector3d> C1_w((size_t)M, Eigen::Vector3d::Zero());
    std::vector<Camera> cam1_kf((size_t)M, cam1);
    for (int i = 0; i < M; ++i) {
      const Keyframe& kf = *kfs[i];
      if (!kf.has_wide) continue;
      R_1w[i] = kf.wide_R_10 * R_cw[i];
      t_1w[i] = kf.wide_R_10 * t_cw[i] + kf.wide_t_10;
      C1_w[i] = -R_1w[i].transpose() * t_1w[i];
      cam1_kf[i] = cam1.withFocusCorrection(kf.wide_fx_sc, kf.wide_fy_sc, kf.wide_dcx, kf.wide_dcy);
    }

    for (auto& wp : wide_points) {
      if (!wp.valid) continue;
      std::vector<WideObs> kept;
      kept.reserve(wp.obs.size());
      double se_before = 0.0;
      for (const auto& ob : wp.obs) {
        if (ob.kf < 0 || ob.kf >= M) continue;
        const Eigen::Vector3d xc = R_1w[ob.kf] * wp.X + t_1w[ob.kf];
        if (!xc.allFinite() || xc.z() < 0.06 || xc.z() > 4.0) continue;
        const Camera& c1 = cam1_kf[ob.kf];
        const double du = c1.fx * (xc.x() / xc.z() - ob.un_x);
        const double dv = c1.fy * (xc.y() / xc.z() - ob.un_y);
        const double err = std::hypot(du, dv);
        if (std::isfinite(err) && err <= max_reproj_640) {
          kept.push_back(ob);
          se_before += du * du + dv * dv;
        }
      }
      if (kept.size() < 2) {
        wp.valid = false;
        continue;
      }
      const bool pruned = (kept.size() < wp.obs.size());
      const double rms_before = std::sqrt(se_before / double(kept.size()));
      if (pruned || rms_before > 0.6) {
        Eigen::Vector3d X_cand = wp.X;
        bool gn_ok = true;
        for (int gn = 0; gn < 4; ++gn) {
          Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
          Eigen::Vector3d g = Eigen::Vector3d::Zero();
          for (const auto& ob : kept) {
            const Eigen::Vector3d xc = R_1w[ob.kf] * X_cand + t_1w[ob.kf];
            if (xc.z() <= 0.05) continue;
            const Camera& c1 = cam1_kf[ob.kf];
            const double iz = 1.0 / xc.z();
            const double xn = xc.x() * iz;
            const double yn = xc.y() * iz;
            const Eigen::Vector2d r2(c1.fx * (xn - ob.un_x), c1.fy * (yn - ob.un_y));
            Eigen::Matrix<double, 2, 3> Jp;
            Jp << c1.fx * iz, 0.0, -c1.fx * xn * iz,
                  0.0, c1.fy * iz, -c1.fy * yn * iz;
            const Eigen::Matrix<double, 2, 3> J = Jp * R_1w[ob.kf];
            H.noalias() += J.transpose() * J;
            g.noalias() += J.transpose() * r2;
          }
          H.diagonal().array() += 1e-6;
          const Eigen::Vector3d dX = H.ldlt().solve(-g);
          if (!dX.allFinite() || dX.norm() > 0.15) { gn_ok = false; break; }
          X_cand += dX;
          if (dX.norm() < 1e-6) break;
        }
        if (gn_ok && X_cand.allFinite()) {
          std::vector<WideObs> kept_new;
          kept_new.reserve(kept.size());
          double se_after = 0.0;
          for (const auto& ob : kept) {
            const Eigen::Vector3d xc = R_1w[ob.kf] * X_cand + t_1w[ob.kf];
            if (!xc.allFinite() || xc.z() < 0.06 || xc.z() > 4.0) continue;
            const Camera& c1 = cam1_kf[ob.kf];
            const double du = c1.fx * (xc.x() / xc.z() - ob.un_x);
            const double dv = c1.fy * (xc.y() / xc.z() - ob.un_y);
            const double err = std::hypot(du, dv);
            if (std::isfinite(err) && err <= max_reproj_640) {
              kept_new.push_back(ob);
              se_after += du * du + dv * dv;
            }
          }
          if (kept_new.size() >= 2) {
            const double rms_after = std::sqrt(se_after / double(kept_new.size()));
            if (std::isfinite(rms_after) && rms_after <= rms_before + 1e-6) {
              wp.X = X_cand;
              kept = std::move(kept_new);
            }
          }
        }
      }
      double max_ang = 0.0;
      for (size_t i = 0; i < kept.size(); ++i) {
        for (size_t j = i + 1; j < kept.size(); ++j) {
          const double a = parallaxDeg(wp.X, C1_w[kept[i].kf], C1_w[kept[j].kf]);
          if (a > max_ang) max_ang = a;
        }
      }
      if (max_ang < min_angle_deg) {
        wp.valid = false;
        continue;
      }
      wp.obs = std::move(kept);
    }
  }

  static double computeRawRmsPx(
      const std::vector<std::vector<float>>& work_un,
      const Camera& cam,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      const std::vector<BaPoint>& points,
      const std::vector<const Keyframe*>* kfs_opt = nullptr) {
    const int M = (int)R_cw.size();
    std::vector<Camera> cam0_kf((size_t)M, cam);
    if (kfs_opt) {
      for (int i = 0; i < M && i < (int)kfs_opt->size(); ++i) {
        if ((*kfs_opt)[i]) {
          const auto& kf = *(*kfs_opt)[i];
          cam0_kf[i] = cam.withFocusCorrection(kf.cam0_fx_sc, kf.cam0_fy_sc, kf.cam0_dcx, kf.cam0_dcy);
        }
      }
    }
    double se = 0.0;
    int cnt = 0;
    for (const auto& pt : points) {
      if (!pt.valid) continue;
      for (const auto& ob : pt.obs) {
        const Eigen::Vector3d xc = R_cw[ob.kf] * pt.X + t_cw[ob.kf];
        if (xc.z() <= 1e-4) continue;
        const Camera& c0 = cam0_kf[ob.kf];
        const double du = c0.fx * (xc.x() / xc.z() - double(work_un[ob.kf][ob.kp * 2]));
        const double dv = c0.fy * (xc.y() / xc.z() - double(work_un[ob.kf][ob.kp * 2 + 1]));
        se += du * du + dv * dv;
        ++cnt;
      }
    }
    return cnt > 0 ? std::sqrt(se / double(cnt)) : 0.0;
  }

  static double computePathLength(
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw) {
    double len = 0.0;
    for (size_t i = 1; i < R_cw.size(); ++i) {
      const Eigen::Vector3d c0 = -R_cw[i - 1].transpose() * t_cw[i - 1];
      const Eigen::Vector3d c1 = -R_cw[i].transpose() * t_cw[i];
      len += (c1 - c0).norm();
    }
    return len;
  }

  static double huberCost(double e, double d) {
    return (e <= d) ? (0.5 * e * e) : (d * (e - 0.5 * d));
  }

  static double huberWeight(double e, double d) {
    return (e <= d) ? 1.0 : (d / std::max(e, 1e-12));
  }

  /// Helper: invert 3x3 SPD world Fisher information H_pp (m^-2) into symmetric covariance
  /// Sigma_3D = H_pp^{-1} (m^2) and worst-axis 1-sigma std sqrt(lambda_max(Sigma_3D)).
  static bool invertPointInfo3x3(
      const Eigen::Matrix3d& H_pp,
      float out_cov6[6],
      float& out_sigma_max_m) {
    if (!H_pp.allFinite()) return false;
    const Eigen::Matrix3d Hs = 0.5 * (H_pp + H_pp.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(Hs);
    if (es.info() != Eigen::Success) return false;
    const Eigen::Vector3d ev = es.eigenvalues();
    if (!ev.allFinite() || ev[0] <= 1.0) return false; // > 1.0 m worst-axis 1-sigma => degenerate
    const Eigen::Matrix3d V = es.eigenvectors();
    const Eigen::Vector3d inv_ev(1.0 / ev[0], 1.0 / ev[1], 1.0 / ev[2]);
    const Eigen::Matrix3d S = V * inv_ev.asDiagonal() * V.transpose();
    if (!S.allFinite()) return false;
    out_cov6[0] = static_cast<float>(S(0, 0));
    out_cov6[1] = static_cast<float>(0.5 * (S(0, 1) + S(1, 0)));
    out_cov6[2] = static_cast<float>(0.5 * (S(0, 2) + S(2, 0)));
    out_cov6[3] = static_cast<float>(S(1, 1));
    out_cov6[4] = static_cast<float>(0.5 * (S(1, 2) + S(2, 1)));
    out_cov6[5] = static_cast<float>(S(2, 2));
    out_sigma_max_m = static_cast<float>(std::sqrt(inv_ev[0]));
    return std::isfinite(out_sigma_max_m);
  }

  /// Exports every valid globally bundle-adjusted 3D landmark (Ultrawide + optional converged
  /// 1920x1440 Wide points) with multi-view averaged XFeat descriptors, diverse viewing-cone
  /// directions (up to 4), sharpest 2D covariance, exact RaCo-propagated 3x3 world covariance
  /// Sigma_3D = H_pp^{-1}, max triangulation parallax, per-track RMS reprojection error, and
  /// source observation links.
  static std::vector<OptPoint> exportOptimizedPoints(
      const std::vector<const Keyframe*>& kfs,
      const std::vector<std::vector<float>>& work_un,
      const Camera& cam,
      const std::vector<int>& sel,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      const std::vector<Eigen::Vector3d>& opt_p_CinW,
      const std::vector<BaPoint>& points,
      const Options& opt,
      const std::vector<WideBaPoint>* wide_points = nullptr,
      const Camera* cam1 = nullptr,
      int* out_wide_exported = nullptr,
      const std::vector<std::vector<float>>* override_laser_z = nullptr) {
    if (out_wide_exported) *out_wide_exported = 0;
    std::vector<OptPoint> out;
    out.reserve(points.size() + (wide_points ? wide_points->size() : 0));
    std::vector<int> valid_kfs;
    valid_kfs.reserve(32);

    // Cache averaged L2-normalized descriptors per UW BaPoint index so converged Wide points can
    // inherit their parent UW track's exact XFeat descriptor even if parent was later modified.
    std::vector<std::array<float, kDescDim>> parent_descs;
    std::vector<uint8_t> parent_has_desc;
    if (wide_points && !wide_points->empty()) {
      parent_descs.resize(points.size());
      parent_has_desc.assign(points.size(), 0u);
    }

    // Pre-index coupled Wide tracks onto their parent UW landmarks so coupled UW+Wide
    // landmarks export ONE fused 3D vertex carrying the full combined UW+Wide Fisher precision!
    std::vector<std::vector<size_t>> coupled_wide_by_pt;
    std::vector<uint8_t> wide_is_coupled;
    std::vector<Eigen::Matrix3d> R_1w_exp;
    std::vector<Eigen::Vector3d> t_1w_exp;
    std::vector<Camera> cam1_kf_exp;
    int w_coupled_exported = 0;
    if (wide_points && !wide_points->empty() && cam1 && cam1->fx > 10.0 && cam1->fy > 10.0) {
      const int M_exp = (int)kfs.size();
      R_1w_exp.assign((size_t)M_exp, Eigen::Matrix3d::Identity());
      t_1w_exp.assign((size_t)M_exp, Eigen::Vector3d::Zero());
      cam1_kf_exp.assign((size_t)M_exp, *cam1);
      for (int i = 0; i < M_exp; ++i) {
        const Keyframe& kf = *kfs[i];
        if (!kf.has_wide) continue;
        R_1w_exp[i] = kf.wide_R_10 * R_cw[i];
        t_1w_exp[i] = kf.wide_R_10 * t_cw[i] + kf.wide_t_10;
        cam1_kf_exp[i] = cam1->withFocusCorrection(kf.wide_fx_sc, kf.wide_fy_sc, kf.wide_dcx, kf.wide_dcy);
      }
      coupled_wide_by_pt.resize(points.size());
      wide_is_coupled.assign(wide_points->size(), 0u);
      for (size_t wi = 0; wi < wide_points->size(); ++wi) {
        const auto& wp = (*wide_points)[wi];
        if (!wp.valid || !wp.X.allFinite() || wp.obs.size() < 2) continue;
        if (wp.parent_pt_idx >= 0 && wp.parent_pt_idx < (int)points.size() &&
            points[(size_t)wp.parent_pt_idx].valid &&
            (wp.X - points[(size_t)wp.parent_pt_idx].X).norm() <= 0.015) {
          coupled_wide_by_pt[(size_t)wp.parent_pt_idx].push_back(wi);
          wide_is_coupled[wi] = 1u;
        }
      }
    }

    constexpr double kInvRefVar = 1.0 / 1.5; // matches computeRacoWhitening kRefVar = 1.5 px^2
    constexpr double kCovHuberPx = 1.5;

    for (size_t pi = 0; pi < points.size(); ++pi) {
      const auto& pt = points[pi];
      if (!pt.valid || !pt.X.allFinite() || pt.obs.size() < 2) continue;
      OptPoint op;
      op.p_w = pt.X;
      op.spans_loop = pt.spans_loop;
      op.in_roi = pt.in_roi;
      op.has_laser_depth = pt.has_laser_depth;
      op.obs.reserve(pt.obs.size());

      float desc_sum[kDescDim] = {};
      int desc_cnt = 0;
      int offline_desc_cnt = 0;
      float best_cov_tr = 1e9f;
      double reproj_se = 0.0;
      int reproj_cnt = 0;
      Eigen::Matrix3d H_pp = Eigen::Matrix3d::Zero();
      valid_kfs.clear();

      for (const auto& ob : pt.obs) {
        if (ob.kf < 0 || ob.kf >= (int)kfs.size() || ob.kp < 0) continue;
        const Keyframe& kf = *kfs[ob.kf];
        const bool is_detected_kp = (ob.kp < kf.n_kp);

        if (is_detected_kp && ob.kf < (int)sel.size()) {
          const float ou = ((size_t)ob.kp * 2 + 1 < kf.kp.size()) ? kf.kp[(size_t)ob.kp * 2 + 0] : -1.0f;
          const float ov = ((size_t)ob.kp * 2 + 1 < kf.kp.size()) ? kf.kp[(size_t)ob.kp * 2 + 1] : -1.0f;
          op.obs.push_back(OptPointObs{sel[ob.kf], ob.kp, ou, ov});
        }
        bool has_valid_reproj = false;
        Eigen::Vector3d xc_valid = Eigen::Vector3d::Zero();
        if (ob.kf < (int)R_cw.size() && ob.kf < (int)t_cw.size() &&
            ob.kf < (int)work_un.size() && ob.kp * 2 + 1 < (int)work_un[ob.kf].size()) {
          const Eigen::Vector3d xc = R_cw[ob.kf] * pt.X + t_cw[ob.kf];
          if (xc.z() > 1e-4) {
            xc_valid = xc;
            const Camera c0 = cam.withFocusCorrection(kf.cam0_fx_sc, kf.cam0_fy_sc, kf.cam0_dcx, kf.cam0_dcy);
            const double inv_z = 1.0 / xc.z();
            const double ux = xc.x() * inv_z;
            const double uy = xc.y() * inv_z;
            const double du = c0.fx * (ux - double(work_un[ob.kf][ob.kp * 2]));
            const double dv = c0.fy * (uy - double(work_un[ob.kf][ob.kp * 2 + 1]));
            reproj_se += du * du + dv * dv;
            ++reproj_cnt;
            has_valid_reproj = true;

            // Accumulate exact RaCo anisotropic Fisher information J_px^T (W^T W / 1.5) J_px (m^-2).
            double W00 = 1.0, W01 = 0.0, W11 = 1.0;
            if (opt.use_aniso_cov && ob.kp * 3 + 2 < (int)kf.cov.size()) {
              computeRacoWhitening(kf.cov[ob.kp * 3], kf.cov[ob.kp * 3 + 1], kf.cov[ob.kp * 3 + 2],
                                   W00, W01, W11);
            }
            const double ru = W00 * du + W01 * dv;
            const double rv = W11 * dv;
            const double wh = huberWeight(std::hypot(ru, rv), kCovHuberPx);
            Eigen::Matrix<double, 2, 3> J_cam;
            J_cam << c0.fx * inv_z, 0.0, -c0.fx * ux * inv_z,
                     0.0, c0.fy * inv_z, -c0.fy * uy * inv_z;
            const Eigen::Matrix<double, 2, 3> J_w = J_cam * R_cw[ob.kf];
            Eigen::Matrix2d Wmat;
            Wmat << W00, W01,
                    0.0, W11;
            const Eigen::Matrix<double, 2, 3> J_wh = Wmat * J_w;
            H_pp.noalias() += (wh * kInvRefVar) * (J_wh.transpose() * J_wh);
          }
        }
        {
          const std::vector<float>& lz_vec =
              (override_laser_z && ob.kf < (int)override_laser_z->size() && !(*override_laser_z)[ob.kf].empty())
                  ? (*override_laser_z)[ob.kf]
                  : kf.laser_z_m;
          if (ob.kp < (int)lz_vec.size() && lz_vec[ob.kp] >= 0.06f && lz_vec[ob.kp] <= 2.50f) {
            op.has_laser_depth = true;
            if (opt.use_laser_depth && has_valid_reproj && xc_valid.z() > 0.05) {
              const double lz = double(lz_vec[ob.kp]);
              const double ratio = xc_valid.z() / lz;
              if (ratio >= 0.72 && ratio <= 1.38) {
                const double sig_z = std::max(opt.laser_depth_sigma_min_m, opt.laser_depth_sigma_rel * lz);
                const double inv_sz2 = 1.0 / (sig_z * sig_z);
                const Eigen::RowVector3d rz = R_cw[ob.kf].row(2);
                H_pp.noalias() += inv_sz2 * (rz.transpose() * rz);
              }
            }
          }
        }
        if (is_detected_kp) {
          if (ob.kp < (int)kf.in_roi.size() && kf.in_roi[ob.kp] != 0) op.in_roi = true;
          if (kf.desc_dim == kDescDim && (ob.kp + 1) * kDescDim <= (int)kf.desc.size()) {
            const float* d = kf.desc.data() + (size_t)ob.kp * kDescDim;
            for (int c = 0; c < kDescDim; ++c) desc_sum[c] += d[c];
            ++desc_cnt;
          } else if (kf.desc_dim > kDescDim && (ob.kp + 1) * kf.desc_dim <= (int)kf.desc.size()) {
            ++offline_desc_cnt;
          }
          if (ob.kp * 3 + 2 < (int)kf.cov.size()) {
            const float cxx = kf.cov[(size_t)ob.kp * 3 + 0];
            const float cxy = kf.cov[(size_t)ob.kp * 3 + 1];
            const float cyy = kf.cov[(size_t)ob.kp * 3 + 2];
            if (std::isfinite(cxx) && std::isfinite(cxy) && std::isfinite(cyy) && cxx > 0.0f && cyy > 0.0f) {
              const float tr = cxx + cyy;
              if (tr < best_cov_tr) {
                best_cov_tr = tr;
                op.cov_xx = cxx;
                op.cov_xy = cxy;
                op.cov_yy = cyy;
              }
            }
          }
        }
        if ((is_detected_kp || has_valid_reproj) &&
            ob.kf < (int)opt_p_CinW.size() && opt_p_CinW[ob.kf].allFinite()) {
          valid_kfs.push_back(ob.kf);
          const Eigen::Vector3d vd = pt.X - opt_p_CinW[ob.kf];
          const double nrm = vd.norm();
          if (nrm > 1e-5) {
            const Eigen::Vector3f u = (vd / nrm).cast<float>();
            bool diverse = true;
            for (uint8_t vi = 0; vi < op.num_views; ++vi) {
              if (u.dot(op.view_dirs[vi]) > 0.966f) {  // < 15 deg apart
                diverse = false;
                break;
              }
            }
            if (diverse && op.num_views < 4) {
              op.view_dirs[op.num_views++] = u;
            }
          }
        }
      }
      // Fuse coupled Wide (1920x1440) Fisher information directly into this shared landmark's Sigma_3D!
      if (pi < coupled_wide_by_pt.size() && !coupled_wide_by_pt[pi].empty()) {
        const double wide_base_w = std::clamp(opt.wide_obs_weight, 0.25, 4.0);
        const double wide_inv_var = (wide_base_w * wide_base_w) * kInvRefVar;
        for (size_t wi : coupled_wide_by_pt[pi]) {
          const auto& wp = (*wide_points)[wi];
          for (const auto& wob : wp.obs) {
            if (wob.kf < 0 || wob.kf >= (int)kfs.size() || !kfs[wob.kf]->has_wide) continue;
            const Eigen::Vector3d xc1 = R_1w_exp[wob.kf] * pt.X + t_1w_exp[wob.kf];
            if (!xc1.allFinite() || xc1.z() <= 1e-4) continue;
            const Camera& c1 = cam1_kf_exp[wob.kf];
            const double inv_z1 = 1.0 / xc1.z();
            const double ux1 = xc1.x() * inv_z1;
            const double uy1 = xc1.y() * inv_z1;
            const double du = c1.fx * (ux1 - wob.un_x);
            const double dv = c1.fy * (uy1 - wob.un_y);
            const double wh1 = huberWeight(std::hypot(du, dv) * wide_base_w, 2.0);
            Eigen::Matrix<double, 2, 3> J1_cam;
            J1_cam << c1.fx * inv_z1, 0.0, -c1.fx * ux1 * inv_z1,
                      0.0, c1.fy * inv_z1, -c1.fy * uy1 * inv_z1;
            const Eigen::Matrix<double, 2, 3> J1_w = J1_cam * R_1w_exp[wob.kf];
            H_pp.noalias() += (wh1 * wide_inv_var) * (J1_w.transpose() * J1_w);
          }
          ++w_coupled_exported;
        }
      }
      if ((desc_cnt == 0 && offline_desc_cnt == 0) || op.num_views == 0 || reproj_cnt < 2) continue;
      op.obs_count = reproj_cnt;
      double max_para_deg = 0.0;
      for (size_t i = 0; i < valid_kfs.size(); ++i) {
        const Eigen::Vector3d& Ci = opt_p_CinW[valid_kfs[i]];
        for (size_t j = i + 1; j < valid_kfs.size(); ++j) {
          const double a = parallaxDeg(pt.X, Ci, opt_p_CinW[valid_kfs[j]]);
          if (a > max_para_deg) max_para_deg = a;
        }
      }
      op.max_parallax_deg = static_cast<float>(max_para_deg);
      op.rms_reproj_px = static_cast<float>(std::sqrt(reproj_se / double(reproj_cnt)));
      op.has_cov3d = invertPointInfo3x3(H_pp, op.cov3d_w, op.sigma3d_max_m);
      if (desc_cnt > 0) {
        double dn2 = 0.0;
        for (int c = 0; c < kDescDim; ++c) dn2 += double(desc_sum[c]) * double(desc_sum[c]);
        if (!std::isfinite(dn2) || dn2 < 1e-12) continue;
        const float inv_dn = static_cast<float>(1.0 / std::sqrt(dn2));
        for (int c = 0; c < kDescDim; ++c) op.desc[c] = desc_sum[c] * inv_dn;
        op.has_xfeat_desc = true;
        if (!parent_has_desc.empty()) {
          for (int c = 0; c < kDescDim; ++c) parent_descs[pi][(size_t)c] = op.desc[c];
          parent_has_desc[pi] = 1u;
        }
      } else {
        op.has_xfeat_desc = false;
      }
      out.push_back(std::move(op));
    }

    // Export standalone (uncoupled) converged 1920x1440 Wide points into `res.opt_points`
    // (coupled Wide tracks already contributed their full Fisher precision onto their shared UW landmark!).
    if (wide_points && !wide_points->empty() && cam1 && cam1->fx > 10.0 && cam1->fy > 10.0) {
      const int M = (int)kfs.size();
      const bool offline_128_mode = (M > 0 && kfs[0]->desc_dim > kDescDim);
      std::vector<Eigen::Vector3d> C1_w((size_t)M, Eigen::Vector3d::Zero());
      for (int i = 0; i < M; ++i) {
        if (!kfs[i]->has_wide) continue;
        C1_w[i] = -R_1w_exp[i].transpose() * t_1w_exp[i];
      }

      int w_exported = w_coupled_exported;
      for (size_t wi = 0; wi < wide_points->size(); ++wi) {
        if (wi < wide_is_coupled.size() && wide_is_coupled[wi]) continue;
        const auto& wp = (*wide_points)[wi];
        if (!wp.valid || !wp.X.allFinite() || wp.obs.size() < 2) continue;

        float desc_vec[kDescDim] = {};
        bool have_desc = false;
        if (!offline_128_mode && wp.parent_pt_idx >= 0 && wp.parent_pt_idx < (int)points.size()) {
          if (parent_has_desc[(size_t)wp.parent_pt_idx]) {
            for (int c = 0; c < kDescDim; ++c) desc_vec[c] = parent_descs[(size_t)wp.parent_pt_idx][(size_t)c];
            have_desc = true;
          } else {
            // Compute descriptor directly from parent UW track's detected keypoints if parent was pruned.
            float dsum[kDescDim] = {};
            int dcnt = 0;
            for (const auto& pob : points[(size_t)wp.parent_pt_idx].obs) {
              if (pob.kf < 0 || pob.kf >= M || pob.kp < 0 || pob.kp >= kfs[pob.kf]->n_kp) continue;
              const Keyframe& pkf = *kfs[pob.kf];
              if (pkf.desc_dim == kDescDim && (pob.kp + 1) * kDescDim <= (int)pkf.desc.size()) {
                const float* d = pkf.desc.data() + (size_t)pob.kp * kDescDim;
                for (int c = 0; c < kDescDim; ++c) dsum[c] += d[c];
                ++dcnt;
              }
            }
            if (dcnt > 0) {
              double dn2 = 0.0;
              for (int c = 0; c < kDescDim; ++c) dn2 += double(dsum[c]) * double(dsum[c]);
              if (std::isfinite(dn2) && dn2 >= 1e-12) {
                const float inv_dn = static_cast<float>(1.0 / std::sqrt(dn2));
                for (int c = 0; c < kDescDim; ++c) desc_vec[c] = dsum[c] * inv_dn;
                have_desc = true;
              }
            }
          }
        }
        if (!have_desc && !offline_128_mode) continue;

        OptPoint op;
        op.p_w = wp.X;
        op.in_roi = wp.in_roi;
        op.spans_loop = wp.spans_loop;
        op.has_laser_depth = wp.has_laser_depth;
        op.cov_xx = 0.25f;
        op.cov_xy = 0.0f;
        op.cov_yy = 0.25f;
        op.has_xfeat_desc = have_desc;
        if (have_desc) {
          std::memcpy(op.desc, desc_vec, sizeof(op.desc));
        }

        double reproj_se = 0.0;
        int reproj_cnt = 0;
        Eigen::Matrix3d H_pp_w = Eigen::Matrix3d::Zero();
        const double wide_base_w = std::clamp(opt.wide_obs_weight, 0.25, 4.0);
        const double wide_inv_var = (wide_base_w * wide_base_w) * kInvRefVar;
        valid_kfs.clear();
        for (const auto& ob : wp.obs) {
          if (ob.kf < 0 || ob.kf >= M || !kfs[ob.kf]->has_wide) continue;
          const Eigen::Vector3d xc1 = R_1w_exp[ob.kf] * wp.X + t_1w_exp[ob.kf];
          if (!xc1.allFinite() || xc1.z() <= 1e-4) continue;
          const Camera& c1 = cam1_kf_exp[ob.kf];
          const double inv_z1 = 1.0 / xc1.z();
          const double ux1 = xc1.x() * inv_z1;
          const double uy1 = xc1.y() * inv_z1;
          const double du = c1.fx * (ux1 - ob.un_x);
          const double dv = c1.fy * (uy1 - ob.un_y);
          reproj_se += du * du + dv * dv;
          ++reproj_cnt;
          {
            const double wh1 = huberWeight(std::hypot(du, dv) * wide_base_w, 2.0);
            Eigen::Matrix<double, 2, 3> J1_cam;
            J1_cam << c1.fx * inv_z1, 0.0, -c1.fx * ux1 * inv_z1,
                      0.0, c1.fy * inv_z1, -c1.fy * uy1 * inv_z1;
            const Eigen::Matrix<double, 2, 3> J1_w = J1_cam * R_1w_exp[ob.kf];
            H_pp_w.noalias() += (wh1 * wide_inv_var) * (J1_w.transpose() * J1_w);
          }
          if (ob.in_roi) op.in_roi = true;
          // Project into observing UW keyframe so 15x15 ZNCC patches & 64-D XFeat descriptors can be sampled!
          if (ob.kf < (int)sel.size()) {
            const Eigen::Vector3d xc0 = R_cw[ob.kf] * wp.X + t_cw[ob.kf];
            if (xc0.z() > 0.04) {
              const Keyframe& kf0 = *kfs[ob.kf];
              const Camera c0 = cam.withFocusCorrection(kf0.cam0_fx_sc, kf0.cam0_fy_sc, kf0.cam0_dcx, kf0.cam0_dcy);
              const Eigen::Vector2d uv0 = c0.projectNormalized(xc0.x() / xc0.z(), xc0.y() / xc0.z());
              if (uv0.allFinite() &&
                  uv0.x() >= 2.0 && uv0.x() <= double(cam.width - 3) &&
                  uv0.y() >= 2.0 && uv0.y() <= double(cam.height - 3)) {
                op.obs.push_back(OptPointObs{sel[ob.kf], -1, float(uv0.x()), float(uv0.y())});
              }
            }
          }

          if (C1_w[ob.kf].allFinite()) {
            valid_kfs.push_back(ob.kf);
            const Eigen::Vector3d vd = wp.X - C1_w[ob.kf];
            const double nrm = vd.norm();
            if (nrm > 1e-5) {
              const Eigen::Vector3f u = (vd / nrm).cast<float>();
              bool diverse = true;
              for (uint8_t vi = 0; vi < op.num_views; ++vi) {
                if (u.dot(op.view_dirs[vi]) > 0.966f) {
                  diverse = false;
                  break;
                }
              }
              if (diverse && op.num_views < 4) {
                op.view_dirs[op.num_views++] = u;
              }
            }
          }
        }
        if (op.num_views == 0 || reproj_cnt < 2) continue;
        double max_para_deg = 0.0;
        for (size_t i = 0; i < valid_kfs.size(); ++i) {
          const Eigen::Vector3d& Ci = C1_w[valid_kfs[i]];
          for (size_t j = i + 1; j < valid_kfs.size(); ++j) {
            const double a = parallaxDeg(wp.X, Ci, C1_w[valid_kfs[j]]);
            if (a > max_para_deg) max_para_deg = a;
          }
        }
        const double wide_to_cam0_px = std::min(1.0, cam.fx / std::max(100.0, cam1->fx));
        op.obs_count = reproj_cnt;
        op.max_parallax_deg = static_cast<float>(max_para_deg);
        op.rms_reproj_px = static_cast<float>(std::sqrt(reproj_se / double(reproj_cnt)) * wide_to_cam0_px);
        op.has_cov3d = invertPointInfo3x3(H_pp_w, op.cov3d_w, op.sigma3d_max_m);
        out.push_back(std::move(op));
        ++w_exported;
      }
      if (out_wide_exported) *out_wide_exported = w_exported;
    }

    return out;
  }

  /// Core 6-DoF Parallel Sparse Schur-Complement LM Bundle Adjustment pass.
  /// Parallelizes Jacobian & Schur-complement assembly across `min(5, hw_threads)` threads with
  /// deterministic thread-order merge, and solves the reduced camera system with sparse
  /// `Eigen::SimplicialLDLT` whenever `M > 64` (dense `Eigen::LLT` for `M <= 64`).
  /// Returns the number of calibrated metric laser-depth residuals coupled into the solve.
  static int runSchurLmPass(
      const std::vector<const Keyframe*>& kfs,
      const std::vector<std::vector<float>>& work_un,
      const std::vector<std::vector<uint8_t>>& work_refined,
      const Camera& cam,
      const std::vector<Eigen::Matrix3d>& R_cw_vio,
      const std::vector<Eigen::Vector3d>& t_cw_vio,
      const std::vector<uint8_t>& is_fixed,
      std::vector<Eigen::Matrix3d>& R_cw,
      std::vector<Eigen::Vector3d>& t_cw,
      std::vector<BaPoint>& points,
      int max_iters,
      double huber_px,
      const Options& opt,
      std::vector<WideBaPoint>* wide_points = nullptr,
      const Camera* cam1 = nullptr,
      const std::vector<std::vector<float>>* override_laser_z = nullptr,
      const ImuViBaPriors* imu_priors = nullptr,
      int* out_wide_coupled = nullptr) {
    if (out_wide_coupled) *out_wide_coupled = 0;
    const int M = (int)kfs.size();
    std::vector<int> pose_slot((size_t)M, -1);
    int n_var = 0;
    for (int i = 0; i < M; ++i) {
      if (!is_fixed[i]) pose_slot[i] = n_var++;
    }
    if (n_var == 0) return 0;
    const int N_cam = 6 * n_var;

    // Collect active point indices & map original point index -> local index `lp`.
    std::vector<int> pt_map;
    std::vector<int> pt_to_local(points.size(), -1);
    pt_map.reserve(points.size());
    for (int j = 0; j < (int)points.size(); ++j) {
      if (points[j].valid && points[j].obs.size() >= 2) {
        pt_to_local[(size_t)j] = (int)pt_map.size();
        pt_map.push_back(j);
      }
    }
    const int NP_cam0 = (int)pt_map.size();

    // Phase 5C: Couple Wide ZNCC tracks onto their shared parent UW 3D landmark whenever they agree
    // within 15 mm (yielding true UW+Wide stereo baseline + 1.9x Wide focal Fisher coupling on the
    // exact same 3D landmark!); remaining uncoupled Wide tracks optimize as standalone landmarks.
    std::vector<std::vector<int>> coupled_wide_by_lp((size_t)NP_cam0);
    std::vector<int> wide_map;
    std::vector<std::pair<int, int>> coupled_wide_sync; // (wide_idx, lp)
    if (wide_points && cam1 && cam1->fx > 10.0 && cam1->fy > 10.0) {
      wide_map.reserve(wide_points->size());
      for (int j = 0; j < (int)wide_points->size(); ++j) {
        const auto& wp = (*wide_points)[j];
        if (!wp.valid || wp.obs.size() < 2) continue;
        const int lp = (wp.parent_pt_idx >= 0 && wp.parent_pt_idx < (int)pt_to_local.size())
            ? pt_to_local[(size_t)wp.parent_pt_idx] : -1;
        if (lp >= 0 && (wp.X - points[wp.parent_pt_idx].X).norm() <= 0.015) {
          coupled_wide_by_lp[(size_t)lp].push_back(j);
          coupled_wide_sync.emplace_back(j, lp);
        } else {
          wide_map.push_back(j);
        }
      }
    }
    if (out_wide_coupled) *out_wide_coupled = (int)coupled_wide_sync.size();
    const int NP_wide = (int)wide_map.size();
    const int NP = NP_cam0 + NP_wide;
    if (NP == 0) return 0;

    struct Term {
      int pt_local;
      int kf;
      bool is_wide;
      double un_x, un_y;
      double fx1, fy1;
      double W00, W01, W11;
      double huber_delta;
      double laser_z;
      double inv_sig_z;
    };
    std::vector<Camera> cam0_kf((size_t)M, cam);
    for (int i = 0; i < M; ++i) {
      cam0_kf[i] = cam.withFocusCorrection(
          kfs[i]->cam0_fx_sc, kfs[i]->cam0_fy_sc, kfs[i]->cam0_dcx, kfs[i]->cam0_dcy);
    }
    std::vector<Camera> cam1_kf;
    const double wide_base_w = std::clamp(opt.wide_obs_weight, 0.25, 4.0);
    if (wide_points && cam1 && (!coupled_wide_sync.empty() || NP_wide > 0)) {
      cam1_kf.assign((size_t)M, *cam1);
      for (int i = 0; i < M; ++i) {
        const Keyframe& kf = *kfs[i];
        cam1_kf[i] = cam1->withFocusCorrection(kf.wide_fx_sc, kf.wide_fy_sc, kf.wide_dcx, kf.wide_dcy);
      }
    }

    std::vector<Term> terms;
    terms.reserve((size_t)NP * 4 + coupled_wide_sync.size() * 4);
    std::vector<int> pt_term_begin((size_t)NP + 1, 0);
    int laser_terms_cnt = 0;
    for (int lp = 0; lp < NP_cam0; ++lp) {
      pt_term_begin[(size_t)lp] = (int)terms.size();
      const auto& pt = points[pt_map[lp]];
      for (const auto& ob : pt.obs) {
        const Keyframe& kf = *kfs[ob.kf];
        double W00 = 1.0, W01 = 0.0, W11 = 1.0;
        if (opt.use_aniso_cov && ob.kp * 3 + 2 < (int)kf.cov.size()) {
          computeRacoWhitening(kf.cov[ob.kp * 3], kf.cov[ob.kp * 3 + 1], kf.cov[ob.kp * 3 + 2],
                               W00, W01, W11);
        }
        // Phase 1 LightGlue+ match confidence weighting: clamp(0.5 + 0.5 * score, 0.4, 1.2)
        // (equals 1.0 identically for unscored legacy MatchFn where ob.match_score == 1.0f).
        const double w_match = std::clamp(0.5 + 0.5 * double(ob.match_score), 0.4, 1.2);
        W00 *= w_match;
        W01 *= w_match;
        W11 *= w_match;
        const bool is_roi_obs = kf.roi_active &&
            ((ob.kp < (int)kf.in_roi.size() && kf.in_roi[ob.kp] != 0) ||
             (ob.kp >= kf.n_kp && pt.in_roi));
        if (is_roi_obs) {
          W00 *= 1.20;
          W01 *= 1.20;
          W11 *= 1.20;
        }
        if (ob.kf < (int)work_refined.size() && ob.kp < (int)work_refined[ob.kf].size() &&
            work_refined[ob.kf][ob.kp] != 0) {
          W00 *= 1.20;
          W01 *= 1.20;
          W11 *= 1.20;
        }
        double lz = 0.0;
        double inv_sz = 0.0;
        const std::vector<float>& lz_vec =
            (override_laser_z && ob.kf < (int)override_laser_z->size() && !(*override_laser_z)[ob.kf].empty())
                ? (*override_laser_z)[ob.kf]
                : kf.laser_z_m;
        if (opt.use_laser_depth && ob.kp < (int)lz_vec.size()) {
          const float raw_z = lz_vec[ob.kp];
          if (std::isfinite(raw_z) && raw_z >= 0.06f && raw_z <= 2.50f) {
            const Eigen::Vector3d xc0 = R_cw[ob.kf] * pt.X + t_cw[ob.kf];
            if (xc0.allFinite() && xc0.z() > 0.05) {
              const double ratio = xc0.z() / double(raw_z);
              if (ratio >= 0.72 && ratio <= 1.38) {
                lz = double(raw_z);
                const double sig_z = std::max(opt.laser_depth_sigma_min_m, opt.laser_depth_sigma_rel * lz);
                inv_sz = 1.0 / sig_z;
                ++laser_terms_cnt;
              }
            }
          }
        }
        terms.push_back({lp, ob.kf, false,
                         double(work_un[ob.kf][ob.kp * 2]), double(work_un[ob.kf][ob.kp * 2 + 1]),
                         cam0_kf[ob.kf].fx, cam0_kf[ob.kf].fy, W00, W01, W11, huber_px, lz, inv_sz});
      }
      // Emit directly coupled Wide (cam1) reprojection factors onto this EXACT SAME 3D landmark `lp`!
      if (wide_points && !cam1_kf.empty() && !coupled_wide_by_lp[(size_t)lp].empty()) {
        for (int wi : coupled_wide_by_lp[(size_t)lp]) {
          const auto& wp = (*wide_points)[wi];
          for (const auto& wob : wp.obs) {
            const double w_eff = wide_base_w * (wob.in_roi ? 1.20 : 1.0) * (wob.zncc_refined ? 1.20 : 1.0);
            const double wide_f_ratio = std::clamp(cam1_kf[wob.kf].fx / std::max(100.0, cam.fx), 1.0, 2.5);
            terms.push_back({lp, wob.kf, true,
                             wob.un_x, wob.un_y,
                             cam1_kf[wob.kf].fx, cam1_kf[wob.kf].fy,
                             w_eff, 0.0, w_eff, 1.2 * wide_f_ratio * w_eff, 0.0, 0.0});
          }
        }
      }
    }
    if (NP_wide > 0 && wide_points && !cam1_kf.empty()) {
      for (int lw = 0; lw < NP_wide; ++lw) {
        const int pt_local = NP_cam0 + lw;
        pt_term_begin[(size_t)pt_local] = (int)terms.size();
        const auto& wp = (*wide_points)[wide_map[lw]];
        for (const auto& ob : wp.obs) {
          if (ob.has_aniso_cov) {
            double W00 = 1.0, W01 = 0.0, W11 = 1.0;
            if (opt.use_aniso_cov) {
              computeRacoWhitening(ob.cov_xx, ob.cov_xy, ob.cov_yy, W00, W01, W11);
            }
            const double w_match = std::clamp(0.5 + 0.5 * double(ob.match_score), 0.4, 1.2);
            const double w_eff = wide_base_w * w_match * (ob.in_roi ? 1.20 : 1.0);
            W00 *= w_eff;
            W01 *= w_eff;
            W11 *= w_eff;
            terms.push_back({pt_local, ob.kf, true,
                             ob.un_x, ob.un_y,
                             cam1_kf[ob.kf].fx, cam1_kf[ob.kf].fy,
                             W00, W01, W11, huber_px * wide_base_w, 0.0, 0.0});
          } else {
            const double w_eff = wide_base_w * (ob.in_roi ? 1.20 : 1.0) * (ob.zncc_refined ? 1.20 : 1.0);
            const double wide_f_ratio = std::clamp(cam1_kf[ob.kf].fx / std::max(100.0, cam.fx), 1.0, 2.5);
            const double h_delta = ob.zncc_refined
                ? (std::max(0.85, huber_px) * wide_base_w)
                : (1.2 * wide_f_ratio * w_eff);
            terms.push_back({pt_local, ob.kf, true,
                             ob.un_x, ob.un_y,
                             cam1_kf[ob.kf].fx, cam1_kf[ob.kf].fy,
                             w_eff, 0.0, w_eff, h_delta, 0.0, 0.0});
          }
        }
      }
    }
    pt_term_begin[(size_t)NP] = (int)terms.size();

    // Precompute consecutive relative SE(3) odometry edges (i -> i+1), upgrading relative rotation
    // priors with bias-corrected 480 Hz IMU gyro pre-integration when VI-BA is active!
    struct OdomEdge {
      int i, j;
      Eigen::Matrix3d R_ji_meas;
      Eigen::Vector3d t_ji_meas;
      double inv_sig_r;
      double inv_sig_t;
    };
    std::vector<OdomEdge> odom_edges;
    odom_edges.reserve((size_t)M);
    for (int i = 0; i + 1 < M; ++i) {
      if (pose_slot[i] < 0 && pose_slot[i + 1] < 0) continue;
      Eigen::Matrix3d R_ji = R_cw_vio[i + 1] * R_cw_vio[i].transpose();
      const Eigen::Vector3d t_ji = t_cw_vio[i + 1] - R_ji * t_cw_vio[i];
      const double step_m = t_ji.norm();
      const double rot_rad = logSO3(R_ji).norm();
      const double sig_t = std::clamp(opt.odom_pos_base_m + opt.odom_pos_rel * step_m,
                                      opt.odom_pos_base_m, 0.025);
      double sig_r = std::clamp(opt.odom_rot_base_rad + opt.odom_rot_rel * rot_rad,
                                opt.odom_rot_base_rad, 0.040);
      if (imu_priors && imu_priors->active &&
          i < (int)imu_priors->has_gyro_edge.size() && imu_priors->has_gyro_edge[(size_t)i]) {
        R_ji = imu_priors->R_ji_imu[(size_t)i];
        sig_r = std::clamp(0.004 + 0.015 * rot_rad, 0.004, 0.025);
      }
      odom_edges.push_back({i, i + 1, R_ji, t_ji, 1.0 / sig_r, 1.0 / sig_t});
    }

    // Precompute IMU gravity vectors in each camera frame (unbiased accel gravity when VI-BA active).
    // When real 480 Hz IMU gravity priors are active (`grav_kfs >= 6`), do NOT constrain non-IMU
    // KFs against the drifted live VIO Z-axis — let visual tracks + 480 Hz gyro edges lock them
    // cleanly to the IMU-grounded keyframes without fighting the true gravity alignment.
    const bool use_imu_grav_only = (imu_priors && imu_priors->active && imu_priors->grav_kfs >= 6);
    std::vector<Eigen::Vector3d> grav_meas((size_t)M);
    std::vector<uint8_t> grav_active((size_t)M, 0u);
    for (int i = 0; i < M; ++i) {
      if (imu_priors && imu_priors->active &&
          i < (int)imu_priors->has_grav_prior.size() && imu_priors->has_grav_prior[(size_t)i]) {
        grav_meas[i] = imu_priors->grav_cam[(size_t)i];
        grav_active[(size_t)i] = 1u;
      } else if (!use_imu_grav_only) {
        grav_meas[i] = R_cw_vio[i] * Eigen::Vector3d(0.0, 0.0, 1.0);
        grav_active[(size_t)i] = 1u;
      }
    }
    const double inv_sig_g = (opt.grav_sigma_rad > 1e-6) ? (1.0 / opt.grav_sigma_rad) : 0.0;
    constexpr double kPriorHuber = 2.5;
    constexpr double kLaserHuber = 2.0;

    std::vector<Eigen::Vector3d> cur_X((size_t)NP);
    for (int lp = 0; lp < NP_cam0; ++lp) cur_X[lp] = points[pt_map[lp]].X;
    for (int lw = 0; lw < NP_wide; ++lw) cur_X[NP_cam0 + lw] = (*wide_points)[wide_map[lw]].X;
    std::vector<Eigen::Matrix3d> cur_R = R_cw;
    std::vector<Eigen::Vector3d> cur_t = t_cw;

    const int num_threads = resolveNumThreads(opt);
    const int n_workers = (num_threads > 1 && NP >= 64) ? std::min(num_threads, NP) : 1;
    const bool use_sparse = (M >= opt.sparse_schur_min_kfs) && (n_var > 2);

    auto runWorkers = [&](int total_items, const std::function<void(int, int, int)>& fn) {
      if (n_workers == 1 || total_items < n_workers * 8) {
        fn(0, 0, total_items);
        return;
      }
      std::vector<std::thread> threads;
      threads.reserve((size_t)(n_workers - 1));
      for (int w = 1; w < n_workers; ++w) {
        const int a = (int)(((int64_t)w * (int64_t)total_items) / (int64_t)n_workers);
        const int b = (int)(((int64_t)(w + 1) * (int64_t)total_items) / (int64_t)n_workers);
        threads.emplace_back(fn, w, a, b);
      }
      fn(0, 0, (int)((int64_t)total_items / (int64_t)n_workers));
      for (auto& th : threads) th.join();
    };

    auto evalCostOnly = [&](const std::vector<Eigen::Matrix3d>& Rv,
                            const std::vector<Eigen::Vector3d>& tv,
                            const std::vector<Eigen::Vector3d>& Xv) -> double {
      const int n_terms = (int)terms.size();
      std::vector<double> partial_cost((size_t)n_workers, 0.0);
      runWorkers(n_terms, [&](int w, int t0, int t1) {
        double c = 0.0;
        for (int ti = t0; ti < t1; ++ti) {
          const auto& t = terms[(size_t)ti];
          if (t.is_wide) {
            const Keyframe& kf = *kfs[t.kf];
            const Eigen::Vector3d xc0 = Rv[t.kf] * Xv[t.pt_local] + tv[t.kf];
            const Eigen::Vector3d xc1 = kf.wide_R_10 * xc0 + kf.wide_t_10;
            if (xc1.z() <= 1e-3) {
              c += huberCost(50.0, t.huber_delta);
              continue;
            }
            const double du = t.fx1 * (xc1.x() / xc1.z() - t.un_x);
            const double dv = t.fy1 * (xc1.y() / xc1.z() - t.un_y);
            const double r0 = t.W00 * du + t.W01 * dv;
            const double r1 = t.W11 * dv;
            c += huberCost(std::hypot(r0, r1), t.huber_delta);
            continue;
          }
          const Eigen::Vector3d xc = Rv[t.kf] * Xv[t.pt_local] + tv[t.kf];
          if (xc.z() <= 1e-3) {
            c += huberCost(50.0, t.huber_delta);
            continue;
          }
          const double du = t.fx1 * (xc.x() / xc.z() - t.un_x);
          const double dv = t.fy1 * (xc.y() / xc.z() - t.un_y);
          const double r0 = t.W00 * du + t.W01 * dv;
          const double r1 = t.W11 * dv;
          c += huberCost(std::hypot(r0, r1), t.huber_delta);
          if (t.inv_sig_z > 0.0) {
            const double ez = (xc.z() - t.laser_z) * t.inv_sig_z;
            c += huberCost(std::fabs(ez), kLaserHuber);
          }
        }
        partial_cost[(size_t)w] = c;
      });
      double cost = 0.0;
      for (int w = 0; w < n_workers; ++w) cost += partial_cost[(size_t)w];

      for (const auto& oe : odom_edges) {
        const Eigen::Matrix3d R_ji = Rv[oe.j] * Rv[oe.i].transpose();
        const Eigen::Vector3d t_ji = tv[oe.j] - R_ji * tv[oe.i];
        const Eigen::Vector3d er = logSO3(R_ji * oe.R_ji_meas.transpose()) * oe.inv_sig_r;
        const Eigen::Vector3d et = (t_ji - oe.t_ji_meas) * oe.inv_sig_t;
        cost += huberCost(er.norm(), kPriorHuber);
        cost += huberCost(et.norm(), kPriorHuber);
      }
      if (inv_sig_g > 0.0) {
        for (int i = 0; i < M; ++i) {
          if (pose_slot[i] < 0 || !grav_active[(size_t)i]) continue;
          const Eigen::Vector3d eg = (Rv[i] * Eigen::Vector3d(0.0, 0.0, 1.0) - grav_meas[i]) * inv_sig_g;
          cost += huberCost(eg.norm(), kPriorHuber);
        }
      }
      return cost;
    };

    // Build fixed block-sparse Schur pattern & symbolic Cholesky factorization ONCE when M > 64.
    using Mat6d = Eigen::Matrix<double, 6, 6>;
    using Vec6d = Eigen::Matrix<double, 6, 1>;
    int n_blocks = 0;
    std::vector<int> blk_row_ptr;
    std::vector<int> blk_col_ind;
    std::vector<int> blk_sa;
    std::vector<int> blk_sb;
    std::vector<int> diag_block_id;
    std::vector<int> blk_csc_col_start;
    Eigen::SparseMatrix<double> S_sp;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> sparse_ldlt;

    auto findBlockId = [&](int sa, int sb) -> int {
      const int r0 = blk_row_ptr[(size_t)sa];
      const int r1 = blk_row_ptr[(size_t)sa + 1];
      auto it = std::lower_bound(blk_col_ind.begin() + r0, blk_col_ind.begin() + r1, sb);
      if (it == blk_col_ind.begin() + r1 || *it != sb) return -1;
      return (int)std::distance(blk_col_ind.begin(), it);
    };

    if (use_sparse) {
      std::vector<uint64_t> block_keys;
      block_keys.reserve((size_t)n_var * 24 + (size_t)odom_edges.size() * 2);
      auto pushKey = [&](int sa, int sb) {
        if (sa > sb) std::swap(sa, sb);
        block_keys.push_back((uint64_t(uint32_t(sa)) << 32) | uint64_t(uint32_t(sb)));
      };
      for (int s = 0; s < n_var; ++s) pushKey(s, s);
      for (const auto& oe : odom_edges) {
        const int si = pose_slot[oe.i];
        const int sj = pose_slot[oe.j];
        if (si >= 0 && sj >= 0) pushKey(si, sj);
      }
      std::vector<int> pt_slots;
      pt_slots.reserve(32);
      for (int lp = 0; lp < NP; ++lp) {
        pt_slots.clear();
        for (int ti = pt_term_begin[(size_t)lp]; ti < pt_term_begin[(size_t)lp + 1]; ++ti) {
          const int sl = pose_slot[terms[(size_t)ti].kf];
          if (sl >= 0) pt_slots.push_back(sl);
        }
        if (pt_slots.size() < 2) continue;
        std::sort(pt_slots.begin(), pt_slots.end());
        pt_slots.erase(std::unique(pt_slots.begin(), pt_slots.end()), pt_slots.end());
        for (size_t a = 0; a < pt_slots.size(); ++a) {
          for (size_t b = a; b < pt_slots.size(); ++b) {
            pushKey(pt_slots[a], pt_slots[b]);
          }
        }
      }
      std::sort(block_keys.begin(), block_keys.end());
      block_keys.erase(std::unique(block_keys.begin(), block_keys.end()), block_keys.end());
      n_blocks = (int)block_keys.size();

      blk_row_ptr.assign((size_t)n_var + 1, 0);
      blk_col_ind.resize((size_t)n_blocks);
      blk_sa.resize((size_t)n_blocks);
      blk_sb.resize((size_t)n_blocks);
      for (int b = 0; b < n_blocks; ++b) {
        const int sa = int(block_keys[(size_t)b] >> 32);
        const int sb = int(block_keys[(size_t)b] & 0xffffffffu);
        blk_sa[(size_t)b] = sa;
        blk_sb[(size_t)b] = sb;
        blk_col_ind[(size_t)b] = sb;
        blk_row_ptr[(size_t)sa + 1]++;
      }
      for (int s = 0; s < n_var; ++s) {
        blk_row_ptr[(size_t)s + 1] += blk_row_ptr[(size_t)s];
      }
      diag_block_id.resize((size_t)n_var, -1);
      for (int s = 0; s < n_var; ++s) {
        diag_block_id[(size_t)s] = findBlockId(s, s);
      }

      // Build lower-triangular CSC SparseMatrix pattern (`row >= col`) & analyze pattern ONCE.
      std::vector<Eigen::Triplet<double>> triplets;
      triplets.reserve((size_t)n_blocks * 36);
      for (int b = 0; b < n_blocks; ++b) {
        const int sa = blk_sa[(size_t)b];
        const int sb = blk_sb[(size_t)b];
        if (sa == sb) {
          for (int c = 0; c < 6; ++c) {
            for (int r = c; r < 6; ++r) {
              triplets.emplace_back(6 * sa + r, 6 * sa + c, 1.0);
            }
          }
        } else {
          for (int c = 0; c < 6; ++c) {
            for (int r = 0; r < 6; ++r) {
              triplets.emplace_back(6 * sb + r, 6 * sa + c, 1.0);
            }
          }
        }
      }
      S_sp.resize(N_cam, N_cam);
      S_sp.setFromTriplets(triplets.begin(), triplets.end());
      S_sp.makeCompressed();

      // Precompute direct CSC value-array offsets for zero-allocation per-trial matrix fills.
      blk_csc_col_start.assign((size_t)n_blocks * 6, -1);
      const int* outer = S_sp.outerIndexPtr();
      const int* inner = S_sp.innerIndexPtr();
      for (int b = 0; b < n_blocks; ++b) {
        const int sa = blk_sa[(size_t)b];
        const int sb = blk_sb[(size_t)b];
        for (int c = 0; c < 6; ++c) {
          const int col = 6 * sa + c;
          const int row0 = (sa == sb) ? (6 * sa + c) : (6 * sb);
          const int* p0 = inner + outer[col];
          const int* p1 = inner + outer[col + 1];
          const int* it = std::lower_bound(p0, p1, row0);
          blk_csc_col_start[(size_t)b * 6 + (size_t)c] = (int)(it - inner);
        }
      }
      sparse_ldlt.analyzePattern(S_sp);
    }

    double cur_cost = evalCostOnly(cur_R, cur_t, cur_X);
    double lambda = 1e-3;

    // Reusable per-iteration normal equation storage (dense only allocated when !use_sparse).
    Eigen::MatrixXd Hcc_dense;
    Eigen::MatrixXd S_dense;
    std::vector<Eigen::MatrixXd> loc_S_dense;
    std::vector<Mat6d> Hcc_blocks;
    std::vector<Mat6d> S_blocks;
    std::vector<std::vector<Mat6d>> loc_S_blocks;
    if (use_sparse) {
      Hcc_blocks.resize((size_t)n_blocks);
      S_blocks.resize((size_t)n_blocks);
      if (n_workers > 1) {
        loc_S_blocks.resize((size_t)n_workers, std::vector<Mat6d>((size_t)n_blocks, Mat6d::Zero()));
      }
    } else {
      Hcc_dense.resize(N_cam, N_cam);
      S_dense.resize(N_cam, N_cam);
      if (n_workers > 1) {
        loc_S_dense.resize((size_t)n_workers, Eigen::MatrixXd::Zero(N_cam, N_cam));
      }
    }

    Eigen::VectorXd gc(N_cam);
    Eigen::VectorXd rhs(N_cam);
    std::vector<Eigen::VectorXd> loc_rhs;
    if (n_workers > 1) {
      loc_rhs.resize((size_t)n_workers, Eigen::VectorXd::Zero(N_cam));
    }
    std::vector<std::vector<Mat6d>> loc_Hcc_diag((size_t)n_workers, std::vector<Mat6d>((size_t)n_var, Mat6d::Zero()));
    std::vector<std::vector<Vec6d>> loc_gc((size_t)n_workers, std::vector<Vec6d>((size_t)n_var, Vec6d::Zero()));

    std::vector<Eigen::Matrix3d> Hpp((size_t)NP);
    std::vector<Eigen::Vector3d> gp((size_t)NP);
    std::vector<Eigen::Matrix3d> Pinv((size_t)NP);
    struct Coupling {
      int slot;
      Eigen::Matrix<double, 6, 3> Hcp;
    };
    std::vector<std::vector<Coupling>> Hcp_by_pt((size_t)NP);

    for (int iter = 0; iter < max_iters; ++iter) {
      if (use_sparse) {
        for (int b = 0; b < n_blocks; ++b) Hcc_blocks[(size_t)b].setZero();
      } else {
        Hcc_dense.setZero();
      }
      gc.setZero();

      // 1. Parallel visual reprojection Jacobian & normal-equation assembly (disjoint per point).
      runWorkers(NP, [&](int w, int lp0, int lp1) {
        auto& diag_w = loc_Hcc_diag[(size_t)w];
        auto& gc_w = loc_gc[(size_t)w];
        for (int s = 0; s < n_var; ++s) {
          diag_w[(size_t)s].setZero();
          gc_w[(size_t)s].setZero();
        }
        for (int lp = lp0; lp < lp1; ++lp) {
          Eigen::Matrix3d hpp = Eigen::Matrix3d::Zero();
          Eigen::Vector3d gpl = Eigen::Vector3d::Zero();
          auto& cs = Hcp_by_pt[(size_t)lp];
          cs.clear();
          const int ti0 = pt_term_begin[(size_t)lp];
          const int ti1 = pt_term_begin[(size_t)lp + 1];
          for (int ti = ti0; ti < ti1; ++ti) {
            const auto& t = terms[(size_t)ti];
            if (t.is_wide) {
              const Keyframe& kf = *kfs[t.kf];
              Eigen::Vector2d r_w;
              Eigen::Matrix<double, 2, 6> Jc;
              Eigen::Matrix<double, 2, 3> Jp;
              if (!evalWideResidualAndJacobianAniso(
                      cur_R[t.kf], cur_t[t.kf], kf.wide_R_10, kf.wide_t_10,
                      cur_X[(size_t)lp], t.fx1, t.fy1, t.un_x, t.un_y, t.W00, t.W01, t.W11,
                      r_w, Jc, Jp)) {
                continue;
              }
              const double wh = huberWeight(r_w.norm(), t.huber_delta);
              hpp.noalias() += wh * (Jp.transpose() * Jp);
              gpl.noalias() += wh * (Jp.transpose() * r_w);
              const int slot = pose_slot[t.kf];
              if (slot >= 0) {
                diag_w[(size_t)slot].noalias() += wh * (Jc.transpose() * Jc);
                gc_w[(size_t)slot].noalias() += wh * (Jc.transpose() * r_w);
                const Eigen::Matrix<double, 6, 3> Hcp_w = wh * (Jc.transpose() * Jp);
                bool merged = false;
                for (auto& existing : cs) {
                  if (existing.slot == slot) {
                    existing.Hcp.noalias() += Hcp_w;
                    merged = true;
                    break;
                  }
                }
                if (!merged) cs.push_back({slot, Hcp_w});
              }
              continue;
            }
            const Eigen::Vector3d xc = cur_R[t.kf] * cur_X[(size_t)lp] + cur_t[t.kf];
            if (xc.z() <= 1e-3) continue;
            const double iz = 1.0 / xc.z();
            const double x_n = xc.x() * iz;
            const double y_n = xc.y() * iz;
            const double du = t.fx1 * (x_n - t.un_x);
            const double dv = t.fy1 * (y_n - t.un_y);
            const double r0 = t.W00 * du + t.W01 * dv;
            const double r1 = t.W11 * dv;
            const double en = std::hypot(r0, r1);
            const double wh = huberWeight(en, t.huber_delta);
            const Eigen::Vector2d r_w(r0, r1);

            Eigen::Matrix<double, 2, 3> J_proj;
            J_proj(0, 0) = t.fx1 * iz;
            J_proj(0, 1) = 0.0;
            J_proj(0, 2) = -t.fx1 * x_n * iz;
            J_proj(1, 0) = 0.0;
            J_proj(1, 1) = t.fy1 * iz;
            J_proj(1, 2) = -t.fy1 * y_n * iz;

            Eigen::Matrix2d W;
            W << t.W00, t.W01,
                 0.0,   t.W11;
            const Eigen::Matrix<double, 2, 3> J_xc = W * J_proj;
            const Eigen::Matrix<double, 2, 3> Jp = J_xc * cur_R[t.kf];

            hpp.noalias() += wh * (Jp.transpose() * Jp);
            gpl.noalias() += wh * (Jp.transpose() * r_w);

            const int slot = pose_slot[t.kf];
            if (slot >= 0) {
              Eigen::Matrix<double, 2, 6> Jc;
              Jc.leftCols<3>() = -J_xc * skew(xc);
              Jc.rightCols<3>() = J_xc;

              diag_w[(size_t)slot].noalias() += wh * (Jc.transpose() * Jc);
              gc_w[(size_t)slot].noalias() += wh * (Jc.transpose() * r_w);
              Eigen::Matrix<double, 6, 3> Hcp_tot = wh * (Jc.transpose() * Jp);
              if (t.inv_sig_z > 0.0) {
                const double ez = (xc.z() - t.laser_z) * t.inv_sig_z;
                const double wz = huberWeight(std::fabs(ez), kLaserHuber);
                const Eigen::RowVector3d Jp_z = t.inv_sig_z * cur_R[t.kf].row(2);
                hpp.noalias() += wz * (Jp_z.transpose() * Jp_z);
                gpl.noalias() += (wz * ez) * Jp_z.transpose();
                Eigen::Matrix<double, 1, 6> Jc_z;
                Jc_z << t.inv_sig_z * xc.y(), -t.inv_sig_z * xc.x(), 0.0, 0.0, 0.0, t.inv_sig_z;
                diag_w[(size_t)slot].noalias() += wz * (Jc_z.transpose() * Jc_z);
                gc_w[(size_t)slot].noalias() += (wz * ez) * Jc_z.transpose();
                Hcp_tot.noalias() += wz * (Jc_z.transpose() * Jp_z);
              }
              cs.push_back({slot, Hcp_tot});
            } else if (t.inv_sig_z > 0.0) {
              const double ez = (xc.z() - t.laser_z) * t.inv_sig_z;
              const double wz = huberWeight(std::fabs(ez), kLaserHuber);
              const Eigen::RowVector3d Jp_z = t.inv_sig_z * cur_R[t.kf].row(2);
              hpp.noalias() += wz * (Jp_z.transpose() * Jp_z);
              gpl.noalias() += (wz * ez) * Jp_z.transpose();
            }
          }
          Hpp[(size_t)lp] = hpp;
          gp[(size_t)lp] = gpl;
        }
      });

      // Deterministic main-thread merge of visual normal-equation camera diagonals & gradient.
      const int active_w = (n_workers == 1 || NP < n_workers * 8) ? 1 : n_workers;
      for (int w = 0; w < active_w; ++w) {
        const auto& diag_w = loc_Hcc_diag[(size_t)w];
        const auto& gc_w = loc_gc[(size_t)w];
        for (int s = 0; s < n_var; ++s) {
          gc.segment<6>(6 * s).noalias() += gc_w[(size_t)s];
          if (use_sparse) {
            Hcc_blocks[(size_t)diag_block_id[(size_t)s]].noalias() += diag_w[(size_t)s];
          } else {
            Hcc_dense.block<6, 6>(6 * s, 6 * s).noalias() += diag_w[(size_t)s];
          }
        }
      }

      // 2. Relative SE(3) VIO odometry edge priors.
      for (const auto& oe : odom_edges) {
        const Eigen::Matrix3d R_ji = cur_R[oe.j] * cur_R[oe.i].transpose();
        const Eigen::Vector3d t_ji = cur_t[oe.j] - R_ji * cur_t[oe.i];
        const Eigen::Vector3d er = logSO3(R_ji * oe.R_ji_meas.transpose()) * oe.inv_sig_r;
        const Eigen::Vector3d et = (t_ji - oe.t_ji_meas) * oe.inv_sig_t;
        const double wr = huberWeight(er.norm(), kPriorHuber);
        const double wt = huberWeight(et.norm(), kPriorHuber);

        const int si = pose_slot[oe.i];
        const int sj = pose_slot[oe.j];

        const Eigen::Matrix3d Jr_j = oe.inv_sig_r * Eigen::Matrix3d::Identity();
        const Eigen::Matrix3d Jr_i = -oe.inv_sig_r * R_ji;
        if (sj >= 0) {
          const Eigen::Matrix3d Hjj = wr * (Jr_j.transpose() * Jr_j);
          gc.segment<3>(6 * sj).noalias() += wr * (Jr_j.transpose() * er);
          if (use_sparse) Hcc_blocks[(size_t)diag_block_id[(size_t)sj]].topLeftCorner<3, 3>().noalias() += Hjj;
          else Hcc_dense.block<3, 3>(6 * sj, 6 * sj).noalias() += Hjj;
        }
        if (si >= 0) {
          const Eigen::Matrix3d Hii = wr * (Jr_i.transpose() * Jr_i);
          gc.segment<3>(6 * si).noalias() += wr * (Jr_i.transpose() * er);
          if (use_sparse) Hcc_blocks[(size_t)diag_block_id[(size_t)si]].topLeftCorner<3, 3>().noalias() += Hii;
          else Hcc_dense.block<3, 3>(6 * si, 6 * si).noalias() += Hii;
        }
        if (si >= 0 && sj >= 0) {
          const Eigen::Matrix3d H_ij = wr * (Jr_i.transpose() * Jr_j);
          if (use_sparse) {
            if (si < sj) {
              Hcc_blocks[(size_t)findBlockId(si, sj)].topLeftCorner<3, 3>().noalias() += H_ij;
            } else if (sj < si) {
              Hcc_blocks[(size_t)findBlockId(sj, si)].topLeftCorner<3, 3>().noalias() += H_ij.transpose();
            } else {
              Hcc_blocks[(size_t)diag_block_id[(size_t)si]].topLeftCorner<3, 3>().noalias() += (H_ij + H_ij.transpose());
            }
          } else {
            Hcc_dense.block<3, 3>(6 * si, 6 * sj).noalias() += H_ij;
            Hcc_dense.block<3, 3>(6 * sj, 6 * si).noalias() += H_ij.transpose();
          }
        }

        Eigen::Matrix<double, 3, 6> Jt_j;
        Jt_j.leftCols<3>() = -oe.inv_sig_t * skew(t_ji);
        Jt_j.rightCols<3>() = oe.inv_sig_t * Eigen::Matrix3d::Identity();
        Eigen::Matrix<double, 3, 6> Jt_i;
        Jt_i.leftCols<3>().setZero();
        Jt_i.rightCols<3>() = -oe.inv_sig_t * R_ji;

        if (sj >= 0) {
          const Mat6d Hjj = wt * (Jt_j.transpose() * Jt_j);
          gc.segment<6>(6 * sj).noalias() += wt * (Jt_j.transpose() * et);
          if (use_sparse) Hcc_blocks[(size_t)diag_block_id[(size_t)sj]].noalias() += Hjj;
          else Hcc_dense.block<6, 6>(6 * sj, 6 * sj).noalias() += Hjj;
        }
        if (si >= 0) {
          const Mat6d Hii = wt * (Jt_i.transpose() * Jt_i);
          gc.segment<6>(6 * si).noalias() += wt * (Jt_i.transpose() * et);
          if (use_sparse) Hcc_blocks[(size_t)diag_block_id[(size_t)si]].noalias() += Hii;
          else Hcc_dense.block<6, 6>(6 * si, 6 * si).noalias() += Hii;
        }
        if (si >= 0 && sj >= 0) {
          const Mat6d H_ij = wt * (Jt_i.transpose() * Jt_j);
          if (use_sparse) {
            if (si < sj) {
              Hcc_blocks[(size_t)findBlockId(si, sj)].noalias() += H_ij;
            } else if (sj < si) {
              Hcc_blocks[(size_t)findBlockId(sj, si)].noalias() += H_ij.transpose();
            } else {
              Hcc_blocks[(size_t)diag_block_id[(size_t)si]].noalias() += (H_ij + H_ij.transpose());
            }
          } else {
            Hcc_dense.block<6, 6>(6 * si, 6 * sj).noalias() += H_ij;
            Hcc_dense.block<6, 6>(6 * sj, 6 * si).noalias() += H_ij.transpose();
          }
        }
      }

      // 3. Per-keyframe IMU gravity priors.
      if (inv_sig_g > 0.0) {
        for (int i = 0; i < M; ++i) {
          const int si = pose_slot[i];
          if (si < 0 || !grav_active[(size_t)i]) continue;
          const Eigen::Vector3d g_cur = cur_R[i] * Eigen::Vector3d(0.0, 0.0, 1.0);
          const Eigen::Vector3d eg = (g_cur - grav_meas[i]) * inv_sig_g;
          const double wg = huberWeight(eg.norm(), kPriorHuber);
          const Eigen::Matrix3d Jg = -inv_sig_g * skew(g_cur);
          const Eigen::Matrix3d Hgg = wg * (Jg.transpose() * Jg);
          gc.segment<3>(6 * si).noalias() += wg * (Jg.transpose() * eg);
          if (use_sparse) Hcc_blocks[(size_t)diag_block_id[(size_t)si]].topLeftCorner<3, 3>().noalias() += Hgg;
          else Hcc_dense.block<3, 3>(6 * si, 6 * si).noalias() += Hgg;
        }
      }

      // 4. LM damping trials with parallel exact 3x3 point Schur complement + sparse SimplicialLDLT (M > 64)
      //    or dense LLT (M <= 64).
      bool accepted = false;
      for (int trial = 0; trial < 6 && !accepted; ++trial) {
        Eigen::VectorXd dc;
        if (use_sparse) {
          S_blocks = Hcc_blocks;
          rhs = -gc;
          for (int s = 0; s < n_var; ++s) {
            Mat6d& D = S_blocks[(size_t)diag_block_id[(size_t)s]];
            for (int k = 0; k < 6; ++k) {
              D(k, k) += lambda * std::max(D(k, k), 1.0);
            }
          }

          if (active_w == 1) {
            for (int lp = 0; lp < NP; ++lp) {
              Eigen::Matrix3d P = Hpp[(size_t)lp];
              for (int a = 0; a < 3; ++a) P(a, a) += lambda * std::max(P(a, a), 1.0);
              const double det = P.determinant();
              if (!std::isfinite(det) || std::fabs(det) < 1e-18) {
                Pinv[(size_t)lp].setZero();
                continue;
              }
              Pinv[(size_t)lp] = P.inverse();
              const Eigen::Vector3d Pinv_gp = Pinv[(size_t)lp] * gp[(size_t)lp];
              const auto& cs = Hcp_by_pt[(size_t)lp];
              for (size_t a = 0; a < cs.size(); ++a) {
                const int sa = cs[a].slot;
                const Eigen::Matrix<double, 6, 3> E_Pinv = cs[a].Hcp * Pinv[(size_t)lp];
                rhs.segment<6>(6 * sa).noalias() += cs[a].Hcp * Pinv_gp;
                for (size_t b = a; b < cs.size(); ++b) {
                  const int sb = cs[b].slot;
                  const Mat6d blk = E_Pinv * cs[b].Hcp.transpose();
                  if (sa < sb) {
                    const int bid = findBlockId(sa, sb);
                    if (bid >= 0) S_blocks[(size_t)bid].noalias() -= blk;
                  } else if (sa > sb) {
                    const int bid = findBlockId(sb, sa);
                    if (bid >= 0) S_blocks[(size_t)bid].noalias() -= blk.transpose();
                  } else {
                    const int bid = diag_block_id[(size_t)sa];
                    if (b == a) S_blocks[(size_t)bid].noalias() -= blk;
                    else S_blocks[(size_t)bid].noalias() -= (blk + blk.transpose());
                  }
                }
              }
            }
          } else {
            runWorkers(NP, [&](int w, int lp0, int lp1) {
              auto& blks_w = loc_S_blocks[(size_t)w];
              auto& rhs_w = loc_rhs[(size_t)w];
              for (int b = 0; b < n_blocks; ++b) blks_w[(size_t)b].setZero();
              rhs_w.setZero();
              for (int lp = lp0; lp < lp1; ++lp) {
                Eigen::Matrix3d P = Hpp[(size_t)lp];
                for (int a = 0; a < 3; ++a) P(a, a) += lambda * std::max(P(a, a), 1.0);
                const double det = P.determinant();
                if (!std::isfinite(det) || std::fabs(det) < 1e-18) {
                  Pinv[(size_t)lp].setZero();
                  continue;
                }
                Pinv[(size_t)lp] = P.inverse();
                const Eigen::Vector3d Pinv_gp = Pinv[(size_t)lp] * gp[(size_t)lp];
                const auto& cs = Hcp_by_pt[(size_t)lp];
                for (size_t a = 0; a < cs.size(); ++a) {
                  const int sa = cs[a].slot;
                  const Eigen::Matrix<double, 6, 3> E_Pinv = cs[a].Hcp * Pinv[(size_t)lp];
                  rhs_w.segment<6>(6 * sa).noalias() += cs[a].Hcp * Pinv_gp;
                  for (size_t b = a; b < cs.size(); ++b) {
                    const int sb = cs[b].slot;
                    const Mat6d blk = E_Pinv * cs[b].Hcp.transpose();
                    if (sa < sb) {
                      const int bid = findBlockId(sa, sb);
                      if (bid >= 0) blks_w[(size_t)bid].noalias() -= blk;
                    } else if (sa > sb) {
                      const int bid = findBlockId(sb, sa);
                      if (bid >= 0) blks_w[(size_t)bid].noalias() -= blk.transpose();
                    } else {
                      const int bid = diag_block_id[(size_t)sa];
                      if (b == a) blks_w[(size_t)bid].noalias() -= blk;
                      else blks_w[(size_t)bid].noalias() -= (blk + blk.transpose());
                    }
                  }
                }
              }
            });
            for (int w = 0; w < active_w; ++w) {
              rhs.noalias() += loc_rhs[(size_t)w];
              const auto& blks_w = loc_S_blocks[(size_t)w];
              for (int b = 0; b < n_blocks; ++b) {
                S_blocks[(size_t)b].noalias() += blks_w[(size_t)b];
              }
            }
          }

          // Scatter 6x6 blocks directly into compressed lower-triangular CSC value array.
          double* sp_vals = S_sp.valuePtr();
          for (int b = 0; b < n_blocks; ++b) {
            const int sa = blk_sa[(size_t)b];
            const int sb = blk_sb[(size_t)b];
            const Mat6d& blk = S_blocks[(size_t)b];
            if (sa == sb) {
              for (int c = 0; c < 6; ++c) {
                const int k0 = blk_csc_col_start[(size_t)b * 6 + (size_t)c];
                for (int r = c; r < 6; ++r) {
                  sp_vals[k0 + (r - c)] = blk(r, c);
                }
              }
            } else {
              for (int c = 0; c < 6; ++c) {
                const int k0 = blk_csc_col_start[(size_t)b * 6 + (size_t)c];
                for (int r = 0; r < 6; ++r) {
                  sp_vals[k0 + r] = blk(c, r);
                }
              }
            }
          }

          sparse_ldlt.factorize(S_sp);
          if (sparse_ldlt.info() != Eigen::Success) {
            lambda *= 5.0;
            continue;
          }
          dc = sparse_ldlt.solve(rhs);
          if (sparse_ldlt.info() != Eigen::Success || !dc.allFinite()) {
            lambda *= 5.0;
            continue;
          }
        } else {
          // Dense Schur + LLT/LDLT fast path for small problems (M <= 64).
          S_dense = Hcc_dense;
          rhs = -gc;
          for (int k = 0; k < N_cam; ++k) {
            S_dense(k, k) += lambda * std::max(S_dense(k, k), 1.0);
          }

          if (active_w == 1) {
            for (int lp = 0; lp < NP; ++lp) {
              Eigen::Matrix3d P = Hpp[(size_t)lp];
              for (int a = 0; a < 3; ++a) P(a, a) += lambda * std::max(P(a, a), 1.0);
              const double det = P.determinant();
              if (!std::isfinite(det) || std::fabs(det) < 1e-18) {
                Pinv[(size_t)lp].setZero();
                continue;
              }
              Pinv[(size_t)lp] = P.inverse();
              const Eigen::Vector3d Pinv_gp = Pinv[(size_t)lp] * gp[(size_t)lp];
              const auto& cs = Hcp_by_pt[(size_t)lp];
              for (size_t a = 0; a < cs.size(); ++a) {
                const int ca = 6 * cs[a].slot;
                const Eigen::Matrix<double, 6, 3> E_Pinv = cs[a].Hcp * Pinv[(size_t)lp];
                rhs.segment<6>(ca).noalias() += cs[a].Hcp * Pinv_gp;
                for (size_t b = a; b < cs.size(); ++b) {
                  const int cb = 6 * cs[b].slot;
                  const Mat6d blk = E_Pinv * cs[b].Hcp.transpose();
                  S_dense.block<6, 6>(ca, cb).noalias() -= blk;
                  if (b != a) S_dense.block<6, 6>(cb, ca).noalias() -= blk.transpose();
                }
              }
            }
          } else {
            runWorkers(NP, [&](int w, int lp0, int lp1) {
              auto& Sw = loc_S_dense[(size_t)w];
              auto& rhs_w = loc_rhs[(size_t)w];
              Sw.setZero();
              rhs_w.setZero();
              for (int lp = lp0; lp < lp1; ++lp) {
                Eigen::Matrix3d P = Hpp[(size_t)lp];
                for (int a = 0; a < 3; ++a) P(a, a) += lambda * std::max(P(a, a), 1.0);
                const double det = P.determinant();
                if (!std::isfinite(det) || std::fabs(det) < 1e-18) {
                  Pinv[(size_t)lp].setZero();
                  continue;
                }
                Pinv[(size_t)lp] = P.inverse();
                const Eigen::Vector3d Pinv_gp = Pinv[(size_t)lp] * gp[(size_t)lp];
                const auto& cs = Hcp_by_pt[(size_t)lp];
                for (size_t a = 0; a < cs.size(); ++a) {
                  const int ca = 6 * cs[a].slot;
                  const Eigen::Matrix<double, 6, 3> E_Pinv = cs[a].Hcp * Pinv[(size_t)lp];
                  rhs_w.segment<6>(ca).noalias() += cs[a].Hcp * Pinv_gp;
                  for (size_t b = a; b < cs.size(); ++b) {
                    const int cb = 6 * cs[b].slot;
                    const Mat6d blk = E_Pinv * cs[b].Hcp.transpose();
                    Sw.block<6, 6>(ca, cb).noalias() -= blk;
                    if (b != a) Sw.block<6, 6>(cb, ca).noalias() -= blk.transpose();
                  }
                }
              }
            });
            for (int w = 0; w < active_w; ++w) {
              S_dense.noalias() += loc_S_dense[(size_t)w];
              rhs.noalias() += loc_rhs[(size_t)w];
            }
          }

          Eigen::LLT<Eigen::MatrixXd> llt(S_dense);
          if (llt.info() == Eigen::Success) {
            dc = llt.solve(rhs);
          } else {
            Eigen::LDLT<Eigen::MatrixXd> ldlt(S_dense);
            if (ldlt.info() != Eigen::Success) {
              lambda *= 5.0;
              continue;
            }
            dc = ldlt.solve(rhs);
          }
          if (!dc.allFinite()) {
            lambda *= 5.0;
            continue;
          }
        }

        // Back-substitute point updates (parallel) & apply left SE(3) pose steps.
        std::vector<Eigen::Matrix3d> cand_R = cur_R;
        std::vector<Eigen::Vector3d> cand_t = cur_t;
        std::vector<Eigen::Vector3d> cand_X = cur_X;

        for (int i = 0; i < M; ++i) {
          const int si = pose_slot[i];
          if (si < 0) continue;
          const Eigen::Vector3d dw = dc.segment<3>(6 * si);
          const Eigen::Vector3d dt = dc.segment<3>(6 * si + 3);
          const Eigen::Matrix3d dR = expSO3(dw);
          cand_R[i] = dR * cur_R[i];
          cand_t[i] = dR * cur_t[i] + dt;
        }
        runWorkers(NP, [&](int /*w*/, int lp0, int lp1) {
          for (int lp = lp0; lp < lp1; ++lp) {
            Eigen::Vector3d b = -gp[(size_t)lp];
            for (const auto& c : Hcp_by_pt[(size_t)lp]) {
              b.noalias() -= c.Hcp.transpose() * dc.segment<6>(6 * c.slot);
            }
            cand_X[(size_t)lp] += Pinv[(size_t)lp] * b;
          }
        });

        const double cand_cost = evalCostOnly(cand_R, cand_t, cand_X);
        if (std::isfinite(cand_cost) && cand_cost < cur_cost) {
          const double rel = (cur_cost - cand_cost) / std::max(cur_cost, 1e-12);
          cur_R = std::move(cand_R);
          cur_t = std::move(cand_t);
          cur_X = std::move(cand_X);
          cur_cost = cand_cost;
          lambda = std::max(1e-7, lambda * 0.35);
          accepted = true;
          if (rel < 1e-5) iter = max_iters;
        } else {
          lambda = std::min(1e7, lambda * 5.0);
        }
      }
      if (!accepted) break;
    }

    R_cw = std::move(cur_R);
    t_cw = std::move(cur_t);
    for (int lp = 0; lp < NP_cam0; ++lp) points[pt_map[lp]].X = cur_X[(size_t)lp];
    if (wide_points) {
      for (const auto& cp_sync : coupled_wide_sync) {
        (*wide_points)[cp_sync.first].X = cur_X[(size_t)cp_sync.second];
      }
      for (int lw = 0; lw < NP_wide; ++lw) (*wide_points)[wide_map[lw]].X = cur_X[(size_t)(NP_cam0 + lw)];
    }
    return laser_terms_cnt;
  }

  static LiveDriftKnot interpLiveDrift(const std::vector<LiveDriftKnot>& log, double ts) {
    LiveDriftKnot out;
    out.ts = ts;
    if (log.empty() || ts <= log.front().ts) return out;
    if (ts >= log.back().ts) {
      out.yaw = log.back().yaw;
      out.t = log.back().t;
      out.q = log.back().q;
      out.has_rot6 = log.back().has_rot6;
      return out;
    }
    size_t lo = 0, hi = log.size() - 1;
    while (lo + 1 < hi) {
      const size_t mid = (lo + hi) >> 1;
      if (log[mid].ts <= ts) lo = mid;
      else hi = mid;
    }
    const auto& a = log[lo];
    const auto& b = log[hi];
    const double span = b.ts - a.ts;
    if (span <= 1e-9) {
      out.yaw = a.yaw;
      out.t = a.t;
      out.q = a.q;
      out.has_rot6 = a.has_rot6;
      return out;
    }
    const double u = std::clamp((ts - a.ts) / span, 0.0, 1.0);
    out.yaw = wrapAngle(a.yaw + u * wrapAngle(b.yaw - a.yaw));
    out.t = a.t + u * (b.t - a.t);
    if (a.has_rot6 || b.has_rot6) {
      Eigen::Quaterniond qa = a.has_rot6 ? a.q.normalized() : Eigen::Quaterniond(rotZ(a.yaw));
      Eigen::Quaterniond qb = b.has_rot6 ? b.q.normalized() : Eigen::Quaterniond(rotZ(b.yaw));
      if (qa.dot(qb) < 0.0) qb.coeffs() = -qb.coeffs();
      out.q = qa.slerp(u, qb).normalized();
      if (out.q.w() < 0.0) out.q.coeffs() = -out.q.coeffs();
      out.has_rot6 = true;
    }
    return out;
  }

  /// Build packed 8-double-per-knot 6-DoF residuals `[ts, qw, qx, qy, qz, dtx, dty, dtz]`
  /// covering all BA keyframes AND all live-drift EMA ramp timestamps.
  static std::vector<double> buildResidualDeltas6DoF(
      const std::vector<const Keyframe*>& kfs,
      const std::vector<Eigen::Matrix3d>& opt_R_WC,
      const std::vector<Eigen::Vector3d>& opt_p_CinW,
      const std::vector<LiveDriftKnot>& live_log) {
    struct Se3Knot {
      double ts;
      Eigen::Quaterniond q;
      Eigen::Vector3d t;
    };
    const size_t M = kfs.size();
    std::vector<Se3Knot> final_knots;
    final_knots.reserve(M);
    for (size_t i = 0; i < M; ++i) {
      // Exact world-frame SE(3) mapping raw VIO pose -> BA pose:
      //   R_final = R_WC_ba * R_WC_vio^T
      //   t_final = p_CinW_ba - R_final * p_CinW_vio
      const Eigen::Matrix3d R_final = opt_R_WC[i] * kfs[i]->R_WC_vio.transpose();
      const Eigen::Vector3d t_final = opt_p_CinW[i] - R_final * kfs[i]->p_CinW_vio;
      Eigen::Quaterniond q(R_final);
      q.normalize();
      if (q.w() < 0.0) q.coeffs() = -q.coeffs();
      final_knots.push_back({kfs[i]->ts, q, t_final});
    }
    std::sort(final_knots.begin(), final_knots.end(),
              [](const Se3Knot& a, const Se3Knot& b) { return a.ts < b.ts; });

    auto interpFinal = [&](double ts) -> std::pair<Eigen::Matrix3d, Eigen::Vector3d> {
      if (ts <= final_knots.front().ts) {
        return {final_knots.front().q.toRotationMatrix(), final_knots.front().t};
      }
      if (ts >= final_knots.back().ts) {
        return {final_knots.back().q.toRotationMatrix(), final_knots.back().t};
      }
      size_t lo = 0, hi = final_knots.size() - 1;
      while (lo + 1 < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (final_knots[mid].ts <= ts) lo = mid;
        else hi = mid;
      }
      const auto& a = final_knots[lo];
      const auto& b = final_knots[hi];
      const double span = b.ts - a.ts;
      if (span <= 1e-9) return {a.q.toRotationMatrix(), a.t};
      const double u = std::clamp((ts - a.ts) / span, 0.0, 1.0);
      Eigen::Quaterniond qb = b.q;
      if (a.q.dot(qb) < 0.0) qb.coeffs() = -qb.coeffs();
      Eigen::Quaterniond q = a.q.slerp(u, qb);
      q.normalize();
      return {q.toRotationMatrix(), a.t + u * (b.t - a.t)};
    };

    std::vector<double> all_ts;
    all_ts.reserve(final_knots.size() + live_log.size());
    for (const auto& k : final_knots) all_ts.push_back(k.ts);
    for (const auto& l : live_log) all_ts.push_back(l.ts);
    std::sort(all_ts.begin(), all_ts.end());
    std::vector<double> uniq_ts;
    uniq_ts.reserve(all_ts.size());
    for (double t : all_ts) {
      if (uniq_ts.empty() || (t - uniq_ts.back()) >= 1e-5) uniq_ts.push_back(t);
    }

    std::vector<double> out;
    out.reserve(uniq_ts.size() * 8);
    for (double ts : uniq_ts) {
      const auto [R_final, t_final] = interpFinal(ts);
      const LiveDriftKnot live = interpLiveDrift(live_log, ts);
      const Eigen::Matrix3d R_live = live.rotation();
      // T_res = T_final * T_live^{-1} => R_res = R_final * R_live^T, t_res = t_final - R_res * t_live
      const Eigen::Matrix3d R_res = R_final * R_live.transpose();
      const Eigen::Vector3d t_res = t_final - R_res * live.t;
      Eigen::Quaterniond q_res(R_res);
      q_res.normalize();
      if (q_res.w() < 0.0) q_res.coeffs() = -q_res.coeffs();
      out.push_back(ts);
      out.push_back(q_res.w());
      out.push_back(q_res.x());
      out.push_back(q_res.y());
      out.push_back(q_res.z());
      out.push_back(t_res.x());
      out.push_back(t_res.y());
      out.push_back(t_res.z());
    }
    return out;
  }
};

}  // namespace supervins
