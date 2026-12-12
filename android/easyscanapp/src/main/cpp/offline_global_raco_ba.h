#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#ifndef GLOBAL_RACO_BA_NO_POSELIB
#include <PoseLib/robust.h>
#endif

#if defined(__ANDROID__) && !defined(GLOBAL_RACO_BA_HOST_TEST)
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
  static constexpr int kMaxBaKfs = 90;
  static constexpr int kMaxPairs = 420;
  static constexpr int kMaxBaPoints = 3200;

  struct Camera {
    double fx = 432.0;
    double fy = 432.0;
    double cx = 320.0;
    double cy = 240.0;
    int width = 640;
    int height = 480;
  };

  struct LiveDriftKnot {
    double ts = 0.0;
    double yaw = 0.0;
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
  };

  struct Keyframe {
    double ts = 0.0;
    // Raw VIO camera-to-world pose at capture (world frame W_vio).
    Eigen::Matrix3d R_WC_vio = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_CinW_vio = Eigen::Vector3d::Zero();
    // Initial camera-to-world pose from 4-DoF PoseGraph4DoF (starting point for 6-DoF BA).
    Eigen::Matrix3d R_WC_init = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_CinW_init = Eigen::Vector3d::Zero();
    // True when captured while 2-World Splat Lock was locked: pins this keyframe in BA.
    bool is_fixed_anchor = false;

    int n_kp = 0;
    std::vector<float> kp;    // 2 * n_kp (640x480 px)
    std::vector<float> un;    // 2 * n_kp (undistorted normalized ray x/z, y/z)
    std::vector<float> cov;   // 3 * n_kp (RaCo sxx, sxy, syy in 640x480 px^2; optional)
    std::vector<float> desc;  // 64 * n_kp (L2-normalized 64-D XFeat)
    std::vector<uint8_t> has_3d;
    std::vector<Eigen::Vector3f> p3d_cam;
    float global_desc[kDescDim] = {};
  };

  struct Snapshot {
    Camera cam;
    std::vector<Keyframe> kfs;
    std::vector<LiveDriftKnot> live_drift_log;
  };

  /// Match callback signature (matches `sp_loop_lightglue_match` / `sp_lightglue_match`).
  /// Returns number of matched pairs written to `out_pairs` as `[a0, b0, a1, b1, ...]`.
  using MatchFn = std::function<int(
      const float* kp0, const float* desc0, int n0,
      const float* kp1, const float* desc1, int n1,
      int* out_pairs, int max_pairs)>;

  struct Options {
    int max_kfs = kMaxBaKfs;
    int max_pairs = kMaxPairs;
    int max_points = kMaxBaPoints;
    int pass1_iters = 12;
    int pass2_iters = 12;
    double pass1_huber_px = 3.0;
    double pass2_huber_px = 1.5;
    double ransac_epi_px = 2.5;
    int min_seq_inliers = 14;
    int min_loop_inliers = 16;
    double min_tri_angle_deg = 1.2;
    double grav_sigma_rad = 0.012;     // ~0.69 deg IMU gravity prior
    double odom_rot_base_rad = 0.003;  // ~0.17 deg Fold5 MEMS gyro relative rotation floor
    double odom_rot_rel = 0.015;
    double odom_pos_base_m = 0.0025;   // 2.5 mm relative step floor
    double odom_pos_rel = 0.030;       // 3.0% of step length
    double max_accept_rms_px = 2.2;
    double min_scale_ratio = 0.92;
    double max_scale_ratio = 1.08;
    double max_grav_delta_deg = 2.5;
    // Physical & coverage safety gates (reject sparse starved captures and false symmetry twists):
    double max_kf_gap_s = 20.0;        // Max unkeyframed gap with significant camera motion (>12 cm or >20 deg)
    double max_kf_gap_abs_s = 35.0;    // Absolute unkeyframed gap cap regardless of endpoint proximity
    double pair_yaw_base_deg = 1.8;    // Pre-BA per-loop-pair gyro yaw-drift consistency floor
    double pair_yaw_deg_per_s = 0.045;
    double pair_yaw_deg_per_m = 0.35;
    double pair_yaw_min_deg = 2.5;
    double pair_yaw_max_deg = 6.0;
    double odom_twist_floor_deg = 2.0; // Post-BA single-step consecutive-KF odometry twist ceiling
    double odom_twist_base_deg = 1.5;
    double odom_twist_deg_per_s = 0.15;
    double odom_twist_deg_per_m = 2.0;
    double total_rot_base_deg = 1.5;   // Post-BA total gyro rotation correction ceiling
    double total_rot_deg_per_s = 0.03;
    double total_rot_min_deg = 2.5;
    double total_rot_max_deg = 6.0;
    bool use_aniso_cov = true;
  };

  struct Result {
    bool accepted = false;
    std::string reject_reason;
    int kfs_total = 0;
    int kfs_used = 0;
    int fixed_anchors = 0;
    int pairs_tried = 0;
    int seq_pairs_verified = 0;
    int loop_pairs_verified = 0;
    int loop_pairs_rej_yaw = 0;
    int tracks_built = 0;
    int points_final = 0;
    double init_rms_px = 0.0;
    double final_rms_px = 0.0;
    double scale_ratio = 1.0;
    double max_shift_mm = 0.0;
    double max_rot_deg = 0.0;
    double max_grav_delta_deg = 0.0;
    double max_kf_gap_s = 0.0;
    double max_step_twist_deg = 0.0;
    double match_ms = 0.0;
    double ba_ms = 0.0;
    double total_ms = 0.0;
    // Packed 8 doubles per knot: [ts, qw, qx, qy, qz, dtx, dty, dtz]
    std::vector<double> deltas_6dof;
    // Optimized camera-to-world poses for the selected keyframes (diagnostics / tests).
    std::vector<int> selected_indices;
    std::vector<Eigen::Matrix3d> opt_R_WC;
    std::vector<Eigen::Vector3d> opt_p_CinW;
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

  /// Pure C++ 64-D L2-normalized Mutual Nearest Neighbor fallback matcher (used if HTP LighterGlue
  /// is unavailable or in host unit tests without TFLite).
  static int matchMnn64(
      const float* desc0, int n0,
      const float* desc1, int n1,
      int* out_pairs, int max_pairs,
      float min_dot = 0.78f, float max_ratio = 0.90f) {
    if (!desc0 || !desc1 || !out_pairs || n0 <= 0 || n1 <= 0 || max_pairs <= 0) return 0;
    std::vector<int> best01((size_t)n0, -1);
    std::vector<float> best01_d((size_t)n0, -1.0f);
    std::vector<int> best10((size_t)n1, -1);
    std::vector<float> best10_d((size_t)n1, -1.0f);

    for (int i = 0; i < n0; ++i) {
      const float* a = desc0 + (size_t)i * kDescDim;
      int b1 = -1;
      float d1 = -2.0f, d2 = -2.0f;
      for (int j = 0; j < n1; ++j) {
        const float* b = desc1 + (size_t)j * kDescDim;
        float dot = 0.0f;
        for (int c = 0; c < kDescDim; ++c) dot += a[c] * b[c];
        if (dot > d1) {
          d2 = d1;
          d1 = dot;
          b1 = j;
        } else if (dot > d2) {
          d2 = dot;
        }
        if (dot > best10_d[j]) {
          best10_d[j] = dot;
          best10[j] = i;
        }
      }
      if (b1 >= 0 && d1 >= min_dot) {
        // Cosine distance ratio test: (1 - d1) <= ratio^2 * (1 - d2)
        const float dist1 = std::max(0.0f, 1.0f - d1);
        const float dist2 = std::max(1e-6f, 1.0f - d2);
        if (dist1 <= max_ratio * max_ratio * dist2) {
          best01[i] = b1;
          best01_d[i] = d1;
        }
      }
    }

    int cnt = 0;
    for (int i = 0; i < n0 && cnt < max_pairs; ++i) {
      const int j = best01[i];
      if (j >= 0 && best10[j] == i) {
        out_pairs[cnt * 2 + 0] = i;
        out_pairs[cnt * 2 + 1] = j;
        ++cnt;
      }
    }
    return cnt;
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
      char jbuf[1024];
      std::snprintf(
          jbuf, sizeof(jbuf),
          "{\"accepted\":%s,\"reason\":\"%s\",\"kfs_total\":%d,\"kfs_used\":%d,"
          "\"fixed_anchors\":%d,\"pairs_tried\":%d,\"seq_pairs\":%d,\"loop_pairs\":%d,"
          "\"loop_pairs_rej_yaw\":%d,\"tracks\":%d,\"points\":%d,\"init_rms_px\":%.3f,\"final_rms_px\":%.3f,"
          "\"scale_ratio\":%.4f,\"max_shift_mm\":%.2f,\"max_rot_deg\":%.3f,"
          "\"max_grav_delta_deg\":%.3f,\"max_kf_gap_s\":%.2f,\"max_step_twist_deg\":%.3f,"
          "\"match_ms\":%.1f,\"ba_ms\":%.1f,\"total_ms\":%.1f}",
          res.accepted ? "true" : "false",
          res.reject_reason.c_str(),
          res.kfs_total, res.kfs_used, res.fixed_anchors,
          res.pairs_tried, res.seq_pairs_verified, res.loop_pairs_verified,
          res.loop_pairs_rej_yaw, res.tracks_built, res.points_final,
          res.init_rms_px, res.final_rms_px,
          res.scale_ratio, res.max_shift_mm, res.max_rot_deg, res.max_grav_delta_deg,
          res.max_kf_gap_s, res.max_step_twist_deg,
          res.match_ms, res.ba_ms, res.total_ms);
      res.json_report = jbuf;
      if (res.accepted) {
        char sbuf[256];
        std::snprintf(
            sbuf, sizeof(sbuf),
            "RaCo 6-DoF Global BA: %d KFs · %d loops · %d pts (%.2f→%.2f px · max %.1f mm / %.2f°)",
            res.kfs_used, res.loop_pairs_verified, res.points_final,
            res.init_rms_px, res.final_rms_px, res.max_shift_mm, res.max_rot_deg);
        res.summary = sbuf;
      }
    };

    if ((int)snap.kfs.size() < 6) {
      res.reject_reason = "too_few_keyframes";
      finalizeReport();
      return res;
    }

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
    for (int i = 0; i < M; ++i) {
      kfs[i] = &snap.kfs[sel[i]];
      if (kfs[i]->is_fixed_anchor) ++fixed_cnt;
    }
    res.fixed_anchors = fixed_cnt;

    // 1b. Coverage safety gate: never interpolate a 6-DoF BA warp across massive unkeyframed blind gaps
    // (e.g. a stalled keyframer or >20 s dropout while orbiting) and precompute cumulative VIO path length.
    std::vector<double> cum_vio_dist((size_t)M, 0.0);
    double max_kf_gap_s = 0.0;
    bool sparse_gap_bad = false;
    for (int i = 1; i < M; ++i) {
      const double ds = (kfs[i]->p_CinW_vio - kfs[i - 1]->p_CinW_vio).norm();
      cum_vio_dist[i] = cum_vio_dist[i - 1] + (std::isfinite(ds) ? ds : 0.0);
      const double dt = kfs[i]->ts - kfs[i - 1]->ts;
      if (std::isfinite(dt) && dt > max_kf_gap_s) max_kf_gap_s = dt;
      if (std::isfinite(dt) && dt > opt.max_kf_gap_s) {
        const double drot_deg = logSO3(kfs[i]->R_WC_vio * kfs[i - 1]->R_WC_vio.transpose()).norm() * (180.0 / M_PI);
        if (dt > opt.max_kf_gap_abs_s || ds > 0.12 || drot_deg > 20.0) {
          sparse_gap_bad = true;
        }
      }
    }
    res.max_kf_gap_s = max_kf_gap_s;
    if (sparse_gap_bad) {
      res.reject_reason = "sparse_kf_gap";
      finalizeReport();
      GBALOGW("rejected (sparse_kf_gap): max_kf_gap=%.1fs (limit=%.1fs/%.1fs) kfs=%d/%d",
              res.max_kf_gap_s, opt.max_kf_gap_s, opt.max_kf_gap_abs_s, res.kfs_used, res.kfs_total);
      return res;
    }

    // 2. Discover sequential + covisible loop candidate pairs.
    const std::vector<CandPair> cand_pairs = discoverPairs(kfs, opt.max_pairs);
    res.pairs_tried = (int)cand_pairs.size();
    if (cand_pairs.empty()) {
      res.reject_reason = "no_candidate_pairs";
      finalizeReport();
      return res;
    }

    // 3. Match pairs via HTP LighterGlue (or MNN fallback) + geometric 5-pt LO-RANSAC verification.
    const auto t_m0 = std::chrono::steady_clock::now();
    std::vector<VerifiedPair> verified;
    verified.reserve(cand_pairs.size());
    std::vector<int> pair_buf(640);

    for (const auto& cp : cand_pairs) {
      const Keyframe& A = *kfs[cp.a];
      const Keyframe& B = *kfs[cp.b];
      if (A.n_kp < 14 || B.n_kp < 14) continue;
      if ((int)A.desc.size() < A.n_kp * kDescDim || (int)B.desc.size() < B.n_kp * kDescDim) continue;

      int nm = 0;
      if (match_fn) {
        nm = match_fn(A.kp.data(), A.desc.data(), A.n_kp,
                      B.kp.data(), B.desc.data(), B.n_kp,
                      pair_buf.data(), 300);
      } else {
        nm = matchMnn64(A.desc.data(), A.n_kp, B.desc.data(), B.n_kp, pair_buf.data(), 300);
      }
      const int min_req = cp.is_loop ? opt.min_loop_inliers : opt.min_seq_inliers;
      if (nm < min_req) continue;

      std::vector<std::pair<int, int>> raw_m;
      raw_m.reserve((size_t)nm);
      for (int k = 0; k < nm; ++k) {
        const int ia = pair_buf[k * 2 + 0];
        const int ib = pair_buf[k * 2 + 1];
        if (ia >= 0 && ia < A.n_kp && ib >= 0 && ib < B.n_kp) {
          raw_m.emplace_back(ia, ib);
        }
      }
      if ((int)raw_m.size() < min_req) continue;

      std::vector<std::pair<int, int>> inl;
      Eigen::Matrix3d R_ba_est = Eigen::Matrix3d::Identity();
      if (!verifyPairGeometry(A, B, snap.cam, raw_m, opt.ransac_epi_px, min_req, inl, R_ba_est)) {
        continue;
      }

      // Gravity & gyro yaw-drift consistency gates on ALL verified pairs (both sequential & loop):
      // 1. IMU gravity in A & B must agree under R_ba_est (<= 4.5 deg).
      // 2. Recovered world-Z yaw vs integrated MEMS gyro must stay within physical yaw-drift
      //    bounds (rejects round/repetitive-texture symmetry matches & small-baseline 5-pt flips
      //    before tracks are built).
      {
        const Eigen::Vector3d g_a = A.R_WC_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
        const Eigen::Vector3d g_b = B.R_WC_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
        const double g_cos = std::clamp((R_ba_est * g_a).dot(g_b), -1.0, 1.0);
        const double g_err_deg = std::acos(g_cos) * (180.0 / M_PI);
        if (!std::isfinite(g_err_deg) || g_err_deg > 4.5) {
          continue;
        }
        const Eigen::Matrix3d R_err_W = A.R_WC_vio * R_ba_est.transpose() * B.R_WC_vio.transpose();
        const double yaw_err_deg = std::fabs(std::atan2(R_err_W(1, 0), R_err_W(0, 0))) * (180.0 / M_PI);
        const double pair_dt = std::max(0.0, std::fabs(B.ts - A.ts));
        const double pair_path_m = std::max(0.0, cum_vio_dist[cp.b] - cum_vio_dist[cp.a]);
        const double allow_yaw_deg = std::clamp(
            std::max(opt.pair_yaw_base_deg + opt.pair_yaw_deg_per_s * pair_dt,
                     opt.pair_yaw_base_deg + opt.pair_yaw_deg_per_m * pair_path_m),
            opt.pair_yaw_min_deg, opt.pair_yaw_max_deg);
        if (!std::isfinite(yaw_err_deg) || yaw_err_deg > allow_yaw_deg) {
          if (cp.is_loop) res.loop_pairs_rej_yaw++;
          continue;
        }
      }

      if (cp.is_loop) res.loop_pairs_verified++;
      else res.seq_pairs_verified++;
      verified.push_back({cp.a, cp.b, cp.is_loop, std::move(inl)});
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

    // 5. Run 2-pass 6-DoF Sparse Schur-Complement LM Bundle Adjustment.
    // Parameterization: world-to-camera (R_cw, t_cw) so X_c = R_cw * X_w + t_cw.
    std::vector<Eigen::Matrix3d> R_cw((size_t)M), R_cw_vio((size_t)M);
    std::vector<Eigen::Vector3d> t_cw((size_t)M), t_cw_vio((size_t)M);
    std::vector<uint8_t> is_fixed((size_t)M, 0);
    for (int i = 0; i < M; ++i) {
      R_cw[i] = kfs[i]->R_WC_init.transpose();
      t_cw[i] = -R_cw[i] * kfs[i]->p_CinW_init;
      R_cw_vio[i] = kfs[i]->R_WC_vio.transpose();
      t_cw_vio[i] = -R_cw_vio[i] * kfs[i]->p_CinW_vio;
      is_fixed[i] = kfs[i]->is_fixed_anchor ? 1 : 0;
    }
    if (fixed_cnt == 0) {
      is_fixed[0] = 1;  // Fix gauge at first keyframe when no 2-World anchors exist
    }
    int n_var = 0;
    for (int i = 0; i < M; ++i) if (!is_fixed[i]) ++n_var;
    if (n_var == 0) {
      res.ba_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_ba0).count();
      res.reject_reason = "all_keyframes_fixed";
      finalizeReport();
      return res;
    }

    const double init_path_len = computePathLength(R_cw, t_cw);
    res.init_rms_px = computeRawRmsPx(kfs, snap.cam, R_cw, t_cw, points);

    // Pass 1: pull loop-drifted segments together with generous Huber knee.
    runSchurLmPass(kfs, snap.cam, R_cw_vio, t_cw_vio, is_fixed,
                   R_cw, t_cw, points, opt.pass1_iters, opt.pass1_huber_px, opt);

    // Re-triangulate & prune bad observations / behind-camera points.
    retriangulateAndPrune(kfs, snap.cam, R_cw, t_cw, points, 3.8, opt.min_tri_angle_deg);

    // Pass 2: tight sub-pixel 6-DoF polish.
    runSchurLmPass(kfs, snap.cam, R_cw_vio, t_cw_vio, is_fixed,
                   R_cw, t_cw, points, opt.pass2_iters, opt.pass2_huber_px, opt);

    retriangulateAndPrune(kfs, snap.cam, R_cw, t_cw, points, 3.0, opt.min_tri_angle_deg);

    int valid_final = 0;
    for (const auto& p : points) if (p.valid) ++valid_final;
    res.points_final = valid_final;
    res.final_rms_px = computeRawRmsPx(kfs, snap.cam, R_cw, t_cw, points);
    res.ba_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_ba0).count();

    // 6. Strict physical & geometric acceptance gate (rollback on any anomaly).
    const double final_path_len = computePathLength(R_cw, t_cw);
    res.scale_ratio = (init_path_len > 0.05) ? (final_path_len / init_path_len) : 1.0;

    res.opt_R_WC.resize((size_t)M);
    res.opt_p_CinW.resize((size_t)M);
    bool all_finite = true;
    double max_grav_deg = 0.0;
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
      // Check gravity tilt deviation vs raw IMU gravity direction.
      const Eigen::Vector3d g_meas = R_cw_vio[i] * Eigen::Vector3d(0.0, 0.0, 1.0);
      const Eigen::Vector3d g_opt = R_cw[i] * Eigen::Vector3d(0.0, 0.0, 1.0);
      const double g_deg = std::acos(std::clamp(g_meas.dot(g_opt), -1.0, 1.0)) * (180.0 / M_PI);
      if (g_deg > max_grav_deg) max_grav_deg = g_deg;

      // Measure shift relative to starting (PoseGraph4DoF) pose.
      const double dp = (res.opt_p_CinW[i] - kfs[i]->p_CinW_init).norm();
      const double dr_deg = logSO3(res.opt_R_WC[i] * kfs[i]->R_WC_init.transpose()).norm() * (180.0 / M_PI);
      if (dp > max_shift_m) max_shift_m = dp;
      if (dr_deg > max_rot_deg) max_rot_deg = dr_deg;
    }
    res.max_grav_delta_deg = max_grav_deg;
    res.max_shift_mm = max_shift_m * 1000.0;
    res.max_rot_deg = max_rot_deg;

    // Single-step odometry twist gate & total gyro rotation ceiling:
    // Rejects any BA solution that introduces physically impossible single-edge gyro twist
    // (e.g. 4.2 deg in 0.6 s) or bends total heading past Fold5 MEMS gyro drift limits.
    bool odom_twist_bad = false;
    double max_step_twist_deg = 0.0;
    if (all_finite) {
      for (int i = 0; i + 1 < M; ++i) {
        const Eigen::Matrix3d R_rel_vio = R_cw_vio[i + 1] * R_cw_vio[i].transpose();
        const Eigen::Matrix3d R_rel_opt = R_cw[i + 1] * R_cw[i].transpose();
        const double twist_deg = logSO3(R_rel_opt * R_rel_vio.transpose()).norm() * (180.0 / M_PI);
        if (std::isfinite(twist_deg) && twist_deg > max_step_twist_deg) {
          max_step_twist_deg = twist_deg;
        }
        const double dt = std::max(0.0, kfs[i + 1]->ts - kfs[i]->ts);
        const double ds = (kfs[i + 1]->p_CinW_vio - kfs[i]->p_CinW_vio).norm();
        const double allow_step = std::max(
            opt.odom_twist_floor_deg,
            opt.odom_twist_base_deg + opt.odom_twist_deg_per_s * dt + opt.odom_twist_deg_per_m * ds);
        if (!std::isfinite(twist_deg) || twist_deg > allow_step) {
          odom_twist_bad = true;
        }
      }
    }
    res.max_step_twist_deg = max_step_twist_deg;

    const double scan_dur_s = (M >= 2 && kfs.back()->ts > kfs.front()->ts)
        ? (kfs.back()->ts - kfs.front()->ts) : 0.0;
    const double max_allowed_rot_deg = std::clamp(
        opt.total_rot_base_deg + opt.total_rot_deg_per_s * scan_dur_s,
        opt.total_rot_min_deg, opt.total_rot_max_deg);
    double max_vio_rot_deg = 0.0;
    if (all_finite) {
      int gauge_idx = 0;
      for (int i = 0; i < M; ++i) {
        if (is_fixed[i]) { gauge_idx = i; break; }
      }
      const Eigen::Matrix3d R_gauge_vio = res.opt_R_WC[gauge_idx] * kfs[gauge_idx]->R_WC_vio.transpose();
      for (int i = 0; i < M; ++i) {
        const Eigen::Matrix3d R_rel =
            R_gauge_vio.transpose() * (res.opt_R_WC[i] * kfs[i]->R_WC_vio.transpose());
        const double r_deg = logSO3(R_rel).norm() * (180.0 / M_PI);
        if (std::isfinite(r_deg) && r_deg > max_vio_rot_deg) max_vio_rot_deg = r_deg;
      }
    }

    if (!all_finite) {
      res.reject_reason = "non_finite_pose";
    } else if (valid_final < 40) {
      res.reject_reason = "too_few_final_points";
    } else if (!std::isfinite(res.final_rms_px) || res.final_rms_px <= 0.0 || res.final_rms_px > opt.max_accept_rms_px) {
      res.reject_reason = "high_final_rms";
    } else if (std::isfinite(res.init_rms_px) && res.init_rms_px > 0.85 && res.final_rms_px > res.init_rms_px * 1.02) {
      res.reject_reason = "rms_did_not_improve";
    } else if (res.scale_ratio < opt.min_scale_ratio || res.scale_ratio > opt.max_scale_ratio) {
      res.reject_reason = "scale_ratio_out_of_bounds";
    } else if (max_grav_deg > opt.max_grav_delta_deg) {
      res.reject_reason = "gravity_tilt_exceeded";
    } else if (odom_twist_bad) {
      res.reject_reason = "odom_twist_exceeded";
    } else if (max_rot_deg > max_allowed_rot_deg || max_vio_rot_deg > max_allowed_rot_deg) {
      res.reject_reason = "total_rot_exceeded";
    } else {
      res.accepted = true;
      res.reject_reason = "ok";
    }

    // 7. Export exact per-knot 6-DoF residual transforms mapping recorded poses -> BA poses.
    if (res.accepted) {
      res.deltas_6dof = buildResidualDeltas6DoF(kfs, res.opt_R_WC, res.opt_p_CinW, snap.live_drift_log);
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
    GBALOG("accepted=%d (%s) kfs=%d/%d gap=%.1fs pairs=%d(seq=%d,loop=%d,rejYaw=%d) pts=%d rms=%.2f->%.2fpx scale=%.4f grav=%.2fdeg twist=%.2fdeg shift=%.1fmm/%.2fdeg t=%.0fms(m=%.0f,ba=%.0f)",
           res.accepted ? 1 : 0, res.reject_reason.c_str(),
           res.kfs_used, res.kfs_total, res.max_kf_gap_s, res.pairs_tried,
           res.seq_pairs_verified, res.loop_pairs_verified, res.loop_pairs_rej_yaw,
           res.points_final, res.init_rms_px, res.final_rms_px, res.scale_ratio,
           res.max_grav_delta_deg, res.max_step_twist_deg, res.max_shift_mm, res.max_rot_deg,
           res.total_ms, res.match_ms, res.ba_ms);
    return res;
  }

private:
  struct CandPair {
    int a, b;
    bool is_loop;
    double score;
  };

  struct VerifiedPair {
    int a, b;
    bool is_loop;
    std::vector<std::pair<int, int>> inliers;
  };

  struct TrackObs {
    int kf;
    int kp;
  };

  struct BaPoint {
    Eigen::Vector3d X = Eigen::Vector3d::Zero();
    std::vector<TrackObs> obs;
    bool valid = false;
    bool spans_loop = false;
  };

  static std::vector<int> selectKeyframes(const std::vector<Keyframe>& kfs, int max_kfs) {
    const int N = (int)kfs.size();
    const int cap = std::max(6, max_kfs);
    if (N <= cap) {
      std::vector<int> all((size_t)N);
      std::iota(all.begin(), all.end(), 0);
      return all;
    }
    std::vector<uint8_t> keep((size_t)N, 0);
    keep[0] = 1;
    keep[N - 1] = 1;
    int kept = 2;

    // Preserve fixed 2-World anchors (thinned uniformly if > cap / 3).
    std::vector<int> fixed_idx;
    for (int i = 1; i < N - 1; ++i) if (kfs[i].is_fixed_anchor) fixed_idx.push_back(i);
    const int fixed_budget = std::min((int)fixed_idx.size(), cap / 3);
    if (fixed_budget > 0) {
      for (int k = 0; k < fixed_budget; ++k) {
        const int idx = fixed_idx[(size_t)((k * (int)fixed_idx.size()) / fixed_budget)];
        if (!keep[idx]) {
          keep[idx] = 1;
          ++kept;
        }
      }
    }

    // Arc-length + rotation uniform sampling for the remaining slots.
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
        // Pick nearest unkept neighbor.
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
    for (int i = 0; i < M; ++i) look[i] = kfs[i]->R_WC_init.col(2).normalized();

    for (int i = 0; i < M; ++i) {
      std::vector<CandPair> row;
      for (int j = i + 4; j < M; ++j) {
        const double dist = (kfs[j]->p_CinW_init - kfs[i]->p_CinW_init).norm();
        const double dot = look[i].dot(look[j]);
        double gsim = 0.0;
        for (int c = 0; c < kDescDim; ++c) gsim += double(kfs[i]->global_desc[c]) * double(kfs[j]->global_desc[c]);
        const bool spatial_hit = (dist <= 0.70 && dot >= 0.45 && gsim >= 0.48);
        const bool visual_hit = (gsim >= 0.70 && dot >= 0.25);
        if (spatial_hit || visual_hit) {
          const double sc = gsim + 0.35 * std::max(0.0, dot) - 0.45 * std::min(dist, 1.5);
          row.push_back({i, j, true, sc});
        }
      }
      if (row.size() > 4) {
        std::partial_sort(row.begin(), row.begin() + 4, row.end(),
                          [](const CandPair& x, const CandPair& y) { return x.score > y.score; });
        row.resize(4);
      }
      loops.insert(loops.end(), row.begin(), row.end());
    }

    std::sort(loops.begin(), loops.end(),
              [](const CandPair& x, const CandPair& y) { return x.score > y.score; });

    // Always keep sequential links (prioritizing step 1, then 2, then 3) + top loop pairs within cap.
    std::vector<CandPair> out;
    out.reserve((size_t)std::min(max_pairs, (int)(seq.size() + loops.size())));
    const int loop_budget = std::min((int)loops.size(), std::max(40, max_pairs / 2));
    const int seq_budget = std::max(M - 1, max_pairs - loop_budget);
    std::sort(seq.begin(), seq.end(),
              [](const CandPair& x, const CandPair& y) {
                if (x.score != y.score) return x.score > y.score;
                return x.a < y.a;
              });
    for (int i = 0; i < (int)seq.size() && (int)out.size() < seq_budget; ++i) out.push_back(seq[i]);
    for (int i = 0; i < loop_budget && (int)out.size() < max_pairs; ++i) out.push_back(loops[i]);
    return out;
  }

  static bool verifyPairGeometry(
      const Keyframe& A,
      const Keyframe& B,
      const Camera& cam,
      const std::vector<std::pair<int, int>>& raw_m,
      double epi_px,
      int min_inliers,
      std::vector<std::pair<int, int>>& out_inliers,
      Eigen::Matrix3d& out_R_ba) {
    out_inliers.clear();
    if ((int)raw_m.size() < std::max(5, min_inliers)) return false;

#ifndef GLOBAL_RACO_BA_NO_POSELIB
    // Undistorted pinhole pixel coordinates match `poselib::Camera("PINHOLE", ...)` to 0.000 px!
    std::vector<poselib::Point2D> ptsA, ptsB;
    ptsA.reserve(raw_m.size());
    ptsB.reserve(raw_m.size());
    for (const auto& pr : raw_m) {
      ptsA.emplace_back(cam.fx * double(A.un[pr.first * 2]) + cam.cx,
                        cam.fy * double(A.un[pr.first * 2 + 1]) + cam.cy);
      ptsB.emplace_back(cam.fx * double(B.un[pr.second * 2]) + cam.cx,
                        cam.fy * double(B.un[pr.second * 2 + 1]) + cam.cy);
    }
    poselib::Camera pl_cam("PINHOLE", {cam.fx, cam.fy, cam.cx, cam.cy}, cam.width, cam.height);
    poselib::RansacOptions rOpt;
    rOpt.max_iterations = 400;
    rOpt.min_iterations = 30;
    rOpt.success_prob = 0.999;
    rOpt.max_epipolar_error = epi_px;
    rOpt.seed = 42;
    poselib::BundleOptions bOpt;
    bOpt.max_iterations = 20;
    bOpt.loss_type = poselib::BundleOptions::CAUCHY;
    bOpt.loss_scale = epi_px;

    poselib::CameraPose rel;
    std::vector<char> mask;
    const poselib::RansacStats stats =
        poselib::estimate_relative_pose(ptsA, ptsB, pl_cam, pl_cam, rOpt, bOpt, &rel, &mask);
    if ((int)stats.num_inliers < min_inliers || mask.size() != raw_m.size()) return false;
    out_R_ba = rel.R();
    if (!out_R_ba.allFinite()) return false;
    out_inliers.reserve(stats.num_inliers);
    for (size_t k = 0; k < raw_m.size(); ++k) {
      if (mask[k]) out_inliers.push_back(raw_m[k]);
    }
    return (int)out_inliers.size() >= min_inliers;
#else
    // Lightweight calibrated Sampson epipolar check seeded from initial relative pose (host test fallback).
    const Eigen::Matrix3d R_ba = B.R_WC_init.transpose() * A.R_WC_init;
    const Eigen::Vector3d t_ba = B.R_WC_init.transpose() * (A.p_CinW_init - B.p_CinW_init);
    out_R_ba = R_ba;
    const double t_norm = t_ba.norm();
    const double f_avg = 0.5 * (cam.fx + cam.fy);
    const double gate = std::max(epi_px * 3.0, 8.0);
    if (t_norm > 1e-3) {
      const Eigen::Matrix3d E = skew(t_ba / t_norm) * R_ba;
      for (const auto& pr : raw_m) {
        const Eigen::Vector3d x1(A.un[pr.first * 2], A.un[pr.first * 2 + 1], 1.0);
        const Eigen::Vector3d x2(B.un[pr.second * 2], B.un[pr.second * 2 + 1], 1.0);
        const Eigen::Vector3d Ex1 = E * x1;
        const Eigen::Vector3d Etx2 = E.transpose() * x2;
        const double num = x2.dot(Ex1);
        const double den = Ex1.x() * Ex1.x() + Ex1.y() * Ex1.y() + Etx2.x() * Etx2.x() + Etx2.y() * Etx2.y();
        if (den > 1e-12 && (std::fabs(num) / std::sqrt(den)) * f_avg <= gate) {
          out_inliers.push_back(pr);
        }
      }
    } else {
      for (const auto& pr : raw_m) {
        const Eigen::Vector3d r2 = R_ba * Eigen::Vector3d(A.un[pr.first * 2], A.un[pr.first * 2 + 1], 1.0);
        if (r2.z() > 0.1) {
          const double e = std::hypot(r2.x() / r2.z() - B.un[pr.second * 2],
                                      r2.y() / r2.z() - B.un[pr.second * 2 + 1]) * f_avg;
          if (e <= gate) out_inliers.push_back(pr);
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

    std::vector<uint8_t> node_touched((size_t)total_nodes, 0);
    std::vector<uint8_t> node_in_loop((size_t)total_nodes, 0);
    for (const auto& vp : verified) {
      for (const auto& m : vp.inliers) {
        const int u = offset[vp.a] + m.first;
        const int v = offset[vp.b] + m.second;
        const int ru = findRoot(u), rv = findRoot(v);
        if (ru != rv) parent[std::max(ru, rv)] = std::min(ru, rv);
        node_touched[u] = 1;
        node_touched[v] = 1;
        if (vp.is_loop) {
          node_in_loop[u] = 1;
          node_in_loop[v] = 1;
        }
      }
    }

    struct RawCluster {
      std::vector<TrackObs> obs;
      bool spans_loop = false;
    };
    std::unordered_map<int, RawCluster> clusters;
    clusters.reserve((size_t)total_nodes / 4 + 64);
    for (int i = 0; i < M; ++i) {
      for (int k = 0; k < kfs[i]->n_kp; ++k) {
        const int node = offset[i] + k;
        if (!node_touched[node]) continue;
        const int r = findRoot(node);
        auto& cl = clusters[r];
        cl.obs.push_back({i, k});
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

    std::vector<BaPoint> out;
    out.reserve(std::min<size_t>(clusters.size(), (size_t)opt.max_points * 2));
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
      out.push_back(std::move(bp));
    }

    // Keep up to opt.max_points ranked by (spans_loop, observation count desc).
    if ((int)out.size() > opt.max_points) {
      std::nth_element(
          out.begin(), out.begin() + opt.max_points, out.end(),
          [](const BaPoint& a, const BaPoint& b) {
            const int sa = (a.spans_loop ? 1000 : 0) + (int)a.obs.size();
            const int sb = (b.spans_loop ? 1000 : 0) + (int)b.obs.size();
            return sa > sb;
          });
      out.resize((size_t)opt.max_points);
    }
    return out;
  }

  static void retriangulateAndPrune(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      std::vector<BaPoint>& points,
      double max_reproj_px,
      double min_angle_deg) {
    for (auto& pt : points) {
      if (!pt.valid) continue;
      std::vector<TrackObs> kept;
      kept.reserve(pt.obs.size());
      for (const auto& ob : pt.obs) {
        const Eigen::Vector3d xc = R_cw[ob.kf] * pt.X + t_cw[ob.kf];
        if (xc.z() < 0.05 || xc.z() > 12.0) continue;
        const double du = cam.fx * (xc.x() / xc.z() - double(kfs[ob.kf]->un[ob.kp * 2]));
        const double dv = cam.fy * (xc.y() / xc.z() - double(kfs[ob.kf]->un[ob.kp * 2 + 1]));
        if (std::hypot(du, dv) <= max_reproj_px) kept.push_back(ob);
      }
      if (kept.size() < 2) {
        pt.valid = false;
        continue;
      }
      double max_ang = 0.0;
      for (size_t i = 0; i < kept.size(); ++i) {
        const Eigen::Vector3d Ci = -R_cw[kept[i].kf].transpose() * t_cw[kept[i].kf];
        for (size_t j = i + 1; j < kept.size(); ++j) {
          const Eigen::Vector3d Cj = -R_cw[kept[j].kf].transpose() * t_cw[kept[j].kf];
          const double a = parallaxDeg(pt.X, Ci, Cj);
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

  static double computeRawRmsPx(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam,
      const std::vector<Eigen::Matrix3d>& R_cw,
      const std::vector<Eigen::Vector3d>& t_cw,
      const std::vector<BaPoint>& points) {
    double se = 0.0;
    int cnt = 0;
    for (const auto& pt : points) {
      if (!pt.valid) continue;
      for (const auto& ob : pt.obs) {
        const Eigen::Vector3d xc = R_cw[ob.kf] * pt.X + t_cw[ob.kf];
        if (xc.z() <= 1e-4) continue;
        const double du = cam.fx * (xc.x() / xc.z() - double(kfs[ob.kf]->un[ob.kp * 2]));
        const double dv = cam.fy * (xc.y() / xc.z() - double(kfs[ob.kf]->un[ob.kp * 2 + 1]));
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

  /// Core 6-DoF Sparse Schur-Complement LM Bundle Adjustment pass.
  static void runSchurLmPass(
      const std::vector<const Keyframe*>& kfs,
      const Camera& cam,
      const std::vector<Eigen::Matrix3d>& R_cw_vio,
      const std::vector<Eigen::Vector3d>& t_cw_vio,
      const std::vector<uint8_t>& is_fixed,
      std::vector<Eigen::Matrix3d>& R_cw,
      std::vector<Eigen::Vector3d>& t_cw,
      std::vector<BaPoint>& points,
      int max_iters,
      double huber_px,
      const Options& opt) {
    const int M = (int)kfs.size();
    std::vector<int> pose_slot((size_t)M, -1);
    int n_var = 0;
    for (int i = 0; i < M; ++i) {
      if (!is_fixed[i]) pose_slot[i] = n_var++;
    }
    if (n_var == 0) return;
    const int N_cam = 6 * n_var;

    // Collect active point indices & precompute per-observation RaCo whitening.
    std::vector<int> pt_map;
    pt_map.reserve(points.size());
    for (int j = 0; j < (int)points.size(); ++j) {
      if (points[j].valid && points[j].obs.size() >= 2) pt_map.push_back(j);
    }
    const int NP = (int)pt_map.size();
    if (NP == 0) return;

    struct Term {
      int pt_local;
      int kf;
      double un_x, un_y;
      double W00, W01, W11;
    };
    std::vector<Term> terms;
    terms.reserve((size_t)NP * 4);
    for (int lp = 0; lp < NP; ++lp) {
      const auto& pt = points[pt_map[lp]];
      for (const auto& ob : pt.obs) {
        const Keyframe& kf = *kfs[ob.kf];
        double W00 = 1.0, W01 = 0.0, W11 = 1.0;
        if (opt.use_aniso_cov && ob.kp * 3 + 2 < (int)kf.cov.size()) {
          computeRacoWhitening(kf.cov[ob.kp * 3], kf.cov[ob.kp * 3 + 1], kf.cov[ob.kp * 3 + 2],
                               W00, W01, W11);
        }
        terms.push_back({lp, ob.kf, double(kf.un[ob.kp * 2]), double(kf.un[ob.kp * 2 + 1]),
                         W00, W01, W11});
      }
    }

    // Precompute consecutive relative SE(3) VIO odometry edges (i -> i+1).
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
      const Eigen::Matrix3d R_ji = R_cw_vio[i + 1] * R_cw_vio[i].transpose();
      const Eigen::Vector3d t_ji = t_cw_vio[i + 1] - R_ji * t_cw_vio[i];
      const double step_m = t_ji.norm();
      const double rot_rad = logSO3(R_ji).norm();
      const double sig_t = std::clamp(opt.odom_pos_base_m + opt.odom_pos_rel * step_m,
                                      opt.odom_pos_base_m, 0.025);
      const double sig_r = std::clamp(opt.odom_rot_base_rad + opt.odom_rot_rel * rot_rad,
                                      opt.odom_rot_base_rad, 0.015);
      odom_edges.push_back({i, i + 1, R_ji, t_ji, 1.0 / sig_r, 1.0 / sig_t});
    }

    // Precompute IMU gravity vectors in each camera frame.
    // Continuous 400 Hz MEMS gyro rotation & gravity priors use exact quadratic L2 (never Huber)
    // so outlier visual matches cannot break a single odometry seam open past a Huber knee.
    std::vector<Eigen::Vector3d> grav_meas((size_t)M);
    for (int i = 0; i < M; ++i) grav_meas[i] = R_cw_vio[i] * Eigen::Vector3d(0.0, 0.0, 1.0);
    const double inv_sig_g = (opt.grav_sigma_rad > 1e-6) ? (1.0 / opt.grav_sigma_rad) : 0.0;
    constexpr double kPriorTransHuber = 4.0;

    std::vector<Eigen::Vector3d> cur_X((size_t)NP);
    for (int lp = 0; lp < NP; ++lp) cur_X[lp] = points[pt_map[lp]].X;
    std::vector<Eigen::Matrix3d> cur_R = R_cw;
    std::vector<Eigen::Vector3d> cur_t = t_cw;

    auto evalCostOnly = [&](const std::vector<Eigen::Matrix3d>& Rv,
                            const std::vector<Eigen::Vector3d>& tv,
                            const std::vector<Eigen::Vector3d>& Xv) -> double {
      double cost = 0.0;
      for (const auto& t : terms) {
        const Eigen::Vector3d xc = Rv[t.kf] * Xv[t.pt_local] + tv[t.kf];
        if (xc.z() <= 1e-3) {
          cost += huberCost(50.0, huber_px);
          continue;
        }
        const double du = cam.fx * (xc.x() / xc.z() - t.un_x);
        const double dv = cam.fy * (xc.y() / xc.z() - t.un_y);
        const double r0 = t.W00 * du + t.W01 * dv;
        const double r1 = t.W11 * dv;
        cost += huberCost(std::hypot(r0, r1), huber_px);
      }
      for (const auto& oe : odom_edges) {
        const Eigen::Matrix3d R_ji = Rv[oe.j] * Rv[oe.i].transpose();
        const Eigen::Vector3d t_ji = tv[oe.j] - R_ji * tv[oe.i];
        const Eigen::Vector3d er = logSO3(R_ji * oe.R_ji_meas.transpose()) * oe.inv_sig_r;
        const Eigen::Vector3d et = (t_ji - oe.t_ji_meas) * oe.inv_sig_t;
        cost += 0.5 * er.squaredNorm();
        cost += huberCost(et.norm(), kPriorTransHuber);
      }
      if (inv_sig_g > 0.0) {
        for (int i = 0; i < M; ++i) {
          if (pose_slot[i] < 0) continue;
          const Eigen::Vector3d eg = (Rv[i] * Eigen::Vector3d(0.0, 0.0, 1.0) - grav_meas[i]) * inv_sig_g;
          cost += 0.5 * eg.squaredNorm();
        }
      }
      return cost;
    };

    double cur_cost = evalCostOnly(cur_R, cur_t, cur_X);
    double lambda = 1e-3;

    Eigen::MatrixXd Hcc(N_cam, N_cam);
    Eigen::VectorXd gc(N_cam);
    std::vector<Eigen::Matrix3d> Hpp((size_t)NP);
    std::vector<Eigen::Vector3d> gp((size_t)NP);
    struct Coupling {
      int slot;
      Eigen::Matrix<double, 6, 3> Hcp;
    };
    std::vector<std::vector<Coupling>> Hcp_by_pt((size_t)NP);

    for (int iter = 0; iter < max_iters; ++iter) {
      Hcc.setZero();
      gc.setZero();
      for (int lp = 0; lp < NP; ++lp) {
        Hpp[lp].setZero();
        gp[lp].setZero();
        Hcp_by_pt[lp].clear();
      }

      // 1. Visual reprojection terms (RaCo anisotropic covariance + Huber).
      for (const auto& t : terms) {
        const Eigen::Vector3d xc = cur_R[t.kf] * cur_X[t.pt_local] + cur_t[t.kf];
        if (xc.z() <= 1e-3) continue;
        const double iz = 1.0 / xc.z();
        const double x_n = xc.x() * iz;
        const double y_n = xc.y() * iz;
        const double du = cam.fx * (x_n - t.un_x);
        const double dv = cam.fy * (y_n - t.un_y);
        const double r0 = t.W00 * du + t.W01 * dv;
        const double r1 = t.W11 * dv;
        const double en = std::hypot(r0, r1);
        const double wh = huberWeight(en, huber_px);
        const Eigen::Vector2d r_w(r0, r1);

        // d(du, dv) / d(xc)
        Eigen::Matrix<double, 2, 3> J_proj;
        J_proj(0, 0) = cam.fx * iz;
        J_proj(0, 1) = 0.0;
        J_proj(0, 2) = -cam.fx * x_n * iz;
        J_proj(1, 0) = 0.0;
        J_proj(1, 1) = cam.fy * iz;
        J_proj(1, 2) = -cam.fy * y_n * iz;

        Eigen::Matrix2d W;
        W << t.W00, t.W01,
             0.0,   t.W11;
        const Eigen::Matrix<double, 2, 3> J_xc = W * J_proj;
        const Eigen::Matrix<double, 2, 3> Jp = J_xc * cur_R[t.kf];

        Hpp[t.pt_local].noalias() += wh * (Jp.transpose() * Jp);
        gp[t.pt_local].noalias() += wh * (Jp.transpose() * r_w);

        const int slot = pose_slot[t.kf];
        if (slot >= 0) {
          // Left perturbation: d(xc) / d(omega, tau) = [ -[xc]_x, I_3 ]
          Eigen::Matrix<double, 2, 6> Jc;
          Jc.leftCols<3>() = -J_xc * skew(xc);
          Jc.rightCols<3>() = J_xc;

          const int c0 = 6 * slot;
          Hcc.block<6, 6>(c0, c0).noalias() += wh * (Jc.transpose() * Jc);
          gc.segment<6>(c0).noalias() += wh * (Jc.transpose() * r_w);
          Hcp_by_pt[t.pt_local].push_back({slot, wh * (Jc.transpose() * Jp)});
        }
      }

      // 2. Relative SE(3) VIO odometry edge priors.
      for (const auto& oe : odom_edges) {
        const Eigen::Matrix3d R_ji = cur_R[oe.j] * cur_R[oe.i].transpose();
        const Eigen::Vector3d t_ji = cur_t[oe.j] - R_ji * cur_t[oe.i];
        const Eigen::Vector3d er = logSO3(R_ji * oe.R_ji_meas.transpose()) * oe.inv_sig_r;
        const Eigen::Vector3d et = (t_ji - oe.t_ji_meas) * oe.inv_sig_t;
        const double wr = 1.0;
        const double wt = huberWeight(et.norm(), kPriorTransHuber);

        const int si = pose_slot[oe.i];
        const int sj = pose_slot[oe.j];

        // Rotation edge: d(er)/d(omega_j) = inv_sig_r * I, d(er)/d(omega_i) = -inv_sig_r * R_ji
        const Eigen::Matrix3d Jr_j = oe.inv_sig_r * Eigen::Matrix3d::Identity();
        const Eigen::Matrix3d Jr_i = -oe.inv_sig_r * R_ji;
        if (sj >= 0) {
          const int cj = 6 * sj;
          Hcc.block<3, 3>(cj, cj).noalias() += wr * (Jr_j.transpose() * Jr_j);
          gc.segment<3>(cj).noalias() += wr * (Jr_j.transpose() * er);
        }
        if (si >= 0) {
          const int ci = 6 * si;
          Hcc.block<3, 3>(ci, ci).noalias() += wr * (Jr_i.transpose() * Jr_i);
          gc.segment<3>(ci).noalias() += wr * (Jr_i.transpose() * er);
        }
        if (si >= 0 && sj >= 0) {
          const int ci = 6 * si, cj = 6 * sj;
          const Eigen::Matrix3d H_ij = wr * (Jr_i.transpose() * Jr_j);
          Hcc.block<3, 3>(ci, cj).noalias() += H_ij;
          Hcc.block<3, 3>(cj, ci).noalias() += H_ij.transpose();
        }

        // Translation edge: d(et)/d(omega_j, tau_j) = inv_sig_t * [-[t_ji]_x, I],
        //                   d(et)/d(omega_i, tau_i) = inv_sig_t * [0, -R_ji]
        Eigen::Matrix<double, 3, 6> Jt_j;
        Jt_j.leftCols<3>() = -oe.inv_sig_t * skew(t_ji);
        Jt_j.rightCols<3>() = oe.inv_sig_t * Eigen::Matrix3d::Identity();
        Eigen::Matrix<double, 3, 6> Jt_i;
        Jt_i.leftCols<3>().setZero();
        Jt_i.rightCols<3>() = -oe.inv_sig_t * R_ji;

        if (sj >= 0) {
          const int cj = 6 * sj;
          Hcc.block<6, 6>(cj, cj).noalias() += wt * (Jt_j.transpose() * Jt_j);
          gc.segment<6>(cj).noalias() += wt * (Jt_j.transpose() * et);
        }
        if (si >= 0) {
          const int ci = 6 * si;
          Hcc.block<6, 6>(ci, ci).noalias() += wt * (Jt_i.transpose() * Jt_i);
          gc.segment<6>(ci).noalias() += wt * (Jt_i.transpose() * et);
        }
        if (si >= 0 && sj >= 0) {
          const int ci = 6 * si, cj = 6 * sj;
          const Eigen::Matrix<double, 6, 6> H_ij = wt * (Jt_i.transpose() * Jt_j);
          Hcc.block<6, 6>(ci, cj).noalias() += H_ij;
          Hcc.block<6, 6>(cj, ci).noalias() += H_ij.transpose();
        }
      }

      // 3. Per-keyframe IMU gravity priors.
      if (inv_sig_g > 0.0) {
        for (int i = 0; i < M; ++i) {
          const int si = pose_slot[i];
          if (si < 0) continue;
          const Eigen::Vector3d g_cur = cur_R[i] * Eigen::Vector3d(0.0, 0.0, 1.0);
          const Eigen::Vector3d eg = (g_cur - grav_meas[i]) * inv_sig_g;
          const double wg = 1.0;
          const Eigen::Matrix3d Jg = -inv_sig_g * skew(g_cur);
          const int ci = 6 * si;
          Hcc.block<3, 3>(ci, ci).noalias() += wg * (Jg.transpose() * Jg);
          gc.segment<3>(ci).noalias() += wg * (Jg.transpose() * eg);
        }
      }

      // 4. LM damping trials with exact 3x3 point Schur complement.
      bool accepted = false;
      std::vector<Eigen::Matrix3d> Pinv((size_t)NP);
      Eigen::MatrixXd S(N_cam, N_cam);
      Eigen::VectorXd rhs(N_cam);

      for (int trial = 0; trial < 6 && !accepted; ++trial) {
        S = Hcc;
        rhs = -gc;
        for (int k = 0; k < N_cam; ++k) {
          S(k, k) += lambda * std::max(S(k, k), 1.0);
        }

        bool pt_ok = true;
        for (int lp = 0; lp < NP; ++lp) {
          Eigen::Matrix3d P = Hpp[lp];
          for (int a = 0; a < 3; ++a) P(a, a) += lambda * std::max(P(a, a), 1.0);
          const double det = P.determinant();
          if (!std::isfinite(det) || std::fabs(det) < 1e-18) {
            Pinv[lp].setZero();
            continue;
          }
          Pinv[lp] = P.inverse();
          const Eigen::Vector3d Pinv_gp = Pinv[lp] * gp[lp];
          const auto& cs = Hcp_by_pt[lp];
          for (size_t a = 0; a < cs.size(); ++a) {
            const int ca = 6 * cs[a].slot;
            const Eigen::Matrix<double, 6, 3> E_Pinv = cs[a].Hcp * Pinv[lp];
            rhs.segment<6>(ca).noalias() += cs[a].Hcp * Pinv_gp;
            for (size_t b = a; b < cs.size(); ++b) {
              const int cb = 6 * cs[b].slot;
              const Eigen::Matrix<double, 6, 6> blk = E_Pinv * cs[b].Hcp.transpose();
              S.block<6, 6>(ca, cb).noalias() -= blk;
              if (b != a) S.block<6, 6>(cb, ca).noalias() -= blk.transpose();
            }
          }
        }
        if (!pt_ok) {
          lambda *= 5.0;
          continue;
        }

        Eigen::LLT<Eigen::MatrixXd> llt(S);
        Eigen::VectorXd dc;
        if (llt.info() == Eigen::Success) {
          dc = llt.solve(rhs);
        } else {
          Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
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

        // Back-substitute point updates & apply left SE(3) pose steps.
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
        for (int lp = 0; lp < NP; ++lp) {
          Eigen::Vector3d b = -gp[lp];
          for (const auto& c : Hcp_by_pt[lp]) {
            b.noalias() -= c.Hcp.transpose() * dc.segment<6>(6 * c.slot);
          }
          cand_X[lp] += Pinv[lp] * b;
        }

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
    for (int lp = 0; lp < NP; ++lp) points[pt_map[lp]].X = cur_X[lp];
  }

  static LiveDriftKnot interpLiveDrift(const std::vector<LiveDriftKnot>& log, double ts) {
    LiveDriftKnot out;
    out.ts = ts;
    if (log.empty() || ts <= log.front().ts) return out;
    if (ts >= log.back().ts) {
      out.yaw = log.back().yaw;
      out.t = log.back().t;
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
      return out;
    }
    const double u = std::clamp((ts - a.ts) / span, 0.0, 1.0);
    out.yaw = wrapAngle(a.yaw + u * wrapAngle(b.yaw - a.yaw));
    out.t = a.t + u * (b.t - a.t);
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
      const Eigen::Matrix3d R_live = rotZ(live.yaw);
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
