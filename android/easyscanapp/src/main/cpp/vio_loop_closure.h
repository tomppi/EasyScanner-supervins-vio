#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifndef VIO_LOOP_HOST_TEST
#include <android/log.h>
#include "cpu_topology.h"
#include "offline_global_raco_ba.h"
#include <PoseLib/robust.h>
#include <PoseLib/robust/bundle.h>
#include <PoseLib/robust/ransac_impl.h>
#include <PoseLib/robust/sampling.h>
#include <PoseLib/robust/utils.h>
#include <PoseLib/solvers/up1p2pl.h>
#include <PoseLib/solvers/up2p.h>
#define VLLOG(...) __android_log_print(ANDROID_LOG_INFO, "VioLoopClosure", __VA_ARGS__)
#define VLLOGW(...) __android_log_print(ANDROID_LOG_WARN, "VioLoopClosure", __VA_ARGS__)
#else
#include <cstdio>
#ifdef VIO_LOOP_HOST_CLOSER
#include "offline_global_raco_ba.h"
#include <PoseLib/robust.h>
#ifdef VIO_LOOP_HOST_POSELIB
#include <PoseLib/robust/bundle.h>
#include <PoseLib/robust/ransac_impl.h>
#include <PoseLib/robust/sampling.h>
#include <PoseLib/robust/utils.h>
#include <PoseLib/solvers/up1p2pl.h>
#include <PoseLib/solvers/up2p.h>
#endif
#endif
#define VLLOG(...) do { std::printf("[VioLoop] "); std::printf(__VA_ARGS__); std::printf("\n"); } while (0)
#define VLLOGW(...) do { std::printf("[VioLoop WARN] "); std::printf(__VA_ARGS__); std::printf("\n"); } while (0)
#endif
#include <random>

namespace supervins {

constexpr int LOOP_DESC_DIM = 64;
constexpr int LOOP_MAX_KF_KP = 200;
// Dynamic RAM budget bounds for full-res UW (960x720) + Wide (1920x1440) luma storage.
// Note: Keyframe count, 15x15/21x21 ZNCC patches, and 60 Hz drift logs have NO upper cap so
// 20+ minute scans retain 100% of captured keyframes without truncation.
constexpr size_t LOOP_MIN_LUMA_RAM_BUDGET_BYTES = 256ull * 1024ull * 1024ull;
constexpr size_t LOOP_MAX_LUMA_RAM_BUDGET_BYTES = 5632ull * 1024ull * 1024ull;
constexpr size_t LOOP_DEFAULT_LUMA_RAM_BUDGET_BYTES = 1024ull * 1024ull * 1024ull;
constexpr size_t LOOP_PENDING_SKIP_SEARCH_DEPTH = 12;

/// 4-DoF gravity-preserving world alignment transform:
///   R_corr = Rz(yaw) * R_raw
///   p_corr = Rz(yaw) * p_raw + t
struct Drift4DoF {
  double yaw = 0.0;
  Eigen::Vector3d t = Eigen::Vector3d::Zero();

  static Eigen::Matrix3d rotZ(double a) {
    const double c = std::cos(a);
    const double s = std::sin(a);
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

  /// Exact gimbal-free Z-axis yaw rotation `dyaw` minimizing ||Rz(dyaw) * R_source - R_target||_F.
  /// Singularity-free across all of SO(3), including portrait and straight-down 2D tabletop poses.
  static double relativeYawZ(const Eigen::Matrix3d &R_target, const Eigen::Matrix3d &R_source) {
    const Eigen::Matrix3d M = R_target * R_source.transpose();
    return std::atan2(M(1, 0) - M(0, 1), M(0, 0) + M(1, 1));
  }

  Eigen::Matrix3d R() const { return rotZ(yaw); }

  /// Compose: apply `this` AFTER `other` -> this * other.
  Drift4DoF compose(const Drift4DoF &other) const {
    Drift4DoF out;
    out.yaw = wrapAngle(yaw + other.yaw);
    out.t = rotZ(yaw) * other.t + t;
    return out;
  }

  Drift4DoF inverse() const {
    Drift4DoF out;
    out.yaw = wrapAngle(-yaw);
    out.t = -(rotZ(out.yaw) * t);
    return out;
  }
};

/// Full 6-DoF SE(3) world alignment transform:
///   R_aligned = R_corr * R_raw
///   p_aligned = R_corr * p_raw + t
struct Drift6DoF {
  Eigen::Matrix3d R_corr = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
  double yaw = 0.0; // Z-axis yaw projection for logging/diagnostics

  static Eigen::Matrix3d skew3(const Eigen::Vector3d &v) {
    Eigen::Matrix3d S;
    S << 0.0, -v.z(), v.y(),
         v.z(), 0.0, -v.x(),
        -v.y(), v.x(), 0.0;
    return S;
  }

  static Eigen::Matrix3d expSO3(const Eigen::Vector3d &w) {
    const double th2 = w.squaredNorm();
    const Eigen::Matrix3d K = skew3(w);
    if (th2 < 1e-10) {
      const double a = 1.0 - th2 / 6.0;
      const double b = 0.5 - th2 / 24.0;
      return Eigen::Matrix3d::Identity() + a * K + b * (K * K);
    }
    const double th = std::sqrt(th2);
    const double a = std::sin(th) / th;
    const double b = (1.0 - std::cos(th)) / th2;
    return Eigen::Matrix3d::Identity() + a * K + b * (K * K);
  }

  static Eigen::Vector3d logSO3(const Eigen::Matrix3d &R) {
    const double cos_th = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
    const double th = std::acos(cos_th);
    if (th < 1e-7) {
      return 0.5 * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    }
    const double s = std::sin(th);
    if (std::fabs(s) < 1e-6) {
      Eigen::AngleAxisd aa(R);
      return aa.axis() * aa.angle();
    }
    const double scale = th / (2.0 * s);
    return scale * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  }

  /// Exact inverse left Jacobian J_l^{-1}(w) of SO(3):
  ///   Log(Exp(phi) * Exp(w)) = w + J_l^{-1}(w) * phi + O(||phi||^2)
  static Eigen::Matrix3d invLeftJacobianSO3(const Eigen::Vector3d &w) {
    const double th2 = w.squaredNorm();
    const Eigen::Matrix3d K = skew3(w);
    if (th2 < 1e-8) {
      return Eigen::Matrix3d::Identity() - 0.5 * K + (1.0 / 12.0) * (K * K);
    }
    const double th = std::sqrt(th2);
    const double half_th = 0.5 * th;
    const double sin_half = std::sin(half_th);
    if (std::fabs(sin_half) < 1e-7) {
      return Eigen::Matrix3d::Identity() - 0.5 * K + (1.0 / 12.0) * (K * K);
    }
    const double cot_half = std::cos(half_th) / sin_half;
    const double c = (1.0 - half_th * cot_half) / th2;
    return Eigen::Matrix3d::Identity() - 0.5 * K + c * (K * K);
  }

  static Eigen::Matrix3d projectSO3(const Eigen::Matrix3d &M) {
    if (!M.allFinite()) return Eigen::Matrix3d::Identity();
    Eigen::Quaterniond q(M);
    const double n = q.norm();
    if (!std::isfinite(n) || n < 1e-9) return Eigen::Matrix3d::Identity();
    q.coeffs() /= n;
    return q.toRotationMatrix();
  }

  static double extractYawZ(const Eigen::Matrix3d &R) {
    return std::atan2(R(1, 0) - R(0, 1), R(0, 0) + R(1, 1));
  }

  /// Exact shortest-arc SO(3) geodesic SLERP / exponential interpolation from Ra to Rb at u in [0, 1].
  static Eigen::Matrix3d slerpSO3(const Eigen::Matrix3d &Ra, const Eigen::Matrix3d &Rb, double u) {
    const double alpha = std::clamp(u, 0.0, 1.0);
    if (alpha <= 0.0) return Ra;
    if (alpha >= 1.0) return Rb;
    const Eigen::Vector3d dw = logSO3(Rb * Ra.transpose());
    return projectSO3(expSO3(alpha * dw) * Ra);
  }

  static Drift6DoF interpolate(const Drift6DoF &a, const Drift6DoF &b, double u) {
    const double alpha = std::clamp(u, 0.0, 1.0);
    Drift6DoF out;
    out.R_corr = slerpSO3(a.R_corr, b.R_corr, alpha);
    out.t = a.t + alpha * (b.t - a.t);
    out.yaw = extractYawZ(out.R_corr);
    return out;
  }

  Eigen::Matrix3d R() const { return R_corr; }

  /// Compose: apply `this` AFTER `other` -> this * other.
  Drift6DoF compose(const Drift6DoF &other) const {
    Drift6DoF out;
    out.R_corr = projectSO3(R_corr * other.R_corr);
    out.t = R_corr * other.t + t;
    out.yaw = extractYawZ(out.R_corr);
    return out;
  }

  Drift6DoF inverse() const {
    Drift6DoF out;
    out.R_corr = R_corr.transpose();
    out.t = -(out.R_corr * t);
    out.yaw = extractYawZ(out.R_corr);
    return out;
  }

  Drift4DoF to4DoF() const {
    Drift4DoF out;
    out.yaw = extractYawZ(R_corr);
    out.t = t;
    return out;
  }

  static Drift6DoF from4DoF(const Drift4DoF &d) {
    Drift6DoF out;
    out.yaw = Drift4DoF::wrapAngle(d.yaw);
    out.R_corr = Drift4DoF::rotZ(out.yaw);
    out.t = d.t;
    return out;
  }

  double tiltAngleRad() const {
    const Eigen::Vector3d gz = R_corr.col(2);
    return std::atan2(std::hypot(gz.x(), gz.y()), gz.z());
  }

  double rotAngleRad() const {
    return logSO3(R_corr).norm();
  }

  bool isNonTrivial(double pos_eps = 1e-9, double rot_eps = 1e-9) const {
    return t.squaredNorm() > (pos_eps * pos_eps) ||
           rotAngleRad() > rot_eps;
  }
};

struct PoseGraphNode4DoF {
  double ts = 0.0;
  // Raw VIO IMU-in-world pose at snapshot time
  Eigen::Vector3d p_vio = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_vio = Eigen::Matrix3d::Identity();
  // Live drift transform that was already applied when frames around `ts` were recorded
  Drift4DoF live_drift_at_capture;
  // Optimized 4-DoF world IMU pose:
  //   R_opt = Rz(delta_yaw) * R_vio  (roll & pitch stay locked to IMU gravity; gimbal-lock-free!)
  //   p_opt = optimized IMU world position
  Eigen::Vector3d p_opt = Eigen::Vector3d::Zero();
  double delta_yaw = 0.0;
  // True when captured while 2-World Splat Lock was actively locked in Ceres: pins this node to
  // (anchor_p_target, anchor_yaw_target) (default (p_vio, 0)) in PoseGraph4DoF so unlocked backside
  // dropout segments close cleanly onto zero-drift virtual-world anchors without shifting locked frames.
  bool is_fixed_anchor = false;
  bool has_anchor_target = false;
  Eigen::Vector3d anchor_p_target = Eigen::Vector3d::Zero();
  double anchor_yaw_target = 0.0;

  /// Optimized world IMU rotation matrix.
  Eigen::Matrix3d R_opt() const {
    return Drift4DoF::rotZ(delta_yaw) * R_vio;
  }

  /// Drift transform mapping raw VIO pose -> optimized world pose at this keyframe.
  Drift4DoF finalDrift() const {
    Drift4DoF d;
    d.yaw = Drift4DoF::wrapAngle(delta_yaw);
    d.t = p_opt - Drift4DoF::rotZ(d.yaw) * p_vio;
    return d;
  }

  /// Residual transform mapping recorded pose (live_drift_at_capture * raw) -> final optimized pose.
  Drift4DoF residualFromRecorded() const {
    return finalDrift().compose(live_drift_at_capture.inverse());
  }
};

struct LoopEdge4DoF {
  int from_idx = 0;   // older keyframe i
  int to_idx = 0;     // newer keyframe j
  // Relative measurement expressed in node i's un-drifted world frame:
  //   dp_local = p_IinW_j_pnp - p_IinW_i_vio   (matches Rz(-delta_i) * (p_opt[j] - p_opt[i]))
  //   dyaw     = relativeYawZ(R_WI_j_pnp, R_WI_j_vio)  (matches wrap(delta_j - delta_i))
  Eigen::Vector3d dp_local = Eigen::Vector3d::Zero();
  double dyaw = 0.0;
  double weight = 1.0;
  int inliers = 0;
};

/// Fast sparse 4-DoF (x, y, z, delta_yaw) Gauss-Newton pose graph solver (VINS-Fusion style).
/// Parameterized by incremental gravity-axis yaw drift `delta_yaw` so roll & pitch stay locked
/// to IMU gravity with zero Euler gimbal lock in landscape, portrait, or straight-down 2D scans.
/// Node 0 is anchored so world origin never drifts; solves 300+ keyframes in < 1.5 ms on ARM64.
class PoseGraph4DoF {
private:
  static bool solveWeighted(
      std::vector<PoseGraphNode4DoF> &nodes,
      const std::vector<LoopEdge4DoF> &loop_edges,
      double sig_pos,
      double sig_yaw,
      double huber_m,
      int max_iters,
      const std::vector<double> *edge_scales) {
    const int n = static_cast<int>(nodes.size());
    if (n < 2) return false;

    int fixed_anchor_count = 0;
    for (int i = 0; i < n; ++i) {
      if (nodes[i].is_fixed_anchor) ++fixed_anchor_count;
    }
    if (loop_edges.empty() && fixed_anchor_count == 0) return false;

    const int dim = 4 * n;
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve((size_t)(n + loop_edges.size()) * 64 + 16);

    const double anchor_w = 1e8;

    auto addEdge = [&](int i, int j,
                       const Eigen::Vector3d &dp_meas, double dyaw_meas,
                       double w_pos, double w_yaw, double huber_delta,
                       std::vector<Eigen::Triplet<double>> &H_trips,
                       Eigen::VectorXd &g_vec) {
      const double yi = nodes[i].delta_yaw;
      const double yj = nodes[j].delta_yaw;
      const double ci = std::cos(yi);
      const double si = std::sin(yi);
      const Eigen::Vector3d dp_w = nodes[j].p_opt - nodes[i].p_opt;

      // Predicted measurement in node i's un-drifted world frame: Rz(-delta_i) * (p_j - p_i)
      Eigen::Vector3d dp_pred;
      dp_pred.x() =  ci * dp_w.x() + si * dp_w.y();
      dp_pred.y() = -si * dp_w.x() + ci * dp_w.y();
      dp_pred.z() = dp_w.z();

      Eigen::Vector4d r;
      r.head<3>() = dp_pred - dp_meas;
      r(3) = Drift4DoF::wrapAngle(yj - yi - dyaw_meas);

      // Huber robust weight (only applied when huber_delta > 0, i.e., loop edges).
      double rob = 1.0;
      if (huber_delta > 0.0) {
        const double err_norm = std::sqrt(r.head<3>().squaredNorm() + (0.5 * r(3)) * (0.5 * r(3)));
        if (err_norm > huber_delta) {
          rob = huber_delta / err_norm;
        }
      }

      Eigen::Vector4d w_diag(w_pos * rob, w_pos * rob, w_pos * rob, w_yaw * rob);

      // Jacobians J_i (4x4) wrt [px_i, py_i, pz_i, delta_i], J_j (4x4) wrt [px_j, py_j, pz_j, delta_j]
      Eigen::Matrix4d Ji = Eigen::Matrix4d::Zero();
      Eigen::Matrix4d Jj = Eigen::Matrix4d::Zero();

      // d(dp_pred)/d(p_i) = -Rz(-yi), d(dp_pred)/d(p_j) = +Rz(-yi)
      Ji(0, 0) = -ci; Ji(0, 1) = -si;
      Ji(1, 0) =  si; Ji(1, 1) = -ci;
      Ji(2, 2) = -1.0;

      Jj(0, 0) =  ci; Jj(0, 1) =  si;
      Jj(1, 0) = -si; Jj(1, 1) =  ci;
      Jj(2, 2) =  1.0;

      // d(dp_pred)/d(delta_i)
      Ji(0, 3) = -si * dp_w.x() + ci * dp_w.y();
      Ji(1, 3) = -ci * dp_w.x() - si * dp_w.y();
      Ji(2, 3) = 0.0;

      // d(r_yaw)/d(delta_i) = -1, d(r_yaw)/d(delta_j) = +1
      Ji(3, 3) = -1.0;
      Jj(3, 3) =  1.0;

      const Eigen::Matrix4d Wi = w_diag.asDiagonal();
      const Eigen::Matrix4d Hii = Ji.transpose() * Wi * Ji;
      const Eigen::Matrix4d Hjj = Jj.transpose() * Wi * Jj;
      const Eigen::Matrix4d Hij = Ji.transpose() * Wi * Jj;
      const Eigen::Vector4d gi = Ji.transpose() * Wi * r;
      const Eigen::Vector4d gj = Jj.transpose() * Wi * r;

      const int bi = 4 * i;
      const int bj = 4 * j;
      for (int a = 0; a < 4; ++a) {
        g_vec(bi + a) += gi(a);
        g_vec(bj + a) += gj(a);
        for (int b = 0; b < 4; ++b) {
          if (Hii(a, b) != 0.0) H_trips.emplace_back(bi + a, bi + b, Hii(a, b));
          if (Hjj(a, b) != 0.0) H_trips.emplace_back(bj + a, bj + b, Hjj(a, b));
          if (Hij(a, b) != 0.0) {
            H_trips.emplace_back(bi + a, bj + b, Hij(a, b));
            H_trips.emplace_back(bj + b, bi + a, Hij(a, b));
          }
        }
      }
    };

    // Precompute consecutive raw VIO odometry displacements & per-step uncertainty scaled to
    // actual keyframe travel (~4.5 mm per 5 cm step, NOT 15 mm!) so noisy 640x480 Ultrawide PnP
    // cannot kink clean local VIO while multi-meter global drift still closes smoothly.
    std::vector<Eigen::Vector3d> odom_dp(n - 1);
    std::vector<double> odom_w_pos(n - 1);
    std::vector<double> odom_w_yaw(n - 1);
    for (int i = 0; i < n - 1; ++i) {
      odom_dp[i] = nodes[i + 1].p_vio - nodes[i].p_vio;
      const double seg_m = odom_dp[i].norm();
      const double tr_seg = (nodes[i].R_vio.transpose() * nodes[i + 1].R_vio).trace();
      const double seg_rot = std::acos(std::clamp(0.5 * (tr_seg - 1.0), -1.0, 1.0));
      const double sig_p = std::clamp(0.0025 + 0.040 * seg_m, 0.0025, 0.012);
      const double sig_y = std::clamp(0.0030 + 0.025 * seg_rot, 0.0030, 0.010);
      odom_w_pos[i] = 1.0 / (sig_p * sig_p);
      odom_w_yaw[i] = 1.0 / (sig_y * sig_y);
    }

    const double inv_sp2 = 1.0 / (sig_pos * sig_pos);
    const double inv_sy2 = 1.0 / (sig_yaw * sig_yaw);

    for (int iter = 0; iter < max_iters; ++iter) {
      trips.clear();
      Eigen::VectorXd g_vec = Eigen::VectorXd::Zero(dim);

      if (fixed_anchor_count > 0) {
        // 2-World Anchor-Pinned Mode: pin every splat-locked keyframe to its virtual-world target
        // (p_vio, 0) initially, or (Rz(cw_yaw)*p_vio + cw_t, cw_yaw) after cross-world loop closure,
        // so unlocked pre-lock or backside dropout segments align directly to the splat frame.
        for (int i = 0; i < n; ++i) {
          if (!nodes[i].is_fixed_anchor) continue;
          const Eigen::Vector3d &p_tgt = nodes[i].has_anchor_target ? nodes[i].anchor_p_target : nodes[i].p_vio;
          const double yaw_tgt = nodes[i].has_anchor_target ? nodes[i].anchor_yaw_target : 0.0;
          const int b = 4 * i;
          for (int k = 0; k < 4; ++k) trips.emplace_back(b + k, b + k, anchor_w);
          g_vec(b + 0) += anchor_w * (nodes[i].p_opt.x() - p_tgt.x());
          g_vec(b + 1) += anchor_w * (nodes[i].p_opt.y() - p_tgt.y());
          g_vec(b + 2) += anchor_w * (nodes[i].p_opt.z() - p_tgt.z());
          g_vec(b + 3) += anchor_w * Drift4DoF::wrapAngle(nodes[i].delta_yaw - yaw_tgt);
        }
      } else {
        // Standard gauge anchor on node 0 (fixed to initial VIO origin, delta_yaw = 0).
        for (int k = 0; k < 4; ++k) {
          trips.emplace_back(k, k, anchor_w);
        }
        g_vec(0) += anchor_w * (nodes[0].p_opt.x() - nodes[0].p_vio.x());
        g_vec(1) += anchor_w * (nodes[0].p_opt.y() - nodes[0].p_vio.y());
        g_vec(2) += anchor_w * (nodes[0].p_opt.z() - nodes[0].p_vio.z());
        g_vec(3) += anchor_w * Drift4DoF::wrapAngle(nodes[0].delta_yaw);
      }

      // Tiny Levenberg-Marquardt damping for numerical conditioning.
      for (int k = 0; k < dim; ++k) trips.emplace_back(k, k, 1e-4);

      // Odometry chain edges (dyaw_meas = 0: local VIO drift rate between consecutive 5 cm KFs is zero mean)
      for (int i = 0; i < n - 1; ++i) {
        addEdge(i, i + 1, odom_dp[i], 0.0, odom_w_pos[i], odom_w_yaw[i], 0.0, trips, g_vec);
      }

      for (size_t ei = 0; ei < loop_edges.size(); ++ei) {
        const auto &e = loop_edges[ei];
        if (e.from_idx < 0 || e.from_idx >= n || e.to_idx < 0 || e.to_idx >= n) continue;
        const double sc = (edge_scales && ei < edge_scales->size()) ? (*edge_scales)[ei] : 1.0;
        if (sc <= 1e-6) continue;
        const double w_pos = (e.weight * sc) * inv_sp2;
        const double w_yaw = (e.weight * sc) * inv_sy2;
        addEdge(e.from_idx, e.to_idx, e.dp_local, e.dyaw, w_pos, w_yaw, huber_m, trips, g_vec);
      }

      Eigen::SparseMatrix<double> H(dim, dim);
      H.setFromTriplets(trips.begin(), trips.end());

      Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
      solver.compute(H);
      if (solver.info() != Eigen::Success) return false;
      Eigen::VectorXd dx = solver.solve(-g_vec);
      if (solver.info() != Eigen::Success || !dx.allFinite()) return false;

      double max_step = 0.0;
      for (int i = 0; i < n; ++i) {
        const int b = 4 * i;
        nodes[i].p_opt.x() += dx(b + 0);
        nodes[i].p_opt.y() += dx(b + 1);
        nodes[i].p_opt.z() += dx(b + 2);
        nodes[i].delta_yaw = Drift4DoF::wrapAngle(nodes[i].delta_yaw + dx(b + 3));
        max_step = std::max(max_step, dx.segment<4>(b).lpNorm<Eigen::Infinity>());
      }
      if (max_step < 1e-5) break;
    }
    return true;
  }

public:
  /// Adaptive Empirical-Bayes + Dynamic Covariance Scaling (DCS, Agarwal et al. ICRA 2013):
  /// - Fewer than 4 loop edges: conservative 4.0 mm base std so early loops never over-pull.
  /// - 4+ loop edges: solves at 2.5 mm base std, then runs 2 fast IRLS passes that estimate the
  ///   scan's own empirical loop noise sigma_hat = clamp(1.85 * median_residual, 2.0 mm, 4.8 mm)
  ///   and smoothly attenuate higher-residual edges via DCS s_k = min(1, 2*Phi/(Phi + (r/sig)^2))^2.
  ///   Clean scans auto-tighten to ~2.0-2.5 mm; noisier PnP scans auto-relax to ~4.0-4.8 mm.
  static bool solve(
      std::vector<PoseGraphNode4DoF> &nodes,
      const std::vector<LoopEdge4DoF> &loop_edges,
      int max_iters = 25,
      double *out_sigma_m = nullptr,
      double *out_min_dcs = nullptr) {
    if (loop_edges.size() < 4) {
      if (out_sigma_m) *out_sigma_m = 0.0040;
      if (out_min_dcs) *out_min_dcs = 1.0;
      return solveWeighted(nodes, loop_edges, 0.0040, 0.0045, 0.12, max_iters, nullptr);
    }

    double sig = 0.0025;
    double min_dcs = 1.0;
    if (!solveWeighted(nodes, loop_edges, sig, sig * 1.12, 0.12, max_iters, nullptr)) return false;

    std::vector<double> scales(loop_edges.size(), 1.0);
    std::vector<double> res(loop_edges.size(), 0.0);
    std::vector<double> sorted_res(loop_edges.size(), 0.0);
    constexpr double DCS_PHI = 4.0;
    for (int outer = 0; outer < 2; ++outer) {
      for (size_t i = 0; i < loop_edges.size(); ++i) {
        double pm = 0.0, yr = 0.0;
        edgeResidual(nodes, loop_edges[i], pm, yr);
        res[i] = pm;
      }
      sorted_res = res;
      std::nth_element(sorted_res.begin(), sorted_res.begin() + sorted_res.size() / 2, sorted_res.end());
      const double med = sorted_res[sorted_res.size() / 2];
      sig = std::clamp(1.85 * med, 0.0020, 0.0048);
      min_dcs = 1.0;
      for (size_t i = 0; i < loop_edges.size(); ++i) {
        const double u2 = (res[i] * res[i]) / (sig * sig);
        const double s = std::min(1.0, (2.0 * DCS_PHI) / (DCS_PHI + u2));
        scales[i] = std::max(0.05, s * s);
        min_dcs = std::min(min_dcs, scales[i]);
      }
      if (!solveWeighted(nodes, loop_edges, sig, sig * 1.12, 0.12, 15, &scales)) return false;
    }
    if (out_sigma_m) *out_sigma_m = sig;
    if (out_min_dcs) *out_min_dcs = min_dcs;
    return true;
  }

  /// Evaluate a loop edge's solved position (m) and yaw (rad) residual on [nodes].
  static void edgeResidual(
      const std::vector<PoseGraphNode4DoF> &nodes,
      const LoopEdge4DoF &e,
      double &pos_err_m,
      double &yaw_err_rad) {
    const int n = static_cast<int>(nodes.size());
    if (e.from_idx < 0 || e.from_idx >= n || e.to_idx < 0 || e.to_idx >= n) {
      pos_err_m = 1e9;
      yaw_err_rad = M_PI;
      return;
    }
    const double yi = nodes[e.from_idx].delta_yaw;
    const double yj = nodes[e.to_idx].delta_yaw;
    const double ci = std::cos(yi);
    const double si = std::sin(yi);
    const Eigen::Vector3d dp_w = nodes[e.to_idx].p_opt - nodes[e.from_idx].p_opt;
    Eigen::Vector3d dp_pred;
    dp_pred.x() =  ci * dp_w.x() + si * dp_w.y();
    dp_pred.y() = -si * dp_w.x() + ci * dp_w.y();
    dp_pred.z() = dp_w.z();
    pos_err_m = (dp_pred - e.dp_local).norm();
    yaw_err_rad = std::fabs(Drift4DoF::wrapAngle(yj - yi - e.dyaw));
  }

  /// Realistic calibrated-IMU yaw-drift ceiling (deg) for a loop closing after [path_len_m] metres
  /// and [dt_sec] seconds of elapsed time: accounts for near-object (25-40 cm) Ultrawide PnP
  /// lever-arm geometry while real outliers remain gated by 2-hit + 6-DoF trial pose-graph consensus.
  static double maxImpliedYawDeg(double path_len_m, double dt_sec = 0.0) {
    const double dist_cap = 1.75 + 0.55 * std::max(0.0, path_len_m);
    const double time_cap = 1.75 + 0.060 * std::max(0.0, dt_sec);
    return std::clamp(std::max(dist_cap, time_cap), 1.85, 4.8);
  }

  /// Realistic calibrated-IMU position-drift ceiling (m) for [path_len_m] metres and [dt_sec] s.
  static double maxImpliedPosErrM(double path_len_m, double dt_sec = 0.0) {
    const double dist_cap = 0.075 * std::max(0.0, path_len_m) + 0.045;
    const double time_cap = 0.0008 * std::max(0.0, dt_sec) + 0.045;
    return std::clamp(std::max(dist_cap, time_cap), 0.065, 0.35);
  }

  /// Implied world-frame 4-DoF drift at [cur_node] predicted by loop edge [edge] anchored on [old_node].
  static Drift4DoF impliedWorldDrift(
      const PoseGraphNode4DoF &old_node,
      const PoseGraphNode4DoF &cur_node,
      const LoopEdge4DoF &edge) {
    const Drift4DoF old_d = old_node.finalDrift();
    Drift4DoF out;
    out.yaw = Drift4DoF::wrapAngle(old_d.yaw + edge.dyaw);
    const Eigen::Vector3d p_target = old_node.p_opt + Drift4DoF::rotZ(old_d.yaw) * edge.dp_local;
    out.t = p_target - Drift4DoF::rotZ(out.yaw) * cur_node.p_vio;
    return out;
  }

  /// Temporal 2-hit confirmation check: evaluates whether two independently measured world drifts
  /// [a] and [b] agree on [p_vio]'s corrected 3D position and yaw (zero lever-arm bias).
  static bool driftsAgreeAt(
      const Drift4DoF &a,
      const Drift4DoF &b,
      const Eigen::Vector3d &p_vio,
      double max_pos_m,
      double max_yaw_deg,
      double &pos_diff_m,
      double &yaw_diff_deg) {
    const Eigen::Vector3d pa = Drift4DoF::rotZ(a.yaw) * p_vio + a.t;
    const Eigen::Vector3d pb = Drift4DoF::rotZ(b.yaw) * p_vio + b.t;
    pos_diff_m = (pa - pb).norm();
    yaw_diff_deg = std::fabs(Drift4DoF::wrapAngle(a.yaw - b.yaw)) * (180.0 / M_PI);
    return std::isfinite(pos_diff_m) && std::isfinite(yaw_diff_deg) &&
           pos_diff_m <= max_pos_m && yaw_diff_deg <= max_yaw_deg;
  }
};

struct PoseGraphNode6DoF {
  double ts = 0.0;
  // Raw VIO IMU-in-world pose at snapshot time
  Eigen::Vector3d p_vio = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_vio = Eigen::Matrix3d::Identity();
  // Live 6-DoF drift transform already applied when frames around `ts` were recorded
  Drift6DoF live_drift_at_capture;
  // Optimized 6-DoF world IMU pose (p_opt, R_opt_mat)
  Eigen::Vector3d p_opt = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_opt_mat = Eigen::Matrix3d::Identity();
  // True when pinned by Pre-Scan BA Lock or 2-World Splat Lock
  bool is_fixed_anchor = false;
  bool has_anchor_target = false;
  Eigen::Vector3d anchor_p_target = Eigen::Vector3d::Zero();
  Eigen::Matrix3d anchor_R_target = Eigen::Matrix3d::Identity();

  Eigen::Matrix3d R_opt() const { return R_opt_mat; }

  /// Full 6-DoF world-frame drift mapping raw VIO pose -> optimized world pose at this keyframe.
  Drift6DoF finalDrift6DoF() const {
    Drift6DoF d;
    d.R_corr = Drift6DoF::projectSO3(R_opt_mat * R_vio.transpose());
    d.t = p_opt - d.R_corr * p_vio;
    d.yaw = Drift6DoF::extractYawZ(d.R_corr);
    return d;
  }

  /// Pivot-compensated 4-DoF projection at `p_vio` (zero lever-arm bias at this keyframe).
  Drift4DoF finalDrift() const {
    Drift4DoF d;
    d.yaw = Drift4DoF::relativeYawZ(R_opt_mat, R_vio);
    d.t = p_opt - Drift4DoF::rotZ(d.yaw) * p_vio;
    return d;
  }

  /// Roll/pitch tilt angle (rad) between `R_opt * g_body` (`R_opt * R_vio^T * e_z`) and world `e_z`.
  double tiltDeltaRad() const {
    const Eigen::Vector3d g_w = R_opt_mat * (R_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0));
    return std::atan2(std::hypot(g_w.x(), g_w.y()), g_w.z());
  }

  double tiltDeltaDeg() const {
    return tiltDeltaRad() * (180.0 / M_PI);
  }

  PoseGraphNode4DoF to4DoF() const {
    PoseGraphNode4DoF out;
    out.ts = ts;
    out.p_vio = p_vio;
    out.R_vio = R_vio;
    out.live_drift_at_capture = live_drift_at_capture.to4DoF();
    out.p_opt = p_opt;
    out.delta_yaw = Drift4DoF::relativeYawZ(R_opt_mat, R_vio);
    out.is_fixed_anchor = is_fixed_anchor;
    out.has_anchor_target = has_anchor_target;
    out.anchor_p_target = anchor_p_target;
    out.anchor_yaw_target = Drift4DoF::relativeYawZ(anchor_R_target, R_vio);
    return out;
  }
};

struct LoopEdge6DoF {
  int from_idx = 0;   // older keyframe i
  int to_idx = 0;     // newer keyframe j
  // Full 6-DoF SE(3) relative measurement T_{ij} = T_i^{-1} * T_j in node i's IMU body frame:
  //   R_rel = R_WI_i_vio^T * R_WI_j_pnp
  //   t_rel = R_WI_i_vio^T * (p_IinW_j_pnp - p_IinW_i_vio)
  Eigen::Matrix3d R_rel = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_rel = Eigen::Vector3d::Zero();
  double weight = 1.0;
  int inliers = 0;
  // Regularized PSD 6x6 information matrix in node `from_idx`'s IMU body tangent frame
  // ordered as `[dt_rel (3, m), dphi_rel (3, rad)]` retained from loop LM (`J^T W J`).
  Eigen::Matrix<double, 6, 6> info6 = Eigen::Matrix<double, 6, 6>::Zero();
  bool has_info6 = false;

  static LoopEdge6DoF from4DoF(
      const LoopEdge4DoF &e4,
      const PoseGraphNode6DoF &ni,
      const PoseGraphNode6DoF &nj) {
    LoopEdge6DoF e6;
    e6.from_idx = e4.from_idx;
    e6.to_idx = e4.to_idx;
    e6.R_rel = Drift6DoF::projectSO3(ni.R_vio.transpose() * Drift4DoF::rotZ(e4.dyaw) * nj.R_vio);
    e6.t_rel = ni.R_vio.transpose() * e4.dp_local;
    e6.weight = e4.weight;
    e6.inliers = e4.inliers;
    return e6;
  }
};

/// Live 6-DoF SE(3) sparse Gauss-Newton / LM pose-graph solver (`Eigen::SimplicialLDLT`)
/// with soft 2-DoF IMU gravity priors and Cauchy IRLS + DCS outlier rejection.
///
/// State per node `i`: `[dp_i (3), dtheta_i (3)]` on manifold:
///   `p_i <- p_i + dp_i`
///   `R_i <- Exp(dtheta_i) * R_i`
/// Corrects real 0.3-1.5 deg accumulated roll/pitch drift alongside yaw & XYZ while rejecting
/// bogus tilt outliers (> 2.5 deg per-node tilt guard & spherical triangle-inequality check).
class PoseGraph6DoF {
public:
  static constexpr double MAX_GRAV_TILT_DEG = 2.5;
  static constexpr double MAX_GRAV_TILT_RAD = MAX_GRAV_TILT_DEG * (M_PI / 180.0);
  static constexpr double MAX_EDGE_GRAV_TILT_DEG = 2.0 * MAX_GRAV_TILT_DEG;  // 5.0 deg triangle bound
  static constexpr double MAX_EDGE_GRAV_TILT_RAD = MAX_EDGE_GRAV_TILT_DEG * (M_PI / 180.0);
  static constexpr double GRAV_PRIOR_SIGMA_DEG = 0.5;
  static constexpr double GRAV_PRIOR_SIGMA_RAD = GRAV_PRIOR_SIGMA_DEG * (M_PI / 180.0);
  static constexpr double LOOP_CAUCHY_POS_M = 0.02;                         // 20 mm
  static constexpr double LOOP_CAUCHY_ROT_RAD = 2.0 * (M_PI / 180.0);       // 2.0 deg
  static constexpr double LOOP_ROT_PER_POS = LOOP_CAUCHY_ROT_RAD / LOOP_CAUCHY_POS_M;

  /// Gravity-direction discrepancy (rad) implied by loop edge `e` between nodes `ni` and `nj`.
  static double edgeGravityMismatchRad(
      const PoseGraphNode6DoF &ni,
      const PoseGraphNode6DoF &nj,
      const LoopEdge6DoF &e) {
    const Eigen::Matrix3d &Ri_ref = (ni.is_fixed_anchor && ni.has_anchor_target) ? ni.anchor_R_target : ni.R_vio;
    const Eigen::Matrix3d &Rj_ref = (nj.is_fixed_anchor && nj.has_anchor_target) ? nj.anchor_R_target : nj.R_vio;
    const Eigen::Vector3d gi = Ri_ref.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
    const Eigen::Vector3d gj = Rj_ref.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
    const Eigen::Vector3d gj_in_i = e.R_rel * gj;
    const double c = std::clamp(gi.dot(gj_in_i), -1.0, 1.0);
    const double s = gi.cross(gj_in_i).norm();
    return std::atan2(s, c);
  }

private:
  static bool solveWeighted(
      std::vector<PoseGraphNode6DoF> &nodes,
      const std::vector<LoopEdge6DoF> &loop_edges,
      const std::vector<uint8_t> &edge_valid,
      double sig_pos,
      double sig_rot,
      int max_iters,
      const std::vector<double> *edge_scales) {
    const int n = static_cast<int>(nodes.size());
    if (n < 2) return false;

    int fixed_anchor_count = 0;
    for (int i = 0; i < n; ++i) {
      if (nodes[i].is_fixed_anchor) ++fixed_anchor_count;
    }
    int valid_loops = 0;
    for (size_t ei = 0; ei < loop_edges.size(); ++ei) {
      if (ei < edge_valid.size() && edge_valid[ei]) ++valid_loops;
    }
    if (valid_loops == 0 && fixed_anchor_count == 0) return false;

    const int dim = 6 * n;
    constexpr double anchor_w = 1e8;
    const double inv_dp2 = 1.0 / (LOOP_CAUCHY_POS_M * LOOP_CAUCHY_POS_M);
    const double inv_dr2 = 1.0 / (LOOP_CAUCHY_ROT_RAD * LOOP_CAUCHY_ROT_RAD);
    const double inv_sp2 = 1.0 / (sig_pos * sig_pos);
    const double inv_sr2 = 1.0 / (sig_rot * sig_rot);
    // Exact Cauchy scale matching `sig_pos / sig_rot == LOOP_CAUCHY_POS_M / LOOP_CAUCHY_ROT_RAD`:
    //   rho(r_p, r_th) = 0.5 * alpha_k * log(1 + ||r_p||^2/dp^2 + ||r_th||^2/dr^2)
    //   where alpha_k = (e.weight * sc) * (dp^2 / sig_pos^2)
    const double cauchy_alpha_unit = (LOOP_CAUCHY_POS_M * LOOP_CAUCHY_POS_M) * inv_sp2;

    // Precompute body-frame IMU gravity up-vectors & consecutive raw VIO 6-DoF odometry edges.
    std::vector<Eigen::Vector3d> g_body(n);
    for (int i = 0; i < n; ++i) {
      g_body[i] = nodes[i].R_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
    }

    const int n_free = (fixed_anchor_count > 0) ? (n - fixed_anchor_count) : (n - 1);
    const double sig_g_node = GRAV_PRIOR_SIGMA_RAD * std::sqrt(static_cast<double>(std::max(1, n_free)));
    const double w_grav = (n_free > 0) ? (1.0 / (sig_g_node * sig_g_node)) : 0.0;

    std::vector<Eigen::Matrix3d> odom_R(n - 1);
    std::vector<Eigen::Vector3d> odom_t(n - 1);
    std::vector<double> odom_w_pos(n - 1);
    std::vector<double> odom_w_rot(n - 1);
    for (int i = 0; i < n - 1; ++i) {
      odom_R[i] = Drift6DoF::projectSO3(nodes[i].R_vio.transpose() * nodes[i + 1].R_vio);
      odom_t[i] = nodes[i].R_vio.transpose() * (nodes[i + 1].p_vio - nodes[i].p_vio);
      const double seg_m = odom_t[i].norm();
      const double seg_rot = Drift6DoF::logSO3(odom_R[i]).norm();
      const double sp = std::clamp(0.0020 + 0.040 * seg_m, 0.0020, 0.012);
      const double sr = std::clamp(0.0025 + 0.025 * seg_rot, 0.0025, 0.010);
      odom_w_pos[i] = 1.0 / (sp * sp);
      odom_w_rot[i] = 1.0 / (sr * sr);
    }

    auto isPinned = [&](int i) -> bool {
      return (fixed_anchor_count > 0) ? nodes[i].is_fixed_anchor : (i == 0);
    };

    auto evalCost = [&](const std::vector<PoseGraphNode6DoF> &st) -> double {
      double cost = 0.0;
      // 1. Anchors (pinned tightly in all 6 DoF)
      for (int i = 0; i < n; ++i) {
        if (!isPinned(i)) continue;
        const Eigen::Vector3d &p_tgt = (st[i].is_fixed_anchor && st[i].has_anchor_target)
            ? st[i].anchor_p_target : st[i].p_vio;
        const Eigen::Matrix3d &R_tgt = (st[i].is_fixed_anchor && st[i].has_anchor_target)
            ? st[i].anchor_R_target : st[i].R_vio;
        const Eigen::Vector3d rp = st[i].p_opt - p_tgt;
        const Eigen::Vector3d rth = Drift6DoF::logSO3(st[i].R_opt_mat * R_tgt.transpose());
        cost += 0.5 * anchor_w * (rp.squaredNorm() + rth.squaredNorm());
      }
      // 2. Soft 2-DoF IMU gravity prior on every free node
      if (w_grav > 0.0) {
        for (int i = 0; i < n; ++i) {
          if (isPinned(i)) continue;
          const Eigen::Vector3d g_w = st[i].R_opt_mat * g_body[i];
          if (!g_w.allFinite() || g_w.z() <= 0.1) return 1e30;
          cost += 0.5 * w_grav * (g_w.x() * g_w.x() + g_w.y() * g_w.y());
        }
      }
      // 3. Odometry chain edges (full 6-DoF SE(3))
      for (int i = 0; i < n - 1; ++i) {
        const Eigen::Matrix3d RiT = st[i].R_opt_mat.transpose();
        const Eigen::Vector3d rp = RiT * (st[i + 1].p_opt - st[i].p_opt) - odom_t[i];
        const Eigen::Vector3d rth = Drift6DoF::logSO3(RiT * st[i + 1].R_opt_mat * odom_R[i].transpose());
        cost += 0.5 * (odom_w_pos[i] * rp.squaredNorm() + odom_w_rot[i] * rth.squaredNorm());
      }
      // 4. Loop edges (full 6-DoF SE(3) with 6x6 Hessian information or isotropic scalar + Cauchy robust loss)
      for (size_t ei = 0; ei < loop_edges.size(); ++ei) {
        if (ei >= edge_valid.size() || !edge_valid[ei]) continue;
        const auto &e = loop_edges[ei];
        const double sc = (edge_scales && ei < edge_scales->size()) ? (*edge_scales)[ei] : 1.0;
        if (sc <= 1e-8) continue;
        const Eigen::Matrix3d RiT = st[e.from_idx].R_opt_mat.transpose();
        const Eigen::Vector3d rp = RiT * (st[e.to_idx].p_opt - st[e.from_idx].p_opt) - e.t_rel;
        const Eigen::Vector3d rth = Drift6DoF::logSO3(RiT * st[e.to_idx].R_opt_mat * e.R_rel.transpose());
        if (e.has_info6) {
          Eigen::Matrix<double, 6, 1> r6;
          r6.head<3>() = rp;
          r6.tail<3>() = rth;
          // 7-sigma Mahalanobis Cauchy scale (~14-20 mm knee for 2 mm-floor info6), preventing
          // excessive LM damping retries when closing 15-25 mm accumulated drift loops.
          constexpr double kCauchyM2 = 49.0;
          const double m2 = std::max(0.0, double(r6.transpose() * (e.info6 * r6)));
          cost += 0.5 * sc * kCauchyM2 * std::log1p(m2 / kCauchyM2);
        } else {
          const double u2 = rp.squaredNorm() * inv_dp2 + rth.squaredNorm() * inv_dr2;
          const double alpha_k = (e.weight * sc) * cauchy_alpha_unit;
          cost += 0.5 * alpha_k * std::log1p(u2);
        }
      }
      return std::isfinite(cost) ? cost : 1e30;
    };

    std::vector<PoseGraphNode6DoF> state = nodes;
    const double init_cost = evalCost(state);
    if (!std::isfinite(init_cost) || init_cost >= 1e29) return false;
    double cur_cost = init_cost;

    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve((size_t)(n + valid_loops) * 96 + (size_t)dim * 4);

    auto emitLowerSym6 = [&](int bi, const Eigen::Matrix<double, 6, 6> &M) {
      for (int a = 0; a < 6; ++a) {
        for (int b = 0; b <= a; ++b) {
          trips.emplace_back(bi + a, bi + b, M(a, b));
        }
      }
    };

    auto emitLowerOff6 = [&](int i, int j, const Eigen::Matrix<double, 6, 6> &Hij) {
      const int bi = 6 * i;
      const int bj = 6 * j;
      if (i < j) {
        for (int a = 0; a < 6; ++a) {
          for (int b = 0; b < 6; ++b) {
            trips.emplace_back(bj + b, bi + a, Hij(a, b));
          }
        }
      } else if (i > j) {
        for (int a = 0; a < 6; ++a) {
          for (int b = 0; b < 6; ++b) {
            trips.emplace_back(bi + a, bj + b, Hij(a, b));
          }
        }
      }
    };

    auto addSe3Edge = [&](int i, int j,
                          const Eigen::Matrix3d &R_meas,
                          const Eigen::Vector3d &t_meas,
                          double w_pos, double w_rot,
                          bool use_cauchy,
                          Eigen::VectorXd &g_vec) {
      const Eigen::Matrix3d &Ri = state[i].R_opt_mat;
      const Eigen::Matrix3d &Rj = state[j].R_opt_mat;
      const Eigen::Vector3d dp_w = state[j].p_opt - state[i].p_opt;
      const Eigen::Matrix3d RiT = Ri.transpose();

      const Eigen::Vector3d rp = RiT * dp_w - t_meas;
      const Eigen::Vector3d rth = Drift6DoF::logSO3(RiT * Rj * R_meas.transpose());

      double rob = 1.0;
      if (use_cauchy) {
        const double u2 = rp.squaredNorm() * inv_dp2 + rth.squaredNorm() * inv_dr2;
        rob = 1.0 / (1.0 + u2);
      }
      const double wp = w_pos * rob;
      const double wr = w_rot * rob;

      const Eigen::Matrix3d skew_dp = Drift6DoF::skew3(dp_w);
      const Eigen::Matrix3d B = RiT * skew_dp;
      const Eigen::Matrix3d C = Drift6DoF::invLeftJacobianSO3(rth) * RiT;

      const Eigen::Matrix3d CtC = C.transpose() * C;
      const Eigen::Matrix3d BtB = B.transpose() * B;
      const Eigen::Matrix3d wpI = wp * Eigen::Matrix3d::Identity();
      const Eigen::Matrix3d wp_skew = wp * skew_dp;

      Eigen::Matrix<double, 6, 6> Hii = Eigen::Matrix<double, 6, 6>::Zero();
      Hii.topLeftCorner<3, 3>() = wpI;
      Hii.topRightCorner<3, 3>() = -wp_skew;
      Hii.bottomLeftCorner<3, 3>() = wp_skew;
      Hii.bottomRightCorner<3, 3>() = wp * BtB + wr * CtC;

      Eigen::Matrix<double, 6, 6> Hjj = Eigen::Matrix<double, 6, 6>::Zero();
      Hjj.topLeftCorner<3, 3>() = wpI;
      Hjj.bottomRightCorner<3, 3>() = wr * CtC;

      Eigen::Matrix<double, 6, 6> Hij = Eigen::Matrix<double, 6, 6>::Zero();
      Hij.topLeftCorner<3, 3>() = -wpI;
      Hij.bottomLeftCorner<3, 3>() = -wp_skew;
      Hij.bottomRightCorner<3, 3>() = -wr * CtC;

      const Eigen::Vector3d gp_i = -wp * (Ri * rp);
      const Eigen::Vector3d gth_i = wp * (B.transpose() * rp) - wr * (C.transpose() * rth);
      const Eigen::Vector3d gth_j = wr * (C.transpose() * rth);

      const int bi = 6 * i;
      const int bj = 6 * j;
      g_vec.segment<3>(bi + 0).noalias() += gp_i;
      g_vec.segment<3>(bi + 3).noalias() += gth_i;
      g_vec.segment<3>(bj + 0).noalias() -= gp_i;
      g_vec.segment<3>(bj + 3).noalias() += gth_j;

      emitLowerSym6(bi, Hii);
      emitLowerSym6(bj, Hjj);
      emitLowerOff6(i, j, Hij);
    };

    auto addSe3EdgeInfo6 = [&](int i, int j,
                               const Eigen::Matrix3d &R_meas,
                               const Eigen::Vector3d &t_meas,
                               const Eigen::Matrix<double, 6, 6> &info6,
                               double sc,
                               Eigen::VectorXd &g_vec) {
      const Eigen::Matrix3d &Ri = state[i].R_opt_mat;
      const Eigen::Matrix3d &Rj = state[j].R_opt_mat;
      const Eigen::Vector3d dp_w = state[j].p_opt - state[i].p_opt;
      const Eigen::Matrix3d RiT = Ri.transpose();

      const Eigen::Vector3d rp = RiT * dp_w - t_meas;
      const Eigen::Vector3d rth = Drift6DoF::logSO3(RiT * Rj * R_meas.transpose());
      Eigen::Matrix<double, 6, 1> r6;
      r6.head<3>() = rp;
      r6.tail<3>() = rth;

      constexpr double kCauchyM2 = 49.0;
      const double m2 = std::max(0.0, double(r6.transpose() * (info6 * r6)));
      const double rob = 1.0 / (1.0 + m2 / kCauchyM2);
      const Eigen::Matrix<double, 6, 6> W = (sc * rob) * info6;

      const Eigen::Matrix3d B = RiT * Drift6DoF::skew3(dp_w);
      const Eigen::Matrix3d C = Drift6DoF::invLeftJacobianSO3(rth) * RiT;

      Eigen::Matrix<double, 6, 6> Ji = Eigen::Matrix<double, 6, 6>::Zero();
      Ji.topLeftCorner<3, 3>() = -RiT;
      Ji.topRightCorner<3, 3>() = B;
      Ji.bottomRightCorner<3, 3>() = -C;

      Eigen::Matrix<double, 6, 6> Jj = Eigen::Matrix<double, 6, 6>::Zero();
      Jj.topLeftCorner<3, 3>() = RiT;
      Jj.bottomRightCorner<3, 3>() = C;

      const Eigen::Matrix<double, 6, 6> WJi = W * Ji;
      const Eigen::Matrix<double, 6, 6> WJj = W * Jj;
      const Eigen::Matrix<double, 6, 6> Hii = Ji.transpose() * WJi;
      const Eigen::Matrix<double, 6, 6> Hjj = Jj.transpose() * WJj;
      const Eigen::Matrix<double, 6, 6> Hij = Ji.transpose() * WJj;
      const Eigen::Matrix<double, 6, 1> Wr = W * r6;

      const int bi = 6 * i;
      const int bj = 6 * j;
      g_vec.segment<6>(bi).noalias() += Ji.transpose() * Wr;
      g_vec.segment<6>(bj).noalias() += Jj.transpose() * Wr;

      emitLowerSym6(bi, Hii);
      emitLowerSym6(bj, Hjj);
      emitLowerOff6(i, j, Hij);
    };

    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
    bool pattern_analyzed = false;
    double lm_lambda = 1e-4;
    std::vector<PoseGraphNode6DoF> trial(n);

    for (int iter = 0; iter < max_iters; ++iter) {
      trips.clear();
      Eigen::VectorXd g_vec = Eigen::VectorXd::Zero(dim);

      // Ensure every diagonal entry exists in the sparsity pattern for in-place LM damping.
      for (int k = 0; k < dim; ++k) trips.emplace_back(k, k, 0.0);

      // 1. Fixed 6-DoF anchors (Pre-Scan BA / Splat Lock anchors, or Node 0 gauge anchor)
      for (int i = 0; i < n; ++i) {
        if (!isPinned(i)) continue;
        const Eigen::Vector3d &p_tgt = (state[i].is_fixed_anchor && state[i].has_anchor_target)
            ? state[i].anchor_p_target : state[i].p_vio;
        const Eigen::Matrix3d &R_tgt = (state[i].is_fixed_anchor && state[i].has_anchor_target)
            ? state[i].anchor_R_target : state[i].R_vio;
        const Eigen::Vector3d rp = state[i].p_opt - p_tgt;
        const Eigen::Vector3d rth = Drift6DoF::logSO3(state[i].R_opt_mat * R_tgt.transpose());
        const Eigen::Matrix3d Ja = Drift6DoF::invLeftJacobianSO3(rth);
        const Eigen::Matrix3d Hth = anchor_w * (Ja.transpose() * Ja);

        const int b = 6 * i;
        g_vec.segment<3>(b + 0).noalias() += anchor_w * rp;
        g_vec.segment<3>(b + 3).noalias() += anchor_w * (Ja.transpose() * rth);
        for (int a = 0; a < 3; ++a) trips.emplace_back(b + a, b + a, anchor_w);
        for (int a = 0; a < 3; ++a) {
          for (int c = 0; c <= a; ++c) {
            trips.emplace_back(b + 3 + a, b + 3 + c, Hth(a, c));
          }
        }
      }

      // 2. Soft 2-DoF IMU gravity prior on every free node: r_g = [g_w.x, g_w.y]
      if (w_grav > 0.0) {
        for (int i = 0; i < n; ++i) {
          if (isPinned(i)) continue;
          const Eigen::Vector3d g_w = state[i].R_opt_mat * g_body[i];
          const Eigen::Vector2d rg(g_w.x(), g_w.y());
          Eigen::Matrix<double, 2, 3> Jg;
          Jg <<  0.0,    g_w.z(), -g_w.y(),
                -g_w.z(), 0.0,     g_w.x();
          const Eigen::Matrix3d Hgg = w_grav * (Jg.transpose() * Jg);
          const int b = 6 * i + 3;
          g_vec.segment<3>(b).noalias() += w_grav * (Jg.transpose() * rg);
          for (int a = 0; a < 3; ++a) {
            for (int c = 0; c <= a; ++c) {
              trips.emplace_back(b + a, b + c, Hgg(a, c));
            }
          }
        }
      }

      // 3. Consecutive VIO odometry edges (full 6-DoF SE(3))
      for (int i = 0; i < n - 1; ++i) {
        addSe3Edge(i, i + 1, odom_R[i], odom_t[i], odom_w_pos[i], odom_w_rot[i],
                   /*use_cauchy=*/false, g_vec);
      }

      // 4. Loop edges (full 6-DoF SE(3): anisotropic 6x6 Hessian info6 when available, else scalar Cauchy IRLS)
      for (size_t ei = 0; ei < loop_edges.size(); ++ei) {
        if (ei >= edge_valid.size() || !edge_valid[ei]) continue;
        const auto &e = loop_edges[ei];
        const double sc = (edge_scales && ei < edge_scales->size()) ? (*edge_scales)[ei] : 1.0;
        if (sc <= 1e-8) continue;
        if (e.has_info6) {
          addSe3EdgeInfo6(e.from_idx, e.to_idx, e.R_rel, e.t_rel, e.info6, sc, g_vec);
        } else {
          const double w_pos = (e.weight * sc) * inv_sp2;
          const double w_rot = (e.weight * sc) * inv_sr2;
          addSe3Edge(e.from_idx, e.to_idx, e.R_rel, e.t_rel, w_pos, w_rot,
                     /*use_cauchy=*/true, g_vec);
        }
      }

      Eigen::SparseMatrix<double> H_base(dim, dim);
      H_base.setFromTriplets(trips.begin(), trips.end());
      if (!pattern_analyzed) {
        solver.analyzePattern(H_base);
        pattern_analyzed = true;
      }

      bool step_accepted = false;
      double max_step = 0.0;
      for (int lm_try = 0; lm_try < 6; ++lm_try) {
        Eigen::SparseMatrix<double> H_damped = H_base;
        for (int k = 0; k < dim; ++k) {
          const double d = H_damped.coeff(k, k);
          H_damped.coeffRef(k, k) = d + lm_lambda * std::max(1.0, d) + 1e-6;
        }
        solver.factorize(H_damped);
        if (solver.info() != Eigen::Success) {
          lm_lambda = std::min(1e6, lm_lambda * 10.0);
          continue;
        }
        const Eigen::VectorXd dx = solver.solve(-g_vec);
        if (solver.info() != Eigen::Success || !dx.allFinite()) {
          lm_lambda = std::min(1e6, lm_lambda * 10.0);
          continue;
        }

        max_step = 0.0;
        bool step_ok = true;
        for (int i = 0; i < n; ++i) {
          const int b = 6 * i;
          const Eigen::Vector3d dp = dx.segment<3>(b + 0);
          const Eigen::Vector3d dth = dx.segment<3>(b + 3);
          if (dth.norm() > 0.5 || dp.norm() > 2.0) {
            step_ok = false;
            break;
          }
          trial[i] = state[i];
          trial[i].p_opt = state[i].p_opt + dp;
          trial[i].R_opt_mat = Drift6DoF::projectSO3(Drift6DoF::expSO3(dth) * state[i].R_opt_mat);
          max_step = std::max(max_step, dx.segment<6>(b).lpNorm<Eigen::Infinity>());
        }
        if (!step_ok) {
          lm_lambda = std::min(1e6, lm_lambda * 10.0);
          continue;
        }

        const double trial_cost = evalCost(trial);
        if (std::isfinite(trial_cost) && trial_cost <= cur_cost + 1e-12) {
          state = trial;
          cur_cost = trial_cost;
          lm_lambda = std::max(1e-6, lm_lambda * 0.3);
          step_accepted = true;
          break;
        }
        lm_lambda = std::min(1e6, lm_lambda * 10.0);
      }

      if (!step_accepted) break;
      if (max_step < 1e-6) break;
    }

    if (!std::isfinite(cur_cost) || cur_cost > init_cost + 1e-9) return false;
    for (int i = 0; i < n; ++i) {
      if (!state[i].p_opt.allFinite() || !state[i].R_opt_mat.allFinite()) return false;
    }
    nodes = std::move(state);
    return true;
  }

  static bool solveCore(
      std::vector<PoseGraphNode6DoF> &nodes,
      const std::vector<LoopEdge6DoF> &loop_edges,
      const std::vector<uint8_t> &edge_valid,
      int valid_loop_count,
      int fixed_anchor_count,
      int max_iters,
      double *out_sigma_m,
      double *out_min_dcs) {
    const int n = static_cast<int>(nodes.size());
    std::vector<PoseGraphNode6DoF> work = nodes;
    double sig_p = 0.0025;
    double min_dcs = 1.0;

    if (valid_loop_count < 4) {
      if (!solveWeighted(work, loop_edges, edge_valid, sig_p, sig_p * LOOP_ROT_PER_POS,
                         max_iters, nullptr)) {
        return false;
      }
    } else {
      if (!solveWeighted(work, loop_edges, edge_valid, sig_p, sig_p * LOOP_ROT_PER_POS,
                         max_iters, nullptr)) {
        return false;
      }
      std::vector<double> scales(loop_edges.size(), 1.0);
      std::vector<double> res(loop_edges.size(), 0.0);
      std::vector<double> valid_res;
      valid_res.reserve(static_cast<size_t>(valid_loop_count));
      constexpr double DCS_PHI = 4.0;
      for (int outer = 0; outer < 2; ++outer) {
        valid_res.clear();
        for (size_t i = 0; i < loop_edges.size(); ++i) {
          if (!edge_valid[i]) {
            res[i] = 0.0;
            scales[i] = 0.0;
            continue;
          }
          double pm = 0.0, rr = 0.0;
          edgeResidual(work, loop_edges[i], pm, rr);
          const double comb = std::hypot(pm, rr / LOOP_ROT_PER_POS);
          res[i] = comb;
          valid_res.push_back(comb);
        }
        std::nth_element(valid_res.begin(), valid_res.begin() + valid_res.size() / 2, valid_res.end());
        const double med = valid_res[valid_res.size() / 2];
        sig_p = std::clamp(1.85 * med, 0.0015, 0.0045);
        min_dcs = 1.0;
        for (size_t i = 0; i < loop_edges.size(); ++i) {
          if (!edge_valid[i]) continue;
          const double u2 = (res[i] * res[i]) / (sig_p * sig_p);
          const double s = std::min(1.0, (2.0 * DCS_PHI) / (DCS_PHI + u2));
          scales[i] = std::max(1e-4, s * s);
          min_dcs = std::min(min_dcs, scales[i]);
        }
        std::vector<PoseGraphNode6DoF> next_work = work;
        if (!solveWeighted(next_work, loop_edges, edge_valid, sig_p, sig_p * LOOP_ROT_PER_POS,
                           15, &scales)) {
          return false;
        }
        work = std::move(next_work);
      }
    }

    for (int i = 0; i < n; ++i) {
      if (!work[i].p_opt.allFinite() || !work[i].R_opt_mat.allFinite()) return false;
      work[i].R_opt_mat = Drift6DoF::projectSO3(work[i].R_opt_mat);
      const bool pinned = (fixed_anchor_count > 0) ? work[i].is_fixed_anchor : (i == 0);
      if (!pinned) {
        const double tilt_deg = work[i].tiltDeltaDeg();
        if (!std::isfinite(tilt_deg) || tilt_deg > MAX_GRAV_TILT_DEG + 1e-6) {
          return false;
        }
      }
    }

    nodes = std::move(work);
    if (out_sigma_m) *out_sigma_m = sig_p;
    if (out_min_dcs) *out_min_dcs = min_dcs;
    return true;
  }

public:
  /// Solve 6-DoF SE(3) sparse pose graph with soft IMU gravity priors, Cauchy IRLS,
  /// Empirical-Bayes + DCS outlier scaling, and strict divergence / 2.5 deg tilt guards.
  /// Automatically condenses dense Tight / Super-Tight (e.g. 4 mm) intermediate odometry chains
  /// into ~25 mm / 6 deg active knots (preserving 100% of loop endpoints & fixed anchors) and
  /// geodesically reconstructs all N nodes in O(N), keeping odometry stiffness invariant to KF
  /// capture density and keeping multi-minute 10,000+ KF live loop solves fast (< 30 ms).
  /// On any failure (non-finite, cost increase, or tilt > 2.5 deg), `nodes` is left untouched.
  static bool solve(
      std::vector<PoseGraphNode6DoF> &nodes,
      const std::vector<LoopEdge6DoF> &loop_edges,
      int max_iters = 25,
      double *out_sigma_m = nullptr,
      double *out_min_dcs = nullptr) {
    const int n = static_cast<int>(nodes.size());
    if (n < 2) return false;
    int fixed_anchor_count = 0;
    for (int i = 0; i < n; ++i) {
      if (!nodes[i].p_vio.allFinite() || !nodes[i].R_vio.allFinite() ||
          !nodes[i].p_opt.allFinite() || !nodes[i].R_opt_mat.allFinite()) {
        return false;
      }
      if (nodes[i].is_fixed_anchor) ++fixed_anchor_count;
    }

    // Screen loop edges for valid indices, finite SE(3), and spherical triangle-inequality
    // gravity consistency (<= 5.0 deg; any larger tilt cannot satisfy per-node <= 2.5 deg).
    std::vector<uint8_t> edge_valid(loop_edges.size(), 0u);
    int valid_loop_count = 0;
    for (size_t ei = 0; ei < loop_edges.size(); ++ei) {
      const auto &e = loop_edges[ei];
      if (e.from_idx < 0 || e.from_idx >= n || e.to_idx < 0 || e.to_idx >= n ||
          e.from_idx == e.to_idx) {
        continue;
      }
      if (!e.R_rel.allFinite() || !e.t_rel.allFinite() ||
          !std::isfinite(e.weight) || e.weight <= 0.0) {
        continue;
      }
      const double grav_mm = edgeGravityMismatchRad(nodes[e.from_idx], nodes[e.to_idx], e);
      if (!std::isfinite(grav_mm) || grav_mm > MAX_EDGE_GRAV_TILT_RAD) {
        continue;
      }
      edge_valid[ei] = 1u;
      ++valid_loop_count;
    }
    if (valid_loop_count == 0 && fixed_anchor_count == 0) return false;

    if (n > 96) {
      std::vector<uint8_t> must_keep(static_cast<size_t>(n), 0u);
      must_keep[0] = 1u;
      must_keep[n - 1] = 1u;
      // Only keep pinned Pre-Scan BA anchors that border a free node or participate in a loop edge;
      // interior pinned anchors with no loop edges are rigidly fixed at `anchor_p_target / anchor_R_target`
      // and don't need 6-DoF variables in sparse Cholesky (keeps 800+ KF solves < 50 ms!).
      for (int i = 0; i < n; ++i) {
        if (!nodes[i].is_fixed_anchor) continue;
        const bool borders_free =
            (i > 0 && !nodes[i - 1].is_fixed_anchor) ||
            (i + 1 < n && !nodes[i + 1].is_fixed_anchor);
        if (borders_free) must_keep[i] = 1u;
      }
      for (size_t ei = 0; ei < loop_edges.size(); ++ei) {
        if (!edge_valid[ei]) continue;
        must_keep[loop_edges[ei].from_idx] = 1u;
        must_keep[loop_edges[ei].to_idx] = 1u;
      }

      std::vector<double> cum_s(static_cast<size_t>(n), 0.0);
      std::vector<int> knot_idx;
      knot_idx.reserve(static_cast<size_t>(n / 3 + 16));
      knot_idx.push_back(0);
      double acc_dist = 0.0;
      double acc_rot_rad = 0.0;
      constexpr double kKnotDistM = 0.025;
      constexpr double kKnotRotRad = 6.0 * (M_PI / 180.0);
      for (int i = 1; i < n; ++i) {
        const double dp = (nodes[i].p_vio - nodes[i - 1].p_vio).norm();
        const double dr = Drift6DoF::logSO3(nodes[i - 1].R_vio.transpose() * nodes[i].R_vio).norm();
        cum_s[i] = cum_s[i - 1] + dp + 0.15 * dr;
        if (nodes[i].is_fixed_anchor && !must_keep[i]) {
          continue;
        }
        acc_dist += dp;
        acc_rot_rad += dr;
        if (must_keep[i] || acc_dist >= kKnotDistM || acc_rot_rad >= kKnotRotRad) {
          knot_idx.push_back(i);
          acc_dist = 0.0;
          acc_rot_rad = 0.0;
        }
      }

      const int m_knots = static_cast<int>(knot_idx.size());
      if (m_knots >= 2 && m_knots <= (n * 9) / 10) {
        std::vector<int> orig_to_knot(static_cast<size_t>(n), -1);
        std::vector<PoseGraphNode6DoF> knot_nodes(static_cast<size_t>(m_knots));
        int knot_fixed_anchors = 0;
        for (int m = 0; m < m_knots; ++m) {
          orig_to_knot[knot_idx[m]] = m;
          knot_nodes[m] = nodes[knot_idx[m]];
          if (knot_nodes[m].is_fixed_anchor) ++knot_fixed_anchors;
        }
        std::vector<LoopEdge6DoF> knot_edges = loop_edges;
        for (size_t ei = 0; ei < knot_edges.size(); ++ei) {
          if (!edge_valid[ei]) continue;
          knot_edges[ei].from_idx = orig_to_knot[knot_edges[ei].from_idx];
          knot_edges[ei].to_idx = orig_to_knot[knot_edges[ei].to_idx];
        }
        if (!solveCore(knot_nodes, knot_edges, edge_valid, valid_loop_count,
                       knot_fixed_anchors, max_iters, out_sigma_m, out_min_dcs)) {
          return false;
        }

        std::vector<PoseGraphNode6DoF> work = nodes;
        for (int m = 0; m < m_knots; ++m) {
          const int idx = knot_idx[m];
          work[idx].p_opt = knot_nodes[m].p_opt;
          work[idx].R_opt_mat = knot_nodes[m].R_opt_mat;
        }
        // Translation-gauge-invariant two-sided local-chord SE(3) interpolation across intermediate KFs.
        for (int m = 0; m + 1 < m_knots; ++m) {
          const int ia = knot_idx[m];
          const int ib = knot_idx[m + 1];
          if (ib <= ia + 1) continue;
          const Eigen::Matrix3d Ra_corr = Drift6DoF::projectSO3(work[ia].R_opt_mat * work[ia].R_vio.transpose());
          const Eigen::Matrix3d Rb_corr = Drift6DoF::projectSO3(work[ib].R_opt_mat * work[ib].R_vio.transpose());
          const Eigen::Vector3d w_ab = Drift6DoF::logSO3(Rb_corr * Ra_corr.transpose());
          const double span = cum_s[ib] - cum_s[ia];
          for (int i = ia + 1; i < ib; ++i) {
            if (work[i].is_fixed_anchor && work[i].has_anchor_target) {
              work[i].p_opt = work[i].anchor_p_target;
              work[i].R_opt_mat = work[i].anchor_R_target;
              continue;
            }
            const double u = (span > 1e-9)
                ? std::clamp((cum_s[i] - cum_s[ia]) / span, 0.0, 1.0)
                : (static_cast<double>(i - ia) / static_cast<double>(ib - ia));
            const Eigen::Matrix3d Ri_corr = Drift6DoF::expSO3(u * w_ab) * Ra_corr;
            work[i].R_opt_mat = Drift6DoF::projectSO3(Ri_corr * work[i].R_vio);
            const Eigen::Vector3d p_fwd = work[ia].p_opt + Ra_corr * (work[i].p_vio - work[ia].p_vio);
            const Eigen::Vector3d p_bwd = work[ib].p_opt + Rb_corr * (work[i].p_vio - work[ib].p_vio);
            work[i].p_opt = (1.0 - u) * p_fwd + u * p_bwd;
            if (!work[i].p_opt.allFinite() || !work[i].R_opt_mat.allFinite()) return false;
            const bool pinned = (fixed_anchor_count > 0) ? work[i].is_fixed_anchor : (i == 0);
            if (!pinned) {
              const double tilt_deg = work[i].tiltDeltaDeg();
              if (!std::isfinite(tilt_deg) || tilt_deg > MAX_GRAV_TILT_DEG + 1e-6) {
                return false;
              }
            }
          }
        }
        nodes = std::move(work);
        return true;
      }
    }

    return solveCore(nodes, loop_edges, edge_valid, valid_loop_count,
                     fixed_anchor_count, max_iters, out_sigma_m, out_min_dcs);
  }

  /// Evaluate a 6-DoF loop edge's solved position (m) and 3D rotation (rad) residual on `nodes`.
  static void edgeResidual(
      const std::vector<PoseGraphNode6DoF> &nodes,
      const LoopEdge6DoF &e,
      double &pos_err_m,
      double &rot_err_rad) {
    const int n = static_cast<int>(nodes.size());
    if (e.from_idx < 0 || e.from_idx >= n || e.to_idx < 0 || e.to_idx >= n) {
      pos_err_m = 1e9;
      rot_err_rad = M_PI;
      return;
    }
    const Eigen::Matrix3d &Ri = nodes[e.from_idx].R_opt_mat;
    const Eigen::Matrix3d &Rj = nodes[e.to_idx].R_opt_mat;
    const Eigen::Vector3d t_pred = Ri.transpose() * (nodes[e.to_idx].p_opt - nodes[e.from_idx].p_opt);
    const Eigen::Matrix3d R_err = Ri.transpose() * Rj * e.R_rel.transpose();
    pos_err_m = (t_pred - e.t_rel).norm();
    rot_err_rad = Drift6DoF::logSO3(R_err).norm();
  }

  /// Implied world-frame 6-DoF drift at `cur_node` predicted by loop edge `edge` anchored on `old_node`.
  static Drift6DoF impliedWorldDrift(
      const PoseGraphNode6DoF &old_node,
      const PoseGraphNode6DoF &cur_node,
      const LoopEdge6DoF &edge) {
    const Eigen::Matrix3d R_target = Drift6DoF::projectSO3(old_node.R_opt_mat * edge.R_rel);
    const Eigen::Vector3d p_target = old_node.p_opt + old_node.R_opt_mat * edge.t_rel;
    Drift6DoF out;
    out.R_corr = Drift6DoF::projectSO3(R_target * cur_node.R_vio.transpose());
    out.t = p_target - out.R_corr * cur_node.p_vio;
    out.yaw = Drift6DoF::extractYawZ(out.R_corr);
    return out;
  }

  /// Temporal 2-hit / graph confirmation check in full 6-DoF at `p_vio` (zero lever-arm bias).
  static bool driftsAgreeAt(
      const Drift6DoF &a,
      const Drift6DoF &b,
      const Eigen::Vector3d &p_vio,
      double max_pos_m,
      double max_rot_deg,
      double &pos_diff_m,
      double &rot_diff_deg) {
    const Eigen::Vector3d pa = a.R_corr * p_vio + a.t;
    const Eigen::Vector3d pb = b.R_corr * p_vio + b.t;
    pos_diff_m = (pa - pb).norm();
    rot_diff_deg = Drift6DoF::logSO3(a.R_corr * b.R_corr.transpose()).norm() * (180.0 / M_PI);
    return std::isfinite(pos_diff_m) && std::isfinite(rot_diff_deg) &&
           pos_diff_m <= max_pos_m && rot_diff_deg <= max_rot_deg;
  }
};

#if !defined(VIO_LOOP_HOST_TEST) || defined(VIO_LOOP_HOST_CLOSER)

struct VirtualAnchorKeyframe {
  int id = 0;
  uint64_t gen = 0;
  double ts = 0.0;
  Eigen::Vector3d p_IinW_vio = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_WI_vio = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_CinW_vio = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_WC_vio = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d R_IC = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_IC = Eigen::Vector3d::Zero();
  Drift4DoF live_drift_at_capture;
  Drift4DoF anchor_drift;
  Drift6DoF live_drift6_at_capture;
  bool has_anchor_drift6 = false;
  Drift6DoF anchor_drift6;
  bool is_fixed_anchor = false;
  bool is_prescan_anchor = false;
  bool has_ba_pose = false;
  Eigen::Matrix3d ba_R_WC = Eigen::Matrix3d::Identity();
  Eigen::Vector3d ba_p_CinW = Eigen::Vector3d::Zero();

  // Packed RaCo-C / XFeat keypoints (n_kp * 2, pixel coords in 640x480), undistorted normalized rays
  // (n_kp * 2), RaCo-C 2x2 covariances (n_kp * 3 = sxx, sxy, syy), 64-D descriptors (n_kp * 64),
  // optional per-keypoint on-object ROI mask, Ceres/stereo/PersistentMap 3D virtual anchors,
  // and optional calibrated millimeter camera-frame laser depth (`laser_z_m`, 0 if unavailable).
  bool roi_active = false;
  int n_kp = 0;
  int n_3d = 0;
  std::vector<float> kp;
  std::vector<float> un;
  std::vector<float> cov;
  std::vector<float> desc;
  std::vector<uint8_t> in_roi;
  std::vector<uint8_t> has_3d;
  std::vector<Eigen::Vector3f> p3d_cam;
  // Optional per-keypoint camera-frame 3x3 landmark covariance Sigma_3D [xx, xy, xz, yy, yz, zz] (m^2),
  // populated for Pre-Scan BA locked anchors so relocalization PnP propagates true 3D uncertainty.
  std::vector<std::array<float, 6>> p3d_cov_cam;
  std::vector<float> laser_z_m;
  float patch_scale = 0.0f;
  std::vector<uint8_t> patches;
  std::vector<uint8_t> patch_valid;
  // Optional per-KF cam0 focus-breathing / VCM principal-point intrinsics correction
  // (identity for fixed-focus UW stereo; active for monocular autofocus Wide VIO).
  float cam0_fx_sc = 1.0f;
  float cam0_fy_sc = 1.0f;
  float cam0_dcx = 0.0f;
  float cam0_dcy = 0.0f;
  // Optional sparse 21x21 Wide (1920x1440, cam1) patches + exact per-KF async cam0->cam1 rig.
  bool has_wide = false;
  Eigen::Matrix3d wide_R_10 = Eigen::Matrix3d::Identity();
  Eigen::Vector3d wide_t_10 = Eigen::Vector3d::Zero();
  float wide_fx_sc = 1.0f;
  float wide_fy_sc = 1.0f;
  float wide_dcx = 0.0f;
  float wide_dcy = 0.0f;
  float wide_patch_scale = 0.0f;
  std::vector<int16_t> wide_patch_idx;
  std::vector<float> wide_seed_uv;
  std::vector<uint8_t> wide_patches;
  // Optional full-resolution grayscale Y8 luma images (zero-copy shared_ptr; evicted first under
  // dynamic RAM budget while keeping 15x15/21x21 patches intact as graceful fallback).
  std::shared_ptr<const std::vector<uint8_t>> uw_luma;
  int uw_luma_w = 0;
  int uw_luma_h = 0;
  float uw_luma_scale = 0.0f;
  std::shared_ptr<const std::vector<uint8_t>> wide_luma;
  int wide_luma_w = 0;
  int wide_luma_h = 0;
  float wide_luma_scale = 0.0f;
  float global_desc[LOOP_DESC_DIM] = {};

  size_t fullLumaBytes() const {
    size_t bytes = 0;
    if (uw_luma) bytes += uw_luma->size();
    if (wide_luma) bytes += wide_luma->size();
    return bytes;
  }

  size_t clearFullLuma() {
    const size_t freed = fullLumaBytes();
    uw_luma.reset();
    uw_luma_w = 0;
    uw_luma_h = 0;
    uw_luma_scale = 0.0f;
    wide_luma.reset();
    wide_luma_w = 0;
    wide_luma_h = 0;
    wide_luma_scale = 0.0f;
    if (wide_patches.empty()) {
      has_wide = false;
      wide_patch_scale = 0.0f;
    }
    return freed;
  }

  void clearPatches() {
    patch_scale = 0.0f;
    std::vector<uint8_t>().swap(patches);
    std::vector<uint8_t>().swap(patch_valid);
    std::vector<int16_t>().swap(wide_patch_idx);
    std::vector<float>().swap(wide_seed_uv);
    std::vector<uint8_t>().swap(wide_patches);
    if (!wide_luma || wide_luma->empty()) {
      has_wide = false;
      wide_patch_scale = 0.0f;
    }
  }

  void computeGlobalDesc() {
    std::memset(global_desc, 0, sizeof(global_desc));
    if (n_kp <= 0) return;
    int roi_cnt = 0;
    const bool have_roi = roi_active && (static_cast<int>(in_roi.size()) >= n_kp);
    if (have_roi) {
      for (int i = 0; i < n_kp; ++i) {
        if (in_roi[i]) ++roi_cnt;
      }
    }
    const bool boost_roi = have_roi && (roi_cnt >= 20);
    const bool have_cov = (static_cast<int>(cov.size()) >= n_kp * 3);
    for (int i = 0; i < n_kp; ++i) {
      // Weight descriptor aggregation by spatial covariance sharpness `1 / sqrt(max(0.25, tr(cov)))`
      // and RaCo rank rather than flat 1.0/2.0 so crisp corners dominate retrieval over blurry blobs.
      float w_cov = 1.0f;
      if (have_cov) {
        const float sxx = cov[static_cast<size_t>(i) * 3 + 0];
        const float syy = cov[static_cast<size_t>(i) * 3 + 2];
        if (std::isfinite(sxx) && std::isfinite(syy) && sxx > 0.0f && syy > 0.0f) {
          w_cov = 1.0f / std::sqrt(std::max(0.25f, sxx + syy));
        }
      }
      const float rank_frac = (n_kp > 1) ? (static_cast<float>(i) / static_cast<float>(n_kp - 1)) : 0.0f;
      const float w_rank = 1.15f - 0.50f * rank_frac;
      const float w_roi = (boost_roi && in_roi[i]) ? 1.65f : 1.0f;
      const float w = w_cov * w_rank * w_roi;
      const float *d = desc.data() + (size_t)i * LOOP_DESC_DIM;
      for (int c = 0; c < LOOP_DESC_DIM; ++c) global_desc[c] += w * d[c];
    }
    double norm2 = 0.0;
    for (int c = 0; c < LOOP_DESC_DIM; ++c) norm2 += (double)global_desc[c] * (double)global_desc[c];
    if (norm2 > 1e-12) {
      const float inv = (float)(1.0 / std::sqrt(norm2));
      for (int c = 0; c < LOOP_DESC_DIM; ++c) global_desc[c] *= inv;
    }
  }
};

/// Callback signature matching `sp_loop_lightglue_match` in lg_tflite.cpp.
using LoopMatchFn = int (*)(const float *, const float *, int,
                            const float *, const float *, int,
                            int *, int);
using LoopReadyFn = int (*)();

/**
 * Universal VIO Virtual-Anchor Loop Closer:
 * - Captures persistent 3D virtual-anchor keyframes every 5 cm (or 10 deg) using SuperVINS's own
 *   Ceres-converged feature depths + XFeat 64-D descriptors (0 extra NPU feature extraction).
 * - Runs LighterGlue + gravity-verified PnP-RANSAC + LM refinement on a low-priority background
 *   worker thread so the 30-60 Hz VIO path never stalls.
 * - Solves a fast 4-DoF (x, y, z, yaw) Huber-weighted pose graph and smoothly updates the live
 *   world alignment transform `T_drift` while preserving exact per-keyframe retroactive deltas
 *   for full-session trajectory polishing across Laser-Only, Fusion, and Splat modes.
 */
class VioLoopCloser {
public:
  // Dense 3 cm snapshot spacing for macro 15-25 cm orbits and 3D scans (LOOP_MAX_KEYFRAMES=6000).
  static constexpr double SNAPSHOT_DIST_M = 0.03;
  static constexpr double SNAPSHOT_ANGLE_DEG = 10.0;
  static constexpr double STATIONARY_RETRY_SEC = 1.2;
  static constexpr int MIN_3D_ANCHORS_FOR_KF = 14;
  // Require meaningful path/orbit travel before closing a loop so noisy UW PnP never injects
  // fake 10 mm warps on tiny 25 cm back-and-forth sweeps, then allow consecutive 5 cm return KFs.
  static constexpr int MIN_LOOP_KF_GAP = 10;
  static constexpr int MIN_LOOP_COOLDOWN_KFS = 1;
  static constexpr double MIN_LOOP_PATH_DIST_M = 0.55;
  static constexpr double MIN_LOOP_CUM_ROT_DEG = 85.0;
  // Opt 2C geometric verification on 640x480 120° Ultrawide PnP: near-range anchors (<=1.8 m),
  // >=14 standalone bidirectional 3D-2D inliers OR >=11 3D-2D inliers backed by >=24 2D-2D
  // epipolar-verified LighterGlue matches, <=1.8° IMU gravity error, <=1.85 px reproj & 2D span,
  // paired with tight graph-confirmation & trial-solve consensus guards to reject noisy outliers.
  static constexpr int MIN_PNP_INLIERS = 14;
  static constexpr int MIN_PNP_INLIERS_WITH_EPI = 11;
  static constexpr int MIN_EPIPOLAR_INLIERS = 24;
  // Fast CPU NEON MNN64 pre-screen & live UW 15x15 ZNCC sub-pixel polish thresholds.
  static constexpr int MIN_CPU_MNN_PAIRS = MIN_PNP_INLIERS + 4;  // 18 raw MNN64 matches before PnP
  static constexpr int MIN_UW_ZNCC_INLIERS = 10;
  static constexpr double MAX_UW_ZNCC_SHIFT_M = 0.008;
  static constexpr double MAX_UW_ZNCC_ROT_DEG = 1.5;
  static constexpr double MAX_GRAVITY_ERR_DEG = 1.8;
  static constexpr double MAX_REPROJ_PX = 1.85;
  static constexpr float MAX_PNP_ANCHOR_DEPTH_M = 3.50f;
  static constexpr double MIN_INLIER_SPAN_MAJOR_PX = 120.0;
  static constexpr double MIN_INLIER_SPAN_MINOR_PX = 55.0;
  static constexpr double MAX_CONSENSUS_POS_ERR_M = 0.0085;
  static constexpr double MAX_CONSENSUS_YAW_ERR_DEG = 1.0;
  static constexpr double MAX_PRIOR_RESIDUAL_INCREASE_M = 0.0020;
  static constexpr double MAX_ANY_EDGE_RES_M = 0.0085;
  // 2-hit temporal confirmation (for initial / unanchored loops) + graph-confirmed acceptance
  // for follow-up loops that agree with the closed pose graph (backed by full 6-DoF trial-solve
  // consensus + <= 2.5 deg per-node IMU gravity tilt guard right below).
  static constexpr int CONFIRM_MAX_KF_GAP = 6;
  static constexpr double CONFIRM_MAX_POS_DIFF_M = 0.028;
  static constexpr double CONFIRM_MAX_YAW_DIFF_DEG = 1.65;
  static constexpr double GRAPH_CONFIRM_MAX_POS_DIFF_M = 0.035;
  static constexpr double GRAPH_CONFIRM_MAX_YAW_DIFF_DEG = 1.75;

  // Tight-Tolerance On-Object Mode (auto-enabled ONLY when the user's ROI viewfinder square is
  // active; ROI: OFF keeps thresholds above).
  static constexpr int OBJ_MIN_LOOP_KF_GAP = 6;
  static constexpr double OBJ_MIN_LOOP_PATH_DIST_M = 0.30;
  static constexpr double OBJ_MIN_LOOP_CUM_ROT_DEG = 55.0;
  static constexpr double OBJ_MAX_GRAVITY_ERR_DEG = 1.2;
  static constexpr double OBJ_MAX_REPROJ_PX = 1.45;
  static constexpr double OBJ_MIN_INLIER_SPAN_MAJOR_PX = 85.0;
  static constexpr double OBJ_MIN_INLIER_SPAN_MINOR_PX = 45.0;
  static constexpr double OBJ_CONFIRM_MAX_POS_DIFF_M = 0.016;
  static constexpr double OBJ_CONFIRM_MAX_YAW_DIFF_DEG = 1.15;
  static constexpr double OBJ_GRAPH_CONFIRM_MAX_POS_DIFF_M = 0.020;
  static constexpr double OBJ_GRAPH_CONFIRM_MAX_YAW_DIFF_DEG = 1.25;
  static constexpr double OBJ_MAX_CONSENSUS_POS_ERR_M = 0.005;
  static constexpr double OBJ_MAX_CONSENSUS_YAW_ERR_DEG = 0.70;
  static constexpr double OBJ_MAX_ANY_EDGE_RES_M = 0.005;

  /// Upper-triangular Cholesky square-root information W (W^T * W = Sigma_norm^{-1}) from RaCo-C's
  /// 2x2 spatial covariance [sxx, sxy, syy] in 640x480 px^2 (identical to OfflineGlobalRacoBa).
  static bool computeRacoSqrtInfo(
      float sxx_f, float sxy_f, float syy_f,
      Eigen::Matrix2d &W_out) {
    W_out = Eigen::Matrix2d::Identity();
    const double sxx0 = static_cast<double>(sxx_f);
    const double sxy0 = static_cast<double>(sxy_f);
    const double syy0 = static_cast<double>(syy_f);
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
    const double W00 = std::sqrt(std::max(ixx, 1e-6));
    const double W01 = ixy / W00;
    const double W11 = std::sqrt(std::max(iyy - W01 * W01, 1e-6));
    if (!std::isfinite(W00) || !std::isfinite(W01) || !std::isfinite(W11)) return false;
    W_out(0, 0) = W00;
    W_out(0, 1) = W01;
    W_out(1, 0) = 0.0;
    W_out(1, 1) = W11;
    return true;
  }

  /// Propagates a 3D landmark's camera-frame 3x3 covariance `cov3d_src` (m^2) into the target
  /// image plane via `Sigma_eff = Sigma_2D_RaCo + (Jp * R_to_target) * cov3d_src * (Jp * R_to_target)^T`
  /// and computes the normalized whitened square-root information `M_out = scale_s * sqrt(1.5) * Sigma_eff^{-1/2}`.
  /// Reduces identically to `scale_s * W_2d` when `has_cov3d == false` or `cov3d_src == 0`.
  static void computeEffectiveSqrtInfoWith3dCov(
      const Eigen::Matrix2d &W_2d,
      double scale_s,
      bool has_cov3d,
      const Eigen::Matrix3d &cov3d_src,
      const Eigen::Matrix<double, 2, 3> &Jp,
      const Eigen::Matrix3d &R_to_target,
      Eigen::Matrix2d &M_out) {
    if (!has_cov3d) {
      M_out = scale_s * W_2d;
      return;
    }
    constexpr double kRefVar = 1.5;
    // W_2d is upper triangular (W00, W01; 0, W11) with (W_2d^T W_2d) = kRefVar * Sigma_2D^{-1}
    const double w00 = std::max(W_2d(0, 0), 1e-6);
    const double w01 = W_2d(0, 1);
    const double w11 = std::max(W_2d(1, 1), 1e-6);
    const double inv00 = 1.0 / w00;
    const double inv11 = 1.0 / w11;
    const double inv01 = -w01 * inv00 * inv11;
    Eigen::Matrix2d S2d;
    S2d(0, 0) = kRefVar * (inv00 * inv00 + inv01 * inv01);
    S2d(0, 1) = kRefVar * (inv01 * inv11);
    S2d(1, 0) = S2d(0, 1);
    S2d(1, 1) = kRefVar * (inv11 * inv11);

    const Eigen::Matrix<double, 2, 3> J_eff = Jp * R_to_target;
    const Eigen::Matrix2d S_tot = S2d + J_eff * cov3d_src * J_eff.transpose();
    const double a = S_tot(0, 0) / kRefVar;
    const double b = 0.5 * (S_tot(0, 1) + S_tot(1, 0)) / kRefVar;
    const double d = S_tot(1, 1) / kRefVar;
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(d) || a <= 1e-6 || d <= 1e-6) {
      M_out = scale_s * W_2d;
      return;
    }
    const double tr = a + d;
    const double diff = a - d;
    const double disc = std::hypot(diff, 2.0 * b);
    const double lamMax = std::clamp(0.5 * (tr + disc), 0.35, 36.0);
    const double lamMin = std::clamp(0.5 * (tr - disc), 0.35, 36.0);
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
    const double e00 = std::sqrt(std::max(ixx, 1e-6));
    const double e01 = ixy / e00;
    const double e11 = std::sqrt(std::max(iyy - e01 * e01, 1e-6));
    if (!std::isfinite(e00) || !std::isfinite(e01) || !std::isfinite(e11)) {
      M_out = scale_s * W_2d;
      return;
    }
    M_out(0, 0) = scale_s * e00;
    M_out(0, 1) = scale_s * e01;
    M_out(1, 0) = 0.0;
    M_out(1, 1) = scale_s * e11;
  }

  /// Mild near-object depth preference used in On-Object Mode (0.25 m -> 0.94, 0.50 m -> 0.81, 1.40 m -> 0.45).
  static double objectDepthWeight(double z_m) {
    if (!std::isfinite(z_m) || z_m <= 0.05) return 0.5;
    const double r = z_m / 0.70;
    return 1.0 / std::sqrt(1.0 + r * r);
  }

  /// Fast 64-D dot product (ARM64 NEON 4-accumulator FMA with scalar fallback on x86/host).
  static inline float dot64Fast(const float *a, const float *b) {
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    for (int c = 0; c < LOOP_DESC_DIM; c += 16) {
      s0 = vfmaq_f32(s0, vld1q_f32(a + c + 0),  vld1q_f32(b + c + 0));
      s1 = vfmaq_f32(s1, vld1q_f32(a + c + 4),  vld1q_f32(b + c + 4));
      s2 = vfmaq_f32(s2, vld1q_f32(a + c + 8),  vld1q_f32(b + c + 8));
      s3 = vfmaq_f32(s3, vld1q_f32(a + c + 12), vld1q_f32(b + c + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int c = 0; c < LOOP_DESC_DIM; c += 4) {
      s0 += a[c + 0] * b[c + 0];
      s1 += a[c + 1] * b[c + 1];
      s2 += a[c + 2] * b[c + 2];
      s3 += a[c + 3] * b[c + 3];
    }
    return (s0 + s1) + (s2 + s3);
#endif
  }

  /// Fast ARM64 NEON-accelerated (with scalar fallback) 64-D L2-normalized Mutual Nearest Neighbor
  /// descriptor matcher with symmetric cosine-distance Lowe ratio filtering (~0.5 ms on BIG core,
  /// zero HTP contention). Writes `[i0, j0, i1, j1, ...]` into `out_pairs`.
  static int matchMnn64Fast(
      const float *desc0, int n0,
      const float *desc1, int n1,
      int *out_pairs, int max_pairs,
      float min_dot = 0.78f, float max_ratio = 0.90f) {
    if (!desc0 || !desc1 || !out_pairs || n0 <= 0 || n1 <= 0 || max_pairs <= 0) return 0;
    const float ratio2 = max_ratio * max_ratio;
    std::vector<int> best01(static_cast<size_t>(n0), -1);
    std::vector<float> best01_d(static_cast<size_t>(n0), -2.0f);
    std::vector<int> best10(static_cast<size_t>(n1), -1);
    std::vector<float> best10_d1(static_cast<size_t>(n1), -2.0f);
    std::vector<float> best10_d2(static_cast<size_t>(n1), -2.0f);

    for (int i = 0; i < n0; ++i) {
      const float *a = desc0 + static_cast<size_t>(i) * LOOP_DESC_DIM;
      int b1 = -1;
      float d1 = -2.0f;
      float d2 = -2.0f;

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
        const float *b0_p = desc1 + static_cast<size_t>(j + 0) * LOOP_DESC_DIM;
        const float *b1_p = desc1 + static_cast<size_t>(j + 1) * LOOP_DESC_DIM;
        const float *b2_p = desc1 + static_cast<size_t>(j + 2) * LOOP_DESC_DIM;
        const float *b3_p = desc1 + static_cast<size_t>(j + 3) * LOOP_DESC_DIM;
#if defined(__aarch64__)
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        for (int c = 0; c < LOOP_DESC_DIM; c += 4) {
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
        for (int c = 0; c < LOOP_DESC_DIM; ++c) {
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
        const float *bp = desc1 + static_cast<size_t>(j) * LOOP_DESC_DIM;
        updatePair(j, dot64Fast(a, bp));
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
      // Symmetric reverse Lowe ratio test prevents repetitive features in desc0 matching one desc1.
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

  /// Recovers exact Brown-Conrady cam0 intrinsics `(fx, fy, cx, cy, k1, k2, p1, p2)` from the
  /// noiseless `(un -> kp)` pairs already carried by each keyframe (captures Ultrawide radial
  /// distortion & per-frame focus breathing with < 0.005 px error, without changing JNI).
  static bool inferCam0FromKeyframes(
      const VirtualAnchorKeyframe &kf,
      const VirtualAnchorKeyframe *other_kf,
      double fx_hint,
      OfflineGlobalRacoBa::Camera &out_cam,
      const OfflineGlobalRacoBa::Camera *hint_cam = nullptr) {
    auto collectSamples = [](const VirtualAnchorKeyframe &k,
                             std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> &dst) {
      const int n = std::min<int>({k.n_kp, static_cast<int>(k.kp.size() / 2), static_cast<int>(k.un.size() / 2)});
      for (int i = 0; i < n; ++i) {
        const double x = static_cast<double>(k.un[i * 2 + 0]);
        const double y = static_cast<double>(k.un[i * 2 + 1]);
        const double u = static_cast<double>(k.kp[i * 2 + 0]);
        const double v = static_cast<double>(k.kp[i * 2 + 1]);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(u) || !std::isfinite(v)) continue;
        if (x * x + y * y > 4.0) continue;
        dst.emplace_back(Eigen::Vector2d(x, y), Eigen::Vector2d(u, v));
      }
    };

    std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> kf_samples;
    kf_samples.reserve(static_cast<size_t>(std::max(0, kf.n_kp)));
    collectSamples(kf, kf_samples);

    const double fx_ref = (fx_hint > 10.0 && std::isfinite(fx_hint)) ? fx_hint : 432.0;
    auto evalMaxErr = [&](const OfflineGlobalRacoBa::Camera &c,
                          const std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> &samples) -> double {
      if (samples.empty()) return 1e9;
      if (!std::isfinite(c.fx) || !std::isfinite(c.fy) ||
          !std::isfinite(c.cx) || !std::isfinite(c.cy) ||
          c.fx < 0.60 * fx_ref || c.fx > 1.60 * fx_ref ||
          c.fy < 0.60 * fx_ref || c.fy > 1.60 * fx_ref ||
          c.cx < 20.0 || c.cx > 620.0 || c.cy < 20.0 || c.cy > 460.0 ||
          !std::isfinite(c.k1) || !std::isfinite(c.k2) ||
          !std::isfinite(c.p1) || !std::isfinite(c.p2) ||
          std::fabs(c.k1) > 1.5 || std::fabs(c.k2) > 1.5 ||
          std::fabs(c.p1) > 0.25 || std::fabs(c.p2) > 0.25) {
        return 1e9;
      }
      double max_e = 0.0;
      for (const auto &s : samples) {
        const Eigen::Vector2d uv = c.projectNormalized(s.first.x(), s.first.y());
        if (!uv.allFinite()) return 1e9;
        max_e = std::max(max_e, (uv - s.second).norm());
      }
      return max_e;
    };

    if (hint_cam && evalMaxErr(*hint_cam, kf_samples) <= 0.05) {
      out_cam = *hint_cam;
      return true;
    }

    auto tryFit = [](const std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> &samples,
                     bool with_dist,
                     OfflineGlobalRacoBa::Camera &cand) -> bool {
      if (static_cast<int>(samples.size()) < (with_dist ? 12 : 4)) return false;
      if (!with_dist) {
        Eigen::Matrix2d Hu = Eigen::Matrix2d::Zero(), Hv = Eigen::Matrix2d::Zero();
        Eigen::Vector2d gu = Eigen::Vector2d::Zero(), gv = Eigen::Vector2d::Zero();
        for (const auto &s : samples) {
          const Eigen::Vector2d pu(s.first.x(), 1.0);
          const Eigen::Vector2d pv(s.first.y(), 1.0);
          Hu.noalias() += pu * pu.transpose();
          gu.noalias() += pu * s.second.x();
          Hv.noalias() += pv * pv.transpose();
          gv.noalias() += pv * s.second.y();
        }
        Hu(0, 0) += 1e-12; Hu(1, 1) += 1e-12;
        Hv(0, 0) += 1e-12; Hv(1, 1) += 1e-12;
        const Eigen::Vector2d au = Hu.ldlt().solve(gu);
        const Eigen::Vector2d av = Hv.ldlt().solve(gv);
        if (!au.allFinite() || !av.allFinite()) return false;
        cand = OfflineGlobalRacoBa::Camera{};
        cand.fx = au(0); cand.cx = au(1);
        cand.fy = av(0); cand.cy = av(1);
        cand.width = 640; cand.height = 480;
        return true;
      }
      Eigen::Matrix<double, 6, 6> Hu = Eigen::Matrix<double, 6, 6>::Zero();
      Eigen::Matrix<double, 6, 6> Hv = Eigen::Matrix<double, 6, 6>::Zero();
      Eigen::Matrix<double, 6, 1> gu = Eigen::Matrix<double, 6, 1>::Zero();
      Eigen::Matrix<double, 6, 1> gv = Eigen::Matrix<double, 6, 1>::Zero();
      for (const auto &s : samples) {
        const double x = s.first.x(), y = s.first.y();
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        Eigen::Matrix<double, 6, 1> pu, pv;
        pu << x, x * r2, x * r4, 2.0 * x * y, r2 + 2.0 * x * x, 1.0;
        pv << y, y * r2, y * r4, r2 + 2.0 * y * y, 2.0 * x * y, 1.0;
        Hu.noalias() += pu * pu.transpose();
        gu.noalias() += pu * s.second.x();
        Hv.noalias() += pv * pv.transpose();
        gv.noalias() += pv * s.second.y();
      }
      Hu(0, 0) += 1e-12; Hu(5, 5) += 1e-12;
      Hv(0, 0) += 1e-12; Hv(5, 5) += 1e-12;
      for (int d = 1; d <= 4; ++d) {
        Hu(d, d) += 1e-9;
        Hv(d, d) += 1e-9;
      }
      const Eigen::Matrix<double, 6, 1> au = Hu.ldlt().solve(gu);
      const Eigen::Matrix<double, 6, 1> av = Hv.ldlt().solve(gv);
      if (!au.allFinite() || !av.allFinite()) return false;
      const double fx = au(0), cx = au(5);
      const double fy = av(0), cy = av(5);
      if (fx <= 10.0 || fy <= 10.0) return false;

      // Joint 4x4 solve for shared (k1, k2, p1, p2) across both u and v residuals.
      Eigen::Matrix4d Hd = Eigen::Matrix4d::Zero();
      Eigen::Vector4d gd = Eigen::Vector4d::Zero();
      for (const auto &s : samples) {
        const double x = s.first.x(), y = s.first.y();
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const double ru = (s.second.x() - cx) / fx - x;
        const double rv = (s.second.y() - cy) / fy - y;
        Eigen::Vector4d ju(x * r2, x * r4, 2.0 * x * y, r2 + 2.0 * x * x);
        Eigen::Vector4d jv(y * r2, y * r4, r2 + 2.0 * y * y, 2.0 * x * y);
        Hd.noalias() += ju * ju.transpose() + jv * jv.transpose();
        gd.noalias() += ju * ru + jv * rv;
      }
      for (int d = 0; d < 4; ++d) Hd(d, d) += 1e-10;
      const Eigen::Vector4d dist = Hd.ldlt().solve(gd);
      if (!dist.allFinite()) return false;

      cand = OfflineGlobalRacoBa::Camera{};
      cand.fx = fx; cand.fy = fy;
      cand.cx = cx; cand.cy = cy;
      cand.width = 640; cand.height = 480;
      cand.k1 = dist(0);
      cand.k2 = dist(1);
      cand.p1 = dist(2);
      cand.p2 = dist(3);
      return true;
    };

    OfflineGlobalRacoBa::Camera best_cam;
    double best_err = 1e9;
    auto consider = [&](const OfflineGlobalRacoBa::Camera &c) {
      const double e = evalMaxErr(c, kf_samples);
      if (e < best_err) {
        best_err = e;
        best_cam = c;
      }
    };

    OfflineGlobalRacoBa::Camera cand;
    if (tryFit(kf_samples, /*with_dist=*/true, cand)) consider(cand);
    if (best_err > 0.05 && other_kf) {
      std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> pooled = kf_samples;
      collectSamples(*other_kf, pooled);
      if (tryFit(pooled, /*with_dist=*/true, cand)) consider(cand);
    }
    if (best_err > 0.05) {
      if (tryFit(kf_samples, /*with_dist=*/false, cand)) consider(cand);
    }
    if (best_err <= 0.15) {
      out_cam = best_cam;
      return true;
    }
    if (hint_cam) {
      out_cam = *hint_cam;
      return true;
    }
    out_cam = OfflineGlobalRacoBa::Camera{};
    out_cam.fx = fx_ref;
    out_cam.fy = fx_ref;
    out_cam.cx = 320.0;
    out_cam.cy = 240.0;
    out_cam.width = 640;
    out_cam.height = 480;
    return false;
  }

  struct PendingLoopHit {
    int cur_kf = -1;
    int old_kf = -1;
    Drift6DoF implied_drift;
    LoopEdge6DoF edge;
  };

  struct LiveDriftSample {
    double ts = 0.0;
    Drift4DoF drift;
    Drift6DoF drift6;
  };

  struct LoopEventRecord {
    int old_kf = 0;
    int cur_kf = 0;
    double old_ts = 0.0;
    double cur_ts = 0.0;
    int inliers = 0;
    int roi_inliers = 0;
    int uw_zncc_inliers = 0;
    int wide_inliers = 0;
    int wide_cands = 0;
    float wide_scale = 0.0f;
    bool used_cpu_mnn = false;
    bool obj_mode = false;
    double reproj_px = 0.0;
    double grav_err_deg = 0.0;
    double implied_shift_mm = 0.0;
    double implied_yaw_deg = 0.0;
    double solved_shift_mm = 0.0;
    double solved_yaw_deg = 0.0;
  };

  struct LoopDiagStats {
    int checks_run = 0;
    int obj_mode_checks = 0;
    int obj_mode_accepted = 0;
    int cpu_mnn_hits = 0;
    int lg_hits = 0;
    int uw_zncc_hits = 0;
    int uw_zncc_rollbacks = 0;
    int rej_no_cand = 0;
    int rej_pairs = 0;
    int rej_p3d = 0;
    int rej_pnp_inl = 0;
    int rej_ratio = 0;
    int rej_span = 0;
    int rej_reproj = 0;
    int rej_grav = 0;
    int rej_physics = 0;
    int pending_queued = 0;
    int rej_consensus = 0;
    int accepted = 0;
  };

  struct LoopAttemptRecord {
    int old_kf = 0;
    int cur_kf = 0;
    int old_n3d_near = 0;
    int pairs = 0;
    int p3d = 0;
    int inliers = 0;
    int roi_inliers = 0;
    bool obj_mode = false;
    double reproj_px = 0.0;
    double grav_deg = 0.0;
    double imp_mm = 0.0;
    double imp_yaw_deg = 0.0;
    double path_m = 0.0;
    const char *reason = "";
  };

  struct RawMatchTrace {
    int old_kf = 0;
    int cur_kf = 0;
    std::vector<int32_t> pairs;  // packed [cur_kp_idx, old_kp_idx, ...]
  };

  /// Queries `/proc/meminfo` (`MemAvailable`, fallback `MemFree`) once at init to compute a
  /// generous full-luma RAM budget: `clamp(MemAvailable * 30%, 256 MB, 2560 MB)`.
  static size_t queryDynamicLumaRamBudgetBytes() {
    size_t mem_avail_kb = 0;
    size_t mem_free_kb = 0;
    if (FILE *fp = std::fopen("/proc/meminfo", "r")) {
      char line[256];
      while (std::fgets(line, sizeof(line), fp)) {
        unsigned long long val_kb = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &val_kb) == 1) {
          mem_avail_kb = static_cast<size_t>(val_kb);
          break;
        }
        if (mem_free_kb == 0 && std::sscanf(line, "MemFree: %llu kB", &val_kb) == 1) {
          mem_free_kb = static_cast<size_t>(val_kb);
        }
      }
      std::fclose(fp);
    }
    const size_t kb = (mem_avail_kb > 0) ? mem_avail_kb : mem_free_kb;
    if (kb == 0) return LOOP_DEFAULT_LUMA_RAM_BUDGET_BYTES;
    const size_t avail_bytes = kb * 1024ull;
    const size_t budget = avail_bytes / 2ull;
    return std::clamp(budget, LOOP_MIN_LUMA_RAM_BUDGET_BYTES, LOOP_MAX_LUMA_RAM_BUDGET_BYTES);
  }

  VioLoopCloser(LoopMatchFn match_fn, LoopReadyFn ready_fn, double fx_640)
      : match_fn_(match_fn),
        ready_fn_(ready_fn),
        fx_640_(std::max(120.0, fx_640)),
        luma_ram_budget_bytes_(queryDynamicLumaRamBudgetBytes()) {
    VLLOG("VioLoopCloser init: dynamic full-luma RAM budget = %zu MB",
          static_cast<size_t>(luma_ram_budget_bytes_ / (static_cast<size_t>(1024) * static_cast<size_t>(1024))));
    worker_ = std::thread([this] { workerLoop(); });
  }

  ~VioLoopCloser() {
    shutdown();
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(q_mtx_);
      if (stop_) return;
      stop_ = true;
    }
    q_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  void setEnabled(bool en) {
    enabled_.store(en, std::memory_order_relaxed);
  }

  /// Optional explicit canonical 640x480 Ultrawide (cam0) intrinsics (auto-inferred from KF pairs if unset).
  void setCam0Intrinsics(
      double fx, double fy, double cx, double cy, int width, int height,
      double k1 = 0.0, double k2 = 0.0, double p1 = 0.0, double p2 = 0.0) {
    std::lock_guard<std::mutex> lk(cam0_mtx_);
    if (fx > 10.0 && fy > 10.0 && std::isfinite(fx) && std::isfinite(fy)) {
      cam0_.fx = fx;
      cam0_.fy = fy;
      cam0_.cx = (cx > 1.0 && cx < double(width)) ? cx : 0.5 * double(width > 0 ? width : 640);
      cam0_.cy = (cy > 1.0 && cy < double(height)) ? cy : 0.5 * double(height > 0 ? height : 480);
      cam0_.width = width > 0 ? width : 640;
      cam0_.height = height > 0 ? height : 480;
      cam0_.k1 = std::isfinite(k1) ? k1 : 0.0;
      cam0_.k2 = std::isfinite(k2) ? k2 : 0.0;
      cam0_.p1 = std::isfinite(p1) ? p1 : 0.0;
      cam0_.p2 = std::isfinite(p2) ? p2 : 0.0;
      has_cam0_ = true;
    } else {
      has_cam0_ = false;
    }
  }

  /// Thread-safe snapshot of loop-closure diagnostic & matcher telemetry counters.
  LoopDiagStats getDiagStats() const {
    std::lock_guard<std::mutex> lk(map_mtx_);
    return diag_;
  }

  /// Configures canonical 640x480 Wide (cam1) intrinsics for Dual-Camera Stereo loop refinement.
  void setCam1Intrinsics(
      double fx, double fy, double cx, double cy, int width, int height,
      double k1 = 0.0, double k2 = 0.0, double p1 = 0.0, double p2 = 0.0) {
    std::lock_guard<std::mutex> lk(cam1_mtx_);
    if (fx > 10.0 && fy > 10.0 && std::isfinite(fx) && std::isfinite(fy)) {
      cam1_.fx = fx;
      cam1_.fy = fy;
      cam1_.cx = (cx > 1.0 && cx < double(width)) ? cx : 0.5 * double(width > 0 ? width : 640);
      cam1_.cy = (cy > 1.0 && cy < double(height)) ? cy : 0.5 * double(height > 0 ? height : 480);
      cam1_.width = width > 0 ? width : 640;
      cam1_.height = height > 0 ? height : 480;
      cam1_.k1 = std::isfinite(k1) ? k1 : 0.0;
      cam1_.k2 = std::isfinite(k2) ? k2 : 0.0;
      cam1_.p1 = std::isfinite(p1) ? p1 : 0.0;
      cam1_.p2 = std::isfinite(p2) ? p2 : 0.0;
      has_cam1_ = true;
    } else {
      has_cam1_ = false;
    }
  }

  bool isEnabled() const {
    return enabled_.load(std::memory_order_relaxed);
  }

  uint64_t resetGen() const {
    return reset_gen_.load(std::memory_order_acquire);
  }

  void reset() {
    // Advance monotonic generation first so any in-flight worker inference from the previous scan
    // is silently discarded and can never corrupt or wipe the newly started scan's keyframes.
    reset_gen_.fetch_add(1, std::memory_order_acq_rel);
    ba_gen_.fetch_add(1, std::memory_order_acq_rel);
    {
      std::lock_guard<std::mutex> qlk(q_mtx_);
      pending_.clear();
    }
    {
      std::lock_guard<std::mutex> mlk(map_mtx_);
      keyframes_.clear();
      graph_nodes_.clear();
      loop_edges_.clear();
      loop_events_.clear();
      cum_dist_m_.clear();
      cum_rot_deg_.clear();
      pending_loops_.clear();
      diag_ = LoopDiagStats{};
      attempt_log_.clear();
      match_traces_.clear();
      last_loop_kf_idx_ = -100;
      patch_kf_count_ = 0;
      luma_ram_bytes_ = 0;
      prescan_world_anchors_.clear();
    }
    prescan_anchors_gen_.fetch_add(1, std::memory_order_acq_rel);
    {
      std::lock_guard<std::mutex> slk(snap_mtx_);
      has_last_snap_ = false;
      last_snap_ts_ = -1.0;
      stationary_retry_used_ = false;
      blur_defer_cnt_ = 0;
    }
    {
      std::lock_guard<std::mutex> dlk(drift_mtx_);
      target_drift6_ = Drift6DoF{};
      smooth_drift6_ = Drift6DoF{};
      has_loop_ = false;
      live_drift_log_.clear();
    }
    loop_count_.store(0, std::memory_order_relaxed);
    kf_count_.store(0, std::memory_order_relaxed);
    wide_kf_count_.store(0, std::memory_order_relaxed);
    locked_kf_count_.store(0, std::memory_order_relaxed);
    locked_pt_count_.store(0, std::memory_order_relaxed);
    last_wide_scale_.store(0.0f, std::memory_order_relaxed);
    last_loop_kf_atomic_.store(-100, std::memory_order_relaxed);
    last_inliers_.store(0, std::memory_order_relaxed);
    last_drift_mm_.store(0.0f, std::memory_order_relaxed);
    last_drift_yaw_deg_.store(0.0f, std::memory_order_relaxed);
    last_loop_search_cum_dist_ = -1.0;
    last_loop_search_cum_rot_ = -1.0;
    last_loop_search_ts_ = -1.0;
  }

  /// Dynamically configure keyframe capture spacing (unlimited KF capacity).
  void setSnapshotSpacing(double dist_m, double angle_deg, double heartbeat_sec) {
    const double dm = std::isfinite(dist_m) ? std::clamp(dist_m, 0.001, 0.250) : SNAPSHOT_DIST_M;
    const double ad = std::isfinite(angle_deg) ? std::clamp(angle_deg, 0.25, 30.0) : SNAPSHOT_ANGLE_DEG;
    const double hb = std::isfinite(heartbeat_sec) ? std::clamp(heartbeat_sec, 0.05, 5.0) : 0.80;
    snap_dist_m_.store(dm, std::memory_order_relaxed);
    snap_angle_deg_.store(ad, std::memory_order_relaxed);
    snap_heartbeat_sec_.store(hb, std::memory_order_relaxed);
  }

  /// Fast O(1) check on VIO thread whether this frame crossed the configured keyframe spacing gate.
  /// Zero artificial keyframe count cap: captures continuously across multi-minute / 20+ minute scans.
  /// Includes 1-3 frame high-omega blur deferral (`omega_radps > 1.8 rad/s`, max 3 frames) so
  /// `wide_luma` isn't permanently dropped mid-pan when the camera settles 1-2 frames later.
  bool shouldSnapshot(const Eigen::Vector3d &p_CinW, const Eigen::Matrix3d &R_WC,
                      double ts = -1.0, double omega_radps = 0.0) const {
    if (!enabled_.load(std::memory_order_relaxed)) return false;
    const int nkf = kf_count_.load(std::memory_order_relaxed);
    const double req_dist_m = snap_dist_m_.load(std::memory_order_relaxed);
    const double req_ang_deg = snap_angle_deg_.load(std::memory_order_relaxed);
    const double req_hb_sec = snap_heartbeat_sec_.load(std::memory_order_relaxed);
    const double hb_min_dist = std::min(0.008, 0.35 * req_dist_m);
    const double hb_min_ang = std::min(1.5, 0.35 * req_ang_deg);
    std::lock_guard<std::mutex> slk(snap_mtx_);
    if (!has_last_snap_) {
      blur_defer_cnt_ = 0;
      return true;
    }
    bool want_snap = false;
    const double dist = (p_CinW - last_snap_p_).norm();
    if (dist >= req_dist_m) {
      want_snap = true;
    } else {
      const double tr = (last_snap_R_.transpose() * R_WC).trace();
      const double cos_ang = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
      const double ang_deg = std::acos(cos_ang) * (180.0 / M_PI);
      if (ang_deg >= req_ang_deg) {
        want_snap = true;
      } else if (ts > 0.0 && last_snap_ts_ > 0.0 &&
                 (ts - last_snap_ts_) >= req_hb_sec &&
                 (dist >= hb_min_dist || ang_deg >= hb_min_ang)) {
        want_snap = true;
      } else if (!stationary_retry_used_ &&
                 ts > 0.0 && last_snap_ts_ > 0.0 &&
                 (ts - last_snap_ts_) >= STATIONARY_RETRY_SEC &&
                 nkf >= OBJ_MIN_LOOP_KF_GAP &&
                 last_loop_kf_atomic_.load(std::memory_order_relaxed) < (nkf - 1)) {
        want_snap = true;
      }
    }
    if (!want_snap) {
      blur_defer_cnt_ = 0;
      return false;
    }
    constexpr double kBlurDeferOmegaRadps = 1.8;
    constexpr int kMaxBlurDeferFrames = 3;
    if (std::isfinite(omega_radps) && omega_radps > kBlurDeferOmegaRadps &&
        blur_defer_cnt_ < kMaxBlurDeferFrames) {
      ++blur_defer_cnt_;
      return false;
    }
    blur_defer_cnt_ = 0;
    return true;
  }

  /// Lock-free telemetry of how many captured keyframes carry Wide patches and at what scale.
  void getWideStats(int &out_wide_kfs, int &out_total_kfs, float &out_scale) const {
    out_wide_kfs = wide_kf_count_.load(std::memory_order_relaxed);
    out_total_kfs = kf_count_.load(std::memory_order_relaxed);
    out_scale = last_wide_scale_.load(std::memory_order_relaxed);
  }

  /// Fast O(1) predictive gate on `vio-vis` / camera thread so the 1920x1440 Wide luma buffer
  /// (~2.76 MB) is pre-staged whenever approaching the configured keyframe threshold.
  bool isNearSnapshot(const Eigen::Vector3d &p_CinW, const Eigen::Matrix3d &R_WC, double ts = -1.0) const {
    if (!enabled_.load(std::memory_order_relaxed)) return false;
    const int nkf = kf_count_.load(std::memory_order_relaxed);
    const double req_dist_m = snap_dist_m_.load(std::memory_order_relaxed);
    const double req_ang_deg = snap_angle_deg_.load(std::memory_order_relaxed);
    const double req_hb_sec = snap_heartbeat_sec_.load(std::memory_order_relaxed);
    const double hb_min_dist = std::min(0.006, 0.25 * req_dist_m);
    const double hb_min_ang = std::min(1.1, 0.25 * req_ang_deg);
    std::lock_guard<std::mutex> slk(snap_mtx_);
    if (!has_last_snap_ || blur_defer_cnt_ > 0) return true;
    const double dist = (p_CinW - last_snap_p_).norm();
    if (dist >= 0.60 * req_dist_m) return true;
    const double tr = (last_snap_R_.transpose() * R_WC).trace();
    const double cos_ang = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
    const double ang_deg = std::acos(cos_ang) * (180.0 / M_PI);
    if (ang_deg >= 0.60 * req_ang_deg) return true;
    if (ts > 0.0 && last_snap_ts_ > 0.0 &&
        (ts - last_snap_ts_) >= 0.80 * req_hb_sec &&
        (dist >= hb_min_dist || ang_deg >= hb_min_ang)) {
      return true;
    }
    if (!stationary_retry_used_ &&
        ts > 0.0 && last_snap_ts_ > 0.0 &&
        (ts - last_snap_ts_) >= 0.80 * STATIONARY_RETRY_SEC &&
        nkf >= OBJ_MIN_LOOP_KF_GAP &&
        last_loop_kf_atomic_.load(std::memory_order_relaxed) < (nkf - 1)) {
      return true;
    }
    return false;
  }

  /// Submit a newly constructed virtual-anchor keyframe (non-blocking lossless push to background worker).
  void submitKeyframe(VirtualAnchorKeyframe &&kf) {
    if (!enabled_.load(std::memory_order_relaxed)) return;
    if (kf.n_3d < MIN_3D_ANCHORS_FOR_KF || kf.n_kp < MIN_3D_ANCHORS_FOR_KF) return;
    const uint64_t g = reset_gen_.load(std::memory_order_acquire);
    kf.gen = g;
    const double req_dist_m = snap_dist_m_.load(std::memory_order_relaxed);
    const double req_ang_deg = snap_angle_deg_.load(std::memory_order_relaxed);
    const double req_hb_sec = snap_heartbeat_sec_.load(std::memory_order_relaxed);
    const double hb_min_dist = std::min(0.008, 0.35 * req_dist_m);
    const double hb_min_ang = std::min(1.5, 0.35 * req_ang_deg);
    {
      std::lock_guard<std::mutex> slk(snap_mtx_);
      bool moved = !has_last_snap_;
      bool heartbeat_moved = false;
      if (has_last_snap_) {
        const double dist = (kf.p_CinW_vio - last_snap_p_).norm();
        const double tr = (last_snap_R_.transpose() * kf.R_WC_vio).trace();
        const double cos_ang = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
        const double ang_deg = std::acos(cos_ang) * (180.0 / M_PI);
        moved = (dist >= req_dist_m) || (ang_deg >= req_ang_deg);
        heartbeat_moved = (kf.ts > 0.0 && last_snap_ts_ > 0.0 &&
                           (kf.ts - last_snap_ts_) >= req_hb_sec &&
                           (dist >= hb_min_dist || ang_deg >= hb_min_ang));
      }
      if (moved || heartbeat_moved) {
        last_snap_p_ = kf.p_CinW_vio;
        last_snap_R_ = kf.R_WC_vio;
        has_last_snap_ = true;
        stationary_retry_used_ = false;
      } else {
        stationary_retry_used_ = true;
      }
      last_snap_ts_ = kf.ts;
      blur_defer_cnt_ = 0;
    }
    kf.live_drift6_at_capture = peekSmoothDrift6DoF();
    kf.live_drift_at_capture = kf.live_drift6_at_capture.to4DoF();
    kf.computeGlobalDesc();

    {
      std::lock_guard<std::mutex> lk(q_mtx_);
      if (reset_gen_.load(std::memory_order_acquire) != g) return;
      pending_.push_back(std::move(kf));
    }
    q_cv_.notify_one();
  }

  /// Read current live smooth 6-DoF drift without advancing EMA (used when tagging snapshots & display align).
  Drift6DoF peekSmoothDrift6DoF() const {
    std::lock_guard<std::mutex> lk(drift_mtx_);
    return has_loop_ ? smooth_drift6_ : Drift6DoF{};
  }

  /// Smoothly advance live 6-DoF drift toward the latest 6-DoF pose-graph solution via exact
  /// SO(3) geodesic SLERP / exponential interpolation and log exact live ramp transitions.
  Drift6DoF currentSmoothDrift6DoF(double ts = -1.0) {
    std::lock_guard<std::mutex> lk(drift_mtx_);
    if (!has_loop_) return Drift6DoF{};
    // Smooth blend (alpha = 0.22) keeps live preview silky-smooth while pulling locked boxes back in ~0.25 s.
    constexpr double alpha = 0.22;
    const Drift6DoF prev = smooth_drift6_;
    smooth_drift6_ = Drift6DoF::interpolate(smooth_drift6_, target_drift6_, alpha);
    const double d_t_tgt = (smooth_drift6_.t - target_drift6_.t).norm();
    const double d_rot_tgt =
        Drift6DoF::logSO3(smooth_drift6_.R_corr * target_drift6_.R_corr.transpose()).norm();
    const bool snapped_exact = (d_t_tgt < 2e-5 && d_rot_tgt < 3.5e-5);
    if (snapped_exact) {
      smooth_drift6_ = target_drift6_;
    }
    if (ts > 0.0) {
      const bool first = live_drift_log_.empty();
      const double d_t_log = first
          ? 1.0
          : (smooth_drift6_.t - live_drift_log_.back().drift6.t).norm();
      const double d_rot_log = first
          ? 1.0
          : Drift6DoF::logSO3(smooth_drift6_.R_corr * live_drift_log_.back().drift6.R_corr.transpose()).norm();
      const bool settled_tail = !first && snapped_exact &&
          (d_t_log >= 1e-6 || d_rot_log >= 1e-6);
      const bool moved = first || d_t_log >= 0.0003 || d_rot_log >= 0.0005 || settled_tail;
      if (moved) {
        if (first) {
          live_drift_log_.push_back({ts - 1e-4, Drift4DoF{}, Drift6DoF{}});
        } else if (ts - live_drift_log_.back().ts > 0.025) {
          // Hold the prior plateau flat right up to the moment the next ramp starts.
          live_drift_log_.push_back({ts - 1e-4, prev.to4DoF(), prev});
        }
        if (live_drift_log_.empty() || ts >= live_drift_log_.back().ts) {
          live_drift_log_.push_back({ts, smooth_drift6_.to4DoF(), smooth_drift6_});
        }
      }
    }
    return smooth_drift6_;
  }

  /// Read current live smooth drift projected to 4-DoF without advancing EMA (backward compatibility).
  Drift4DoF peekSmoothDrift() const {
    return peekSmoothDrift6DoF().to4DoF();
  }

  /// Smoothly advance live drift and return 4-DoF projection (backward compatibility).
  Drift4DoF currentSmoothDrift(double ts = -1.0) {
    return currentSmoothDrift6DoF(ts).to4DoF();
  }

  void getStatus(float out6[6]) const {
    out6[0] = enabled_.load(std::memory_order_relaxed) ? 1.0f : 0.0f;
    out6[1] = (float)kf_count_.load(std::memory_order_relaxed);
    out6[2] = (float)loop_count_.load(std::memory_order_relaxed);
    out6[3] = (float)last_inliers_.load(std::memory_order_relaxed);
    out6[4] = last_drift_mm_.load(std::memory_order_relaxed);
    out6[5] = last_drift_yaw_deg_.load(std::memory_order_relaxed);
  }

  int fixedAnchorCount() const {
    return locked_kf_count_.load(std::memory_order_acquire);
  }

  int lockedAnchorPointCount() const {
    return locked_pt_count_.load(std::memory_order_acquire);
  }

  /// Pre-Scan BA locked world landmark snapshot expressed in the lock-time raw VIO world frame
  /// (consumed by `vio_backend_worker.cpp` to wire `FastSchurLmSolver::addSplatFactor`).
  struct LockedWorldAnchor {
    Eigen::Vector3d p_w_vio = Eigen::Vector3d::Zero();
    double sigma_m = 0.005;
    std::array<float, LOOP_DESC_DIM> desc{};
  };

  uint64_t preScanLockedAnchorsGen() const {
    return prescan_anchors_gen_.load(std::memory_order_acquire);
  }

  bool copyPreScanLockedAnchors(uint64_t &out_gen, std::vector<LockedWorldAnchor> &out) const {
    std::lock_guard<std::mutex> lk(map_mtx_);
    out_gen = prescan_anchors_gen_.load(std::memory_order_acquire);
    out = prescan_world_anchors_;
    return !out.empty();
  }

  size_t lumaRamBudgetBytes() const {
    std::lock_guard<std::mutex> lk(map_mtx_);
    return luma_ram_budget_bytes_;
  }

  size_t lumaRamUsedBytes() const {
    std::lock_guard<std::mutex> lk(map_mtx_);
    return luma_ram_bytes_;
  }

#ifdef VIO_LOOP_HOST_CLOSER
  /// Synchronous entry point for deterministic x86-64 host unit tests.
  void processKeyframeSyncForTest(VirtualAnchorKeyframe &&kf, bool skip_loop_search = false) {
    kf.gen = reset_gen_.load(std::memory_order_acquire);
    kf.live_drift6_at_capture = peekSmoothDrift6DoF();
    kf.live_drift_at_capture = kf.live_drift6_at_capture.to4DoF();
    kf.computeGlobalDesc();
    processKeyframe(std::move(kf), skip_loop_search);
  }

  void setGpuLaserOffloadForTest(bool en) {
    host_gpu_laser_offload_.store(en, std::memory_order_relaxed);
  }

  void setLumaRamBudgetForTest(size_t budget_bytes) {
    std::lock_guard<std::mutex> lk(map_mtx_);
    luma_ram_budget_bytes_ = budget_bytes;
  }

  std::vector<PoseGraphNode4DoF> graphNodesSnapshotForTest() const {
    std::lock_guard<std::mutex> lk(map_mtx_);
    std::vector<PoseGraphNode4DoF> out;
    out.reserve(graph_nodes_.size());
    for (const auto &n : graph_nodes_) out.push_back(n.to4DoF());
    return out;
  }

  std::vector<PoseGraphNode6DoF> graphNodes6SnapshotForTest() const {
    std::lock_guard<std::mutex> lk(map_mtx_);
    return graph_nodes_;
  }

  std::vector<LoopEdge4DoF> loopEdgesSnapshotForTest() const {
    std::lock_guard<std::mutex> lk(map_mtx_);
    std::vector<LoopEdge4DoF> out;
    out.reserve(loop_edges_.size());
    for (const auto &e : loop_edges_) {
      LoopEdge4DoF e4;
      e4.from_idx = e.from_idx;
      e4.to_idx = e.to_idx;
      e4.weight = e.weight;
      e4.inliers = e.inliers;
      if (e.from_idx >= 0 && e.from_idx < static_cast<int>(graph_nodes_.size()) &&
          e.to_idx >= 0 && e.to_idx < static_cast<int>(graph_nodes_.size())) {
        const auto &ni = graph_nodes_[static_cast<size_t>(e.from_idx)];
        const auto &nj = graph_nodes_[static_cast<size_t>(e.to_idx)];
        e4.dp_local = ni.R_vio * e.t_rel;
        e4.dyaw = Drift4DoF::relativeYawZ(ni.R_vio * e.R_rel, nj.R_vio);
      }
      out.push_back(e4);
    }
    return out;
  }

  std::vector<LoopEdge6DoF> loopEdges6SnapshotForTest() const {
    std::lock_guard<std::mutex> lk(map_mtx_);
    return loop_edges_;
  }

  void injectLoopEdgeForTest(const LoopEdge4DoF &edge) {
    std::lock_guard<std::mutex> lk(map_mtx_);
    if (edge.from_idx >= 0 && edge.from_idx < static_cast<int>(graph_nodes_.size()) &&
        edge.to_idx >= 0 && edge.to_idx < static_cast<int>(graph_nodes_.size())) {
      loop_edges_.push_back(LoopEdge6DoF::from4DoF(
          edge, graph_nodes_[static_cast<size_t>(edge.from_idx)],
          graph_nodes_[static_cast<size_t>(edge.to_idx)]));
    }
  }

  void injectLoopEdge6ForTest(const LoopEdge6DoF &edge) {
    std::lock_guard<std::mutex> lk(map_mtx_);
    loop_edges_.push_back(edge);
  }

  bool solvePoseGraphForTest(bool update_live_target = true) {
    Drift6DoF latest6;
    bool ok = false;
    {
      std::lock_guard<std::mutex> lk(map_mtx_);
      ok = PoseGraph6DoF::solve(graph_nodes_, loop_edges_, 25);
      if (ok && !graph_nodes_.empty()) {
        latest6 = graph_nodes_.back().finalDrift6DoF();
      }
    }
    if (ok && update_live_target) {
      std::lock_guard<std::mutex> dlk(drift_mtx_);
      target_drift6_ = latest6;
      has_loop_ = true;
    }
    return ok;
  }

  int countFullLumaKfsForTest() const {
    std::lock_guard<std::mutex> lk(map_mtx_);
    int cnt = 0;
    for (const auto &kf : keyframes_) {
      if (kf.fullLumaBytes() > 0) ++cnt;
    }
    return cnt;
  }
#endif

  static Drift4DoF interpDriftSamples(const std::vector<LiveDriftSample> &s, double ts, bool zeroBeforeFirst) {
    if (s.empty()) return Drift4DoF{};
    if (ts <= s.front().ts) return zeroBeforeFirst ? Drift4DoF{} : s.front().drift;
    if (ts >= s.back().ts) return s.back().drift;
    size_t lo = 0, hi = s.size() - 1;
    while (lo + 1 < hi) {
      const size_t mid = (lo + hi) >> 1;
      if (s[mid].ts <= ts) lo = mid; else hi = mid;
    }
    const auto &a = s[lo];
    const auto &b = s[hi];
    const double span = b.ts - a.ts;
    if (span <= 1e-9) return a.drift;
    const double u = std::clamp((ts - a.ts) / span, 0.0, 1.0);
    Drift4DoF out;
    out.yaw = Drift4DoF::wrapAngle(a.drift.yaw + u * Drift4DoF::wrapAngle(b.drift.yaw - a.drift.yaw));
    out.t = a.drift.t + u * (b.drift.t - a.drift.t);
    return out;
  }

  static Drift6DoF interpDrift6Samples(const std::vector<LiveDriftSample> &s, double ts, bool zeroBeforeFirst) {
    if (s.empty()) return Drift6DoF{};
    if (ts <= s.front().ts) return zeroBeforeFirst ? Drift6DoF{} : s.front().drift6;
    if (ts >= s.back().ts) return s.back().drift6;
    size_t lo = 0, hi = s.size() - 1;
    while (lo + 1 < hi) {
      const size_t mid = (lo + hi) >> 1;
      if (s[mid].ts <= ts) lo = mid; else hi = mid;
    }
    const auto &a = s[lo];
    const auto &b = s[hi];
    const double span = b.ts - a.ts;
    if (span <= 1e-9) return a.drift6;
    const double u = std::clamp((ts - a.ts) / span, 0.0, 1.0);
    return Drift6DoF::interpolate(a.drift6, b.drift6, u);
  }

  static Eigen::Vector3d interpPosSamples(
      const std::vector<std::pair<double, Eigen::Vector3d>> &s, double ts) {
    if (s.empty()) return Eigen::Vector3d::Zero();
    if (ts <= s.front().first) return s.front().second;
    if (ts >= s.back().first) return s.back().second;
    size_t lo = 0, hi = s.size() - 1;
    while (lo + 1 < hi) {
      const size_t mid = (lo + hi) >> 1;
      if (s[mid].first <= ts) lo = mid; else hi = mid;
    }
    const double span = s[hi].first - s[lo].first;
    if (span <= 1e-9) return s[lo].second;
    const double u = std::clamp((ts - s[lo].first) / span, 0.0, 1.0);
    return s[lo].second + u * (s[hi].second - s[lo].second);
  }

  /// Export per-knot residual 4-DoF corrections [ts, dyaw, dtx, dty, dtz] (5 doubles/knot, exact
  /// format expected by `VioLoopTrajectoryPolisher.parseDeltas`) covering BOTH every pose-graph
  /// keyframe AND every live-drift EMA ramp timestamp. Pivot-compensated at the camera position so
  /// 6-DoF roll/pitch corrections introduce zero lever-arm translation artifact in 4-DoF knots.
  std::vector<double> exportPoseGraphDeltas() {
    std::vector<LiveDriftSample> final_knots;
    std::vector<std::pair<double, Eigen::Vector3d>> pivot_knots;
    {
      std::lock_guard<std::mutex> lk(map_mtx_);
      bool has_fixed_anchor = false;
      for (const auto &node : graph_nodes_) {
        if (node.is_fixed_anchor) {
          has_fixed_anchor = true;
          break;
        }
      }
      if ((loop_edges_.empty() && !has_fixed_anchor) || graph_nodes_.size() < 2) return {};
      final_knots.reserve(graph_nodes_.size());
      pivot_knots.reserve(graph_nodes_.size());
      for (size_t i = 0; i < graph_nodes_.size(); ++i) {
        const auto &node = graph_nodes_[i];
        final_knots.push_back({node.ts, node.finalDrift(), node.finalDrift6DoF()});
        const Eigen::Vector3d &p_piv = (i < keyframes_.size()) ? keyframes_[i].p_CinW_vio : node.p_vio;
        pivot_knots.emplace_back(node.ts, p_piv);
      }
    }
    std::vector<LiveDriftSample> live_log;
    {
      std::lock_guard<std::mutex> dlk(drift_mtx_);
      live_log = live_drift_log_;
    }

    std::vector<double> all_ts;
    all_ts.reserve(final_knots.size() + live_log.size());
    for (const auto &k : final_knots) all_ts.push_back(k.ts);
    for (const auto &s : live_log) all_ts.push_back(s.ts);
    std::sort(all_ts.begin(), all_ts.end());

    std::vector<double> uniq_ts;
    uniq_ts.reserve(all_ts.size());
    for (double t : all_ts) {
      if (uniq_ts.empty() || (t - uniq_ts.back()) >= 1e-5) {
        uniq_ts.push_back(t);
      }
    }

    std::vector<double> out;
    out.reserve(uniq_ts.size() * 5);
    for (double ts : uniq_ts) {
      const Drift6DoF final_d6 = interpDrift6Samples(final_knots, ts, /*zeroBeforeFirst=*/false);
      const Drift6DoF live_d6 = interpDrift6Samples(live_log, ts, /*zeroBeforeFirst=*/true);
      const Drift6DoF res6 = final_d6.compose(live_d6.inverse());
      const double dyaw = Drift6DoF::extractYawZ(res6.R_corr);
      const Eigen::Vector3d p_piv = interpPosSamples(pivot_knots, ts);
      const Eigen::Vector3d p_rec = live_d6.R_corr * p_piv + live_d6.t;
      const Eigen::Vector3d p_opt = final_d6.R_corr * p_piv + final_d6.t;
      const Eigen::Vector3d dt = p_opt - Drift4DoF::rotZ(dyaw) * p_rec;
      out.push_back(ts);
      out.push_back(dyaw);
      out.push_back(dt.x());
      out.push_back(dt.y());
      out.push_back(dt.z());
    }
    return out;
  }

  /// Export per-knot full 6-DoF SE(3) residual corrections [ts, qw, qx, qy, qz, dtx, dty, dtz]
  /// (8 doubles/knot, matching `VioLoopTrajectoryPolisher.parseDeltas6DoF`).
  std::vector<double> exportPoseGraphDeltas6DoF() {
    std::vector<LiveDriftSample> final_knots;
    {
      std::lock_guard<std::mutex> lk(map_mtx_);
      bool has_fixed_anchor = false;
      for (const auto &node : graph_nodes_) {
        if (node.is_fixed_anchor) {
          has_fixed_anchor = true;
          break;
        }
      }
      if ((loop_edges_.empty() && !has_fixed_anchor) || graph_nodes_.size() < 2) return {};
      final_knots.reserve(graph_nodes_.size());
      for (const auto &node : graph_nodes_) {
        final_knots.push_back({node.ts, node.finalDrift(), node.finalDrift6DoF()});
      }
    }
    std::vector<LiveDriftSample> live_log;
    {
      std::lock_guard<std::mutex> dlk(drift_mtx_);
      live_log = live_drift_log_;
    }

    std::vector<double> all_ts;
    all_ts.reserve(final_knots.size() + live_log.size());
    for (const auto &k : final_knots) all_ts.push_back(k.ts);
    for (const auto &s : live_log) all_ts.push_back(s.ts);
    std::sort(all_ts.begin(), all_ts.end());

    std::vector<double> uniq_ts;
    uniq_ts.reserve(all_ts.size());
    for (double t : all_ts) {
      if (uniq_ts.empty() || (t - uniq_ts.back()) >= 1e-5) {
        uniq_ts.push_back(t);
      }
    }

    std::vector<double> out;
    out.reserve(uniq_ts.size() * 8);
    for (double ts : uniq_ts) {
      const Drift6DoF final_d6 = interpDrift6Samples(final_knots, ts, /*zeroBeforeFirst=*/false);
      const Drift6DoF live_d6 = interpDrift6Samples(live_log, ts, /*zeroBeforeFirst=*/true);
      const Drift6DoF res6 = final_d6.compose(live_d6.inverse());
      Eigen::Quaterniond q_res(res6.R_corr);
      q_res.normalize();
      if (q_res.w() < 0.0) q_res.coeffs() = -q_res.coeffs();
      out.push_back(ts);
      out.push_back(q_res.w());
      out.push_back(q_res.x());
      out.push_back(q_res.y());
      out.push_back(q_res.z());
      out.push_back(res6.t.x());
      out.push_back(res6.t.y());
      out.push_back(res6.t.z());
    }
    return out;
  }

  /// Atomically copies the captured RaCo-C + XFeat keyframes, 4-DoF pose-graph starting poses,
  /// and live-drift EMA ramp timestamps into a self-contained `OfflineGlobalRacoBa::Snapshot`
  /// so VIO can tear down immediately while 6-DoF Global BA solves on the export background thread.
  std::unique_ptr<OfflineGlobalRacoBa::Snapshot> exportGlobalBaSnapshot(
      double fx, double fy, double cx, double cy, int width, int height,
      double k1 = 0.0, double k2 = 0.0, double p1 = 0.0, double p2 = 0.0,
      bool has_cam1 = false,
      double c1_fx = 0.0, double c1_fy = 0.0, double c1_cx = 0.0, double c1_cy = 0.0,
      double c1_k1 = 0.0, double c1_k2 = 0.0, double c1_p1 = 0.0, double c1_p2 = 0.0) {
    auto snap = std::make_unique<OfflineGlobalRacoBa::Snapshot>();
    snap->cam.fx = fx > 10.0 ? fx : fx_640_;
    snap->cam.fy = fy > 10.0 ? fy : fx_640_;
    snap->cam.cx = (cx > 1.0 && cx < double(width)) ? cx : 0.5 * double(width);
    snap->cam.cy = (cy > 1.0 && cy < double(height)) ? cy : 0.5 * double(height);
    snap->cam.width = width > 0 ? width : 640;
    snap->cam.height = height > 0 ? height : 480;
    snap->cam.k1 = std::isfinite(k1) ? k1 : 0.0;
    snap->cam.k2 = std::isfinite(k2) ? k2 : 0.0;
    snap->cam.p1 = std::isfinite(p1) ? p1 : 0.0;
    snap->cam.p2 = std::isfinite(p2) ? p2 : 0.0;
    if (has_cam1 && c1_fx > 10.0 && c1_fy > 10.0 && std::isfinite(c1_fx) && std::isfinite(c1_fy)) {
      snap->has_cam1 = true;
      snap->cam1.fx = c1_fx;
      snap->cam1.fy = c1_fy;
      snap->cam1.cx = (c1_cx > 1.0 && c1_cx < double(snap->cam.width)) ? c1_cx : 0.5 * double(snap->cam.width);
      snap->cam1.cy = (c1_cy > 1.0 && c1_cy < double(snap->cam.height)) ? c1_cy : 0.5 * double(snap->cam.height);
      snap->cam1.width = snap->cam.width;
      snap->cam1.height = snap->cam.height;
      snap->cam1.k1 = std::isfinite(c1_k1) ? c1_k1 : 0.0;
      snap->cam1.k2 = std::isfinite(c1_k2) ? c1_k2 : 0.0;
      snap->cam1.p1 = std::isfinite(c1_p1) ? c1_p1 : 0.0;
      snap->cam1.p2 = std::isfinite(c1_p2) ? c1_p2 : 0.0;
    } else {
      std::lock_guard<std::mutex> clk(cam1_mtx_);
      if (has_cam1_) {
        snap->has_cam1 = true;
        snap->cam1 = cam1_;
      }
    }

    {
      std::lock_guard<std::mutex> lk(map_mtx_);
      const size_t n = std::min(keyframes_.size(), graph_nodes_.size());
      if (n < 6) return nullptr;
      snap->kfs.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        const auto &src = keyframes_[i];
        const auto &node = graph_nodes_[i];
        OfflineGlobalRacoBa::Keyframe dst;
        dst.ts = src.ts;
        dst.R_WC_vio = src.R_WC_vio;
        dst.p_CinW_vio = src.p_CinW_vio;
        if (src.has_ba_pose && src.ba_R_WC.allFinite() && src.ba_p_CinW.allFinite()) {
          dst.R_WC_init = src.ba_R_WC;
          dst.p_CinW_init = src.ba_p_CinW;
        } else {
          const Eigen::Matrix3d R_WI_opt = node.R_opt();
          dst.R_WC_init = R_WI_opt * src.R_IC;
          dst.p_CinW_init = node.p_opt + R_WI_opt * src.t_IC;
        }
        dst.is_fixed_anchor = node.is_fixed_anchor || src.is_fixed_anchor;
        dst.is_prescan_anchor = src.is_prescan_anchor;
        dst.roi_active = src.roi_active;
        dst.n_kp = src.n_kp;
        dst.kp = src.kp;
        dst.un = src.un;
        dst.cov = src.cov;
        dst.desc = src.desc;
        dst.in_roi = src.in_roi;
        dst.has_3d = src.has_3d;
        dst.p3d_cam = src.p3d_cam;
        dst.laser_z_m = src.laser_z_m;
        dst.patch_scale = src.patch_scale;
        dst.patches = src.patches;
        dst.patch_valid = src.patch_valid;
        dst.cam0_fx_sc = src.cam0_fx_sc;
        dst.cam0_fy_sc = src.cam0_fy_sc;
        dst.cam0_dcx = src.cam0_dcx;
        dst.cam0_dcy = src.cam0_dcy;
        dst.has_wide = src.has_wide;
        dst.wide_R_10 = src.wide_R_10;
        dst.wide_t_10 = src.wide_t_10;
        dst.wide_fx_sc = src.wide_fx_sc;
        dst.wide_fy_sc = src.wide_fy_sc;
        dst.wide_dcx = src.wide_dcx;
        dst.wide_dcy = src.wide_dcy;
        dst.wide_patch_scale = src.wide_patch_scale;
        dst.wide_patch_idx = src.wide_patch_idx;
        dst.wide_seed_uv = src.wide_seed_uv;
        dst.wide_patches = src.wide_patches;
        dst.uw_luma = src.uw_luma;
        dst.uw_luma_w = src.uw_luma_w;
        dst.uw_luma_h = src.uw_luma_h;
        dst.uw_luma_scale = src.uw_luma_scale;
        dst.wide_luma = src.wide_luma;
        dst.wide_luma_w = src.wide_luma_w;
        dst.wide_luma_h = src.wide_luma_h;
        dst.wide_luma_scale = src.wide_luma_scale;
        std::memcpy(dst.global_desc, src.global_desc, sizeof(dst.global_desc));
        snap->kfs.push_back(std::move(dst));
      }
    }
    {
      std::lock_guard<std::mutex> dlk(drift_mtx_);
      snap->live_drift_log.reserve(live_drift_log_.size());
      for (const auto &s : live_drift_log_) {
        // Export exact full 6-DoF live drift (roll/pitch/yaw + translation) so Post-Scan Global BA
        // and Upgrade #1 laser depth tagging invert live 6-DoF loop/Pre-Scan corrections with zero
        // roll/pitch double-application or lever-arm bias.
        Eigen::Quaterniond q_l(s.drift6.R_corr);
        q_l.normalize();
        if (q_l.w() < 0.0) q_l.coeffs() = -q_l.coeffs();
        const double y_l = Drift6DoF::extractYawZ(s.drift6.R_corr);
        supervins::OfflineGlobalRacoBa::LiveDriftKnot lk;
        lk.ts = s.ts;
        lk.yaw = y_l;
        lk.t = s.drift6.t;
        lk.q = q_l;
        lk.has_rot6 = true;
        snap->live_drift_log.push_back(lk);
      }
    }
    return snap;
  }

  /// Pins pre-scan keyframes to their globally bundle-adjusted 6-DoF poses and refreshes their
  /// 3D virtual anchors from the globally consistent BA object points so subsequent laser capture
  /// locks directly onto a zero-drift pre-scan scaffold (and keeps >= 2/3 of final BA budget).
  int applyPreScanBaLock(
      const std::vector<int> &selected_indices,
      const std::vector<Eigen::Matrix3d> &opt_R_WC,
      const std::vector<Eigen::Vector3d> &opt_p_CinW,
      const std::vector<OfflineGlobalRacoBa::OptPoint> &opt_points,
      uint64_t expected_gen = UINT64_MAX) {
    if (selected_indices.size() != opt_R_WC.size() ||
        selected_indices.size() != opt_p_CinW.size() ||
        selected_indices.empty()) {
      return 0;
    }
    int locked_kfs = 0;
    Drift6DoF latest_drift6;
    double latest_shift_mm = 0.0;
    double lock_ts = -1.0;
    bool have_drift = false;
    {
      std::lock_guard<std::mutex> lk(map_mtx_);
      if (expected_gen != UINT64_MAX &&
          expected_gen != reset_gen_.load(std::memory_order_acquire)) {
        return 0;
      }
      const size_t n = std::min(keyframes_.size(), graph_nodes_.size());
      std::unordered_map<int, int> orig_to_slot;
      orig_to_slot.reserve(selected_indices.size() * 2);
      struct SelectedDrift {
        int idx = -1;
        Drift6DoF drift;
      };
      std::vector<SelectedDrift> sel_drifts;
      sel_drifts.reserve(selected_indices.size());
      int selected_locked = 0;
      int interp_locked = 0;
      int realigned_edges = 0;

      // Step 1: Anchor all BA-selected keyframes directly to their solved 6-DoF BA poses
      // and record each selected keyframe's exact 6-DoF SE(3) drift.
      for (size_t s = 0; s < selected_indices.size(); ++s) {
        const int idx = selected_indices[s];
        if (idx < 0 || static_cast<size_t>(idx) >= n) continue;
        if (!opt_R_WC[s].allFinite() || !opt_p_CinW[s].allFinite()) continue;

        auto &kf = keyframes_[static_cast<size_t>(idx)];
        auto &node = graph_nodes_[static_cast<size_t>(idx)];
        const Eigen::Matrix3d R_WI_opt = Drift6DoF::projectSO3(opt_R_WC[s] * kf.R_IC.transpose());
        const Eigen::Vector3d p_IinW_opt = opt_p_CinW[s] - R_WI_opt * kf.t_IC;
        if (!R_WI_opt.allFinite() || !p_IinW_opt.allFinite()) continue;

        node.p_opt = p_IinW_opt;
        node.R_opt_mat = R_WI_opt;
        node.is_fixed_anchor = true;
        node.has_anchor_target = true;
        node.anchor_p_target = p_IinW_opt;
        node.anchor_R_target = R_WI_opt;

        kf.is_fixed_anchor = true;
        kf.is_prescan_anchor = true;
        kf.has_ba_pose = true;
        kf.ba_R_WC = opt_R_WC[s];
        kf.ba_p_CinW = opt_p_CinW[s];
        orig_to_slot[idx] = static_cast<int>(s);
        sel_drifts.push_back({idx, node.finalDrift6DoF()});
        ++selected_locked;
        ++locked_kfs;
      }

      // Step 2: For every unselected pre-scan KF (0 <= i < max_selected_idx), SLERP-interpolate
      // the smooth 6-DoF BA drift from its bracketing BA-selected KFs (by cumulative path distance,
      // falling back to KF index), apply it, and pin it as a coherent BA-aligned fixed anchor so
      // ALL pre-scan KFs move as ONE rigid 6-DoF scaffold with zero internal tension.
      int max_selected_idx = -1;
      if (!sel_drifts.empty()) {
        std::sort(sel_drifts.begin(), sel_drifts.end(), [](const SelectedDrift &a, const SelectedDrift &b) {
          return a.idx < b.idx;
        });
        std::vector<SelectedDrift> uniq_drifts;
        uniq_drifts.reserve(sel_drifts.size());
        for (const auto &sd : sel_drifts) {
          if (!uniq_drifts.empty() && uniq_drifts.back().idx == sd.idx) {
            uniq_drifts.back() = sd;
          } else {
            uniq_drifts.push_back(sd);
          }
        }
        sel_drifts.swap(uniq_drifts);
        max_selected_idx = sel_drifts.back().idx;

        size_t seg = 0;
        for (int i = 0; i < max_selected_idx; ++i) {
          if (orig_to_slot.find(i) != orig_to_slot.end()) continue;
          while (seg + 1 < sel_drifts.size() && sel_drifts[seg + 1].idx < i) {
            ++seg;
          }
          Drift6DoF d_interp;
          if (i <= sel_drifts.front().idx || sel_drifts.size() == 1) {
            d_interp = sel_drifts.front().drift;
          } else {
            const int i_lo = sel_drifts[seg].idx;
            const int i_hi = sel_drifts[seg + 1].idx;
            double u = 0.0;
            if (static_cast<size_t>(i_hi) < cum_dist_m_.size()) {
              const double d_span =
                  cum_dist_m_[static_cast<size_t>(i_hi)] - cum_dist_m_[static_cast<size_t>(i_lo)];
              if (std::isfinite(d_span) && d_span > 1e-3) {
                u = (cum_dist_m_[static_cast<size_t>(i)] - cum_dist_m_[static_cast<size_t>(i_lo)]) / d_span;
              } else {
                u = static_cast<double>(i - i_lo) / static_cast<double>(i_hi - i_lo);
              }
            } else {
              u = static_cast<double>(i - i_lo) / static_cast<double>(i_hi - i_lo);
            }
            u = std::clamp(u, 0.0, 1.0);
            d_interp = Drift6DoF::interpolate(sel_drifts[seg].drift, sel_drifts[seg + 1].drift, u);
          }

          auto &kf = keyframes_[static_cast<size_t>(i)];
          auto &node = graph_nodes_[static_cast<size_t>(i)];
          const Eigen::Matrix3d R_WI_i = Drift6DoF::projectSO3(d_interp.R_corr * node.R_vio);
          const Eigen::Vector3d p_IinW_i = d_interp.R_corr * node.p_vio + d_interp.t;
          const Eigen::Matrix3d R_WC_i = Drift6DoF::projectSO3(d_interp.R_corr * kf.R_WC_vio);
          const Eigen::Vector3d p_CinW_i = d_interp.R_corr * kf.p_CinW_vio + d_interp.t;
          if (!R_WI_i.allFinite() || !p_IinW_i.allFinite() ||
              !R_WC_i.allFinite() || !p_CinW_i.allFinite()) continue;

          node.p_opt = p_IinW_i;
          node.R_opt_mat = R_WI_i;
          node.is_fixed_anchor = true;
          node.has_anchor_target = true;
          node.anchor_p_target = p_IinW_i;
          node.anchor_R_target = R_WI_i;

          kf.is_fixed_anchor = true;
          kf.is_prescan_anchor = true;
          kf.has_ba_pose = true;
          kf.ba_R_WC = R_WC_i;
          kf.ba_p_CinW = p_CinW_i;
          ++interp_locked;
          ++locked_kfs;
        }

        // Step 3: Re-align stale pre-BA loop edges connecting two pre-scan KFs whose raw-VIO
        // relative SE(3) contradicts the new BA-locked poses (> 8 mm or > 1.2 deg),
        // preventing PoseGraph6DoF DCS from crushing subsequent post-lock loop edges.
        for (auto &e : loop_edges_) {
          if (e.from_idx >= 0 && e.to_idx >= 0 &&
              e.from_idx <= max_selected_idx && e.to_idx <= max_selected_idx &&
              static_cast<size_t>(e.from_idx) < n && static_cast<size_t>(e.to_idx) < n) {
            double pos_err_m = 0.0, rot_err_rad = 0.0;
            PoseGraph6DoF::edgeResidual(graph_nodes_, e, pos_err_m, rot_err_rad);
            const double rot_err_deg = rot_err_rad * (180.0 / M_PI);
            if (!std::isfinite(pos_err_m) || !std::isfinite(rot_err_deg) ||
                pos_err_m > 0.008 || rot_err_deg > 1.2) {
              const auto &ni = graph_nodes_[static_cast<size_t>(e.from_idx)];
              const auto &nj = graph_nodes_[static_cast<size_t>(e.to_idx)];
              e.R_rel = Drift6DoF::projectSO3(ni.R_opt_mat.transpose() * nj.R_opt_mat);
              e.t_rel = ni.R_opt_mat.transpose() * (nj.p_opt - ni.p_opt);
              e.has_info6 = false;
              ++realigned_edges;
            }
          }
        }

        // Propagate the latest 6-DoF BA drift as a smooth starting guess for any KFs captured while BA ran.
        const Drift6DoF &d_last = sel_drifts.back().drift;
        for (size_t i = static_cast<size_t>(max_selected_idx) + 1; i < n; ++i) {
          if (graph_nodes_[i].is_fixed_anchor) continue;
          const Eigen::Matrix3d R_prop = Drift6DoF::projectSO3(d_last.R_corr * graph_nodes_[i].R_vio);
          const Eigen::Vector3d p_prop = d_last.R_corr * graph_nodes_[i].p_vio + d_last.t;
          if (R_prop.allFinite() && p_prop.allFinite()) {
            graph_nodes_[i].R_opt_mat = R_prop;
            graph_nodes_[i].p_opt = p_prop;
          }
        }
      }

      // Refresh 3D camera-frame anchors on every pre-scan keyframe from verified multi-view BA points
      // (prunes noisy 2-view / narrow-angle depth-tail points before locking keyframe anchors) AND
      // snapshot high-accuracy world anchors into lock-time raw VIO coordinates for live `addSplatFactor`.
      int locked_hq_pts = 0;
      const Drift6DoF d_lock_ref = !sel_drifts.empty() ? sel_drifts.back().drift : Drift6DoF{};
      std::vector<LockedWorldAnchor> next_world_anchors;
      next_world_anchors.reserve(std::min<size_t>(opt_points.size(), 512u));
      for (const auto &op : opt_points) {
        if (!OfflineGlobalRacoBa::isHighAccuracyAnchor(op)) continue;
        bool wrote_any = false;
        std::array<float, LOOP_DESC_DIM> mean_desc{};
        int desc_cnt = 0;
        for (const auto &ob : op.obs) {
          auto it_s = orig_to_slot.find(ob.kf_orig);
          if (it_s == orig_to_slot.end()) continue;
          const int s = it_s->second;
          auto &kf = keyframes_[static_cast<size_t>(ob.kf_orig)];
          if (ob.kp < 0 || ob.kp >= kf.n_kp ||
              ob.kp >= static_cast<int>(kf.p3d_cam.size()) ||
              ob.kp >= static_cast<int>(kf.has_3d.size())) {
            continue;
          }
          const Eigen::Vector3d p_cam = opt_R_WC[static_cast<size_t>(s)].transpose() *
                                        (op.p_w - opt_p_CinW[static_cast<size_t>(s)]);
          if (!p_cam.allFinite() || p_cam.z() < 0.06 || p_cam.z() > static_cast<double>(MAX_PNP_ANCHOR_DEPTH_M)) continue;
          if (kf.has_3d[static_cast<size_t>(ob.kp)] == 0) kf.n_3d++;
          kf.has_3d[static_cast<size_t>(ob.kp)] = 2;
          kf.p3d_cam[static_cast<size_t>(ob.kp)] = p_cam.cast<float>();
          if (static_cast<int>(kf.desc.size()) >= (ob.kp + 1) * LOOP_DESC_DIM) {
            const float *dp = kf.desc.data() + static_cast<size_t>(ob.kp) * LOOP_DESC_DIM;
            for (int c = 0; c < LOOP_DESC_DIM; ++c) mean_desc[static_cast<size_t>(c)] += dp[c];
            ++desc_cnt;
          }
          if (op.has_cov3d) {
            if (static_cast<int>(kf.p3d_cov_cam.size()) < kf.n_kp) {
              kf.p3d_cov_cam.resize(static_cast<size_t>(kf.n_kp), {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
            }
            Eigen::Matrix3d Sw;
            Sw << op.cov3d_w[0], op.cov3d_w[1], op.cov3d_w[2],
                  op.cov3d_w[1], op.cov3d_w[3], op.cov3d_w[4],
                  op.cov3d_w[2], op.cov3d_w[4], op.cov3d_w[5];
            const Eigen::Matrix3d Sc = opt_R_WC[static_cast<size_t>(s)].transpose() * Sw * opt_R_WC[static_cast<size_t>(s)];
            if (Sc.allFinite() && Sc(0, 0) > 0.0 && Sc(1, 1) > 0.0 && Sc(2, 2) > 0.0) {
              kf.p3d_cov_cam[static_cast<size_t>(ob.kp)] = {
                  static_cast<float>(Sc(0, 0)),
                  static_cast<float>(0.5 * (Sc(0, 1) + Sc(1, 0))),
                  static_cast<float>(0.5 * (Sc(0, 2) + Sc(2, 0))),
                  static_cast<float>(Sc(1, 1)),
                  static_cast<float>(0.5 * (Sc(1, 2) + Sc(2, 1))),
                  static_cast<float>(Sc(2, 2)),
              };
            }
          }
          wrote_any = true;
        }
        if (wrote_any) {
          ++locked_hq_pts;
          if (desc_cnt > 0 && next_world_anchors.size() < 512u && op.p_w.allFinite()) {
            double n2 = 0.0;
            for (int c = 0; c < LOOP_DESC_DIM; ++c) n2 += double(mean_desc[static_cast<size_t>(c)]) * double(mean_desc[static_cast<size_t>(c)]);
            if (n2 > 1e-8) {
              const float inv = static_cast<float>(1.0 / std::sqrt(n2));
              for (int c = 0; c < LOOP_DESC_DIM; ++c) mean_desc[static_cast<size_t>(c)] *= inv;
              const Eigen::Vector3d p_w_vio = d_lock_ref.R_corr.transpose() * (op.p_w - d_lock_ref.t);
              if (p_w_vio.allFinite()) {
                double sig_m = 0.005;
                if (op.has_cov3d) {
                  const double tr3 = std::max(0.0, double(op.cov3d_w[0]) + double(op.cov3d_w[3]) + double(op.cov3d_w[5]));
                  if (std::isfinite(tr3) && tr3 > 0.0) {
                    sig_m = std::clamp(std::sqrt(tr3 / 3.0), 0.0025, 0.015);
                  }
                }
                next_world_anchors.push_back(LockedWorldAnchor{p_w_vio, sig_m, mean_desc});
              }
            }
          }
        }
      }
      if (!next_world_anchors.empty()) {
        prescan_world_anchors_ = std::move(next_world_anchors);
        prescan_anchors_gen_.fetch_add(1, std::memory_order_acq_rel);
      }

      if (locked_kfs > 0 && n >= 2) {
        pending_loops_.clear();
        ba_gen_.fetch_add(1, std::memory_order_acq_rel);
        locked_kf_count_.store(locked_kfs, std::memory_order_release);
        locked_pt_count_.store(locked_hq_pts, std::memory_order_release);
        double sig_m = 0.0025;
        double min_dcs = 1.0;
        PoseGraph6DoF::solve(graph_nodes_, loop_edges_, 25, &sig_m, &min_dcs);
        latest_drift6 = graph_nodes_[n - 1].finalDrift6DoF();
        latest_shift_mm = (graph_nodes_[n - 1].p_opt - graph_nodes_[n - 1].p_vio).norm() * 1000.0;
        lock_ts = graph_nodes_[n - 1].ts;
        have_drift = true;
        VLLOG("Pre-Scan BA lock applied (6-DoF): %d selected + %d interp KFs anchored (%d BA pts, maxIdx=%d/%zu), %d/%zu stale loop edges realigned (sig=%.2fmm, minDCS=%.2f)",
              selected_locked, interp_locked, locked_hq_pts, max_selected_idx, n,
              realigned_edges, loop_edges_.size(), sig_m * 1000.0, min_dcs);
      }
    }
    if (have_drift) {
      std::lock_guard<std::mutex> dlk(drift_mtx_);
      if (expected_gen != UINT64_MAX &&
          expected_gen != reset_gen_.load(std::memory_order_acquire)) {
        return 0;
      }
      const Drift6DoF prev = has_loop_ ? smooth_drift6_ : Drift6DoF{};
      target_drift6_ = latest_drift6;
      smooth_drift6_ = latest_drift6;
      if (latest_drift6.isNonTrivial(3e-5, 1e-6)) {
        has_loop_ = true;
        if (lock_ts > 0.0) {
          const double log_ts = live_drift_log_.empty()
              ? lock_ts
              : std::max(lock_ts, live_drift_log_.back().ts + 1e-4);
          if (live_drift_log_.empty() || log_ts - live_drift_log_.back().ts > 0.025) {
            live_drift_log_.push_back({log_ts - 1e-4, prev.to4DoF(), prev});
          }
          live_drift_log_.push_back({log_ts, latest_drift6.to4DoF(), latest_drift6});
        }
      }
      const double dyaw_deg = std::fabs(latest_drift6.yaw) * (180.0 / M_PI);
      last_drift_mm_.store(static_cast<float>(latest_shift_mm), std::memory_order_relaxed);
      last_drift_yaw_deg_.store(static_cast<float>(dyaw_deg), std::memory_order_relaxed);
    }
    return locked_kfs;
  }

  /// Export diagnostic metadata for all closed loops as a compact JSON array string so every
  /// session's `vio_loop_report.json` preserves exact loop verification metrics even after logcat rolls.
  std::string exportLoopEventsJson() {
    std::lock_guard<std::mutex> lk(map_mtx_);
    std::string json = "[";
    char buf[512];
    for (size_t i = 0; i < loop_events_.size(); ++i) {
      const auto &e = loop_events_[i];
      if (i > 0) json += ",";
      std::snprintf(
          buf, sizeof(buf),
          "{\"old_kf\":%d,\"cur_kf\":%d,\"old_ts\":%.3f,\"cur_ts\":%.3f,"
          "\"inliers\":%d,\"roi_inl\":%d,\"uw_zncc_inl\":%d,\"wide_inl\":%d,\"matcher\":\"%s\","
          "\"obj_mode\":%s,\"reproj_px\":%.2f,\"grav_deg\":%.2f,"
          "\"implied_mm\":%.1f,\"implied_yaw_deg\":%.2f,"
          "\"solved_mm\":%.1f,\"solved_yaw_deg\":%.2f}",
          e.old_kf, e.cur_kf, e.old_ts, e.cur_ts,
          e.inliers, e.roi_inliers, e.uw_zncc_inliers, e.wide_inliers,
          e.used_cpu_mnn ? "mnn64" : "lg",
          e.obj_mode ? "true" : "false",
          e.reproj_px, e.grav_err_deg,
          e.implied_shift_mm, e.implied_yaw_deg,
          e.solved_shift_mm, e.solved_yaw_deg);
      json += buf;
    }
    json += "]";
    return json;
  }

  /// Export candidate-rejection telemetry & per-KF 3D anchor stats as JSON for `vio_loop_report.json`.
  std::string exportLoopDiagJson() {
    std::lock_guard<std::mutex> lk(map_mtx_);
    const int nkf = static_cast<int>(keyframes_.size());
    auto countNear3d = [](const VirtualAnchorKeyframe &kf) {
      int near = 0;
      const int n = std::min<int>(kf.n_kp, static_cast<int>(kf.p3d_cam.size()));
      for (int i = 0; i < n; ++i) {
        if (i < static_cast<int>(kf.has_3d.size()) && kf.has_3d[i]) {
          const auto &p = kf.p3d_cam[i];
          if (p.allFinite() && p.z() >= 0.08f && p.z() <= MAX_PNP_ANCHOR_DEPTH_M) ++near;
        }
      }
      return near;
    };
    double n3d_first20 = 0.0, near_first20 = 0.0, near_all = 0.0;
    int c20 = 0;
    int fixed_anchors = 0;
    for (int i = 0; i < nkf; ++i) {
      if (keyframes_[i].is_fixed_anchor) ++fixed_anchors;
      const int near = countNear3d(keyframes_[i]);
      near_all += near;
      if (i < 20) {
        n3d_first20 += keyframes_[i].n_3d;
        near_first20 += near;
        ++c20;
      }
    }
    if (c20 > 0) {
      n3d_first20 /= c20;
      near_first20 /= c20;
    }
    if (nkf > 0) near_all /= nkf;

    char hdr[1024];
    std::snprintf(
        hdr, sizeof(hdr),
        "{\"kf_total\":%d,\"fixed_anchors\":%d,\"kf_n3d_first20_mean\":%.1f,\"kf_near3d_first20_mean\":%.1f,"
        "\"kf_near3d_all_mean\":%.1f,\"raco_whitened\":true,\"checks_run\":%d,\"obj_mode_checks\":%d,"
        "\"obj_mode_accepted\":%d,\"cpu_mnn_hits\":%d,\"lg_hits\":%d,\"uw_zncc_hits\":%d,"
        "\"uw_zncc_rollbacks\":%d,\"rej_no_cand\":%d,"
        "\"rej_pairs\":%d,\"rej_p3d\":%d,\"rej_pnp_inl\":%d,\"rej_ratio\":%d,"
        "\"rej_span\":%d,\"rej_reproj\":%d,\"rej_grav\":%d,\"rej_physics\":%d,"
        "\"pending_queued\":%d,\"rej_consensus\":%d,\"accepted\":%d,\"attempts\":[",
        nkf, fixed_anchors, n3d_first20, near_first20, near_all,
        diag_.checks_run, diag_.obj_mode_checks, diag_.obj_mode_accepted,
        diag_.cpu_mnn_hits, diag_.lg_hits, diag_.uw_zncc_hits, diag_.uw_zncc_rollbacks,
        diag_.rej_no_cand,
        diag_.rej_pairs, diag_.rej_p3d, diag_.rej_pnp_inl, diag_.rej_ratio,
        diag_.rej_span, diag_.rej_reproj, diag_.rej_grav, diag_.rej_physics,
        diag_.pending_queued, diag_.rej_consensus, diag_.accepted);
    std::string json(hdr);
    char row[384];
    for (size_t i = 0; i < attempt_log_.size(); ++i) {
      const auto &a = attempt_log_[i];
      if (i > 0) json += ",";
      std::snprintf(
          row, sizeof(row),
          "{\"old_kf\":%d,\"cur_kf\":%d,\"old_near3d\":%d,\"pairs\":%d,\"p3d\":%d,"
          "\"inl\":%d,\"roi_inl\":%d,\"obj_mode\":%s,\"reproj\":%.2f,\"grav\":%.2f,\"imp_mm\":%.1f,\"imp_yaw\":%.2f,"
          "\"path_m\":%.2f,\"reason\":\"%s\"}",
          a.old_kf, a.cur_kf, a.old_n3d_near, a.pairs, a.p3d,
          a.inliers, a.roi_inliers, a.obj_mode ? "true" : "false",
          a.reproj_px, a.grav_deg, a.imp_mm, a.imp_yaw_deg,
          a.path_m, a.reason ? a.reason : "");
      json += row;
    }
    json += "]}";
    return json;
  }

  /// Serialize all captured keyframes (poses, 2D rays, 3D anchors, global descriptors) plus
  /// recorded raw LightGlue candidate pairs into compact binary format `"VLTR"` v1 (~500 KB)
  /// for exact offline PnP + pose-graph replay on host or ARM64.
  std::vector<uint8_t> exportTraceBytes() {
    std::lock_guard<std::mutex> lk(map_mtx_);
    if (keyframes_.empty()) return {};
    std::vector<uint8_t> buf;
    buf.reserve(keyframes_.size() * 9000 + match_traces_.size() * 600 + 64);
    auto putRaw = [&](const void *p, size_t n) {
      const auto *b = static_cast<const uint8_t *>(p);
      buf.insert(buf.end(), b, b + n);
    };
    auto putI32 = [&](int32_t v) { putRaw(&v, sizeof(v)); };
    auto putU32 = [&](uint32_t v) { putRaw(&v, sizeof(v)); };
    auto putF64 = [&](double v) { putRaw(&v, sizeof(v)); };
    auto putVec3 = [&](const Eigen::Vector3d &v) {
      const double a[3] = {v.x(), v.y(), v.z()};
      putRaw(a, sizeof(a));
    };
    auto putMat3 = [&](const Eigen::Matrix3d &M) {
      double a[9];
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) a[r * 3 + c] = M(r, c);
      putRaw(a, sizeof(a));
    };

    const char magic[4] = {'V', 'L', 'T', 'R'};
    putRaw(magic, 4);
    putU32(1u);  // version 1
    putF64(fx_640_);
    const int32_t nkf = static_cast<int32_t>(keyframes_.size());
    const int32_t nm = static_cast<int32_t>(match_traces_.size());
    putI32(nkf);
    putI32(nm);

    for (int i = 0; i < nkf; ++i) {
      const auto &kf = keyframes_[i];
      putI32(kf.id);
      putF64(kf.ts);
      putF64(i < static_cast<int>(cum_dist_m_.size()) ? cum_dist_m_[i] : 0.0);
      putF64(i < static_cast<int>(cum_rot_deg_.size()) ? cum_rot_deg_[i] : 0.0);
      putVec3(kf.p_IinW_vio);
      putMat3(kf.R_WI_vio);
      putVec3(kf.p_CinW_vio);
      putMat3(kf.R_WC_vio);
      putMat3(kf.R_IC);
      putVec3(kf.t_IC);
      const int32_t nkp = static_cast<int32_t>(std::min<size_t>(
          static_cast<size_t>(std::max(0, kf.n_kp)),
          std::min({kf.kp.size() / 2, kf.un.size() / 2, kf.has_3d.size(), kf.p3d_cam.size()})));
      putI32(nkp);
      putI32(kf.n_3d);
      if (nkp > 0) {
        putRaw(kf.kp.data(), static_cast<size_t>(nkp) * 2 * sizeof(float));
        putRaw(kf.un.data(), static_cast<size_t>(nkp) * 2 * sizeof(float));
        putRaw(kf.has_3d.data(), static_cast<size_t>(nkp) * sizeof(uint8_t));
        for (int k = 0; k < nkp; ++k) {
          const float xyz[3] = {kf.p3d_cam[k].x(), kf.p3d_cam[k].y(), kf.p3d_cam[k].z()};
          putRaw(xyz, sizeof(xyz));
        }
      }
      putRaw(kf.global_desc, LOOP_DESC_DIM * sizeof(float));
    }

    for (const auto &mt : match_traces_) {
      putI32(mt.old_kf);
      putI32(mt.cur_kf);
      const int32_t np = static_cast<int32_t>(mt.pairs.size() / 2);
      putI32(np);
      if (np > 0) {
        putRaw(mt.pairs.data(), static_cast<size_t>(np) * 2 * sizeof(int32_t));
      }
    }
    return buf;
  }

  /// Export spatially deduplicated 3D world coordinates (metres, drift-corrected) of saved
  /// LighterGlue virtual-anchor points across captured keyframes so live preview overlays can
  /// visualize where VIO + LighterGlue have memorized persistent 3D marks.
  /// Non-blocking (`try_to_lock`): if `vio-loop` is currently running a 200-500 ms 6-DoF pose-graph
  /// solve on `map_mtx_`, returns the latest cached snapshot immediately (< 2 us) so `es-proc` never stalls.
  std::vector<float> exportAnchorPointsWorld(int max_pts) {
    std::vector<float> out;
    if (max_pts <= 0) return out;
    const uint64_t cur_gen = reset_gen_.load(std::memory_order_acquire);
    const uint64_t cur_ba_gen = ba_gen_.load(std::memory_order_acquire);

    // Snapshot smooth vs target 6-DoF loop drift BEFORE taking `map_mtx_` (no nested locks) so
    // during the ~0.25 s SLERP ramp right after a loop closure, `T_smooth * T_target^-1` eases
    // memorized points in exact lockstep with the live camera pose (zero visual jump on screen).
    Eigen::Matrix3d R_ease = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_ease = Eigen::Vector3d::Zero();
    bool has_ease = false;
    {
      std::lock_guard<std::mutex> dlk(drift_mtx_);
      if (has_loop_) {
        const Eigen::Matrix3d R_s = smooth_drift6_.R();
        const Eigen::Matrix3d R_t = target_drift6_.R();
        if (R_s.allFinite() && R_t.allFinite() && smooth_drift6_.t.allFinite() && target_drift6_.t.allFinite()) {
          R_ease = R_s * R_t.transpose();
          t_ease = smooth_drift6_.t - R_ease * target_drift6_.t;
          has_ease = ((R_ease - Eigen::Matrix3d::Identity()).squaredNorm() > 1e-12 ||
                      t_ease.squaredNorm() > 1e-12);
        }
      }
    }

    auto serveFromCache = [&](const std::vector<float> &base_pts) -> std::vector<float> {
      const size_t n_floats = std::min<size_t>(
          base_pts.size(), static_cast<size_t>(max_pts) * 3u);
      std::vector<float> res;
      res.reserve(n_floats);
      if (!has_ease) {
        res.assign(base_pts.begin(), base_pts.begin() + static_cast<ptrdiff_t>(n_floats));
      } else {
        for (size_t idx = 0; idx + 2 < n_floats; idx += 3) {
          const Eigen::Vector3d p_opt(base_pts[idx], base_pts[idx + 1], base_pts[idx + 2]);
          const Eigen::Vector3d p_disp = R_ease * p_opt + t_ease;
          if (!p_disp.allFinite()) continue;
          res.push_back(static_cast<float>(p_disp.x()));
          res.push_back(static_cast<float>(p_disp.y()));
          res.push_back(static_cast<float>(p_disp.z()));
        }
      }
      return res;
    };

    std::unique_lock<std::mutex> lk(map_mtx_, std::try_to_lock);
    if (!lk.owns_lock()) {
      std::lock_guard<std::mutex> clk(anchor_cache_mtx_);
      if (cached_anchor_gen_ == cur_gen && !cached_anchor_pts_.empty()) {
        return serveFromCache(cached_anchor_pts_);
      }
      return out;
    }
    const size_t cur_kf_cnt = keyframes_.size();
    const size_t cur_loop_cnt = loop_edges_.size();
    if (cur_kf_cnt == 0) {
      lk.unlock();
      std::lock_guard<std::mutex> clk(anchor_cache_mtx_);
      cached_anchor_pts_.clear();
      cached_anchor_gen_ = cur_gen;
      cached_anchor_ba_gen_ = cur_ba_gen;
      cached_anchor_kf_count_ = 0;
      cached_anchor_loop_edges_ = 0;
      cached_anchor_cap_ = 0;
      return out;
    }
    // Cache hit: keyframes, loop edges, and BA generation haven't changed since the last build — avoid
    // re-walking hundreds of keyframes x 27-cell hash maps on 60 Hz camera/UI threads!
    {
      std::lock_guard<std::mutex> clk(anchor_cache_mtx_);
      if (cached_anchor_gen_ == cur_gen &&
          cached_anchor_ba_gen_ == cur_ba_gen &&
          cached_anchor_kf_count_ == cur_kf_cnt &&
          cached_anchor_loop_edges_ == cur_loop_cnt &&
          cached_anchor_cap_ >= max_pts) {
        lk.unlock();
        return serveFromCache(cached_anchor_pts_);
      }
    }

    // Walk keyframes and lock each ~6.25 mm spatial anchor's sharpest 3D coordinate (lowest
    // RaCo-propagated 3D covariance trace wins!), with 3x3x3 5.5 mm Euclidean neighbor deduplication.
    struct LockedAnchor {
      Eigen::Vector3d p_opt;
      int last_kf;
      float cov_trace;
    };
    const int build_cap = std::max(max_pts, 4096);
    std::vector<LockedAnchor> anchors;
    anchors.reserve(static_cast<size_t>(build_cap) * 2u);
    std::unordered_map<uint64_t, size_t> voxel_to_idx;
    voxel_to_idx.reserve(static_cast<size_t>(build_cap) * 2u);

    auto packVoxelKey = [](int64_t vx, int64_t vy, int64_t vz) -> uint64_t {
      return ((static_cast<uint64_t>(vx & 0x1FFFFF)) << 42) |
             ((static_cast<uint64_t>(vy & 0x1FFFFF)) << 21) |
             (static_cast<uint64_t>(vz & 0x1FFFFF));
    };
    constexpr double kVoxelInvM = 160.0;                 // 6.25 mm 3D voxel cells
    constexpr double kMinAnchorSep2 = 0.0055 * 0.0055;   // 5.5 mm Euclidean 3D separation

    const int n_kf = static_cast<int>(keyframes_.size());
    for (int k = 0; k < n_kf; ++k) {
      const auto &kf = keyframes_[k];
      const Drift6DoF drift = (k < static_cast<int>(graph_nodes_.size()))
          ? graph_nodes_[k].finalDrift6DoF()
          : Drift6DoF{};
      const bool has_drift = drift.isNonTrivial();
      const Eigen::Matrix3d R_d = has_drift ? drift.R() : Eigen::Matrix3d::Identity();
      const int n_kp = std::min<int>(kf.n_kp, static_cast<int>(kf.p3d_cam.size()));
      for (int i = 0; i < n_kp; ++i) {
        if (i >= static_cast<int>(kf.has_3d.size()) || kf.has_3d[i] < 2) continue;
        const Eigen::Vector3f &p3 = kf.p3d_cam[i];
        if (!p3.allFinite() || p3.z() < 0.08f || p3.z() > 5.0f) continue;
        Eigen::Vector3d p_w = kf.R_WC_vio * p3.cast<double>() + kf.p_CinW_vio;
        if (has_drift) p_w = R_d * p_w + drift.t;
        if (!p_w.allFinite()) continue;

        float cov_tr = 1e-3f;
        if (i < static_cast<int>(kf.p3d_cov_cam.size())) {
          const auto &c = kf.p3d_cov_cam[static_cast<size_t>(i)];
          const float tr = c[0] + c[3] + c[5];
          if (std::isfinite(tr) && tr > 1e-10f) cov_tr = tr;
        }

        const int64_t vx = static_cast<int64_t>(std::llround(p_w.x() * kVoxelInvM)) + 400000;
        const int64_t vy = static_cast<int64_t>(std::llround(p_w.y() * kVoxelInvM)) + 400000;
        const int64_t vz = static_cast<int64_t>(std::llround(p_w.z() * kVoxelInvM)) + 400000;
        const uint64_t key = packVoxelKey(vx, vy, vz);
        auto it_exact = voxel_to_idx.find(key);
        if (it_exact != voxel_to_idx.end()) {
          auto &a = anchors[it_exact->second];
          a.last_kf = k;
          if (cov_tr < a.cov_trace * 0.85f) {
            a.p_opt = p_w;
            a.cov_trace = cov_tr;
          }
          continue;
        }
        bool matched_neighbor = false;
        for (int64_t dz = -1; dz <= 1 && !matched_neighbor; ++dz) {
          for (int64_t dy = -1; dy <= 1 && !matched_neighbor; ++dy) {
            for (int64_t dx = -1; dx <= 1; ++dx) {
              if (dx == 0 && dy == 0 && dz == 0) continue;
              auto it_nb = voxel_to_idx.find(packVoxelKey(vx + dx, vy + dy, vz + dz));
              if (it_nb != voxel_to_idx.end()) {
                auto &a = anchors[it_nb->second];
                if ((a.p_opt - p_w).squaredNorm() < kMinAnchorSep2) {
                  a.last_kf = k;
                  if (cov_tr < a.cov_trace * 0.85f) {
                    a.p_opt = p_w;
                    a.cov_trace = cov_tr;
                  }
                  matched_neighbor = true;
                  break;
                }
              }
            }
          }
        }
        if (matched_neighbor) continue;
        if (static_cast<int>(anchors.size()) >= build_cap * 4) continue;
        const size_t new_idx = anchors.size();
        anchors.push_back(LockedAnchor{p_w, k, cov_tr});
        voxel_to_idx.emplace(key, new_idx);
      }
    }
    lk.unlock();

    if (static_cast<int>(anchors.size()) > build_cap) {
      std::partial_sort(
          anchors.begin(), anchors.begin() + build_cap, anchors.end(),
          [](const LockedAnchor &a, const LockedAnchor &b) { return a.last_kf > b.last_kf; });
      anchors.resize(static_cast<size_t>(build_cap));
    }

    std::vector<float> base_pts;
    base_pts.reserve(anchors.size() * 3u);
    for (const auto &a : anchors) {
      if (!a.p_opt.allFinite()) continue;
      base_pts.push_back(static_cast<float>(a.p_opt.x()));
      base_pts.push_back(static_cast<float>(a.p_opt.y()));
      base_pts.push_back(static_cast<float>(a.p_opt.z()));
    }
    {
      std::lock_guard<std::mutex> clk(anchor_cache_mtx_);
      cached_anchor_pts_ = base_pts;
      cached_anchor_gen_ = cur_gen;
      cached_anchor_ba_gen_ = cur_ba_gen;
      cached_anchor_kf_count_ = cur_kf_cnt;
      cached_anchor_loop_edges_ = cur_loop_cnt;
      cached_anchor_cap_ = build_cap;
    }
    return serveFromCache(base_pts);
  }

private:
  bool isGpuLaserOffloadForLoop() const {
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST)
    return supervins::isGpuLaserOffloadActive();
#else
    return host_gpu_laser_offload_.load(std::memory_order_relaxed);
#endif
  }

  void workerLoop() {
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST)
    // Always offload asynchronous live loop closure (MNN64 + LO-RANSAC PnP + UW/Wide ZNCC + 6-DoF
    // pose graph) onto LITTLE cores so bursty multi-candidate searches never heat BIG cores or
    // steal cycles from 30 Hz es-proc / VIO backend.
    bool pinned_gpu_offload = supervins::isGpuLaserOffloadActive();
    pinCurrentThreadToCluster(CpuCluster::LITTLE, "vio-loop", pinned_gpu_offload ? 4 : 10);
#endif
    while (true) {
      VirtualAnchorKeyframe kf;
      bool skip_loop_search = false;
      {
        std::unique_lock<std::mutex> lk(q_mtx_);
        q_cv_.wait(lk, [&] { return stop_ || !pending_.empty(); });
        if (stop_) return;
        if (pending_.empty()) continue;
        skip_loop_search = (pending_.size() >= LOOP_PENDING_SKIP_SEARCH_DEPTH);
        kf = std::move(pending_.front());
        pending_.pop_front();
      }
      if (kf.gen != reset_gen_.load(std::memory_order_acquire)) continue;
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST)
      const bool cur_gpu_offload = supervins::isGpuLaserOffloadActive();
      if (cur_gpu_offload != pinned_gpu_offload) {
        pinned_gpu_offload = cur_gpu_offload;
        pinCurrentThreadToCluster(CpuCluster::LITTLE, "vio-loop", pinned_gpu_offload ? 4 : 10);
      }
#endif
      processKeyframe(std::move(kf), skip_loop_search);
    }
  }

  static double dotGlobal(const float *a, const float *b) {
    double s = 0.0;
    for (int i = 0; i < LOOP_DESC_DIM; ++i) s += (double)a[i] * (double)b[i];
    return s;
  }

  void processKeyframe(VirtualAnchorKeyframe &&kf, bool skip_loop_search = false) {
    const uint64_t kf_gen = kf.gen;
    int cur_idx = -1;
    std::vector<int> cand_indices;
    std::vector<int> lg_cand_indices;
    const bool gpu_laser = isGpuLaserOffloadForLoop();
    const bool lg_ready = (match_fn_ != nullptr) && (ready_fn_ != nullptr) && (ready_fn_() != 0);

    {
      std::lock_guard<std::mutex> mlk(map_mtx_);
      if (kf_gen != reset_gen_.load(std::memory_order_acquire)) return;
      cur_idx = (int)keyframes_.size();
      kf.id = cur_idx;

      PoseGraphNode6DoF node;
      node.ts = kf.ts;
      node.p_vio = kf.p_IinW_vio;
      node.R_vio = kf.R_WI_vio;
      const Drift6DoF anchor_d6 = kf.has_anchor_drift6
          ? kf.anchor_drift6
          : Drift6DoF::from4DoF(kf.anchor_drift);
      node.live_drift_at_capture = kf.is_fixed_anchor ? anchor_d6 : kf.live_drift6_at_capture;
      node.is_fixed_anchor = kf.is_fixed_anchor;
      if (node.is_fixed_anchor) {
        node.has_anchor_target = true;
        node.anchor_R_target = Drift6DoF::projectSO3(anchor_d6.R_corr * node.R_vio);
        node.anchor_p_target = anchor_d6.R_corr * node.p_vio + anchor_d6.t;
      }

      if (cur_idx == 0) {
        node.p_opt = node.is_fixed_anchor ? node.anchor_p_target : node.p_vio;
        node.R_opt_mat = node.is_fixed_anchor ? node.anchor_R_target : node.R_vio;
        cum_dist_m_.push_back(0.0);
        cum_rot_deg_.push_back(0.0);
      } else {
        if (node.is_fixed_anchor) {
          // Fixed splat-locked anchor node: pinned to its exact virtual-world target in W_vio.
          node.p_opt = node.anchor_p_target;
          node.R_opt_mat = node.anchor_R_target;
        } else {
          // Propagate previous keyframe's solved 6-DoF drift to initialize current node cleanly.
          const Drift6DoF prev_d = graph_nodes_.back().finalDrift6DoF();
          node.R_opt_mat = Drift6DoF::projectSO3(prev_d.R_corr * node.R_vio);
          node.p_opt = prev_d.R_corr * node.p_vio + prev_d.t;
        }
        const double seg = (kf.p_CinW_vio - keyframes_.back().p_CinW_vio).norm();
        cum_dist_m_.push_back(cum_dist_m_.back() + seg);
        const double dtr = (keyframes_.back().R_WC_vio.transpose() * kf.R_WC_vio).trace();
        const double dcos = std::clamp(0.5 * (dtr - 1.0), -1.0, 1.0);
        const double ddeg = std::acos(dcos) * (180.0 / M_PI);
        cum_rot_deg_.push_back(cum_rot_deg_.back() + (std::isfinite(ddeg) ? ddeg : 0.0));
      }

      const bool cur_is_fixed_anchor = node.is_fixed_anchor;
      const bool cur_has_patches = !kf.patches.empty() || !kf.wide_patches.empty();
      const bool cur_has_wide = kf.has_wide &&
          (!kf.wide_patches.empty() || (kf.wide_luma && !kf.wide_luma->empty()));
      const float cur_wide_sc = (kf.wide_luma_scale > 0.0f) ? kf.wide_luma_scale : kf.wide_patch_scale;
      const size_t cur_luma_bytes = kf.fullLumaBytes();
      keyframes_.push_back(std::move(kf));
      graph_nodes_.push_back(node);
      if (cur_has_wide) {
        wide_kf_count_.fetch_add(1, std::memory_order_relaxed);
        last_wide_scale_.store(cur_wide_sc, std::memory_order_relaxed);
      }
      if (cur_luma_bytes > 0) {
        luma_ram_bytes_ += cur_luma_bytes;
        if (luma_ram_bytes_ > luma_ram_budget_bytes_) {
          // Evict full luma buffers from every 2nd oldest non-fixed KF (keeping their 15x15/21x21
          // patches intact as graceful fallback) until total full-luma RAM returns within budget.
          for (int pass = 0; pass < 2 && luma_ram_bytes_ > luma_ram_budget_bytes_; ++pass) {
            bool drop_toggle = false;
            for (size_t li = 0; li + 1 < keyframes_.size() && luma_ram_bytes_ > luma_ram_budget_bytes_; ++li) {
              auto &lkf = keyframes_[li];
              if (lkf.is_fixed_anchor || lkf.is_prescan_anchor) continue;
              if (lkf.fullLumaBytes() == 0) continue;
              if (drop_toggle) {
                const size_t freed = lkf.clearFullLuma();
                luma_ram_bytes_ = (freed <= luma_ram_bytes_) ? (luma_ram_bytes_ - freed) : 0;
              }
              drop_toggle = !drop_toggle;
            }
          }
          for (size_t li = 0; li + 1 < keyframes_.size() && luma_ram_bytes_ > luma_ram_budget_bytes_; ++li) {
            auto &lkf = keyframes_[li];
            if (lkf.is_fixed_anchor || lkf.is_prescan_anchor) continue;
            const size_t freed = lkf.clearFullLuma();
            if (freed > 0) {
              luma_ram_bytes_ = (freed <= luma_ram_bytes_) ? (luma_ram_bytes_ - freed) : 0;
            }
          }
        }
      }
      if (cur_has_patches) {
        ++patch_kf_count_;
      }
      kf_count_.store((int)keyframes_.size(), std::memory_order_relaxed);

      // Fixed splat-locked keyframes are stored in the map as zero-drift targets for future
      // unlocked/dropout segments, but skip loop search while actively locked to the splat.
      // During Tight / Super-Tight capture (e.g. 4 mm / 1.0 deg -> 15+ KFs/s), 100% of KFs are
      // stored losslessly in `keyframes_` & `graph_nodes_` for Post-Scan RaCo BA while live
      // LighterGlue NPU loop-candidate matching runs at a steady physical cadence (>= 25 mm,
      // >= 6 deg, or >= 0.35 s) so live 60 Hz VIO NPU latency is never contended.
      const auto &cur = keyframes_[cur_idx];
      const bool cur_obj_mode = cur.roi_active;
      // Physical-travel loop gates & candidate diversity (spacing-invariant across 4 mm .. 50 mm KFs!).
      const int min_kf_gap = 4;
      const int lg_max_scored = cur_obj_mode ? 3 : 2;
      const int max_scored_cands = gpu_laser ? (cur_obj_mode ? 5 : 4) : lg_max_scored;
      const double min_cand_sep_dist_m = cur_obj_mode ? 0.075 : 0.120;
      const double min_cand_sep_rot_deg = cur_obj_mode ? 12.0 : 18.0;
      const double cur_cdist = cum_dist_m_[cur_idx];
      const double cur_crot = cum_rot_deg_[cur_idx];
      const bool cooldown_passed =
          (last_loop_kf_idx_ < 0) ||
          (last_loop_kf_idx_ < cur_idx &&
           ((cur_cdist - cum_dist_m_[last_loop_kf_idx_]) >= 0.020 ||
            (cur_crot - cum_rot_deg_[last_loop_kf_idx_]) >= 4.0));
      const bool loop_cadence_due =
          (last_loop_search_cum_dist_ < 0.0) ||
          ((cur_cdist - last_loop_search_cum_dist_) >= 0.025) ||
          ((cur_crot - last_loop_search_cum_rot_) >= 6.0) ||
          (cur.ts > 0.0 && last_loop_search_ts_ > 0.0 && (cur.ts - last_loop_search_ts_) >= 0.35);
      if (!skip_loop_search && !cur_is_fixed_anchor && loop_cadence_due &&
          cur_idx >= min_kf_gap && cooldown_passed) {
        last_loop_search_cum_dist_ = cur_cdist;
        last_loop_search_cum_rot_ = cur_crot;
        last_loop_search_ts_ = cur.ts;
        ++diag_.checks_run;
        if (cur_obj_mode) ++diag_.obj_mode_checks;
        // Score eligible older keyframes using global XFeat descriptor cosine similarity + geometry.
        const Drift6DoF cur_d = graph_nodes_[cur_idx].finalDrift6DoF();
        const Eigen::Vector3d cur_cam_opt = cur_d.R_corr * cur.p_CinW_vio + cur_d.t;
        const Eigen::Vector3d cur_look_opt = (cur_d.R_corr * cur.R_WC_vio).col(2);

        struct Cand { int idx; double score; };
        std::vector<Cand> scored;
        scored.reserve((size_t)(cur_idx - min_kf_gap + 1));
        int best_prox_idx = -1;
        double best_prox_dist = 0.35;

        for (int old_i = 0; old_i <= cur_idx - min_kf_gap; ++old_i) {
          const auto &old = keyframes_[old_i];
          const bool pair_obj = cur_obj_mode && old.roi_active;
          const double req_path_m = pair_obj ? OBJ_MIN_LOOP_PATH_DIST_M : MIN_LOOP_PATH_DIST_M;
          const double req_rot_deg = pair_obj ? OBJ_MIN_LOOP_CUM_ROT_DEG : MIN_LOOP_CUM_ROT_DEG;
          const double path_dist = cum_dist_m_[cur_idx] - cum_dist_m_[old_i];
          const double path_rot_deg = cum_rot_deg_[cur_idx] - cum_rot_deg_[old_i];
          if (path_dist < req_path_m && path_rot_deg < req_rot_deg) continue;
          const double cos_sim = dotGlobal(cur.global_desc, old.global_desc);

          const Drift6DoF old_d = graph_nodes_[old_i].finalDrift6DoF();
          const Eigen::Vector3d old_cam_opt = old_d.R_corr * old.p_CinW_vio + old_d.t;
          const Eigen::Vector3d old_look_opt = (old_d.R_corr * old.R_WC_vio).col(2);
          const double dist = (cur_cam_opt - old_cam_opt).norm();
          const double look_dot = cur_look_opt.dot(old_look_opt);

          // Always remember the closest 360° return keyframe within 35 cm & 45 deg even on low-texture objects
          // where global descriptor cosine similarity dips under laser exposure.
          if (dist < best_prox_dist && look_dot > 0.70 && cos_sim >= 0.20) {
            best_prox_dist = dist;
            best_prox_idx = old_i;
          }

          if (cos_sim < 0.40) continue;

          // Spatial proximity (< 1.5 m & viewing angle < 60 deg) OR very high global descriptor match (> 0.72).
          const bool near_geom = (dist < 1.50 && look_dot > 0.50);
          const bool strong_app = (cos_sim >= 0.72 && look_dot > 0.25);
          if (!near_geom && !strong_app) continue;

          const double geom_bonus = near_geom ? (0.25 * std::max(0.0, 1.0 - dist / 1.50)) : 0.0;
          const double anchor_bonus = graph_nodes_[old_i].is_fixed_anchor ? 0.08 : 0.0;
          // In On-Object Mode, softly prefer richer older keyframes over sparse boot keyframes
          // (< 25 3D anchors) so adjacent 60-120 anchor KFs win first without banning early KFs.
          const double density_penalty = (pair_obj && old.n_3d < 25) ? -0.10 : 0.0;
          scored.push_back({old_i, cos_sim + geom_bonus + anchor_bonus + density_penalty});
        }

        std::sort(scored.begin(), scored.end(), [](const Cand &a, const Cand &b) {
          return a.score > b.score;
        });
        auto candsPhysicallySeparated = [&](int idx_a, int idx_b) -> bool {
          if (idx_a == idx_b) return false;
          const double dd = std::fabs(cum_dist_m_[idx_a] - cum_dist_m_[idx_b]);
          const double dr = std::fabs(cum_rot_deg_[idx_a] - cum_rot_deg_[idx_b]);
          return dd >= min_cand_sep_dist_m || dr >= min_cand_sep_rot_deg;
        };
        for (const auto &c : scored) {
          bool far_from_chosen = true;
          for (int prev_c : cand_indices) {
            if (!candsPhysicallySeparated(c.idx, prev_c)) { far_from_chosen = false; break; }
          }
          if (far_from_chosen) {
            cand_indices.push_back(c.idx);
            if ((int)lg_cand_indices.size() < lg_max_scored) {
              lg_cand_indices.push_back(c.idx);
            }
            if ((int)cand_indices.size() >= max_scored_cands) break;
          }
        }
        if (best_prox_idx >= 0) {
          bool already_covered = false;
          for (int prev_c : cand_indices) {
            if (!candsPhysicallySeparated(best_prox_idx, prev_c)) { already_covered = true; break; }
          }
          if (!already_covered) cand_indices.push_back(best_prox_idx);

          bool lg_already_covered = false;
          for (int prev_c : lg_cand_indices) {
            if (!candsPhysicallySeparated(best_prox_idx, prev_c)) { lg_already_covered = true; break; }
          }
          if (!lg_already_covered) lg_cand_indices.push_back(best_prox_idx);
        }
        if (cand_indices.empty()) ++diag_.rej_no_cand;
      }
    }

    if (cand_indices.empty()) return;

    // Two-stage candidate verification outside map_mtx_ so export/reads never block:
    //   Stage 1: Fast CPU NEON MNN64 across all candidates (~0.5 ms each, ZERO HTP contention,
    //            ZERO sleep). If a candidate verifies cleanly, skip HTP LighterGlue completely!
    //   Stage 2: HTP LighterGlue fallback on the top 2 (3 OBJ) candidates only when MNN64 did not
    //            verify (e.g. wide oblique viewpoints), sleeping only between actual HTP LG calls.
    LoopEdge6DoF cand_edge;
    LoopEventRecord ev;
    LoopAttemptRecord cand_att;
    bool have_cand = false;
    bool cand_uw_zncc_rolled_back = false;
    std::vector<int> pairs_buf(static_cast<size_t>(LOOP_MAX_KF_KP) * 2, 0);

    for (int old_i : cand_indices) {
      if (kf_gen != reset_gen_.load(std::memory_order_acquire)) return;
      VirtualAnchorKeyframe old_kf, cur_kf;
      PoseGraphNode6DoF old_node_snap, cur_node_snap;
      double path_len_m = 0.0;
      bool obj_mode = false;
      if (!loadCandidateKeyframes(old_i, cur_idx, kf_gen, old_kf, cur_kf,
                                  old_node_snap, cur_node_snap, path_len_m, obj_mode)) {
        continue;
      }
      if (cur_kf.n_kp <= 0 || old_kf.n_kp <= 0 ||
          static_cast<int>(cur_kf.desc.size()) < cur_kf.n_kp * LOOP_DESC_DIM ||
          static_cast<int>(old_kf.desc.size()) < old_kf.n_kp * LOOP_DESC_DIM) {
        continue;
      }
      const int n_mnn = matchMnn64Fast(
          cur_kf.desc.data(), cur_kf.n_kp,
          old_kf.desc.data(), old_kf.n_kp,
          pairs_buf.data(), LOOP_MAX_KF_KP);
      if (n_mnn < MIN_CPU_MNN_PAIRS) continue;

      LoopEdge6DoF edge;
      LoopEventRecord cand_ev;
      LoopAttemptRecord att;
      bool uw_rolled_back = false;
      if (verifyCandidateFromPairs(
              old_kf, cur_kf, old_node_snap, cur_node_snap,
              old_i, cur_idx, path_len_m, obj_mode, kf_gen,
              pairs_buf.data(), n_mnn, /*used_cpu_mnn=*/true, /*record_rejections=*/!lg_ready,
              edge, cand_ev, att, uw_rolled_back)) {
        recordRawMatchTrace(kf_gen, old_i, cur_idx, pairs_buf.data(), n_mnn);
        cand_edge = edge;
        ev = cand_ev;
        cand_att = att;
        cand_uw_zncc_rolled_back = uw_rolled_back;
        have_cand = true;
        break;  // Verified cleanly on CPU MNN64 — zero HTP LighterGlue contention!
      }
    }

    if (!have_cand && lg_ready) {
      for (int old_i : lg_cand_indices) {
        if (kf_gen != reset_gen_.load(std::memory_order_acquire)) return;
        VirtualAnchorKeyframe old_kf, cur_kf;
        PoseGraphNode6DoF old_node_snap, cur_node_snap;
        double path_len_m = 0.0;
        bool obj_mode = false;
        if (!loadCandidateKeyframes(old_i, cur_idx, kf_gen, old_kf, cur_kf,
                                    old_node_snap, cur_node_snap, path_len_m, obj_mode)) {
          continue;
        }
        const int n_pairs = match_fn_(
            cur_kf.kp.data(), cur_kf.desc.data(), cur_kf.n_kp,
            old_kf.kp.data(), old_kf.desc.data(), old_kf.n_kp,
            pairs_buf.data(), LOOP_MAX_KF_KP);
        if (n_pairs >= 8) {
          recordRawMatchTrace(kf_gen, old_i, cur_idx, pairs_buf.data(), n_pairs);
        }
        LoopEdge6DoF edge;
        LoopEventRecord cand_ev;
        LoopAttemptRecord att;
        bool uw_rolled_back = false;
        if (verifyCandidateFromPairs(
                old_kf, cur_kf, old_node_snap, cur_node_snap,
                old_i, cur_idx, path_len_m, obj_mode, kf_gen,
                pairs_buf.data(), n_pairs, /*used_cpu_mnn=*/false, /*record_rejections=*/true,
                edge, cand_ev, att, uw_rolled_back)) {
          cand_edge = edge;
          ev = cand_ev;
          cand_att = att;
          cand_uw_zncc_rolled_back = uw_rolled_back;
          have_cand = true;
          break;  // One solid loop edge per keyframe is enough!
        }
      }
    }

    if (!have_cand) return;

    // 2-hit temporal confirmation + trial-solve 6-DoF SE(3) pose graph consensus with soft IMU
    // gravity priors: require two independent nearby keyframes to predict the same world drift
    // before mutating the pose graph, filtering out isolated PnP noise.
    Drift6DoF new_target6;
    double solved_shift_mm = 0.0;
    double solved_tilt_deg = 0.0;
    int total_loops = 0;
    double solve_ms = 0.0;
    double solved_sig_mm = 2.5;
    double solved_min_dcs = 1.0;
    bool accepted = false;
    uint64_t ba_gen_commit = 0;
    {
      std::lock_guard<std::mutex> mlk(map_mtx_);
      if (kf_gen != reset_gen_.load(std::memory_order_acquire)) return;
      ba_gen_commit = ba_gen_.load(std::memory_order_acquire);
      if (cur_idx >= (int)graph_nodes_.size() || cand_edge.from_idx >= (int)graph_nodes_.size()) return;
      if (ev.used_cpu_mnn) ++diag_.cpu_mnn_hits; else ++diag_.lg_hits;
      if (ev.uw_zncc_inliers > 0) ++diag_.uw_zncc_hits;
      if (cand_uw_zncc_rolled_back) ++diag_.uw_zncc_rollbacks;

      // Prune stale unconfirmed hits older than BOTH CONFIRM_MAX_KF_GAP keyframes AND 22 cm / 45 deg
      // physical travel so Tight / Super-Tight (e.g. 4 mm) keyframe spacing never expires hit #1
      // before the next 25 mm loop-search cadence runs.
      pending_loops_.erase(
          std::remove_if(pending_loops_.begin(), pending_loops_.end(), [&](const PendingLoopHit &h) {
            if (h.cur_kf < 0 || h.cur_kf >= cur_idx) return true;
            if ((cur_idx - h.cur_kf) <= CONFIRM_MAX_KF_GAP) return false;
            const double d_travel = cum_dist_m_[cur_idx] - cum_dist_m_[h.cur_kf];
            const double d_rot = cum_rot_deg_[cur_idx] - cum_rot_deg_[h.cur_kf];
            return d_travel > 0.22 || d_rot > 45.0;
          }),
          pending_loops_.end());

      const double confirm_pos_m = ev.obj_mode ? OBJ_CONFIRM_MAX_POS_DIFF_M : CONFIRM_MAX_POS_DIFF_M;
      const double confirm_yaw_deg = ev.obj_mode ? OBJ_CONFIRM_MAX_YAW_DIFF_DEG : CONFIRM_MAX_YAW_DIFF_DEG;
      const double graph_confirm_pos_m = ev.obj_mode ? OBJ_GRAPH_CONFIRM_MAX_POS_DIFF_M : GRAPH_CONFIRM_MAX_POS_DIFF_M;
      const double graph_confirm_yaw_deg = ev.obj_mode ? OBJ_GRAPH_CONFIRM_MAX_YAW_DIFF_DEG : GRAPH_CONFIRM_MAX_YAW_DIFF_DEG;
      const double max_cons_pos_m = ev.obj_mode ? OBJ_MAX_CONSENSUS_POS_ERR_M : MAX_CONSENSUS_POS_ERR_M;
      const double max_cons_yaw_deg = ev.obj_mode ? OBJ_MAX_CONSENSUS_YAW_ERR_DEG : MAX_CONSENSUS_YAW_ERR_DEG;
      const double max_any_edge_m = ev.obj_mode ? OBJ_MAX_ANY_EDGE_RES_M : MAX_ANY_EDGE_RES_M;

      const Drift6DoF cur_implied = PoseGraph6DoF::impliedWorldDrift(
          graph_nodes_[cand_edge.from_idx], graph_nodes_[cur_idx], cand_edge);
      bool confirmed = false;
      bool graph_confirmed = false;
      bool has_partner = false;
      PendingLoopHit partner{};
      int confirmed_prev_kf = -1;
      double confirmed_pos_mm = 0.0;
      double confirmed_rot_deg = 0.0;
      for (const auto &ph : pending_loops_) {
        double pd_m = 0.0, rd_deg = 0.0;
        if (PoseGraph6DoF::driftsAgreeAt(
                ph.implied_drift, cur_implied, graph_nodes_[cur_idx].p_vio,
                confirm_pos_m, confirm_yaw_deg, pd_m, rd_deg)) {
          confirmed = true;
          has_partner = true;
          partner = ph;
          confirmed_prev_kf = ph.cur_kf;
          confirmed_pos_mm = pd_m * 1000.0;
          confirmed_rot_deg = rd_deg;
          break;
        }
      }
      // Graph-confirmed acceptance: once >=1 loop is established, a verified follow-up loop that
      // agrees directly with the already-closed pose graph joins immediately (subject to full
      // trial-solve consensus verification below) instead of stalling alone in pending.
      if (!confirmed && !loop_edges_.empty()) {
        double pd_m = 0.0, rd_deg = 0.0;
        if (PoseGraph6DoF::driftsAgreeAt(
                graph_nodes_[cur_idx].finalDrift6DoF(), cur_implied, graph_nodes_[cur_idx].p_vio,
                graph_confirm_pos_m, graph_confirm_yaw_deg, pd_m, rd_deg)) {
          confirmed = true;
          graph_confirmed = true;
          confirmed_pos_mm = pd_m * 1000.0;
          confirmed_rot_deg = rd_deg;
        }
      }
      if (!confirmed) {
        if (pending_loops_.size() >= 6) pending_loops_.erase(pending_loops_.begin());
        pending_loops_.push_back({cur_idx, cand_edge.from_idx, cur_implied, cand_edge});
        ++diag_.pending_queued;
        cand_att.reason = "pending";
        if (attempt_log_.size() < 96) attempt_log_.push_back(cand_att);
        VLLOG("LOOP pending #1 (kf=%d->%d, inl=%d, reproj=%.2fpx, grav=%.2fdeg, imp=%.1fmm/%.2fdeg) — awaiting 2nd hit",
              cand_edge.from_idx, cur_idx, cand_edge.inliers,
              ev.reproj_px, ev.grav_err_deg, ev.implied_shift_mm, ev.implied_yaw_deg);
        return;
      }

      double prior_mean_err = 0.0;
      double prior_max_err = 0.0;
      if (!loop_edges_.empty()) {
        for (const auto &pe : loop_edges_) {
          double pm = 0.0, rr = 0.0;
          PoseGraph6DoF::edgeResidual(graph_nodes_, pe, pm, rr);
          prior_mean_err += pm;
          prior_max_err = std::max(prior_max_err, pm);
        }
        prior_mean_err /= (double)loop_edges_.size();
      }

      std::vector<PoseGraphNode6DoF> trial_nodes = graph_nodes_;
      std::vector<LoopEdge6DoF> trial_edges = loop_edges_;
      if (has_partner && partner.cur_kf >= 0 && partner.cur_kf < cur_idx &&
          partner.old_kf >= 0 && partner.old_kf < (int)graph_nodes_.size() &&
          (partner.cur_kf - last_loop_kf_idx_) >= MIN_LOOP_COOLDOWN_KFS) {
        trial_edges.push_back(partner.edge);
      }
      trial_edges.push_back(cand_edge);

      auto t0 = std::chrono::steady_clock::now();
      double sig_m = 0.0025;
      double min_dcs = 1.0;
      const bool solved = PoseGraph6DoF::solve(trial_nodes, trial_edges, 25, &sig_m, &min_dcs);
      solve_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      solved_sig_mm = sig_m * 1000.0;
      solved_min_dcs = min_dcs;
      if (solved) {
        bool consistent = true;
        if (!loop_edges_.empty()) {
          double cand_pm = 0.0, cand_rr = 0.0;
          PoseGraph6DoF::edgeResidual(trial_nodes, cand_edge, cand_pm, cand_rr);
          const double cand_rdeg = cand_rr * (180.0 / M_PI);
          double post_prior_mean = 0.0;
          double post_max_err = cand_pm;
          for (const auto &pe : loop_edges_) {
            double pm = 0.0, rr = 0.0;
            PoseGraph6DoF::edgeResidual(trial_nodes, pe, pm, rr);
            post_prior_mean += pm;
            post_max_err = std::max(post_max_err, pm);
          }
          post_prior_mean /= (double)loop_edges_.size();
          if (cand_pm > max_cons_pos_m ||
              cand_rdeg > max_cons_yaw_deg ||
              (post_prior_mean - prior_mean_err) > MAX_PRIOR_RESIDUAL_INCREASE_M ||
              (post_max_err > max_any_edge_m && post_max_err > prior_max_err + 0.001)) {
            consistent = false;
            ++diag_.rej_consensus;
            cand_att.reason = "consensus";
            if (attempt_log_.size() < 96) attempt_log_.push_back(cand_att);
            VLLOGW("LOOP rejected (kf=%d->%d, inl=%d): contradicts 6-DoF graph consensus (cand=%.1fmm/%.2fdeg, priorMean=%.1f->%.1fmm, max=%.1f->%.1fmm)",
                   cand_edge.from_idx, cur_idx, cand_edge.inliers,
                   cand_pm * 1000.0, cand_rdeg,
                   prior_mean_err * 1000.0, post_prior_mean * 1000.0,
                   prior_max_err * 1000.0, post_max_err * 1000.0);
          }
        }
        if (consistent) {
          graph_nodes_ = std::move(trial_nodes);
          loop_edges_ = std::move(trial_edges);
          pending_loops_.clear();
          last_loop_kf_idx_ = cur_idx;
          last_loop_kf_atomic_.store(cur_idx, std::memory_order_relaxed);
          last_inliers_.store(cand_edge.inliers, std::memory_order_relaxed);
          new_target6 = graph_nodes_.back().finalDrift6DoF();
          solved_shift_mm = (graph_nodes_.back().p_opt - graph_nodes_.back().p_vio).norm() * 1000.0;
          solved_tilt_deg = graph_nodes_.back().tiltDeltaDeg();
          total_loops = (int)loop_edges_.size();
          ev.solved_shift_mm = solved_shift_mm;
          ev.solved_yaw_deg = std::fabs(new_target6.yaw) * (180.0 / M_PI);
          if (loop_events_.size() < 256) loop_events_.push_back(ev);
          ++diag_.accepted;
          if (ev.obj_mode) ++diag_.obj_mode_accepted;
          cand_att.reason = "accepted";
          if (attempt_log_.size() < 96) attempt_log_.push_back(cand_att);
          accepted = true;
          if (graph_confirmed) {
            VLLOG("LOOP confirmed by 6-DoF pose graph (agree=%.1fmm/%.2fdeg)", confirmed_pos_mm, confirmed_rot_deg);
          } else {
            VLLOG("LOOP confirmed by kf=%d (agree=%.1fmm/%.2fdeg)", confirmed_prev_kf, confirmed_pos_mm, confirmed_rot_deg);
          }
        }
      }
    }

    if (accepted &&
        kf_gen == reset_gen_.load(std::memory_order_acquire) &&
        ba_gen_commit == ba_gen_.load(std::memory_order_acquire)) {
      const double drift_mm = solved_shift_mm;
      const double drift_deg = std::fabs(new_target6.yaw) * (180.0 / M_PI);
      {
        std::lock_guard<std::mutex> dlk(drift_mtx_);
        if (kf_gen != reset_gen_.load(std::memory_order_acquire) ||
            ba_gen_commit != ba_gen_.load(std::memory_order_acquire)) return;
        target_drift6_ = new_target6;
        has_loop_ = true;
      }
      loop_count_.store(total_loops, std::memory_order_relaxed);
      last_drift_mm_.store((float)drift_mm, std::memory_order_relaxed);
      last_drift_yaw_deg_.store((float)drift_deg, std::memory_order_relaxed);
      VLLOG("LOOP #%d closed%s [%s] (kf=%d->%d, inl=%d, roi=%d, uwZ=%d, wide=%d/%d@%.1fx, grav=%.2fdeg, reproj=%.2fpx): shift=%.1f mm, yaw=%.2f deg, tilt=%.2f deg (sig=%.2fmm, minDCS=%.2f, 6DoF graph %.2f ms)",
            total_loops, ev.obj_mode ? " [OBJ-RaCo]" : " [RaCo]",
            ev.used_cpu_mnn ? "MNN64" : "LG",
            cand_edge.from_idx, cur_idx, cand_edge.inliers, ev.roi_inliers,
            ev.uw_zncc_inliers, ev.wide_inliers, ev.wide_cands, ev.wide_scale,
            ev.grav_err_deg, ev.reproj_px, drift_mm, drift_deg, solved_tilt_deg,
            solved_sig_mm, solved_min_dcs, solve_ms);
    }
  }

  void recordRejectedAttempt(uint64_t expected_gen, int LoopDiagStats::*counter, const LoopAttemptRecord &att, bool log_row) {
    std::lock_guard<std::mutex> mlk(map_mtx_);
    if (expected_gen != reset_gen_.load(std::memory_order_acquire)) return;
    ++(diag_.*counter);
    if (log_row && attempt_log_.size() < 96) {
      attempt_log_.push_back(att);
    }
  }

  void recordRawMatchTrace(uint64_t expected_gen, int old_i, int cur_i, const int *pairs, int n_pairs) {
    if (!pairs || n_pairs < 8) return;
    std::lock_guard<std::mutex> mlk(map_mtx_);
    if (expected_gen == reset_gen_.load(std::memory_order_acquire) && match_traces_.size() < 256) {
      RawMatchTrace tr;
      tr.old_kf = old_i;
      tr.cur_kf = cur_i;
      tr.pairs.resize(static_cast<size_t>(n_pairs) * 2);
      for (int k = 0; k < n_pairs * 2; ++k) tr.pairs[k] = static_cast<int32_t>(pairs[k]);
      match_traces_.push_back(std::move(tr));
    }
  }

  bool loadCandidateKeyframes(
      int old_i, int cur_i, uint64_t expected_gen,
      VirtualAnchorKeyframe &old_kf, VirtualAnchorKeyframe &cur_kf,
      PoseGraphNode6DoF &old_node, PoseGraphNode6DoF &cur_node,
      double &path_len_m, bool &obj_mode) {
    std::lock_guard<std::mutex> mlk(map_mtx_);
    if (expected_gen != reset_gen_.load(std::memory_order_acquire)) return false;
    if (old_i < 0 || cur_i >= (int)keyframes_.size() || cur_i >= (int)graph_nodes_.size() || old_i >= cur_i) {
      return false;
    }
    old_kf = keyframes_[old_i];
    cur_kf = keyframes_[cur_i];
    old_node = graph_nodes_[old_i];
    cur_node = graph_nodes_[cur_i];
    obj_mode = cur_kf.roi_active && old_kf.roi_active;
    const double req_path_m = obj_mode ? OBJ_MIN_LOOP_PATH_DIST_M : MIN_LOOP_PATH_DIST_M;
    const double req_rot_deg = obj_mode ? OBJ_MIN_LOOP_CUM_ROT_DEG : MIN_LOOP_CUM_ROT_DEG;
    const double raw_path_dist = cum_dist_m_[cur_i] - cum_dist_m_[old_i];
    const double raw_path_rot_deg = cum_rot_deg_[cur_i] - cum_rot_deg_[old_i];
    if (raw_path_dist < req_path_m && raw_path_rot_deg < req_rot_deg) return false;
    path_len_m = std::max(0.20, raw_path_dist);
    return true;
  }

  bool verifyCandidateFromPairs(
      const VirtualAnchorKeyframe &old_kf,
      const VirtualAnchorKeyframe &cur_kf,
      const PoseGraphNode6DoF &old_node,
      const PoseGraphNode6DoF &cur_node,
      int old_i,
      int cur_i,
      double path_len_m,
      bool obj_mode,
      uint64_t expected_gen,
      const int *pairs,
      int n_pairs,
      bool used_cpu_mnn,
      bool record_rejections,
      LoopEdge6DoF &out_edge,
      LoopEventRecord &out_ev,
      LoopAttemptRecord &out_att,
      bool &out_uw_zncc_rolled_back) {
    out_uw_zncc_rolled_back = false;
    int old_near3d = 0;
    for (int i = 0; i < old_kf.n_kp && i < (int)old_kf.has_3d.size() && i < (int)old_kf.p3d_cam.size(); ++i) {
      if (old_kf.has_3d[i] && old_kf.p3d_cam[i].allFinite() &&
          old_kf.p3d_cam[i].z() >= 0.08f && old_kf.p3d_cam[i].z() <= MAX_PNP_ANCHOR_DEPTH_M) {
        ++old_near3d;
      }
    }
    out_att = LoopAttemptRecord{};
    out_att.old_kf = old_i;
    out_att.cur_kf = cur_i;
    out_att.old_n3d_near = old_near3d;
    out_att.obj_mode = obj_mode;
    out_att.path_m = path_len_m;
    out_att.pairs = n_pairs;

    if (!pairs || n_pairs < MIN_PNP_INLIERS_WITH_EPI) {
      out_att.reason = "pairs";
      if (record_rejections) {
        recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_pairs, out_att, n_pairs >= 12);
      }
      return false;
    }

    // Bidirectional 3D-2D correspondences with per-keypoint RaCo-C 2x2 anisotropic sqrt-info
    // whitening + optional 3x3 locked-anchor covariance propagation (total least squares),
    // deduplicated by unique matched pair `k` so `MIN_PNP_INLIERS` reflects distinct 3D landmarks.
    struct BiCorr {
      int cur_kp = -1;
      int old_kp = -1;
      bool has_old3d = false;
      bool has_cur3d = false;
      bool has_old_cov3d = false;
      bool has_cur_cov3d = false;
      bool in_roi = false;
      Eigen::Vector3d p3_old = Eigen::Vector3d::Zero();
      Eigen::Vector2d un_cur = Eigen::Vector2d::Zero();
      Eigen::Vector3d p3_cur = Eigen::Vector3d::Zero();
      Eigen::Vector2d un_old = Eigen::Vector2d::Zero();
      Eigen::Matrix3d cov3d_old = Eigen::Matrix3d::Zero();
      Eigen::Matrix3d cov3d_cur = Eigen::Matrix3d::Zero();
      Eigen::Matrix2d W_cur = Eigen::Matrix2d::Identity();
      Eigen::Matrix2d W_old = Eigen::Matrix2d::Identity();
      double s_fwd = 1.0;
      double s_rev = 1.0;
      Eigen::Matrix2d M_fwd = Eigen::Matrix2d::Identity();
      Eigen::Matrix2d M_rev = Eigen::Matrix2d::Identity();
    };
    std::vector<BiCorr> bi_corrs;
    std::vector<Eigen::Vector3d> fwd_obj;
    std::vector<Eigen::Vector2d> fwd_img;
    std::vector<Eigen::Vector3d> rev_obj;
    std::vector<Eigen::Vector2d> rev_img;
    bi_corrs.reserve((size_t)n_pairs);
    fwd_obj.reserve((size_t)n_pairs);
    fwd_img.reserve((size_t)n_pairs);
    rev_obj.reserve((size_t)n_pairs);
    rev_img.reserve((size_t)n_pairs);
    const bool have_cur_cov = ((int)cur_kf.cov.size() >= cur_kf.n_kp * 3);
    const bool have_old_cov = ((int)old_kf.cov.size() >= old_kf.n_kp * 3);
    const bool have_cur_roi = cur_kf.roi_active && ((int)cur_kf.in_roi.size() >= cur_kf.n_kp);
    const bool have_old_roi = old_kf.roi_active && ((int)old_kf.in_roi.size() >= old_kf.n_kp);
    std::vector<Eigen::Vector2d> all_un_cur, all_un_old;
    all_un_cur.reserve((size_t)n_pairs);
    all_un_old.reserve((size_t)n_pairs);
    for (int k = 0; k < n_pairs; ++k) {
      const int a = pairs[k * 2];      // index in cur_kf
      const int b = pairs[k * 2 + 1];  // index in old_kf
      if (a < 0 || a >= cur_kf.n_kp || b < 0 || b >= old_kf.n_kp) continue;
      const Eigen::Vector2d un_cur_k(cur_kf.un[a * 2], cur_kf.un[a * 2 + 1]);
      const Eigen::Vector2d un_old_k(old_kf.un[b * 2], old_kf.un[b * 2 + 1]);
      if (un_cur_k.allFinite() && un_old_k.allFinite()) {
        all_un_cur.push_back(un_cur_k);
        all_un_old.push_back(un_old_k);
      }

      bool ok_old = false;
      bool old_laser_upgraded = false;
      Eigen::Vector3d p3_old = Eigen::Vector3d::Zero();
      if (b < (int)old_kf.has_3d.size() && b < (int)old_kf.p3d_cam.size() && old_kf.has_3d[b]) {
        const Eigen::Vector3f &p3 = old_kf.p3d_cam[b];
        // Reject distant >1.8 m Ultrawide landmarks whose 16 mm baseline depth error is 200+ mm
        // and injects fake 10-20 mm PnP translation shifts across viewpoints.
        if (p3.allFinite() && p3.z() >= 0.08f && p3.z() <= MAX_PNP_ANCHOR_DEPTH_M) {
          ok_old = true;
          p3_old = p3.cast<double>();
        }
      }
      // Phase 3C: Upgrade live loop-closure 3D depth using calibrated millimeter laser_z_m when valid
      // (`0.08 < z < 1.2 m` and consistent within 25 mm if stereo/multi-view exists, or direct if missing).
      if (b < (int)old_kf.laser_z_m.size()) {
        const float lz = old_kf.laser_z_m[static_cast<size_t>(b)];
        if (std::isfinite(lz) && lz > 0.08f && lz < 1.20f) {
          const double lzd = static_cast<double>(lz);
          if (!ok_old || std::fabs(lzd - p3_old.z()) <= 0.025) {
            p3_old = Eigen::Vector3d(un_old_k.x() * lzd, un_old_k.y() * lzd, lzd);
            ok_old = p3_old.allFinite();
            old_laser_upgraded = ok_old;
          }
        }
      }

      bool ok_cur = false;
      bool cur_laser_upgraded = false;
      Eigen::Vector3d p3_cur = Eigen::Vector3d::Zero();
      if (a < (int)cur_kf.has_3d.size() && a < (int)cur_kf.p3d_cam.size() && cur_kf.has_3d[a]) {
        const Eigen::Vector3f &p3 = cur_kf.p3d_cam[a];
        if (p3.allFinite() && p3.z() >= 0.08f && p3.z() <= MAX_PNP_ANCHOR_DEPTH_M) {
          ok_cur = true;
          p3_cur = p3.cast<double>();
        }
      }
      if (a < (int)cur_kf.laser_z_m.size()) {
        const float lz = cur_kf.laser_z_m[static_cast<size_t>(a)];
        if (std::isfinite(lz) && lz > 0.08f && lz < 1.20f) {
          const double lzd = static_cast<double>(lz);
          if (!ok_cur || std::fabs(lzd - p3_cur.z()) <= 0.025) {
            p3_cur = Eigen::Vector3d(un_cur_k.x() * lzd, un_cur_k.y() * lzd, lzd);
            ok_cur = p3_cur.allFinite();
            cur_laser_upgraded = ok_cur;
          }
        }
      }

      if (!ok_old && !ok_cur) continue;
      BiCorr bc;
      bc.cur_kp = a;
      bc.old_kp = b;
      bc.has_old3d = ok_old;
      bc.has_cur3d = ok_cur;
      bc.in_roi = (have_cur_roi && cur_kf.in_roi[a] != 0) || (have_old_roi && old_kf.in_roi[b] != 0);
      bc.p3_old = p3_old;
      bc.un_cur = un_cur_k;
      bc.p3_cur = p3_cur;
      bc.un_old = un_old_k;

      Eigen::Matrix2d W_cur = Eigen::Matrix2d::Identity();
      if (have_cur_cov) {
        computeRacoSqrtInfo(cur_kf.cov[a * 3], cur_kf.cov[a * 3 + 1], cur_kf.cov[a * 3 + 2], W_cur);
      }
      Eigen::Matrix2d W_old = Eigen::Matrix2d::Identity();
      if (have_old_cov) {
        computeRacoSqrtInfo(old_kf.cov[b * 3], old_kf.cov[b * 3 + 1], old_kf.cov[b * 3 + 2], W_old);
      }
      const double roi_sc = obj_mode ? (bc.in_roi ? 1.25 : 0.85) : 1.0;
      const double s_fwd = obj_mode && ok_old ? (objectDepthWeight(p3_old.z()) * roi_sc) : 1.0;
      const double s_rev = obj_mode && ok_cur ? (objectDepthWeight(p3_cur.z()) * roi_sc) : 1.0;
      bc.W_cur = W_cur;
      bc.W_old = W_old;
      bc.s_fwd = s_fwd;
      bc.s_rev = s_rev;
      bc.M_fwd = s_fwd * W_cur;
      bc.M_rev = s_rev * W_old;
      if (ok_old && old_laser_upgraded) {
        const double s_xy = std::max(0.0005, (1.2 / std::max(150.0, fx_640_)) * p3_old.z());
        const double s_z = std::max(0.0012, 0.003 * p3_old.z());
        bc.cov3d_old = Eigen::Vector3d(s_xy * s_xy, s_xy * s_xy, s_z * s_z).asDiagonal();
        bc.has_old_cov3d = true;
      } else if (ok_old && b < (int)old_kf.p3d_cov_cam.size()) {
        const auto &c = old_kf.p3d_cov_cam[static_cast<size_t>(b)];
        if (c[0] > 0.0f && c[3] > 0.0f && c[5] > 0.0f) {
          bc.cov3d_old << c[0], c[1], c[2],
                          c[1], c[3], c[4],
                          c[2], c[4], c[5];
          if (bc.cov3d_old.allFinite()) bc.has_old_cov3d = true;
        }
      }
      if (ok_cur && cur_laser_upgraded) {
        const double s_xy = std::max(0.0005, (1.2 / std::max(150.0, fx_640_)) * p3_cur.z());
        const double s_z = std::max(0.0012, 0.003 * p3_cur.z());
        bc.cov3d_cur = Eigen::Vector3d(s_xy * s_xy, s_xy * s_xy, s_z * s_z).asDiagonal();
        bc.has_cur_cov3d = true;
      } else if (ok_cur && a < (int)cur_kf.p3d_cov_cam.size()) {
        const auto &c = cur_kf.p3d_cov_cam[static_cast<size_t>(a)];
        if (c[0] > 0.0f && c[3] > 0.0f && c[5] > 0.0f) {
          bc.cov3d_cur << c[0], c[1], c[2],
                          c[1], c[3], c[4],
                          c[2], c[4], c[5];
          if (bc.cov3d_cur.allFinite()) bc.has_cur_cov3d = true;
        }
      }
      bi_corrs.push_back(bc);

      if (ok_old) {
        fwd_obj.push_back(p3_old);
        fwd_img.push_back(bc.un_cur);
      }
      if (ok_cur) {
        rev_obj.push_back(p3_cur);
        rev_img.push_back(bc.un_old);
      }
    }
    const int n_unique = (int)bi_corrs.size();
    out_att.p3d = n_unique;
    // Phase 2B: Allow sparse-3D hybrid rescue (`up2p + up1p2pl + refine_hybrid_pose`) down to
    // 1-2 valid 3D anchors whenever backed by >= MIN_EPIPOLAR_INLIERS 2D-2D LighterGlue matches.
#if !defined(VIO_LOOP_HOST_TEST) || defined(VIO_LOOP_HOST_POSELIB)
    const bool allow_sparse_hybrid =
        (n_unique >= 1 && (int)all_un_cur.size() >= MIN_EPIPOLAR_INLIERS &&
         cur_kf.R_WC_vio.allFinite() && old_kf.R_WC_vio.allFinite());
#else
    const bool allow_sparse_hybrid = false;
#endif
    if (n_unique < MIN_PNP_INLIERS_WITH_EPI && !allow_sparse_hybrid) {
      out_att.reason = "p3d";
      if (record_rejections) {
        recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_p3d, out_att, out_att.p3d >= 10);
      }
      return false;
    }

    constexpr double PNP_INLIER_PX = 2.6;
    const float reproj_norm = (float)(PNP_INLIER_PX / fx_640_);

    auto skew3 = [](const Eigen::Vector3d &v) -> Eigen::Matrix3d {
      Eigen::Matrix3d S;
      S << 0.0, -v.z(), v.y(),
           v.z(), 0.0, -v.x(),
          -v.y(), v.x(), 0.0;
      return S;
    };
    auto expSO3 = [&](const Eigen::Vector3d &w) -> Eigen::Matrix3d {
      const double th = w.norm();
      if (th < 1e-9) return Eigen::Matrix3d::Identity() + skew3(w);
      const Eigen::Matrix3d K_w = skew3(w / th);
      return Eigen::Matrix3d::Identity() + std::sin(th) * K_w + (1.0 - std::cos(th)) * (K_w * K_w);
    };

    const Eigen::Matrix3d R_vio_co = cur_kf.R_WC_vio.transpose() * old_kf.R_WC_vio;
    const Eigen::Vector3d t_vio_co = cur_kf.R_WC_vio.transpose() * (old_kf.p_CinW_vio - cur_kf.p_CinW_vio);
    const bool have_vio_prior = R_vio_co.allFinite() && t_vio_co.allFinite();

    auto tryRansacSeed = [&](const std::vector<Eigen::Vector3d> &obj,
                             const std::vector<Eigen::Vector2d> &img,
                             bool invert_to_cur_old,
                             Eigen::Matrix3d &R_out,
                             Eigen::Vector3d &t_out) -> bool {
      if ((int)obj.size() < 6) return false;
      std::vector<poselib::Point3D> pObj;
      std::vector<poselib::Point2D> pImg;
      pObj.reserve(obj.size());
      pImg.reserve(img.size());
      for (size_t k = 0; k < obj.size(); ++k) {
        pObj.emplace_back(obj[k].x(), obj[k].y(), obj[k].z());
        pImg.emplace_back(img[k].x(), img[k].y());
      }
      // PoseLib LambdaTwist P3P MSAC LO-RANSAC (PROSAC + VIO initial-model score) + Cauchy LM.
      poselib::RansacOptions ransacOpt;
      ransacOpt.max_iterations = 600;
      ransacOpt.min_iterations = 60;
      ransacOpt.success_prob = 0.995;
      ransacOpt.max_reproj_error = reproj_norm;
      ransacOpt.progressive_sampling = true;
      ransacOpt.score_initial_model = have_vio_prior;
      ransacOpt.seed = 42;

      poselib::CameraPose pose;
      if (have_vio_prior) {
        if (invert_to_cur_old) {
          pose.q = poselib::rotmat_to_quat(R_vio_co.transpose());
          pose.t = -R_vio_co.transpose() * t_vio_co;
        } else {
          pose.q = poselib::rotmat_to_quat(R_vio_co);
          pose.t = t_vio_co;
        }
      }
      std::vector<char> inliers;
      const poselib::RansacStats stats = poselib::ransac_pnp(pImg, pObj, ransacOpt, &pose, &inliers);
      if (stats.num_inliers < 6 || inliers.size() != obj.size()) return false;

      std::vector<poselib::Point3D> iobj;
      std::vector<poselib::Point2D> iimg;
      iobj.reserve(stats.num_inliers);
      iimg.reserve(stats.num_inliers);
      for (size_t r = 0; r < inliers.size(); ++r) {
        if (inliers[r]) {
          iobj.push_back(pObj[r]);
          iimg.push_back(pImg[r]);
        }
      }
      poselib::BundleOptions bundleOpt;
      bundleOpt.loss_type = poselib::BundleOptions::CAUCHY;
      bundleOpt.loss_scale = reproj_norm;
      poselib::bundle_adjust(iimg, iobj, &pose, bundleOpt);

      const Eigen::Matrix3d R_raw = pose.R();
      const Eigen::Vector3d t_raw = pose.t;
      if (!R_raw.allFinite() || !t_raw.allFinite()) return false;
      if (invert_to_cur_old) {
        // P_old = R_raw * P_cur + t_raw  =>  P_cur = R_raw^T * P_old - R_raw^T * t_raw
        R_out = R_raw.transpose();
        t_out = -R_out * t_raw;
      } else {
        R_out = R_raw;
        t_out = t_raw;
      }
      return R_out.allFinite() && t_out.allFinite();
    };

#if !defined(VIO_LOOP_HOST_TEST) || defined(VIO_LOOP_HOST_POSELIB)
    // Phase 2B: Upright Hybrid PoseLib LO-RANSAC (up2p + up1p2pl + refine_hybrid_pose) jointly
    // fusing 3D anchors + 2D-2D LighterGlue matches + IMU gravity, rescuing sparse-3D & gravity-
    // sensitive loops down to 1-2 valid 3D anchors with PROSAC + VIO initial-model seeding.
    auto uprightRotFromGravityLoop = [](const Eigen::Vector3d &g_in) -> Eigen::Matrix3d {
      const Eigen::Vector3d g = g_in.normalized();
      const Eigen::Vector3d y(0.0, 1.0, 0.0);
      const Eigen::Vector3d v = g.cross(y);
      const double c = std::clamp(g.dot(y), -1.0, 1.0);
      if (v.norm() < 1e-9) {
        return (c > 0.0) ? Eigen::Matrix3d::Identity()
                         : Eigen::AngleAxisd(M_PI, Eigen::Vector3d::UnitX()).toRotationMatrix();
      }
      return Eigen::AngleAxisd(std::acos(c), v.normalized()).toRotationMatrix();
    };

    class UprightHybridPoseEstimator {
     public:
      UprightHybridPoseEstimator(const poselib::RansacOptions &opt,
                                 const std::vector<poselib::Point2D> &x2d3d,
                                 const std::vector<poselib::Point3D> &X3d,
                                 const std::vector<poselib::Point2D> &x2d_q,
                                 const std::vector<poselib::Point2D> &x2d_m,
                                 const Eigen::Vector3d &g_cam_in,
                                 const Eigen::Vector3d &g_world_in,
                                 double epi_thr,
                                 const Eigen::Matrix3d &R_al_c,
                                 const Eigen::Matrix3d &R_al_w)
          : opt(opt),
            x3(x2d3d),
            X3(X3d),
            xq(x2d_q),
            xm(x2d_m),
            g_cam(g_cam_in.normalized()),
            g_world(g_world_in.normalized()),
            epi_thresh(epi_thr),
            R_align_cam(R_al_c),
            R_align_w(R_al_w),
            rng(opt.seed) {
        V_map_w.resize(xm.size());
        for (size_t i = 0; i < xm.size(); ++i) {
          V_map_w[i] = (R_align_w * xm[i].homogeneous().normalized()).normalized();
        }
        num_data = x3.size() + xq.size();
        sample_sz = (x3.size() >= 2 && xq.size() < 2) ? 2 : 3;
        if (x3.size() >= 2) {
          sampler_up2p = std::make_unique<poselib::RandomSampler>(
              x3.size(), 2, opt.seed, opt.progressive_sampling, opt.max_prosac_iterations);
        }
        if (xq.size() >= 2) {
          sampler_epi2 = std::make_unique<poselib::RandomSampler>(
              xq.size(), 2, opt.seed + 1337u, opt.progressive_sampling, opt.max_prosac_iterations);
        }
        s2_buf.resize(2);
      }

      void generate_models(std::vector<poselib::CameraPose> *models) {
        models->clear();
        const bool can_up2p = (x3.size() >= 2);
        const bool can_up1p2pl = (x3.size() >= 1 && xq.size() >= 2);
        if (!can_up2p && !can_up1p2pl) return;

        const double p_hybrid = !can_up2p ? 1.0 : (!can_up1p2pl ? 0.0 : (x3.size() <= 8 ? 0.65 : 0.35));
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        if (u01(rng) < p_hybrid) {
          // PROSAC-weighted preference for top-ranked 3D anchors in early draws.
          size_t i0 = 0;
          if (x3.size() > 1) {
            const size_t pool3 = (opt.progressive_sampling && draw_cnt_ < 40)
                ? std::min(x3.size(), std::max<size_t>(2, (draw_cnt_ / 2) + 2))
                : x3.size();
            std::uniform_int_distribution<size_t> d3(0, pool3 - 1);
            i0 = d3(rng);
          }
          ++draw_cnt_;
          sampler_epi2->generate_sample(&s2_buf);
          const size_t j0 = s2_buf[0];
          const size_t j1 = s2_buf[1];

          std::vector<Eigen::Vector3d> xp = {R_align_cam * x3[i0].homogeneous().normalized()};
          std::vector<Eigen::Vector3d> Xp = {R_align_w * X3[i0]};
          std::vector<Eigen::Vector3d> xl = {
              R_align_cam * xq[j0].homogeneous().normalized(),
              R_align_cam * xq[j1].homogeneous().normalized(),
          };
          std::vector<Eigen::Vector3d> Xl = {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
          std::vector<Eigen::Vector3d> Vl = {V_map_w[j0], V_map_w[j1]};

          poselib::CameraPoseVector aligned;
          poselib::up1p2pl(xp, Xp, xl, Xl, Vl, &aligned);
          for (const auto &ap : aligned) {
            const Eigen::Matrix3d R_raw = R_align_cam.transpose() * ap.R() * R_align_w;
            const Eigen::Vector3d t_raw = R_align_cam.transpose() * ap.t;
            if (!R_raw.allFinite() || !t_raw.allFinite()) continue;
            poselib::CameraPose p;
            p.q = poselib::rotmat_to_quat(R_raw);
            p.t = t_raw;
            models->push_back(p);
          }
        } else {
          sampler_up2p->generate_sample(&s2_buf);
          std::vector<Eigen::Vector3d> xs = {
              x3[s2_buf[0]].homogeneous().normalized(),
              x3[s2_buf[1]].homogeneous().normalized()};
          std::vector<Eigen::Vector3d> Xs = {X3[s2_buf[0]], X3[s2_buf[1]]};
          poselib::up2p(xs, Xs, g_cam, g_world, models);
        }
      }

      double score_model(const poselib::CameraPose &pose, size_t *inlier_count) const {
        size_t inl3 = 0, inl2 = 0;
        const double s3 = !x3.empty()
            ? poselib::compute_msac_score(pose, x3, X3, opt.max_reproj_error * opt.max_reproj_error, &inl3)
            : 0.0;
        const double s2 = !xq.empty()
            ? poselib::compute_sampson_msac_score(pose, xm, xq, epi_thresh * epi_thresh, &inl2)
            : 0.0;
        *inlier_count = inl3 + inl2;
        return s3 + 0.5 * s2;
      }

      void refine_model(poselib::CameraPose *pose) const {
        if (xq.empty()) {
          poselib::BundleOptions bopt;
          bopt.loss_type = poselib::BundleOptions::TRUNCATED_LE_ZACH;
          bopt.loss_scale = opt.max_reproj_error;
          bopt.max_iterations = 20;
          poselib::bundle_adjust(x3, X3, pose, bopt);
          return;
        }
        poselib::PairwiseMatches pm;
        pm.cam_id1 = 0;
        pm.cam_id2 = 0;
        pm.x1 = xm;
        pm.x2 = xq;
        std::vector<poselib::PairwiseMatches> mvec = {pm};
        std::vector<poselib::CameraPose> map_ext(1);  // identity map camera at old_kf
        poselib::BundleOptions bopt;
        bopt.loss_type = poselib::BundleOptions::TRUNCATED_LE_ZACH;
        bopt.loss_scale = opt.max_reproj_error;
        bopt.max_iterations = 20;
        poselib::refine_hybrid_pose(x3, X3, mvec, map_ext, pose, bopt, epi_thresh);
      }

      size_t sample_sz = 3;
      size_t num_data = 0;

     private:
      const poselib::RansacOptions &opt;
      const std::vector<poselib::Point2D> &x3;
      const std::vector<poselib::Point3D> &X3;
      const std::vector<poselib::Point2D> &xq;
      const std::vector<poselib::Point2D> &xm;
      Eigen::Vector3d g_cam, g_world;
      double epi_thresh;
      Eigen::Matrix3d R_align_cam, R_align_w;
      std::vector<Eigen::Vector3d> V_map_w;
      std::unique_ptr<poselib::RandomSampler> sampler_up2p;
      std::unique_ptr<poselib::RandomSampler> sampler_epi2;
      std::vector<size_t> s2_buf;
      size_t draw_cnt_ = 0;
      std::mt19937 rng;
    };

    auto tryHybridSeed = [&](const std::vector<Eigen::Vector3d> &obj,
                             const std::vector<Eigen::Vector2d> &img,
                             const std::vector<Eigen::Vector2d> &x_q,
                             const std::vector<Eigen::Vector2d> &x_m,
                             const Eigen::Vector3d &g_q,
                             const Eigen::Vector3d &g_m,
                             bool invert_to_cur_old,
                             Eigen::Matrix3d &R_out,
                             Eigen::Vector3d &t_out) -> bool {
      if (obj.empty() || (obj.size() < 2 && x_q.size() < 2)) return false;
      if (!g_q.allFinite() || !g_m.allFinite() || g_q.norm() < 0.5 || g_m.norm() < 0.5) return false;
      std::vector<poselib::Point3D> pObj(obj.begin(), obj.end());
      std::vector<poselib::Point2D> pImg(img.begin(), img.end());
      std::vector<poselib::Point2D> pxQ(x_q.begin(), x_q.end());
      std::vector<poselib::Point2D> pxM(x_m.begin(), x_m.end());

      const double epi_thr = 2.5 / std::max(150.0, fx_640_);
      poselib::RansacOptions hOpt;
      hOpt.max_iterations = 450;
      hOpt.min_iterations = 40;
      hOpt.success_prob = 0.995;
      hOpt.max_reproj_error = reproj_norm;
      hOpt.max_epipolar_error = epi_thr;
      hOpt.progressive_sampling = true;
      hOpt.score_initial_model = have_vio_prior;
      hOpt.seed = 42;

      poselib::CameraPose pose;
      if (have_vio_prior) {
        if (invert_to_cur_old) {
          pose.q = poselib::rotmat_to_quat(R_vio_co.transpose());
          pose.t = -R_vio_co.transpose() * t_vio_co;
        } else {
          pose.q = poselib::rotmat_to_quat(R_vio_co);
          pose.t = t_vio_co;
        }
      }
      const Eigen::Matrix3d R_al_c = uprightRotFromGravityLoop(g_q);
      const Eigen::Matrix3d R_al_w = uprightRotFromGravityLoop(g_m);
      UprightHybridPoseEstimator est(hOpt, pImg, pObj, pxQ, pxM, g_q, g_m, epi_thr, R_al_c, R_al_w);
      const poselib::RansacStats stats = poselib::ransac(est, hOpt, &pose);
      if (stats.num_inliers < 4 || !pose.R().allFinite() || !pose.t.allFinite()) return false;

      // Full 6-DoF hybrid Cauchy refinement over all 3D anchors + 2D-2D matches.
      if (!pxQ.empty()) {
        poselib::PairwiseMatches pm;
        pm.cam_id1 = 0;
        pm.cam_id2 = 0;
        pm.x1 = pxM;
        pm.x2 = pxQ;
        std::vector<poselib::PairwiseMatches> mvec = {pm};
        std::vector<poselib::CameraPose> map_ext(1);
        poselib::BundleOptions bOpt;
        bOpt.loss_type = poselib::BundleOptions::CAUCHY;
        bOpt.loss_scale = reproj_norm;
        bOpt.max_iterations = 25;
        poselib::refine_hybrid_pose(pImg, pObj, mvec, map_ext, &pose, bOpt, epi_thr);
      }

      const Eigen::Matrix3d R_raw = pose.R();
      const Eigen::Vector3d t_raw = pose.t;
      if (!R_raw.allFinite() || !t_raw.allFinite()) return false;
      if (invert_to_cur_old) {
        R_out = R_raw.transpose();
        t_out = -R_out * t_raw;
      } else {
        R_out = R_raw;
        t_out = t_raw;
      }
      return R_out.allFinite() && t_out.allFinite();
    };
#endif

    // Joint symmetric 6-DoF SE(3) Levenberg-Marquardt minimizing RaCo-C 2x2 anisotropic
    // + propagated 3x3 locked-anchor covariance-whitened Huber bidirectional residuals.
    auto runJointLM = [&](const std::vector<BiCorr> &corrs,
                          Eigen::Matrix3d &R_co,
                          Eigen::Vector3d &t_co,
                          const std::vector<int> &active_idx,
                          const std::vector<uint8_t> &dir_mask,
                          double huber_px,
                          int max_iters,
                          Eigen::Matrix<double, 6, 6> *out_H_cam = nullptr) {
      auto evalCost = [&](const Eigen::Matrix3d &R, const Eigen::Vector3d &t) -> double {
        const Eigen::Matrix3d Roc = R.transpose();
        double cost = 0.0;
        for (size_t ii = 0; ii < active_idx.size(); ++ii) {
          const auto &bc = corrs[active_idx[ii]];
          const uint8_t dm = dir_mask[ii];
          if ((dm & 1) && bc.has_old3d) {
            const Eigen::Vector3d q = R * bc.p3_old + t;
            if (!q.allFinite() || q.z() <= 0.05) return 1e18;
            const double inv_z = 1.0 / q.z();
            const Eigen::Vector2d r_px((q.x() * inv_z - bc.un_cur.x()) * fx_640_,
                                       (q.y() * inv_z - bc.un_cur.y()) * fx_640_);
            Eigen::Matrix2d M_eff = bc.M_fwd;
            if (bc.has_old_cov3d) {
              Eigen::Matrix<double, 2, 3> Jp;
              Jp << fx_640_ * inv_z, 0.0, -fx_640_ * q.x() * inv_z * inv_z,
                    0.0, fx_640_ * inv_z, -fx_640_ * q.y() * inv_z * inv_z;
              computeEffectiveSqrtInfoWith3dCov(bc.W_cur, bc.s_fwd, true, bc.cov3d_old, Jp, R, M_eff);
            }
            const double e = (M_eff * r_px).norm();
            cost += (e <= huber_px) ? (0.5 * e * e) : (huber_px * (e - 0.5 * huber_px));
          }
          if ((dm & 2) && bc.has_cur3d) {
            const Eigen::Vector3d p = Roc * (bc.p3_cur - t);
            if (!p.allFinite() || p.z() <= 0.05) return 1e18;
            const double inv_z = 1.0 / p.z();
            const Eigen::Vector2d r_px((p.x() * inv_z - bc.un_old.x()) * fx_640_,
                                       (p.y() * inv_z - bc.un_old.y()) * fx_640_);
            Eigen::Matrix2d M_eff = bc.M_rev;
            if (bc.has_cur_cov3d) {
              Eigen::Matrix<double, 2, 3> Jp;
              Jp << fx_640_ * inv_z, 0.0, -fx_640_ * p.x() * inv_z * inv_z,
                    0.0, fx_640_ * inv_z, -fx_640_ * p.y() * inv_z * inv_z;
              computeEffectiveSqrtInfoWith3dCov(bc.W_old, bc.s_rev, true, bc.cov3d_cur, Jp, Roc, M_eff);
            }
            const double e = (M_eff * r_px).norm();
            cost += (e <= huber_px) ? (0.5 * e * e) : (huber_px * (e - 0.5 * huber_px));
          }
        }
        return cost;
      };
      double lm_lambda = 1e-3;
      double cur_cost = evalCost(R_co, t_co);
      for (int iter = 0; iter < max_iters; ++iter) {
        Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
        const Eigen::Matrix3d Roc = R_co.transpose();
        for (size_t ii = 0; ii < active_idx.size(); ++ii) {
          const auto &bc = corrs[active_idx[ii]];
          const uint8_t dm = dir_mask[ii];
          if ((dm & 1) && bc.has_old3d) {
            const Eigen::Vector3d q = R_co * bc.p3_old + t_co;
            if (q.z() > 0.05) {
              const double inv_z = 1.0 / q.z();
              const Eigen::Vector2d r_px((q.x() * inv_z - bc.un_cur.x()) * fx_640_,
                                         (q.y() * inv_z - bc.un_cur.y()) * fx_640_);
              Eigen::Matrix<double, 2, 3> Jp;
              Jp << fx_640_ * inv_z, 0.0, -fx_640_ * q.x() * inv_z * inv_z,
                    0.0, fx_640_ * inv_z, -fx_640_ * q.y() * inv_z * inv_z;
              Eigen::Matrix2d M_eff = bc.M_fwd;
              if (bc.has_old_cov3d) {
                computeEffectiveSqrtInfoWith3dCov(bc.W_cur, bc.s_fwd, true, bc.cov3d_old, Jp, R_co, M_eff);
              }
              const Eigen::Vector2d r_w = M_eff * r_px;
              const double e = r_w.norm();
              const double w = (e > huber_px) ? (huber_px / e) : 1.0;
              Eigen::Matrix<double, 2, 6> J;
              J.block<2, 3>(0, 0) = -Jp * skew3(q);
              J.block<2, 3>(0, 3) = Jp;
              const Eigen::Matrix<double, 2, 6> Jw = M_eff * J;
              H.noalias() += w * (Jw.transpose() * Jw);
              g.noalias() += w * (Jw.transpose() * r_w);
            }
          }
          if ((dm & 2) && bc.has_cur3d) {
            const Eigen::Vector3d p = Roc * (bc.p3_cur - t_co);
            if (p.z() > 0.05) {
              const double inv_z = 1.0 / p.z();
              const Eigen::Vector2d r_px((p.x() * inv_z - bc.un_old.x()) * fx_640_,
                                         (p.y() * inv_z - bc.un_old.y()) * fx_640_);
              Eigen::Matrix<double, 2, 3> Jp;
              Jp << fx_640_ * inv_z, 0.0, -fx_640_ * p.x() * inv_z * inv_z,
                    0.0, fx_640_ * inv_z, -fx_640_ * p.y() * inv_z * inv_z;
              Eigen::Matrix2d M_eff = bc.M_rev;
              if (bc.has_cur_cov3d) {
                computeEffectiveSqrtInfoWith3dCov(bc.W_old, bc.s_rev, true, bc.cov3d_cur, Jp, Roc, M_eff);
              }
              const Eigen::Vector2d r_w = M_eff * r_px;
              const double e = r_w.norm();
              const double w = (e > huber_px) ? (huber_px / e) : 1.0;
              const Eigen::Matrix<double, 2, 3> JpR = Jp * Roc;
              Eigen::Matrix<double, 2, 6> J;
              J.block<2, 3>(0, 0) = JpR * skew3(bc.p3_cur);
              J.block<2, 3>(0, 3) = -JpR;
              const Eigen::Matrix<double, 2, 6> Jw = M_eff * J;
              H.noalias() += w * (Jw.transpose() * Jw);
              g.noalias() += w * (Jw.transpose() * r_w);
            }
          }
        }
        Eigen::Matrix<double, 6, 6> H_damped = H;
        for (int d = 0; d < 6; ++d) {
          H_damped(d, d) += lm_lambda * std::max(1.0, H(d, d)) + 1e-6;
        }
        const Eigen::Matrix<double, 6, 1> dx = H_damped.ldlt().solve(-g);
        if (!dx.allFinite()) break;
        const Eigen::Matrix3d dR = expSO3(dx.head<3>());
        const Eigen::Matrix3d R_try = dR * R_co;
        const Eigen::Vector3d t_try = dR * t_co + dx.tail<3>();
        const double try_cost = evalCost(R_try, t_try);
        if (try_cost < cur_cost) {
          R_co = R_try;
          t_co = t_try;
          cur_cost = try_cost;
          lm_lambda = std::max(1e-6, lm_lambda * 0.3);
          if (dx.norm() < 1e-7) {
            if (out_H_cam) *out_H_cam = H;
            break;
          }
        } else {
          lm_lambda = std::min(1e4, lm_lambda * 5.0);
        }
        if (out_H_cam && iter + 1 == max_iters) {
          *out_H_cam = H;
        }
      }
    };

    // Independent bidirectional inlier scorer: when a matched pair has 3D depth in both keyframes,
    // keep whichever direction(s) project cleanly within PNP_INLIER_PX (so a noisy depth on one side
    // never discards a clean 0.8 px landmark on the other side, and LM only fits the inlier side).
    auto evalBiInliers = [&](const std::vector<BiCorr> &corrs,
                             const Eigen::Matrix3d &R_co,
                             const Eigen::Vector3d &t_co,
                             std::vector<int> &inlier_indices,
                             std::vector<uint8_t> &inlier_dirs,
                             double &med_px_out) -> int {
      inlier_indices.clear();
      inlier_dirs.clear();
      std::vector<double> errs;
      errs.reserve(corrs.size() * 2);
      const Eigen::Matrix3d R_oc = R_co.transpose();
      constexpr double PNP_MAHAL_GATE = 2.85;
      constexpr double PNP_EUCL_CAP_PX = 3.2;
      for (int i = 0; i < (int)corrs.size(); ++i) {
        const auto &bc = corrs[i];
        bool ok_fwd = false, ok_rev = false;
        double e_fwd = 99.0, e_rev = 99.0;
        if (bc.has_old3d) {
          const Eigen::Vector3d q = R_co * bc.p3_old + t_co;
          if (q.allFinite() && q.z() > 0.05) {
            const double inv_z = 1.0 / q.z();
            const Eigen::Vector2d r_px((q.x() * inv_z - bc.un_cur.x()) * fx_640_,
                                       (q.y() * inv_z - bc.un_cur.y()) * fx_640_);
            e_fwd = r_px.norm();
            Eigen::Matrix2d M_eff = bc.W_cur;
            if (bc.has_old_cov3d) {
              Eigen::Matrix<double, 2, 3> Jp;
              Jp << fx_640_ * inv_z, 0.0, -fx_640_ * q.x() * inv_z * inv_z,
                    0.0, fx_640_ * inv_z, -fx_640_ * q.y() * inv_z * inv_z;
              computeEffectiveSqrtInfoWith3dCov(bc.W_cur, 1.0, true, bc.cov3d_old, Jp, R_co, M_eff);
            }
            const double e_m = (M_eff * r_px).norm();
            ok_fwd = std::isfinite(e_fwd) && std::isfinite(e_m) &&
                     e_fwd <= PNP_EUCL_CAP_PX && e_m <= PNP_MAHAL_GATE;
          }
        }
        if (bc.has_cur3d) {
          const Eigen::Vector3d p = R_oc * (bc.p3_cur - t_co);
          if (p.allFinite() && p.z() > 0.05) {
            const double inv_z = 1.0 / p.z();
            const Eigen::Vector2d r_px((p.x() * inv_z - bc.un_old.x()) * fx_640_,
                                       (p.y() * inv_z - bc.un_old.y()) * fx_640_);
            e_rev = r_px.norm();
            Eigen::Matrix2d M_eff = bc.W_old;
            if (bc.has_cur_cov3d) {
              Eigen::Matrix<double, 2, 3> Jp;
              Jp << fx_640_ * inv_z, 0.0, -fx_640_ * p.x() * inv_z * inv_z,
                    0.0, fx_640_ * inv_z, -fx_640_ * p.y() * inv_z * inv_z;
              computeEffectiveSqrtInfoWith3dCov(bc.W_old, 1.0, true, bc.cov3d_cur, Jp, R_oc, M_eff);
            }
            const double e_m = (M_eff * r_px).norm();
            ok_rev = std::isfinite(e_rev) && std::isfinite(e_m) &&
                     e_rev <= PNP_EUCL_CAP_PX && e_m <= PNP_MAHAL_GATE;
          }
        }
        const uint8_t dm = (ok_fwd ? 1u : 0u) | (ok_rev ? 2u : 0u);
        if (dm != 0) {
          inlier_indices.push_back(i);
          inlier_dirs.push_back(dm);
          if (ok_fwd) errs.push_back(e_fwd);
          if (ok_rev) errs.push_back(e_rev);
        }
      }
      if (!errs.empty()) {
        std::nth_element(errs.begin(), errs.begin() + errs.size() / 2, errs.end());
        med_px_out = errs[errs.size() / 2];
      } else {
        med_px_out = 99.0;
      }
      return (int)inlier_indices.size();
    };

    Eigen::Matrix3d R_cur_old = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_cur_old = Eigen::Vector3d::Zero();
    std::vector<int> best_inliers;
    std::vector<uint8_t> best_dirs;
    double best_med_px = 99.0;
    bool have_seed = false;
    bool used_hybrid_seed = false;

    auto considerSeed = [&](const Eigen::Matrix3d &R_cand, const Eigen::Vector3d &t_cand, bool from_hybrid = false) {
      if (!R_cand.allFinite() || !t_cand.allFinite()) return;
      std::vector<int> cand_inl;
      std::vector<uint8_t> cand_dirs;
      double cand_med = 99.0;
      const int n_inl = evalBiInliers(bi_corrs, R_cand, t_cand, cand_inl, cand_dirs, cand_med);
      if (n_inl > (int)best_inliers.size() ||
          (n_inl == (int)best_inliers.size() && n_inl > 0 && cand_med < best_med_px)) {
        R_cur_old = R_cand;
        t_cur_old = t_cand;
        best_inliers = std::move(cand_inl);
        best_dirs = std::move(cand_dirs);
        best_med_px = cand_med;
        have_seed = true;
        used_hybrid_seed = from_hybrid;
      }
    };

    Eigen::Matrix3d R_cand;
    Eigen::Vector3d t_cand;
#if !defined(VIO_LOOP_HOST_TEST) || defined(VIO_LOOP_HOST_POSELIB)
    // Seed 0 (Phase 2B): Upright Hybrid PoseLib (`up2p + up1p2pl + refine_hybrid_pose`) combining
    // 3D anchors + 2D-2D LighterGlue matches + IMU gravity (PROSAC + VIO initial-model score).
    if (cur_kf.R_WC_vio.allFinite() && old_kf.R_WC_vio.allFinite()) {
      const Eigen::Vector3d g_cur = (cur_kf.R_WC_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0)).normalized();
      const Eigen::Vector3d g_old = (old_kf.R_WC_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0)).normalized();
      if (tryHybridSeed(fwd_obj, fwd_img, all_un_cur, all_un_old, g_cur, g_old,
                        /*invert_to_cur_old=*/false, R_cand, t_cand)) {
        considerSeed(R_cand, t_cand, /*from_hybrid=*/true);
      }
      if (tryHybridSeed(rev_obj, rev_img, all_un_old, all_un_cur, g_old, g_cur,
                        /*invert_to_cur_old=*/true, R_cand, t_cand)) {
        considerSeed(R_cand, t_cand, /*from_hybrid=*/true);
      }
    }
#endif
    // Seed 1 & 2: Blind bidirectional PoseLib P3P LO-RANSAC fallback (works even if gravity drifted).
    if (tryRansacSeed(fwd_obj, fwd_img, /*invert_to_cur_old=*/false, R_cand, t_cand)) {
      considerSeed(R_cand, t_cand, false);
    }
    if (tryRansacSeed(rev_obj, rev_img, /*invert_to_cur_old=*/true, R_cand, t_cand)) {
      considerSeed(R_cand, t_cand, false);
    }
    // Seed 3: VIO relative pose + coarse-to-fine bidirectional Huber 6-DoF LM across ALL pairs
    // simultaneously (recovers high-inlier optima even when fwd_obj & rev_obj each have < 12 pts).
    if (n_unique >= 6) {
      Eigen::Matrix3d R_vio_seed = cur_kf.R_WC_vio.transpose() * old_kf.R_WC_vio;
      Eigen::Vector3d t_vio_seed = cur_kf.R_WC_vio.transpose() * (old_kf.p_CinW_vio - cur_kf.p_CinW_vio);
      if (R_vio_seed.allFinite() && t_vio_seed.allFinite()) {
        std::vector<int> all_idx(bi_corrs.size());
        for (int i = 0; i < (int)bi_corrs.size(); ++i) all_idx[i] = i;
        std::vector<uint8_t> all_dirs(bi_corrs.size(), 3u);
        runJointLM(bi_corrs, R_vio_seed, t_vio_seed, all_idx, all_dirs, 8.0, 12);
        runJointLM(bi_corrs, R_vio_seed, t_vio_seed, all_idx, all_dirs, 2.5, 12);
        considerSeed(R_vio_seed, t_vio_seed, false);
      }
    }

    const int min_seed_inliers = (allow_sparse_hybrid && used_hybrid_seed) ? 1 : 6;
    if (!have_seed || (int)best_inliers.size() < min_seed_inliers) {
      out_att.inliers = (int)best_inliers.size();
      out_att.reason = "inl";
      if (record_rejections) {
        recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_pnp_inl, out_att, out_att.inliers >= 12);
      }
      return false;
    }

    // Final tight Huber 6-DoF SE(3) LM refinement over the winning seed's verified bidirectional inliers
    // (skip 3D-only LM in sparse hybrid mode < 6 3D anchors since refine_hybrid_pose already jointly
    // refined 3D + 2D-2D epipolar residuals). Retain final 6x6 J^T W J Hessian for PoseGraph6DoF!
    Eigen::Matrix<double, 6, 6> H_cam_final = Eigen::Matrix<double, 6, 6>::Zero();
    bool has_H_cam_final = false;
    if ((int)best_inliers.size() >= 6) {
      runJointLM(bi_corrs, R_cur_old, t_cur_old, best_inliers, best_dirs, 1.5, 12, &H_cam_final);
      has_H_cam_final = H_cam_final.allFinite() && H_cam_final.norm() > 1e-6;
    }

    // Re-score final unique bidirectional inliers & median reprojection error after joint LM.
    int final_inliers = evalBiInliers(bi_corrs, R_cur_old, t_cur_old, best_inliers, best_dirs, best_med_px);

    auto gravErrDegLocal = [&](const Eigen::Matrix3d &R_co) -> double {
      const Eigen::Matrix3d R_wc = old_kf.R_WC_vio * R_co.transpose();
      const Eigen::Vector3d up_imu = cur_kf.R_WC_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
      const Eigen::Vector3d up_pnp = R_wc.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
      return std::acos(std::clamp(up_imu.dot(up_pnp), -1.0, 1.0)) * (180.0 / M_PI);
    };

    // Live UW 15x15 ZNCC Sub-Pixel Polish: promotes already-captured 960x720 cam0 patches into
    // live inverse-compositional 37-px circular ZNCC alignment BEFORE Wide 21x21 ZNCC so BOTH
    // UW-only (3D Scan Box!) edges and Wide-seeded dual edges overcome 384x288 RaCo quantization.
    // Protected by strict rollback guards (count >= 10, RMSE non-degradation, <= 8 mm / 1.5 deg).
    int uw_zncc_inliers = 0;
    {
      constexpr size_t kPA = static_cast<size_t>(OfflineGlobalRacoBa::kPatchArea);
      const bool kfs_have_uw_patches =
          final_inliers >= MIN_PNP_INLIERS_WITH_EPI &&
          cur_kf.patch_scale >= 0.5f && std::isfinite(cur_kf.patch_scale) &&
          old_kf.patch_scale >= 0.5f && std::isfinite(old_kf.patch_scale) &&
          !cur_kf.patches.empty() && !old_kf.patches.empty() &&
          (int)cur_kf.patch_valid.size() >= cur_kf.n_kp &&
          (int)old_kf.patch_valid.size() >= old_kf.n_kp &&
          cur_kf.patches.size() >= static_cast<size_t>(cur_kf.n_kp) * kPA &&
          old_kf.patches.size() >= static_cast<size_t>(old_kf.n_kp) * kPA &&
          (int)cur_kf.kp.size() >= cur_kf.n_kp * 2 &&
          (int)old_kf.kp.size() >= old_kf.n_kp * 2;

      if (kfs_have_uw_patches) {
        OfflineGlobalRacoBa::Camera cam0_hint;
        bool has_cam0_hint = false;
        {
          std::lock_guard<std::mutex> clk(cam0_mtx_);
          has_cam0_hint = has_cam0_;
          cam0_hint = cam0_;
        }
        OfflineGlobalRacoBa::Camera c0_old, c0_cur;
        inferCam0FromKeyframes(old_kf, &cur_kf, fx_640_, c0_old, has_cam0_hint ? &cam0_hint : nullptr);
        inferCam0FromKeyframes(cur_kf, &old_kf, fx_640_, c0_cur, has_cam0_hint ? &cam0_hint : nullptr);

        auto tryAlignUwPair = [&](const VirtualAnchorKeyframe &kf_s, int kp_s,
                                  const OfflineGlobalRacoBa::Camera &c0_s,
                                  const Eigen::Vector3d &X_s,
                                  const VirtualAnchorKeyframe &kf_t, int kp_t,
                                  const OfflineGlobalRacoBa::Camera &c0_t,
                                  const Eigen::Vector3d &X_t,
                                  const Eigen::Matrix3d &R_ts,
                                  const Eigen::Vector2d &un_t_orig,
                                  Eigen::Vector2d &out_un_t) -> bool {
          if (!X_s.allFinite() || !X_t.allFinite() ||
              X_s.z() < 0.08 || X_s.z() > MAX_PNP_ANCHOR_DEPTH_M ||
              X_t.z() < 0.08 || X_t.z() > MAX_PNP_ANCHOR_DEPTH_M) {
            return false;
          }
          if (kp_s < 0 || kp_s >= kf_s.n_kp || kp_t < 0 || kp_t >= kf_t.n_kp) return false;
          if (kf_s.patch_valid[kp_s] == 0 || kf_t.patch_valid[kp_t] == 0) return false;
          const double xs = X_s.x() / X_s.z();
          const double ys = X_s.y() / X_s.z();
          const double xt = X_t.x() / X_t.z();
          const double yt = X_t.y() / X_t.z();
          if (xs * xs + ys * ys > 4.0 || xt * xt + yt * yt > 4.0) return false;

          const Eigen::Vector2d uv_s_proj = c0_s.projectNormalized(xs, ys);
          const Eigen::Vector2d uv_s_kp(double(kf_s.kp[kp_s * 2]), double(kf_s.kp[kp_s * 2 + 1]));
          const Eigen::Vector2d duv_s = uv_s_proj - uv_s_kp;
          if (!duv_s.allFinite() || duv_s.norm() > 2.5) return false;

          const Eigen::Vector3d vs = (-X_s).normalized();
          const Eigen::Vector3d vt = (-R_ts.transpose() * X_t).normalized();
          if (vs.dot(vt) < 0.707) return false;  // <= 45 deg view angle
          const Eigen::Vector3d n_s = (vs + vt).normalized();
          const Eigen::Vector3d m_s = -n_s;
          const double D_s = m_s.dot(X_s);
          if (!std::isfinite(D_s) || D_s <= 0.1 * X_s.norm()) return false;

          OfflineGlobalRacoBa::PatchTemplate tpl;
          const uint8_t *p_s = kf_s.patches.data() + static_cast<size_t>(kp_s) * kPA;
          if (!OfflineGlobalRacoBa::buildPatchTemplate(p_s, tpl)) {
            return false;
          }

          Eigen::Matrix<double, 3, 2> dP_s;
          dP_s.col(0) = Eigen::Vector3d(X_s.z(), 0.0, 0.0) - (X_s.z() / D_s) * m_s.x() * X_s;
          dP_s.col(1) = Eigen::Vector3d(0.0, X_s.z(), 0.0) - (X_s.z() / D_s) * m_s.y() * X_s;
          const Eigen::Matrix<double, 3, 2> dP_t = R_ts * dP_s;
          const double iz_t = 1.0 / X_t.z();
          Eigen::Matrix<double, 2, 3> J_proj_t;
          J_proj_t << iz_t, 0.0, -xt * iz_t,
                      0.0, iz_t, -yt * iz_t;
          const Eigen::Matrix2d H_norm = J_proj_t * dP_t;
          const Eigen::Matrix2d Jd_s = c0_s.distortJacobian(xs, ys);
          const Eigen::Matrix2d Jd_t = c0_t.distortJacobian(xt, yt);
          const double sc_s = double(kf_s.patch_scale);
          const double sc_t = double(kf_t.patch_scale);
          Eigen::Matrix2d K_hi_s, K_hi_t;
          K_hi_s.row(0) = (c0_s.fx * sc_s) * Jd_s.row(0);
          K_hi_s.row(1) = (c0_s.fy * sc_s) * Jd_s.row(1);
          K_hi_t.row(0) = (c0_t.fx * sc_t) * Jd_t.row(0);
          K_hi_t.row(1) = (c0_t.fy * sc_t) * Jd_t.row(1);
          const double det_ks = K_hi_s.determinant();
          if (!std::isfinite(det_ks) || std::fabs(det_ks) < 1e-6) return false;
          const Eigen::Matrix2d A = K_hi_t * H_norm * K_hi_s.inverse();

          const double detA = A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0);
          if (!std::isfinite(detA) || detA <= 0.0) return false;
          const double s1 = A.squaredNorm();
          const double discA = std::sqrt(std::max(0.0, s1 * s1 - 4.0 * detA * detA));
          const double sv_max = std::sqrt(0.5 * (s1 + discA));
          const double sv_min = std::sqrt(std::max(0.0, 0.5 * (s1 - discA)));
          if (!std::isfinite(sv_max) || !std::isfinite(sv_min) ||
              sv_min < 0.55 || sv_max > 1.65) {
            return false;
          }

          const Eigen::Vector2d uv_t_proj = c0_t.projectNormalized(xt, yt);
          const Eigen::Vector2d uv_t_kp(double(kf_t.kp[kp_t * 2]), double(kf_t.kp[kp_t * 2 + 1]));
          const Eigen::Vector2d duv_s_in_t_hi = A * (duv_s * sc_s);
          const Eigen::Vector2d delta_hint_raw = (uv_t_proj - uv_t_kp) * sc_t - duv_s_in_t_hi;
          Eigen::Vector2d delta_hint = Eigen::Vector2d::Zero();
          bool use_hint = false;
          if (delta_hint_raw.allFinite()) {
            const double hn = delta_hint_raw.norm();
            if (hn > 0.05 && hn <= 3.0) {
              delta_hint = (hn > 1.55) ? (delta_hint_raw * (1.55 / hn)) : delta_hint_raw;
              use_hint = true;
            }
          }

          const uint8_t *p_t = kf_t.patches.data() + static_cast<size_t>(kp_t) * kPA;
          Eigen::Vector2d best_delta;
          double best_z = -1.0, z0 = -1.0;
          if (!OfflineGlobalRacoBa::alignPatchPairZncc(
                  tpl, p_t, A, delta_hint, use_hint, best_delta, best_z, z0)) {
            return false;
          }

          // Compensate source patch-center offset so the refined target ray locks onto X_s
          // cleanly (cancelling both source & target RaCo keypoint quantization).
          const Eigen::Vector2d delta_for_Xs_hi = best_delta + duv_s_in_t_hi;
          const double du640 = delta_for_Xs_hi.x() / sc_t;
          const double dv640 = delta_for_Xs_hi.y() / sc_t;
          if (!std::isfinite(du640) || !std::isfinite(dv640) || std::hypot(du640, dv640) > 3.0) {
            return false;
          }

          const Eigen::Vector2d un_new =
              un_t_orig + (c0_t.undistort(uv_t_kp.x() + du640, uv_t_kp.y() + dv640) -
                           c0_t.undistort(uv_t_kp.x(), uv_t_kp.y()));
          if (!un_new.allFinite()) return false;

          const double err_new = std::hypot((xt - un_new.x()) * fx_640_, (yt - un_new.y()) * fx_640_);
          if (!std::isfinite(err_new) || err_new > PNP_INLIER_PX + 0.4) return false;

          out_un_t = un_new;
          return true;
        };

        std::vector<BiCorr> bi_corrs_zncc = bi_corrs;
        std::vector<uint8_t> zncc_dir_mask(best_inliers.size(), 0u);
        int n_uw_zncc_pairs = 0;
        const Eigen::Matrix3d R_old_cur = R_cur_old.transpose();

        for (size_t ii = 0; ii < best_inliers.size(); ++ii) {
          const int idx = best_inliers[ii];
          const auto &bc = bi_corrs[idx];
          const uint8_t dm = best_dirs[ii];
          uint8_t zmask = 0u;
          if ((dm & 1) && bc.has_old3d) {
            const Eigen::Vector3d X_t = R_cur_old * bc.p3_old + t_cur_old;
            Eigen::Vector2d un_cur_ref;
            if (tryAlignUwPair(old_kf, bc.old_kp, c0_old, bc.p3_old,
                               cur_kf, bc.cur_kp, c0_cur, X_t,
                               R_cur_old, bc.un_cur, un_cur_ref)) {
              bi_corrs_zncc[idx].un_cur = un_cur_ref;
              bi_corrs_zncc[idx].M_fwd *= 1.25;
              zmask |= 1u;
            }
          }
          if ((dm & 2) && bc.has_cur3d) {
            const Eigen::Vector3d X_t = R_old_cur * (bc.p3_cur - t_cur_old);
            Eigen::Vector2d un_old_ref;
            if (tryAlignUwPair(cur_kf, bc.cur_kp, c0_cur, bc.p3_cur,
                               old_kf, bc.old_kp, c0_old, X_t,
                               R_old_cur, bc.un_old, un_old_ref)) {
              bi_corrs_zncc[idx].un_old = un_old_ref;
              bi_corrs_zncc[idx].M_rev *= 1.25;
              zmask |= 2u;
            }
          }
          if (zmask != 0u) {
            zncc_dir_mask[ii] = zmask;
            ++n_uw_zncc_pairs;
          }
        }

        if (n_uw_zncc_pairs >= MIN_UW_ZNCC_INLIERS) {
          auto evalRmse = [&](const std::vector<BiCorr> &corrs,
                              const Eigen::Matrix3d &R,
                              const Eigen::Vector3d &t,
                              bool zncc_only) -> double {
            const Eigen::Matrix3d Roc = R.transpose();
            double sum2 = 0.0;
            int cnt = 0;
            for (size_t ii = 0; ii < best_inliers.size(); ++ii) {
              const auto &bc = corrs[best_inliers[ii]];
              const uint8_t dm = zncc_only ? zncc_dir_mask[ii] : best_dirs[ii];
              if ((dm & 1) && bc.has_old3d) {
                const Eigen::Vector3d q = R * bc.p3_old + t;
                if (!q.allFinite() || q.z() <= 0.05) return 99.0;
                const double ex = (q.x() / q.z() - bc.un_cur.x()) * fx_640_;
                const double ey = (q.y() / q.z() - bc.un_cur.y()) * fx_640_;
                sum2 += ex * ex + ey * ey;
                ++cnt;
              }
              if ((dm & 2) && bc.has_cur3d) {
                const Eigen::Vector3d p = Roc * (bc.p3_cur - t);
                if (!p.allFinite() || p.z() <= 0.05) return 99.0;
                const double ex = (p.x() / p.z() - bc.un_old.x()) * fx_640_;
                const double ey = (p.y() / p.z() - bc.un_old.y()) * fx_640_;
                sum2 += ex * ex + ey * ey;
                ++cnt;
              }
            }
            return (cnt > 0 && std::isfinite(sum2)) ? std::sqrt(sum2 / double(cnt)) : 99.0;
          };

          const double uw_all_rmse_before = evalRmse(bi_corrs, R_cur_old, t_cur_old, /*zncc_only=*/false);
          const double zncc_rmse_before = evalRmse(bi_corrs_zncc, R_cur_old, t_cur_old, /*zncc_only=*/true);

          Eigen::Matrix3d R_uw = R_cur_old;
          Eigen::Vector3d t_uw = t_cur_old;
          Eigen::Matrix<double, 6, 6> H_uw = Eigen::Matrix<double, 6, 6>::Zero();
          runJointLM(bi_corrs_zncc, R_uw, t_uw, best_inliers, best_dirs, 1.2, 12, &H_uw);

          bool accept_uw_zncc = false;
          std::vector<int> zncc_inl;
          std::vector<uint8_t> zncc_dirs;
          double zncc_med_after = 99.0;
          int n_zncc_inl = 0;
          if (R_uw.allFinite() && t_uw.allFinite()) {
            const double uw_all_rmse_after = evalRmse(bi_corrs_zncc, R_uw, t_uw, /*zncc_only=*/false);
            const double zncc_rmse_after = evalRmse(bi_corrs_zncc, R_uw, t_uw, /*zncc_only=*/true);
            const double raw_rmse_after = evalRmse(bi_corrs, R_uw, t_uw, /*zncc_only=*/false);

            std::vector<int> raw_inl;
            std::vector<uint8_t> raw_dirs;
            double raw_med_after = 99.0;
            const int n_raw_inl = evalBiInliers(bi_corrs, R_uw, t_uw, raw_inl, raw_dirs, raw_med_after);
            n_zncc_inl = evalBiInliers(bi_corrs_zncc, R_uw, t_uw, zncc_inl, zncc_dirs, zncc_med_after);

            const double dp_cam_m =
                ((-(R_uw.transpose() * t_uw)) - (-(R_cur_old.transpose() * t_cur_old))).norm();
            const double dt_rel_m = (t_uw - t_cur_old).norm();
            const double tr_dR = (R_cur_old.transpose() * R_uw).trace();
            const double drot_deg = std::acos(std::clamp(0.5 * (tr_dR - 1.0), -1.0, 1.0)) * (180.0 / M_PI);

            const double grav_before_deg = gravErrDegLocal(R_cur_old);
            const double grav_after_deg = gravErrDegLocal(R_uw);
            const double max_reproj_guard = obj_mode ? OBJ_MAX_REPROJ_PX : MAX_REPROJ_PX;
            const double max_grav_guard = obj_mode ? OBJ_MAX_GRAVITY_ERR_DEG : MAX_GRAVITY_ERR_DEG;

            const bool pose_shift_ok =
                std::isfinite(dp_cam_m) && dp_cam_m <= MAX_UW_ZNCC_SHIFT_M &&
                std::isfinite(dt_rel_m) && dt_rel_m <= (MAX_UW_ZNCC_SHIFT_M + 0.002) &&
                std::isfinite(drot_deg) && drot_deg <= MAX_UW_ZNCC_ROT_DEG;
            const bool grav_ok = std::isfinite(grav_after_deg) &&
                ((grav_before_deg <= max_grav_guard)
                     ? (grav_after_deg <= std::min(grav_before_deg + 0.35, max_grav_guard))
                     : (grav_after_deg <= grav_before_deg));
            const bool rmse_ok =
                std::isfinite(zncc_rmse_after) && std::isfinite(zncc_rmse_before) &&
                zncc_rmse_after <= zncc_rmse_before + 1e-3 &&
                zncc_rmse_after <= max_reproj_guard &&
                std::isfinite(uw_all_rmse_after) && std::isfinite(uw_all_rmse_before) &&
                uw_all_rmse_after <= uw_all_rmse_before + 0.05;
            const bool raw_ok =
                n_raw_inl >= final_inliers - 1 &&
                n_raw_inl >= MIN_PNP_INLIERS_WITH_EPI &&
                std::isfinite(raw_med_after) && std::isfinite(raw_rmse_after) &&
                ((best_med_px <= max_reproj_guard)
                     ? (raw_med_after <= std::min(best_med_px + 0.18, max_reproj_guard))
                     : (raw_med_after <= best_med_px)) &&
                (raw_rmse_after <= uw_all_rmse_before + 0.15);
            const bool zncc_inl_ok =
                n_zncc_inl >= final_inliers - 1 &&
                n_zncc_inl >= MIN_PNP_INLIERS_WITH_EPI &&
                std::isfinite(zncc_med_after) &&
                ((best_med_px <= max_reproj_guard)
                     ? (zncc_med_after <= std::min(best_med_px + 0.05, max_reproj_guard))
                     : (zncc_med_after <= best_med_px));

            accept_uw_zncc = pose_shift_ok && grav_ok && rmse_ok && raw_ok && zncc_inl_ok;
          }

          if (accept_uw_zncc) {
            R_cur_old = R_uw;
            t_cur_old = t_uw;
            // Commit only the sub-pixel refined rays into bi_corrs (keeping original RaCo M_fwd/M_rev
            // weights unchanged so Wide 21x21 dual-camera LM weighting stays balanced).
            for (size_t ii = 0; ii < best_inliers.size(); ++ii) {
              const int idx = best_inliers[ii];
              if (zncc_dir_mask[ii] & 1u) bi_corrs[idx].un_cur = bi_corrs_zncc[idx].un_cur;
              if (zncc_dir_mask[ii] & 2u) bi_corrs[idx].un_old = bi_corrs_zncc[idx].un_old;
            }
            best_inliers = std::move(zncc_inl);
            best_dirs = std::move(zncc_dirs);
            best_med_px = zncc_med_after;
            final_inliers = n_zncc_inl;
            uw_zncc_inliers = n_uw_zncc_pairs;
            if (H_uw.allFinite() && H_uw.norm() > 1e-6) {
              H_cam_final = H_uw;
              has_H_cam_final = true;
            }
          } else {
            out_uw_zncc_rolled_back = true;
          }
        }
      }
    }

    // Dual-Camera Stereo Loop Refinement: keep ALL Ultrawide (cam0) terms AND couple matched
    // 1920x1440 Wide (cam1) sub-pixel ZNCC correspondences via exact async stereo extrinsics
    // into a joint 6-DoF SE(3) polish before projecting onto the 4-DoF pose graph edge.
    int wide_loop_inliers = 0;
    int wide_loop_cands = 0;
    float wide_loop_scale = 0.0f;
    {
      OfflineGlobalRacoBa::Camera cam1_base;
      bool have_cam1 = false;
      {
        std::lock_guard<std::mutex> clk(cam1_mtx_);
        have_cam1 = has_cam1_;
        cam1_base = cam1_;
      }
      const bool kfs_have_wide =
          have_cam1 && final_inliers >= MIN_PNP_INLIERS_WITH_EPI &&
          cur_kf.has_wide && old_kf.has_wide &&
          cur_kf.wide_patch_scale >= 1.5f && old_kf.wide_patch_scale >= 1.5f &&
          !cur_kf.wide_patches.empty() && !old_kf.wide_patches.empty() &&
          (int)cur_kf.wide_patch_idx.size() >= cur_kf.n_kp &&
          (int)old_kf.wide_patch_idx.size() >= old_kf.n_kp &&
          cur_kf.wide_R_10.allFinite() && cur_kf.wide_t_10.allFinite() &&
          old_kf.wide_R_10.allFinite() && old_kf.wide_t_10.allFinite();

      if (kfs_have_wide) {
        wide_loop_scale = std::min(cur_kf.wide_patch_scale, old_kf.wide_patch_scale);
        const double focal_ratio = std::clamp(cam1_base.fx / std::max(100.0, fx_640_), 1.0, 2.5);
        const double max_wide_init_err = 2.6 * focal_ratio;   // matches 2.6 px UW angular gate
        const double max_wide_med_before = 1.8 * focal_ratio; // matches 1.8 px UW angular gate
        const auto c1_cur = cam1_base.withFocusCorrection(
            cur_kf.wide_fx_sc, cur_kf.wide_fy_sc, cur_kf.wide_dcx, cur_kf.wide_dcy);
        const auto c1_old = cam1_base.withFocusCorrection(
            old_kf.wide_fx_sc, old_kf.wide_fy_sc, old_kf.wide_dcx, old_kf.wide_dcy);
        const Eigen::Matrix3d R_1cur_1old = cur_kf.wide_R_10 * R_cur_old * old_kf.wide_R_10.transpose();
        const Eigen::Matrix3d R_1old_1cur = R_1cur_1old.transpose();

        auto tryAlignWidePair = [&](const VirtualAnchorKeyframe &kf_s, int wi_s,
                                    const OfflineGlobalRacoBa::Camera &c1_s,
                                    const Eigen::Vector3d &X_s,
                                    const VirtualAnchorKeyframe &kf_t, int wi_t,
                                    const OfflineGlobalRacoBa::Camera &c1_t,
                                    const Eigen::Vector3d &X_t,
                                    const Eigen::Matrix3d &R_ts,
                                    Eigen::Vector2d &out_un1_t,
                                    double &out_init_err_640) -> bool {
          if (!X_s.allFinite() || !X_t.allFinite() ||
              X_s.z() < 0.08 || X_s.z() > MAX_PNP_ANCHOR_DEPTH_M ||
              X_t.z() < 0.08 || X_t.z() > MAX_PNP_ANCHOR_DEPTH_M) {
            return false;
          }
          constexpr int kWP = OfflineGlobalRacoBa::kWidePatchSize;
          constexpr int kWR = OfflineGlobalRacoBa::kWidePatchRadius;
          constexpr int kWA = OfflineGlobalRacoBa::kWidePatchArea;
          if ((size_t)(wi_s + 1) * kWA > kf_s.wide_patches.size() ||
              (size_t)(wi_s + 1) * 2 > kf_s.wide_seed_uv.size() ||
              (size_t)(wi_t + 1) * kWA > kf_t.wide_patches.size() ||
              (size_t)(wi_t + 1) * 2 > kf_t.wide_seed_uv.size()) {
            return false;
          }
          const double xs = X_s.x() / X_s.z();
          const double ys = X_s.y() / X_s.z();
          const double xt = X_t.x() / X_t.z();
          const double yt = X_t.y() / X_t.z();
          if (xs * xs + ys * ys > 2.25 || xt * xt + yt * yt > 2.25) return false;

          const Eigen::Vector2d uv_s_proj = c1_s.projectNormalized(xs, ys);
          const Eigen::Vector2d uv_s_seed(kf_s.wide_seed_uv[(size_t)wi_s * 2],
                                          kf_s.wide_seed_uv[(size_t)wi_s * 2 + 1]);
          const double sc_s = double(kf_s.wide_patch_scale);
          const Eigen::Vector2d c_s(double(kWR) + (uv_s_proj.x() - uv_s_seed.x()) * sc_s,
                                    double(kWR) + (uv_s_proj.y() - uv_s_seed.y()) * sc_s);
          if (!c_s.allFinite() || c_s.x() < 4.05 || c_s.x() > double(kWP) - 5.05 ||
              c_s.y() < 4.05 || c_s.y() > double(kWP) - 5.05) {
            return false;
          }

          const Eigen::Vector2d uv_t_proj = c1_t.projectNormalized(xt, yt);
          const Eigen::Vector2d uv_t_seed(kf_t.wide_seed_uv[(size_t)wi_t * 2],
                                          kf_t.wide_seed_uv[(size_t)wi_t * 2 + 1]);
          const double sc_t = double(kf_t.wide_patch_scale);
          const Eigen::Vector2d c_t_proj(double(kWR) + (uv_t_proj.x() - uv_t_seed.x()) * sc_t,
                                         double(kWR) + (uv_t_proj.y() - uv_t_seed.y()) * sc_t);
          // Do NOT reject at ±5.5 hi-res px (~0.95 px UW error at 1920x1440): an un-polished UW
          // loop pose routinely sits 1.0-1.5 px UW (~6-9 hi-res px) away from uv_t_seed while the
          // LighterGlue-matched corner sits right near (kWR, kWR) inside kf_t's 21x21 patch.
          const double max_proj_off_hi = max_wide_init_err * sc_t + 6.0;
          if (!c_t_proj.allFinite() ||
              std::fabs(c_t_proj.x() - double(kWR)) > max_proj_off_hi ||
              std::fabs(c_t_proj.y() - double(kWR)) > max_proj_off_hi) {
            return false;
          }

          const Eigen::Vector3d vs = (-X_s).normalized();
          const Eigen::Vector3d vt = (-R_ts.transpose() * X_t).normalized();
          if (vs.dot(vt) < 0.707) return false;  // <= 45 deg view angle
          const Eigen::Vector3d n_s = (vs + vt).normalized();
          const Eigen::Vector3d m_s = -n_s;
          const double D_s = m_s.dot(X_s);
          if (!std::isfinite(D_s) || D_s <= 0.1 * X_s.norm()) return false;

          OfflineGlobalRacoBa::PatchTemplate tpl;
          const uint8_t *p_s = kf_s.wide_patches.data() + (size_t)wi_s * kWA;
          if (!OfflineGlobalRacoBa::buildPatchTemplateAt(p_s, kWP, c_s.x(), c_s.y(), tpl)) {
            return false;
          }

          Eigen::Matrix<double, 3, 2> dP_s;
          dP_s.col(0) = Eigen::Vector3d(X_s.z(), 0.0, 0.0) - (X_s.z() / D_s) * m_s.x() * X_s;
          dP_s.col(1) = Eigen::Vector3d(0.0, X_s.z(), 0.0) - (X_s.z() / D_s) * m_s.y() * X_s;
          const Eigen::Matrix<double, 3, 2> dP_t = R_ts * dP_s;
          const double iz_t = 1.0 / X_t.z();
          Eigen::Matrix<double, 2, 3> J_proj_t;
          J_proj_t << iz_t, 0.0, -xt * iz_t,
                      0.0, iz_t, -yt * iz_t;
          const Eigen::Matrix2d H_norm = J_proj_t * dP_t;
          const Eigen::Matrix2d Jd_s = c1_s.distortJacobian(xs, ys);
          const Eigen::Matrix2d Jd_t = c1_t.distortJacobian(xt, yt);
          Eigen::Matrix2d K_hi_s, K_hi_t;
          K_hi_s.row(0) = (c1_s.fx * sc_s) * Jd_s.row(0);
          K_hi_s.row(1) = (c1_s.fy * sc_s) * Jd_s.row(1);
          K_hi_t.row(0) = (c1_t.fx * sc_t) * Jd_t.row(0);
          K_hi_t.row(1) = (c1_t.fy * sc_t) * Jd_t.row(1);
          const double det_ks = K_hi_s.determinant();
          if (!std::isfinite(det_ks) || std::fabs(det_ks) < 1e-6) return false;
          const Eigen::Matrix2d A = K_hi_t * H_norm * K_hi_s.inverse();

          const double detA = A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0);
          if (!std::isfinite(detA) || detA <= 0.0) return false;
          const double s1 = A.squaredNorm();
          const double discA = std::sqrt(std::max(0.0, s1 * s1 - 4.0 * detA * detA));
          const double sv_max = std::sqrt(0.5 * (s1 + discA));
          const double sv_min = std::sqrt(std::max(0.0, 0.5 * (s1 - discA)));
          if (!std::isfinite(sv_max) || !std::isfinite(sv_min) ||
              sv_min < 0.55 || sv_max > 1.65) {
            return false;
          }

          const uint8_t *p_t = kf_t.wide_patches.data() + (size_t)wi_t * kWA;
          // Seed ZNCC at the LighterGlue-matched target corner shifted by the source template's
          // affine-warped offset A * (c_s - kWR): immune to the 6-10 hi-res px un-polished UW
          // loop pose error, with zero bias because uv_t_meas comes strictly from out_c.
          const Eigen::Vector2d c_t_seed_raw =
              Eigen::Vector2d(double(kWR), double(kWR)) +
              A * (c_s - Eigen::Vector2d(double(kWR), double(kWR)));
          const Eigen::Vector2d c_t_seed(
              std::clamp(c_t_seed_raw.x(), 5.0, double(kWP) - 6.0),
              std::clamp(c_t_seed_raw.y(), 5.0, double(kWP) - 6.0));
          constexpr double kMinWideLoopZncc = 0.78;
          constexpr double kMaxWideLoopShiftHi = 5.5;
          Eigen::Vector2d out_c;
          double best_z = -1.0, z0 = -1.0;
          bool aligned_ok = OfflineGlobalRacoBa::alignPatchPairZnccAt(
              tpl, p_t, kWP, A, c_t_seed, kMaxWideLoopShiftHi, kMinWideLoopZncc,
              out_c, best_z, z0);
          const bool proj_in_patch =
              c_t_proj.x() >= 4.5 && c_t_proj.x() <= double(kWP) - 5.5 &&
              c_t_proj.y() >= 4.5 && c_t_proj.y() <= double(kWP) - 5.5;
          if (proj_in_patch && (!aligned_ok || best_z < 0.92) &&
              (c_t_proj - c_t_seed).norm() > 1.5) {
            Eigen::Vector2d out_c2;
            double best_z2 = -1.0, z02 = -1.0;
            if (OfflineGlobalRacoBa::alignPatchPairZnccAt(
                    tpl, p_t, kWP, A, c_t_proj, kMaxWideLoopShiftHi, kMinWideLoopZncc,
                    out_c2, best_z2, z02) &&
                (!aligned_ok || best_z2 > best_z)) {
              out_c = out_c2;
              best_z = best_z2;
              aligned_ok = true;
            }
          }
          if (!aligned_ok) return false;
          const Eigen::Vector2d uv_t_meas(uv_t_seed.x() + (out_c.x() - double(kWR)) / sc_t,
                                          uv_t_seed.y() + (out_c.y() - double(kWR)) / sc_t);
          out_un1_t = c1_t.undistort(uv_t_meas.x(), uv_t_meas.y());
          if (!out_un1_t.allFinite()) return false;
          out_init_err_640 = std::hypot(c1_t.fx * (xt - out_un1_t.x()),
                                        c1_t.fy * (yt - out_un1_t.y()));
          return std::isfinite(out_init_err_640) && out_init_err_640 <= max_wide_init_err;
        };

        struct WideLoopTerm {
          bool is_rev = false;
          Eigen::Vector3d p3 = Eigen::Vector3d::Zero();
          Eigen::Vector2d un1 = Eigen::Vector2d::Zero();
          double fx1 = 485.0;
          double fy1 = 485.0;
          double w = 1.35;
          double init_err = 0.0;
        };
        std::vector<WideLoopTerm> wide_terms;
        wide_terms.reserve(best_inliers.size() * 2);
        std::vector<double> wide_init_errs;
        wide_init_errs.reserve(best_inliers.size() * 2);

        for (size_t ii = 0; ii < best_inliers.size(); ++ii) {
          const auto &bc = bi_corrs[best_inliers[ii]];
          const uint8_t dm = best_dirs[ii];
          if (bc.cur_kp < 0 || bc.old_kp < 0) continue;
          const int wi_cur = (int)cur_kf.wide_patch_idx[bc.cur_kp];
          const int wi_old = (int)old_kf.wide_patch_idx[bc.old_kp];
          if (wi_cur < 0 || wi_old < 0) continue;
          // Wide already carries ~1.92x higher fx1 than UW (~3.7x in J^T J), while loop anchors
          // p3_old/p3_cur are fixed (unlike Global BA where 3D points optimize freely). Using 0.85
          // keeps ~1.5x sharper per-point angular weight from 1920x1440 without letting a small
          // close-range central Wide cluster overpower wide-FOV UW rays when p3 carries depth noise.
          const double w_base = 0.85 * (bc.in_roi ? 1.20 : 1.0);

          if ((dm & 1) && bc.has_old3d) {
            const Eigen::Vector3d X_s = old_kf.wide_R_10 * bc.p3_old + old_kf.wide_t_10;
            const Eigen::Vector3d q0 = R_cur_old * bc.p3_old + t_cur_old;
            const Eigen::Vector3d X_t = cur_kf.wide_R_10 * q0 + cur_kf.wide_t_10;
            Eigen::Vector2d un1_cur;
            double err0 = 99.0;
            if (tryAlignWidePair(old_kf, wi_old, c1_old, X_s,
                                 cur_kf, wi_cur, c1_cur, X_t,
                                 R_1cur_1old, un1_cur, err0)) {
              const double w_eff = w_base * (obj_mode ? objectDepthWeight(bc.p3_old.z()) : 1.0);
              wide_terms.push_back({false, bc.p3_old, un1_cur, c1_cur.fx, c1_cur.fy, w_eff, err0});
              wide_init_errs.push_back(err0);
            }
          }
          if ((dm & 2) && bc.has_cur3d) {
            const Eigen::Vector3d X_s = cur_kf.wide_R_10 * bc.p3_cur + cur_kf.wide_t_10;
            const Eigen::Vector3d p0 = R_cur_old.transpose() * (bc.p3_cur - t_cur_old);
            const Eigen::Vector3d X_t = old_kf.wide_R_10 * p0 + old_kf.wide_t_10;
            Eigen::Vector2d un1_old;
            double err0 = 99.0;
            if (tryAlignWidePair(cur_kf, wi_cur, c1_cur, X_s,
                                 old_kf, wi_old, c1_old, X_t,
                                 R_1old_1cur, un1_old, err0)) {
              const double w_eff = w_base * (obj_mode ? objectDepthWeight(bc.p3_cur.z()) : 1.0);
              wide_terms.push_back({true, bc.p3_cur, un1_old, c1_old.fx, c1_old.fy, w_eff, err0});
              wide_init_errs.push_back(err0);
            }
          }
        }

        wide_loop_cands = (int)wide_terms.size();
        if (wide_terms.size() >= 4) {
          std::nth_element(wide_init_errs.begin(),
                           wide_init_errs.begin() + wide_init_errs.size() / 2,
                           wide_init_errs.end());
          const double med_wide_before = wide_init_errs[wide_init_errs.size() / 2];

          if (std::isfinite(med_wide_before) && med_wide_before <= max_wide_med_before) {
            auto evalDualCost = [&](const Eigen::Matrix3d &R, const Eigen::Vector3d &t) -> double {
              const Eigen::Matrix3d Roc = R.transpose();
              double cost = 0.0;
              constexpr double kUwHuber = 1.5;
              for (size_t ii = 0; ii < best_inliers.size(); ++ii) {
                const auto &bc = bi_corrs[best_inliers[ii]];
                const uint8_t dm = best_dirs[ii];
                if ((dm & 1) && bc.has_old3d) {
                  const Eigen::Vector3d q = R * bc.p3_old + t;
                  if (!q.allFinite() || q.z() <= 0.05) return 1e18;
                  const Eigen::Vector2d r_px((q.x() / q.z() - bc.un_cur.x()) * fx_640_,
                                             (q.y() / q.z() - bc.un_cur.y()) * fx_640_);
                  const double e = (bc.M_fwd * r_px).norm();
                  cost += (e <= kUwHuber) ? (0.5 * e * e) : (kUwHuber * (e - 0.5 * kUwHuber));
                }
                if ((dm & 2) && bc.has_cur3d) {
                  const Eigen::Vector3d p = Roc * (bc.p3_cur - t);
                  if (!p.allFinite() || p.z() <= 0.05) return 1e18;
                  const Eigen::Vector2d r_px((p.x() / p.z() - bc.un_old.x()) * fx_640_,
                                             (p.y() / p.z() - bc.un_old.y()) * fx_640_);
                  const double e = (bc.M_rev * r_px).norm();
                  cost += (e <= kUwHuber) ? (0.5 * e * e) : (kUwHuber * (e - 0.5 * kUwHuber));
                }
              }
              for (const auto &wt : wide_terms) {
                const double hd = 1.2 * wt.w;
                Eigen::Vector3d xc1;
                if (!wt.is_rev) {
                  xc1 = cur_kf.wide_R_10 * (R * wt.p3 + t) + cur_kf.wide_t_10;
                } else {
                  xc1 = old_kf.wide_R_10 * (Roc * (wt.p3 - t)) + old_kf.wide_t_10;
                }
                if (!xc1.allFinite() || xc1.z() <= 0.05) return 1e18;
                const double r0 = wt.w * wt.fx1 * (xc1.x() / xc1.z() - wt.un1.x());
                const double r1 = wt.w * wt.fy1 * (xc1.y() / xc1.z() - wt.un1.y());
                const double e = std::hypot(r0, r1);
                cost += (e <= hd) ? (0.5 * e * e) : (hd * (e - 0.5 * hd));
              }
              return cost;
            };

            Eigen::Matrix3d R_dual = R_cur_old;
            Eigen::Vector3d t_dual = t_cur_old;
            Eigen::Matrix<double, 6, 6> H_dual = Eigen::Matrix<double, 6, 6>::Zero();
            double lm_lambda = 1e-3;
            double cur_cost = evalDualCost(R_dual, t_dual);
            for (int iter = 0; iter < 10; ++iter) {
              Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
              Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
              const Eigen::Matrix3d Roc = R_dual.transpose();
              constexpr double kUwHuber = 1.5;
              for (size_t ii = 0; ii < best_inliers.size(); ++ii) {
                const auto &bc = bi_corrs[best_inliers[ii]];
                const uint8_t dm = best_dirs[ii];
                if ((dm & 1) && bc.has_old3d) {
                  const Eigen::Vector3d q = R_dual * bc.p3_old + t_dual;
                  if (q.z() > 0.05) {
                    const double inv_z = 1.0 / q.z();
                    const Eigen::Vector2d r_px((q.x() * inv_z - bc.un_cur.x()) * fx_640_,
                                               (q.y() * inv_z - bc.un_cur.y()) * fx_640_);
                    const Eigen::Vector2d r_w = bc.M_fwd * r_px;
                    const double e = r_w.norm();
                    const double w = (e > kUwHuber) ? (kUwHuber / e) : 1.0;
                    Eigen::Matrix<double, 2, 3> Jp;
                    Jp << fx_640_ * inv_z, 0.0, -fx_640_ * q.x() * inv_z * inv_z,
                          0.0, fx_640_ * inv_z, -fx_640_ * q.y() * inv_z * inv_z;
                    Eigen::Matrix<double, 2, 6> J;
                    J.block<2, 3>(0, 0) = -Jp * skew3(q);
                    J.block<2, 3>(0, 3) = Jp;
                    const Eigen::Matrix<double, 2, 6> Jw = bc.M_fwd * J;
                    H.noalias() += w * (Jw.transpose() * Jw);
                    g.noalias() += w * (Jw.transpose() * r_w);
                  }
                }
                if ((dm & 2) && bc.has_cur3d) {
                  const Eigen::Vector3d p = Roc * (bc.p3_cur - t_dual);
                  if (p.z() > 0.05) {
                    const double inv_z = 1.0 / p.z();
                    const Eigen::Vector2d r_px((p.x() * inv_z - bc.un_old.x()) * fx_640_,
                                               (p.y() * inv_z - bc.un_old.y()) * fx_640_);
                    const Eigen::Vector2d r_w = bc.M_rev * r_px;
                    const double e = r_w.norm();
                    const double w = (e > kUwHuber) ? (kUwHuber / e) : 1.0;
                    Eigen::Matrix<double, 2, 3> Jp;
                    Jp << fx_640_ * inv_z, 0.0, -fx_640_ * p.x() * inv_z * inv_z,
                          0.0, fx_640_ * inv_z, -fx_640_ * p.y() * inv_z * inv_z;
                    const Eigen::Matrix<double, 2, 3> JpR = Jp * Roc;
                    Eigen::Matrix<double, 2, 6> J;
                    J.block<2, 3>(0, 0) = JpR * skew3(bc.p3_cur);
                    J.block<2, 3>(0, 3) = -JpR;
                    const Eigen::Matrix<double, 2, 6> Jw = bc.M_rev * J;
                    H.noalias() += w * (Jw.transpose() * Jw);
                    g.noalias() += w * (Jw.transpose() * r_w);
                  }
                }
              }
              for (const auto &wt : wide_terms) {
                const double hd = 1.2 * wt.w;
                Eigen::Vector2d r_w;
                Eigen::Matrix<double, 2, 6> Jc;
                bool ok = false;
                if (!wt.is_rev) {
                  Eigen::Matrix<double, 2, 3> Jp_unused;
                  ok = OfflineGlobalRacoBa::evalWideResidualAndJacobian(
                      R_dual, t_dual, cur_kf.wide_R_10, cur_kf.wide_t_10,
                      wt.p3, wt.fx1, wt.fy1, wt.un1.x(), wt.un1.y(), wt.w,
                      r_w, Jc, Jp_unused);
                } else {
                  ok = OfflineGlobalRacoBa::evalWideRelPoseRev(
                      R_dual, t_dual, old_kf.wide_R_10, old_kf.wide_t_10,
                      wt.p3, wt.fx1, wt.fy1, wt.un1.x(), wt.un1.y(), wt.w,
                      r_w, Jc);
                }
                if (!ok) continue;
                const double e = r_w.norm();
                const double w = (e > hd) ? (hd / e) : 1.0;
                H.noalias() += w * (Jc.transpose() * Jc);
                g.noalias() += w * (Jc.transpose() * r_w);
              }
              Eigen::Matrix<double, 6, 6> H_damped = H;
              for (int d = 0; d < 6; ++d) {
                H_damped(d, d) += lm_lambda * std::max(1.0, H(d, d)) + 1e-6;
              }
              const Eigen::Matrix<double, 6, 1> dx = H_damped.ldlt().solve(-g);
              if (!dx.allFinite()) break;
              const Eigen::Matrix3d dR = expSO3(dx.head<3>());
              const Eigen::Matrix3d R_try = dR * R_dual;
              const Eigen::Vector3d t_try = dR * t_dual + dx.tail<3>();
              const double try_cost = evalDualCost(R_try, t_try);
              if (try_cost < cur_cost) {
                R_dual = R_try;
                t_dual = t_try;
                cur_cost = try_cost;
                lm_lambda = std::max(1e-6, lm_lambda * 0.3);
                if (dx.norm() < 1e-7) {
                  H_dual = H;
                  break;
                }
              } else {
                lm_lambda = std::min(1e4, lm_lambda * 5.0);
              }
              if (iter + 1 == 10) H_dual = H;
            }

            // Rollback guard: accept Dual-Camera polish only if both UW and Wide stay sharp.
            if (R_dual.allFinite() && t_dual.allFinite()) {
              std::vector<int> dual_inl;
              std::vector<uint8_t> dual_dirs;
              double dual_uw_med = 99.0;
              const int n_dual_inl = evalBiInliers(bi_corrs, R_dual, t_dual, dual_inl, dual_dirs, dual_uw_med);
              std::vector<double> wide_after;
              wide_after.reserve(wide_terms.size());
              const Eigen::Matrix3d R_dual_T = R_dual.transpose();
              for (const auto &wt : wide_terms) {
                const Eigen::Vector3d xc1 = !wt.is_rev
                    ? Eigen::Vector3d(cur_kf.wide_R_10 * (R_dual * wt.p3 + t_dual) + cur_kf.wide_t_10)
                    : Eigen::Vector3d(old_kf.wide_R_10 * (R_dual_T * (wt.p3 - t_dual)) + old_kf.wide_t_10);
                if (xc1.allFinite() && xc1.z() > 0.05) {
                  wide_after.push_back(std::hypot(
                      wt.fx1 * (xc1.x() / xc1.z() - wt.un1.x()),
                      wt.fy1 * (xc1.y() / xc1.z() - wt.un1.y())));
                }
              }
              double med_wide_after = 99.0;
              if (wide_after.size() == wide_terms.size()) {
                std::nth_element(wide_after.begin(),
                                 wide_after.begin() + wide_after.size() / 2,
                                 wide_after.end());
                med_wide_after = wide_after[wide_after.size() / 2];
              }
              const double grav_before_deg = gravErrDegLocal(R_cur_old);
              const double grav_dual_deg = gravErrDegLocal(R_dual);
              const double max_reproj_guard = obj_mode ? OBJ_MAX_REPROJ_PX : MAX_REPROJ_PX;
              const double max_grav_guard = obj_mode ? OBJ_MAX_GRAVITY_ERR_DEG : MAX_GRAVITY_ERR_DEG;
              const bool reproj_ok = std::isfinite(dual_uw_med) &&
                  ((best_med_px <= max_reproj_guard)
                       ? (dual_uw_med <= std::min(best_med_px + 0.30, max_reproj_guard))
                       : (dual_uw_med <= best_med_px));
              const bool grav_ok = std::isfinite(grav_dual_deg) &&
                  ((grav_before_deg <= max_grav_guard)
                       ? (grav_dual_deg <= std::min(grav_before_deg + 0.35, max_grav_guard))
                       : (grav_dual_deg <= grav_before_deg));
              if (n_dual_inl >= final_inliers - 1 &&
                  n_dual_inl >= MIN_PNP_INLIERS_WITH_EPI &&
                  reproj_ok && grav_ok &&
                  std::isfinite(med_wide_after) && med_wide_after <= med_wide_before + 0.15) {
                R_cur_old = R_dual;
                t_cur_old = t_dual;
                best_inliers = std::move(dual_inl);
                best_dirs = std::move(dual_dirs);
                best_med_px = dual_uw_med;
                final_inliers = n_dual_inl;
                wide_loop_inliers = (int)wide_terms.size();
                if (H_dual.allFinite() && H_dual.norm() > 1e-6) {
                  H_cam_final = H_dual;
                  has_H_cam_final = true;
                }
              }
            }
          }
        }
      }
    }

    out_att.inliers = final_inliers;

    // 2D-2D Epipolar Sampson verification across ALL LighterGlue matches using E = [t_co]_x R_co
    // (or pure-rotation ray agreement when baseline < 2.5 cm) so strong 80-100 match return-arc
    // frames with 14-17 converged 3D anchors are still geometrically verified by 30-70+ matches.
    int epi_inliers = 0;
    std::vector<int> epi_inlier_cur_kps;
    epi_inlier_cur_kps.reserve((size_t)n_pairs);
    const double base_m = t_cur_old.norm();
    if (base_m >= 0.025) {
      const Eigen::Matrix3d E = skew3(t_cur_old / base_m) * R_cur_old;
      for (int k = 0; k < n_pairs; ++k) {
        const int a = pairs[k * 2];
        const int b = pairs[k * 2 + 1];
        if (a < 0 || a >= cur_kf.n_kp || b < 0 || b >= old_kf.n_kp) continue;
        const Eigen::Vector3d x1(old_kf.un[b * 2], old_kf.un[b * 2 + 1], 1.0);
        const Eigen::Vector3d x2(cur_kf.un[a * 2], cur_kf.un[a * 2 + 1], 1.0);
        const Eigen::Vector3d Ex1 = E * x1;
        const Eigen::Vector3d Etx2 = E.transpose() * x2;
        const double num = x2.dot(Ex1);
        const double den = Ex1.x() * Ex1.x() + Ex1.y() * Ex1.y() + Etx2.x() * Etx2.x() + Etx2.y() * Etx2.y();
        if (den > 1e-12) {
          const double sampson_px = std::fabs(num) / std::sqrt(den) * fx_640_;
          if (std::isfinite(sampson_px) && sampson_px <= 2.5) {
            ++epi_inliers;
            epi_inlier_cur_kps.push_back(a);
          }
        }
      }
    } else {
      for (int k = 0; k < n_pairs; ++k) {
        const int a = pairs[k * 2];
        const int b = pairs[k * 2 + 1];
        if (a < 0 || a >= cur_kf.n_kp || b < 0 || b >= old_kf.n_kp) continue;
        const Eigen::Vector3d r1(old_kf.un[b * 2], old_kf.un[b * 2 + 1], 1.0);
        const Eigen::Vector3d r2 = R_cur_old * r1;
        if (r2.z() > 0.1) {
          const double e = std::hypot(r2.x() / r2.z() - cur_kf.un[a * 2], r2.y() / r2.z() - cur_kf.un[a * 2 + 1]) * fx_640_;
          if (std::isfinite(e) && e <= 4.0) {
            ++epi_inliers;
            epi_inlier_cur_kps.push_back(a);
          }
        }
      }
    }

    const bool pass_hybrid_rescue =
        used_hybrid_seed && epi_inliers >= MIN_EPIPOLAR_INLIERS &&
        ((old_kf.is_prescan_anchor && final_inliers >= 1) ||
         (final_inliers >= 2 && epi_inliers >= 28));
    const bool pass_inliers = (final_inliers >= MIN_PNP_INLIERS) ||
        (final_inliers >= MIN_PNP_INLIERS_WITH_EPI && epi_inliers >= MIN_EPIPOLAR_INLIERS) ||
        pass_hybrid_rescue;
    if (!pass_inliers) {
      out_att.reason = "inl";
      if (record_rejections) {
        recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_pnp_inl, out_att, final_inliers >= 12);
      }
      return false;
    }

    const double inlier_ratio = (n_unique > 0) ? ((double)final_inliers / (double)n_unique) : 0.0;
    if (!pass_hybrid_rescue &&
        inlier_ratio < 0.40 && final_inliers < 32 && !(epi_inliers >= 45 && inlier_ratio >= 0.32)) {
      out_att.reason = "ratio";
      if (record_rejections) {
        recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_ratio, out_att, true);
      }
      return false;
    }

    // 2D spatial parallax spread check across unique inlier rays in cur_kf (for sparse hybrid rescues
    // with < MIN_PNP_INLIERS_WITH_EPI 3D points, span is measured across the verified epipolar+3D set).
    double min_ux = 1e9, max_ux = -1e9, min_uy = 1e9, max_uy = -1e9;
    int roi_inliers = 0;
    for (int idx : best_inliers) {
      if (bi_corrs[idx].in_roi) ++roi_inliers;
      const double ux = bi_corrs[idx].un_cur.x() * fx_640_;
      const double uy = bi_corrs[idx].un_cur.y() * fx_640_;
      if (ux < min_ux) min_ux = ux;
      if (ux > max_ux) max_ux = ux;
      if (uy < min_uy) min_uy = uy;
      if (uy > max_uy) max_uy = uy;
    }
    if (pass_hybrid_rescue && final_inliers < MIN_PNP_INLIERS_WITH_EPI) {
      for (int a : epi_inlier_cur_kps) {
        const double ux = static_cast<double>(cur_kf.un[a * 2]) * fx_640_;
        const double uy = static_cast<double>(cur_kf.un[a * 2 + 1]) * fx_640_;
        if (ux < min_ux) min_ux = ux;
        if (ux > max_ux) max_ux = ux;
        if (uy < min_uy) min_uy = uy;
        if (uy > max_uy) max_uy = uy;
      }
    }
    out_att.roi_inliers = roi_inliers;
    const double span_x = max_ux - min_ux;
    const double span_y = max_uy - min_uy;
    const double min_span_major = obj_mode ? OBJ_MIN_INLIER_SPAN_MAJOR_PX : MIN_INLIER_SPAN_MAJOR_PX;
    const double min_span_minor = obj_mode ? OBJ_MIN_INLIER_SPAN_MINOR_PX : MIN_INLIER_SPAN_MINOR_PX;
    if (std::max(span_x, span_y) < min_span_major ||
        std::min(span_x, span_y) < min_span_minor) {
      out_att.reason = "span";
      if (record_rejections) {
        recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_span, out_att, true);
      }
      return false;
    }

    const double med_reproj_px = best_med_px;
    const double max_reproj_px = obj_mode ? OBJ_MAX_REPROJ_PX : MAX_REPROJ_PX;
    out_att.reproj_px = std::isfinite(med_reproj_px) ? med_reproj_px : 99.0;
    if (!std::isfinite(med_reproj_px) || med_reproj_px > max_reproj_px) {
      out_att.reason = "reproj";
      if (record_rejections) {
        recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_reproj, out_att, true);
      }
      return false;
    }

    // Convert relative camera pose T_{cur_c, old_c} -> relative IMU-body pose in world anchored at old_kf:
    //   P_cur_c = R_cur_old * P_old_c + t_cur_old
    //   => R_WC_cur_pnp = R_WC_old * R_cur_old^T
    //      p_CinW_cur_pnp = p_CinW_old - R_WC_cur_pnp * t_cur_old
    const Eigen::Matrix3d R_WC_cur_pnp = old_kf.R_WC_vio * R_cur_old.transpose();
    const Eigen::Vector3d p_CinW_cur_pnp = old_kf.p_CinW_vio - R_WC_cur_pnp * t_cur_old;

    // IMU Gravity-Consistency Gate: compare camera-frame world-up vector from IMU vs PnP.
    const Eigen::Vector3d up_cam_imu = cur_kf.R_WC_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
    const Eigen::Vector3d up_cam_pnp = R_WC_cur_pnp.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
    const double grav_cos = std::clamp(up_cam_imu.dot(up_cam_pnp), -1.0, 1.0);
    const double grav_err_deg = std::acos(grav_cos) * (180.0 / M_PI);
    const double max_grav_deg = obj_mode ? OBJ_MAX_GRAVITY_ERR_DEG : MAX_GRAVITY_ERR_DEG;
    out_att.grav_deg = std::isfinite(grav_err_deg) ? grav_err_deg : 99.0;
    if (!std::isfinite(grav_err_deg) || grav_err_deg > max_grav_deg) {
      out_att.reason = "grav";
      if (record_rejections) {
        recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_grav, out_att, true);
      }
      return false;
    }

    // Convert camera pose back to IMU body pose:
    //   R_WI_cur_pnp = R_WC_cur_pnp * R_IC^T
    //   p_IinW_cur_pnp = p_CinW_cur_pnp - R_WI_cur_pnp * t_IC
    const Eigen::Matrix3d R_WI_cur_pnp = R_WC_cur_pnp * cur_kf.R_IC.transpose();
    const Eigen::Vector3d p_IinW_cur_pnp = p_CinW_cur_pnp - R_WI_cur_pnp * cur_kf.t_IC;

    // Express relative SE(3) loop measurement in old_kf's IMU body frame so we can check BOTH
    // raw VIO drift AND residual drift relative to the already-optimized 6-DoF pose graph!
    const Eigen::Matrix3d R_rel_meas = Drift6DoF::projectSO3(old_kf.R_WI_vio.transpose() * R_WI_cur_pnp);
    const Eigen::Vector3d t_rel_meas = old_kf.R_WI_vio.transpose() * (p_IinW_cur_pnp - old_kf.p_IinW_vio);

    const double dyaw_raw = Drift4DoF::relativeYawZ(R_WI_cur_pnp, cur_kf.R_WI_vio);
    const double raw_dyaw_deg = std::fabs(dyaw_raw) * (180.0 / M_PI);
    const double raw_dp_m = (p_IinW_cur_pnp - cur_kf.p_IinW_vio).norm();

    const Eigen::Matrix3d R_WI_cur_graph = old_node.R_opt_mat * R_rel_meas;
    const Eigen::Vector3d p_IinW_cur_graph = old_node.p_opt + old_node.R_opt_mat * t_rel_meas;
    const double dyaw_graph = Drift4DoF::relativeYawZ(R_WI_cur_graph, cur_node.R_opt_mat);
    const double graph_dyaw_deg = std::fabs(dyaw_graph) * (180.0 / M_PI);
    const double graph_dp_m = (p_IinW_cur_graph - cur_node.p_opt).norm();

    const double eff_dyaw_deg = std::min(raw_dyaw_deg, graph_dyaw_deg);
    const double eff_dp_m = std::min(raw_dp_m, graph_dp_m);
    out_att.imp_mm = std::isfinite(eff_dp_m) ? eff_dp_m * 1000.0 : 999.0;
    out_att.imp_yaw_deg = std::isfinite(eff_dyaw_deg) ? eff_dyaw_deg : 99.0;
    const double dt_sec = std::max(0.0, cur_kf.ts - old_kf.ts);
    const double max_dp_m = PoseGraph4DoF::maxImpliedPosErrM(path_len_m, dt_sec);
    const double high_conf_yaw_bonus = (final_inliers >= 22 && grav_err_deg <= 1.4) ? 0.65 : 0.0;
    const double max_dyaw_deg = std::min(5.0, PoseGraph4DoF::maxImpliedYawDeg(path_len_m, dt_sec) + high_conf_yaw_bonus);
    if (!std::isfinite(dyaw_raw) || eff_dyaw_deg > max_dyaw_deg || eff_dp_m > max_dp_m) {
      out_att.reason = "physics";
      if (record_rejections) {
        recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_physics, out_att, true);
        VLLOG("LOOP rejected (kf=%d->%d, inl=%d): physics drift gate imp=%.1fmm/%.2fdeg > max=%.1fmm/%.2fdeg (path=%.2fm, dt=%.1fs)",
              old_i, cur_i, final_inliers,
              eff_dp_m * 1000.0, eff_dyaw_deg,
              max_dp_m * 1000.0, max_dyaw_deg, path_len_m, dt_sec);
      }
      return false;
    }

    // Express full 6-DoF SE(3) loop measurement T_{old->cur} in old_kf's IMU body frame
    // (preserving PoseLib P3P + Cauchy + UW/Wide ZNCC roll/pitch alongside yaw & XYZ!).
    out_edge.from_idx = old_i;
    out_edge.to_idx = cur_i;
    out_edge.R_rel = R_rel_meas;
    out_edge.t_rel = t_rel_meas;
    out_edge.inliers = final_inliers;
    const double inlier_w = std::clamp(0.70 + 0.045 * std::max(0, final_inliers - 14), 0.70, 2.0);
    const double epi_w = std::clamp(0.85 + 0.008 * std::max(0, epi_inliers - 20), 0.85, 1.35);
    const double grav_w = std::clamp(1.0 - (grav_err_deg / max_grav_deg) * 0.35, 0.65, 1.0);
    const double reproj_w = std::clamp(1.0 - (med_reproj_px / (max_reproj_px + 0.15)) * 0.30, 0.70, 1.0);
    const double roi_frac = (final_inliers > 0) ? (static_cast<double>(roi_inliers) / static_cast<double>(final_inliers)) : 0.0;
    const double roi_edge_w = obj_mode ? (1.0 + 0.35 * roi_frac) : 1.0;
    const double stereo_wide_w = (wide_loop_inliers >= 6) ? 1.15 : 1.0;
    out_edge.weight = inlier_w * epi_w * grav_w * reproj_w * roi_edge_w * stereo_wide_w;
    out_edge.has_info6 = false;
    out_edge.info6.setZero();

    // Phase 3C: Retain exact regularized PSD 6x6 `J^T W J` information matrix from `runJointLM`
    // (or Dual Wide LM) transformed into node `old_i`'s IMU body tangent `[dt_rel; dphi_rel]`.
    if (has_H_cam_final && final_inliers >= 6 && old_kf.R_IC.allFinite() && cur_kf.t_IC.allFinite()) {
      const Eigen::Matrix3d Q = old_kf.R_IC * R_cur_old.transpose();
      const Eigen::Matrix3d Qt = Q.transpose();
      Eigen::Matrix<double, 6, 6> A_inv = Eigen::Matrix<double, 6, 6>::Zero();
      A_inv.topRightCorner<3, 3>() = -Qt;
      A_inv.bottomLeftCorner<3, 3>() = -Qt;
      A_inv.bottomRightCorner<3, 3>() = Qt * skew3(R_rel_meas * cur_kf.t_IC);

      // Divide by kRefVar = 1.5 so H_body matches physical inverse variance (m^-2, rad^-2),
      // then apply scale-invariant D-whitened covariance floor (2.0 mm pos, 0.20 deg rot).
      Eigen::Matrix<double, 6, 6> H_body = (1.0 / 1.5) * (A_inv.transpose() * H_cam_final * A_inv);
      H_body = 0.5 * (H_body + H_body.transpose());
      Eigen::Matrix<double, 6, 1> d_std;
      d_std << 0.0020, 0.0020, 0.0020, 0.0035, 0.0035, 0.0035;
      const Eigen::Matrix<double, 6, 6> D = d_std.asDiagonal();
      const Eigen::Matrix<double, 6, 6> D_inv = d_std.cwiseInverse().asDiagonal();
      const Eigen::Matrix<double, 6, 6> H_n = 0.5 * (D * H_body * D + (D * H_body * D).transpose());
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(H_n);
      if (es.info() == Eigen::Success && es.eigenvalues().allFinite() && es.eigenvectors().allFinite()) {
        Eigen::Matrix<double, 6, 1> lam_reg;
        for (int k = 0; k < 6; ++k) {
          const double lk = std::max(0.0, es.eigenvalues()(k));
          lam_reg(k) = std::clamp(lk / (1.5 + lk), 1e-4, 1.0);
        }
        const double q_scale = std::clamp(grav_w * reproj_w * roi_edge_w * stereo_wide_w, 0.50, 1.35);
        const Eigen::Matrix<double, 6, 6> V = es.eigenvectors();
        Eigen::Matrix<double, 6, 6> info_reg =
            q_scale * (D_inv * (V * lam_reg.asDiagonal() * V.transpose()) * D_inv);
        info_reg = 0.5 * (info_reg + info_reg.transpose());
        if (info_reg.allFinite()) {
          out_edge.info6 = info_reg;
          out_edge.has_info6 = true;
        }
      }
    }

    out_ev.old_kf = old_i;
    out_ev.cur_kf = cur_i;
    out_ev.old_ts = old_kf.ts;
    out_ev.cur_ts = cur_kf.ts;
    out_ev.inliers = final_inliers;
    out_ev.roi_inliers = roi_inliers;
    out_ev.uw_zncc_inliers = uw_zncc_inliers;
    out_ev.wide_inliers = wide_loop_inliers;
    out_ev.wide_cands = wide_loop_cands;
    out_ev.wide_scale = wide_loop_scale;
    out_ev.used_cpu_mnn = used_cpu_mnn;
    out_ev.obj_mode = obj_mode;
    out_ev.reproj_px = med_reproj_px;
    out_ev.grav_err_deg = grav_err_deg;
    out_ev.implied_shift_mm = eff_dp_m * 1000.0;
    out_ev.implied_yaw_deg = eff_dyaw_deg;
    return true;
  }

  LoopMatchFn match_fn_ = nullptr;
  LoopReadyFn ready_fn_ = nullptr;
  double fx_640_ = 432.0;

  mutable std::mutex cam0_mtx_;
  bool has_cam0_ = false;
  OfflineGlobalRacoBa::Camera cam0_;

  mutable std::mutex cam1_mtx_;
  bool has_cam1_ = false;
  OfflineGlobalRacoBa::Camera cam1_;

#if !defined(__ANDROID__) || defined(VIO_LOOP_HOST_TEST)
  std::atomic<bool> host_gpu_laser_offload_{true};
#endif

  std::atomic<bool> enabled_{true};
  std::atomic<uint64_t> reset_gen_{0};
  std::atomic<uint64_t> ba_gen_{0};
  std::atomic<uint64_t> prescan_anchors_gen_{0};
  std::atomic<int> locked_kf_count_{0};
  std::atomic<int> locked_pt_count_{0};
  std::atomic<int> kf_count_{0};
  std::atomic<int> wide_kf_count_{0};
  std::atomic<float> last_wide_scale_{0.0f};
  std::atomic<int> loop_count_{0};
  std::atomic<int> last_loop_kf_atomic_{-100};
  std::atomic<int> last_inliers_{0};
  std::atomic<float> last_drift_mm_{0.0f};
  std::atomic<float> last_drift_yaw_deg_{0.0f};

  // Snapshot throttle state (shared safely between VIO thread and reset())
  mutable std::mutex snap_mtx_;
  bool has_last_snap_ = false;
  double last_snap_ts_ = -1.0;
  bool stationary_retry_used_ = false;
  mutable int blur_defer_cnt_ = 0;
  Eigen::Vector3d last_snap_p_ = Eigen::Vector3d::Zero();
  Eigen::Matrix3d last_snap_R_ = Eigen::Matrix3d::Identity();

  // Queue + worker thread
  std::mutex q_mtx_;
  std::condition_variable q_cv_;
  std::deque<VirtualAnchorKeyframe> pending_;
  bool stop_ = false;
  std::thread worker_;

  // Persistent map + 6-DoF pose graph
  mutable std::mutex map_mtx_;
  std::vector<VirtualAnchorKeyframe> keyframes_;
  std::vector<PoseGraphNode6DoF> graph_nodes_;
  std::vector<LoopEdge6DoF> loop_edges_;
  std::vector<LoopEventRecord> loop_events_;
  std::vector<double> cum_dist_m_;
  std::vector<double> cum_rot_deg_;
  std::vector<PendingLoopHit> pending_loops_;
  LoopDiagStats diag_;
  std::vector<LoopAttemptRecord> attempt_log_;
  std::vector<RawMatchTrace> match_traces_;
  std::vector<LockedWorldAnchor> prescan_world_anchors_;
  int last_loop_kf_idx_ = -100;
  int patch_kf_count_ = 0;
  double last_loop_search_cum_dist_ = -1.0;
  double last_loop_search_cum_rot_ = -1.0;
  double last_loop_search_ts_ = -1.0;
  std::atomic<double> snap_dist_m_{SNAPSHOT_DIST_M};
  std::atomic<double> snap_angle_deg_{SNAPSHOT_ANGLE_DEG};
  std::atomic<double> snap_heartbeat_sec_{0.80};
  size_t luma_ram_budget_bytes_ = LOOP_DEFAULT_LUMA_RAM_BUDGET_BYTES;
  size_t luma_ram_bytes_ = 0;

  // Live 6-DoF SE(3) drift correction (read by computePoseAndTwistAtFrame)
  mutable std::mutex drift_mtx_;
  bool has_loop_ = false;
  Drift6DoF target_drift6_;
  Drift6DoF smooth_drift6_;
  std::vector<LiveDriftSample> live_drift_log_;

  // Lock-free fallback & keyframe/loop-keyed cache for `exportAnchorPointsWorld()`
  mutable std::mutex anchor_cache_mtx_;
  std::vector<float> cached_anchor_pts_;
  uint64_t cached_anchor_gen_ = 0;
  uint64_t cached_anchor_ba_gen_ = 0;
  size_t cached_anchor_kf_count_ = 0;
  size_t cached_anchor_loop_edges_ = 0;
  int cached_anchor_cap_ = 0;
};

#endif  // !VIO_LOOP_HOST_TEST || VIO_LOOP_HOST_CLOSER

}  // namespace supervins
