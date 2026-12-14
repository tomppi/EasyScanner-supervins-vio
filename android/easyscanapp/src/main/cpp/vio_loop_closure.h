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
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#ifndef VIO_LOOP_HOST_TEST
#include <android/log.h>
#include "cpu_topology.h"
#include "offline_global_raco_ba.h"
#include <PoseLib/robust.h>
#define VLLOG(...) __android_log_print(ANDROID_LOG_INFO, "VioLoopClosure", __VA_ARGS__)
#define VLLOGW(...) __android_log_print(ANDROID_LOG_WARN, "VioLoopClosure", __VA_ARGS__)
#else
#include <cstdio>
#ifdef VIO_LOOP_HOST_CLOSER
#include "offline_global_raco_ba.h"
#include <PoseLib/robust.h>
#endif
#define VLLOG(...) do { std::printf("[VioLoop] "); std::printf(__VA_ARGS__); std::printf("\n"); } while (0)
#define VLLOGW(...) do { std::printf("[VioLoop WARN] "); std::printf(__VA_ARGS__); std::printf("\n"); } while (0)
#endif

namespace supervins {

constexpr int LOOP_DESC_DIM = 64;
constexpr int LOOP_MAX_KF_KP = 400;
constexpr int LOOP_MAX_KEYFRAMES = 2000;
// Hard RAM cap for stored 15x15 960x720 patches (~90 KB/KF -> <= 36 MB even on 2000-KF scans).
constexpr int LOOP_MAX_PATCH_KFS = 400;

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
  /// and [dt_sec] seconds of elapsed time: gyro-bias yaw drift grows with time (~0.045 deg/s) even
  /// on slow scans, while short-duration Ultrawide PnP yaw hallucinations remain blocked.
  static double maxImpliedYawDeg(double path_len_m, double dt_sec = 0.0) {
    const double dist_cap = 0.60 + 0.35 * std::max(0.0, path_len_m);
    const double time_cap = 0.60 + 0.045 * std::max(0.0, dt_sec);
    return std::clamp(std::max(dist_cap, time_cap), 0.80, 4.0);
  }

  /// Realistic calibrated-IMU position-drift ceiling (m) for [path_len_m] metres and [dt_sec] s.
  static double maxImpliedPosErrM(double path_len_m, double dt_sec = 0.0) {
    const double dist_cap = 0.06 * std::max(0.0, path_len_m) + 0.02;
    const double time_cap = 0.0005 * std::max(0.0, dt_sec) + 0.02;
    return std::clamp(std::max(dist_cap, time_cap), 0.04, 0.30);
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
  std::vector<float> laser_z_m;
  float patch_scale = 0.0f;
  std::vector<uint8_t> patches;
  std::vector<uint8_t> patch_valid;
  float global_desc[LOOP_DESC_DIM] = {};

  void clearPatches() {
    patch_scale = 0.0f;
    std::vector<uint8_t>().swap(patches);
    std::vector<uint8_t>().swap(patch_valid);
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
    for (int i = 0; i < n_kp; ++i) {
      const float w = (boost_roi && in_roi[i]) ? 2.0f : 1.0f;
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
  // User-requested 5 cm dense snapshot spacing for small / 2D-relief and 3D scans.
  static constexpr double SNAPSHOT_DIST_M = 0.05;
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
  static constexpr double MAX_GRAVITY_ERR_DEG = 1.8;
  static constexpr double MAX_REPROJ_PX = 1.85;
  static constexpr float MAX_PNP_ANCHOR_DEPTH_M = 1.80f;
  static constexpr double MIN_INLIER_SPAN_MAJOR_PX = 120.0;
  static constexpr double MIN_INLIER_SPAN_MINOR_PX = 55.0;
  static constexpr double MAX_CONSENSUS_POS_ERR_M = 0.0085;
  static constexpr double MAX_CONSENSUS_YAW_ERR_DEG = 1.0;
  static constexpr double MAX_PRIOR_RESIDUAL_INCREASE_M = 0.0020;
  static constexpr double MAX_ANY_EDGE_RES_M = 0.0085;
  // 2-hit temporal confirmation (for initial / unanchored loops) + tight graph-confirmed acceptance
  // for follow-up loops that agree directly with the already-closed pose graph.
  static constexpr int CONFIRM_MAX_KF_GAP = 6;
  static constexpr double CONFIRM_MAX_POS_DIFF_M = 0.014;
  static constexpr double CONFIRM_MAX_YAW_DIFF_DEG = 0.80;
  static constexpr double GRAPH_CONFIRM_MAX_POS_DIFF_M = 0.016;
  static constexpr double GRAPH_CONFIRM_MAX_YAW_DIFF_DEG = 0.85;

  // Tight-Tolerance On-Object Mode (auto-enabled ONLY when the user's ROI viewfinder square is
  // active; ROI: OFF keeps 100% exact v1.5.0 thresholds above).
  static constexpr int OBJ_MIN_LOOP_KF_GAP = 6;
  static constexpr double OBJ_MIN_LOOP_PATH_DIST_M = 0.30;
  static constexpr double OBJ_MIN_LOOP_CUM_ROT_DEG = 55.0;
  static constexpr double OBJ_MAX_GRAVITY_ERR_DEG = 1.2;
  static constexpr double OBJ_MAX_REPROJ_PX = 1.45;
  static constexpr double OBJ_MIN_INLIER_SPAN_MAJOR_PX = 85.0;
  static constexpr double OBJ_MIN_INLIER_SPAN_MINOR_PX = 45.0;
  static constexpr double OBJ_CONFIRM_MAX_POS_DIFF_M = 0.008;
  static constexpr double OBJ_CONFIRM_MAX_YAW_DIFF_DEG = 0.55;
  static constexpr double OBJ_GRAPH_CONFIRM_MAX_POS_DIFF_M = 0.009;
  static constexpr double OBJ_GRAPH_CONFIRM_MAX_YAW_DIFF_DEG = 0.60;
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

  /// Mild near-object depth preference used in On-Object Mode (0.25 m -> 0.94, 0.50 m -> 0.81, 1.40 m -> 0.45).
  static double objectDepthWeight(double z_m) {
    if (!std::isfinite(z_m) || z_m <= 0.05) return 0.5;
    const double r = z_m / 0.70;
    return 1.0 / std::sqrt(1.0 + r * r);
  }

  struct PendingLoopHit {
    int cur_kf = -1;
    int old_kf = -1;
    Drift4DoF implied_drift;
    LoopEdge4DoF edge;
  };

  struct LiveDriftSample {
    double ts = 0.0;
    Drift4DoF drift;
  };

  struct LoopEventRecord {
    int old_kf = 0;
    int cur_kf = 0;
    double old_ts = 0.0;
    double cur_ts = 0.0;
    int inliers = 0;
    int roi_inliers = 0;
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

  VioLoopCloser(LoopMatchFn match_fn, LoopReadyFn ready_fn, double fx_640)
      : match_fn_(match_fn), ready_fn_(ready_fn), fx_640_(std::max(120.0, fx_640)) {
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
    }
    {
      std::lock_guard<std::mutex> slk(snap_mtx_);
      has_last_snap_ = false;
      last_snap_ts_ = -1.0;
      stationary_retry_used_ = false;
    }
    {
      std::lock_guard<std::mutex> dlk(drift_mtx_);
      target_drift_ = Drift4DoF{};
      smooth_drift_ = Drift4DoF{};
      has_loop_ = false;
      live_drift_log_.clear();
    }
    loop_count_.store(0, std::memory_order_relaxed);
    kf_count_.store(0, std::memory_order_relaxed);
    last_loop_kf_atomic_.store(-100, std::memory_order_relaxed);
    last_inliers_.store(0, std::memory_order_relaxed);
    last_drift_mm_.store(0.0f, std::memory_order_relaxed);
    last_drift_yaw_deg_.store(0.0f, std::memory_order_relaxed);
  }

  /// Fast O(1) check on VIO thread whether this frame crossed the 5 cm / 10 deg keyframe gate,
  /// OR paused cleanly for 1.2 s after an unmatched arrival frame so LighterGlue can relocalize
  /// the locked 3D Box / Rough Mesh on a crisp motion-free view without bloating the pose graph.
  bool shouldSnapshot(const Eigen::Vector3d &p_CinW, const Eigen::Matrix3d &R_WC, double ts = -1.0) const {
    if (!enabled_.load(std::memory_order_relaxed)) return false;
    const int nkf = kf_count_.load(std::memory_order_relaxed);
    if (nkf >= LOOP_MAX_KEYFRAMES) return false;
    std::lock_guard<std::mutex> slk(snap_mtx_);
    if (!has_last_snap_) return true;
    const double dist = (p_CinW - last_snap_p_).norm();
    if (dist >= SNAPSHOT_DIST_M) return true;
    const double tr = (last_snap_R_.transpose() * R_WC).trace();
    const double cos_ang = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
    const double ang_deg = std::acos(cos_ang) * (180.0 / M_PI);
    if (ang_deg >= SNAPSHOT_ANGLE_DEG) return true;
    if (!stationary_retry_used_ &&
        ts > 0.0 && last_snap_ts_ > 0.0 &&
        (ts - last_snap_ts_) >= STATIONARY_RETRY_SEC &&
        nkf >= OBJ_MIN_LOOP_KF_GAP &&
        nkf < (LOOP_MAX_KEYFRAMES - 100) &&
        last_loop_kf_atomic_.load(std::memory_order_relaxed) < (nkf - 1)) {
      return true;
    }
    return false;
  }

  /// Submit a newly constructed virtual-anchor keyframe (non-blocking push to background worker).
  void submitKeyframe(VirtualAnchorKeyframe &&kf) {
    if (!enabled_.load(std::memory_order_relaxed)) return;
    if (kf.n_3d < MIN_3D_ANCHORS_FOR_KF || kf.n_kp < MIN_3D_ANCHORS_FOR_KF) return;
    const uint64_t g = reset_gen_.load(std::memory_order_acquire);
    kf.gen = g;
    {
      std::lock_guard<std::mutex> slk(snap_mtx_);
      bool moved = !has_last_snap_;
      if (has_last_snap_) {
        const double dist = (kf.p_CinW_vio - last_snap_p_).norm();
        const double tr = (last_snap_R_.transpose() * kf.R_WC_vio).trace();
        const double cos_ang = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
        const double ang_deg = std::acos(cos_ang) * (180.0 / M_PI);
        moved = (dist >= SNAPSHOT_DIST_M) || (ang_deg >= SNAPSHOT_ANGLE_DEG);
      }
      if (moved) {
        last_snap_p_ = kf.p_CinW_vio;
        last_snap_R_ = kf.R_WC_vio;
        has_last_snap_ = true;
        stationary_retry_used_ = false;
      } else {
        // Allow at most 1 stationary retry per pause spot so holding still never drains LOOP_MAX_KEYFRAMES.
        stationary_retry_used_ = true;
      }
      last_snap_ts_ = kf.ts;
    }
    // Peek current smooth drift without stepping EMA (only live pose reads step EMA).
    kf.live_drift_at_capture = peekSmoothDrift();
    kf.computeGlobalDesc();

    {
      std::lock_guard<std::mutex> lk(q_mtx_);
      if (reset_gen_.load(std::memory_order_acquire) != g) return;
      if (pending_.size() >= 6) pending_.pop_front();
      pending_.push_back(std::move(kf));
    }
    q_cv_.notify_one();
  }

  /// Read current live smooth drift without advancing EMA (used when tagging snapshots).
  Drift4DoF peekSmoothDrift() const {
    std::lock_guard<std::mutex> lk(drift_mtx_);
    return has_loop_ ? smooth_drift_ : Drift4DoF{};
  }

  /// Smoothly advance live 4-DoF drift toward the latest pose-graph solution (called on VIO pose read)
  /// and log exact live ramp transitions so retroactive polishing undoes `live_drift(ts)` with zero step.
  Drift4DoF currentSmoothDrift(double ts = -1.0) {
    std::lock_guard<std::mutex> lk(drift_mtx_);
    if (!has_loop_) return Drift4DoF{};
    // Smooth blend (alpha = 0.22) keeps live preview silky-smooth while pulling locked boxes back in ~0.25 s.
    constexpr double alpha = 0.22;
    const Drift4DoF prev = smooth_drift_;
    const double dyaw = Drift4DoF::wrapAngle(target_drift_.yaw - smooth_drift_.yaw);
    smooth_drift_.yaw = Drift4DoF::wrapAngle(smooth_drift_.yaw + alpha * dyaw);
    smooth_drift_.t += alpha * (target_drift_.t - smooth_drift_.t);
    if (ts > 0.0 && live_drift_log_.size() < 4096) {
      const bool first = live_drift_log_.empty();
      const bool moved = first ||
          (smooth_drift_.t - live_drift_log_.back().drift.t).norm() >= 0.0003 ||
          std::fabs(Drift4DoF::wrapAngle(smooth_drift_.yaw - live_drift_log_.back().drift.yaw)) >= 0.0005;
      if (moved) {
        if (first) {
          live_drift_log_.push_back({ts - 1e-4, Drift4DoF{}});
        } else if (ts - live_drift_log_.back().ts > 0.025) {
          // Hold the prior plateau flat right up to the moment the next ramp starts.
          live_drift_log_.push_back({ts - 1e-4, prev});
        }
        if (live_drift_log_.empty() || ts >= live_drift_log_.back().ts) {
          live_drift_log_.push_back({ts, smooth_drift_});
        }
      }
    }
    return smooth_drift_;
  }

  void getStatus(float out6[6]) const {
    out6[0] = enabled_.load(std::memory_order_relaxed) ? 1.0f : 0.0f;
    out6[1] = (float)kf_count_.load(std::memory_order_relaxed);
    out6[2] = (float)loop_count_.load(std::memory_order_relaxed);
    out6[3] = (float)last_inliers_.load(std::memory_order_relaxed);
    out6[4] = last_drift_mm_.load(std::memory_order_relaxed);
    out6[5] = last_drift_yaw_deg_.load(std::memory_order_relaxed);
  }

#ifdef VIO_LOOP_HOST_CLOSER
  /// Synchronous entry point for deterministic x86-64 host unit tests.
  void processKeyframeSyncForTest(VirtualAnchorKeyframe &&kf) {
    kf.gen = reset_gen_.load(std::memory_order_acquire);
    kf.live_drift_at_capture = peekSmoothDrift();
    kf.computeGlobalDesc();
    processKeyframe(std::move(kf));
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

  /// Export per-knot residual 4-DoF corrections [ts, dyaw, dtx, dty, dtz] covering BOTH every
  /// 5 cm pose-graph keyframe AND every exact live-drift EMA ramp timestamp so retroactive
  /// trajectory polishing eliminates all transient loop-closure steps.
  std::vector<double> exportPoseGraphDeltas() {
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
        final_knots.push_back({node.ts, node.finalDrift()});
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
      const Drift4DoF final_d = interpDriftSamples(final_knots, ts, /*zeroBeforeFirst=*/false);
      const Drift4DoF live_d = interpDriftSamples(live_log, ts, /*zeroBeforeFirst=*/true);
      const Drift4DoF res = final_d.compose(live_d.inverse());
      out.push_back(ts);
      out.push_back(res.yaw);
      out.push_back(res.t.x());
      out.push_back(res.t.y());
      out.push_back(res.t.z());
    }
    return out;
  }

  /// Atomically copies the captured RaCo-C + XFeat keyframes, 4-DoF pose-graph starting poses,
  /// and live-drift EMA ramp timestamps into a self-contained `OfflineGlobalRacoBa::Snapshot`
  /// so VIO can tear down immediately while 6-DoF Global BA solves on the export background thread.
  std::unique_ptr<OfflineGlobalRacoBa::Snapshot> exportGlobalBaSnapshot(
      double fx, double fy, double cx, double cy, int width, int height,
      double k1 = 0.0, double k2 = 0.0, double p1 = 0.0, double p2 = 0.0) {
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
        std::memcpy(dst.global_desc, src.global_desc, sizeof(dst.global_desc));
        snap->kfs.push_back(std::move(dst));
      }
    }
    {
      std::lock_guard<std::mutex> dlk(drift_mtx_);
      snap->live_drift_log.reserve(live_drift_log_.size());
      for (const auto &s : live_drift_log_) {
        snap->live_drift_log.push_back({s.ts, s.drift.yaw, s.drift.t});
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
    Drift4DoF latest_drift;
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

      for (size_t s = 0; s < selected_indices.size(); ++s) {
        const int idx = selected_indices[s];
        if (idx < 0 || static_cast<size_t>(idx) >= n) continue;
        if (!opt_R_WC[s].allFinite() || !opt_p_CinW[s].allFinite()) continue;

        auto &kf = keyframes_[static_cast<size_t>(idx)];
        auto &node = graph_nodes_[static_cast<size_t>(idx)];
        const Eigen::Matrix3d R_WI_opt = opt_R_WC[s] * kf.R_IC.transpose();
        const Eigen::Vector3d p_IinW_opt = opt_p_CinW[s] - R_WI_opt * kf.t_IC;
        if (!R_WI_opt.allFinite() || !p_IinW_opt.allFinite()) continue;

        const double dyaw = Drift4DoF::relativeYawZ(R_WI_opt, kf.R_WI_vio);
        node.p_opt = p_IinW_opt;
        node.delta_yaw = dyaw;
        node.is_fixed_anchor = true;
        node.has_anchor_target = true;
        node.anchor_p_target = p_IinW_opt;
        node.anchor_yaw_target = dyaw;

        kf.is_fixed_anchor = true;
        kf.is_prescan_anchor = true;
        kf.has_ba_pose = true;
        kf.ba_R_WC = opt_R_WC[s];
        kf.ba_p_CinW = opt_p_CinW[s];
        orig_to_slot[idx] = static_cast<int>(s);
        ++locked_kfs;
      }

      // Refresh 3D camera-frame anchors on every pre-scan keyframe from verified multi-view BA points
      // (prunes noisy 2-view / narrow-angle depth-tail points before locking keyframe anchors).
      for (const auto &op : opt_points) {
        if (!OfflineGlobalRacoBa::isHighAccuracyAnchor(op)) continue;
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
          if (!p_cam.allFinite() || p_cam.z() < 0.06 || p_cam.z() > 2.50) continue;
          if (kf.has_3d[static_cast<size_t>(ob.kp)] == 0) kf.n_3d++;
          kf.has_3d[static_cast<size_t>(ob.kp)] = 2;
          kf.p3d_cam[static_cast<size_t>(ob.kp)] = p_cam.cast<float>();
        }
      }

      if (locked_kfs > 0 && n >= 2) {
        pending_loops_.clear();
        ba_gen_.fetch_add(1, std::memory_order_acq_rel);
        PoseGraph4DoF::solve(graph_nodes_, loop_edges_);
        latest_drift = graph_nodes_[n - 1].finalDrift();
        lock_ts = graph_nodes_[n - 1].ts;
        have_drift = true;
      }
    }
    if (have_drift) {
      std::lock_guard<std::mutex> dlk(drift_mtx_);
      if (expected_gen != UINT64_MAX &&
          expected_gen != reset_gen_.load(std::memory_order_acquire)) {
        return 0;
      }
      const Drift4DoF prev = has_loop_ ? smooth_drift_ : Drift4DoF{};
      target_drift_ = latest_drift;
      smooth_drift_ = latest_drift;
      if (latest_drift.t.squaredNorm() > 1e-9 || std::fabs(latest_drift.yaw) > 1e-6) {
        has_loop_ = true;
        if (lock_ts > 0.0 && live_drift_log_.size() < 4094) {
          const double log_ts = live_drift_log_.empty()
              ? lock_ts
              : std::max(lock_ts, live_drift_log_.back().ts + 1e-4);
          if (live_drift_log_.empty() || log_ts - live_drift_log_.back().ts > 0.025) {
            live_drift_log_.push_back({log_ts - 1e-4, prev});
          }
          live_drift_log_.push_back({log_ts, latest_drift});
        }
      }
      const double dmm = latest_drift.t.norm() * 1000.0;
      const double dyaw_deg = std::fabs(latest_drift.yaw) * (180.0 / M_PI);
      last_drift_mm_.store(static_cast<float>(dmm), std::memory_order_relaxed);
      last_drift_yaw_deg_.store(static_cast<float>(dyaw_deg), std::memory_order_relaxed);
    }
    return locked_kfs;
  }

  /// Export diagnostic metadata for all closed loops as a compact JSON array string so every
  /// session's `vio_loop_report.json` preserves exact loop verification metrics even after logcat rolls.
  std::string exportLoopEventsJson() {
    std::lock_guard<std::mutex> lk(map_mtx_);
    std::string json = "[";
    char buf[384];
    for (size_t i = 0; i < loop_events_.size(); ++i) {
      const auto &e = loop_events_[i];
      if (i > 0) json += ",";
      std::snprintf(
          buf, sizeof(buf),
          "{\"old_kf\":%d,\"cur_kf\":%d,\"old_ts\":%.3f,\"cur_ts\":%.3f,"
          "\"inliers\":%d,\"roi_inl\":%d,\"obj_mode\":%s,\"reproj_px\":%.2f,\"grav_deg\":%.2f,"
          "\"implied_mm\":%.1f,\"implied_yaw_deg\":%.2f,"
          "\"solved_mm\":%.1f,\"solved_yaw_deg\":%.2f}",
          e.old_kf, e.cur_kf, e.old_ts, e.cur_ts,
          e.inliers, e.roi_inliers, e.obj_mode ? "true" : "false",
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

    char hdr[832];
    std::snprintf(
        hdr, sizeof(hdr),
        "{\"kf_total\":%d,\"fixed_anchors\":%d,\"kf_n3d_first20_mean\":%.1f,\"kf_near3d_first20_mean\":%.1f,"
        "\"kf_near3d_all_mean\":%.1f,\"raco_whitened\":true,\"checks_run\":%d,\"obj_mode_checks\":%d,"
        "\"obj_mode_accepted\":%d,\"rej_no_cand\":%d,"
        "\"rej_pairs\":%d,\"rej_p3d\":%d,\"rej_pnp_inl\":%d,\"rej_ratio\":%d,"
        "\"rej_span\":%d,\"rej_reproj\":%d,\"rej_grav\":%d,\"rej_physics\":%d,"
        "\"pending_queued\":%d,\"rej_consensus\":%d,\"accepted\":%d,\"attempts\":[",
        nkf, fixed_anchors, n3d_first20, near_first20, near_all,
        diag_.checks_run, diag_.obj_mode_checks, diag_.obj_mode_accepted, diag_.rej_no_cand,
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
  std::vector<float> exportAnchorPointsWorld(int max_pts) {
    std::vector<float> out;
    if (max_pts <= 0) return out;
    std::lock_guard<std::mutex> lk(map_mtx_);
    if (keyframes_.empty()) return out;
    out.reserve(static_cast<size_t>(max_pts) * 3);
    std::unordered_set<uint64_t> seen;
    seen.reserve(static_cast<size_t>(max_pts) * 2);
    // Walk newest keyframes first so marks around the active workspace have top priority.
    const int n_kf = static_cast<int>(keyframes_.size());
    for (int k = n_kf - 1; k >= 0 && static_cast<int>(out.size() / 3) < max_pts; --k) {
      const auto &kf = keyframes_[k];
      const Drift4DoF drift = (k < static_cast<int>(graph_nodes_.size()))
          ? graph_nodes_[k].finalDrift()
          : Drift4DoF{};
      const bool has_drift = (drift.yaw != 0.0 || drift.t.squaredNorm() > 0.0);
      const Eigen::Matrix3d Rz = has_drift ? drift.R() : Eigen::Matrix3d::Identity();
      const int n_kp = std::min<int>(kf.n_kp, static_cast<int>(kf.p3d_cam.size()));
      for (int i = 0; i < n_kp && static_cast<int>(out.size() / 3) < max_pts; ++i) {
        // Only export multi-view parallax-verified landmarks (has_3d >= 2) to VioSurfaceLaserCalibrator
        // and the refit overlay so 1-frame 15 mm stereo depths used by RANSAC PnP cannot bias the
        // fitted flat desk plane.
        if (i >= static_cast<int>(kf.has_3d.size()) || kf.has_3d[i] < 2) continue;
        const Eigen::Vector3f &p3 = kf.p3d_cam[i];
        if (!p3.allFinite() || p3.z() < 0.08f || p3.z() > 5.0f) continue;
        Eigen::Vector3d p_w = kf.R_WC_vio * p3.cast<double>() + kf.p_CinW_vio;
        if (has_drift) p_w = Rz * p_w + drift.t;
        if (!p_w.allFinite()) continue;
        // 2.5 cm spatial deduplication voxel key so nearby keyframes don't stack identical dots.
        const int64_t vx = static_cast<int64_t>(std::llround(p_w.x() * 40.0)) + 100000;
        const int64_t vy = static_cast<int64_t>(std::llround(p_w.y() * 40.0)) + 100000;
        const int64_t vz = static_cast<int64_t>(std::llround(p_w.z() * 40.0)) + 100000;
        const uint64_t key =
            ((static_cast<uint64_t>(vx & 0x1FFFFF)) << 42) |
            ((static_cast<uint64_t>(vy & 0x1FFFFF)) << 21) |
            (static_cast<uint64_t>(vz & 0x1FFFFF));
        if (!seen.insert(key).second) continue;
        out.push_back(static_cast<float>(p_w.x()));
        out.push_back(static_cast<float>(p_w.y()));
        out.push_back(static_cast<float>(p_w.z()));
      }
    }
    return out;
  }

private:
  void workerLoop() {
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST)
    // Run bursty loop closure (PnP + 4-DoF pose graph) on the 4-core BIG cluster at low priority
    // (nice +10) so PRIME cpu7 stays 100% exclusive to vio-vis while yielding to vio-backend / es-proc.
    pinCurrentThreadToCluster(CpuCluster::LITTLE, "vio-loop", 10);
#endif
    while (true) {
      VirtualAnchorKeyframe kf;
      {
        std::unique_lock<std::mutex> lk(q_mtx_);
        q_cv_.wait(lk, [&] { return stop_ || !pending_.empty(); });
        if (stop_) return;
        if (pending_.empty()) continue;
        kf = std::move(pending_.front());
        pending_.pop_front();
      }
      if (kf.gen != reset_gen_.load(std::memory_order_acquire)) continue;
      processKeyframe(std::move(kf));
    }
  }

  static double dotGlobal(const float *a, const float *b) {
    double s = 0.0;
    for (int i = 0; i < LOOP_DESC_DIM; ++i) s += (double)a[i] * (double)b[i];
    return s;
  }

  void processKeyframe(VirtualAnchorKeyframe &&kf) {
    const uint64_t kf_gen = kf.gen;
    int cur_idx = -1;
    std::vector<int> cand_indices;

    {
      std::lock_guard<std::mutex> mlk(map_mtx_);
      if (kf_gen != reset_gen_.load(std::memory_order_acquire)) return;
      if ((int)keyframes_.size() >= LOOP_MAX_KEYFRAMES) return;
      cur_idx = (int)keyframes_.size();
      kf.id = cur_idx;

      PoseGraphNode4DoF node;
      node.ts = kf.ts;
      node.p_vio = kf.p_IinW_vio;
      node.R_vio = kf.R_WI_vio;
      node.live_drift_at_capture = kf.is_fixed_anchor ? kf.anchor_drift : kf.live_drift_at_capture;
      node.is_fixed_anchor = kf.is_fixed_anchor;
      if (node.is_fixed_anchor) {
        node.has_anchor_target = true;
        node.anchor_yaw_target = Drift4DoF::wrapAngle(kf.anchor_drift.yaw);
        node.anchor_p_target = Drift4DoF::rotZ(node.anchor_yaw_target) * node.p_vio + kf.anchor_drift.t;
      }

      if (cur_idx == 0) {
        node.p_opt = node.is_fixed_anchor ? node.anchor_p_target : node.p_vio;
        node.delta_yaw = node.is_fixed_anchor ? node.anchor_yaw_target : 0.0;
        cum_dist_m_.push_back(0.0);
        cum_rot_deg_.push_back(0.0);
      } else {
        if (node.is_fixed_anchor) {
          // Fixed splat-locked anchor node: pinned to its exact virtual-world target in W_vio.
          node.p_opt = node.anchor_p_target;
          node.delta_yaw = node.anchor_yaw_target;
        } else {
          // Propagate previous keyframe's solved drift to initialize current node's opt pose cleanly.
          const Drift4DoF prev_d = graph_nodes_.back().finalDrift();
          node.delta_yaw = prev_d.yaw;
          node.p_opt = Drift4DoF::rotZ(prev_d.yaw) * node.p_vio + prev_d.t;
        }
        const double seg = (kf.p_CinW_vio - keyframes_.back().p_CinW_vio).norm();
        cum_dist_m_.push_back(cum_dist_m_.back() + seg);
        const double dtr = (keyframes_.back().R_WC_vio.transpose() * kf.R_WC_vio).trace();
        const double dcos = std::clamp(0.5 * (dtr - 1.0), -1.0, 1.0);
        const double ddeg = std::acos(dcos) * (180.0 / M_PI);
        cum_rot_deg_.push_back(cum_rot_deg_.back() + (std::isfinite(ddeg) ? ddeg : 0.0));
      }

      const bool cur_is_fixed_anchor = node.is_fixed_anchor;
      const bool cur_has_patches = !kf.patches.empty();
      keyframes_.push_back(std::move(kf));
      graph_nodes_.push_back(node);
      if (cur_has_patches) {
        ++patch_kf_count_;
        // Uniformly thin non-fixed older patches once > LOOP_MAX_PATCH_KFS so RAM stays <= ~36 MB.
        if (patch_kf_count_ > LOOP_MAX_PATCH_KFS) {
          bool drop_toggle = false;
          for (size_t pi = 0; pi + 1 < keyframes_.size() && patch_kf_count_ > LOOP_MAX_PATCH_KFS / 2; ++pi) {
            auto &pkf = keyframes_[pi];
            if (pkf.is_fixed_anchor || pkf.is_prescan_anchor || pkf.patches.empty()) continue;
            if (drop_toggle) {
              pkf.clearPatches();
              --patch_kf_count_;
            }
            drop_toggle = !drop_toggle;
          }
        }
      }
      kf_count_.store((int)keyframes_.size(), std::memory_order_relaxed);

      // Fixed splat-locked keyframes are stored in the map as zero-drift targets for future
      // unlocked/dropout segments, but skip LighterGlue search while actively locked to the splat.
      const auto &cur = keyframes_[cur_idx];
      const bool cur_obj_mode = cur.roi_active;
      const int min_kf_gap = cur_obj_mode ? OBJ_MIN_LOOP_KF_GAP : MIN_LOOP_KF_GAP;
      const int max_scored_cands = cur_obj_mode ? 3 : 2;
      const int min_cand_sep = cur_obj_mode ? 3 : 5;
      if (!cur_is_fixed_anchor &&
          cur_idx >= min_kf_gap && (cur_idx - last_loop_kf_idx_) >= MIN_LOOP_COOLDOWN_KFS && ready_fn_ && ready_fn_()) {
        ++diag_.checks_run;
        if (cur_obj_mode) ++diag_.obj_mode_checks;
        // Score eligible older keyframes using global XFeat descriptor cosine similarity + geometry.
        const Drift4DoF cur_d = graph_nodes_[cur_idx].finalDrift();
        const Eigen::Vector3d cur_cam_opt = Drift4DoF::rotZ(cur_d.yaw) * cur.p_CinW_vio + cur_d.t;
        const Eigen::Vector3d cur_look_opt = (Drift4DoF::rotZ(cur_d.yaw) * cur.R_WC_vio).col(2);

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
          const int req_gap = pair_obj ? OBJ_MIN_LOOP_KF_GAP : MIN_LOOP_KF_GAP;
          if (cur_idx - old_i < req_gap) continue;
          const double path_dist = cum_dist_m_[cur_idx] - cum_dist_m_[old_i];
          const double path_rot_deg = cum_rot_deg_[cur_idx] - cum_rot_deg_[old_i];
          if (path_dist < req_path_m && path_rot_deg < req_rot_deg) continue;
          const double cos_sim = dotGlobal(cur.global_desc, old.global_desc);

          const Drift4DoF old_d = graph_nodes_[old_i].finalDrift();
          const Eigen::Vector3d old_cam_opt = Drift4DoF::rotZ(old_d.yaw) * old.p_CinW_vio + old_d.t;
          const Eigen::Vector3d old_look_opt = (Drift4DoF::rotZ(old_d.yaw) * old.R_WC_vio).col(2);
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
        for (const auto &c : scored) {
          bool far_from_chosen = true;
          for (int prev_c : cand_indices) {
            if (std::abs(c.idx - prev_c) < min_cand_sep) { far_from_chosen = false; break; }
          }
          if (far_from_chosen) {
            cand_indices.push_back(c.idx);
            if ((int)cand_indices.size() >= max_scored_cands) break;
          }
        }
        if (best_prox_idx >= 0) {
          bool already_covered = false;
          for (int prev_c : cand_indices) {
            if (std::abs(best_prox_idx - prev_c) < min_cand_sep) { already_covered = true; break; }
          }
          if (!already_covered) cand_indices.push_back(best_prox_idx);
        }
        if (cand_indices.empty()) ++diag_.rej_no_cand;
      }
    }

    if (cand_indices.empty() || !match_fn_) return;

    // Run LighterGlue + gravity-verified PnP outside map_mtx_ so export/reads never block on inference.
    LoopEdge4DoF cand_edge;
    LoopEventRecord ev;
    LoopAttemptRecord cand_att;
    bool have_cand = false;
    int cand_tried = 0;
    for (int old_i : cand_indices) {
      if (kf_gen != reset_gen_.load(std::memory_order_acquire)) return;
      // Yield 30 ms between consecutive candidate LighterGlue checks so background loop closure
      // never queues 2-4 back-to-back 28 ms HTP calls in front of live vio-vis!
      if (cand_tried > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        if (kf_gen != reset_gen_.load(std::memory_order_acquire)) return;
      }
      ++cand_tried;
      LoopEdge4DoF edge;
      LoopEventRecord cand_ev;
      LoopAttemptRecord att;
      if (verifyCandidateEdge(old_i, cur_idx, kf_gen, edge, cand_ev, att)) {
        cand_edge = edge;
        ev = cand_ev;
        cand_att = att;
        have_cand = true;
        break;  // One solid loop edge per keyframe is enough!
      }
    }

    if (!have_cand) return;

    // 2-hit temporal confirmation + trial-solve 4-DoF pose graph consensus:
    // require two independent nearby keyframes (1..5 KFs apart) to predict the same world drift
    // within <= 8 mm and <= 0.45 deg before mutating the pose graph, filtering out isolated PnP noise.
    Drift4DoF new_target;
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

      // Prune stale unconfirmed hits older than CONFIRM_MAX_KF_GAP keyframes.
      pending_loops_.erase(
          std::remove_if(pending_loops_.begin(), pending_loops_.end(), [&](const PendingLoopHit &h) {
            return (cur_idx - h.cur_kf) > CONFIRM_MAX_KF_GAP || h.cur_kf >= cur_idx;
          }),
          pending_loops_.end());

      const double confirm_pos_m = ev.obj_mode ? OBJ_CONFIRM_MAX_POS_DIFF_M : CONFIRM_MAX_POS_DIFF_M;
      const double confirm_yaw_deg = ev.obj_mode ? OBJ_CONFIRM_MAX_YAW_DIFF_DEG : CONFIRM_MAX_YAW_DIFF_DEG;
      const double graph_confirm_pos_m = ev.obj_mode ? OBJ_GRAPH_CONFIRM_MAX_POS_DIFF_M : GRAPH_CONFIRM_MAX_POS_DIFF_M;
      const double graph_confirm_yaw_deg = ev.obj_mode ? OBJ_GRAPH_CONFIRM_MAX_YAW_DIFF_DEG : GRAPH_CONFIRM_MAX_YAW_DIFF_DEG;
      const double max_cons_pos_m = ev.obj_mode ? OBJ_MAX_CONSENSUS_POS_ERR_M : MAX_CONSENSUS_POS_ERR_M;
      const double max_cons_yaw_deg = ev.obj_mode ? OBJ_MAX_CONSENSUS_YAW_ERR_DEG : MAX_CONSENSUS_YAW_ERR_DEG;
      const double max_any_edge_m = ev.obj_mode ? OBJ_MAX_ANY_EDGE_RES_M : MAX_ANY_EDGE_RES_M;

      const Drift4DoF cur_implied = PoseGraph4DoF::impliedWorldDrift(
          graph_nodes_[cand_edge.from_idx], graph_nodes_[cur_idx], cand_edge);
      bool confirmed = false;
      bool graph_confirmed = false;
      bool has_partner = false;
      PendingLoopHit partner{};
      int confirmed_prev_kf = -1;
      double confirmed_pos_mm = 0.0;
      double confirmed_yaw_deg = 0.0;
      for (const auto &ph : pending_loops_) {
        double pd_m = 0.0, yd_deg = 0.0;
        if (PoseGraph4DoF::driftsAgreeAt(
                ph.implied_drift, cur_implied, graph_nodes_[cur_idx].p_vio,
                confirm_pos_m, confirm_yaw_deg, pd_m, yd_deg)) {
          confirmed = true;
          has_partner = true;
          partner = ph;
          confirmed_prev_kf = ph.cur_kf;
          confirmed_pos_mm = pd_m * 1000.0;
          confirmed_yaw_deg = yd_deg;
          break;
        }
      }
      // Graph-confirmed acceptance: once >=1 loop is established, a verified follow-up loop that
      // agrees directly with the already-closed pose graph joins immediately (subject to full
      // trial-solve consensus verification below) instead of stalling alone in pending.
      if (!confirmed && !loop_edges_.empty()) {
        double pd_m = 0.0, yd_deg = 0.0;
        if (PoseGraph4DoF::driftsAgreeAt(
                graph_nodes_[cur_idx].finalDrift(), cur_implied, graph_nodes_[cur_idx].p_vio,
                graph_confirm_pos_m, graph_confirm_yaw_deg, pd_m, yd_deg)) {
          confirmed = true;
          graph_confirmed = true;
          confirmed_pos_mm = pd_m * 1000.0;
          confirmed_yaw_deg = yd_deg;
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
          double pm = 0.0, yr = 0.0;
          PoseGraph4DoF::edgeResidual(graph_nodes_, pe, pm, yr);
          prior_mean_err += pm;
          prior_max_err = std::max(prior_max_err, pm);
        }
        prior_mean_err /= (double)loop_edges_.size();
      }

      std::vector<PoseGraphNode4DoF> trial_nodes = graph_nodes_;
      std::vector<LoopEdge4DoF> trial_edges = loop_edges_;
      if (has_partner && partner.cur_kf >= 0 && partner.cur_kf < cur_idx &&
          partner.old_kf >= 0 && partner.old_kf < (int)graph_nodes_.size() &&
          (partner.cur_kf - last_loop_kf_idx_) >= MIN_LOOP_COOLDOWN_KFS) {
        trial_edges.push_back(partner.edge);
      }
      trial_edges.push_back(cand_edge);

      auto t0 = std::chrono::steady_clock::now();
      double sig_m = 0.0025;
      double min_dcs = 1.0;
      const bool solved = PoseGraph4DoF::solve(trial_nodes, trial_edges, 25, &sig_m, &min_dcs);
      solve_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      solved_sig_mm = sig_m * 1000.0;
      solved_min_dcs = min_dcs;
      if (solved) {
        bool consistent = true;
        if (!loop_edges_.empty()) {
          double cand_pm = 0.0, cand_yr = 0.0;
          PoseGraph4DoF::edgeResidual(trial_nodes, cand_edge, cand_pm, cand_yr);
          const double cand_ydeg = cand_yr * (180.0 / M_PI);
          double post_prior_mean = 0.0;
          double post_max_err = cand_pm;
          for (const auto &pe : loop_edges_) {
            double pm = 0.0, yr = 0.0;
            PoseGraph4DoF::edgeResidual(trial_nodes, pe, pm, yr);
            post_prior_mean += pm;
            post_max_err = std::max(post_max_err, pm);
          }
          post_prior_mean /= (double)loop_edges_.size();
          if (cand_pm > max_cons_pos_m ||
              cand_ydeg > max_cons_yaw_deg ||
              (post_prior_mean - prior_mean_err) > MAX_PRIOR_RESIDUAL_INCREASE_M ||
              (post_max_err > max_any_edge_m && post_max_err > prior_max_err + 0.001)) {
            consistent = false;
            ++diag_.rej_consensus;
            cand_att.reason = "consensus";
            if (attempt_log_.size() < 96) attempt_log_.push_back(cand_att);
            VLLOGW("LOOP rejected (kf=%d->%d, inl=%d): contradicts graph consensus (cand=%.1fmm/%.2fdeg, priorMean=%.1f->%.1fmm, max=%.1f->%.1fmm)",
                   cand_edge.from_idx, cur_idx, cand_edge.inliers,
                   cand_pm * 1000.0, cand_ydeg,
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
          new_target = graph_nodes_.back().finalDrift();
          total_loops = (int)loop_edges_.size();
          ev.solved_shift_mm = new_target.t.norm() * 1000.0;
          ev.solved_yaw_deg = std::fabs(new_target.yaw) * (180.0 / M_PI);
          if (loop_events_.size() < 256) loop_events_.push_back(ev);
          ++diag_.accepted;
          if (ev.obj_mode) ++diag_.obj_mode_accepted;
          cand_att.reason = "accepted";
          if (attempt_log_.size() < 96) attempt_log_.push_back(cand_att);
          accepted = true;
          if (graph_confirmed) {
            VLLOG("LOOP confirmed by pose graph (agree=%.1fmm/%.2fdeg)", confirmed_pos_mm, confirmed_yaw_deg);
          } else {
            VLLOG("LOOP confirmed by kf=%d (agree=%.1fmm/%.2fdeg)", confirmed_prev_kf, confirmed_pos_mm, confirmed_yaw_deg);
          }
        }
      }
    }

    if (accepted &&
        kf_gen == reset_gen_.load(std::memory_order_acquire) &&
        ba_gen_commit == ba_gen_.load(std::memory_order_acquire)) {
      const double drift_mm = new_target.t.norm() * 1000.0;
      const double drift_deg = std::fabs(new_target.yaw) * (180.0 / M_PI);
      {
        std::lock_guard<std::mutex> dlk(drift_mtx_);
        if (kf_gen != reset_gen_.load(std::memory_order_acquire) ||
            ba_gen_commit != ba_gen_.load(std::memory_order_acquire)) return;
        target_drift_ = new_target;
        has_loop_ = true;
      }
      loop_count_.store(total_loops, std::memory_order_relaxed);
      last_drift_mm_.store((float)drift_mm, std::memory_order_relaxed);
      last_drift_yaw_deg_.store((float)drift_deg, std::memory_order_relaxed);
      VLLOG("LOOP #%d closed%s (kf=%d->%d, inl=%d, roi=%d, grav=%.2fdeg, reproj=%.2fpx): shift=%.1f mm, yaw=%.2f deg (sig=%.2fmm, minDCS=%.2f, graph %.2f ms)",
            total_loops, ev.obj_mode ? " [OBJ-RaCo]" : " [RaCo]",
            cand_edge.from_idx, cur_idx, cand_edge.inliers, ev.roi_inliers,
            ev.grav_err_deg, ev.reproj_px, drift_mm, drift_deg, solved_sig_mm, solved_min_dcs, solve_ms);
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

  bool verifyCandidateEdge(int old_i, int cur_i, uint64_t expected_gen, LoopEdge4DoF &out_edge, LoopEventRecord &out_ev, LoopAttemptRecord &out_att) {
    // Copy lightweight keyframe buffers under lock.
    VirtualAnchorKeyframe old_kf, cur_kf;
    double path_len_m = 0.0;
    bool obj_mode = false;
    {
      std::lock_guard<std::mutex> mlk(map_mtx_);
      if (expected_gen != reset_gen_.load(std::memory_order_acquire)) return false;
      if (old_i < 0 || cur_i >= (int)keyframes_.size() || old_i >= cur_i) return false;
      old_kf = keyframes_[old_i];
      cur_kf = keyframes_[cur_i];
      obj_mode = cur_kf.roi_active && old_kf.roi_active;
      const double req_path_m = obj_mode ? OBJ_MIN_LOOP_PATH_DIST_M : MIN_LOOP_PATH_DIST_M;
      const double req_rot_deg = obj_mode ? OBJ_MIN_LOOP_CUM_ROT_DEG : MIN_LOOP_CUM_ROT_DEG;
      const double raw_path_dist = cum_dist_m_[cur_i] - cum_dist_m_[old_i];
      const double raw_path_rot_deg = cum_rot_deg_[cur_i] - cum_rot_deg_[old_i];
      if (raw_path_dist < req_path_m && raw_path_rot_deg < req_rot_deg) return false;
      path_len_m = std::max(0.20, raw_path_dist);
    }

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

    std::vector<int> pairs((size_t)LOOP_MAX_KF_KP * 2, 0);
    const int n_pairs = match_fn_(
        cur_kf.kp.data(), cur_kf.desc.data(), cur_kf.n_kp,
        old_kf.kp.data(), old_kf.desc.data(), old_kf.n_kp,
        pairs.data(), LOOP_MAX_KF_KP);
    out_att.pairs = n_pairs;
    if (n_pairs >= 8) {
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
    if (n_pairs < MIN_PNP_INLIERS_WITH_EPI) {
      out_att.reason = "pairs";
      recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_pairs, out_att, n_pairs >= 12);
      return false;
    }

    // Bidirectional 3D-2D correspondences with per-keypoint RaCo-C 2x2 anisotropic sqrt-info
    // whitening (and near-object depth/ROI weighting in On-Object Mode), deduplicated by unique
    // matched pair `k` so `MIN_PNP_INLIERS` reflects distinct physical 3D landmarks.
    struct BiCorr {
      bool has_old3d = false;
      bool has_cur3d = false;
      bool in_roi = false;
      Eigen::Vector3d p3_old = Eigen::Vector3d::Zero();
      Eigen::Vector2d un_cur = Eigen::Vector2d::Zero();
      Eigen::Vector3d p3_cur = Eigen::Vector3d::Zero();
      Eigen::Vector2d un_old = Eigen::Vector2d::Zero();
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
    for (int k = 0; k < n_pairs; ++k) {
      const int a = pairs[k * 2];      // index in cur_kf
      const int b = pairs[k * 2 + 1];  // index in old_kf
      if (a < 0 || a >= cur_kf.n_kp || b < 0 || b >= old_kf.n_kp) continue;

      bool ok_old = false;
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

      bool ok_cur = false;
      Eigen::Vector3d p3_cur = Eigen::Vector3d::Zero();
      if (a < (int)cur_kf.has_3d.size() && a < (int)cur_kf.p3d_cam.size() && cur_kf.has_3d[a]) {
        const Eigen::Vector3f &p3 = cur_kf.p3d_cam[a];
        if (p3.allFinite() && p3.z() >= 0.08f && p3.z() <= MAX_PNP_ANCHOR_DEPTH_M) {
          ok_cur = true;
          p3_cur = p3.cast<double>();
        }
      }

      if (!ok_old && !ok_cur) continue;
      BiCorr bc;
      bc.has_old3d = ok_old;
      bc.has_cur3d = ok_cur;
      bc.in_roi = (have_cur_roi && cur_kf.in_roi[a] != 0) || (have_old_roi && old_kf.in_roi[b] != 0);
      bc.p3_old = p3_old;
      bc.un_cur = Eigen::Vector2d(cur_kf.un[a * 2], cur_kf.un[a * 2 + 1]);
      bc.p3_cur = p3_cur;
      bc.un_old = Eigen::Vector2d(old_kf.un[b * 2], old_kf.un[b * 2 + 1]);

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
      bc.M_fwd = s_fwd * W_cur;
      bc.M_rev = s_rev * W_old;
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
    // Need >= MIN_PNP_INLIERS_WITH_EPI unique 3D-2D pairs total (standalone requires >= MIN_PNP_INLIERS,
    // or >= MIN_PNP_INLIERS_WITH_EPI backed by >= MIN_EPIPOLAR_INLIERS 2D-2D epipolar matches).
    if (n_unique < MIN_PNP_INLIERS_WITH_EPI) {
      out_att.reason = "p3d";
      recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_p3d, out_att, out_att.p3d >= 10);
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
      // PoseLib LambdaTwist P3P MSAC LO-RANSAC + Cauchy non-linear LM refinement.
      poselib::RansacOptions ransacOpt;
      ransacOpt.max_iterations = 600;
      ransacOpt.min_iterations = 60;
      ransacOpt.success_prob = 0.995;
      ransacOpt.max_reproj_error = reproj_norm;
      ransacOpt.seed = 42;

      poselib::CameraPose pose;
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

    // Joint symmetric 6-DoF SE(3) Levenberg-Marquardt minimizing RaCo-C 2x2 anisotropic
    // covariance-whitened (and near-object depth/ROI weighted) Huber bidirectional residuals.
    auto runJointLM = [&](Eigen::Matrix3d &R_co,
                          Eigen::Vector3d &t_co,
                          const std::vector<int> &active_idx,
                          const std::vector<uint8_t> &dir_mask,
                          double huber_px,
                          int max_iters) {
      auto evalCost = [&](const Eigen::Matrix3d &R, const Eigen::Vector3d &t) -> double {
        const Eigen::Matrix3d Roc = R.transpose();
        double cost = 0.0;
        for (size_t ii = 0; ii < active_idx.size(); ++ii) {
          const auto &bc = bi_corrs[active_idx[ii]];
          const uint8_t dm = dir_mask[ii];
          if ((dm & 1) && bc.has_old3d) {
            const Eigen::Vector3d q = R * bc.p3_old + t;
            if (!q.allFinite() || q.z() <= 0.05) return 1e18;
            const Eigen::Vector2d r_px((q.x() / q.z() - bc.un_cur.x()) * fx_640_,
                                       (q.y() / q.z() - bc.un_cur.y()) * fx_640_);
            const double e = (bc.M_fwd * r_px).norm();
            cost += (e <= huber_px) ? (0.5 * e * e) : (huber_px * (e - 0.5 * huber_px));
          }
          if ((dm & 2) && bc.has_cur3d) {
            const Eigen::Vector3d p = Roc * (bc.p3_cur - t);
            if (!p.allFinite() || p.z() <= 0.05) return 1e18;
            const Eigen::Vector2d r_px((p.x() / p.z() - bc.un_old.x()) * fx_640_,
                                       (p.y() / p.z() - bc.un_old.y()) * fx_640_);
            const double e = (bc.M_rev * r_px).norm();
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
          const auto &bc = bi_corrs[active_idx[ii]];
          const uint8_t dm = dir_mask[ii];
          if ((dm & 1) && bc.has_old3d) {
            const Eigen::Vector3d q = R_co * bc.p3_old + t_co;
            if (q.z() > 0.05) {
              const double inv_z = 1.0 / q.z();
              const Eigen::Vector2d r_px((q.x() * inv_z - bc.un_cur.x()) * fx_640_,
                                         (q.y() * inv_z - bc.un_cur.y()) * fx_640_);
              const Eigen::Vector2d r_w = bc.M_fwd * r_px;
              const double e = r_w.norm();
              const double w = (e > huber_px) ? (huber_px / e) : 1.0;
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
            const Eigen::Vector3d p = Roc * (bc.p3_cur - t_co);
            if (p.z() > 0.05) {
              const double inv_z = 1.0 / p.z();
              const Eigen::Vector2d r_px((p.x() * inv_z - bc.un_old.x()) * fx_640_,
                                         (p.y() * inv_z - bc.un_old.y()) * fx_640_);
              const Eigen::Vector2d r_w = bc.M_rev * r_px;
              const double e = r_w.norm();
              const double w = (e > huber_px) ? (huber_px / e) : 1.0;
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
          if (dx.norm() < 1e-7) break;
        } else {
          lm_lambda = std::min(1e4, lm_lambda * 5.0);
        }
      }
    };

    // Independent bidirectional inlier scorer: when a matched pair has 3D depth in both keyframes,
    // keep whichever direction(s) project cleanly within PNP_INLIER_PX (so a noisy depth on one side
    // never discards a clean 0.8 px landmark on the other side, and LM only fits the inlier side).
    auto evalBiInliers = [&](const Eigen::Matrix3d &R_co,
                             const Eigen::Vector3d &t_co,
                             std::vector<int> &inlier_indices,
                             std::vector<uint8_t> &inlier_dirs,
                             double &med_px_out) -> int {
      inlier_indices.clear();
      inlier_dirs.clear();
      std::vector<double> errs;
      errs.reserve(bi_corrs.size() * 2);
      const Eigen::Matrix3d R_oc = R_co.transpose();
      for (int i = 0; i < (int)bi_corrs.size(); ++i) {
        const auto &bc = bi_corrs[i];
        bool ok_fwd = false, ok_rev = false;
        double e_fwd = 99.0, e_rev = 99.0;
        if (bc.has_old3d) {
          const Eigen::Vector3d q = R_co * bc.p3_old + t_co;
          if (q.allFinite() && q.z() > 0.05) {
            e_fwd = std::hypot(q.x() / q.z() - bc.un_cur.x(), q.y() / q.z() - bc.un_cur.y()) * fx_640_;
            ok_fwd = std::isfinite(e_fwd) && e_fwd <= PNP_INLIER_PX;
          }
        }
        if (bc.has_cur3d) {
          const Eigen::Vector3d p = R_oc * (bc.p3_cur - t_co);
          if (p.allFinite() && p.z() > 0.05) {
            e_rev = std::hypot(p.x() / p.z() - bc.un_old.x(), p.y() / p.z() - bc.un_old.y()) * fx_640_;
            ok_rev = std::isfinite(e_rev) && e_rev <= PNP_INLIER_PX;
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

    auto considerSeed = [&](const Eigen::Matrix3d &R_cand, const Eigen::Vector3d &t_cand) {
      if (!R_cand.allFinite() || !t_cand.allFinite()) return;
      std::vector<int> cand_inl;
      std::vector<uint8_t> cand_dirs;
      double cand_med = 99.0;
      const int n_inl = evalBiInliers(R_cand, t_cand, cand_inl, cand_dirs, cand_med);
      if (n_inl > (int)best_inliers.size() ||
          (n_inl == (int)best_inliers.size() && n_inl > 0 && cand_med < best_med_px)) {
        R_cur_old = R_cand;
        t_cur_old = t_cand;
        best_inliers = std::move(cand_inl);
        best_dirs = std::move(cand_dirs);
        best_med_px = cand_med;
        have_seed = true;
      }
    };

    // Seed 1 & 2: Blind bidirectional OpenCV EPNP RANSAC (works even under >20 cm / >15° drift).
    Eigen::Matrix3d R_cand;
    Eigen::Vector3d t_cand;
    if (tryRansacSeed(fwd_obj, fwd_img, /*invert_to_cur_old=*/false, R_cand, t_cand)) {
      considerSeed(R_cand, t_cand);
    }
    if (tryRansacSeed(rev_obj, rev_img, /*invert_to_cur_old=*/true, R_cand, t_cand)) {
      considerSeed(R_cand, t_cand);
    }
    // Seed 3: VIO relative pose + coarse-to-fine bidirectional Huber 6-DoF LM across ALL pairs
    // simultaneously (recovers high-inlier optima even when fwd_obj & rev_obj each have < 12 pts).
    {
      Eigen::Matrix3d R_vio_seed = cur_kf.R_WC_vio.transpose() * old_kf.R_WC_vio;
      Eigen::Vector3d t_vio_seed = cur_kf.R_WC_vio.transpose() * (old_kf.p_CinW_vio - cur_kf.p_CinW_vio);
      if (R_vio_seed.allFinite() && t_vio_seed.allFinite()) {
        std::vector<int> all_idx(bi_corrs.size());
        for (int i = 0; i < (int)bi_corrs.size(); ++i) all_idx[i] = i;
        std::vector<uint8_t> all_dirs(bi_corrs.size(), 3u);
        runJointLM(R_vio_seed, t_vio_seed, all_idx, all_dirs, 8.0, 12);
        runJointLM(R_vio_seed, t_vio_seed, all_idx, all_dirs, 2.5, 12);
        considerSeed(R_vio_seed, t_vio_seed);
      }
    }

    if (!have_seed || (int)best_inliers.size() < 6) {
      out_att.inliers = (int)best_inliers.size();
      out_att.reason = "inl";
      recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_pnp_inl, out_att, out_att.inliers >= 12);
      return false;
    }

    // Final tight Huber 6-DoF SE(3) LM refinement over the winning seed's verified bidirectional inliers.
    runJointLM(R_cur_old, t_cur_old, best_inliers, best_dirs, 1.5, 12);

    // Re-score final unique bidirectional inliers & median reprojection error after joint LM.
    const int final_inliers = evalBiInliers(R_cur_old, t_cur_old, best_inliers, best_dirs, best_med_px);
    out_att.inliers = final_inliers;

    // 2D-2D Epipolar Sampson verification across ALL LighterGlue matches using E = [t_co]_x R_co
    // (or pure-rotation ray agreement when baseline < 2.5 cm) so strong 80-100 match return-arc
    // frames with 14-17 converged 3D anchors are still geometrically verified by 30-70+ matches.
    int epi_inliers = 0;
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
          if (std::isfinite(sampson_px) && sampson_px <= 2.5) ++epi_inliers;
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
          if (std::isfinite(e) && e <= 4.0) ++epi_inliers;
        }
      }
    }

    const bool pass_inliers = (final_inliers >= MIN_PNP_INLIERS) ||
        (final_inliers >= MIN_PNP_INLIERS_WITH_EPI && epi_inliers >= MIN_EPIPOLAR_INLIERS);
    if (!pass_inliers) {
      out_att.reason = "inl";
      recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_pnp_inl, out_att, final_inliers >= 12);
      return false;
    }

    const double inlier_ratio = (double)final_inliers / (double)n_unique;
    if (inlier_ratio < 0.40 && final_inliers < 32 && !(epi_inliers >= 45 && inlier_ratio >= 0.32)) {
      out_att.reason = "ratio";
      recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_ratio, out_att, true);
      return false;
    }

    // 2D spatial parallax spread check across unique inlier rays in cur_kf.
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
    out_att.roi_inliers = roi_inliers;
    const double span_x = max_ux - min_ux;
    const double span_y = max_uy - min_uy;
    const double min_span_major = obj_mode ? OBJ_MIN_INLIER_SPAN_MAJOR_PX : MIN_INLIER_SPAN_MAJOR_PX;
    const double min_span_minor = obj_mode ? OBJ_MIN_INLIER_SPAN_MINOR_PX : MIN_INLIER_SPAN_MINOR_PX;
    if (std::max(span_x, span_y) < min_span_major ||
        std::min(span_x, span_y) < min_span_minor) {
      out_att.reason = "span";
      recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_span, out_att, true);
      return false;
    }

    const double med_reproj_px = best_med_px;
    const double max_reproj_px = obj_mode ? OBJ_MAX_REPROJ_PX : MAX_REPROJ_PX;
    out_att.reproj_px = std::isfinite(med_reproj_px) ? med_reproj_px : 99.0;
    if (!std::isfinite(med_reproj_px) || med_reproj_px > max_reproj_px) {
      out_att.reason = "reproj";
      recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_reproj, out_att, true);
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
      recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_grav, out_att, true);
      return false;
    }

    // Convert camera pose back to IMU body pose:
    //   R_WI_cur_pnp = R_WC_cur_pnp * R_IC^T
    //   p_IinW_cur_pnp = p_CinW_cur_pnp - R_WI_cur_pnp * t_IC
    const Eigen::Matrix3d R_WI_cur_pnp = R_WC_cur_pnp * cur_kf.R_IC.transpose();
    const Eigen::Vector3d p_IinW_cur_pnp = p_CinW_cur_pnp - R_WI_cur_pnp * cur_kf.t_IC;

    // Exact gimbal-free Z-axis yaw drift between PnP and raw VIO (works in portrait & straight-down!).
    const double dyaw_loop = Drift4DoF::relativeYawZ(R_WI_cur_pnp, cur_kf.R_WI_vio);
    const double implied_dyaw_deg = std::fabs(dyaw_loop) * (180.0 / M_PI);
    const double implied_dp_m = (p_IinW_cur_pnp - cur_kf.p_IinW_vio).norm();
    out_att.imp_mm = std::isfinite(implied_dp_m) ? implied_dp_m * 1000.0 : 999.0;
    out_att.imp_yaw_deg = std::isfinite(implied_dyaw_deg) ? implied_dyaw_deg : 99.0;
    const double dt_sec = std::max(0.0, cur_kf.ts - old_kf.ts);
    const double max_dp_m = PoseGraph4DoF::maxImpliedPosErrM(path_len_m, dt_sec);
    const double max_dyaw_deg = PoseGraph4DoF::maxImpliedYawDeg(path_len_m, dt_sec);
    if (!std::isfinite(dyaw_loop) || implied_dyaw_deg > max_dyaw_deg || implied_dp_m > max_dp_m) {
      out_att.reason = "physics";
      recordRejectedAttempt(expected_gen, &LoopDiagStats::rej_physics, out_att, true);
      VLLOG("LOOP rejected (kf=%d->%d, inl=%d): physics drift gate imp=%.1fmm/%.2fdeg > max=%.1fmm/%.2fdeg (path=%.2fm, dt=%.1fs)",
            old_i, cur_i, final_inliers,
            implied_dp_m * 1000.0, implied_dyaw_deg,
            max_dp_m * 1000.0, max_dyaw_deg, path_len_m, dt_sec);
      return false;
    }

    // Express loop measurement in old_kf's un-drifted world frame (matches PoseGraph4DoF!).
    out_edge.from_idx = old_i;
    out_edge.to_idx = cur_i;
    out_edge.dp_local = p_IinW_cur_pnp - old_kf.p_IinW_vio;
    out_edge.dyaw = dyaw_loop;
    out_edge.inliers = final_inliers;
    const double inlier_w = std::clamp(0.70 + 0.045 * std::max(0, final_inliers - 14), 0.70, 2.0);
    const double epi_w = std::clamp(0.85 + 0.008 * std::max(0, epi_inliers - 20), 0.85, 1.35);
    const double grav_w = std::clamp(1.0 - (grav_err_deg / max_grav_deg) * 0.35, 0.65, 1.0);
    const double reproj_w = std::clamp(1.0 - (med_reproj_px / (max_reproj_px + 0.15)) * 0.30, 0.70, 1.0);
    const double roi_frac = (final_inliers > 0) ? (static_cast<double>(roi_inliers) / static_cast<double>(final_inliers)) : 0.0;
    const double roi_edge_w = obj_mode ? (1.0 + 0.35 * roi_frac) : 1.0;
    out_edge.weight = inlier_w * epi_w * grav_w * reproj_w * roi_edge_w;

    out_ev.old_kf = old_i;
    out_ev.cur_kf = cur_i;
    out_ev.old_ts = old_kf.ts;
    out_ev.cur_ts = cur_kf.ts;
    out_ev.inliers = final_inliers;
    out_ev.roi_inliers = roi_inliers;
    out_ev.obj_mode = obj_mode;
    out_ev.reproj_px = med_reproj_px;
    out_ev.grav_err_deg = grav_err_deg;
    out_ev.implied_shift_mm = implied_dp_m * 1000.0;
    out_ev.implied_yaw_deg = implied_dyaw_deg;
    return true;
  }

  LoopMatchFn match_fn_ = nullptr;
  LoopReadyFn ready_fn_ = nullptr;
  double fx_640_ = 432.0;

  std::atomic<bool> enabled_{true};
  std::atomic<uint64_t> reset_gen_{0};
  std::atomic<uint64_t> ba_gen_{0};
  std::atomic<int> kf_count_{0};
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
  Eigen::Vector3d last_snap_p_ = Eigen::Vector3d::Zero();
  Eigen::Matrix3d last_snap_R_ = Eigen::Matrix3d::Identity();

  // Queue + worker thread
  std::mutex q_mtx_;
  std::condition_variable q_cv_;
  std::deque<VirtualAnchorKeyframe> pending_;
  bool stop_ = false;
  std::thread worker_;

  // Persistent map + pose graph
  std::mutex map_mtx_;
  std::vector<VirtualAnchorKeyframe> keyframes_;
  std::vector<PoseGraphNode4DoF> graph_nodes_;
  std::vector<LoopEdge4DoF> loop_edges_;
  std::vector<LoopEventRecord> loop_events_;
  std::vector<double> cum_dist_m_;
  std::vector<double> cum_rot_deg_;
  std::vector<PendingLoopHit> pending_loops_;
  LoopDiagStats diag_;
  std::vector<LoopAttemptRecord> attempt_log_;
  std::vector<RawMatchTrace> match_traces_;
  int last_loop_kf_idx_ = -100;
  int patch_kf_count_ = 0;

  // Live 4-DoF drift correction (read by computePoseAndTwistAtFrame)
  mutable std::mutex drift_mtx_;
  bool has_loop_ = false;
  Drift4DoF target_drift_;
  Drift4DoF smooth_drift_;
  std::vector<LiveDriftSample> live_drift_log_;
};

#endif  // !VIO_LOOP_HOST_TEST || VIO_LOOP_HOST_CLOSER

}  // namespace supervins
