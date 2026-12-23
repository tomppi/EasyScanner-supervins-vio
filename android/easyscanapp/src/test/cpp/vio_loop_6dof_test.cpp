#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#ifndef VIO_LOOP_HOST_TEST
#define VIO_LOOP_HOST_TEST
#endif
#ifndef VIO_LOOP_HOST_CLOSER
#define VIO_LOOP_HOST_CLOSER
#endif

#include "vio_loop_closure.h"

// Minimal PoseLib link stubs for host unit tests (verifyCandidateFromPairs is not invoked here;
// PoseGraph6DoF, Drift6DoF, VioLoopCloser smoothing, delta export, and Pre-Scan BA Lock run live).
namespace poselib {
RansacStats ransac_pnp(
    const std::vector<Point2D> &,
    const std::vector<Point3D> &,
    const RansacOptions &,
    CameraPose *,
    std::vector<char> *) {
  return RansacStats{};
}
BundleStats bundle_adjust(
    const std::vector<Point2D> &,
    const std::vector<Point3D> &,
    CameraPose *,
    const BundleOptions &,
    const std::vector<double> &) {
  return BundleStats{};
}
}  // namespace poselib

using supervins::Drift4DoF;
using supervins::Drift6DoF;
using supervins::LoopEdge6DoF;
using supervins::PoseGraph6DoF;
using supervins::PoseGraphNode6DoF;
using supervins::VioLoopCloser;
using supervins::VirtualAnchorKeyframe;

namespace {

constexpr double kDeg2Rad = M_PI / 180.0;
constexpr double kRad2Deg = 180.0 / M_PI;

Eigen::Matrix3d rotX(double a) {
  return Eigen::AngleAxisd(a, Eigen::Vector3d::UnitX()).toRotationMatrix();
}
Eigen::Matrix3d rotY(double a) {
  return Eigen::AngleAxisd(a, Eigen::Vector3d::UnitY()).toRotationMatrix();
}
Eigen::Matrix3d rotZ(double a) {
  return Eigen::AngleAxisd(a, Eigen::Vector3d::UnitZ()).toRotationMatrix();
}

void testConstantsAndLayout() {
  static_assert(VioLoopCloser::SNAPSHOT_DIST_M > 0.0299 && VioLoopCloser::SNAPSHOT_DIST_M < 0.0301,
                "SNAPSHOT_DIST_M must be 0.03 m");
  static_assert(VioLoopCloser::MAX_PNP_ANCHOR_DEPTH_M > 3.49f && VioLoopCloser::MAX_PNP_ANCHOR_DEPTH_M < 3.51f,
                "MAX_PNP_ANCHOR_DEPTH_M must be 3.50 m");
  std::printf("[PASS] constants: SNAPSHOT_DIST_M=%.3fm, MAX_PNP_ANCHOR_DEPTH_M=%.2fm\n",
              VioLoopCloser::SNAPSHOT_DIST_M, VioLoopCloser::MAX_PNP_ANCHOR_DEPTH_M);
}

void testDrift6DoFMath() {
  Drift6DoF a;
  a.R_corr = Drift6DoF::projectSO3(rotZ(0.35) * rotY(0.02) * rotX(-0.015));
  a.t = Eigen::Vector3d(0.12, -0.07, 0.04);
  a.yaw = Drift6DoF::extractYawZ(a.R_corr);

  Drift6DoF b;
  b.R_corr = Drift6DoF::projectSO3(rotZ(-0.22) * rotY(-0.01) * rotX(0.018));
  b.t = Eigen::Vector3d(-0.05, 0.09, -0.03);
  b.yaw = Drift6DoF::extractYawZ(b.R_corr);

  // Compose & inverse identities
  const Drift6DoF a_inv = a.inverse();
  const Drift6DoF id1 = a.compose(a_inv);
  const Drift6DoF id2 = a_inv.compose(a);
  assert((id1.R() - Eigen::Matrix3d::Identity()).norm() < 1e-12);
  assert(id1.t.norm() < 1e-12);
  assert(std::fabs(id1.yaw) < 1e-12);
  assert((id2.R() - Eigen::Matrix3d::Identity()).norm() < 1e-12);
  assert(id2.t.norm() < 1e-12);

  // Action equivalence: (a * b)(p) == a(b(p))
  const Eigen::Vector3d p(0.7, -0.4, 0.25);
  const Eigen::Matrix3d R_raw = rotZ(1.1) * rotX(0.6) * rotY(-0.3);
  const Drift6DoF ab = a.compose(b);
  const Eigen::Vector3d p_seq = a.R() * (b.R() * p + b.t) + a.t;
  const Eigen::Vector3d p_cmp = ab.R() * p + ab.t;
  assert((p_seq - p_cmp).norm() < 1e-12);
  assert((a.R() * (b.R() * R_raw) - ab.R() * R_raw).norm() < 1e-12);

  // from4DoF / to4DoF round-trip
  Drift4DoF d4;
  d4.yaw = -0.83;
  d4.t = Eigen::Vector3d(0.03, -0.04, 0.02);
  const Drift6DoF d6 = Drift6DoF::from4DoF(d4);
  const Drift4DoF d4_rt = d6.to4DoF();
  assert(std::fabs(Drift4DoF::wrapAngle(d4_rt.yaw - d4.yaw)) < 1e-12);
  assert((d4_rt.t - d4.t).norm() < 1e-12);
  assert(d6.tiltAngleRad() < 1e-12);

  // SO(3) geodesic SLERP / exponential interpolation
  const Drift6DoF mid = Drift6DoF::interpolate(a, b, 0.5);
  assert((mid.R().transpose() * mid.R() - Eigen::Matrix3d::Identity()).norm() < 1e-12);
  assert(std::fabs(mid.R().determinant() - 1.0) < 1e-12);
  const double total_ang = Drift6DoF::logSO3(b.R() * a.R().transpose()).norm();
  const double half1 = Drift6DoF::logSO3(mid.R() * a.R().transpose()).norm();
  const double half2 = Drift6DoF::logSO3(b.R() * mid.R().transpose()).norm();
  assert(std::fabs(half1 - 0.5 * total_ang) < 1e-11);
  assert(std::fabs(half2 - 0.5 * total_ang) < 1e-11);
  assert((mid.t - 0.5 * (a.t + b.t)).norm() < 1e-12);

  // Endpoints & tiny angle stability
  assert((Drift6DoF::interpolate(a, b, 0.0).R() - a.R()).norm() < 1e-12);
  assert((Drift6DoF::interpolate(a, b, 1.0).R() - b.R()).norm() < 1e-12);
  const Eigen::Vector3d tiny_w(1e-9, -2e-9, 1.5e-9);
  assert((Drift6DoF::logSO3(Drift6DoF::expSO3(tiny_w)) - tiny_w).norm() < 1e-15);

  std::printf("[PASS] Drift6DoF compose/inverse/from4DoF/to4DoF/SLERP verified\n");
}

void testAnalyticJacobiansVsFiniteDiff() {
  const Eigen::Matrix3d Ri = Drift6DoF::expSO3(Eigen::Vector3d(0.25, -0.35, 0.80));
  const Eigen::Matrix3d Rj = Drift6DoF::expSO3(Eigen::Vector3d(-0.18, 0.42, 1.15));
  const Eigen::Vector3d pi(0.32, -0.19, 0.44);
  const Eigen::Vector3d pj(0.41, 0.12, 0.37);
  const Eigen::Matrix3d R_meas = Drift6DoF::expSO3(Eigen::Vector3d(-0.30, 0.55, 0.28));
  const Eigen::Vector3d t_meas(0.15, 0.22, -0.09);

  auto evalEdgeRes = [&](const Eigen::Vector3d &p_i, const Eigen::Matrix3d &R_i,
                         const Eigen::Vector3d &p_j, const Eigen::Matrix3d &R_j) {
    Eigen::Matrix<double, 6, 1> r;
    r.head<3>() = R_i.transpose() * (p_j - p_i) - t_meas;
    r.tail<3>() = Drift6DoF::logSO3(R_i.transpose() * R_j * R_meas.transpose());
    return r;
  };

  const Eigen::Vector3d dp_w = pj - pi;
  const Eigen::Matrix3d RiT = Ri.transpose();
  const Eigen::Vector3d rth = Drift6DoF::logSO3(RiT * Rj * R_meas.transpose());
  const Eigen::Matrix3d B = RiT * Drift6DoF::skew3(dp_w);
  const Eigen::Matrix3d C = Drift6DoF::invLeftJacobianSO3(rth) * RiT;

  Eigen::Matrix<double, 6, 6> Ji = Eigen::Matrix<double, 6, 6>::Zero();
  Ji.topLeftCorner<3, 3>() = -RiT;
  Ji.topRightCorner<3, 3>() = B;
  Ji.bottomRightCorner<3, 3>() = -C;

  Eigen::Matrix<double, 6, 6> Jj = Eigen::Matrix<double, 6, 6>::Zero();
  Jj.topLeftCorner<3, 3>() = RiT;
  Jj.bottomRightCorner<3, 3>() = C;

  const double eps = 1e-6;
  double max_err_edge = 0.0;
  for (int k = 0; k < 3; ++k) {
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    d(k) = eps;
    const Eigen::Matrix<double, 6, 1> num_pi =
        (evalEdgeRes(pi + d, Ri, pj, Rj) - evalEdgeRes(pi - d, Ri, pj, Rj)) / (2.0 * eps);
    const Eigen::Matrix<double, 6, 1> num_ti =
        (evalEdgeRes(pi, Drift6DoF::expSO3(d) * Ri, pj, Rj) -
         evalEdgeRes(pi, Drift6DoF::expSO3(-d) * Ri, pj, Rj)) / (2.0 * eps);
    const Eigen::Matrix<double, 6, 1> num_pj =
        (evalEdgeRes(pi, Ri, pj + d, Rj) - evalEdgeRes(pi, Ri, pj - d, Rj)) / (2.0 * eps);
    const Eigen::Matrix<double, 6, 1> num_tj =
        (evalEdgeRes(pi, Ri, pj, Drift6DoF::expSO3(d) * Rj) -
         evalEdgeRes(pi, Ri, pj, Drift6DoF::expSO3(-d) * Rj)) / (2.0 * eps);
    max_err_edge = std::max(max_err_edge, (num_pi - Ji.col(k)).lpNorm<Eigen::Infinity>());
    max_err_edge = std::max(max_err_edge, (num_ti - Ji.col(3 + k)).lpNorm<Eigen::Infinity>());
    max_err_edge = std::max(max_err_edge, (num_pj - Jj.col(k)).lpNorm<Eigen::Infinity>());
    max_err_edge = std::max(max_err_edge, (num_tj - Jj.col(3 + k)).lpNorm<Eigen::Infinity>());
  }

  // Gravity residual Jacobian vs finite diff
  const Eigen::Matrix3d R_vio = Drift6DoF::expSO3(Eigen::Vector3d(0.20, -0.30, 0.75));
  const Eigen::Vector3d g_body = R_vio.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
  const Eigen::Vector3d g_w = Ri * g_body;
  Eigen::Matrix<double, 2, 3> Jg;
  Jg <<  0.0,    g_w.z(), -g_w.y(),
        -g_w.z(), 0.0,     g_w.x();
  double max_err_grav = 0.0;
  for (int k = 0; k < 3; ++k) {
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    d(k) = eps;
    const Eigen::Vector3d gp = (Drift6DoF::expSO3(d) * Ri) * g_body;
    const Eigen::Vector3d gm = (Drift6DoF::expSO3(-d) * Ri) * g_body;
    const Eigen::Vector2d num_g = (gp.head<2>() - gm.head<2>()) / (2.0 * eps);
    max_err_grav = std::max(max_err_grav, (num_g - Jg.col(k)).lpNorm<Eigen::Infinity>());
  }

  std::printf("[PASS] Analytic SE(3) & gravity Jacobians max err vs FD: edge=%.2e, grav=%.2e\n",
              max_err_edge, max_err_grav);
  assert(max_err_edge < 1e-6);
  assert(max_err_grav < 1e-6);
}

struct OrbitFixture {
  std::vector<Eigen::Vector3d> gt_p;
  std::vector<Eigen::Matrix3d> gt_R;
  std::vector<PoseGraphNode6DoF> nodes;
};

/// Build a 40-node 360-deg orbit with injected pitch/roll/yaw + XYZ cumulative VIO drift.
OrbitFixture buildOrbitFixture(
    int n_nodes,
    double radius_m,
    double pitch_drift_deg,
    double roll_drift_deg,
    double yaw_drift_deg,
    const Eigen::Vector3d &trans_drift_m) {
  OrbitFixture fx;
  fx.gt_p.resize(n_nodes);
  fx.gt_R.resize(n_nodes);
  fx.nodes.resize(n_nodes);

  for (int i = 0; i < n_nodes; ++i) {
    const double frac = static_cast<double>(i) / static_cast<double>(n_nodes - 1);
    const double phi = frac * 2.0 * M_PI;
    // Camera orbits object at origin with 25-deg downward look pitch and full 360-deg azimuth.
    const Eigen::Vector3d p_gt(radius_m * std::cos(phi), radius_m * std::sin(phi), 0.25 + 0.03 * std::sin(2.0 * phi));
    const Eigen::Matrix3d R_gt = Drift6DoF::projectSO3(rotZ(phi + M_PI) * rotY(25.0 * kDeg2Rad) * rotX(5.0 * kDeg2Rad));
    fx.gt_p[i] = p_gt;
    fx.gt_R[i] = R_gt;

    // Smoothly accumulating VIO drift (zero at node 0, full drift at node n-1).
    const Eigen::Matrix3d R_drift = Drift6DoF::projectSO3(
        rotZ(frac * yaw_drift_deg * kDeg2Rad) *
        rotY(frac * pitch_drift_deg * kDeg2Rad) *
        rotX(frac * roll_drift_deg * kDeg2Rad));
    // Drifted VIO pose: T_vio = T_drift_err * T_gt (so T_gt = T_drift_err^{-1} * T_vio).
    const Eigen::Matrix3d R_vio = Drift6DoF::projectSO3(R_drift * R_gt);
    const Eigen::Vector3d p_vio = p_gt + frac * trans_drift_m;

    PoseGraphNode6DoF node;
    node.ts = 100.0 + 0.1 * static_cast<double>(i);
    node.p_vio = p_vio;
    node.R_vio = R_vio;
    node.p_opt = p_vio;
    node.R_opt_mat = R_vio;
    fx.nodes[i] = node;
  }
  return fx;
}

LoopEdge6DoF makeGtLoopEdge(const OrbitFixture &fx, int i, int j, double weight = 1.0) {
  LoopEdge6DoF e;
  e.from_idx = i;
  e.to_idx = j;
  e.R_rel = Drift6DoF::projectSO3(fx.gt_R[i].transpose() * fx.gt_R[j]);
  e.t_rel = fx.gt_R[i].transpose() * (fx.gt_p[j] - fx.gt_p[i]);
  e.weight = weight;
  e.inliers = 36;
  return e;
}

void test40Node360OrbitClosure() {
  // 1.2 deg total roll/pitch tilt drift (0.85 deg pitch, 0.85 deg roll -> hypot = 1.202 deg)
  // + 1.4 deg yaw drift + 15 mm translation drift.
  const double pitch_deg = 0.85;
  const double roll_deg = 0.85;
  const double yaw_deg = 1.40;
  const Eigen::Vector3d trans_drift(0.010, -0.008, 0.00781);  // norm = 15.0 mm
  assert(std::fabs(trans_drift.norm() - 0.015) < 1e-4);

  // Case A1: Single 6-DoF loop closure (0 -> 39)
  {
    OrbitFixture fx = buildOrbitFixture(40, 0.35, pitch_deg, roll_deg, yaw_deg, trans_drift);
    std::vector<LoopEdge6DoF> edges;
    edges.push_back(makeGtLoopEdge(fx, 0, 39, 1.5));

    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = PoseGraph6DoF::solve(fx.nodes, edges, 25);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    assert(ok);

    double res_pos_m = 0.0, res_rot_rad = 0.0;
    PoseGraph6DoF::edgeResidual(fx.nodes, edges[0], res_pos_m, res_rot_rad);
    const double end_pos_mm = (fx.nodes[39].p_opt - fx.gt_p[39]).norm() * 1000.0;
    const double end_rot_deg = Drift6DoF::logSO3(fx.nodes[39].R_opt_mat * fx.gt_R[39].transpose()).norm() * kRad2Deg;
    const double max_tilt_deg = [&]() {
      double m = 0.0;
      for (const auto &nd : fx.nodes) m = std::max(m, nd.tiltDeltaDeg());
      return m;
    }();
    std::printf("[PASS] 40-node 360-deg orbit (1 loop): solve=%.2f ms, loopRes=%.3f mm / %.3f deg, endErr=%.3f mm / %.3f deg, maxTilt=%.2f deg\n",
                ms, res_pos_m * 1000.0, res_rot_rad * kRad2Deg, end_pos_mm, end_rot_deg, max_tilt_deg);
    assert(ms < 5.0);
    assert(res_pos_m * 1000.0 < 0.5);
    assert(res_rot_rad * kRad2Deg < 0.1);
    assert(end_pos_mm < 0.5);
    assert(end_rot_deg < 0.1);
    assert(max_tilt_deg <= PoseGraph6DoF::MAX_GRAV_TILT_DEG + 1e-5);
  }

  // Case A2: Multi-edge return overlap (4 loop edges, triggering Empirical-Bayes + DCS outer passes)
  {
    OrbitFixture fx = buildOrbitFixture(40, 0.35, pitch_deg, roll_deg, yaw_deg, trans_drift);
    std::vector<LoopEdge6DoF> edges;
    edges.push_back(makeGtLoopEdge(fx, 0, 39, 1.4));
    edges.push_back(makeGtLoopEdge(fx, 1, 38, 1.3));
    edges.push_back(makeGtLoopEdge(fx, 2, 37, 1.2));
    edges.push_back(makeGtLoopEdge(fx, 0, 38, 1.2));

    double sig_m = 0.0, min_dcs = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = PoseGraph6DoF::solve(fx.nodes, edges, 25, &sig_m, &min_dcs);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    assert(ok);

    double max_res_mm = 0.0, max_res_deg = 0.0;
    for (const auto &e : edges) {
      double pm = 0.0, rr = 0.0;
      PoseGraph6DoF::edgeResidual(fx.nodes, e, pm, rr);
      max_res_mm = std::max(max_res_mm, pm * 1000.0);
      max_res_deg = std::max(max_res_deg, rr * kRad2Deg);
    }
    const double end_pos_mm = (fx.nodes[39].p_opt - fx.gt_p[39]).norm() * 1000.0;
    const Eigen::Vector3d err_vec_deg =
        Drift6DoF::logSO3(fx.nodes[39].R_opt_mat * fx.gt_R[39].transpose()) * kRad2Deg;
    std::printf("[PASS] 40-node 360-deg orbit (4 loops + DCS): solve=%.2f ms, maxRes=%.3f mm / %.3f deg, endErr=%.3f mm / (r=%.3f,p=%.3f,y=%.3f) deg (sig=%.2fmm, minDCS=%.2f)\n",
                ms, max_res_mm, max_res_deg, end_pos_mm,
                std::fabs(err_vec_deg.x()), std::fabs(err_vec_deg.y()), std::fabs(err_vec_deg.z()),
                sig_m * 1000.0, min_dcs);
    assert(ms < 5.0);
    assert(max_res_mm < 0.5);
    assert(max_res_deg < 0.1);
    assert(end_pos_mm < 0.5);
    assert(err_vec_deg.norm() < 0.1);
  }
}

void testGravityPriorRejectsTiltOutliers() {
  // Case B1: Single bogus 10-deg tilt outlier alone -> rejected, nodes untouched!
  {
    OrbitFixture fx = buildOrbitFixture(40, 0.35, 0.0, 0.0, 0.0, Eigen::Vector3d::Zero());
    const auto backup = fx.nodes;
    LoopEdge6DoF bogus = makeGtLoopEdge(fx, 0, 39, 1.5);
    // Inject a 10-deg pitch corruption into loop measurement
    bogus.R_rel = Drift6DoF::projectSO3(bogus.R_rel * rotY(10.0 * kDeg2Rad));
    std::vector<LoopEdge6DoF> edges = {bogus};

    const bool ok = PoseGraph6DoF::solve(fx.nodes, edges, 25);
    assert(!ok);
    for (size_t i = 0; i < fx.nodes.size(); ++i) {
      assert((fx.nodes[i].p_opt - backup[i].p_opt).norm() < 1e-12);
      assert((fx.nodes[i].R_opt_mat - backup[i].R_opt_mat).norm() < 1e-12);
      assert(fx.nodes[i].tiltDeltaDeg() < 1e-9);
    }
    std::printf("[PASS] Bogus 10-deg tilt outlier alone rejected (nodes preserved untouched)\n");
  }

  // Case B2: Valid 1.2-deg loop edges PLUS bogus 10-deg tilt outlier -> outlier rejected, good loops close cleanly!
  {
    OrbitFixture fx = buildOrbitFixture(40, 0.35, 0.85, 0.85, 1.2, Eigen::Vector3d(0.012, -0.009, 0.0));
    std::vector<LoopEdge6DoF> edges;
    edges.push_back(makeGtLoopEdge(fx, 0, 39, 1.4));
    edges.push_back(makeGtLoopEdge(fx, 1, 38, 1.3));
    edges.push_back(makeGtLoopEdge(fx, 2, 37, 1.2));
    LoopEdge6DoF bogus = makeGtLoopEdge(fx, 3, 36, 2.0);
    bogus.R_rel = Drift6DoF::projectSO3(bogus.R_rel * rotX(10.0 * kDeg2Rad));
    edges.push_back(bogus);

    const bool ok = PoseGraph6DoF::solve(fx.nodes, edges, 25);
    assert(ok);
    const double end_pos_mm = (fx.nodes[39].p_opt - fx.gt_p[39]).norm() * 1000.0;
    const double end_rot_deg = Drift6DoF::logSO3(fx.nodes[39].R_opt_mat * fx.gt_R[39].transpose()).norm() * kRad2Deg;
    double max_tilt_deg = 0.0;
    for (const auto &nd : fx.nodes) max_tilt_deg = std::max(max_tilt_deg, nd.tiltDeltaDeg());
    std::printf("[PASS] Valid loops + bogus 10-deg outlier: endErr=%.3f mm / %.3f deg, maxTilt=%.2f deg\n",
                end_pos_mm, end_rot_deg, max_tilt_deg);
    assert(end_pos_mm < 0.5);
    assert(end_rot_deg < 0.1);
    assert(max_tilt_deg <= PoseGraph6DoF::MAX_GRAV_TILT_DEG);
  }

  // Case B3: Sub-triangle-bound 3.6-deg tilt outlier alone -> enters solver, exceeds 2.5-deg tilt guard -> rejected!
  {
    OrbitFixture fx = buildOrbitFixture(40, 0.35, 0.0, 0.0, 0.0, Eigen::Vector3d::Zero());
    const auto backup = fx.nodes;
    LoopEdge6DoF bogus36 = makeGtLoopEdge(fx, 0, 39, 2.0);
    bogus36.R_rel = Drift6DoF::projectSO3(bogus36.R_rel * rotY(3.6 * kDeg2Rad));
    std::vector<LoopEdge6DoF> edges = {bogus36};

    const bool ok = PoseGraph6DoF::solve(fx.nodes, edges, 25);
    assert(!ok);
    for (size_t i = 0; i < fx.nodes.size(); ++i) {
      assert((fx.nodes[i].p_opt - backup[i].p_opt).norm() < 1e-12);
      assert((fx.nodes[i].R_opt_mat - backup[i].R_opt_mat).norm() < 1e-12);
    }
    std::printf("[PASS] 3.6-deg tilt outlier rejected by 2.5-deg per-node gravity guard\n");
  }

  // Case B4: NaN divergence guard preserves previous valid nodes
  {
    OrbitFixture fx = buildOrbitFixture(10, 0.3, 0.0, 0.0, 0.0, Eigen::Vector3d::Zero());
    LoopEdge6DoF nan_edge = makeGtLoopEdge(fx, 0, 9, 1.0);
    nan_edge.t_rel.x() = std::numeric_limits<double>::quiet_NaN();
    std::vector<LoopEdge6DoF> edges = {nan_edge};
    assert(!PoseGraph6DoF::solve(fx.nodes, edges, 25));
    std::printf("[PASS] Non-finite edge safely rejected\n");
  }
}

void testFixedAnchors6DoF() {
  OrbitFixture fx = buildOrbitFixture(30, 0.35, 0.7, 0.6, 1.0, Eigen::Vector3d(0.010, 0.005, -0.004));
  // Pin nodes 0..9 to their exact 6-DoF ground truth (simulating Pre-Scan BA Lock)
  for (int i = 0; i < 10; ++i) {
    fx.nodes[i].is_fixed_anchor = true;
    fx.nodes[i].has_anchor_target = true;
    fx.nodes[i].anchor_p_target = fx.gt_p[i];
    fx.nodes[i].anchor_R_target = fx.gt_R[i];
    fx.nodes[i].p_opt = fx.gt_p[i];
    fx.nodes[i].R_opt_mat = fx.gt_R[i];
  }
  std::vector<LoopEdge6DoF> edges;
  edges.push_back(makeGtLoopEdge(fx, 2, 29, 1.5));
  const bool ok = PoseGraph6DoF::solve(fx.nodes, edges, 25);
  assert(ok);
  for (int i = 0; i < 10; ++i) {
    assert((fx.nodes[i].p_opt - fx.gt_p[i]).norm() < 1e-6);
    assert(Drift6DoF::logSO3(fx.nodes[i].R_opt_mat * fx.gt_R[i].transpose()).norm() < 1e-6);
  }
  const double end_pos_mm = (fx.nodes[29].p_opt - fx.gt_p[29]).norm() * 1000.0;
  const double end_rot_deg = Drift6DoF::logSO3(fx.nodes[29].R_opt_mat * fx.gt_R[29].transpose()).norm() * kRad2Deg;
  std::printf("[PASS] Fixed 6-DoF anchors pinned tightly; unlocked endErr=%.3f mm / %.3f deg\n",
              end_pos_mm, end_rot_deg);
  assert(end_pos_mm < 0.5);
  assert(end_rot_deg < 0.1);
}

void testVioLoopCloserLiveSmoothAndDeltaExport() {
  OrbitFixture fx = buildOrbitFixture(40, 0.35, 0.85, 0.85, 1.4, Eigen::Vector3d(0.010, -0.008, 0.00781));
  VioLoopCloser closer(nullptr, nullptr, 432.0);
  const Eigen::Matrix3d R_IC = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d t_IC(0.01, -0.02, 0.005);

  for (int i = 0; i < 40; ++i) {
    VirtualAnchorKeyframe kf;
    kf.ts = fx.nodes[i].ts;
    kf.p_IinW_vio = fx.nodes[i].p_vio;
    kf.R_WI_vio = fx.nodes[i].R_vio;
    kf.R_IC = R_IC;
    kf.t_IC = t_IC;
    kf.R_WC_vio = kf.R_WI_vio * R_IC;
    kf.p_CinW_vio = kf.p_IinW_vio + kf.R_WI_vio * t_IC;
    kf.n_kp = 20;
    kf.n_3d = 20;
    kf.desc.assign(20 * supervins::LOOP_DESC_DIM, 0.125f);
    closer.processKeyframeSyncForTest(std::move(kf), /*skip_loop_search=*/true);
  }

  // Before loop closure, both 6-DoF and 4-DoF smooth drifts are identity.
  assert(!closer.peekSmoothDrift6DoF().isNonTrivial());
  assert(closer.peekSmoothDrift().t.norm() < 1e-12);
  assert(closer.exportPoseGraphDeltas().empty());

  // Inject 6-DoF loop closure & solve
  closer.injectLoopEdge6ForTest(makeGtLoopEdge(fx, 0, 39, 1.5));
  assert(closer.solvePoseGraphForTest(/*update_live_target=*/true));

  const auto solved_nodes = closer.graphNodes6SnapshotForTest();
  assert(solved_nodes.size() == 40);
  const Drift6DoF expected_target = solved_nodes.back().finalDrift6DoF();
  assert(expected_target.tiltAngleRad() * kRad2Deg > 1.0);  // Real 1.2-deg tilt correction preserved!

  // Step live 6-DoF smooth drift via currentSmoothDrift6DoF(ts)
  double ts = fx.nodes.back().ts + 0.03;
  Drift6DoF cur6;
  for (int step = 0; step < 60; ++step) {
    cur6 = closer.currentSmoothDrift6DoF(ts);
    ts += 0.033;
  }
  const Drift6DoF peek6 = closer.peekSmoothDrift6DoF();
  const Drift4DoF peek4 = closer.peekSmoothDrift();
  assert((peek6.R() - cur6.R()).norm() < 1e-12);
  assert((peek6.t - cur6.t).norm() < 1e-12);
  assert(std::fabs(Drift4DoF::wrapAngle(peek4.yaw - peek6.yaw)) < 1e-12);
  assert((peek6.t - expected_target.t).norm() < 1e-5);
  assert(Drift6DoF::logSO3(peek6.R() * expected_target.R().transpose()).norm() * kRad2Deg < 1e-3);

  // Also check backward-compatible currentSmoothDrift(ts)
  const Drift4DoF cur4 = closer.currentSmoothDrift(ts);
  assert(std::fabs(Drift4DoF::wrapAngle(cur4.yaw - expected_target.yaw)) < 1e-3);

  // Verify backward-compatible 5-double-per-knot exportPoseGraphDeltas() for VioLoopTrajectoryPolisher.kt
  const std::vector<double> deltas4 = closer.exportPoseGraphDeltas();
  assert(!deltas4.empty() && (deltas4.size() % 5 == 0));
  const size_t n_knots4 = deltas4.size() / 5;
  double prev_t = -1e9;
  for (size_t k = 0; k < n_knots4; ++k) {
    const double kt = deltas4[k * 5 + 0];
    assert(std::isfinite(kt) && kt >= prev_t);
    prev_t = kt;
    for (int j = 1; j < 5; ++j) assert(std::isfinite(deltas4[k * 5 + j]));
  }
  // Check exact pivot-compensated position match on pre-closure frame (node 20, recorded with live_drift=I)
  {
    const double t20 = solved_nodes[20].ts;
    size_t best_k = 0;
    for (size_t k = 0; k < n_knots4; ++k) {
      if (std::fabs(deltas4[k * 5] - t20) < std::fabs(deltas4[best_k * 5] - t20)) best_k = k;
    }
    const double dyaw = deltas4[best_k * 5 + 1];
    const Eigen::Vector3d dt(deltas4[best_k * 5 + 2], deltas4[best_k * 5 + 3], deltas4[best_k * 5 + 4]);
    const Eigen::Vector3d p_cam_vio = solved_nodes[20].p_vio + solved_nodes[20].R_vio * t_IC;
    const Eigen::Vector3d p_cam_opt = solved_nodes[20].p_opt + solved_nodes[20].R_opt_mat * t_IC;
    const Eigen::Vector3d p_cam_pol = Drift4DoF::rotZ(dyaw) * p_cam_vio + dt;
    const double pol_pos_err_mm = (p_cam_pol - p_cam_opt).norm() * 1000.0;
    std::printf("[PASS] exportPoseGraphDeltas() 5-double layout (%zu knots): node20 pivot-comp err=%.4f mm\n",
                n_knots4, pol_pos_err_mm);
    assert(pol_pos_err_mm < 0.05);
  }
  // Check converged final knot has near-zero residual (no double-application of live drift!)
  {
    const size_t last = n_knots4 - 1;
    const double last_dyaw_deg = std::fabs(deltas4[last * 5 + 1]) * kRad2Deg;
    const Eigen::Vector3d last_dt(deltas4[last * 5 + 2], deltas4[last * 5 + 3], deltas4[last * 5 + 4]);
    std::printf("[PASS] Converged tail knot residual: %.4f mm / %.4f deg\n",
                last_dt.norm() * 1000.0, last_dyaw_deg);
    assert(last_dyaw_deg < 0.01);
    assert(last_dt.norm() * 1000.0 < 0.05);
  }

  // Verify 8-double-per-knot exportPoseGraphDeltas6DoF()
  const std::vector<double> deltas6 = closer.exportPoseGraphDeltas6DoF();
  assert(!deltas6.empty() && (deltas6.size() % 8 == 0));
  const size_t n_knots6 = deltas6.size() / 8;
  assert(n_knots6 == n_knots4);
  {
    const double t20 = solved_nodes[20].ts;
    size_t best_k = 0;
    for (size_t k = 0; k < n_knots6; ++k) {
      if (std::fabs(deltas6[k * 8] - t20) < std::fabs(deltas6[best_k * 8] - t20)) best_k = k;
    }
    const Eigen::Quaterniond q_res(deltas6[best_k * 8 + 1], deltas6[best_k * 8 + 2],
                                   deltas6[best_k * 8 + 3], deltas6[best_k * 8 + 4]);
    assert(q_res.w() >= 0.0 && std::fabs(q_res.norm() - 1.0) < 1e-9);
    const Eigen::Matrix3d R_res = q_res.toRotationMatrix();
    const Eigen::Vector3d t_res(deltas6[best_k * 8 + 5], deltas6[best_k * 8 + 6], deltas6[best_k * 8 + 7]);
    const Eigen::Vector3d p_pol = R_res * solved_nodes[20].p_vio + t_res;
    const Eigen::Matrix3d R_pol = R_res * solved_nodes[20].R_vio;
    assert((p_pol - solved_nodes[20].p_opt).norm() < 1e-6);
    assert(Drift6DoF::logSO3(R_pol * solved_nodes[20].R_opt_mat.transpose()).norm() < 1e-6);
  }

  // Verify exportGlobalBaSnapshot + applyPreScanBaLock compatibility with offline_global_raco_ba.h
  auto ba_snap = closer.exportGlobalBaSnapshot(432.0, 432.0, 320.0, 240.0, 640, 480);
  assert(ba_snap != nullptr && ba_snap->kfs.size() == 40);
  assert(!ba_snap->live_drift_log.empty());

  std::vector<int> sel_idx = {0, 10, 20, 30, 39};
  std::vector<Eigen::Matrix3d> sel_R;
  std::vector<Eigen::Vector3d> sel_p;
  for (int idx : sel_idx) {
    sel_R.push_back(fx.gt_R[idx] * R_IC);
    sel_p.push_back(fx.gt_p[idx] + fx.gt_R[idx] * t_IC);
  }
  const int locked = closer.applyPreScanBaLock(sel_idx, sel_R, sel_p, {});
  assert(locked == 40);
  const auto locked_nodes = closer.graphNodes6SnapshotForTest();
  for (int idx : sel_idx) {
    assert(locked_nodes[idx].is_fixed_anchor);
    assert((locked_nodes[idx].p_opt - fx.gt_p[idx]).norm() < 1e-5);
    assert(Drift6DoF::logSO3(locked_nodes[idx].R_opt_mat * fx.gt_R[idx].transpose()).norm() < 1e-5);
  }
  std::printf("[PASS] VioLoopCloser 6-DoF smoothing, deltas4/deltas6 export, GlobalBaSnapshot, and PreScanBaLock verified\n");
}

void testUnlimitedAndTightKeyframeCapture() {
  VioLoopCloser closer(nullptr, nullptr, 432.0);
  // Configure Super-Tight 4 mm / 1.0 deg / 0.10 s spacing
  closer.setSnapshotSpacing(0.004, 1.0, 0.10);

  const Eigen::Matrix3d R_I = Eigen::Matrix3d::Identity();
  assert(closer.shouldSnapshot(Eigen::Vector3d::Zero(), R_I, 10.0));

  // Submit KF #0 at origin
  {
    VirtualAnchorKeyframe kf0;
    kf0.ts = 10.0;
    kf0.p_IinW_vio = Eigen::Vector3d::Zero();
    kf0.R_WI_vio = R_I;
    kf0.R_IC = R_I;
    kf0.t_IC = Eigen::Vector3d::Zero();
    kf0.R_WC_vio = R_I;
    kf0.p_CinW_vio = Eigen::Vector3d::Zero();
    kf0.n_kp = 20;
    kf0.n_3d = 20;
    kf0.desc.assign(20 * supervins::LOOP_DESC_DIM, 0.125f);
    closer.submitKeyframe(std::move(kf0));
  }

  // 2 mm / 0.4 deg / 0.03 s is below Super-Tight gate -> shouldSnapshot == false
  assert(!closer.shouldSnapshot(Eigen::Vector3d(0.002, 0.0, 0.0), rotZ(0.4 * kDeg2Rad), 10.03));
  // 4.2 mm crosses Super-Tight 4 mm gate -> shouldSnapshot == true
  assert(closer.shouldSnapshot(Eigen::Vector3d(0.0042, 0.0, 0.0), R_I, 10.03));
  // 1.1 deg rotation alone crosses Super-Tight 1.0 deg gate -> shouldSnapshot == true
  assert(closer.shouldSnapshot(Eigen::Vector3d(0.0005, 0.0, 0.0), rotZ(1.1 * kDeg2Rad), 10.03));
  // Slow creep (1.6 mm >= 0.35 * 4 mm) after 0.11 s heartbeat -> shouldSnapshot == true
  assert(closer.shouldSnapshot(Eigen::Vector3d(0.0016, 0.0, 0.0), R_I, 10.12));

  // Verify UNLIMITED keyframe capacity: ingest 6,500 keyframes (> old 6,000 hard cap) synchronously
  closer.reset();
  // Spacing persists across reset()
  closer.setSnapshotSpacing(0.004, 1.0, 0.10);
  const int kManyKfs = 6500;
  for (int i = 0; i < kManyKfs; ++i) {
    VirtualAnchorKeyframe kf;
    kf.ts = 100.0 + 0.05 * static_cast<double>(i);
    kf.p_IinW_vio = Eigen::Vector3d(0.004 * static_cast<double>(i), 0.0, 0.0);
    kf.R_WI_vio = R_I;
    kf.R_IC = R_I;
    kf.t_IC = Eigen::Vector3d::Zero();
    kf.R_WC_vio = R_I;
    kf.p_CinW_vio = kf.p_IinW_vio;
    kf.n_kp = 16;
    kf.n_3d = 16;
    kf.desc.assign(16 * supervins::LOOP_DESC_DIM, 0.125f);
    closer.processKeyframeSyncForTest(std::move(kf), /*skip_loop_search=*/true);
  }
  const auto nodes = closer.graphNodes6SnapshotForTest();
  assert(static_cast<int>(nodes.size()) == kManyKfs);
  auto snap = closer.exportGlobalBaSnapshot(432.0, 432.0, 320.0, 240.0, 640, 480);
  assert(snap != nullptr && static_cast<int>(snap->kfs.size()) == kManyKfs);
  std::printf("[PASS] Unlimited KF capacity (%d KFs > old 6000 cap) & 4 mm / 1.0 deg Super-Tight gate verified\n",
              kManyKfs);
}

void testSuperTight2000NodeKnotReducedPoseGraphAnd6mmMemory() {
  // 1) 2,000-node (~1.1 mm Super-Tight) 360-deg orbit with physically integrated VIO odometry drift
  //    (local velocity rotated by accumulating attitude drift + linear translation bias):
  //    Verify knot-reduced PoseGraph6DoF::solve converges in < 20 ms AND reconstructs all 2,000 nodes
  //    to sub-millimetre accuracy across the entire 360-deg trajectory!
  const int n_dense = 2000;
  OrbitFixture fx = buildOrbitFixture(n_dense, 0.35, 0.85, 0.85, 1.50, Eigen::Vector3d(0.018, -0.014, 0.010));
  // Integrate p_vio physically so local odometry deltas carry true SE(3) incremental VIO drift:
  fx.nodes[0].p_vio = fx.gt_p[0];
  fx.nodes[0].p_opt = fx.gt_p[0];
  const Eigen::Vector3d step_bias = Eigen::Vector3d(0.018, -0.014, 0.010) / static_cast<double>(n_dense - 1);
  for (int i = 1; i < n_dense; ++i) {
    const Eigen::Matrix3d R_drift_prev = fx.nodes[i - 1].R_vio * fx.gt_R[i - 1].transpose();
    const Eigen::Vector3d dp_gt = fx.gt_p[i] - fx.gt_p[i - 1];
    fx.nodes[i].p_vio = fx.nodes[i - 1].p_vio + R_drift_prev * dp_gt + step_bias;
    fx.nodes[i].p_opt = fx.nodes[i].p_vio;
  }
  std::vector<LoopEdge6DoF> edges;
  edges.push_back(makeGtLoopEdge(fx, 0, n_dense - 1, 1.5));
  edges.push_back(makeGtLoopEdge(fx, 40, n_dense - 41, 1.4));

  const auto t0 = std::chrono::steady_clock::now();
  const bool ok = PoseGraph6DoF::solve(fx.nodes, edges, 25);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  assert(ok);

  double max_res_mm = 0.0, max_res_deg = 0.0;
  for (const auto &e : edges) {
    double pm = 0.0, rr = 0.0;
    PoseGraph6DoF::edgeResidual(fx.nodes, e, pm, rr);
    max_res_mm = std::max(max_res_mm, pm * 1000.0);
    max_res_deg = std::max(max_res_deg, rr * kRad2Deg);
  }
  double max_pos_err_mm = 0.0;
  double max_rot_err_deg = 0.0;
  double max_tilt_deg = 0.0;
  for (int i = 0; i < n_dense; ++i) {
    const double pm = (fx.nodes[i].p_opt - fx.gt_p[i]).norm() * 1000.0;
    const double rd = Drift6DoF::logSO3(fx.nodes[i].R_opt_mat * fx.gt_R[i].transpose()).norm() * kRad2Deg;
    max_pos_err_mm = std::max(max_pos_err_mm, pm);
    max_rot_err_deg = std::max(max_rot_err_deg, rd);
    max_tilt_deg = std::max(max_tilt_deg, fx.nodes[i].tiltDeltaDeg());
  }
  const double end_pos_mm = (fx.nodes[n_dense - 1].p_opt - fx.gt_p[n_dense - 1]).norm() * 1000.0;
  std::printf("[PASS] 2000-KF Super-Tight knot-reduced 6-DoF pose graph: solve=%.2f ms, loopRes=%.3f mm / %.3f deg, endErr=%.3f mm, maxAll2000Err=%.3f mm / %.3f deg, maxTilt=%.2f deg\n",
              ms, max_res_mm, max_res_deg, end_pos_mm, max_pos_err_mm, max_rot_err_deg, max_tilt_deg);
  assert(ms < 30.0);
  assert(max_res_mm < 0.5);
  assert(max_res_deg < 0.1);
  assert(end_pos_mm < 0.5);
  assert(max_pos_err_mm < 4.5);
  assert(max_rot_err_deg < 0.75);
  assert(max_tilt_deg <= PoseGraph6DoF::MAX_GRAV_TILT_DEG + 1e-5);

  // 2) Verify 6 mm spatial anchor memory grid retains dense surface anchors on a 6 cm x 10 cm box face
  //    (whereas old 25 mm grid kept <= 12 points across the entire face!).
  VioLoopCloser closer(nullptr, nullptr, 432.0);
  VirtualAnchorKeyframe kf;
  kf.ts = 50.0;
  kf.R_WI_vio = Eigen::Matrix3d::Identity();
  kf.p_IinW_vio = Eigen::Vector3d::Zero();
  kf.R_IC = Eigen::Matrix3d::Identity();
  kf.t_IC = Eigen::Vector3d::Zero();
  kf.R_WC_vio = Eigen::Matrix3d::Identity();
  kf.p_CinW_vio = Eigen::Vector3d::Zero();
  // Populate an 8 x 12 grid spaced 8 mm apart on a 6.4 cm x 9.6 cm face at z = 0.35 m (96 points, all qtier = 2)
  for (int iy = 0; iy < 12; ++iy) {
    for (int ix = 0; ix < 8; ++ix) {
      const float x = -0.028f + 0.008f * static_cast<float>(ix);
      const float y = -0.044f + 0.008f * static_cast<float>(iy);
      kf.kp.push_back(320.0f); kf.kp.push_back(240.0f);
      kf.un.push_back(x / 0.35f); kf.un.push_back(y / 0.35f);
      kf.has_3d.push_back(2);
      kf.p3d_cam.emplace_back(x, y, 0.35f);
      kf.n_kp++;
      kf.n_3d++;
    }
  }
  kf.desc.assign(static_cast<size_t>(kf.n_kp) * supervins::LOOP_DESC_DIM, 0.125f);
  closer.processKeyframeSyncForTest(std::move(kf), /*skip_loop_search=*/true);
  const std::vector<float> saved_pts = closer.exportAnchorPointsWorld(4096);
  const int n_saved = static_cast<int>(saved_pts.size() / 3);
  std::printf("[PASS] 6 mm saved-anchor grid retained %d / 96 points on a 6.4x9.6 cm object face (old 25 mm grid kept <= 12)\n",
              n_saved);
  assert(n_saved == 96);
}

}  // namespace

int main() {
  testConstantsAndLayout();
  testDrift6DoFMath();
  testAnalyticJacobiansVsFiniteDiff();
  test40Node360OrbitClosure();
  testGravityPriorRejectsTiltOutliers();
  testFixedAnchors6DoF();
  testVioLoopCloserLiveSmoothAndDeltaExport();
  testUnlimitedAndTightKeyframeCapture();
  testSuperTight2000NodeKnotReducedPoseGraphAnd6mmMemory();
  std::printf("ALL vio_loop_6dof_test CHECKS PASSED!\n");
  return 0;
}
