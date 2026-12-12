#define GLOBAL_RACO_BA_HOST_TEST
#define GLOBAL_RACO_BA_NO_POSELIB

#include "offline_global_raco_ba.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using supervins::OfflineGlobalRacoBa;

namespace {

OfflineGlobalRacoBa::Snapshot buildOrbitSnapshot(
    int n_kfs,
    double dt_step,
    double total_yaw_drift_deg,
    double total_pos_drift_m,
    int big_gap_after_idx = -1,
    double big_gap_sec = 0.0,
    bool big_gap_stationary = false,
    int inject_step_twist_idx = -1,
    double inject_step_twist_deg = 0.0) {
  OfflineGlobalRacoBa::Snapshot snap;
  snap.cam.fx = 432.0;
  snap.cam.fy = 432.0;
  snap.cam.cx = 320.0;
  snap.cam.cy = 240.0;
  snap.cam.width = 640;
  snap.cam.height = 480;

  // Deterministic 3D textured landmarks distributed around a 0.35 m radius cylinder + tabletop.
  std::mt19937 rng(1337);
  std::uniform_real_distribution<double> u_ang(0.0, 2.0 * M_PI);
  std::uniform_real_distribution<double> u_r(0.06, 0.42);
  std::uniform_real_distribution<double> u_z(-0.22, 0.25);
  std::normal_distribution<float> n_desc(0.0f, 1.0f);

  const int n_pts = 420;
  std::vector<Eigen::Vector3d> world_pts(n_pts);
  std::vector<std::vector<float>> pt_descs(n_pts, std::vector<float>(OfflineGlobalRacoBa::kDescDim));
  for (int i = 0; i < n_pts; ++i) {
    const double a = u_ang(rng);
    const double r = u_r(rng);
    world_pts[i] = Eigen::Vector3d(r * std::cos(a), r * std::sin(a), u_z(rng));
    double n2 = 0.0;
    for (int c = 0; c < OfflineGlobalRacoBa::kDescDim; ++c) {
      float v = n_desc(rng);
      pt_descs[i][c] = v;
      n2 += double(v) * double(v);
    }
    const float inv = float(1.0 / std::sqrt(std::max(1e-9, n2)));
    for (int c = 0; c < OfflineGlobalRacoBa::kDescDim; ++c) pt_descs[i][c] *= inv;
  }

  double ts = 100.0;
  const double orbit_radius = 0.85;
  for (int i = 0; i < n_kfs; ++i) {
    if (i > 0) {
      ts += (i - 1 == big_gap_after_idx) ? big_gap_sec : dt_step;
    }
    const double frac = double(i) / double(std::max(1, n_kfs - 1));
    // Full 410-degree orbit (360 + 50 deg overlap revisit) unless holding stationary across big gap.
    double ang = frac * (410.0 * M_PI / 180.0);
    if (big_gap_stationary && big_gap_after_idx >= 0 && i == big_gap_after_idx + 1) {
      const double prev_frac = double(i - 1) / double(std::max(1, n_kfs - 1));
      ang = prev_frac * (410.0 * M_PI / 180.0) + 0.005;  // < 1 cm, < 0.3 deg stationary pause
    }
    const Eigen::Vector3d eye_true(
        orbit_radius * std::cos(ang),
        orbit_radius * std::sin(ang),
        0.18 + 0.04 * std::sin(2.0 * ang));
    const Eigen::Vector3d target(0.0, 0.0, 0.0);
    const Eigen::Vector3d z_cam = (target - eye_true).normalized();
    const Eigen::Vector3d world_up(0.0, 0.0, 1.0);
    const Eigen::Vector3d x_cam = z_cam.cross(world_up).normalized();
    const Eigen::Vector3d y_cam = z_cam.cross(x_cam).normalized();
    Eigen::Matrix3d R_WC_true;
    R_WC_true.col(0) = x_cam;
    R_WC_true.col(1) = y_cam;
    R_WC_true.col(2) = z_cam;

    // Raw VIO pose with smooth cumulative drift (plus optional single-step twist anomaly).
    double yaw_err_rad = (total_yaw_drift_deg * M_PI / 180.0) * frac;
    if (inject_step_twist_idx >= 0 && i >= inject_step_twist_idx) {
      yaw_err_rad += (inject_step_twist_deg * M_PI / 180.0);
    }
    const Eigen::Matrix3d R_drift = OfflineGlobalRacoBa::rotZ(yaw_err_rad);
    const Eigen::Vector3d t_drift(
        total_pos_drift_m * frac * 0.7,
        -total_pos_drift_m * frac * 0.5,
        total_pos_drift_m * frac * 0.5);

    OfflineGlobalRacoBa::Keyframe kf;
    kf.ts = ts;
    kf.R_WC_vio = R_drift * R_WC_true;
    kf.p_CinW_vio = R_drift * eye_true + t_drift;
    kf.R_WC_init = kf.R_WC_vio;
    kf.p_CinW_init = kf.p_CinW_vio;

    // Project true landmarks into camera (ground-truth pixel observations).
    for (int p = 0; p < n_pts; ++p) {
      const Eigen::Vector3d pc = R_WC_true.transpose() * (world_pts[p] - eye_true);
      if (pc.z() < 0.25 || pc.z() > 2.5) continue;
      const double xn = pc.x() / pc.z();
      const double yn = pc.y() / pc.z();
      const double u = snap.cam.fx * xn + snap.cam.cx;
      const double v = snap.cam.fy * yn + snap.cam.cy;
      if (u < 16.0 || u > snap.cam.width - 16.0 || v < 16.0 || v > snap.cam.height - 16.0) continue;
      kf.kp.push_back(float(u));
      kf.kp.push_back(float(v));
      kf.un.push_back(float(xn));
      kf.un.push_back(float(yn));
      kf.cov.push_back(1.2f);
      kf.cov.push_back(0.0f);
      kf.cov.push_back(1.2f);
      kf.has_3d.push_back(1);
      kf.p3d_cam.emplace_back(float(pc.x()), float(pc.y()), float(pc.z()));
      kf.desc.insert(kf.desc.end(), pt_descs[p].begin(), pt_descs[p].end());
      kf.n_kp++;
    }
    // Global descriptor = L2-normalized mean of local descriptors.
    double gn2 = 0.0;
    for (int k = 0; k < kf.n_kp; ++k) {
      for (int c = 0; c < OfflineGlobalRacoBa::kDescDim; ++c) {
        kf.global_desc[c] += kf.desc[(size_t)k * OfflineGlobalRacoBa::kDescDim + c];
      }
    }
    for (int c = 0; c < OfflineGlobalRacoBa::kDescDim; ++c) gn2 += double(kf.global_desc[c]) * kf.global_desc[c];
    if (gn2 > 1e-12) {
      const float inv = float(1.0 / std::sqrt(gn2));
      for (int c = 0; c < OfflineGlobalRacoBa::kDescDim; ++c) kf.global_desc[c] *= inv;
    }
    snap.kfs.push_back(std::move(kf));
  }
  return snap;
}

void testMnn64SpeedAndAccuracy() {
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, 0.04f);

  const int N = 256;
  std::vector<float> d0(N * 64), d1(N * 64);
  for (int i = 0; i < N; ++i) {
    double n0 = 0.0, n1 = 0.0;
    for (int c = 0; c < 64; ++c) {
      float v = dist(rng);
      d0[i * 64 + c] = v;
      n0 += double(v) * v;
      float w = (i < 200) ? (v + noise(rng)) : dist(rng);
      d1[i * 64 + c] = w;
      n1 += double(w) * w;
    }
    float inv0 = float(1.0 / std::sqrt(n0));
    float inv1 = float(1.0 / std::sqrt(n1));
    for (int c = 0; c < 64; ++c) {
      d0[i * 64 + c] *= inv0;
      d1[i * 64 + c] *= inv1;
    }
  }

  std::vector<int> pairs(N * 2);
  const auto t0 = std::chrono::steady_clock::now();
  const int nm = OfflineGlobalRacoBa::matchMnn64(
      d0.data(), N, d1.data(), N, pairs.data(), N, 0.78f, 0.90f);
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();

  int correct = 0;
  for (int k = 0; k < nm; ++k) {
    if (pairs[k * 2] == pairs[k * 2 + 1] && pairs[k * 2] < 200) ++correct;
  }
  std::printf("[Test1 MNN64] matched=%d correct=%d/200 time=%.2f ms\n", nm, correct, ms);
  assert(correct >= 195);
  assert(correct == nm);  // Zero false positives on 56 random outliers!
  assert(ms < 25.0);
}

void testCleanScanAccepted() {
  // Dense 360+50 deg orbit (26 KFs, 2.0 s spacing = 50 s), mild 1.2 deg yaw & 15 mm translation drift.
  auto snap = buildOrbitSnapshot(26, 2.0, /*yaw_deg=*/1.2, /*pos_m=*/0.015);
  const auto res = OfflineGlobalRacoBa::solve(snap, nullptr);
  std::printf("[Test2 Clean] accepted=%d reason=%s rms=%.2f->%.2f max_rot=%.2f twist=%.2f gap=%.1f\n",
              res.accepted ? 1 : 0, res.reject_reason.c_str(),
              res.init_rms_px, res.final_rms_px, res.max_rot_deg, res.max_step_twist_deg, res.max_kf_gap_s);
  assert(res.accepted);
  assert(res.reject_reason == "ok");
  assert(res.max_kf_gap_s <= 2.1);
  assert(res.max_step_twist_deg < 2.0);
  assert(res.final_rms_px < res.init_rms_px);
  assert(res.final_rms_px < 1.0);
}

void testSparseKfGapRejected() {
  // Replicate 20261212-094650: 53.6 s blind gap with motion -> must reject immediately as sparse_kf_gap.
  auto snap = buildOrbitSnapshot(26, 2.0, 1.0, 0.015, /*big_gap_after_idx=*/10, /*big_gap_sec=*/53.6, false);
  const auto res = OfflineGlobalRacoBa::solve(snap, nullptr);
  std::printf("[Test3 SparseGap] accepted=%d reason=%s max_gap=%.1fs total_ms=%.2f\n",
              res.accepted ? 1 : 0, res.reject_reason.c_str(), res.max_kf_gap_s, res.total_ms);
  assert(!res.accepted);
  assert(res.reject_reason == "sparse_kf_gap");
  assert(res.max_kf_gap_s > 50.0);
  assert(res.pairs_tried == 0);  // Rejected before wasting matching time!
}

void testStationaryPauseNotFalselyRejected() {
  // A 24 s stationary pause (< 1 cm, < 1 deg motion) must NOT trip sparse_kf_gap.
  auto snap = buildOrbitSnapshot(26, 2.0, 1.0, 0.012, /*big_gap_after_idx=*/10, /*big_gap_sec=*/24.0, true);
  const auto res = OfflineGlobalRacoBa::solve(snap, nullptr);
  std::printf("[Test4 StationaryPause] accepted=%d reason=%s max_gap=%.1fs\n",
              res.accepted ? 1 : 0, res.reject_reason.c_str(), res.max_kf_gap_s);
  assert(res.reject_reason != "sparse_kf_gap");
  assert(res.accepted);
}

void testFalseStepTwistRejected() {
  // Inject a sudden 5.5 deg rotational jump over 1.0 s (violates MEMS gyro single-step twist ceiling).
  auto snap = buildOrbitSnapshot(26, 1.0, 0.0, 0.005, -1, 0.0, false, /*inject_idx=*/12, /*twist_deg=*/5.5);
  const auto res = OfflineGlobalRacoBa::solve(snap, nullptr);
  std::printf("[Test5 StepTwist] accepted=%d reason=%s max_rot=%.2f twist=%.2f\n",
              res.accepted ? 1 : 0, res.reject_reason.c_str(), res.max_rot_deg, res.max_step_twist_deg);
  assert(!res.accepted);
  assert(res.reject_reason == "odom_twist_exceeded" || res.reject_reason == "total_rot_exceeded");
}

void testTotalGyroRotationCeilingRejected() {
  // Inject smooth 9.5 deg total yaw drift across 26 s (exceeds max_allowed_rot = 2.5 deg for 26 s, and > 6.0 deg hard cap).
  auto snap = buildOrbitSnapshot(26, 1.0, /*yaw_deg=*/9.5, /*pos_m=*/0.020);
  const auto res = OfflineGlobalRacoBa::solve(snap, nullptr);
  std::printf("[Test6 TotalRot] accepted=%d reason=%s max_rot=%.2f twist=%.2f rej_yaw=%d\n",
              res.accepted ? 1 : 0, res.reject_reason.c_str(),
              res.max_rot_deg, res.max_step_twist_deg, res.loop_pairs_rej_yaw);
  assert(!res.accepted);
  assert(res.reject_reason == "total_rot_exceeded" || res.reject_reason == "odom_twist_exceeded");
}

void testLoopPairGyroYawGateFiltersSymmetryMismatch() {
  // Build a clean scan where R_WC_init on late revisiting keyframes disagrees with raw VIO gyro
  // by 18 deg around world Z (simulating a false symmetry loop pair R_ba_est off by 18 deg yaw
  // while keeping gravity identical at 0.0 deg!). The pre-BA per-loop-pair yaw gate must reject it.
  auto snap = buildOrbitSnapshot(26, 2.0, /*yaw_deg=*/0.5, /*pos_m=*/0.005);
  const Eigen::Matrix3d badYaw = OfflineGlobalRacoBa::rotZ(18.0 * M_PI / 180.0);
  for (int i = 20; i < (int)snap.kfs.size(); ++i) {
    snap.kfs[i].R_WC_init = badYaw * snap.kfs[i].R_WC_vio;
  }
  const auto res = OfflineGlobalRacoBa::solve(snap, nullptr);
  std::printf("[Test7 PairYawGate] accepted=%d reason=%s loop_pairs=%d rej_yaw=%d\n",
              res.accepted ? 1 : 0, res.reject_reason.c_str(),
              res.loop_pairs_verified, res.loop_pairs_rej_yaw);
  assert(res.loop_pairs_rej_yaw > 0);
}

}  // namespace

int main() {
  testMnn64SpeedAndAccuracy();
  testCleanScanAccepted();
  testSparseKfGapRejected();
  testStationaryPauseNotFalselyRejected();
  testFalseStepTwistRejected();
  testTotalGyroRotationCeilingRejected();
  testLoopPairGyroYawGateFiltersSymmetryMismatch();
  std::printf("ALL OfflineGlobalRacoBa tests PASSED!\n");
  return 0;
}
