#include <jni.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <android/log.h>
#include <Eigen/Dense>
#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include "cpu_topology.h"
#include "parallel_pyrlk.h"
#include "supervins/estimator/estimator.h"
#include "supervins/estimator/parameters.h"
#include "supervins/utility/landmark_quality.h"
#include "supervins/utility/zupt_autotune.h"
#include "supervins/utility/imu_trust_autotune.h"
#include "supervins_config.h"
#include "supervins_frontend.h"
#include "raco_object_roi.h"
#include "persistent_vio_map.h"
#include "vio_loop_closure.h"

#define VTAG "SuperVinsJni"

extern "C" int sp_lightglue_init(const char *libDir, const char *modelPath);
extern "C" int sp_lightglue_ready();
extern "C" int sp_lightglue_match(const float *kp0, const float *desc0, int n0,
                                  const float *kp1, const float *desc1, int n1,
                                  int *pairs, int maxPairs);
extern "C" int sp_lightglue_try_match_scored(const float *kp0, const float *desc0, int n0,
                                             const float *kp1, const float *desc1, int n1,
                                             float scoreThresh, int *pairs, float *outScores,
                                             int maxPairs);
extern "C" int sp_lightglue_wait_match_scored(const float *kp0, const float *desc0, int n0,
                                              const float *kp1, const float *desc1, int n1,
                                              float scoreThresh, int *pairs, float *outScores,
                                              int maxPairs);
extern "C" int sp_loop_lightglue_init(const char *libDir, const char *modelPath);
extern "C" int sp_loop_lightglue_ready();
extern "C" int sp_loop_lightglue_match(const float *kp0, const float *desc0, int n0,
                                       const float *kp1, const float *desc1, int n1,
                                       int *pairs, int maxPairs);
extern "C" void sp_lightglue_set_vio_threshold(float v);
extern "C" void sp_lightglue_set_loop_threshold(float v);
extern "C" void sp_npu_vio_vis_set_busy(int busy);
extern "C" void sp_set_user_track_roi(
    float x0, float y0, float x1, float y1, float quotaFrac, int active);
extern "C" void sp_set_user_track_roi_poly(
    const float *polyX, const float *polyY, int polyN, float quotaFrac, int active);

namespace {

constexpr int CAM_W = 640;
constexpr int CAM_H = 480;
constexpr int PYR_W = 960;
constexpr int PYR_H = 720;
constexpr double PYR_SCALE = 1.5;  // PYR_W / CAM_W == PYR_H / CAM_H
constexpr int DESC_DIM = 64;

/// Fast bilinear-centered 15x15 grayscale patch extraction around a 640x480 keypoint mapped
/// onto `gray` (960x720 -> scale = 1.5, or 640x480 -> scale = 1.0). All 225 samples share one
/// fractional offset (fx, fy), so only 4 bilinear weights are computed per keypoint (< 0.2 ms/KF).
static bool extractPatch15x15(
    const cv::Mat &gray, float u640, float v640, float scale, uint8_t *out225) {
  constexpr int kR = supervins::OfflineGlobalRacoBa::kPatchRadius;
  constexpr int kS = supervins::OfflineGlobalRacoBa::kPatchSize;
  if (!out225 || gray.empty() || gray.type() != CV_8UC1 ||
      !std::isfinite(u640) || !std::isfinite(v640) || !std::isfinite(scale) || scale <= 0.1f) {
    return false;
  }
  const float u_hi = (u640 + 0.5f) * scale - 0.5f;
  const float v_hi = (v640 + 0.5f) * scale - 0.5f;
  const int ix = static_cast<int>(std::floor(u_hi));
  const int iy = static_cast<int>(std::floor(v_hi));
  if (ix < kR || ix > gray.cols - kR - 2 || iy < kR || iy > gray.rows - kR - 2) {
    return false;
  }
  const float fx = u_hi - static_cast<float>(ix);
  const float fy = v_hi - static_cast<float>(iy);
  const float w00 = (1.0f - fx) * (1.0f - fy);
  const float w10 = fx * (1.0f - fy);
  const float w01 = (1.0f - fx) * fy;
  const float w11 = fx * fy;
  uint8_t *dst = out225;
  for (int dy = -kR; dy <= kR; ++dy) {
    const uint8_t *r0 = gray.ptr<uint8_t>(iy + dy) + (ix - kR);
    const uint8_t *r1 = gray.ptr<uint8_t>(iy + dy + 1) + (ix - kR);
    for (int k = 0; k < kS; ++k) {
      const float val = w00 * r0[k] + w10 * r0[k + 1] + w01 * r1[k] + w11 * r1[k + 1];
      *dst++ = static_cast<uint8_t>(std::clamp(static_cast<int>(val + 0.5f), 0, 255));
    }
  }
  return true;
}

struct ImuSample {
  double ts = 0.0;
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();
  Eigen::Vector3d gyr = Eigen::Vector3d::Zero();
};

struct BackendJob {
  double ts = 0.0;
  double cam0_readout_sec = 0.0;
  supervins::FeaturePacket packet;
  int stereo_obs = 0;
  int st_fov = 0;
  int st_vel = 0;
  int st_fb = 0;
  int st_epi = 0;
  int st_dep = 0;
  double st_epi_gate = 3.0;
  double st_epi_med = 0.0;
  bool st_has_epi_med = false;
  double st_cam1_fx_sc = 1.0;
  double st_cam1_dcx = 0.0;
  double st_cam1_dcy = 0.0;
  double cam0_fx_sc = 1.0;
  double cam0_fy_sc = 1.0;
  double cam0_dcx = 0.0;
  double cam0_dcy = 0.0;
  bool st_omega_skip = false;
  int tracked_cnt = 0;
  int total_cnt = 0;
  double track_ms = 0.0;
  double stereo_ms = 0.0;
  std::vector<int> t_ids;
  std::vector<cv::Point2f> t_kp;
  std::vector<std::vector<float>> t_desc;
  std::vector<Eigen::Vector3f> t_cov;
  std::vector<float> raw_kp;
  std::vector<float> raw_desc;
  std::vector<float> raw_cov;
  int raw_n = 0;
  cv::Mat gray0_hi;  // Zero-copy ref to immutable 960x720 cam0 gray for BA keyframe patches
  uint32_t vio_epoch = 0;
};

struct VioState {
  std::unique_ptr<Estimator> est;
  supervins::SuperVinsFrontend frontend;
  supervins::SuperVinsConfig cfg;

  // Separate locks: imu_mtx is held only for O(1) IMU push & notify so 480 Hz IMU
  // never stalls behind Ceres optimization.
  std::mutex imu_mtx;
  std::condition_variable imu_ready;
  double last_imu_ts = -1.0;
  std::deque<ImuSample> recent_imu;

  std::mutex frame_mtx;
  double last_cam_ts = -1.0;
  unsigned skipped_imu_frames = 0;
  unsigned processed_frames = 0;

  struct PoseSnapshot {
    double pose_cam_ts = -1.0;
    double td = 0.0;
    Eigen::Matrix3d R_WI = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_IinW = Eigen::Vector3d::Zero();
    Eigen::Vector3d v_IinW = Eigen::Vector3d::Zero();
    Eigen::Vector3d bg = Eigen::Vector3d::Zero();
    Eigen::Vector3d ba = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_IC = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_IC = Eigen::Vector3d::Zero();
    bool zupt_active = false;
  };

  // Snapshot of the most recently processed frame's state (read by getPose/getState/initialized/frontend).
  std::mutex state_mtx;
  bool initialized = false;
  bool init_ready_to_move = false;
  bool zupt_active = false;
  double zupt_weight = 0.0;
  ZuptConfig zupt_cfg;
  ZuptConfig zupt_eff_cfg;
  ZuptMotionSample last_motion;
  double pose_cam_ts = -1.0;
  double current_td = 0.0;
  Eigen::Matrix3d R_WI = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_IinW = Eigen::Vector3d::Zero();
  Eigen::Vector3d v_IinW = Eigen::Vector3d::Zero();
  Eigen::Vector3d bg = Eigen::Vector3d::Zero();
  Eigen::Vector3d ba = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_IC = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_IC = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_IC1 = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_IC1 = Eigen::Vector3d::Zero();
  Eigen::Vector3d grav_cam0 = Eigen::Vector3d(0.0, 0.0, 1.0);
  int stereo_obs_snapshot = 0;
  std::vector<float> landmarks_world_xyz;
  bool stereo_active = false;
  std::deque<PoseSnapshot> state_history;
  std::map<int, Eigen::Vector3d> predicted_pts_snapshot;
  std::atomic<uint32_t> reboot_epoch_{0};
  std::atomic<bool> pending_frontend_reset{false};

  // Calibrated disk IMU bias prior loaded at startup (restored after headless tune runs).
  bool has_disk_prior = false;
  Eigen::Vector3d disk_prior_ba = Eigen::Vector3d::Zero();
  Eigen::Vector3d disk_prior_bg = Eigen::Vector3d::Zero();

  // Cached IMU & laser trust settings for idempotent no-op guard (avoids boot log/write churn).
  bool trust_applied = false;
  double last_acc_scale = -1.0;
  double last_gyr_scale = -1.0;
  bool last_laser_en = false;
  double last_laser_min_mm = -1.0;
  double last_laser_rel = -1.0;
  double last_laser_host = -1.0;
  double last_laser_delta = -1.0;

  // Precomputed stereo rectification maps & metadata for true paired-image PyrLK stereo matching.
  bool stereo_rect_ready = false;
  cv::Mat rect_map0_xy;
  cv::Mat rect_map0_interp;
  cv::Mat rect_map1_xy;
  cv::Mat rect_map1_interp;
  cv::Mat rect_overlap_mask;
  Eigen::Matrix3d R_r0_c0 = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d R_r1_c1 = Eigen::Matrix3d::Identity();
  double rect_fx = 0.0;
  double rect_fy = 0.0;
  double rect_cx = 0.0;
  double rect_cy = 0.0;
  double rect_p1_tx = 0.0;
  double rect_p1_ty = 0.0;
  double cam1_fx0 = 0.0;
  double cam1_fy0 = 0.0;
  double cam1_cx0 = 0.0;
  double cam1_cy0 = 0.0;
  bool rect_horizontal = true;
  double inter_cam_dt_sec = 0.0;
  std::unordered_map<int, Eigen::Vector2d> prev_cam1_un;
  double prev_cam1_ts = -1.0;
  int last_stereo_obs = 0;

  // Dedicated cam0 optical-flow pyramid + stereo rectification/pyramid worker
  // (runs on BIG_POOL during RaCo-C's ~18 ms HTP wait so pyramids finish well before LighterGlue).
  std::thread stereo_thread;
  std::mutex stereo_mtx;
  std::condition_variable stereo_cv;
  bool stereo_req_pending = false;
  bool stereo_req_done = false;
  bool cam0_pyr_done = false;
  double stereo_pre_ts = -1.0;
  bool stereo_pre_has_cam1 = false;
  std::atomic<bool> stereo_cancel{false};
  std::atomic<int> stereo_lk_levels{2};
  int stereo_pyr_levels = 2;
  std::atomic<float> stereo_epi_px{3.0f};

  // Instrumental ChArUco ZUPT / IMU-Trust Auto-Tuner capture buffer & headless replay state.
  struct RecordedFeatureFrame {
    double ts = 0.0;
    std::map<int, std::vector<std::pair<int, Eigen::Matrix<double, 10, 1>>>> packet;
    double cam0_readout_sec = 0.0;
  };
  std::mutex tune_mtx;
  std::atomic<bool> tune_recording{false};
  std::atomic<bool> tune_solving{false};
  std::atomic<bool> tune_cancel{false};
  std::atomic<int> tune_trials_done{0};
  std::atomic<int> tune_trials_total{0};
  std::vector<ImuSample> tune_imu;
  std::vector<RecordedFeatureFrame> tune_frames;
  Eigen::Vector3d tune_prior_ba = Eigen::Vector3d::Zero();
  Eigen::Vector3d tune_prior_bg = Eigen::Vector3d::Zero();
  bool tune_has_prior = false;
  cv::Mat stereo_in0;
  cv::Mat stereo_in1;
  std::vector<cv::Mat> cam0_pyr;
  std::vector<cv::Mat> stereo_pyr0;
  std::vector<cv::Mat> stereo_pyr1;

  // Dedicated Ceres optimization + marginalization + loop-keyframe worker thread (decouples
  // frontend NPU/optical-flow from backend nonlinear optimization with 1-slot pipelined handoff).
  std::thread backend_thread;
  std::mutex backend_mtx;
  std::mutex est_backend_mtx;
  std::condition_variable backend_cv;
  std::condition_variable backend_space_cv;
  std::deque<BackendJob> backend_queue;

  // User-placed 3D Scan Box in displayed VIO world space (projected as a tight 2D convex hull
  // for RaCo/XFeat detection AND evaluated directly in 3D for Stereo, Frontend tracks,
  // PersistentVioMap, and OBJ-RaCo loop closure).
  struct ObjectScanBox3D {
    double wx = 0.0, wy = 0.0, wz = 0.0;
    double hx = 0.0, hy = 0.0, hz = 0.0;
    double yaw = 0.0;
    float quota = 0.70f;
    bool gate_enabled = true;
    bool active = false;
  };
  std::mutex obj_box_mtx;
  ObjectScanBox3D obj_box;
  std::atomic<int> last_obj_track_count{0};
  std::atomic<int> last_total_track_count{0};
  std::atomic<int> last_demoted_3d_count{0};

  // Smoothed per-stage timing telemetry (backend thread only).
  double avg_track_ms = 0.0;
  double avg_stereo_ms = 0.0;
  double avg_opt_ms = 0.0;
  double avg_ceres_ms = 0.0;
  double avg_marg_ms = 0.0;

  // 60-frame window accumulator for Ceres Solver::Summary + setup/teardown breakdown.
  struct CeresDiagWin {
    int n = 0;
    double opt_ms = 0.0, imu_ms = 0.0, pre_opt_ms = 0.0, build_ms = 0.0;
    double ceres_ms = 0.0, pre_ms = 0.0, res_ms = 0.0, jac_ms = 0.0, lin_ms = 0.0, tr_other_ms = 0.0, post_ms = 0.0;
    double marg_ms = 0.0, dtor_ms = 0.0, post_opt_ms = 0.0;
    double feat_cnt = 0.0, mono_cnt = 0.0, st2_cnt = 0.0, st1_cnt = 0.0;
    double rblk = 0.0, res_dim = 0.0, peff = 0.0;
    double ok_steps = 0.0, fail_steps = 0.0, lin_solves = 0.0, jac_evals = 0.0, res_evals = 0.0;
    int no_conv_cnt = 0, marg_old_cnt = 0;
  } ceres_win;

  // Universal LightGlue Virtual-Anchor Loop Closure (5 cm keyframes + 4-DoF pose graph).
  std::unique_ptr<supervins::VioLoopCloser> loop_closer;

  // Persistent full-scan live VIO landmark map (remembers up to 12,000 multi-view 3D anchors
  // across the entire scan so FastSchurLM re-locks live onto revisited object points).
  std::unique_ptr<supervins::PersistentVioMap> persistent_map;
  std::atomic<bool> pending_persistent_map_reset{false};
  std::atomic<int> local_map_size{0};
  std::atomic<int> local_map_frozen{0};
  std::atomic<int> local_map_hits{0};
  std::atomic<int> local_map_active_inliers{0};
  std::atomic<bool> local_map_ba_locked{false};

  std::atomic<bool> shutting_down{false};
};

inline supervins::CameraModel makeCam0Model(
    const supervins::SuperVinsConfig &cfg,
    double fx_sc = 1.0, double fy_sc = 1.0, double dcx = 0.0, double dcy = 0.0) {
  supervins::CameraModel cam;
  cam.fx = cfg.fx;
  cam.fy = cfg.fy;
  cam.cx = cfg.cx;
  cam.cy = cfg.cy;
  cam.k1 = cfg.k1;
  cam.k2 = cfg.k2;
  cam.p1 = cfg.p1;
  cam.p2 = cfg.p2;
  cam.width = cfg.width > 0 ? cfg.width : CAM_W;
  cam.height = cfg.height > 0 ? cfg.height : CAM_H;
  return cam.withFocusCorrection(fx_sc, fy_sc, dcx, dcy);
}

inline bool computeDisplayAlign(
    const VioState *st, Eigen::Matrix3d &R_align, Eigen::Vector3d &t_align) {
  R_align = Eigen::Matrix3d::Identity();
  t_align = Eigen::Vector3d::Zero();
  if (!st) return false;
  if (st->loop_closer && st->loop_closer->isEnabled()) {
    const supervins::Drift4DoF drift = st->loop_closer->peekSmoothDrift();
    if (drift.yaw != 0.0 || drift.t.squaredNorm() > 0.0) {
      R_align = drift.R();
      t_align = drift.t;
      return true;
    }
  }
  return false;
}

inline supervins::ObjectBox3D toObjectBox3D(const VioState::ObjectScanBox3D &b) {
  supervins::ObjectBox3D out{};
  if (b.active && b.gate_enabled &&
      b.hx > 1e-4 && b.hy > 1e-4 && b.hz > 1e-4 &&
      std::isfinite(b.wx) && std::isfinite(b.wy) && std::isfinite(b.wz) &&
      std::isfinite(b.yaw)) {
    out.wx = b.wx; out.wy = b.wy; out.wz = b.wz;
    out.hx = b.hx; out.hy = b.hy; out.hz = b.hz;
    out.yaw = b.yaw;
    out.cosYaw = std::cos(b.yaw);
    out.sinYaw = std::sin(b.yaw);
    out.active = true;
  }
  return out;
}

/// Projects the 3D oriented Scan Box into canonical 640x480 cam0 pixels as an exact
/// near-plane-clipped, border-clipped 2D CCW convex hull polygon (much tighter than an AABB).
inline void projectObjectScanBoxToRoi640(
    const supervins::ObjectBox3D &box,
    const Eigen::Matrix3d &R_WC_disp,
    const Eigen::Vector3d &p_CinW_disp,
    const supervins::CameraModel &cam,
    float quotaFrac) {
  if (!box.active || !R_WC_disp.allFinite() || !p_CinW_disp.allFinite()) {
    supervins::setObjectRoi640(0.0f, 0.0f, 0.0f, 0.0f, false);
    sp_set_user_track_roi_poly(nullptr, nullptr, 0, quotaFrac, 0);
    return;
  }
  // If camera lens is physically inside the 3D box, disable the 2D silhouette gate cleanly.
  if (box.containsWorld3D(p_CinW_disp.x(), p_CinW_disp.y(), p_CinW_disp.z(), 0.01)) {
    supervins::setObjectRoi640(0.0f, 0.0f, 0.0f, 0.0f, false);
    sp_set_user_track_roi_poly(nullptr, nullptr, 0, quotaFrac, 0);
    return;
  }

  const Eigen::Matrix3d R_CW_disp = R_WC_disp.transpose();
  Eigen::Vector3d pc[8];
  int ci = 0;
  for (int sz = -1; sz <= 1; sz += 2) {
    for (int syi = -1; syi <= 1; syi += 2) {
      for (int sx = -1; sx <= 1; sx += 2) {
        const double lx = sx * box.hx;
        const double ly = syi * box.hy;
        const double lz = sz * box.hz;
        const Eigen::Vector3d pw(
            box.wx + box.cosYaw * lx - box.sinYaw * ly,
            box.wy + box.sinYaw * lx + box.cosYaw * ly,
            box.wz + lz);
        pc[ci++] = R_CW_disp * (pw - p_CinW_disp);
      }
    }
  }

  // 12 edges of the 8-corner cube (bit 0 = X, bit 1 = Y, bit 2 = Z).
  static constexpr int kEdges[12][2] = {
      {0, 1}, {2, 3}, {4, 5}, {6, 7},
      {0, 2}, {1, 3}, {4, 6}, {5, 7},
      {0, 4}, {1, 5}, {2, 6}, {3, 7},
  };
  constexpr double kNearZ = 0.06;
  float projX[64];
  float projY[64];
  int projN = 0;
  const float maxCoordX = 4.0f * (float)cam.width;
  const float maxCoordY = 4.0f * (float)cam.height;

  auto emitCamPt = [&](const Eigen::Vector3d &p) {
    if (projN >= 64 || !p.allFinite() || p.z() < kNearZ * 0.99) return;
    cv::Point2f uv;
    if (!cam.project(p, uv)) {
      // Close-range wide-angle front corner or near-plane intercept (r^2 > 4.0): clamp normalized
      // ray radius to Brown-Conrady's monotonic domain (r = 1.95) preserving exact radial direction
      // so Sutherland-Hodgman clips the true front silhouette instead of dropping it to the back face.
      const double nx = p.x() / p.z();
      const double ny = p.y() / p.z();
      const double r = std::hypot(nx, ny);
      if (!std::isfinite(r) || r <= 1e-6) return;
      const double sc = 1.95 / r;
      if (!cam.project(Eigen::Vector3d(nx * sc, ny * sc, 1.0), uv)) return;
    }
    if (!std::isfinite(uv.x) || !std::isfinite(uv.y)) return;
    if (std::fabs(uv.x) > maxCoordX || std::fabs(uv.y) > maxCoordY) return;
    projX[projN] = uv.x;
    projY[projN] = uv.y;
    ++projN;
  };

  for (int i = 0; i < 8; ++i) {
    if (pc[i].z() >= kNearZ) emitCamPt(pc[i]);
  }
  for (int e = 0; e < 12; ++e) {
    const Eigen::Vector3d &a = pc[kEdges[e][0]];
    const Eigen::Vector3d &b = pc[kEdges[e][1]];
    const bool aIn = (a.z() >= kNearZ);
    const bool bIn = (b.z() >= kNearZ);
    if (!aIn && !bIn) continue;
    Eigen::Vector3d p0 = a;
    Eigen::Vector3d p1 = b;
    bool clipped = false;
    if (aIn != bIn) {
      const double denom = b.z() - a.z();
      if (std::fabs(denom) <= 1e-9) continue;
      const double t = std::clamp((kNearZ - a.z()) / denom, 0.0, 1.0);
      const Eigen::Vector3d inter = a + t * (b - a);
      emitCamPt(inter);
      if (!aIn) p0 = inter;
      else p1 = inter;
      clipped = true;
    }
    // Sample edge midpoints so barrel-distorted bowed edges & wide-angle near-clipped edges
    // retain their full silhouette when Sutherland-Hodgman clips to [0, 639] x [0, 479].
    const double r0sq = (p0.x() * p0.x() + p0.y() * p0.y()) / (p0.z() * p0.z());
    const double r1sq = (p1.x() * p1.x() + p1.y() * p1.y()) / (p1.z() * p1.z());
    if (clipped || r0sq > 1.5 || r1sq > 1.5) {
      emitCamPt(p0 + 0.25 * (p1 - p0));
      emitCamPt(p0 + 0.50 * (p1 - p0));
      emitCamPt(p0 + 0.75 * (p1 - p0));
    } else {
      emitCamPt(p0 + 0.50 * (p1 - p0));
    }
  }

  float hullX[supervins::ObjectRoi2D::kMaxPolyVerts];
  float hullY[supervins::ObjectRoi2D::kMaxPolyVerts];
  constexpr float kTightPadPx = 4.0f;
  const int hullN = supervins::buildConvexHullCCW(
      projX, projY, projN, kTightPadPx, (float)cam.width, (float)cam.height, hullX, hullY);
  if (hullN >= 3) {
    const float q = std::isfinite(quotaFrac) ? std::clamp(quotaFrac, 0.30f, 0.95f) : 0.70f;
    supervins::setObjectRoiPoly640(hullX, hullY, hullN, q, /*userExplicit=*/true, /*is3DBox=*/true, true);
    sp_set_user_track_roi_poly(hullX, hullY, hullN, q, 1);
  } else {
    supervins::setObjectRoi640(0.0f, 0.0f, 0.0f, 0.0f, false);
    sp_set_user_track_roi_poly(nullptr, nullptr, 0, quotaFrac, 0);
  }
}

inline Eigen::Matrix3d expSO3(const Eigen::Vector3d &w) {
  const double theta = w.norm();
  if (theta < 1e-8) {
    Eigen::Matrix3d K;
    K << 0.0, -w.z(), w.y(),
         w.z(), 0.0, -w.x(),
        -w.y(), w.x(), 0.0;
    return Eigen::Matrix3d::Identity() + K;
  }
  const Eigen::Vector3d u = w / theta;
  Eigen::Matrix3d K;
  K << 0.0, -u.z(), u.y(),
       u.z(), 0.0, -u.x(),
      -u.y(), u.x(), 0.0;
  return Eigen::Matrix3d::Identity() + std::sin(theta) * K + (1.0 - std::cos(theta)) * (K * K);
}

// Apply SuperVinsConfig to VINS-Fusion global parameter state (under global_init_mtx).
std::mutex g_param_mtx;

void applySuperVinsParametersLocked(const supervins::SuperVinsConfig &cfg) {
  clearParameters();
  USE_IMU = 1;
  const bool use_stereo = cfg.stereo_enabled && cfg.has_cam1_extrinsic && cfg.has_cam1_intrinsics;
  NUM_OF_CAM = use_stereo ? 2 : 1;
  STEREO = use_stereo ? 1 : 0;
  // Keep Estimator's internal blocking while(1) processThread disabled; VioState::backend_thread
  // drives Estimator::inputFeature() cleanly with zero-deadlock shutdown and 1-deep pipelining.
  MULTIPLE_THREAD = 0;
  ROW = cfg.height;
  COL = cfg.width;
  ROLLING_SHUTTER = 1;
  MAX_CNT = cfg.max_cnt;
  MIN_DIST = cfg.min_dist;
  F_THRESHOLD = 1.0;
  ransacReprojThreshold = cfg.ransac_reproj_px;
  MATCHER_THRESHOLD = cfg.matcher_threshold;
  ACC_N.store(cfg.acc_n, std::memory_order_relaxed);
  ACC_W.store(cfg.acc_w, std::memory_order_relaxed);
  GYR_N.store(cfg.gyr_n, std::memory_order_relaxed);
  GYR_W.store(cfg.gyr_w, std::memory_order_relaxed);
  G = Eigen::Vector3d(0.0, 0.0, cfg.g_norm);
  FOCAL_LENGTH = std::clamp(0.5 * (cfg.fx + cfg.fy), 120.0, 2000.0);
  SOLVER_TIME = cfg.max_solver_time;
  NUM_ITERATIONS = cfg.max_num_iterations;
  MIN_PARALLAX = cfg.keyframe_parallax / FOCAL_LENGTH;
  ESTIMATE_EXTRINSIC = cfg.estimate_extrinsic;
  ESTIMATE_TD = cfg.estimate_td;
  TD = cfg.td;
  RIC.push_back(cfg.R_IC);
  TIC.push_back(cfg.t_IC);
  if (use_stereo) {
    RIC.push_back(cfg.R_IC1);
    TIC.push_back(cfg.t_IC1);
  }
}

constexpr int STEREO_LK_WIN = 21;  // 960x720 window (~14 px angular equivalent at 640x480)
constexpr int STEREO_LK_DEFAULT_LEVELS = 2;  // default maxLevel=2 (3 pyramid levels 0..2); configurable 1..4 live in Settings

void stereoWorkerLoop(VioState *st) {
  // Runs on BIG cluster (cpu3..6 on Fold5) during RaCo-C's HTP wait: 3-4x faster than LITTLE
  // cores while keeping vio-vis completely isolated on dedicated PRIME cpu7.
  supervins::pinCurrentThreadToCluster(supervins::CpuCluster::BIG_VIO, "vio-stereo", -4);
  for (;;) {
    cv::Mat g0, g1;
    {
      std::unique_lock<std::mutex> lk(st->stereo_mtx);
      st->stereo_cv.wait(lk, [&] {
        return st->stereo_req_pending || st->shutting_down.load(std::memory_order_relaxed);
      });
      if (!st->stereo_req_pending) {
        if (st->shutting_down.load(std::memory_order_relaxed)) break;
        continue;
      }
      g0 = st->stereo_in0;
      g1 = st->stereo_in1;
    }

    // Stage 1: build cam0 level-0 optical-flow pyramid ONLY when frontend is in seed-only LightGlue
    // mode (KLT mode builds its own level-3 pyramid directly, avoiding wasted work).
    std::vector<cv::Mat> c0pyr;
    if (!g0.empty() && supervins::wantsCam0SeedPyr() &&
        !st->stereo_cancel.load(std::memory_order_acquire)) {
      const int c0Win = (g0.cols > CAM_W) ? 15 : 11;
      cv::buildOpticalFlowPyramid(g0, c0pyr, cv::Size(c0Win, c0Win), 0, true);
    }
    {
      std::lock_guard<std::mutex> lk(st->stereo_mtx);
      st->cam0_pyr = std::move(c0pyr);
      st->cam0_pyr_done = true;
    }
    st->stereo_cv.notify_all();

    // Stage 2 (stereo only): rectify 960x720 cam0/cam1 + photometric gain LUT + level-2 pyramids.
    // Honor stereo_cancel before remap and before pyramid build so fast-rotation / dropped frames
    // exit immediately instead of stalling vio-vis.
    std::vector<cv::Mat> pyr0, pyr1;
    int built_lk_levels = STEREO_LK_DEFAULT_LEVELS;
    if (!g0.empty() && !g1.empty() && st->stereo_rect_ready &&
        !st->stereo_cancel.load(std::memory_order_acquire)) {
      cv::Mat g0_rect_in = g0;
      cv::Mat g1_rect_in = g1;
      if (g0_rect_in.cols != PYR_W || g0_rect_in.rows != PYR_H) {
        cv::resize(g0_rect_in, g0_rect_in, cv::Size(PYR_W, PYR_H), 0.0, 0.0, cv::INTER_LINEAR);
      }
      if (g1_rect_in.cols != PYR_W || g1_rect_in.rows != PYR_H) {
        cv::resize(g1_rect_in, g1_rect_in, cv::Size(PYR_W, PYR_H), 0.0, 0.0, cv::INTER_LINEAR);
      }
      cv::Mat rect0, rect1;
      if (!st->stereo_cancel.load(std::memory_order_acquire)) {
        cv::remap(g0_rect_in, rect0, st->rect_map0_xy, st->rect_map0_interp, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
        cv::remap(g1_rect_in, rect1, st->rect_map1_xy, st->rect_map1_interp, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
      }

      // Photometric linear gain+offset matching over the valid stereo overlap so independent
      // Wide/UW exposures & aperture differences (e.g. f/1.8 vs f/2.2) do not break PyrLK's
      // brightness-constancy assumption. Runs in ~0.2 ms via 3x3 subsampled stats + 256-B LUT.
      if (!rect0.empty() && !rect1.empty() &&
          !st->stereo_cancel.load(std::memory_order_acquire) &&
          !st->rect_overlap_mask.empty() &&
          st->rect_overlap_mask.rows == rect0.rows && st->rect_overlap_mask.cols == rect0.cols) {
        double sum0 = 0.0, sum1 = 0.0, sq0 = 0.0, sq1 = 0.0;
        int cnt = 0;
        const int rH = rect0.rows;
        const int rW = rect0.cols;
        for (int y = 0; y < rH; y += 3) {
          const uint8_t *p0 = rect0.ptr<uint8_t>(y);
          const uint8_t *p1 = rect1.ptr<uint8_t>(y);
          const uint8_t *pm = st->rect_overlap_mask.ptr<uint8_t>(y);
          for (int x = 0; x < rW; x += 3) {
            if (!pm[x]) continue;
            const uint8_t v0 = p0[x];
            const uint8_t v1 = p1[x];
            if (v0 < 8 || v0 > 247 || v1 < 8 || v1 > 247) continue;
            sum0 += (double)v0;
            sum1 += (double)v1;
            sq0 += (double)v0 * (double)v0;
            sq1 += (double)v1 * (double)v1;
            cnt++;
          }
        }
        if (cnt >= 256) {
          const double m0 = sum0 / cnt;
          const double m1 = sum1 / cnt;
          const double s0 = std::sqrt(std::max(25.0, sq0 / cnt - m0 * m0));
          const double s1 = std::sqrt(std::max(25.0, sq1 / cnt - m1 * m1));
          const double gain = std::clamp(s0 / s1, 0.2, 5.0);
          uint8_t lut[256];
          lut[0] = 0;
          for (int i = 1; i < 256; ++i) {
            const int mapped = (int)std::lround(((double)i - m1) * gain + m0);
            lut[i] = (uint8_t)std::clamp(mapped, 1, 255);
          }
          uint8_t *d1 = rect1.data;
          const size_t nbytes = (size_t)rW * (size_t)rH;
          for (size_t i = 0; i < nbytes; ++i) {
            d1[i] = lut[d1[i]];
          }
        }
      }

      const int lk_levels = std::clamp(st->stereo_lk_levels.load(std::memory_order_relaxed), 1, 4);
      if (!rect0.empty() && !rect1.empty() && !st->stereo_cancel.load(std::memory_order_acquire)) {
        cv::buildOpticalFlowPyramid(rect0, pyr0, cv::Size(STEREO_LK_WIN, STEREO_LK_WIN), lk_levels, true);
        if (!st->stereo_cancel.load(std::memory_order_acquire)) {
          cv::buildOpticalFlowPyramid(rect1, pyr1, cv::Size(STEREO_LK_WIN, STEREO_LK_WIN), lk_levels, true);
        } else {
          pyr0.clear();
        }
      }
      built_lk_levels = lk_levels;
    }

    {
      std::lock_guard<std::mutex> lk(st->stereo_mtx);
      st->stereo_pyr0 = std::move(pyr0);
      st->stereo_pyr1 = std::move(pyr1);
      st->stereo_pyr_levels = built_lk_levels;
      st->stereo_in0.release();
      st->stereo_in1.release();
      st->stereo_req_pending = false;
      st->stereo_req_done = true;
    }
    st->stereo_cv.notify_all();
  }
}

void backendWorkerLoop(VioState *st) {
  // Run single-threaded FastSchurLmSolver + FastMarginalizer + PersistentVioMap on the
  // dedicated BIG_VIO cluster (e.g. Fold5 cpu5..6) completely isolated from es-proc/es-laser
  // on BIG_LASER (cpu3..4), keeping PRIME cpu7 for vio-vis and LITTLE cpu0..2 for IMU/drains/loop.
  const int big_cores = supervins::pinCurrentThreadToCluster(
      supervins::CpuCluster::BIG_VIO, "vio-backend", -4);
  (void)big_cores;
  if (st->est) {
    st->est->setCeresNumThreads(1);
  }
  uint64_t last_reset_count = st->est ? st->est->resetCount() : 0;
  for (;;) {
    BackendJob job;
    {
      std::unique_lock<std::mutex> lk(st->backend_mtx);
      st->backend_cv.wait(lk, [&] {
        return !st->backend_queue.empty() || st->shutting_down.load(std::memory_order_relaxed);
      });
      if (st->shutting_down.load(std::memory_order_relaxed)) break;
      job = std::move(st->backend_queue.front());
      st->backend_queue.pop_front();
    }
    st->backend_space_cv.notify_one();

    // Drop any pre-reboot frame that was in flight before a reboot/reset incremented reboot_epoch_.
    if (job.vio_epoch < st->reboot_epoch_.load(std::memory_order_acquire)) {
      continue;
    }

    try {
      // Serialize live Estimator access against ZUPT Auto-Tune start/reset handoff; while the
      // headless replay solver is running, drop queued live feature jobs cleanly.
      std::unique_lock<std::mutex> ebk(st->est_backend_mtx);
      if (st->tune_solving.load(std::memory_order_acquire)) {
        continue;
      }
      // Keep last_reset_count synchronized if SolveGuard reset st->est while we were idle.
      const uint64_t rc_before = st->est->resetCount();
      if (rc_before != last_reset_count) {
        last_reset_count = rc_before;
      }
      if (st->pending_persistent_map_reset.exchange(false, std::memory_order_acq_rel)) {
        if (st->persistent_map) st->persistent_map->reset();
        st->est->clearLocalMapObservations();
        st->local_map_size.store(0, std::memory_order_relaxed);
        st->local_map_frozen.store(0, std::memory_order_relaxed);
        st->local_map_hits.store(0, std::memory_order_relaxed);
        st->local_map_active_inliers.store(0, std::memory_order_relaxed);
        st->local_map_ba_locked.store(false, std::memory_order_relaxed);
      }

      // Ensure 480 Hz IMU covers job.ts + current est->td (td may drift +1..2 ms between frames).
      const double need_imu_ts = job.ts + st->est->td;
      {
        std::unique_lock<std::mutex> ilk(st->imu_mtx);
        if (st->last_imu_ts < need_imu_ts) {
          st->imu_ready.wait_for(ilk, std::chrono::milliseconds(15), [&] {
            return st->shutting_down.load(std::memory_order_relaxed) || st->last_imu_ts >= need_imu_ts;
          });
        }
      }
      if (st->shutting_down.load(std::memory_order_relaxed)) break;

      if (st->tune_recording.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> tlk(st->tune_mtx);
        if (st->tune_recording.load(std::memory_order_relaxed) && st->tune_frames.size() < 2400) {
          st->tune_frames.push_back(VioState::RecordedFeatureFrame{job.ts, job.packet, job.cam0_readout_sec});
        }
      }

      // Per-frame focus-compensated cam0 intrinsics (identity when cam0 is fixed-focus UW).
      const supervins::CameraModel cam0_frame =
          makeCam0Model(st->cfg, job.cam0_fx_sc, job.cam0_fy_sc, job.cam0_dcx, job.cam0_dcy);

      // Persistent full-scan live landmark re-observation: match remembered W_vio 3D anchors
      // that slid out of the 10-KF window earlier in the scan BEFORE solving this frame so
      // FastSchurLM pulls the live window directly onto original zero-drift object landmarks.
      int lm_active_inl = 0;
      std::vector<std::pair<int, Eigen::Vector3d>> lm_inlier_raw_pw;
      if (st->persistent_map &&
          st->est->solver_flag.load(std::memory_order_relaxed) == Estimator::NON_LINEAR &&
          job.raw_n >= supervins::PersistentVioMap::kMinInliersRoi &&
          job.raw_kp.size() >= static_cast<size_t>(job.raw_n) * 2 &&
          job.raw_desc.size() >= static_cast<size_t>(job.raw_n) * DESC_DIM) {
        const int pidx = std::max(0, std::min(WINDOW_SIZE, st->est->frame_count));
        Eigen::Matrix3d R_WI_pred = st->est->Rs[pidx];
        Eigen::Vector3d p_IinW_pred = st->est->Ps[pidx];
        {
          std::lock_guard<std::mutex> plk(st->est->mPropagate);
          if (std::isfinite(st->est->latest_time) &&
              std::fabs(st->est->latest_time - (job.ts + st->est->td)) < 0.12 &&
              st->est->latest_P.allFinite() && st->est->latest_Q.coeffs().allFinite()) {
            R_WI_pred = st->est->latest_Q.toRotationMatrix();
            p_IinW_pred = st->est->latest_P;
          }
        }
        const Eigen::Matrix3d R_IC_pred = st->est->ric[0];
        const Eigen::Vector3d t_IC_pred = st->est->tic[0];
        if (R_WI_pred.allFinite() && p_IinW_pred.allFinite() &&
            R_IC_pred.allFinite() && t_IC_pred.allFinite()) {
          const Eigen::Matrix3d R_WC_pred = R_WI_pred * R_IC_pred;
          const Eigen::Vector3d p_CinW_pred = p_IinW_pred + R_WI_pred * t_IC_pred;

          std::unordered_set<int> active_fids_pre;
          active_fids_pre.reserve(st->est->f_manager.feature.size() + 16);
          for (const auto &f : st->est->f_manager.feature) {
            active_fids_pre.insert(f.feature_id);
          }

          SplatObsFrame lm_obs;
          const float *raw_cov_ptr = (job.raw_cov.size() == static_cast<size_t>(job.raw_n) * 3)
                                         ? job.raw_cov.data()
                                         : nullptr;
          // Non-blocking QNN-HTP LighterGlue only (~6.7 ms): NEVER fall back to 460 ms CPU
          // LoopMatcher on vio-opt. Returns -1 when HTP is briefly busy so PersistentVioMap retries next frame.
          supervins::PersistentVioMap::LgMatchFn lg_fallback = nullptr;
          if (sp_lightglue_ready()) {
            lg_fallback = [](const float *kp0, const float *desc0, int n0,
                             const float *kp1, const float *desc1, int n1,
                             int *out_pairs, int max_pairs) -> int {
              return sp_lightglue_try_match_scored(
                  kp0, desc0, n0, kp1, desc1, n1, 0.12f, out_pairs, nullptr, max_pairs);
            };
          }
          const auto mst = st->persistent_map->matchFrame(
              job.ts, R_WC_pred, p_CinW_pred, cam0_frame, active_fids_pre,
              job.raw_kp.data(), job.raw_desc.data(), raw_cov_ptr, job.raw_n, lm_obs,
              &lm_inlier_raw_pw, lg_fallback);
          if (mst.accepted) {
            st->est->inputLocalMapObservations(std::move(lm_obs));
            lm_active_inl = mst.pnp_inliers;
          }
        }
      }
      st->local_map_active_inliers.store(lm_active_inl, std::memory_order_relaxed);

      const auto t_opt0 = std::chrono::steady_clock::now();
      const double prev_before = st->est->prevTime;
      st->est->inputFeature(job.ts, job.packet, job.cam0_readout_sec);
      const double opt_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_opt0).count();
      const uint64_t rc_after = st->est->resetCount();
      const bool est_reset = (rc_after != last_reset_count);
      last_reset_count = rc_after;
      const bool processed = (st->est->prevTime != prev_before);
      if (!processed && !est_reset) {
        std::lock_guard<std::mutex> blk(st->est->mBuf);
        while (!st->est->featureBuf.empty()) st->est->featureBuf.pop();
        continue;
      }

      st->processed_frames++;
      const double alpha = (st->processed_frames <= 1) ? 1.0 : 0.15;
      st->avg_track_ms += alpha * (job.track_ms - st->avg_track_ms);
      st->avg_stereo_ms += alpha * (job.stereo_ms - st->avg_stereo_ms);
      st->avg_opt_ms += alpha * (opt_ms - st->avg_opt_ms);
      st->avg_ceres_ms += alpha * (st->est->last_ceres_ms_ - st->avg_ceres_ms);
      st->avg_marg_ms += alpha * (st->est->last_marg_ms_ - st->avg_marg_ms);
      {
        const auto &cd = st->est->last_ceres_diag_;
        auto &w = st->ceres_win;
        w.n++;
        w.opt_ms += opt_ms;
        w.imu_ms += cd.imu_ms;
        w.pre_opt_ms += cd.pre_opt_ms;
        w.build_ms += cd.build_ms;
        w.ceres_ms += cd.ceres_ms;
        w.pre_ms += cd.pre_ms;
        w.res_ms += cd.res_ms;
        w.jac_ms += cd.jac_ms;
        w.lin_ms += cd.lin_ms;
        w.tr_other_ms += cd.tr_other_ms;
        w.post_ms += cd.post_ms;
        w.marg_ms += cd.marg_ms;
        w.dtor_ms += cd.dtor_ms;
        w.post_opt_ms += cd.post_opt_ms;
        w.feat_cnt += cd.feat_cnt;
        w.mono_cnt += cd.mono_cnt;
        w.st2_cnt += cd.st2_cnt;
        w.st1_cnt += cd.st1_cnt;
        w.rblk += cd.rblk;
        w.res_dim += cd.res_dim;
        w.peff += cd.peff;
        w.ok_steps += cd.ok_steps;
        w.fail_steps += cd.fail_steps;
        w.lin_solves += cd.lin_solves;
        w.jac_evals += cd.jac_evals;
        w.res_evals += cd.res_evals;
        if (cd.term_type == static_cast<int>(ceres::NO_CONVERGENCE)) w.no_conv_cnt++;
        if (cd.is_margin_old) w.marg_old_cnt++;
      }

      const bool is_init = (st->est->solver_flag.load(std::memory_order_relaxed) == Estimator::NON_LINEAR);
      const int idx = std::max(0, std::min(WINDOW_SIZE, st->est->frame_count));
      const Eigen::Matrix3d R_WI_cur = st->est->Rs[idx];
      const Eigen::Vector3d p_IinW_cur = st->est->Ps[idx];
      const Eigen::Matrix3d R_IC_cur = st->est->ric[0];
      const Eigen::Vector3d t_IC_cur = st->est->tic[0];
      const Eigen::Matrix3d R_WC_cur = R_WI_cur * R_IC_cur;

      // Unit world-up (+Z) vector expressed in cam0 frame: R_WC^T * e_z.
      Eigen::Vector3d grav_cam0_cur(0.0, 0.0, 1.0);
      if (is_init && R_WC_cur.allFinite()) {
        const Eigen::Vector3d g_c0 = R_WC_cur.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
        const double gn = g_c0.norm();
        if (g_c0.allFinite() && gn > 1e-6) {
          grav_cam0_cur = g_c0 / gn;
        }
      }

      // Snapshot up to 256 tightly triangulated multi-view 3D landmarks into drift-corrected world
      // metres (via peekSmoothDrift so the live loop-closure EMA is never mutated by diagnostics).
      // Rejects 1-frame/2-frame 15 mm stereo-only depths, low-parallax hovering features, and high
      // multi-frame reprojection outliers so VioSurfaceLaserCalibrator fits an unbiased surface.
      std::vector<float> landmarks_world_tmp;
      const double cam0_focal_px =
          (cam0_frame.fx > 50.0 && cam0_frame.fy > 50.0) ? 0.5 * (cam0_frame.fx + cam0_frame.fy) : 450.0;
      std::vector<Eigen::Vector3d> obs_rays_scratch;
      obs_rays_scratch.reserve(WINDOW_SIZE + 1);
      if (is_init && R_WI_cur.allFinite() && p_IinW_cur.allFinite() &&
          R_IC_cur.allFinite() && t_IC_cur.allFinite()) {
        Eigen::Matrix3d R_align = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_align = Eigen::Vector3d::Zero();
        const bool has_drift = computeDisplayAlign(st, R_align, t_align);

        // Keep the oriented 3D Scan Box snapshot ready for true 3D landmark gating & PersistentVioMap
        // classification. (The 2D silhouette ROI for RaCo/XFeat is updated on vio-vis at the exact
        // current frame timestamp via nativeVioUpdateScanBoxRoiAt, so vio-backend must not overwrite
        // it with frame N-1's stale pose.)
        supervins::ObjectBox3D box3d{};
        {
          VioState::ObjectScanBox3D box;
          {
            std::lock_guard<std::mutex> blk(st->obj_box_mtx);
            box = st->obj_box;
          }
          box3d = toObjectBox3D(box);
        }
        std::vector<std::pair<int, int8_t>> backend_gate_entries;
        if (box3d.active) {
          backend_gate_entries.reserve(st->est->f_manager.feature.size());
        }
        supervins::LandmarkQualityConfig lm_cfg;
        lm_cfg.min_obs = 4;
        lm_cfg.min_obs_high_parallax = 3;
        lm_cfg.min_parallax_deg = 3.5;
        lm_cfg.high_parallax_deg = 5.0;
        lm_cfg.max_rms_reproj_px = 1.5;
        lm_cfg.max_single_reproj_px = 2.8;
        lm_cfg.focal_px = cam0_focal_px;

        struct ScoredLandmark {
          double score;
          Eigen::Vector3f p_w;
        };
        std::vector<ScoredLandmark> scored;
        scored.reserve(st->est->f_manager.feature.size());

        // Also ingest every converged multi-view landmark into PersistentVioMap (in raw W_vio)
        // in the exact same pass so zero extra evaluateMultiViewLandmark work is performed.
        std::unordered_set<int> active_fids_post;
        std::vector<supervins::PersistentVioMap::IngestCandidate> ingest_cands;
        std::unordered_map<int, size_t> fid_to_track_idx;
        const Eigen::Vector3d p_CinW_cur_raw = p_IinW_cur + R_WI_cur * t_IC_cur;
        const supervins::CameraModel &cam_ingest = cam0_frame;
        const auto roi_ingest = supervins::getObjectRoi640();
        if (st->persistent_map) {
          active_fids_post.reserve(st->est->f_manager.feature.size() + 16);
          ingest_cands.reserve(st->est->f_manager.feature.size());
          const size_t nt_ing = std::min({job.t_ids.size(), job.t_kp.size(), job.t_desc.size()});
          fid_to_track_idx.reserve(nt_ing + 16);
          for (size_t ti = 0; ti < nt_ing; ++ti) {
            if (job.t_desc[ti].size() == static_cast<size_t>(DESC_DIM)) {
              fid_to_track_idx[job.t_ids[ti]] = ti;
            }
          }
        }

        for (const auto &f : st->est->f_manager.feature) {
          if (st->persistent_map) active_fids_post.insert(f.feature_id);
          if (f.solve_flag != 1) continue;
          if (static_cast<int>(f.feature_per_frame.size()) < lm_cfg.min_obs_high_parallax) continue;
          obs_rays_scratch.clear();
          for (const auto &obs : f.feature_per_frame) {
            obs_rays_scratch.push_back(obs.point);
          }
          const auto q = supervins::evaluateMultiViewLandmark(
              f.start_frame, idx, f.estimated_depth, obs_rays_scratch,
              st->est->Rs, st->est->Ps, R_IC_cur, t_IC_cur, lm_cfg);
          if (!q.ok) continue;
          Eigen::Vector3d p_w_disp = q.p_w;
          if (has_drift) {
            p_w_disp = R_align * p_w_disp + t_align;
          }
          const bool in_box_3d = box3d.active && p_w_disp.allFinite() &&
              box3d.containsWorld3D(p_w_disp.x(), p_w_disp.y(), p_w_disp.z(), 0.015);
          if (box3d.active && p_w_disp.allFinite()) {
            backend_gate_entries.emplace_back(f.feature_id, in_box_3d ? int8_t(1) : int8_t(-1));
          }
          if (st->persistent_map && q.p_w.allFinite()) {
            auto it_ti = fid_to_track_idx.find(f.feature_id);
            if (it_ti != fid_to_track_idx.end()) {
              const size_t ti = it_ti->second;
              const Eigen::Vector3d p_cam_now =
                  R_IC_cur.transpose() * (R_WI_cur.transpose() * (q.p_w - p_IinW_cur) - t_IC_cur);
              cv::Point2f uv_chk;
              if (p_cam_now.allFinite() &&
                  p_cam_now.z() >= supervins::PersistentVioMap::kMinDepthM &&
                  p_cam_now.z() <= supervins::PersistentVioMap::kMaxDepthM &&
                  cam_ingest.project(p_cam_now, uv_chk)) {
                const float du = uv_chk.x - job.t_kp[ti].x;
                const float dv = uv_chk.y - job.t_kp[ti].y;
                if (du * du + dv * dv <= 12.25f) { // <= 3.5 px
                  supervins::PersistentVioMap::IngestCandidate ic;
                  ic.fid = f.feature_id;
                  ic.p_w = q.p_w;
                  ic.view_dir = q.p_w - p_CinW_cur_raw;
                  ic.desc = job.t_desc[ti].data();
                  if (ti < job.t_cov.size()) {
                    ic.cov_xx = job.t_cov[ti].x();
                    ic.cov_xy = job.t_cov[ti].y();
                    ic.cov_yy = job.t_cov[ti].z();
                  }
                  ic.quality_score = q.quality_score;
                  ic.in_roi = box3d.active
                      ? in_box_3d
                      : (roi_ingest.active && roi_ingest.contains(job.t_kp[ti].x, job.t_kp[ti].y));
                  ingest_cands.push_back(ic);
                }
              }
            }
          }
          if (!p_w_disp.allFinite()) continue;
          scored.push_back(ScoredLandmark{q.quality_score, p_w_disp.cast<float>()});
        }
        supervins::updateBackendTrack3DGate(std::move(backend_gate_entries), box3d.active);
        if (st->persistent_map) {
          st->persistent_map->ingestFromWindow(job.ts, active_fids_post, ingest_cands);
          const auto mt = st->persistent_map->telemetry();
          st->local_map_size.store(mt.total_landmarks, std::memory_order_relaxed);
          st->local_map_frozen.store(mt.frozen_landmarks, std::memory_order_relaxed);
          st->local_map_hits.store(mt.total_hits, std::memory_order_relaxed);
          // Supplement sliding-window landmarks with converged PersistentVioMap frustum landmarks
          // (in the same drift-aligned W_loop/W_splat frame) so slow desk sweeps never drop to lm=0!
          if (scored.size() < 128 && mt.total_landmarks > 0) {
            std::vector<Eigen::Vector3d> map_pw;
            const Eigen::Matrix3d R_WC_cur_raw = R_WI_cur * R_IC_cur;
            const int n_sup = st->persistent_map->copyFrustumLandmarks(
                R_WC_cur_raw, p_CinW_cur_raw, 0.10, 0.72, 160, map_pw);
            const size_t base_scored = scored.size();
            for (int mi = 0; mi < n_sup; ++mi) {
              Eigen::Vector3d pw = map_pw[static_cast<size_t>(mi)];
              if (has_drift) pw = R_align * pw + t_align;
              if (!pw.allFinite()) continue;
              const Eigen::Vector3f pf = pw.cast<float>();
              bool dup = false;
              for (size_t si = 0; si < base_scored; ++si) {
                if ((scored[si].p_w - pf).squaredNorm() < 1.0e-4f) { dup = true; break; }
              }
              if (!dup) {
                scored.push_back(ScoredLandmark{0.5, pf});
              }
            }
          }
        }
        constexpr size_t MAX_LANDMARKS = 256;
        if (scored.size() > MAX_LANDMARKS) {
          std::partial_sort(
              scored.begin(), scored.begin() + MAX_LANDMARKS, scored.end(),
              [](const ScoredLandmark &a, const ScoredLandmark &b) { return a.score > b.score; });
          scored.resize(MAX_LANDMARKS);
        }
        landmarks_world_tmp.reserve(scored.size() * 3);
        for (const auto &s : scored) {
          landmarks_world_tmp.push_back(s.p_w.x());
          landmarks_world_tmp.push_back(s.p_w.y());
          landmarks_world_tmp.push_back(s.p_w.z());
        }
      }

      bool rebooted = false;
      uint32_t new_epoch = st->reboot_epoch_.load(std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> slk(st->state_mtx);
        rebooted = (st->initialized && !is_init) || est_reset;
        if (rebooted) {
          new_epoch = st->reboot_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
        }
        st->initialized = is_init;
        st->init_ready_to_move = (!is_init && st->est->frame_count >= WINDOW_SIZE);
        st->zupt_active = is_init && st->est->last_zupt_newest_;
        st->zupt_weight = is_init ? st->est->last_zupt_weight_ : 0.0;
        st->zupt_eff_cfg = st->est->last_effective_zupt_cfg_;
        st->last_motion = st->est->last_motion_sample_;
        st->pose_cam_ts = job.ts;
        st->current_td = st->est->td;
        st->R_WI = R_WI_cur;
        st->p_IinW = p_IinW_cur;
        st->v_IinW = st->est->Vs[idx];
        st->bg = st->est->Bgs[idx];
        st->ba = st->est->Bas[idx];
        st->R_IC = R_IC_cur;
        st->t_IC = t_IC_cur;
        st->grav_cam0 = grav_cam0_cur;
        st->stereo_obs_snapshot = job.stereo_obs;
        st->landmarks_world_xyz.swap(landmarks_world_tmp);
        if (is_init) {
          if (!st->state_history.empty() && job.ts <= st->state_history.back().pose_cam_ts) {
            st->state_history.clear();
          }
          // Back-update in-window snapshots with latest Ceres + 2-World refined states so delayed
          // Wide queries never interpolate from pre-optimization / pre-pull snapshots.
          for (auto &snap : st->state_history) {
            for (int wi = 0; wi <= idx; ++wi) {
              if (std::fabs(st->est->Headers[wi] - snap.pose_cam_ts) < 1e-4) {
                if (st->est->Rs[wi].allFinite() && st->est->Ps[wi].allFinite() && st->est->Vs[wi].allFinite()) {
                  snap.td = st->est->td;
                  snap.R_WI = st->est->Rs[wi];
                  snap.p_IinW = st->est->Ps[wi];
                  snap.v_IinW = st->est->Vs[wi];
                  snap.bg = st->est->Bgs[wi];
                  snap.ba = st->est->Bas[wi];
                  snap.R_IC = R_IC_cur;
                  snap.t_IC = t_IC_cur;
                }
                break;
              }
            }
          }
          st->state_history.push_back(VioState::PoseSnapshot{
              job.ts, st->est->td, R_WI_cur, p_IinW_cur, st->est->Vs[idx],
              st->est->Bgs[idx], st->est->Bas[idx], R_IC_cur, t_IC_cur, st->zupt_active});
          while (st->state_history.size() > 24) st->state_history.pop_front();
        } else {
          st->state_history.clear();
        }
        st->predicted_pts_snapshot = st->est->latest_predicted_pts;
      }
      if (rebooted) {
        // Re-seed cleared Estimator IMU queues from recent_imu (valid lock order: est_backend_mtx -> imu_mtx)
        // so the first post-reboot frame never runs with 1 IMU sample or rank-12 covariance.
        if (est_reset) {
          std::lock_guard<std::mutex> ilk(st->imu_mtx);
          const double seed_from = std::max(0.0, st->last_imu_ts - 0.15);
          for (const auto &s : st->recent_imu) {
            if (s.ts >= seed_from) {
              st->est->inputIMU(s.ts, s.acc, s.gyr);
            }
          }
        }
        st->pending_frontend_reset.store(true, std::memory_order_release);
        // Release est_backend_mtx BEFORE acquiring backend_mtx to preserve strict lock ordering.
        ebk.unlock();
        {
          std::lock_guard<std::mutex> blk(st->backend_mtx);
          st->backend_queue.clear();
        }
        st->backend_space_cv.notify_all();
        if (st->persistent_map) {
          st->persistent_map->reset();
          st->local_map_size.store(0, std::memory_order_relaxed);
          st->local_map_frozen.store(0, std::memory_order_relaxed);
          st->local_map_hits.store(0, std::memory_order_relaxed);
          st->local_map_active_inliers.store(0, std::memory_order_relaxed);
          st->local_map_ba_locked.store(false, std::memory_order_relaxed);
        }
        st->est->clearLocalMapObservations();
        if (st->loop_closer) {
          __android_log_print(ANDROID_LOG_WARN, VTAG,
                              "SuperVINS reboot/reset detected (epoch=%u, est_reset=%d); resetting VioLoopCloser & PersistentMap",
                              new_epoch, est_reset ? 1 : 0);
          st->loop_closer->reset();
        }
        continue;
      }

      // Universal Virtual-Anchor Loop Closure: saves 5 cm RaCo-C + XFeat keyframes for
      // live 4-DoF loop closure, Pre-Scan 6-DoF BA Lock, and post-scan Global BA.
      if (is_init && st->loop_closer && R_WI_cur.allFinite() && p_IinW_cur.allFinite()) {
        const Eigen::Vector3d p_CinW_cur = p_IinW_cur + R_WI_cur * t_IC_cur;
        if (st->loop_closer->shouldSnapshot(p_CinW_cur, R_WC_cur, job.ts)) {
          const supervins::CameraModel &cam = cam0_frame;

          // Two-tier 3D anchor quality inside VioLoopCloser keyframes:
          //  - quality = 1: standard SuperVINS solved depth (`size >= 3 || hasStereoObservation()`)
          //    so RANSAC PnP retains full 60-100+ 3D keypoints/kf and never starves loop closures
          //    on `p3d` (solvePnPRansac + 2.4 px reproj + gravity check rejects outliers).
          //  - quality = 2: strict multi-view parallax + reprojection verified landmark, exported by
          //    `exportAnchorPointsWorld()` for VioSurfaceLaserCalibrator & cyan refit diamonds.
          struct LoopAnchor3d {
            Eigen::Vector3f p_cam;
            uint8_t quality;
          };
          std::unordered_map<int, LoopAnchor3d> fid_to_p3d;
          fid_to_p3d.reserve(st->est->f_manager.feature.size());
          supervins::LandmarkQualityConfig loop_hq_cfg;
          loop_hq_cfg.min_obs = 4;
          loop_hq_cfg.min_obs_high_parallax = 3;
          loop_hq_cfg.min_parallax_deg = 3.5;
          loop_hq_cfg.high_parallax_deg = 5.0;
          loop_hq_cfg.max_rms_reproj_px = 1.5;
          loop_hq_cfg.max_single_reproj_px = 2.8;
          loop_hq_cfg.focal_px = cam0_focal_px;
          for (const auto &f : st->est->f_manager.feature) {
            if (f.solve_flag != 1) continue;
            if (!std::isfinite(f.estimated_depth) || f.estimated_depth < 0.08 || f.estimated_depth > 8.0) continue;
            if (f.feature_per_frame.empty()) continue;
            const bool well_obs = (f.feature_per_frame.size() >= 3) || f.hasStereoObservation();
            if (!well_obs) continue;
            const int sf = f.start_frame;
            if (sf < 0 || sf > idx) continue;
            if (!st->est->Rs[sf].allFinite() || !st->est->Ps[sf].allFinite()) continue;
            const Eigen::Vector3d p_cam_s = f.estimated_depth * f.feature_per_frame[0].point;
            const Eigen::Vector3d p_w = st->est->Rs[sf] * (R_IC_cur * p_cam_s + t_IC_cur) + st->est->Ps[sf];
            const Eigen::Vector3d p_cam_cur = R_IC_cur.transpose() * (R_WI_cur.transpose() * (p_w - p_IinW_cur) - t_IC_cur);
            if (!p_cam_cur.allFinite() || p_cam_cur.z() < 0.08 || p_cam_cur.z() > 8.0) continue;

            uint8_t qtier = 1;
            if (static_cast<int>(f.feature_per_frame.size()) >= loop_hq_cfg.min_obs_high_parallax) {
              obs_rays_scratch.clear();
              for (const auto &obs : f.feature_per_frame) {
                obs_rays_scratch.push_back(obs.point);
              }
              const auto q = supervins::evaluateMultiViewLandmark(
                  sf, idx, f.estimated_depth, obs_rays_scratch,
                  st->est->Rs, st->est->Ps, R_IC_cur, t_IC_cur, loop_hq_cfg);
              if (q.ok) qtier = 2;
            }
            fid_to_p3d[f.feature_id] = LoopAnchor3d{p_cam_cur.cast<float>(), qtier};
          }

          // Enrich freshly born stereo features (e.g., on kf 0..2 before 3-frame parallax)
          // using closed-form cam0-cam1 triangulation (quality = 1; multi-view calibration
          // export still strictly requires quality == 2).
          if (st->stereo_active && job.stereo_obs > 0) {
            const Eigen::Matrix3d R_IC1_cur = st->est->ric[1];
            const Eigen::Vector3d t_IC1_cur = st->est->tic[1];
            if (R_IC1_cur.allFinite() && t_IC1_cur.allFinite()) {
              const Eigen::Matrix3d R_c1_c0 = R_IC1_cur.transpose() * R_IC_cur;
              const Eigen::Vector3d t_c1_c0 = R_IC1_cur.transpose() * (t_IC_cur - t_IC1_cur);
              if (t_c1_c0.norm() > 0.004) {
                for (const auto &pkv : job.packet) {
                  if (pkv.second.size() < 2) continue;
                  if (fid_to_p3d.find(pkv.first) != fid_to_p3d.end()) continue;
                  const Eigen::Matrix<double, 10, 1> *o0 = nullptr;
                  const Eigen::Matrix<double, 10, 1> *o1 = nullptr;
                  for (const auto &co : pkv.second) {
                    if (co.first == 0) o0 = &co.second;
                    else if (co.first == 1) o1 = &co.second;
                  }
                  if (!o0 || !o1) continue;
                  const Eigen::Vector3d r0((*o0)(0), (*o0)(1), 1.0);
                  const Eigen::Vector3d r1((*o1)(0), (*o1)(1), 1.0);
                  const Eigen::Vector3d a = R_c1_c0 * r0;
                  const Eigen::Vector3d u = a.cross(r1);
                  const double uu = u.squaredNorm();
                  if (uu < 1e-10) continue;
                  const double z0 = -u.dot(t_c1_c0.cross(r1)) / uu;
                  if (!std::isfinite(z0) || z0 < 0.10 || z0 > 0.85) continue;
                  const Eigen::Vector3d p_c1 = z0 * a + t_c1_c0;
                  if (!p_c1.allFinite() || p_c1.z() <= 0.08) continue;
                  const double e1_px = std::hypot(p_c1.x() / p_c1.z() - r1.x(),
                                                  p_c1.y() / p_c1.z() - r1.y()) * cam0_focal_px;
                  if (std::isfinite(e1_px) && e1_px <= 1.8) {
                    fid_to_p3d[pkv.first] = LoopAnchor3d{(z0 * r0).cast<float>(), 1};
                  }
                }
              }
            }
          }

          const auto roi_kf = supervins::getObjectRoi640();
          const supervins::ObjectBox3D box3d_kf = supervins::getGlobalObjectBox3D();
          Eigen::Matrix3d R_align_kf = Eigen::Matrix3d::Identity();
          Eigen::Vector3d t_align_kf = Eigen::Vector3d::Zero();
          if (box3d_kf.active) {
            computeDisplayAlign(st, R_align_kf, t_align_kf);
          }
          const Eigen::Matrix3d R_WC_disp_kf = R_align_kf * R_WC_cur;
          const Eigen::Vector3d p_CinW_disp_kf = R_align_kf * p_CinW_cur + t_align_kf;
          supervins::VirtualAnchorKeyframe kf;
          kf.ts = job.ts;
          kf.p_IinW_vio = p_IinW_cur;
          kf.R_WI_vio = R_WI_cur;
          kf.p_CinW_vio = p_CinW_cur;
          kf.R_WC_vio = R_WC_cur;
          kf.R_IC = R_IC_cur;
          kf.t_IC = t_IC_cur;
          kf.roi_active = box3d_kf.active || roi_kf.active;
          kf.is_fixed_anchor = false;
          kf.kp.reserve((size_t)supervins::LOOP_MAX_KF_KP * 2);
          kf.un.reserve((size_t)supervins::LOOP_MAX_KF_KP * 2);
          kf.cov.reserve((size_t)supervins::LOOP_MAX_KF_KP * 3);
          kf.desc.reserve((size_t)supervins::LOOP_MAX_KF_KP * supervins::LOOP_DESC_DIM);
          kf.in_roi.reserve((size_t)supervins::LOOP_MAX_KF_KP);
          kf.has_3d.reserve((size_t)supervins::LOOP_MAX_KF_KP);
          kf.p3d_cam.reserve((size_t)supervins::LOOP_MAX_KF_KP);

          const size_t nt = std::min({job.t_ids.size(), job.t_kp.size(), job.t_desc.size()});
          for (size_t i = 0; i < nt && kf.n_kp < supervins::LOOP_MAX_KF_KP; ++i) {
            auto it3 = fid_to_p3d.find(job.t_ids[i]);
            if (it3 == fid_to_p3d.end()) continue;
            if (job.t_desc[i].size() != (size_t)DESC_DIM) continue;
            cv::Point2f proj;
            if (!cam.project(it3->second.p_cam.cast<double>(), proj)) continue;
            const float du = proj.x - job.t_kp[i].x;
            const float dv = proj.y - job.t_kp[i].y;
            if (du * du + dv * dv > 16.0f) continue;

            const Eigen::Vector2d un = cam.undistort(job.t_kp[i].x, job.t_kp[i].y);
            kf.kp.push_back(job.t_kp[i].x);
            kf.kp.push_back(job.t_kp[i].y);
            kf.un.push_back((float)un.x());
            kf.un.push_back((float)un.y());
            if (i < job.t_cov.size()) {
              kf.cov.push_back(job.t_cov[i].x());
              kf.cov.push_back(job.t_cov[i].y());
              kf.cov.push_back(job.t_cov[i].z());
            } else {
              kf.cov.push_back(0.0f); kf.cov.push_back(0.0f); kf.cov.push_back(0.0f);
            }
            kf.desc.insert(kf.desc.end(), job.t_desc[i].begin(), job.t_desc[i].end());
            uint8_t in_r_flag = 0u;
            if (box3d_kf.active) {
              const Eigen::Vector3d pw_d = R_WC_disp_kf * it3->second.p_cam.cast<double>() + p_CinW_disp_kf;
              in_r_flag = (pw_d.allFinite() && box3d_kf.containsWorld3D(pw_d.x(), pw_d.y(), pw_d.z(), 0.015)) ? 1u : 0u;
            } else if (roi_kf.active && roi_kf.contains(job.t_kp[i].x, job.t_kp[i].y)) {
              in_r_flag = 1u;
            }
            kf.in_roi.push_back(in_r_flag);
            kf.has_3d.push_back(it3->second.quality);
            kf.p3d_cam.push_back(it3->second.p_cam);
            kf.n_kp++;
            kf.n_3d++;
          }

          // Map PoseLib-verified PersistentVioMap inliers by raw detection index so revisited
          // on-object RaCo-C keypoints inherit converged 3D depth in VirtualAnchorKeyframe.
          std::unordered_map<int, Eigen::Vector3d> raw_idx_to_pw;
          if (!lm_inlier_raw_pw.empty()) {
            raw_idx_to_pw.reserve(lm_inlier_raw_pw.size() * 2);
            for (const auto &pr : lm_inlier_raw_pw) {
              raw_idx_to_pw[pr.first] = pr.second;
            }
          }

          // Prioritize in-ROI raw keypoints first (keeping RaCo-C score order within each group)
          // so LOOP_MAX_KF_KP=280 never drops object features in favor of background clutter.
          std::vector<int> raw_order;
          raw_order.reserve(static_cast<size_t>(std::max(0, job.raw_n)));
          if (roi_kf.active && job.raw_n > 0) {
            for (int i = 0; i < job.raw_n; ++i) {
              if (roi_kf.contains(job.raw_kp[i * 2], job.raw_kp[i * 2 + 1])) raw_order.push_back(i);
            }
            for (int i = 0; i < job.raw_n; ++i) {
              if (!roi_kf.contains(job.raw_kp[i * 2], job.raw_kp[i * 2 + 1])) raw_order.push_back(i);
            }
          } else {
            for (int i = 0; i < job.raw_n; ++i) raw_order.push_back(i);
          }

          const int n_tracked_kp = kf.n_kp;
          const bool have_raw_cov = (job.raw_cov.size() == (size_t)job.raw_n * 3);
          for (int i : raw_order) {
            if (kf.n_kp >= supervins::LOOP_MAX_KF_KP) break;
            const float ux = job.raw_kp[i * 2];
            const float uy = job.raw_kp[i * 2 + 1];
            bool dup = false;
            for (int k = 0; k < n_tracked_kp; ++k) {
              const float dx = ux - kf.kp[k * 2];
              const float dy = uy - kf.kp[k * 2 + 1];
              if (dx * dx + dy * dy < 36.0f) { dup = true; break; }
            }
            if (dup) continue;
            const Eigen::Vector2d un = cam.undistort(ux, uy);
            kf.kp.push_back(ux);
            kf.kp.push_back(uy);
            kf.un.push_back((float)un.x());
            kf.un.push_back((float)un.y());
            if (have_raw_cov) {
              kf.cov.push_back(job.raw_cov[(size_t)i * 3 + 0]);
              kf.cov.push_back(job.raw_cov[(size_t)i * 3 + 1]);
              kf.cov.push_back(job.raw_cov[(size_t)i * 3 + 2]);
            } else {
              kf.cov.push_back(0.0f); kf.cov.push_back(0.0f); kf.cov.push_back(0.0f);
            }
            const float *dptr = job.raw_desc.data() + (size_t)i * DESC_DIM;
            kf.desc.insert(kf.desc.end(), dptr, dptr + DESC_DIM);

            uint8_t raw_h3d = 0;
            Eigen::Vector3f raw_p3(0.0f, 0.0f, 0.0f);
            bool raw_have_3d_world = false;
            Eigen::Vector3d raw_pw_disp = Eigen::Vector3d::Zero();
            auto it_lm = raw_idx_to_pw.find(i);
            if (it_lm != raw_idx_to_pw.end() && it_lm->second.allFinite()) {
              const Eigen::Vector3d p_cam_lm = R_WC_cur.transpose() * (it_lm->second - p_CinW_cur);
              cv::Point2f lm_proj;
              if (p_cam_lm.allFinite() && p_cam_lm.z() >= 0.08 && p_cam_lm.z() <= 1.80 &&
                  cam.project(p_cam_lm, lm_proj)) {
                const float dux = lm_proj.x - ux;
                const float duy = lm_proj.y - uy;
                if (dux * dux + duy * duy <= 6.25f) {  // <= 2.5 px
                  raw_h3d = 1;
                  raw_p3 = p_cam_lm.cast<float>();
                  raw_pw_disp = R_align_kf * it_lm->second + t_align_kf;
                  raw_have_3d_world = raw_pw_disp.allFinite();
                  kf.n_3d++;
                }
              }
            }
            uint8_t raw_in_r = 0u;
            if (box3d_kf.active && raw_have_3d_world) {
              raw_in_r = box3d_kf.containsWorld3D(raw_pw_disp.x(), raw_pw_disp.y(), raw_pw_disp.z(), 0.015) ? 1u : 0u;
            } else if (roi_kf.active && roi_kf.contains(ux, uy)) {
              raw_in_r = 1u;
            }
            kf.in_roi.push_back(raw_in_r);
            kf.has_3d.push_back(raw_h3d);
            kf.p3d_cam.push_back(raw_p3);
            kf.n_kp++;
          }

          // Extract compact 15x15 bilinear-centered 960x720 grayscale patches around every
          // keypoint (< 0.2 ms, runs only on 5 cm / 10 deg keyframes) so 6-DoF Global BA can
          // overcome RaCo-C 384x288 quantization via multi-view photometric alignment.
          if (kf.n_kp > 0 && !job.gray0_hi.empty() && job.gray0_hi.type() == CV_8UC1 &&
              st->cfg.width > 0 && st->cfg.height > 0 &&
              job.gray0_hi.cols * st->cfg.height == job.gray0_hi.rows * st->cfg.width) {
            const float pscale =
                static_cast<float>(job.gray0_hi.cols) / static_cast<float>(st->cfg.width);
            if (pscale >= 0.5f && std::isfinite(pscale)) {
              constexpr size_t kPA = static_cast<size_t>(supervins::OfflineGlobalRacoBa::kPatchArea);
              kf.patch_scale = pscale;
              kf.patches.assign(static_cast<size_t>(kf.n_kp) * kPA, 0u);
              kf.patch_valid.assign(static_cast<size_t>(kf.n_kp), 0u);
              for (int k = 0; k < kf.n_kp; ++k) {
                uint8_t *dst = kf.patches.data() + static_cast<size_t>(k) * kPA;
                if (extractPatch15x15(job.gray0_hi,
                                      kf.kp[static_cast<size_t>(k) * 2],
                                      kf.kp[static_cast<size_t>(k) * 2 + 1],
                                      pscale, dst)) {
                  kf.patch_valid[static_cast<size_t>(k)] = 1u;
                }
              }
            }
          }

          // Couple calibrated millimeter laser depths onto every keyframe 3D point (< 0.05 ms via
          // Estimator's sorted LaserScanFrame index) so Global BA pins metric scale to the laser!
          if (kf.n_kp > 0 && st->est) {
            std::vector<Eigen::Vector3d> kf_pts_w(
                static_cast<size_t>(kf.n_kp),
                Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0));
            for (int k = 0; k < kf.n_kp; ++k) {
              if (k < static_cast<int>(kf.has_3d.size()) && kf.has_3d[k] != 0 &&
                  k < static_cast<int>(kf.p3d_cam.size()) && kf.p3d_cam[k].allFinite() &&
                  kf.p3d_cam[k].z() >= 0.06f && kf.p3d_cam[k].z() <= 2.50f) {
                kf_pts_w[static_cast<size_t>(k)] =
                    R_WC_cur * kf.p3d_cam[k].cast<double>() + p_CinW_cur;
              }
            }
            st->est->queryWindowLaserDepthsForWorldPts(R_WC_cur, p_CinW_cur, kf_pts_w, kf.laser_z_m);
          }

          st->loop_closer->submitKeyframe(std::move(kf));
        }
      }

      if (st->processed_frames % 60 == 0) {
        char st_detail[240];
        const bool log_c0_corr = (std::fabs(job.cam0_fx_sc - 1.0) > 1e-4 ||
                                  std::fabs(job.cam0_dcx) > 0.05 || std::fabs(job.cam0_dcy) > 0.05);
        if (job.st_omega_skip) {
          std::snprintf(st_detail, sizeof(st_detail), "(omegaSkip)");
        } else if (st->stereo_active) {
          if (job.st_has_epi_med) {
            std::snprintf(st_detail, sizeof(st_detail),
                          "(fov=%d vel=%d fb=%d epi=%d/%.1f dep=%d epiMed=%+.1fpx fx=%.3f dc=%+.1f,%+.1f%s)",
                          job.st_fov, job.st_vel, job.st_fb, job.st_epi, job.st_epi_gate, job.st_dep,
                          job.st_epi_med,
                          log_c0_corr ? job.cam0_fx_sc : job.st_cam1_fx_sc,
                          log_c0_corr ? job.cam0_dcx : job.st_cam1_dcx,
                          log_c0_corr ? job.cam0_dcy : job.st_cam1_dcy,
                          log_c0_corr ? " c0K(D)" : "");
          } else {
            std::snprintf(st_detail, sizeof(st_detail),
                          "(fov=%d vel=%d fb=%d epi=%d/%.1f dep=%d fx=%.3f dc=%+.1f,%+.1f%s)",
                          job.st_fov, job.st_vel, job.st_fb, job.st_epi, job.st_epi_gate, job.st_dep,
                          log_c0_corr ? job.cam0_fx_sc : job.st_cam1_fx_sc,
                          log_c0_corr ? job.cam0_dcx : job.st_cam1_dcx,
                          log_c0_corr ? job.cam0_dcy : job.st_cam1_dcy,
                          log_c0_corr ? " c0K(D)" : "");
          }
        } else if (log_c0_corr) {
          std::snprintf(st_detail, sizeof(st_detail), "(c0K(D) fx=%.3f dc=%+.1f,%+.1f)",
                        job.cam0_fx_sc, job.cam0_dcx, job.cam0_dcy);
        } else {
          st_detail[0] = '\0';
        }
        const auto lm_tel = st->persistent_map ? st->persistent_map->telemetry()
                                               : supervins::PersistentVioMap::Telemetry{};
        __android_log_print(
            ANDROID_LOG_INFO, VTAG,
            "SuperVINS frame=%u init=%d fc=%d tracks=%d/%d stereoObs=%d%s laserF=%d "
            "locMap=%d(f%d ba=%d hits=%d lg=%d/%d inl=%d fac=%d/%df %.2fms) zupt=%d "
            "track=%.1fms st=%.1fms opt=%.1fms(ceres=%.1f+marg=%.1f) td=%.4fs p=(%.3f,%.3f,%.3f) |v|=%.3f",
            st->processed_frames, is_init ? 1 : 0, st->est->frame_count,
            job.tracked_cnt, job.total_cnt,
            job.stereo_obs, st_detail,
            st->est->last_laser_factors_,
            lm_tel.total_landmarks,
            lm_tel.frozen_landmarks,
            lm_tel.ba_locked ? lm_tel.ba_landmarks : 0,
            lm_tel.total_hits,
            lm_tel.lg_fallback_hits,
            lm_tel.lg_fallback_calls,
            st->local_map_active_inliers.load(std::memory_order_relaxed),
            st->est->last_local_map_factors_,
            st->est->last_local_map_frames_,
            lm_tel.avg_match_ms,
            st->est->last_zupt_count_,
            st->avg_track_ms, st->avg_stereo_ms, st->avg_opt_ms,
            st->avg_ceres_ms, st->avg_marg_ms,
            st->est->td, st->est->Ps[idx].x(), st->est->Ps[idx].y(), st->est->Ps[idx].z(),
            st->est->Vs[idx].norm());
        if (st->ceres_win.n > 0) {
          const auto &w = st->ceres_win;
          const auto &cd = st->est->last_ceres_diag_;
          const double inv_n = 1.0 / static_cast<double>(w.n);
          const char *term_str = (cd.term_type == static_cast<int>(ceres::CONVERGENCE)) ? "CONV"
              : (cd.term_type == static_cast<int>(ceres::NO_CONVERGENCE)) ? "NO_CONV"
              : (cd.term_type == static_cast<int>(ceres::USER_SUCCESS)) ? "USR_OK" : "FAIL";
          __android_log_print(
              ANDROID_LOG_INFO, VTAG,
              "CeresDiag frame=%u avg%d[opt=%.1f = imu=%.2f + preOpt=%.2f + build=%.2f + "
              "ceres=%.1f(pre=%.2f res=%.2f jac=%.2f lin=%.2f trOth=%.2f post=%.2f) + "
              "marg=%.2f + dtor=%.2f + postOpt=%.2f] "
              "cnt[feat=%.0f mono=%.0f st2=%.0f st1=%.0f rBlk=%.0f res=%.0f pEff=%.0f E/F=%d/%d margN=%d thr=%d] "
              "iter[ok=%.1f fail=%.1f linS=%.1f jacE=%.1f resE=%.1f noConv=%d/%d mOld=%d/%d schur=%s->%s term=%s]",
              st->processed_frames, w.n,
              w.opt_ms * inv_n, w.imu_ms * inv_n, w.pre_opt_ms * inv_n, w.build_ms * inv_n,
              w.ceres_ms * inv_n, w.pre_ms * inv_n, w.res_ms * inv_n, w.jac_ms * inv_n,
              w.lin_ms * inv_n, w.tr_other_ms * inv_n, w.post_ms * inv_n,
              w.marg_ms * inv_n, w.dtor_ms * inv_n, w.post_opt_ms * inv_n,
              w.feat_cnt * inv_n, w.mono_cnt * inv_n, w.st2_cnt * inv_n, w.st1_cnt * inv_n,
              w.rblk * inv_n, w.res_dim * inv_n, w.peff * inv_n,
              cd.e_blk, cd.f_blk, cd.marg_n, cd.threads_used,
              w.ok_steps * inv_n, w.fail_steps * inv_n, w.lin_solves * inv_n,
              w.jac_evals * inv_n, w.res_evals * inv_n,
              w.no_conv_cnt, w.n, w.marg_old_cnt, w.n,
              cd.schur_given[0] ? cd.schur_given : "-",
              cd.schur_used[0] ? cd.schur_used : "-",
              term_str);
          st->ceres_win = VioState::CeresDiagWin{};
        }
      }
    } catch (const std::exception &e) {
      __android_log_print(ANDROID_LOG_ERROR, VTAG, "backendWorker exception: %s", e.what());
    }
  }
}

bool parseJsonVec3(const std::string &json, const std::string &key, Eigen::Vector3d &out) {
  const std::string token = "\"" + key + "\"";
  size_t pos = json.find(token);
  while (pos != std::string::npos) {
    size_t i = pos + token.size();
    while (i < json.size() && std::isspace(static_cast<unsigned char>(json[i]))) ++i;
    if (i < json.size() && json[i] == ':') {
      ++i;
      while (i < json.size() && std::isspace(static_cast<unsigned char>(json[i]))) ++i;
      if (i < json.size() && json[i] == '[') {
        const size_t close = json.find(']', i + 1);
        if (close == std::string::npos) return false;
        const std::string body = json.substr(i + 1, close - i - 1);
        const char *p = body.c_str();
        const char *end = p + body.size();
        double vals[3] = {0.0, 0.0, 0.0};
        int count = 0;
        while (p < end && count < 4) {
          while (p < end && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) ++p;
          if (p >= end) break;
          char *next = nullptr;
          const double v = std::strtod(p, &next);
          if (next == p || !std::isfinite(v)) return false;
          if (count < 3) vals[count] = v;
          ++count;
          p = next;
        }
        if (count == 3) {
          out = Eigen::Vector3d(vals[0], vals[1], vals[2]);
          return out.allFinite();
        }
        return false;
      }
    }
    pos = json.find(token, pos + token.size());
  }
  return false;
}

bool loadImuBiasPrior(
    const std::string &config_dir,
    Eigen::Vector3d &ba_out,
    Eigen::Vector3d &bg_out,
    std::string &path_out) {
  if (config_dir.empty()) return false;
  std::string dir = config_dir;
  while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
  const auto slash = dir.find_last_of('/');
  path_out = (slash != std::string::npos && slash > 0)
      ? (dir.substr(0, slash) + "/imu_bias_prior.json")
      : (dir + "/../imu_bias_prior.json");
  std::string txt;
  if (!supervins::readTextFile(path_out, txt)) return false;
  Eigen::Vector3d bg = Eigen::Vector3d::Zero();
  Eigen::Vector3d ba = Eigen::Vector3d::Zero();
  if (!parseJsonVec3(txt, "bg", bg) || !parseJsonVec3(txt, "ba", ba)) {
    __android_log_print(ANDROID_LOG_WARN, VTAG, "Ignoring malformed IMU bias prior at %s", path_out.c_str());
    return false;
  }
  if (!bg.allFinite() || !ba.allFinite() || bg.norm() >= 0.25 || ba.norm() >= 1.5) {
    __android_log_print(
        ANDROID_LOG_WARN, VTAG,
        "Ignoring out-of-bounds IMU bias prior at %s (|bg|=%.4f, |ba|=%.4f)",
        path_out.c_str(), bg.norm(), ba.norm());
    return false;
  }
  ba_out = ba;
  bg_out = bg;
  return true;
}

bool buildSystem(VioState *st, const std::string &config_dir) {
  // Keep OpenCV's internal thread pool single-threaded so it never spawns unpinned nice-0 worker
  // threads on slow LITTLE cores; ParallelPyrLkPool drives 3 dedicated BIG-core workers at nice -6
  // alongside PRIME vio-vis for bit-exact, straggler-free mono & stereo PyrLK.
  const int cv_target_threads = 1;
  const int prev_cv_threads = cv::getNumThreads();
  if (prev_cv_threads != cv_target_threads) {
    cv::setNumThreads(cv_target_threads);
  }
  supervins::SuperVinsConfig cfg;
  if (!supervins::loadSuperVinsConfigFromDir(config_dir, cfg)) {
    __android_log_print(ANDROID_LOG_ERROR, VTAG, "Failed to load SuperVINS calibration from %s", config_dir.c_str());
    return false;
  }

  std::lock_guard<std::mutex> plk(g_param_mtx);
  applySuperVinsParametersLocked(cfg);

  auto est = std::make_unique<Estimator>();
  est->setParameter();
  Eigen::Vector3d prior_ba = Eigen::Vector3d::Zero();
  Eigen::Vector3d prior_bg = Eigen::Vector3d::Zero();
  std::string prior_path;
  if (loadImuBiasPrior(config_dir, prior_ba, prior_bg, prior_path)) {
    est->setInitialBiasPrior(prior_ba, prior_bg);
    st->has_disk_prior = true;
    st->disk_prior_ba = prior_ba;
    st->disk_prior_bg = prior_bg;
    st->ba = prior_ba;
    st->bg = prior_bg;
    __android_log_print(
        ANDROID_LOG_INFO, VTAG,
        "Loaded soft IMU bias prior (%s): bg=(%.5f,%.5f,%.5f) rad/s ba=(%.4f,%.4f,%.4f) m/s^2",
        prior_path.c_str(),
        prior_bg.x(), prior_bg.y(), prior_bg.z(),
        prior_ba.x(), prior_ba.y(), prior_ba.z());
  }

  supervins::CameraModel cam;
  cam.fx = cfg.fx;
  cam.fy = cfg.fy;
  cam.cx = cfg.cx;
  cam.cy = cfg.cy;
  cam.k1 = cfg.k1;
  cam.k2 = cfg.k2;
  cam.p1 = cfg.p1;
  cam.p2 = cfg.p2;
  cam.width = cfg.width;
  cam.height = cfg.height;

  st->cfg = cfg;
  st->frontend.reset(cam);
  st->loop_closer = std::make_unique<supervins::VioLoopCloser>(
      sp_loop_lightglue_match, sp_loop_lightglue_ready, cfg.fx);
  st->persistent_map = std::make_unique<supervins::PersistentVioMap>();
  supervins::setTrackCaps(cfg.max_cnt, (float)cfg.min_dist);
  supervins::setRansacThresholdPx((float)cfg.ransac_reproj_px);
  sp_lightglue_set_vio_threshold(cfg.matcher_threshold);
  st->est = std::move(est);
  st->current_td = cfg.td;
  st->R_IC = cfg.R_IC;
  st->t_IC = cfg.t_IC;
  st->R_IC1 = cfg.R_IC1;
  st->t_IC1 = cfg.t_IC1;
  st->stereo_active = cfg.stereo_enabled && cfg.has_cam1_extrinsic && cfg.has_cam1_intrinsics;
  st->inter_cam_dt_sec = cfg.inter_cam_dt_sec;
  st->stereo_rect_ready = false;

  if (st->stereo_active) {
    try {
      const Eigen::Matrix3d R_c1_c0 = cfg.R_IC1.transpose() * cfg.R_IC;
      const Eigen::Vector3d t_c1_c0 = cfg.R_IC1.transpose() * (cfg.t_IC - cfg.t_IC1);
      // Pixel-centered 1.5x scaled intrinsics for 960x720 stereo rectification & PyrLK (exact ray identity).
      const double fx0_hi = cfg.fx * PYR_SCALE;
      const double fy0_hi = cfg.fy * PYR_SCALE;
      const double cx0_hi = (cfg.cx + 0.5) * PYR_SCALE - 0.5;
      const double cy0_hi = (cfg.cy + 0.5) * PYR_SCALE - 0.5;
      const double fx1_hi = cfg.cam1_fx * PYR_SCALE;
      const double fy1_hi = cfg.cam1_fy * PYR_SCALE;
      const double cx1_hi = (cfg.cam1_cx + 0.5) * PYR_SCALE - 0.5;
      const double cy1_hi = (cfg.cam1_cy + 0.5) * PYR_SCALE - 0.5;
      cv::Mat K0 = (cv::Mat_<double>(3, 3) << fx0_hi, 0.0, cx0_hi, 0.0, fy0_hi, cy0_hi, 0.0, 0.0, 1.0);
      cv::Mat D0 = (cv::Mat_<double>(1, 4) << cfg.k1, cfg.k2, cfg.p1, cfg.p2);
      cv::Mat K1 = (cv::Mat_<double>(3, 3) << fx1_hi, 0.0, cx1_hi, 0.0, fy1_hi, cy1_hi, 0.0, 0.0, 1.0);
      cv::Mat D1 = (cv::Mat_<double>(1, 4) << cfg.cam1_k1, cfg.cam1_k2, cfg.cam1_p1, cfg.cam1_p2);
      cv::Mat Rcv = (cv::Mat_<double>(3, 3) <<
          R_c1_c0(0, 0), R_c1_c0(0, 1), R_c1_c0(0, 2),
          R_c1_c0(1, 0), R_c1_c0(1, 1), R_c1_c0(1, 2),
          R_c1_c0(2, 0), R_c1_c0(2, 1), R_c1_c0(2, 2));
      cv::Mat tcv = (cv::Mat_<double>(3, 1) << t_c1_c0.x(), t_c1_c0.y(), t_c1_c0.z());
      cv::Mat R0cv, R1cv, P0cv, P1cv, Qcv;
      const cv::Size sz(PYR_W, PYR_H);
      cv::stereoRectify(K0, D0, K1, D1, sz, Rcv, tcv, R0cv, R1cv, P0cv, P1cv, Qcv,
                        cv::CALIB_ZERO_DISPARITY, 0.5, sz);
      cv::initUndistortRectifyMap(K0, D0, R0cv, P0cv, sz, CV_16SC2, st->rect_map0_xy, st->rect_map0_interp);
      cv::initUndistortRectifyMap(K1, D1, R1cv, P1cv, sz, CV_16SC2, st->rect_map1_xy, st->rect_map1_interp);
      {
        cv::Mat ones(sz, CV_8UC1, cv::Scalar(255));
        cv::Mat m0, m1, both;
        cv::remap(ones, m0, st->rect_map0_xy, st->rect_map0_interp, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 0);
        cv::remap(ones, m1, st->rect_map1_xy, st->rect_map1_interp, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 0);
        cv::bitwise_and(m0, m1, both);
        cv::Mat k = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(25, 25));
        cv::erode(both, st->rect_overlap_mask, k);
      }
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          st->R_r0_c0(r, c) = R0cv.at<double>(r, c);
          st->R_r1_c1(r, c) = R1cv.at<double>(r, c);
        }
      }
      st->rect_fx = P0cv.at<double>(0, 0);
      st->rect_fy = P0cv.at<double>(1, 1);
      st->rect_cx = P0cv.at<double>(0, 2);
      st->rect_cy = P0cv.at<double>(1, 2);
      st->rect_p1_tx = P1cv.at<double>(0, 3);
      st->rect_p1_ty = P1cv.at<double>(1, 3);
      st->cam1_fx0 = cfg.cam1_fx;
      st->cam1_fy0 = cfg.cam1_fy;
      st->cam1_cx0 = cfg.cam1_cx;
      st->cam1_cy0 = cfg.cam1_cy;
      st->rect_horizontal = std::fabs(st->rect_p1_tx) >= std::fabs(st->rect_p1_ty);
      const double baseline_px_m = st->rect_horizontal ? std::fabs(st->rect_p1_tx) : std::fabs(st->rect_p1_ty);
      if (std::isfinite(st->rect_fx) && st->rect_fx > 50.0 && baseline_px_m > 0.5) {
        st->stereo_rect_ready = true;
        __android_log_print(
            ANDROID_LOG_INFO, VTAG,
            "Stereo rectify %dx%d ready: f_rect=%.1f B=%.2fmm axis=%s P1_t=%.3f interCamDt=%.2fms",
            PYR_W, PYR_H, st->rect_fx, t_c1_c0.norm() * 1000.0,
            st->rect_horizontal ? "X" : "Y",
            st->rect_horizontal ? st->rect_p1_tx : st->rect_p1_ty,
            st->inter_cam_dt_sec * 1000.0);
      }
    } catch (const std::exception &e) {
      __android_log_print(ANDROID_LOG_WARN, VTAG, "stereoRectify init failed: %s", e.what());
      st->stereo_rect_ready = false;
    }
  }

  // Always launch the pyramid/stereo worker so cam0's level-1 optical-flow pyramid overlaps with
  // LighterGlue HTP inference in both mono and stereo modes.
  st->stereo_thread = std::thread(stereoWorkerLoop, st);
  st->backend_thread = std::thread(backendWorkerLoop, st);

  __android_log_print(
      ANDROID_LOG_INFO, VTAG,
      "SuperVINS created (stereo=%d, pyr=%dx%d, rs=%d, mt=1, cvThreads=%d, maxCnt=%d, iter=%d, solverMs=%.0f): K=[%.1f,%.1f,%.1f,%.1f] dist=[%.3f,%.3f,%.4f,%.4f] td=%.4fs(est=%d) "
      "acc_n=%.3f gyr_n=%.4f R_IC=[%.3f,%.3f,%.3f; %.3f,%.3f,%.3f; %.3f,%.3f,%.3f] t_IC=[%.4f,%.4f,%.4f]",
      st->stereo_active ? 1 : 0, PYR_W, PYR_H, ROLLING_SHUTTER, cv::getNumThreads(), cfg.max_cnt, cfg.max_num_iterations, cfg.max_solver_time * 1000.0,
      cfg.fx, cfg.fy, cfg.cx, cfg.cy, cfg.k1, cfg.k2, cfg.p1, cfg.p2,
      cfg.td, cfg.estimate_td, cfg.acc_n, cfg.gyr_n,
      cfg.R_IC(0, 0), cfg.R_IC(0, 1), cfg.R_IC(0, 2),
      cfg.R_IC(1, 0), cfg.R_IC(1, 1), cfg.R_IC(1, 2),
      cfg.R_IC(2, 0), cfg.R_IC(2, 1), cfg.R_IC(2, 2),
      cfg.t_IC.x(), cfg.t_IC.y(), cfg.t_IC.z());
  return true;
}

}  // namespace

static bool computePoseAndTwistAtFrame(
    VioState *st, double ts,
    Eigen::Vector3d &p_cam, Eigen::Vector4d &q_cam,
    Eigen::Vector3d *omega_cam_out, Eigen::Vector3d *vel_cam_out,
    bool read_only = false);

extern "C" JNIEXPORT jlong JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioCreate(JNIEnv *env, jclass, jstring configDirJ) {
  const char *dir = env->GetStringUTFChars(configDirJ, nullptr);
  auto *st = new VioState();
  bool ok = false;
  try {
    ok = buildSystem(st, std::string(dir ? dir : ""));
  } catch (const std::exception &e) {
    __android_log_print(ANDROID_LOG_ERROR, VTAG, "SuperVINS create exception: %s", e.what());
    ok = false;
  }
  env->ReleaseStringUTFChars(configDirJ, dir);
  if (!ok) {
    delete st;
    return 0;
  }
  return reinterpret_cast<jlong>(st);
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioDestroy(JNIEnv *, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st) return;
  st->shutting_down.store(true);
  supervins::setGlobalObjectBox3D(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, false);
  supervins::clearTrack3DGate();
  supervins::setObjectRoi640(0.0f, 0.0f, 0.0f, 0.0f, false);
  sp_set_user_track_roi_poly(nullptr, nullptr, 0, 0.70f, 0);
  st->stereo_cancel.store(true, std::memory_order_release);
  st->imu_ready.notify_all();
  st->stereo_cv.notify_all();
  st->backend_cv.notify_all();
  st->backend_space_cv.notify_all();
  if (st->stereo_thread.joinable()) {
    st->stereo_thread.join();
  }
  if (st->backend_thread.joinable()) {
    st->backend_thread.join();
  }
  if (st->loop_closer) {
    st->loop_closer->shutdown();
  }
  {
    std::lock_guard<std::mutex> flk(st->frame_mtx);
    std::lock_guard<std::mutex> blk(st->backend_mtx);
    std::lock_guard<std::mutex> ilk(st->imu_mtx);
    std::lock_guard<std::mutex> slk(st->state_mtx);
    st->backend_queue.clear();
    st->loop_closer.reset();
    st->est.reset();
    st->initialized = false;
    st->state_history.clear();
    st->landmarks_world_xyz.clear();
  }
  delete st;
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioFeedImu(
    JNIEnv *, jclass, jlong h, jfloat ax, jfloat ay, jfloat az,
    jfloat gx, jfloat gy, jfloat gz, jdouble ts) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !std::isfinite(ts)) return;
  if (!std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(az) ||
      !std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz)) return;
  {
    std::lock_guard<std::mutex> lk(st->imu_mtx);
    if (!st->est || !(ts > st->last_imu_ts)) return;
    Eigen::Vector3d acc(ax, ay, az);
    Eigen::Vector3d gyr(gx, gy, gz);
    // Do NOT accumulate live IMU into st->est while headless ZUPT replay is solving, so st->est
    // never faces a multi-second IMU backlog when solving ends (SolveGuard resets st->est cleanly).
    if (!st->tune_solving.load(std::memory_order_acquire)) {
      st->est->inputIMU(ts, acc, gyr);
    }
    st->last_imu_ts = ts;
    st->recent_imu.push_back(ImuSample{ts, acc, gyr});
    while (st->recent_imu.size() > 600) st->recent_imu.pop_front();
    if (st->tune_recording.load(std::memory_order_relaxed)) {
      std::lock_guard<std::mutex> tlk(st->tune_mtx);
      if (st->tune_recording.load(std::memory_order_relaxed) && st->tune_imu.size() < 40000) {
        st->tune_imu.push_back(ImuSample{ts, acc, gyr});
      }
    }
  }
  st->imu_ready.notify_all();
}

static jboolean feedFrameInternal(
    JNIEnv *env, jlong h, jbyteArray gray0J, jbyteArray gray1J,
    jdouble ts, jdouble cam1DtSec,
    jdouble cam0FxScale, jdouble cam0FyScale, jdouble cam0DCxPx, jdouble cam0DCyPx,
    jdouble cam1FxScale, jdouble cam1FyScale, jdouble cam1DCxPx, jdouble cam1DCyPx,
    jdouble cam0ReadoutSec, jdouble cam1ReadoutSec,
    jfloatArray kpJ, jfloatArray descJ, jfloatArray covJ) {
  thread_local bool t_vis_pinned = false;
  if (!t_vis_pinned) {
    t_vis_pinned = true;
    // Dedicated PRIME core (e.g. Fold5 cpu7 Cortex-X3 @ 3.36 GHz): zero CFS preemption against
    // es-proc + 3-thread Rayon laser / vio-stereo on BIG (cpu3..6) and Ceres on LITTLE (cpu0..2).
    supervins::pinCurrentThreadToCluster(supervins::CpuCluster::PRIME, "vio-vis", -8);
  }
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !std::isfinite(ts)) return JNI_FALSE;
  if (!gray0J) return JNI_FALSE;
  const jsize g0Len = env->GetArrayLength(gray0J);
  int g0W = 0, g0H = 0;
  if (g0Len == PYR_W * PYR_H) {
    g0W = PYR_W; g0H = PYR_H;
  } else if (g0Len == CAM_W * CAM_H) {
    g0W = CAM_W; g0H = CAM_H;
  } else {
    return JNI_FALSE;
  }
  int g1W = 0, g1H = 0;
  if (gray1J != nullptr) {
    const jsize g1Len = env->GetArrayLength(gray1J);
    if (g1Len == PYR_W * PYR_H) {
      g1W = PYR_W; g1H = PYR_H;
    } else if (g1Len == CAM_W * CAM_H) {
      g1W = CAM_W; g1H = CAM_H;
    }
  }
  const bool haveGray1 = (g1W > 0 && g1H > 0);
  const double cam0_ro = (std::isfinite(cam0ReadoutSec) && cam0ReadoutSec > 1e-5 && cam0ReadoutSec <= 0.060)
                             ? cam0ReadoutSec : 0.0;
  const double cam1_ro = (std::isfinite(cam1ReadoutSec) && cam1ReadoutSec > 1e-5 && cam1ReadoutSec <= 0.060)
                             ? cam1ReadoutSec : 0.0;

  const jsize kp_len = env->GetArrayLength(kpJ);
  const jsize desc_len = env->GetArrayLength(descJ);
  const int n = kp_len / 2;
  if (kp_len % 2 != 0 || desc_len % DESC_DIM != 0 || desc_len / DESC_DIM != n) return JNI_FALSE;

  try {
    std::lock_guard<std::mutex> flk(st->frame_mtx);
    auto cancelMatchingPrecompute = [&]() {
      std::lock_guard<std::mutex> slk(st->stereo_mtx);
      if (st->stereo_pre_ts == ts && st->stereo_req_pending) {
        st->stereo_cancel.store(true, std::memory_order_release);
      }
    };
    if (st->pending_frontend_reset.exchange(false, std::memory_order_acq_rel)) {
      supervins::CameraModel cam;
      cam.fx = st->cfg.fx; cam.fy = st->cfg.fy; cam.cx = st->cfg.cx; cam.cy = st->cfg.cy;
      cam.k1 = st->cfg.k1; cam.k2 = st->cfg.k2; cam.p1 = st->cfg.p1; cam.p2 = st->cfg.p2;
      cam.width = st->cfg.width; cam.height = st->cfg.height;
      st->frontend.reset(cam);
      st->prev_cam1_un.clear();
      st->prev_cam1_ts = -1.0;
      st->last_cam_ts = -1.0;
    }
    if (st->shutting_down.load(std::memory_order_relaxed) ||
        st->tune_solving.load(std::memory_order_acquire) ||
        !st->est || !(ts > st->last_cam_ts)) {
      cancelMatchingPrecompute();
      return JNI_FALSE;
    }
    const uint32_t frame_epoch = st->reboot_epoch_.load(std::memory_order_acquire);

    bool is_init_now = false;
    double td_now = 0.0;
    Eigen::Vector3d bg_now = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_WI_now = Eigen::Matrix3d::Identity();
    Eigen::Vector3d v_IinW_now = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_IC_now = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_IC_now = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_IC1_now = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_IC1_now = Eigen::Vector3d::Zero();
    std::map<int, Eigen::Vector3d> predicted_pts;
    {
      std::lock_guard<std::mutex> slk(st->state_mtx);
      is_init_now = st->initialized;
      td_now = st->current_td;
      bg_now = st->bg;
      R_WI_now = st->R_WI;
      v_IinW_now = st->v_IinW;
      R_IC_now = st->R_IC;
      t_IC_now = st->t_IC;
      R_IC1_now = st->R_IC1;
      t_IC1_now = st->t_IC1;
      predicted_pts = st->predicted_pts_snapshot;
    }
    const double target_imu_ts = ts + td_now;

    // Wait briefly for 480 Hz IMU thread to bracket ts + td (releasing imu_mtx while waiting).
    bool covered = false;
    Eigen::Vector3d gyr_at_frame = bg_now;
    bool have_gyr = false;
    {
      std::unique_lock<std::mutex> ilk(st->imu_mtx);
      covered = st->imu_ready.wait_for(ilk, std::chrono::milliseconds(18), [&] {
        return st->shutting_down.load(std::memory_order_relaxed) || st->last_imu_ts >= target_imu_ts;
      });
      covered = !st->shutting_down.load(std::memory_order_relaxed) && st->last_imu_ts >= target_imu_ts;
      if (covered && !st->recent_imu.empty()) {
        double best_dt = 1e9;
        for (auto it = st->recent_imu.rbegin(); it != st->recent_imu.rend(); ++it) {
          const double adt = std::fabs(it->ts - target_imu_ts);
          if (adt < best_dt) {
            best_dt = adt;
            gyr_at_frame = it->gyr;
            have_gyr = true;
          } else if (it->ts < target_imu_ts - 0.025) {
            break;
          }
        }
      }
    }
    if (!covered) {
      cancelMatchingPrecompute();
      if (++st->skipped_imu_frames % 60 == 1) {
        __android_log_print(ANDROID_LOG_WARN, VTAG,
                            "Skipped SuperVINS frame: waiting for IMU to cover ts+td (total=%u, td=%.4fs)",
                            st->skipped_imu_frames, td_now);
      }
      return JNI_FALSE;
    }

    const Eigen::Vector3d omega_imu = have_gyr ? Eigen::Vector3d(gyr_at_frame - bg_now) : Eigen::Vector3d::Zero();
    const bool run_stereo = st->stereo_active && st->stereo_rect_ready && haveGray1 &&
                            st->stereo_thread.joinable() && omega_imu.allFinite() && omega_imu.norm() < 2.2;

    cv::Mat gray0(g0H, g0W, CV_8UC1);
    std::vector<float> kp(kp_len), desc(desc_len);
    std::vector<float> cov;
    const bool haveCov = (covJ != nullptr && n > 0 && env->GetArrayLength(covJ) == n * 3);
    if (haveCov) cov.resize((size_t)n * 3);
    env->GetByteArrayRegion(gray0J, 0, g0W * g0H, reinterpret_cast<jbyte *>(gray0.data));
    if (env->ExceptionCheck()) {
      cancelMatchingPrecompute();
      return JNI_FALSE;
    }
    if (n > 0) {
      env->GetFloatArrayRegion(kpJ, 0, kp_len, kp.data());
      if (env->ExceptionCheck()) {
        cancelMatchingPrecompute();
        return JNI_FALSE;
      }
      env->GetFloatArrayRegion(descJ, 0, desc_len, desc.data());
      if (env->ExceptionCheck()) {
        cancelMatchingPrecompute();
        return JNI_FALSE;
      }
      if (haveCov) {
        env->GetFloatArrayRegion(covJ, 0, n * 3, cov.data());
        if (env->ExceptionCheck()) {
          cancelMatchingPrecompute();
          return JNI_FALSE;
        }
      }
    }

    // Reuse precomputed cam0 pyramid + stereo rectification/pyramids kicked during RaCo-C's ~18 ms
    // HTP wait on BIG_POOL (skipping redundant 691 KB gray1J JNI copy when precomputed_ok!);
    // otherwise copy gray1J only if needed and kick stereo_thread now as fallback.
    bool stereo_kicked = false;
    if (st->stereo_thread.joinable()) {
      bool need_fallback_kick = false;
      {
        std::unique_lock<std::mutex> slk(st->stereo_mtx);
        const bool precomputed_ok =
            (st->stereo_pre_ts == ts) &&
            (st->stereo_req_pending || st->stereo_req_done) &&
            (!run_stereo || st->stereo_pre_has_cam1);
        if (precomputed_ok) {
          if (!run_stereo && st->stereo_pre_has_cam1 && st->stereo_req_pending) {
            // Fast rotation or mono fallback: cancel unnecessary Stage-2 stereo pyramid work early.
            st->stereo_cancel.store(true, std::memory_order_release);
          }
          stereo_kicked = true;
        } else {
          need_fallback_kick = true;
          if (st->stereo_req_pending) {
            st->stereo_cancel.store(true, std::memory_order_release);
          }
        }
      }
      if (need_fallback_kick) {
        cv::Mat gray1;
        if (run_stereo) {
          gray1.create(g1H, g1W, CV_8UC1);
          env->GetByteArrayRegion(gray1J, 0, g1W * g1H, reinterpret_cast<jbyte *>(gray1.data));
          if (env->ExceptionCheck()) return JNI_FALSE;
        }
        std::unique_lock<std::mutex> slk(st->stereo_mtx);
        st->stereo_cv.wait(slk, [&] {
          return !st->stereo_req_pending || st->shutting_down.load(std::memory_order_relaxed);
        });
        if (!st->shutting_down.load(std::memory_order_relaxed)) {
          st->stereo_cancel.store(false, std::memory_order_release);
          st->stereo_in0 = gray0;
          st->stereo_in1 = run_stereo ? gray1 : cv::Mat();
          st->stereo_pre_ts = ts;
          st->stereo_pre_has_cam1 = run_stereo;
          st->cam0_pyr.clear();
          st->cam0_pyr_done = false;
          st->stereo_req_pending = true;
          st->stereo_req_done = false;
          stereo_kicked = true;
          slk.unlock();
          st->stereo_cv.notify_one();
        }
      }
    }

    // Destructor-backed RAII guard ensures stereo_thread always finishes before gray0/gray1 go out
    // of scope or the next frame overwrites stereo_in0/1, even if trackFrame() throws (RT-P2-10).
    struct StereoPrepGuard {
      VioState *st;
      bool &kicked;
      void await(std::vector<cv::Mat> *out_pyr0, std::vector<cv::Mat> *out_pyr1, int *out_levels = nullptr) {
        if (!kicked) return;
        kicked = false;
        if (!out_pyr0 && !out_pyr1) {
          st->stereo_cancel.store(true, std::memory_order_release);
        }
        std::unique_lock<std::mutex> slk(st->stereo_mtx);
        st->stereo_cv.wait(slk, [&] {
          return st->stereo_req_done || st->shutting_down.load(std::memory_order_relaxed);
        });
        st->cam0_pyr.clear();
        st->cam0_pyr_done = false;
        if (out_pyr0) *out_pyr0 = std::move(st->stereo_pyr0);
        else st->stereo_pyr0.clear();
        if (out_pyr1) *out_pyr1 = std::move(st->stereo_pyr1);
        else st->stereo_pyr1.clear();
        if (out_levels) *out_levels = st->stereo_pyr_levels;
        st->stereo_req_done = false;
        st->stereo_pre_ts = -1.0;
        st->stereo_pre_has_cam1 = false;
      }
      ~StereoPrepGuard() { await(nullptr, nullptr); }
    } stereoPrepGuard{st, stereo_kicked};

    auto awaitCam0Pyr = [&](std::vector<cv::Mat> &out_pyr) -> bool {
      if (!stereo_kicked) return false;
      std::unique_lock<std::mutex> slk(st->stereo_mtx);
      st->stereo_cv.wait(slk, [&] {
        return st->cam0_pyr_done || st->shutting_down.load(std::memory_order_relaxed);
      });
      if (st->shutting_down.load(std::memory_order_relaxed) || !st->cam0_pyr_done || st->cam0_pyr.empty()) {
        return false;
      }
      out_pyr = std::move(st->cam0_pyr);
      st->cam0_pyr_done = false;
      return true;
    };

    // Compute median scene depth & camera-frame twist for newly born rolling-shutter velocities
    // and close-range stereo PyrLK seeding.
    double med_depth_m = 0.45;
    if (!predicted_pts.empty()) {
      std::vector<double> zs;
      zs.reserve(predicted_pts.size());
      for (const auto &pkv : predicted_pts) {
        if (pkv.second.allFinite() && pkv.second.z() >= 0.12 && pkv.second.z() <= 2.50) {
          zs.push_back(pkv.second.z());
        }
      }
      if (zs.size() >= 5) {
        std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end());
        med_depth_m = std::clamp(zs[zs.size() / 2], 0.15, 2.20);
      }
    }
    const Eigen::Vector3d omega_cam0 = (have_gyr && omega_imu.allFinite())
                                           ? Eigen::Vector3d(R_IC_now.transpose() * omega_imu)
                                           : Eigen::Vector3d::Zero();
    Eigen::Vector3d vel_cam0 = Eigen::Vector3d::Zero();
    bool have_vel_cam0 = false;
    if (is_init_now && R_WI_now.allFinite() && v_IinW_now.allFinite() && omega_imu.allFinite()) {
      const Eigen::Vector3d v_c0_W = v_IinW_now + R_WI_now * omega_imu.cross(t_IC_now);
      vel_cam0 = R_IC_now.transpose() * (R_WI_now.transpose() * v_c0_W);
      have_vel_cam0 = vel_cam0.allFinite();
    }

    const double stCam0FxSc = (std::isfinite(cam0FxScale) && cam0FxScale >= 0.90 && cam0FxScale <= 1.10) ? cam0FxScale : 1.0;
    const double stCam0FySc = (std::isfinite(cam0FyScale) && cam0FyScale >= 0.90 && cam0FyScale <= 1.10) ? cam0FyScale : 1.0;
    const double stCam0Dcx = (std::isfinite(cam0DCxPx) && std::fabs(cam0DCxPx) <= 20.0) ? cam0DCxPx : 0.0;
    const double stCam0Dcy = (std::isfinite(cam0DCyPx) && std::fabs(cam0DCyPx) <= 20.0) ? cam0DCyPx : 0.0;
    const bool has_cam0_focus_corr =
        (std::fabs(stCam0FxSc - 1.0) > 1e-5 || std::fabs(stCam0FySc - 1.0) > 1e-5 ||
         std::fabs(stCam0Dcx) > 1e-3 || std::fabs(stCam0Dcy) > 1e-3);
    st->frontend.setFrameCameraCorrection(stCam0FxSc, stCam0FySc, stCam0Dcx, stCam0Dcy);

    const auto t_track0 = std::chrono::steady_clock::now();
    // Track RaCo-C / XFeat features on cam0 with LightGlue + 960x720 seeded PyrLK + PoseLib + 2x2 covs.
    auto packet = st->frontend.trackFrame(
        ts, gray0, kp.data(), desc.data(), n, predicted_pts,
        haveCov ? cov.data() : nullptr, awaitCam0Pyr,
        have_gyr ? &omega_cam0 : nullptr,
        have_vel_cam0 ? &vel_cam0 : nullptr,
        med_depth_m);
    const double track_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_track0).count();
    if (packet.empty()) {
      stereoPrepGuard.await(nullptr, nullptr);
      return JNI_FALSE;
    }

    // Track newly born feature IDs (age == 1) so matched stereo obs0/obs1 share exact stereo depth_m
    // velocity instead of mixing med_depth_m (obs0) vs stereo depth_m (obs1) under rolling shutter.
    std::unordered_set<int> new_born_ids;
    {
      const auto &pids = st->frontend.prevIds();
      const auto &pages = st->frontend.prevAge();
      const size_t pn = std::min(pids.size(), pages.size());
      for (size_t pi = 0; pi < pn; ++pi) {
        if (pages[pi] <= 1) new_born_ids.insert(pids[pi]);
      }
    }

    // True paired-image 960x720 Stereo + IMU matching with per-row rolling-shutter sync.
    const auto t_st0 = std::chrono::steady_clock::now();
    int stereoObs = 0;
    int stFov = 0, stVel = 0, stFb = 0, stEpi = 0, stDep = 0;
    const double max_epi_px = std::clamp(static_cast<double>(st->stereo_epi_px.load(std::memory_order_relaxed)), 1.0, 8.0);
    double stEpiMed = 0.0;
    bool stHasEpiMed = false;
    const double stCam1FxSc = (std::isfinite(cam1FxScale) && cam1FxScale >= 0.90 && cam1FxScale <= 1.10) ? cam1FxScale : 1.0;
    const double stCam1FySc = (std::isfinite(cam1FyScale) && cam1FyScale >= 0.90 && cam1FyScale <= 1.10) ? cam1FyScale : 1.0;
    const double stCam1Dcx = (std::isfinite(cam1DCxPx) && std::fabs(cam1DCxPx) <= 20.0) ? cam1DCxPx : 0.0;
    const double stCam1Dcy = (std::isfinite(cam1DCyPx) && std::fabs(cam1DCyPx) <= 20.0) ? cam1DCyPx : 0.0;
    const bool stOmegaSkip = st->stereo_active && st->stereo_rect_ready && haveGray1 && !run_stereo;
    std::unordered_map<int, Eigen::Vector2d> next_cam1_un;
    if (st->stereo_active && st->stereo_rect_ready && haveGray1) {
      if (run_stereo) {
        std::vector<cv::Mat> pyr0, pyr1;
        int pyr_levels = STEREO_LK_DEFAULT_LEVELS;
        stereoPrepGuard.await(&pyr0, &pyr1, &pyr_levels);

        const Eigen::Vector3d omega_cam1 = R_IC1_now.transpose() * omega_imu;
        const Eigen::Vector3d omega_r1 = st->R_r1_c1 * omega_cam1;
        const double raw_cam1_dt = (std::isfinite(cam1DtSec) ? cam1DtSec : 0.0) + st->inter_cam_dt_sec;
        const double eff_inter_cam_dt = std::clamp(raw_cam1_dt, -0.05, 0.05);
        const Eigen::Matrix3d R_c1_r1 = st->R_r1_c1.transpose();

        // Camera-1 linear velocity in cam1 and rectified r1 frames for per-feature async + rolling-shutter
        // translation compensation (on a 14.92 mm baseline, even 4 ms of cross-camera row skew shifts
        // cam1 by 0.6 mm = 4% depth bias unless undone per feature!).
        Eigen::Vector3d v_c1_local = Eigen::Vector3d::Zero();
        Eigen::Vector3d v_r1_local = Eigen::Vector3d::Zero();
        bool have_vel_c1 = false;
        const double phys_B = (t_IC_now - t_IC1_now).norm();
        if (is_init_now && R_WI_now.allFinite() && v_IinW_now.allFinite()) {
          const Eigen::Vector3d v_c1_W = v_IinW_now + R_WI_now * omega_imu.cross(t_IC1_now);
          v_c1_local = R_IC1_now.transpose() * (R_WI_now.transpose() * v_c1_W);
          v_r1_local = st->R_r1_c1 * v_c1_local;
          if (v_c1_local.allFinite() && v_r1_local.allFinite()) {
            have_vel_c1 = true;
          } else {
            v_c1_local.setZero();
            v_r1_local.setZero();
          }
        }

        std::vector<int> cand_ids;
        std::vector<double> cand_dt_row0;
        std::vector<double> cand_x0_r_true;
        std::vector<double> cand_y0_r_true;
        std::vector<double> cand_u0_true;
        std::vector<double> cand_v0_true;
        std::vector<cv::Point2f> pts_r0;
        std::vector<cv::Point2f> pts_r1;
        std::vector<cv::Point2f> pts_r1_seed;
        cand_ids.reserve(packet.size());
        cand_dt_row0.reserve(packet.size());
        cand_x0_r_true.reserve(packet.size());
        cand_y0_r_true.reserve(packet.size());
        cand_u0_true.reserve(packet.size());
        cand_v0_true.reserve(packet.size());
        pts_r0.reserve(packet.size());
        pts_r1.reserve(packet.size());
        pts_r1_seed.reserve(packet.size());

        // Static cam0 calibration matching precomputed `rect_map0_xy` so PyrLK samples the exact
        // corner pixel inside static-remapped `pyr0` while disparity/epipolar uses the true K0(D) ray.
        const supervins::CameraModel cam0_static = makeCam0Model(st->cfg);

        // Compute median rectified scene depth from active Ceres landmarks.
        double med_rect_depth_m = med_depth_m;
        if (!predicted_pts.empty()) {
          std::vector<double> zs;
          zs.reserve(predicted_pts.size());
          for (const auto &pkv : predicted_pts) {
            const Eigen::Vector3d pr = st->R_r0_c0 * pkv.second;
            if (pr.allFinite() && pr.z() >= 0.12 && pr.z() <= 2.50) {
              zs.push_back(pr.z());
            }
          }
          if (zs.size() >= 5) {
            std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end());
            med_rect_depth_m = std::clamp(zs[zs.size() / 2], 0.15, 2.20);
          }
        }
        const double Tx_seed = st->rect_p1_tx / st->rect_fx;
        const double Ty_seed = st->rect_p1_ty / st->rect_fy;

        const bool have_mask = !st->rect_overlap_mask.empty();
        for (const auto &kv : packet) {
          if (kv.second.empty()) continue;
          const auto &obs0 = kv.second[0].second;
          const Eigen::Vector3d ray0(obs0[0], obs0[1], 1.0);
          const Eigen::Vector3d p_r0 = st->R_r0_c0 * ray0;
          if (p_r0.z() <= 0.1) continue;
          const double inv_zr0 = 1.0 / p_r0.z();
          const double xr0 = p_r0.x() * inv_zr0;
          const double yr0 = p_r0.y() * inv_zr0;
          const double u0_true = st->rect_fx * xr0 + st->rect_cx;
          const double v0_true = st->rect_fy * yr0 + st->rect_cy;

          double u0_img = u0_true;
          double v0_img = v0_true;
          if (has_cam0_focus_corr) {
            const Eigen::Vector2d un0_s = cam0_static.undistort(obs0[3], obs0[4]);
            const Eigen::Vector3d p_r0_s = st->R_r0_c0 * Eigen::Vector3d(un0_s.x(), un0_s.y(), 1.0);
            if (!p_r0_s.allFinite() || p_r0_s.z() <= 0.1) continue;
            u0_img = st->rect_fx * (p_r0_s.x() / p_r0_s.z()) + st->rect_cx;
            v0_img = st->rect_fy * (p_r0_s.y() / p_r0_s.z()) + st->rect_cy;
          }
          if (!std::isfinite(u0_img) || !std::isfinite(v0_img) ||
              !std::isfinite(u0_true) || !std::isfinite(v0_true) ||
              u0_img < 12.0 || u0_img > PYR_W - 13.0 || v0_img < 12.0 || v0_img > PYR_H - 13.0) {
            continue;
          }

          // Per-row cam0 exposure time offset relative to cam0 center row.
          const double v0_frac = std::clamp(obs0[4] / static_cast<double>(CAM_H), 0.0, 1.0);
          const double dt_row0 = (v0_frac - 0.5) * cam0_ro;

          // Per-landmark 3D depth seed from Ceres (or median scene depth for newly born tracks).
          double z_seed = med_rect_depth_m;
          auto it_p = predicted_pts.find(kv.first);
          if (it_p != predicted_pts.end()) {
            const Eigen::Vector3d pr_pred = st->R_r0_c0 * it_p->second;
            if (pr_pred.allFinite() && pr_pred.z() >= 0.12 && pr_pred.z() <= 2.50) {
              z_seed = pr_pred.z();
            }
          }
          const Eigen::Vector3d p_r0_3d(xr0 * z_seed, yr0 * z_seed, z_seed);
          const Eigen::Vector3d p_r1_rough = p_r0_3d + Eigen::Vector3d(Tx_seed, Ty_seed, 0.0);
          double dt10_seed = eff_inter_cam_dt - dt_row0;
          if (cam1_ro > 0.0 && st->cam1_fy0 > 10.0) {
            const Eigen::Vector3d pc1_seed = R_c1_r1 * p_r1_rough;
            if (pc1_seed.allFinite() && pc1_seed.z() > 0.08) {
              const double v1_seed_frac = std::clamp(
                  (st->cam1_fy0 * (pc1_seed.y() / pc1_seed.z()) + st->cam1_cy0) / static_cast<double>(CAM_H),
                  0.0, 1.0);
              dt10_seed += (v1_seed_frac - 0.5) * cam1_ro;
            }
          }
          dt10_seed = std::clamp(dt10_seed, -0.06, 0.06);
          const Eigen::Vector3d dp_r1_seed = v_r1_local * dt10_seed;
          if (have_vel_c1 && phys_B > 1e-4 && dp_r1_seed.norm() > 0.28 * phys_B) {
            if (!have_mask || st->rect_overlap_mask.at<uchar>((int)v0_img, (int)u0_img)) {
              stFov++;
              stVel++;
            }
            continue;
          }
          const Eigen::Vector3d p_r1_sync = p_r1_rough - dp_r1_seed;
          const Eigen::Vector3d p_guess = expSO3(-omega_r1 * dt10_seed) * p_r1_sync;
          double ug = u0_true, vg = v0_true;
          if (p_guess.allFinite() && p_guess.z() > 0.08) {
            const double tu = st->rect_fx * (p_guess.x() / p_guess.z()) + st->rect_cx;
            const double tv = st->rect_fy * (p_guess.y() / p_guess.z()) + st->rect_cy;
            if (std::isfinite(tu) && std::isfinite(tv) &&
                tu >= 6.0 && tu <= PYR_W - 7.0 && tv >= 6.0 && tv <= PYR_H - 7.0) {
              ug = tu;
              vg = tv;
            }
          }
          if (have_mask && !st->rect_overlap_mask.at<uchar>((int)vg, (int)ug)) {
            continue;
          }
          stFov++;
          cand_ids.push_back(kv.first);
          cand_dt_row0.push_back(dt_row0);
          cand_x0_r_true.push_back(xr0);
          cand_y0_r_true.push_back(yr0);
          cand_u0_true.push_back(u0_true);
          cand_v0_true.push_back(v0_true);
          pts_r0.emplace_back((float)u0_img, (float)v0_img);
          pts_r1.emplace_back((float)ug, (float)vg);
          pts_r1_seed.emplace_back((float)ug, (float)vg);
        }

        if (!pts_r0.empty() && !pyr0.empty() && !pyr1.empty()) {
          const int avail_lvl = std::max(0, static_cast<int>(std::min(pyr0.size(), pyr1.size())) / 2 - 1);
          const int lk_lvl = std::clamp(std::min(pyr_levels, avail_lvl), 0, 4);
          std::vector<uchar> st_fwd, st_bwd;
          std::vector<float> err_fwd, err_bwd;
          const auto term = cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 20, 0.02);
          supervins::parallelCalcOpticalFlowPyrLK(
              pyr0, pyr1, pts_r0, pts_r1, st_fwd, err_fwd,
              cv::Size(STEREO_LK_WIN, STEREO_LK_WIN), lk_lvl, term,
              cv::OPTFLOW_USE_INITIAL_FLOW);

          const double dt_frame = (st->prev_cam1_ts > 0.0) ? (ts - st->prev_cam1_ts) : 0.0;
          const bool valid_dt = (dt_frame > 1e-4 && dt_frame < 0.5);
          const double p1_t = st->rect_horizontal ? st->rect_p1_tx : st->rect_p1_ty;
          const double Tx = st->rect_p1_tx / st->rect_fx;
          const double Ty = st->rect_p1_ty / st->rect_fy;

          // Exact per-frame focus-breathing + VCM principal-point correction for autofocus cam1 (Wide):
          // transforms rays unrectified under static K1_ref to exact current-focus K1(D) with zero map rebuild.
          const double fx_sc = stCam1FxSc;
          const double fy_sc = stCam1FySc;
          const double dcx = stCam1Dcx;
          const double dcy = stCam1Dcy;
          const bool has_cam1_focus_corr =
              st->cam1_fx0 > 10.0 && st->cam1_fy0 > 10.0 &&
              (std::fabs(fx_sc - 1.0) > 1e-5 || std::fabs(fy_sc - 1.0) > 1e-5 ||
               std::fabs(dcx) > 1e-3 || std::fabs(dcy) > 1e-3);
          const double inv_fx_sc = 1.0 / fx_sc;
          const double inv_fy_sc = 1.0 / fy_sc;
          const double dcx_norm = has_cam1_focus_corr ? (dcx / st->cam1_fx0) : 0.0;
          const double dcy_norm = has_cam1_focus_corr ? (dcy / st->cam1_fy0) : 0.0;

          // Bit-exact forward geometric pre-filter BEFORE backward Stereo PyrLK:
          // All checks below depend strictly on forward `pts_r1[k]` (not backward `pts_r0_back`),
          // so rejecting forward-failed / out-of-bounds / bad-depth / off-epipolar points before
          // backward PyrLK skips ~55-65% of backward LK work while keeping the accepted stereo
          // set and every single coordinate 100% bit-for-bit identical!
          struct StereoFwdSurvivor {
            size_t k;
            double depth_m;
            double epi_signed;
            double u1_sync;
            double v1_sync;
            double xn1;
            double yn1;
          };
          std::vector<StereoFwdSurvivor> fwd_pass;
          std::vector<cv::Point2f> bwd_pts_r1;
          std::vector<cv::Point2f> bwd_pts_r0_back;
          fwd_pass.reserve(cand_ids.size());
          bwd_pts_r1.reserve(cand_ids.size());
          bwd_pts_r0_back.reserve(cand_ids.size());

          for (size_t k = 0; k < cand_ids.size(); ++k) {
            if (!st_fwd[k]) { stFb++; continue; }
            const cv::Point2f &p1 = pts_r1[k];
            if (!std::isfinite(p1.x) || !std::isfinite(p1.y) ||
                p1.x < 6.0f || p1.x > PYR_W - 7.0f || p1.y < 6.0f || p1.y > PYR_H - 7.0f) {
              stFb++;
              continue;
            }
            if (have_mask && !st->rect_overlap_mask.at<uchar>((int)p1.y, (int)p1.x)) {
              stFb++;
              continue;
            }

            Eigen::Vector3d ray_r1(
                ((double)p1.x - st->rect_cx) / st->rect_fx,
                ((double)p1.y - st->rect_cy) / st->rect_fy,
                1.0);
            const Eigen::Vector3d pc1_ref = R_c1_r1 * ray_r1;
            if (!pc1_ref.allFinite() || pc1_ref.z() <= 0.1) { stDep++; continue; }
            const double inv_z_ref = 1.0 / pc1_ref.z();

            // Exact per-feature cross-camera time delta (inter-cam offset + cam1 row - cam0 row).
            double dt_row1 = 0.0;
            if (cam1_ro > 0.0 && st->cam1_fy0 > 10.0) {
              const double v1_frac = std::clamp(
                  (st->cam1_fy0 * (pc1_ref.y() * inv_z_ref) + st->cam1_cy0) / static_cast<double>(CAM_H),
                  0.0, 1.0);
              dt_row1 = (v1_frac - 0.5) * cam1_ro;
            }
            const double dt10 = std::clamp(eff_inter_cam_dt + dt_row1 - cand_dt_row0[k], -0.06, 0.06);
            const Eigen::Vector3d dp_r1 = v_r1_local * dt10;
            if (have_vel_c1 && phys_B > 1e-4 && dp_r1.norm() > 0.25 * phys_B) {
              stVel++;
              continue;
            }

            if (has_cam1_focus_corr) {
              const double x_true = (pc1_ref.x() * inv_z_ref - dcx_norm) * inv_fx_sc;
              const double y_true = (pc1_ref.y() * inv_z_ref - dcy_norm) * inv_fy_sc;
              ray_r1 = st->R_r1_c1 * Eigen::Vector3d(x_true, y_true, 1.0);
              if (!ray_r1.allFinite() || ray_r1.z() <= 0.1) { stDep++; continue; }
            }
            const Eigen::Vector3d ray_r1_sync = expSO3(omega_r1 * dt10) * ray_r1;
            if (!ray_r1_sync.allFinite() || ray_r1_sync.z() <= 0.1) { stDep++; continue; }
            const double x0_r = cand_x0_r_true[k];
            const double y0_r = cand_y0_r_true[k];
            const double u0_t = cand_u0_true[k];
            const double v0_t = cand_v0_true[k];
            const double x1_obs = ray_r1_sync.x() / ray_r1_sync.z();
            const double y1_obs = ray_r1_sync.y() / ray_r1_sync.z();

            // Exact asynchronous + per-row rolling-shutter stereo depth & synthetic t_obs0 ray:
            //   x1_obs = (X + Tx - dp_r1.x) / (Z - dp_r1.z)
            //   => Z = ((Tx - dp_r1.x) + x1_obs * dp_r1.z) / (x1_obs - x0_r)
            double depth_m = -1.0;
            if (st->rect_horizontal) {
              const double dx_obs = x1_obs - x0_r;
              const double bx_eff = (Tx - dp_r1.x()) + x1_obs * dp_r1.z();
              if (dx_obs * bx_eff <= 0.0 || std::fabs(dx_obs * st->rect_fx) < 3.0) { stDep++; continue; }
              depth_m = bx_eff / dx_obs;
            } else {
              const double dy_obs = y1_obs - y0_r;
              const double by_eff = (Ty - dp_r1.y()) + y1_obs * dp_r1.z();
              if (dy_obs * by_eff <= 0.0 || std::fabs(dy_obs * st->rect_fy) < 3.0) { stDep++; continue; }
              depth_m = by_eff / dy_obs;
            }
            if (!std::isfinite(depth_m) || depth_m < 0.10 || depth_m > 2.20 ||
                depth_m <= dp_r1.z() + 0.05) {
              stDep++;
              continue;
            }
            const double z1_t1 = depth_m - dp_r1.z();
            const Eigen::Vector3d ray_r1_sim(
                (x1_obs * z1_t1 + dp_r1.x()) / depth_m,
                (y1_obs * z1_t1 + dp_r1.y()) / depth_m,
                1.0);
            const double u1_sync = st->rect_fx * ray_r1_sim.x() + st->rect_cx;
            const double v1_sync = st->rect_fy * ray_r1_sim.y() + st->rect_cy;

            const double epi_signed = st->rect_horizontal ? (v1_sync - v0_t)
                                                          : (u1_sync - u0_t);
            if (std::fabs(epi_signed) > max_epi_px) { stEpi++; continue; }
            const double disp = st->rect_horizontal ? (u1_sync - u0_t)
                                                    : (v1_sync - v0_t);
            if (disp * p1_t <= 0.0 || std::fabs(disp) < 3.0) { stDep++; continue; }

            const Eigen::Vector3d p_c1 = R_c1_r1 * ray_r1_sim;
            if (!p_c1.allFinite() || p_c1.z() <= 0.1) continue;
            const double xn1 = p_c1.x() / p_c1.z();
            const double yn1 = p_c1.y() / p_c1.z();
            if (!std::isfinite(xn1) || !std::isfinite(yn1) || std::fabs(xn1) > 2.5 || std::fabs(yn1) > 2.5) {
              continue;
            }

            fwd_pass.push_back(StereoFwdSurvivor{k, depth_m, epi_signed, u1_sync, v1_sync, xn1, yn1});
            bwd_pts_r1.push_back(p1);
            // Seed backward stereo PyrLK by subtracting ONLY the predicted disparity shift (not
            // snapping to pts_r0), so large close-range disparities (>35 px at 960x720) pass FB
            // check while bogus forward jumps still start far from pts_r0 and fail FB verification.
            bwd_pts_r0_back.push_back(p1 - (pts_r1_seed[k] - pts_r0[k]));
          }

          std::vector<double> epi_signed_vals;
          epi_signed_vals.reserve(fwd_pass.size());
          const supervins::ObjectBox3D box3d_st = supervins::getGlobalObjectBox3D();
          bool have_pose_st = false;
          Eigen::Matrix3d R_WC_disp_st = Eigen::Matrix3d::Identity();
          Eigen::Vector3d p_CinW_disp_st = Eigen::Vector3d::Zero();
          std::vector<std::pair<int, int8_t>> stereo_gate_entries;
          if (box3d_st.active) {
            Eigen::Vector3d p_st;
            Eigen::Vector4d q_st;
            if (computePoseAndTwistAtFrame(st, ts, p_st, q_st, nullptr, nullptr, /*read_only=*/true)) {
              R_WC_disp_st = Eigen::Quaterniond(q_st(0), q_st(1), q_st(2), q_st(3)).toRotationMatrix();
              p_CinW_disp_st = p_st;
              have_pose_st = R_WC_disp_st.allFinite() && p_CinW_disp_st.allFinite();
              if (have_pose_st) stereo_gate_entries.reserve(fwd_pass.size());
            }
          }
          if (!bwd_pts_r1.empty()) {
            supervins::parallelCalcOpticalFlowPyrLK(
                pyr1, pyr0, bwd_pts_r1, bwd_pts_r0_back, st_bwd, err_bwd,
                cv::Size(STEREO_LK_WIN, STEREO_LK_WIN), lk_lvl, term,
                cv::OPTFLOW_USE_INITIAL_FLOW);

            for (size_t j = 0; j < fwd_pass.size(); ++j) {
              const auto &fp = fwd_pass[j];
              const size_t k = fp.k;
              if (!st_bwd[j]) { stFb++; continue; }
              const cv::Point2f &p0 = pts_r0[k];
              const cv::Point2f &pb = bwd_pts_r0_back[j];
              const float fbx = pb.x - p0.x;
              const float fby = pb.y - p0.y;
              // 0.85 px in 960x720 == 0.57 px in 640x480 (sharper than legacy 0.75 px @ 640x480).
              if (fbx * fbx + fby * fby > 0.85f * 0.85f) { stFb++; continue; }

              epi_signed_vals.push_back(fp.epi_signed);
              const double depth_m = fp.depth_m;
              const double xn1 = fp.xn1;
              const double yn1 = fp.yn1;
              const double x0_r = cand_x0_r_true[k];
              const double y0_r = cand_y0_r_true[k];

              const int fid = cand_ids[k];
              if (have_pose_st) {
                const Eigen::Vector3d p_c0_st =
                    st->R_r0_c0.transpose() * Eigen::Vector3d(x0_r * depth_m, y0_r * depth_m, depth_m);
                if (p_c0_st.allFinite() && p_c0_st.z() >= 0.08 && p_c0_st.z() <= 3.5) {
                  const Eigen::Vector3d p_w_st = R_WC_disp_st * p_c0_st + p_CinW_disp_st;
                  if (p_w_st.allFinite()) {
                    // Immediate frame-1 stereo 3D box classification (3 cm tolerance for 1-frame
                    // disparity noise; multi-view Ceres overrides with 1.5 cm once converged).
                    const bool in3d = box3d_st.containsWorld3D(p_w_st.x(), p_w_st.y(), p_w_st.z(), 0.030);
                    stereo_gate_entries.emplace_back(fid, in3d ? int8_t(1) : int8_t(-1));
                  }
                }
              }
              double vx1 = 0.0, vy1 = 0.0;
              bool got_vel1 = false;
              if (valid_dt) {
                auto pit = st->prev_cam1_un.find(fid);
                if (pit != st->prev_cam1_un.end()) {
                  vx1 = std::clamp((xn1 - pit->second.x()) / dt_frame, -5.0, 5.0);
                  vy1 = std::clamp((yn1 - pit->second.y()) / dt_frame, -5.0, 5.0);
                  got_vel1 = true;
                }
              }
              if (!got_vel1 && have_gyr && omega_cam1.allFinite()) {
                const double wx = omega_cam1.x(), wy = omega_cam1.y(), wz = omega_cam1.z();
                double vx = xn1 * yn1 * wx - (1.0 + xn1 * xn1) * wy + yn1 * wz;
                double vy = (1.0 + yn1 * yn1) * wx - xn1 * yn1 * wy - xn1 * wz;
                if (have_vel_c1) {
                  const double invZ = 1.0 / depth_m;
                  vx += (-v_c1_local.x() + xn1 * v_c1_local.z()) * invZ;
                  vy += (-v_c1_local.y() + yn1 * v_c1_local.z()) * invZ;
                }
                if (std::isfinite(vx) && std::isfinite(vy)) {
                  vx1 = std::clamp(vx, -5.0, 5.0);
                  vy1 = std::clamp(vy, -5.0, 5.0);
                }
              }
              // For newly born stereo features (age == 1), synchronize obs0 velocity using the exact
              // stereo depth instead of scene-median depth so obs0/obs1 rolling-shutter velocities match.
              if (new_born_ids.count(fid) > 0 && have_gyr && omega_cam0.allFinite()) {
                auto pit0 = packet.find(fid);
                if (pit0 != packet.end() && !pit0->second.empty() && pit0->second[0].first == 0) {
                  auto &obs0 = pit0->second[0].second;
                  const double xn0 = obs0(0), yn0 = obs0(1);
                  const Eigen::Vector3d p_c0_est = st->R_r0_c0.transpose() * Eigen::Vector3d(x0_r * depth_m, y0_r * depth_m, depth_m);
                  const double z0_m = (p_c0_est.allFinite() && p_c0_est.z() >= 0.08 && p_c0_est.z() <= 4.0) ? p_c0_est.z() : depth_m;
                  const double wx0 = omega_cam0.x(), wy0 = omega_cam0.y(), wz0 = omega_cam0.z();
                  double vx0 = xn0 * yn0 * wx0 - (1.0 + xn0 * xn0) * wy0 + yn0 * wz0;
                  double vy0 = (1.0 + yn0 * yn0) * wx0 - xn0 * yn0 * wy0 - xn0 * wz0;
                  if (have_vel_cam0) {
                    const double invZ0 = 1.0 / z0_m;
                    vx0 += (-vel_cam0.x() + xn0 * vel_cam0.z()) * invZ0;
                    vy0 += (-vel_cam0.y() + yn0 * vel_cam0.z()) * invZ0;
                  }
                  if (std::isfinite(vx0) && std::isfinite(vy0)) {
                    obs0(5) = std::clamp(vx0, -5.0, 5.0);
                    obs0(6) = std::clamp(vy0, -5.0, 5.0);
                  }
                }
              }
              next_cam1_un[fid] = Eigen::Vector2d(xn1, yn1);

              const double u1_canon = (fp.u1_sync + 0.5) / PYR_SCALE - 0.5;
              const double v1_canon = (fp.v1_sync + 0.5) / PYR_SCALE - 0.5;
              Eigen::Matrix<double, 10, 1> obs1;
              obs1 << xn1, yn1, 1.0, u1_canon, v1_canon, vx1, vy1, 0.0, 0.0, 0.0;
              packet[fid].emplace_back(1, obs1);
              stereoObs++;
            }
          }
          if (!epi_signed_vals.empty()) {
            const size_t mid = epi_signed_vals.size() / 2;
            std::nth_element(epi_signed_vals.begin(), epi_signed_vals.begin() + mid, epi_signed_vals.end());
            stEpiMed = epi_signed_vals[mid];
            stHasEpiMed = true;
          }
          if (have_pose_st) {
            supervins::updateStereoTrack3DGate(std::move(stereo_gate_entries), true);
          } else if (!box3d_st.active) {
            supervins::updateStereoTrack3DGate({}, false);
          }
        }
      }
      st->prev_cam1_un = std::move(next_cam1_un);
      st->prev_cam1_ts = ts;
      st->last_stereo_obs = stereoObs;
    } else if (st->stereo_active) {
      stereoPrepGuard.await(nullptr, nullptr);
      st->prev_cam1_un.clear();
      st->prev_cam1_ts = -1.0;
      st->last_stereo_obs = 0;
    }
    const double stereo_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_st0).count();

    st->last_cam_ts = ts;

    // Hand off the tracked feature packet + descriptors to the dedicated Ceres backend thread.
    // Bounded 1-slot queue overlaps frontend (HTP NPU + PyrLK) with backend (multi-threaded Ceres +
    // Marginalization) while preserving 100% of tracked frames with zero wasted NPU inferences.
    BackendJob job;
    job.ts = ts;
    job.cam0_readout_sec = cam0_ro;
    job.packet = std::move(packet);
    job.stereo_obs = stereoObs;
    job.st_fov = stFov;
    job.st_vel = stVel;
    job.st_fb = stFb;
    job.st_epi = stEpi;
    job.st_dep = stDep;
    job.st_epi_gate = max_epi_px;
    job.st_epi_med = stEpiMed;
    job.st_has_epi_med = stHasEpiMed;
    job.st_cam1_fx_sc = stCam1FxSc;
    job.st_cam1_dcx = stCam1Dcx;
    job.st_cam1_dcy = stCam1Dcy;
    job.cam0_fx_sc = stCam0FxSc;
    job.cam0_fy_sc = stCam0FySc;
    job.cam0_dcx = stCam0Dcx;
    job.cam0_dcy = stCam0Dcy;
    job.st_omega_skip = stOmegaSkip;
    job.tracked_cnt = st->frontend.lastTrackedCount();
    job.total_cnt = st->frontend.lastTotalCount();
    st->last_obj_track_count.store(st->frontend.lastObjCount(), std::memory_order_relaxed);
    st->last_total_track_count.store(st->frontend.lastTotalCount(), std::memory_order_relaxed);
    st->last_demoted_3d_count.store(st->frontend.lastDemoted3DCount(), std::memory_order_relaxed);
    job.track_ms = track_ms;
    job.stereo_ms = stereo_ms;
    job.vio_epoch = frame_epoch;
    if (is_init_now && (st->persistent_map || (st->loop_closer && st->loop_closer->isEnabled()))) {
      job.t_ids = st->frontend.prevIds();
      job.t_kp = st->frontend.prevKp();
      job.t_desc = st->frontend.prevDesc();
      job.t_cov = st->frontend.prevCov();
    }
    if (is_init_now && st->loop_closer && st->loop_closer->isEnabled()) {
      // Zero-copy shallow cv::Mat ref (~5 ns): gray0 is freshly allocated & never mutated after fill.
      job.gray0_hi = gray0;
    }
    job.raw_kp = std::move(kp);
    job.raw_desc = std::move(desc);
    job.raw_cov = std::move(cov);
    job.raw_n = n;

    {
      std::unique_lock<std::mutex> blk(st->backend_mtx);
      st->backend_space_cv.wait(blk, [&] {
        return st->backend_queue.empty() || st->shutting_down.load(std::memory_order_relaxed);
      });
      if (st->shutting_down.load(std::memory_order_relaxed)) return JNI_FALSE;
      st->backend_queue.push_back(std::move(job));
    }
    st->backend_cv.notify_one();
    return JNI_TRUE;
  } catch (const std::exception &e) {
    __android_log_print(ANDROID_LOG_ERROR, VTAG, "feedFrame exception: %s", e.what());
    return JNI_FALSE;
  }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioFeedFrame(
    JNIEnv *env, jclass, jlong h, jbyteArray grayJ, jdouble ts,
    jdouble cam0FxScale, jdouble cam0FyScale, jdouble cam0DCxPx, jdouble cam0DCyPx,
    jdouble cam0ReadoutSec, jfloatArray kpJ, jfloatArray descJ, jfloatArray covJ) {
  return feedFrameInternal(env, h, grayJ, nullptr, ts, 0.0,
                           cam0FxScale, cam0FyScale, cam0DCxPx, cam0DCyPx,
                           1.0, 1.0, 0.0, 0.0,
                           cam0ReadoutSec, 0.0, kpJ, descJ, covJ);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioFeedStereoFrame(
    JNIEnv *env, jclass, jlong h, jbyteArray gray0J, jbyteArray gray1J,
    jdouble ts, jdouble cam1DtSec,
    jdouble cam0FxScale, jdouble cam0FyScale, jdouble cam0DCxPx, jdouble cam0DCyPx,
    jdouble cam1FxScale, jdouble cam1FyScale, jdouble cam1DCxPx, jdouble cam1DCyPx,
    jdouble cam0ReadoutSec, jdouble cam1ReadoutSec,
    jfloatArray kpJ, jfloatArray descJ, jfloatArray covJ) {
  return feedFrameInternal(
      env, h, gray0J, gray1J, ts, cam1DtSec,
      cam0FxScale, cam0FyScale, cam0DCxPx, cam0DCyPx,
      cam1FxScale, cam1FyScale, cam1DCxPx, cam1DCyPx,
      cam0ReadoutSec, cam1ReadoutSec, kpJ, descJ, covJ);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioInitReadyToMove(JNIEnv *, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st) return JNI_FALSE;
  std::lock_guard<std::mutex> slk(st->state_mtx);
  return st->init_ready_to_move ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetLaserBand(
    JNIEnv *, jclass, jlong, jdouble cx, jdouble cy, jdouble nx, jdouble ny, jdouble hw, jboolean on) {
  supervins::setLaserBand((float)cx, (float)cy, (float)nx, (float)ny, (float)hw, on ? 1 : 0);
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetObjectScanBox(
    JNIEnv *, jclass, jlong h,
    jdouble wx, jdouble wy, jdouble wz,
    jdouble hx, jdouble hy, jdouble hz,
    jdouble yawRad, jfloat quotaFrac, jboolean gateEnabled, jboolean active) {
  auto *st = reinterpret_cast<VioState *>(h);
  const float q = std::isfinite(quotaFrac) ? std::clamp(quotaFrac, 0.30f, 0.95f) : 0.70f;
  const bool gateOn = (gateEnabled == JNI_TRUE);
  if (!st || st->shutting_down.load(std::memory_order_relaxed)) {
    supervins::setGlobalObjectBox3D(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, false);
    supervins::clearTrack3DGate();
    supervins::setObjectRoi640(0.0f, 0.0f, 0.0f, 0.0f, false);
    sp_set_user_track_roi_poly(nullptr, nullptr, 0, q, 0);
    return;
  }
  const bool valid = (active == JNI_TRUE) &&
      std::isfinite(wx) && std::isfinite(wy) && std::isfinite(wz) &&
      std::isfinite(hx) && std::isfinite(hy) && std::isfinite(hz) &&
      std::isfinite(yawRad) && hx > 1e-4 && hy > 1e-4 && hz > 1e-4;
  VioState::ObjectScanBox3D snap;
  {
    std::lock_guard<std::mutex> blk(st->obj_box_mtx);
    st->obj_box.wx = wx;
    st->obj_box.wy = wy;
    st->obj_box.wz = wz;
    st->obj_box.hx = hx;
    st->obj_box.hy = hy;
    st->obj_box.hz = hz;
    st->obj_box.yaw = yawRad;
    st->obj_box.quota = q;
    st->obj_box.gate_enabled = gateOn;
    st->obj_box.active = valid;
    snap = st->obj_box;
  }
  const supervins::ObjectBox3D box3d = toObjectBox3D(snap);
  supervins::setGlobalObjectBox3D(
      box3d.wx, box3d.wy, box3d.wz,
      box3d.hx, box3d.hy, box3d.hz,
      box3d.yaw, box3d.active);
  if (!box3d.active) {
    supervins::clearTrack3DGate();
    supervins::setObjectRoi640(0.0f, 0.0f, 0.0f, 0.0f, false);
    sp_set_user_track_roi_poly(nullptr, nullptr, 0, q, 0);
  } else {
    // Immediately project at the latest IMU-propagated pose so the very next RaCo frame uses it.
    double latest_ts = 0.0;
    {
      std::lock_guard<std::mutex> slk(st->state_mtx);
      latest_ts = st->pose_cam_ts;
    }
    if (latest_ts > 0.0) {
      Eigen::Vector3d p_cam;
      Eigen::Vector4d q_cam;
      if (computePoseAndTwistAtFrame(st, latest_ts, p_cam, q_cam, nullptr, nullptr, /*read_only=*/true)) {
        const Eigen::Matrix3d R_WC = Eigen::Quaterniond(q_cam(0), q_cam(1), q_cam(2), q_cam(3)).toRotationMatrix();
        projectObjectScanBoxToRoi640(box3d, R_WC, p_cam, makeCam0Model(st->cfg), q);
      }
    }
  }
  if (st->persistent_map) {
    Eigen::Matrix3d R_align = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_align = Eigen::Vector3d::Zero();
    computeDisplayAlign(st, R_align, t_align);
    st->persistent_map->reclassifyWith3DBox(box3d, R_align, t_align, 0.015);
    const auto mt = st->persistent_map->telemetry();
    st->local_map_size.store(mt.total_landmarks, std::memory_order_relaxed);
    st->local_map_frozen.store(mt.frozen_landmarks, std::memory_order_relaxed);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioUpdateScanBoxRoiAt(
    JNIEnv *, jclass, jlong h, jdouble tsSec) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !std::isfinite(tsSec)) return;
  VioState::ObjectScanBox3D snap;
  {
    std::lock_guard<std::mutex> blk(st->obj_box_mtx);
    snap = st->obj_box;
  }
  const supervins::ObjectBox3D box3d = toObjectBox3D(snap);
  if (!box3d.active) return;
  Eigen::Vector3d p_cam;
  Eigen::Vector4d q_cam;
  if (computePoseAndTwistAtFrame(st, tsSec, p_cam, q_cam, nullptr, nullptr, /*read_only=*/true)) {
    const Eigen::Matrix3d R_WC = Eigen::Quaterniond(q_cam(0), q_cam(1), q_cam(2), q_cam(3)).toRotationMatrix();
    projectObjectScanBoxToRoi640(box3d, R_WC, p_cam, makeCam0Model(st->cfg), snap.quota);
  }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetObjectGateStats(
    JNIEnv *env, jclass, jlong h, jintArray out4J) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !out4J || env->GetArrayLength(out4J) < 4) return JNI_FALSE;
  jint out[4];
  out[0] = st->last_obj_track_count.load(std::memory_order_relaxed);
  out[1] = st->last_total_track_count.load(std::memory_order_relaxed);
  out[2] = st->last_demoted_3d_count.load(std::memory_order_relaxed);
  out[3] = supervins::isGlobalObjectBox3DActive() ? 1 : 0;
  env->SetIntArrayRegion(out4J, 0, 4, out);
  return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetUserTrackRoi(
    JNIEnv *, jclass,
    jfloat x0, jfloat y0, jfloat x1, jfloat y1,
    jfloat quotaFrac, jboolean active) {
  const bool on = (active == JNI_TRUE);
  supervins::setUserTrackRoi640(x0, y0, x1, y1, quotaFrac, on);
  if (!supervins::isGlobalObjectBox3DActive()) {
    sp_set_user_track_roi(x0, y0, x1, y1, quotaFrac, on ? 1 : 0);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioFeedLaserPoints(
    JNIEnv *env, jclass, jlong h, jdouble ts, jfloatArray xyzMmJ, jint count) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !xyzMmJ || count <= 0 || !std::isfinite(ts)) return;
  const jsize len = env->GetArrayLength(xyzMmJ);
  const int n = std::min<int>(count, len / 3);
  if (n < 3) return;
  std::vector<float> buf((size_t)n * 3);
  env->GetFloatArrayRegion(xyzMmJ, 0, n * 3, buf.data());
  if (env->ExceptionCheck()) return;
  std::vector<Eigen::Vector3d> ray_depth;
  ray_depth.reserve((size_t)n);
  for (int i = 0; i < n; ++i) {
    const double x = buf[i * 3] * 1e-3;
    const double y = buf[i * 3 + 1] * 1e-3;
    const double z = buf[i * 3 + 2] * 1e-3;
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z < 0.06 || z > 2.5) continue;
    ray_depth.emplace_back(x / z, y / z, z);
  }
  if (ray_depth.size() >= 3 && st->est) {
    st->est->inputLaserPoints(ts, ray_depth);
  }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioInitialized(JNIEnv *, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st) return JNI_FALSE;
  std::lock_guard<std::mutex> slk(st->state_mtx);
  return st->initialized ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetState(
    JNIEnv *env, jclass, jlong h, jdoubleArray pJ, jdoubleArray vJ, jdoubleArray bgJ, jdoubleArray baJ, jdoubleArray quatJ) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st) return JNI_FALSE;
  std::lock_guard<std::mutex> slk(st->state_mtx);
  if (!st->initialized) return JNI_FALSE;
  if (!st->p_IinW.allFinite() || !st->v_IinW.allFinite() || !st->bg.allFinite() ||
      !st->ba.allFinite() || !st->R_WI.allFinite()) {
    return JNI_FALSE;
  }
  Eigen::Quaterniond q(st->R_WI);
  q.normalize();
  jdouble pd[3] = {st->p_IinW.x(), st->p_IinW.y(), st->p_IinW.z()};
  jdouble vd[3] = {st->v_IinW.x(), st->v_IinW.y(), st->v_IinW.z()};
  jdouble bgd[3] = {st->bg.x(), st->bg.y(), st->bg.z()};
  jdouble bad[3] = {st->ba.x(), st->ba.y(), st->ba.z()};
  jdouble qd[4] = {q.w(), q.x(), q.y(), q.z()};
  env->SetDoubleArrayRegion(pJ, 0, 3, pd);
  env->SetDoubleArrayRegion(vJ, 0, 3, vd);
  env->SetDoubleArrayRegion(bgJ, 0, 3, bgd);
  env->SetDoubleArrayRegion(baJ, 0, 3, bad);
  env->SetDoubleArrayRegion(quatJ, 0, 4, qd);
  return JNI_TRUE;
}

static bool computePoseAndTwistAtFrame(
    VioState *st, double ts,
    Eigen::Vector3d &p_cam, Eigen::Vector4d &q_cam,
    Eigen::Vector3d *omega_cam_out, Eigen::Vector3d *vel_cam_out,
    bool read_only) {
  if (!st || !std::isfinite(ts)) return false;

  bool is_init = false;
  bool zupt_now = false;
  double base_cam_ts = -1.0;
  double td_now = 0.0;
  Eigen::Matrix3d R_WI;
  Eigen::Vector3d p_IinW, v_IinW, bg, ba;
  Eigen::Matrix3d R_IC;
  Eigen::Vector3d t_IC;
  Eigen::Vector3d g_vec(0.0, 0.0, 9.81);
  ZuptConfig zupt_cfg_now;
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    is_init = st->initialized;
    zupt_now = st->zupt_active;
    zupt_cfg_now = st->zupt_eff_cfg;
    base_cam_ts = st->pose_cam_ts;
    td_now = st->current_td;
    R_WI = st->R_WI;
    p_IinW = st->p_IinW;
    v_IinW = st->v_IinW;
    bg = st->bg;
    ba = st->ba;
    R_IC = st->R_IC;
    t_IC = st->t_IC;
    g_vec = Eigen::Vector3d(0.0, 0.0, st->cfg.g_norm);
    // When async UW VIO solves slightly ahead of a delayed Wide query (ts < latest pose_cam_ts),
    // pick the newest cached snapshot at-or-before ts so Wide frames never drop their VIO pose!
    if (is_init && ts < base_cam_ts && !st->state_history.empty()) {
      bool matched_hist = false;
      for (auto it = st->state_history.rbegin(); it != st->state_history.rend(); ++it) {
        if (it->pose_cam_ts <= ts) {
          base_cam_ts = it->pose_cam_ts;
          td_now = it->td;
          R_WI = it->R_WI;
          p_IinW = it->p_IinW;
          v_IinW = it->v_IinW;
          bg = it->bg;
          ba = it->ba;
          R_IC = it->R_IC;
          t_IC = it->t_IC;
          zupt_now = it->zupt_active;
          matched_hist = true;
          break;
        }
      }
      // If ts is still marginally older than our oldest cached snapshot (<= 40 ms), clamp to it.
      if (!matched_hist && (st->state_history.front().pose_cam_ts - ts) <= 0.04) {
        const auto &oldest = st->state_history.front();
        base_cam_ts = oldest.pose_cam_ts;
        td_now = oldest.td;
        R_WI = oldest.R_WI;
        p_IinW = oldest.p_IinW;
        v_IinW = oldest.v_IinW;
        bg = oldest.bg;
        ba = oldest.ba;
        R_IC = oldest.R_IC;
        t_IC = oldest.t_IC;
        zupt_now = oldest.zupt_active;
      }
    }
  }
  if (!is_init || base_cam_ts <= 0.0 || (base_cam_ts - ts) > 0.04 || (ts - base_cam_ts) > 0.60) {
    return false;
  }
  if (!p_IinW.allFinite() || !R_WI.allFinite() || !v_IinW.allFinite()) return false;

  Eigen::Vector3d latest_gyr = bg;
  bool have_gyr = false;

  // On 30 Hz camera frames between ~12-15 Hz async visual solves, propagate the latest
  // optimized state forward to exact camera timestamp ts + td using buffered 480 Hz IMU.
  const double t_start = base_cam_ts + td_now;
  const double t_end = ts + td_now;
  std::vector<ImuSample> seg;
  double covered_ts = t_start;
  {
    std::unique_lock<std::mutex> ilk(st->imu_mtx);
    if (ts > base_cam_ts + 1e-6) {
      if (st->last_imu_ts < t_end && (t_end - st->last_imu_ts) <= 0.025) {
        st->imu_ready.wait_for(ilk, std::chrono::milliseconds(6), [&] {
          return st->shutting_down.load(std::memory_order_relaxed) || st->last_imu_ts >= t_end;
        });
      }
      if (st->shutting_down.load(std::memory_order_relaxed)) return false;
      if (st->last_imu_ts < t_end - 0.015) return false;
      covered_ts = std::min(t_end, st->last_imu_ts);
      for (const auto &s : st->recent_imu) {
        if (s.ts > t_start && s.ts <= covered_ts) seg.push_back(s);
        else if (s.ts > covered_ts) {
          seg.push_back(s);
          break;
        }
      }
    }
    if (seg.empty() && !st->recent_imu.empty()) {
      // Grab the nearest gyro sample around t_end for instantaneous camera twist.
      double best_dt = 1e9;
      for (auto it = st->recent_imu.rbegin(); it != st->recent_imu.rend(); ++it) {
        const double adt = std::abs(it->ts - t_end);
        if (adt < best_dt) {
          best_dt = adt;
          latest_gyr = it->gyr;
          have_gyr = true;
        } else if (it->ts < t_end - 0.02) {
          break;
        }
      }
    }
  }
  if (!seg.empty()) {
    bool seg_zupt = false;
    if (zupt_cfg_now.enabled && zupt_now && v_IinW.norm() < 0.015) {
      if (seg.size() >= 3) {
        std::vector<Eigen::Vector3d> sa, sg;
        sa.reserve(seg.size());
        sg.reserve(seg.size());
        for (const auto &s : seg) {
          sa.push_back(s.acc);
          sg.push_back(s.gyr);
        }
        seg_zupt = isImuSamplesStationary(
            sa, sg, bg, g_vec.norm(), ba,
            zupt_cfg_now.max_mean_gyro_radps,
            zupt_cfg_now.max_peak_gyro_radps,
            zupt_cfg_now.max_acc_std_mps2,
            zupt_cfg_now.max_grav_err_mps2);
      } else {
        // Still verify gyro and gravity consistency on 1-2 IMU samples before freezing p/v.
        bool small_ok = (v_IinW.norm() < 0.008);
        const double g_norm = g_vec.norm();
        for (const auto &s : seg) {
          const double gn = (s.gyr - bg).norm();
          const double gerr = std::fabs((s.acc - ba).norm() - g_norm);
          if (gn > zupt_cfg_now.max_peak_gyro_radps || gerr > zupt_cfg_now.max_grav_err_mps2) {
            small_ok = false;
            break;
          }
        }
        seg_zupt = small_ok;
      }
    }
    double prev_t = t_start;
    Eigen::Vector3d prev_acc = seg.front().acc;
    Eigen::Vector3d prev_gyr = seg.front().gyr;
    Eigen::Quaterniond q(R_WI);
    for (size_t i = 0; i < seg.size(); ++i) {
      const double cur_t = std::min(seg[i].ts, covered_ts);
      const double dt = cur_t - prev_t;
      if (dt > 0.0 && dt < 0.05) {
        const Eigen::Vector3d un_gyr = 0.5 * (prev_gyr + seg[i].gyr) - bg;
        const Eigen::Vector3d un_acc_0 = q * (prev_acc - ba) - g_vec;
        q = q * Utility::deltaQ(un_gyr * dt);
        q.normalize();
        if (!seg_zupt) {
          const Eigen::Vector3d un_acc_1 = q * (seg[i].acc - ba) - g_vec;
          const Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
          p_IinW += dt * v_IinW + 0.5 * dt * dt * un_acc;
          v_IinW += dt * un_acc;
        }
      }
      prev_t = cur_t;
      prev_acc = seg[i].acc;
      prev_gyr = seg[i].gyr;
      latest_gyr = seg[i].gyr;
      have_gyr = true;
      if (cur_t >= covered_ts) break;
    }
    // Extrapolate any remaining IMU delivery tail (up to 15 ms) using last measured twist/accel.
    if (t_end > prev_t + 1e-6 && (t_end - prev_t) <= 0.015) {
      const double rem_dt = t_end - prev_t;
      const Eigen::Vector3d un_gyr = prev_gyr - bg;
      const Eigen::Vector3d un_acc_0 = q * (prev_acc - ba) - g_vec;
      q = q * Utility::deltaQ(un_gyr * rem_dt);
      q.normalize();
      if (!seg_zupt) {
        const Eigen::Vector3d un_acc_1 = q * (prev_acc - ba) - g_vec;
        const Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
        p_IinW += rem_dt * v_IinW + 0.5 * rem_dt * rem_dt * un_acc;
        v_IinW += rem_dt * un_acc;
      }
    }
    if (seg_zupt) {
      v_IinW.setZero();
    }
    R_WI = q.toRotationMatrix();
  }

  // Apply live 4-DoF loop-closure / Pre-Scan BA drift alignment when enabled.
  if (st->loop_closer && st->loop_closer->isEnabled()) {
    const supervins::Drift4DoF d = read_only
        ? st->loop_closer->peekSmoothDrift()
        : st->loop_closer->currentSmoothDrift(ts);
    if (d.yaw != 0.0 || d.t.squaredNorm() > 0.0) {
      const Eigen::Matrix3d Rz = d.R();
      R_WI = Rz * R_WI;
      p_IinW = Rz * p_IinW + d.t;
      v_IinW = Rz * v_IinW;
    }
  }

  supervins::superVinsBodyToEasyScanCamera(R_WI, p_IinW, R_IC, t_IC, p_cam, q_cam);
  if (!p_cam.allFinite() || !q_cam.allFinite()) {
    __android_log_print(ANDROID_LOG_WARN, VTAG, "SuperVINS pose non-finite, suppressing");
    return false;
  }
  if (omega_cam_out && vel_cam_out) {
    const Eigen::Vector3d omega_I = have_gyr ? Eigen::Vector3d(latest_gyr - bg) : Eigen::Vector3d::Zero();
    const Eigen::Matrix3d R_WC = R_WI * R_IC;
    const Eigen::Vector3d omega_C = R_IC.transpose() * omega_I;
    const Eigen::Vector3d v_cam_W = v_IinW + R_WI * omega_I.cross(t_IC);
    const Eigen::Vector3d vel_C = R_WC.transpose() * v_cam_W;
    *omega_cam_out = omega_C.allFinite() ? omega_C : Eigen::Vector3d::Zero();
    *vel_cam_out = vel_C.allFinite() ? vel_C : Eigen::Vector3d::Zero();
  }
  return true;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetPoseAtFrame(
    JNIEnv *env, jclass, jlong h, jdouble ts, jdoubleArray posJ, jdoubleArray quatJ) {
  auto *st = reinterpret_cast<VioState *>(h);
  Eigen::Vector3d p_cam;
  Eigen::Vector4d q_cam;
  if (!computePoseAndTwistAtFrame(st, ts, p_cam, q_cam, nullptr, nullptr, /*read_only=*/false)) return JNI_FALSE;
  jdouble pos[3] = {p_cam.x(), p_cam.y(), p_cam.z()};
  jdouble quat[4] = {q_cam(0), q_cam(1), q_cam(2), q_cam(3)};
  env->SetDoubleArrayRegion(posJ, 0, 3, pos);
  env->SetDoubleArrayRegion(quatJ, 0, 4, quat);
  return JNI_TRUE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetPoseAtFrameReadOnly(
    JNIEnv *env, jclass, jlong h, jdouble ts, jdoubleArray posJ, jdoubleArray quatJ) {
  auto *st = reinterpret_cast<VioState *>(h);
  Eigen::Vector3d p_cam;
  Eigen::Vector4d q_cam;
  if (!computePoseAndTwistAtFrame(st, ts, p_cam, q_cam, nullptr, nullptr, /*read_only=*/true)) return JNI_FALSE;
  jdouble pos[3] = {p_cam.x(), p_cam.y(), p_cam.z()};
  jdouble quat[4] = {q_cam(0), q_cam(1), q_cam(2), q_cam(3)};
  env->SetDoubleArrayRegion(posJ, 0, 3, pos);
  env->SetDoubleArrayRegion(quatJ, 0, 4, quat);
  return JNI_TRUE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetDiagnostics(
    JNIEnv *env, jclass, jlong h, jdoubleArray out8J) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !out8J || env->GetArrayLength(out8J) < 8) return JNI_FALSE;
  jdouble out8[8] = {};
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    out8[0] = (st->initialized && st->zupt_active) ? 1.0 : 0.0;
    out8[1] = std::isfinite(st->current_td) ? st->current_td : 0.0;
    out8[2] = static_cast<double>(st->reboot_epoch_.load(std::memory_order_acquire));
    out8[3] = std::isfinite(st->grav_cam0.x()) ? st->grav_cam0.x() : 0.0;
    out8[4] = std::isfinite(st->grav_cam0.y()) ? st->grav_cam0.y() : 0.0;
    out8[5] = std::isfinite(st->grav_cam0.z()) ? st->grav_cam0.z() : 1.0;
    out8[6] = static_cast<double>(st->stereo_obs_snapshot);
    out8[7] = static_cast<double>(st->initialized ? (st->landmarks_world_xyz.size() / 3) : 0);
  }
  env->SetDoubleArrayRegion(out8J, 0, 8, out8);
  return JNI_TRUE;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetLandmarksWorld(
    JNIEnv *env, jclass, jlong h, jfloatArray outXyzJ, jint maxPts) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !outXyzJ || maxPts <= 0) return 0;
  const jsize arrLen = env->GetArrayLength(outXyzJ);
  const int cap = std::min<int>(static_cast<int>(maxPts), static_cast<int>(arrLen / 3));
  if (cap <= 0) return 0;
  std::vector<float> snap;
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    if (!st->initialized || st->landmarks_world_xyz.empty()) return 0;
    const size_t availPts = st->landmarks_world_xyz.size() / 3;
    const size_t nPts = std::min<size_t>(static_cast<size_t>(cap), availPts);
    snap.assign(st->landmarks_world_xyz.begin(), st->landmarks_world_xyz.begin() + nPts * 3);
  }
  const jsize nPts = static_cast<jsize>(snap.size() / 3);
  if (nPts > 0) {
    env->SetFloatArrayRegion(outXyzJ, 0, nPts * 3, snap.data());
  }
  return nPts;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetLoopAnchorPointsWorld(
    JNIEnv *env, jclass, jlong h, jfloatArray outXyzJ, jint maxPts) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->loop_closer || !outXyzJ || maxPts <= 0) return 0;
  const jsize arrLen = env->GetArrayLength(outXyzJ);
  const int cap = std::min<int>(static_cast<int>(maxPts), static_cast<int>(arrLen / 3));
  if (cap <= 0) return 0;
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    if (!st->initialized) return 0;
  }
  std::vector<float> pts = st->loop_closer->exportAnchorPointsWorld(cap);
  const jsize nPts = static_cast<jsize>(std::min<size_t>(static_cast<size_t>(cap), pts.size() / 3));
  if (nPts > 0) {
    env->SetFloatArrayRegion(outXyzJ, 0, nPts * 3, pts.data());
  }
  return nPts;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetPersistentMapPoints(
    JNIEnv *env, jclass, jlong h, jfloatArray outXyzFlags4J, jint maxPts) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->persistent_map || !outXyzFlags4J || maxPts <= 0) return 0;
  const jsize arrLen = env->GetArrayLength(outXyzFlags4J);
  const int cap = std::min<int>(static_cast<int>(maxPts), static_cast<int>(arrLen / 4));
  if (cap <= 0) return 0;
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    if (!st->initialized) return 0;
  }
  std::vector<float> pts;
  const int nPts = st->persistent_map->copyRenderSnapshot(pts, cap);
  if (nPts <= 0) return 0;

  // Transform raw W_vio landmarks into the exact displayed world frame (matching live poses).
  Eigen::Matrix3d R_align = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_align = Eigen::Vector3d::Zero();
  const bool has_align = computeDisplayAlign(st, R_align, t_align);
  if (has_align) {
    for (int i = 0; i < nPts; ++i) {
      const Eigen::Vector3d p_vio(pts[(size_t)i * 4 + 0], pts[(size_t)i * 4 + 1], pts[(size_t)i * 4 + 2]);
      const Eigen::Vector3d p_disp = R_align * p_vio + t_align;
      pts[(size_t)i * 4 + 0] = static_cast<float>(p_disp.x());
      pts[(size_t)i * 4 + 1] = static_cast<float>(p_disp.y());
      pts[(size_t)i * 4 + 2] = static_cast<float>(p_disp.z());
    }
  }
  env->SetFloatArrayRegion(outXyzFlags4J, 0, static_cast<jsize>(nPts) * 4, pts.data());
  return static_cast<jint>(nPts);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetPoseAndTwistAtFrame(
    JNIEnv *env, jclass, jlong h, jdouble ts,
    jdoubleArray posJ, jdoubleArray quatJ, jdoubleArray omegaCamJ, jdoubleArray velCamJ) {
  auto *st = reinterpret_cast<VioState *>(h);
  Eigen::Vector3d p_cam, omega_cam, vel_cam;
  Eigen::Vector4d q_cam;
  if (!computePoseAndTwistAtFrame(st, ts, p_cam, q_cam, &omega_cam, &vel_cam)) return JNI_FALSE;
  jdouble pos[3] = {p_cam.x(), p_cam.y(), p_cam.z()};
  jdouble quat[4] = {q_cam(0), q_cam(1), q_cam(2), q_cam(3)};
  jdouble om[3] = {omega_cam.x(), omega_cam.y(), omega_cam.z()};
  jdouble vl[3] = {vel_cam.x(), vel_cam.y(), vel_cam.z()};
  env->SetDoubleArrayRegion(posJ, 0, 3, pos);
  env->SetDoubleArrayRegion(quatJ, 0, 4, quat);
  env->SetDoubleArrayRegion(omegaCamJ, 0, 3, om);
  env->SetDoubleArrayRegion(velCamJ, 0, 3, vl);
  return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetCaps(JNIEnv *, jclass, jint maxTracks, jfloat minDist) {
  supervins::setTrackCaps((int)maxTracks, (float)minDist);
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetReacq(JNIEnv *, jclass, jint enabled) {
  supervins::setReacqEnabled((int)enabled);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioLightGlueInit(JNIEnv *env, jclass, jstring libDirJ, jstring modelPathJ) {
  const char *libDir = env->GetStringUTFChars(libDirJ, nullptr);
  const char *modelPath = env->GetStringUTFChars(modelPathJ, nullptr);
  int rc = sp_lightglue_init(libDir, modelPath);
  env->ReleaseStringUTFChars(libDirJ, libDir);
  env->ReleaseStringUTFChars(modelPathJ, modelPath);
  return rc;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioLightGlueReady(JNIEnv *, jclass) {
  return sp_lightglue_ready() != 0 ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetLightGlue(JNIEnv *, jclass, jint enabled) {
  supervins::setLightGlueEnabled((int)enabled);
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioLightGlueMatch(
    JNIEnv *env, jclass, jfloatArray kp0J, jfloatArray d0J, jfloatArray kp1J, jfloatArray d1J) {
  if (!kp0J || !d0J || !kp1J || !d1J) return nullptr;
  int n0 = env->GetArrayLength(kp0J) / 2;
  int n1 = env->GetArrayLength(kp1J) / 2;
  if (n0 <= 0 || n1 <= 0) return nullptr;
  if (env->GetArrayLength(d0J) < n0 * DESC_DIM || env->GetArrayLength(d1J) < n1 * DESC_DIM) return nullptr;
  std::vector<float> kp0((size_t)n0 * 2), kp1((size_t)n1 * 2);
  std::vector<float> d0((size_t)n0 * DESC_DIM), d1((size_t)n1 * DESC_DIM);
  env->GetFloatArrayRegion(kp0J, 0, (jsize)kp0.size(), kp0.data());
  env->GetFloatArrayRegion(kp1J, 0, (jsize)kp1.size(), kp1.data());
  env->GetFloatArrayRegion(d0J, 0, (jsize)d0.size(), d0.data());
  env->GetFloatArrayRegion(d1J, 0, (jsize)d1.size(), d1.data());
  std::vector<int> pairs((size_t)n0 * 2, -1);
  int np = sp_lightglue_match(kp0.data(), d0.data(), n0, kp1.data(), d1.data(), n1, pairs.data(), n0);
  jintArray out = env->NewIntArray(1 + np * 2);
  if (!out) return nullptr;
  std::vector<jint> vals(1 + np * 2);
  vals[0] = np;
  for (int i = 0; i < np; i++) {
    vals[1 + i * 2] = pairs[i * 2];
    vals[2 + i * 2] = pairs[i * 2 + 1];
  }
  env->SetIntArrayRegion(out, 0, (jsize)vals.size(), vals.data());
  return out;
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetKltFallback(JNIEnv *, jclass, jint enabled) {
  supervins::setKltFallbackEnabled((int)enabled);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLoopLightGlueInit(
    JNIEnv *env, jclass, jstring libDirJ, jstring modelPathJ) {
  if (!libDirJ || !modelPathJ) return -1;
  const char *d = env->GetStringUTFChars(libDirJ, nullptr);
  const char *p = env->GetStringUTFChars(modelPathJ, nullptr);
  int rc = sp_loop_lightglue_init(d, p);
  env->ReleaseStringUTFChars(modelPathJ, p);
  env->ReleaseStringUTFChars(libDirJ, d);
  return rc;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLoopLightGlueReady(JNIEnv *, jclass) {
  return sp_loop_lightglue_ready() ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLoopLightGlueMatch(
    JNIEnv *env, jclass, jfloatArray kp0J, jfloatArray d0J, jfloatArray kp1J, jfloatArray d1J) {
  if (!kp0J || !d0J || !kp1J || !d1J) return nullptr;
  int n0 = env->GetArrayLength(kp0J) / 2;
  int n1 = env->GetArrayLength(kp1J) / 2;
  if (n0 <= 0 || n1 <= 0) return nullptr;
  if (env->GetArrayLength(d0J) < n0 * DESC_DIM || env->GetArrayLength(d1J) < n1 * DESC_DIM) return nullptr;
  std::vector<float> kp0((size_t)n0 * 2), kp1((size_t)n1 * 2);
  std::vector<float> d0((size_t)n0 * DESC_DIM), d1((size_t)n1 * DESC_DIM);
  env->GetFloatArrayRegion(kp0J, 0, (jsize)kp0.size(), kp0.data());
  env->GetFloatArrayRegion(kp1J, 0, (jsize)kp1.size(), kp1.data());
  env->GetFloatArrayRegion(d0J, 0, (jsize)d0.size(), d0.data());
  env->GetFloatArrayRegion(d1J, 0, (jsize)d1.size(), d1.data());
  std::vector<int> pairs((size_t)n0 * 2, -1);
  int np = sp_loop_lightglue_match(kp0.data(), d0.data(), n0, kp1.data(), d1.data(), n1, pairs.data(), n0);
  jintArray out = env->NewIntArray(1 + np * 2);
  if (!out) return nullptr;
  std::vector<jint> vals(1 + np * 2);
  vals[0] = np;
  for (int i = 0; i < np; i++) {
    vals[1 + i * 2] = pairs[i * 2];
    vals[2 + i * 2] = pairs[i * 2 + 1];
  }
  env->SetIntArrayRegion(out, 0, (jsize)vals.size(), vals.data());
  return out;
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetLightGlueThreshold(JNIEnv *, jclass, jfloat vio, jfloat loop) {
  sp_lightglue_set_vio_threshold((float)vio);
  sp_lightglue_set_loop_threshold((float)loop);
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetLoopClosure(JNIEnv *, jclass, jlong h, jboolean enabled) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->loop_closer) return;
  st->loop_closer->setEnabled(enabled == JNI_TRUE);
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetImuAndLaserTrust(
    JNIEnv *, jclass, jlong h,
    jfloat accScale, jfloat gyrScale,
    jboolean laserEnabled, jfloat laserSigmaMinMm,
    jfloat laserSigmaRel, jfloat laserHostRel, jfloat laserCauchyDelta) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->est) return;
  const double a_sc = std::clamp(double(accScale), 0.8, 16.0);
  const double g_sc = std::clamp(double(gyrScale), 0.4, 6.0);
  const bool l_en = (laserEnabled == JNI_TRUE);
  const double l_min = double(laserSigmaMinMm);
  const double l_rel = double(laserSigmaRel);
  const double l_host = double(laserHostRel);
  const double l_delta = double(laserCauchyDelta);
  // Raw Kalibr acc_n/gyr_n are unscaled 1.0x discrete sensor floor; apply user scale once and
  // keep random-walk parameters ACC_W/GYR_W uninflated so accel/gyro biases never runaway.
  const double new_acc_n = std::clamp(st->cfg.acc_n * a_sc, 0.03, 2.00);
  const double new_gyr_n = std::clamp(st->cfg.gyr_n * g_sc, 0.002, 0.12);
  const double new_acc_w = std::clamp(st->cfg.acc_w, 0.002, 0.05);
  const double new_gyr_w = std::clamp(st->cfg.gyr_w, 0.0002, 0.02);
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    if (st->trust_applied &&
        std::fabs(st->last_acc_scale - a_sc) < 1e-6 &&
        std::fabs(st->last_gyr_scale - g_sc) < 1e-6 &&
        st->last_laser_en == l_en &&
        std::fabs(st->last_laser_min_mm - l_min) < 1e-6 &&
        std::fabs(st->last_laser_rel - l_rel) < 1e-6 &&
        std::fabs(st->last_laser_host - l_host) < 1e-6 &&
        std::fabs(st->last_laser_delta - l_delta) < 1e-6) {
      return;
    }
    st->trust_applied = true;
    st->last_acc_scale = a_sc;
    st->last_gyr_scale = g_sc;
    st->last_laser_en = l_en;
    st->last_laser_min_mm = l_min;
    st->last_laser_rel = l_rel;
    st->last_laser_host = l_host;
    st->last_laser_delta = l_delta;
    ACC_N.store(new_acc_n, std::memory_order_relaxed);
    GYR_N.store(new_gyr_n, std::memory_order_relaxed);
    ACC_W.store(new_acc_w, std::memory_order_relaxed);
    GYR_W.store(new_gyr_w, std::memory_order_relaxed);
  }
  st->est->setLaserDepthTrust(
      l_en, l_min * 0.001, l_rel, l_host, l_delta);
  __android_log_print(
      ANDROID_LOG_INFO, VTAG,
      "IMU & laser trust: acc_n=%.3f(%.2fx) gyr_n=%.4f(%.2fx) acc_w=%.4f gyr_w=%.5f laser=%s(%.1fmm/%.1f%%)",
      new_acc_n, a_sc, new_gyr_n, g_sc, new_acc_w, new_gyr_w,
      l_en ? "ON" : "OFF", l_min, l_rel * 100.0);
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetStereoLkLevels(
    JNIEnv *, jclass, jlong h, jint maxLevel) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st) return;
  const int lvl = std::clamp(static_cast<int>(maxLevel), 1, 4);
  const int prev = st->stereo_lk_levels.exchange(lvl, std::memory_order_relaxed);
  if (prev != lvl) {
    __android_log_print(
        ANDROID_LOG_INFO, VTAG,
        "Stereo PyrLK pyramid levels updated: maxLevel=%d (%d levels, 0..%d)",
        lvl, lvl + 1, lvl);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetStereoEpiPx(
    JNIEnv *, jclass, jlong h, jfloat maxEpiPx) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st) return;
  const float epi = std::isfinite(maxEpiPx) ? std::clamp(static_cast<float>(maxEpiPx), 1.0f, 8.0f) : 3.0f;
  const float prev = st->stereo_epi_px.exchange(epi, std::memory_order_relaxed);
  if (std::fabs(prev - epi) > 1e-4f) {
    __android_log_print(
        ANDROID_LOG_INFO, VTAG,
        "Stereo epipolar gate updated: maxEpi=%.2f px @ 960x720 (%.2f px @ 640x480)",
        epi, epi / static_cast<float>(PYR_SCALE));
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioResetLoopMap(JNIEnv *, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st) return;
  st->pending_persistent_map_reset.store(true, std::memory_order_release);
  if (st->est) st->est->clearLocalMapObservations();
  st->local_map_size.store(0, std::memory_order_relaxed);
  st->local_map_frozen.store(0, std::memory_order_relaxed);
  st->local_map_hits.store(0, std::memory_order_relaxed);
  st->local_map_active_inliers.store(0, std::memory_order_relaxed);
  st->local_map_ba_locked.store(false, std::memory_order_relaxed);
  if (st->loop_closer) st->loop_closer->reset();
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetLocalMapStats(
    JNIEnv *env, jclass, jlong h, jintArray outJ) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !outJ) return JNI_FALSE;
  const jsize len = env->GetArrayLength(outJ);
  if (len < 4) return JNI_FALSE;
  jint out5[5] = {
      st->local_map_size.load(std::memory_order_relaxed),
      st->local_map_frozen.load(std::memory_order_relaxed),
      st->local_map_hits.load(std::memory_order_relaxed),
      st->local_map_active_inliers.load(std::memory_order_relaxed),
      st->local_map_ba_locked.load(std::memory_order_relaxed) ? 1 : 0,
  };
  env->SetIntArrayRegion(outJ, 0, len >= 5 ? 5 : 4, out5);
  return JNI_TRUE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetLocalMapReportJson(
    JNIEnv *env, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->persistent_map) return nullptr;
  const std::string json = st->persistent_map->exportReportJson();
  return env->NewStringUTF(json.c_str());
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetLoopStatus(JNIEnv *env, jclass, jlong h, jfloatArray out6J) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->loop_closer || !out6J || env->GetArrayLength(out6J) < 6) return JNI_FALSE;
  float out6[6] = {};
  st->loop_closer->getStatus(out6);
  env->SetFloatArrayRegion(out6J, 0, 6, out6);
  return JNI_TRUE;
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetPoseGraphDeltas(JNIEnv *env, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->loop_closer) return nullptr;
  std::vector<double> deltas = st->loop_closer->exportPoseGraphDeltas();
  if (deltas.empty()) return nullptr;
  jdoubleArray arr = env->NewDoubleArray((jsize)deltas.size());
  if (!arr) return nullptr;
  env->SetDoubleArrayRegion(arr, 0, (jsize)deltas.size(), deltas.data());
  return arr;
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSnapshotGlobalBa(JNIEnv *, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->loop_closer) return 0;
  auto snap = st->loop_closer->exportGlobalBaSnapshot(
      st->cfg.fx, st->cfg.fy, st->cfg.cx, st->cfg.cy, st->cfg.width, st->cfg.height,
      st->cfg.k1, st->cfg.k2, st->cfg.p1, st->cfg.p2);
  if (!snap) return 0;
  return reinterpret_cast<jlong>(snap.release());
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeGlobalBaFree(JNIEnv *, jclass, jlong snapH) {
  auto *snap = reinterpret_cast<supervins::OfflineGlobalRacoBa::Snapshot *>(snapH);
  delete snap;
}

namespace {

static supervins::OfflineGlobalRacoBa::MatchFn makeGlobalBaMatcher() {
  if (!sp_lightglue_ready()) return nullptr;
  return [](const float *kp0, const float *desc0, int n0,
            const float *kp1, const float *desc1, int n1,
            int *out_pairs, int max_pairs) -> int {
    // Single shared QNN-HTP LighterGlue (~6.7 ms/pair on Hexagon NPU).
    const int nm = sp_lightglue_wait_match_scored(
        kp0, desc0, n0, kp1, desc1, n1, 0.14f, out_pairs, nullptr, max_pairs);
    if (nm >= 0) return nm;
    return supervins::OfflineGlobalRacoBa::matchMnn64(desc0, n0, desc1, n1, out_pairs, max_pairs);
  };
}

static bool writeBaPointsPly(
    const char *path,
    const std::vector<supervins::OfflineGlobalRacoBa::OptPoint> &pts) {
  if (!path || path[0] == '\0' || pts.empty()) return false;
  size_t hq_count = 0;
  for (const auto &p : pts) {
    if (supervins::OfflineGlobalRacoBa::isHighAccuracyAnchor(p)) ++hq_count;
  }
  const bool filter_hq = (hq_count > 0);
  const size_t n_write = filter_hq ? hq_count : pts.size();
  FILE *fp = std::fopen(path, "w");
  if (!fp) return false;
  std::fprintf(
      fp,
      "ply\nformat ascii 1.0\n"
      "comment EasyScanner Global RaCo-C 6-DoF BA 3D landmarks (gold=laser-pinned, cyan=in-ROI, blue=context; obs>=3,>=6deg,<=1.8px)\n"
      "element vertex %zu\n"
      "property float x\nproperty float y\nproperty float z\n"
      "property uchar red\nproperty uchar green\nproperty uchar blue\n"
      "end_header\n",
      n_write);
  for (const auto &p : pts) {
    if (filter_hq && !supervins::OfflineGlobalRacoBa::isHighAccuracyAnchor(p)) continue;
    int r = 110, g = 168, b = 254;
    if (p.has_laser_depth) {
      r = 255; g = 215; b = 0;      // Gold: laser-depth-coupled BA landmark
    } else if (p.in_roi) {
      r = 0; g = 230; b = 255;      // Cyan: on-object ROI BA landmark
    }
    std::fprintf(fp, "%.6f %.6f %.6f %d %d %d\n",
                 p.p_w.x(), p.p_w.y(), p.p_w.z(), r, g, b);
  }
  std::fclose(fp);
  return true;
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioLockPreScanBa(
    JNIEnv *env, jclass, jlong h, jobjectArray outMeta2J) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) ||
      !st->loop_closer || !st->persistent_map) {
    return 0;
  }
  const uint32_t epoch_before = st->reboot_epoch_.load(std::memory_order_acquire);
  const uint64_t loop_gen_before = st->loop_closer->resetGen();
  auto snap = st->loop_closer->exportGlobalBaSnapshot(
      st->cfg.fx, st->cfg.fy, st->cfg.cx, st->cfg.cy, st->cfg.width, st->cfg.height,
      st->cfg.k1, st->cfg.k2, st->cfg.p1, st->cfg.p2);
  if (!snap || snap->kfs.size() < 6) return 0;

  // Run LighterGlue + 6-DoF Global RaCo-C BA completely lock-free on this background thread
  // so 60 Hz camera preview & live VIO never stall!
  supervins::OfflineGlobalRacoBa::Options bopt;
  bopt.max_kfs = 50;      // fast ~0.4-0.9 s solve for pre-scan pass
  bopt.max_pairs = 260;
  bopt.pass1_iters = 10;
  bopt.pass2_iters = 10;
  const auto res = supervins::OfflineGlobalRacoBa::solve(*snap, makeGlobalBaMatcher(), bopt);

  if (outMeta2J) {
    const jsize len = env->GetArrayLength(outMeta2J);
    if (len >= 1) {
      jstring jJson = env->NewStringUTF(res.json_report.c_str());
      if (jJson) { env->SetObjectArrayElement(outMeta2J, 0, jJson); env->DeleteLocalRef(jJson); }
    }
    if (len >= 2) {
      jstring jSum = env->NewStringUTF(res.summary.c_str());
      if (jSum) { env->SetObjectArrayElement(outMeta2J, 1, jSum); env->DeleteLocalRef(jSum); }
    }
  }

  if (!res.accepted || res.opt_points.size() < 20 || st->shutting_down.load(std::memory_order_relaxed)) {
    return 0;
  }
  if (st->reboot_epoch_.load(std::memory_order_acquire) != epoch_before ||
      st->loop_closer->resetGen() != loop_gen_before) {
    __android_log_print(
        ANDROID_LOG_WARN, VTAG,
        "Pre-Scan Global BA discarded: VIO rebooted or loop map reset during solve");
    return 0;
  }

  // Verify enough high-accuracy multi-view BA landmarks (obs>=3, parallax>=6deg, rms<=1.8px)
  // survive BEFORE modifying loop_closer or persistent_map, so weak 2-view depth-tail points
  // are never locked and an incomplete orbit never clobbers the live pre-scan map.
  const supervins::ObjectBox3D box3d = supervins::getGlobalObjectBox3D();
  int total_hq_cnt = 0;
  int in_box_raw_cnt = 0;
  int in_box_hq_cnt = 0;
  for (const auto &op : res.opt_points) {
    if (!op.p_w.allFinite()) continue;
    const bool hq = supervins::OfflineGlobalRacoBa::isHighAccuracyAnchor(op);
    if (hq) ++total_hq_cnt;
    if (box3d.active && box3d.containsWorld3D(op.p_w.x(), op.p_w.y(), op.p_w.z(), 0.015)) {
      ++in_box_raw_cnt;
      if (hq) ++in_box_hq_cnt;
    }
  }
  const int required_cnt = box3d.active ? in_box_hq_cnt : total_hq_cnt;
  const int raw_pool_cnt = box3d.active ? in_box_raw_cnt : static_cast<int>(res.opt_points.size());
  if (required_cnt < 20) {
    __android_log_print(
        ANDROID_LOG_INFO, VTAG,
        "Pre-Scan Global BA failed: only %d/%d verified BA pts (obs>=%d, >=%.0fdeg, <=%.1fpx)%s (need >= 20) — no lock applied",
        required_cnt, raw_pool_cnt,
        supervins::OfflineGlobalRacoBa::kLockMinObs,
        supervins::OfflineGlobalRacoBa::kLockMinParallaxDeg,
        supervins::OfflineGlobalRacoBa::kLockMaxRmsReprojPx,
        box3d.active ? " inside 3D box" : "");
    if (outMeta2J) {
      const jsize len = env->GetArrayLength(outMeta2J);
      char sbuf[192];
      std::snprintf(sbuf, sizeof(sbuf),
                    "only %d/%d verified BA pts (obs>=%d, >=%.0fdeg)%s (need >= 20)",
                    required_cnt, raw_pool_cnt,
                    supervins::OfflineGlobalRacoBa::kLockMinObs,
                    supervins::OfflineGlobalRacoBa::kLockMinParallaxDeg,
                    box3d.active ? " inside 3D box" : "");
      if (len >= 1) {
        char jbuf[256];
        std::snprintf(jbuf, sizeof(jbuf),
                      "{\"accepted\":false,\"reason\":\"%s\",\"verified\":%d,\"raw_pool\":%d,\"total\":%zu}",
                      box3d.active ? "too_few_verified_in_box_points" : "too_few_verified_points",
                      required_cnt, raw_pool_cnt, res.opt_points.size());
        jstring jJson = env->NewStringUTF(jbuf);
        if (jJson) { env->SetObjectArrayElement(outMeta2J, 0, jJson); env->DeleteLocalRef(jJson); }
      }
      if (len >= 2) {
        jstring jSum = env->NewStringUTF(sbuf);
        if (jSum) { env->SetObjectArrayElement(outMeta2J, 1, jSum); env->DeleteLocalRef(jSum); }
      }
    }
    return 0;
  }

  // Apply BA-locked pre-scan keyframes & update live W_vio -> W_disp drift FIRST (abort if reset raced).
  const int locked_kfs = st->loop_closer->applyPreScanBaLock(
      res.selected_indices, res.opt_R_WC, res.opt_p_CinW, res.opt_points, loop_gen_before);
  if (locked_kfs <= 0) {
    __android_log_print(
        ANDROID_LOG_WARN, VTAG,
        "Pre-Scan Global BA aborted: loop map reset raced with anchor lock");
    return 0;
  }

  Eigen::Matrix3d R_align = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_align = Eigen::Vector3d::Zero();
  computeDisplayAlign(st, R_align, t_align);
  const Eigen::Matrix3d R_align_inv = R_align.transpose();

  // Compute exact 6-DoF rigid SE(3) alignment W_ba -> W_vio anchored on the last <= 3 selected
  // pre-scan keyframes. This preserves 100% of internal BA rigidity (sub-pixel multi-view geometry)
  // while eliminating global roll/pitch gravity tilt mismatch vs live VIO's IMU frame!
  Eigen::Matrix3d R_vio_from_ba = R_align_inv;
  Eigen::Vector3d t_vio_from_ba = -R_align_inv * t_align;
  {
    const size_t n_sel = std::min({res.selected_indices.size(), res.opt_R_WC.size(), res.opt_p_CinW.size()});
    const size_t start_s = (n_sel > 3) ? (n_sel - 3) : 0;
    Eigen::Matrix3d R_sum = Eigen::Matrix3d::Zero();
    int cnt_r = 0;
    for (size_t s = start_s; s < n_sel; ++s) {
      const int orig = res.selected_indices[s];
      if (orig < 0 || static_cast<size_t>(orig) >= snap->kfs.size()) continue;
      const auto &kf = snap->kfs[static_cast<size_t>(orig)];
      if (!kf.R_WC_vio.allFinite() || !res.opt_R_WC[s].allFinite()) continue;
      R_sum += kf.R_WC_vio * res.opt_R_WC[s].transpose();
      ++cnt_r;
    }
    if (cnt_r > 0 && R_sum.allFinite()) {
      Eigen::JacobiSVD<Eigen::Matrix3d> svd(R_sum, Eigen::ComputeFullU | Eigen::ComputeFullV);
      Eigen::Matrix3d R_cand = svd.matrixU() * svd.matrixV().transpose();
      if (R_cand.determinant() < 0.0) {
        Eigen::Matrix3d U = svd.matrixU();
        U.col(2) *= -1.0;
        R_cand = U * svd.matrixV().transpose();
      }
      if (R_cand.allFinite()) {
        Eigen::Vector3d t_sum = Eigen::Vector3d::Zero();
        int cnt_t = 0;
        for (size_t s = start_s; s < n_sel; ++s) {
          const int orig = res.selected_indices[s];
          if (orig < 0 || static_cast<size_t>(orig) >= snap->kfs.size()) continue;
          const auto &kf = snap->kfs[static_cast<size_t>(orig)];
          if (!kf.p_CinW_vio.allFinite() || !res.opt_p_CinW[s].allFinite()) continue;
          t_sum += (kf.p_CinW_vio - R_cand * res.opt_p_CinW[s]);
          ++cnt_t;
        }
        if (cnt_t > 0 && t_sum.allFinite()) {
          R_vio_from_ba = R_cand;
          t_vio_from_ba = t_sum / static_cast<double>(cnt_t);
        }
      }
    }
  }

  // Convert verified high-accuracy BA 3D points (obs>=3, parallax>=6deg, rms<=1.8px) into
  // PersistentVioMap landmarks (raw W_vio) with exact 3D Scan Box classification in W_disp.
  std::vector<supervins::PersistentVioMap::BundledLandmark> bundled;
  bundled.reserve(static_cast<size_t>(required_cnt));
  std::vector<float> lock_parallaxes;
  std::vector<float> lock_reprojs;
  lock_parallaxes.reserve(static_cast<size_t>(required_cnt));
  lock_reprojs.reserve(static_cast<size_t>(required_cnt));
  for (const auto &op : res.opt_points) {
    if (!supervins::OfflineGlobalRacoBa::isHighAccuracyAnchor(op)) continue;
    const bool in_box_3d = box3d.active
        ? box3d.containsWorld3D(op.p_w.x(), op.p_w.y(), op.p_w.z(), 0.015)
        : op.in_roi;
    if (box3d.active && !in_box_3d) continue;
    supervins::PersistentVioMap::BundledLandmark bl;
    bl.p_w = R_vio_from_ba * op.p_w + t_vio_from_ba;
    if (!bl.p_w.allFinite()) continue;
    bl.num_views = op.num_views;
    for (uint8_t vi = 0; vi < std::min<uint8_t>(op.num_views, 4); ++vi) {
      Eigen::Vector3f vd = (R_vio_from_ba.cast<float>() * op.view_dirs[vi]);
      const float vn = vd.norm();
      bl.view_dirs[vi] = (vn > 1e-6f) ? (vd / vn) : op.view_dirs[vi];
    }
    std::memcpy(bl.desc, op.desc, sizeof(bl.desc));
    bl.cov_xx = op.cov_xx;
    bl.cov_xy = op.cov_xy;
    bl.cov_yy = op.cov_yy;
    bl.obs_count = op.obs_count;
    bl.max_parallax_deg = op.max_parallax_deg;
    bl.rms_reproj_px = op.rms_reproj_px;
    bl.in_roi = in_box_3d;
    bl.spans_loop = op.spans_loop;
    bl.has_laser_depth = op.has_laser_depth;
    bundled.push_back(bl);
    lock_parallaxes.push_back(op.max_parallax_deg);
    lock_reprojs.push_back(op.rms_reproj_px);
  }
  float med_para_deg = 0.0f;
  float med_reproj_px = 0.0f;
  if (!lock_parallaxes.empty()) {
    const size_t mid = lock_parallaxes.size() / 2;
    std::nth_element(lock_parallaxes.begin(), lock_parallaxes.begin() + mid, lock_parallaxes.end());
    med_para_deg = lock_parallaxes[mid];
    std::nth_element(lock_reprojs.begin(), lock_reprojs.begin() + mid, lock_reprojs.end());
    med_reproj_px = lock_reprojs[mid];
  }

  const double lock_ts = snap->kfs.back().ts;
  int installed = 0;
  {
    std::lock_guard<std::mutex> ebk(st->est_backend_mtx);
    if (st->shutting_down.load(std::memory_order_acquire) ||
        st->reboot_epoch_.load(std::memory_order_acquire) != epoch_before ||
        st->loop_closer->resetGen() != loop_gen_before) {
      __android_log_print(
          ANDROID_LOG_WARN, VTAG,
          "Pre-Scan Global BA commit aborted: VIO rebooted or reset before map install");
      return 0;
    }
    // Consume any stale pre-lock pending_persistent_map_reset so vio-backend cannot wipe the
    // freshly installed BA map on the next frame.
    st->pending_persistent_map_reset.store(false, std::memory_order_release);
    installed = st->persistent_map->installBundledMap(lock_ts, bundled);
    if (installed > 0) {
      if (st->est) st->est->clearLocalMapObservations();
      const auto mt = st->persistent_map->telemetry();
      st->local_map_size.store(mt.total_landmarks, std::memory_order_relaxed);
      st->local_map_frozen.store(mt.frozen_landmarks, std::memory_order_relaxed);
      st->local_map_ba_locked.store(true, std::memory_order_relaxed);
      __android_log_print(
          ANDROID_LOG_INFO, VTAG,
          "Pre-Scan Global BA LOCKED: %d KFs anchored, %d/%d verified 3D pts installed (medPara=%.1fdeg, medReproj=%.2fpx, patch=%d/%d@%.0fms, laserTerms=%d, rms=%.2f->%.2fpx, %.0fms)",
          locked_kfs, installed, raw_pool_cnt, med_para_deg, med_reproj_px,
          res.patch_tracks_refined, res.patch_obs_refined, res.patch_ms,
          res.laser_depth_terms, res.init_rms_px, res.final_rms_px, res.total_ms);
    }
  }
  return installed;
}

static jdoubleArray solveGlobalBaAndFreeImpl(
    JNIEnv *env, jlong snapH, jobjectArray outMeta2J, jstring outPlyPathJ) {
  std::unique_ptr<supervins::OfflineGlobalRacoBa::Snapshot> snap(
      reinterpret_cast<supervins::OfflineGlobalRacoBa::Snapshot *>(snapH));
  if (!snap) return nullptr;

  const auto res = supervins::OfflineGlobalRacoBa::solve(*snap, makeGlobalBaMatcher());
  if (outMeta2J) {
    const jsize len = env->GetArrayLength(outMeta2J);
    if (len >= 1) {
      jstring jJson = env->NewStringUTF(res.json_report.c_str());
      if (jJson) {
        env->SetObjectArrayElement(outMeta2J, 0, jJson);
        env->DeleteLocalRef(jJson);
      }
    }
    if (len >= 2) {
      jstring jSum = env->NewStringUTF(res.summary.c_str());
      if (jSum) {
        env->SetObjectArrayElement(outMeta2J, 1, jSum);
        env->DeleteLocalRef(jSum);
      }
    }
  }
  if (!res.accepted || res.deltas_6dof.size() < 16) return nullptr;
  if (outPlyPathJ && !res.opt_points.empty()) {
    const char *cpath = env->GetStringUTFChars(outPlyPathJ, nullptr);
    if (cpath) {
      writeBaPointsPly(cpath, res.opt_points);
      env->ReleaseStringUTFChars(outPlyPathJ, cpath);
    }
  }
  jdoubleArray arr = env->NewDoubleArray((jsize)res.deltas_6dof.size());
  if (!arr) return nullptr;
  env->SetDoubleArrayRegion(arr, 0, (jsize)res.deltas_6dof.size(), res.deltas_6dof.data());
  return arr;
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeGlobalBaSolveAndFree(
    JNIEnv *env, jclass, jlong snapH, jobjectArray outMeta2J) {
  return solveGlobalBaAndFreeImpl(env, snapH, outMeta2J, nullptr);
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeGlobalBaSolveAndFreeWithPly(
    JNIEnv *env, jclass, jlong snapH, jobjectArray outMeta2J, jstring outPlyPathJ) {
  return solveGlobalBaAndFreeImpl(env, snapH, outMeta2J, outPlyPathJ);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetLoopEventsJson(JNIEnv *env, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->loop_closer) return nullptr;
  std::string js = st->loop_closer->exportLoopEventsJson();
  return env->NewStringUTF(js.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetLoopDiagJson(JNIEnv *env, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->loop_closer) return nullptr;
  std::string js = st->loop_closer->exportLoopDiagJson();
  return env->NewStringUTF(js.c_str());
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetLoopTraceBytes(JNIEnv *env, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->loop_closer) return nullptr;
  std::vector<uint8_t> bytes = st->loop_closer->exportTraceBytes();
  if (bytes.empty()) return nullptr;
  jbyteArray arr = env->NewByteArray((jsize)bytes.size());
  if (!arr) return nullptr;
  env->SetByteArrayRegion(arr, 0, (jsize)bytes.size(), reinterpret_cast<const jbyte *>(bytes.data()));
  return arr;
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetZuptConfig(
    JNIEnv *, jclass, jlong h,
    jboolean enabled,
    jboolean autoAdjust,
    jdouble maxMeanGyroRadps,
    jdouble maxPeakGyroRadps,
    jdouble maxAccStdMps2,
    jdouble maxGravErrMps2,
    jdouble maxFlowCohRatePxps,
    jdouble maxFlowMedRatePxps,
    jdouble maxFlowP75RatePxps,
    jdouble sigmaVelMps,
    jdouble sigmaPosM) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st) return;
  ZuptConfig cfg;
  cfg.enabled = (enabled == JNI_TRUE);
  cfg.auto_adjust = (autoAdjust == JNI_TRUE);
  if (std::isfinite(maxMeanGyroRadps) && maxMeanGyroRadps > 0.0) cfg.max_mean_gyro_radps = maxMeanGyroRadps;
  if (std::isfinite(maxPeakGyroRadps) && maxPeakGyroRadps > 0.0) cfg.max_peak_gyro_radps = maxPeakGyroRadps;
  if (std::isfinite(maxAccStdMps2) && maxAccStdMps2 > 0.0) cfg.max_acc_std_mps2 = maxAccStdMps2;
  if (std::isfinite(maxGravErrMps2) && maxGravErrMps2 > 0.0) cfg.max_grav_err_mps2 = maxGravErrMps2;
  if (std::isfinite(maxFlowCohRatePxps) && maxFlowCohRatePxps > 0.0) cfg.max_flow_coh_rate_pxps = maxFlowCohRatePxps;
  if (std::isfinite(maxFlowMedRatePxps) && maxFlowMedRatePxps > 0.0) cfg.max_flow_med_rate_pxps = maxFlowMedRatePxps;
  if (std::isfinite(maxFlowP75RatePxps) && maxFlowP75RatePxps > 0.0) cfg.max_flow_p75_rate_pxps = maxFlowP75RatePxps;
  if (std::isfinite(sigmaVelMps) && sigmaVelMps > 0.0) cfg.sigma_vel_mps = sigmaVelMps;
  cfg.sigma_pos_m = (std::isfinite(sigmaPosM) && sigmaPosM > 0.0) ? sigmaPosM : 0.0;
  const ZuptConfig eff = st->est ? st->est->setZuptConfig(cfg) : cfg;
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    st->zupt_cfg = cfg;
    st->zupt_eff_cfg = eff;
    if (!eff.enabled) {
      st->zupt_active = false;
      st->zupt_weight = 0.0;
    }
  }
  __android_log_print(
      ANDROID_LOG_INFO, VTAG,
      "ZUPT config updated: en=%d auto=%d gyro=%.3f/%.3f rad/s accStd=%.3f flow=%.1f/%.1f/%.1f px/s sigV=%.3f sigP=%.4f",
      eff.enabled ? 1 : 0, eff.auto_adjust ? 1 : 0,
      eff.max_mean_gyro_radps, eff.max_peak_gyro_radps, eff.max_acc_std_mps2,
      eff.max_flow_coh_rate_pxps, eff.max_flow_med_rate_pxps, eff.max_flow_p75_rate_pxps,
      eff.sigma_vel_mps, eff.sigma_pos_m);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetMotionMetrics(
    JNIEnv *env, jclass, jlong h, jdoubleArray outJ) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !outJ) return JNI_FALSE;
  const jsize len = env->GetArrayLength(outJ);
  if (len < 8) return JNI_FALSE;
  ZuptMotionSample m;
  ZuptConfig eff;
  double zupt_w = 0.0;
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    m = st->last_motion;
    eff = st->zupt_eff_cfg;
    zupt_w = st->initialized ? st->zupt_weight : 0.0;
  }
  if (!m.valid) return JNI_FALSE;
  jdouble out17[17] = {
      m.mean_gyro_radps,
      m.peak_gyro_radps,
      m.acc_std_mps2,
      m.flow_coh_rate_pxps,
      m.flow_med_rate_pxps,
      m.flow_p75_rate_pxps,
      static_cast<double>(m.flow_count),
      zupt_w,
      m.scene_depth_m,
      m.vis_speed_mps,
      m.anchor_active ? m.anchor_disp_px : -1.0,
      m.anchor_broken ? 1.0 : 0.0,
      eff.max_mean_gyro_radps,
      eff.max_acc_std_mps2,
      eff.max_flow_coh_rate_pxps,
      eff.max_flow_med_rate_pxps,
      eff.max_flow_p75_rate_pxps,
  };
  const jsize n_copy = (len >= 17) ? 17 : ((len >= 12) ? 12 : 8);
  env->SetDoubleArrayRegion(outJ, 0, n_copy, out17);
  return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioZuptTuneStartRecord(
    JNIEnv *, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed)) return;
  Eigen::Vector3d cur_ba = Eigen::Vector3d::Zero();
  Eigen::Vector3d cur_bg = Eigen::Vector3d::Zero();
  bool has_init = false;
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    // Prefer calibrated disk IMU bias prior so headless replay is not polluted by drifted live ba.
    if (st->has_disk_prior) {
      has_init = true;
      cur_ba = st->disk_prior_ba;
      cur_bg = st->disk_prior_bg;
    } else if (st->initialized && st->ba.allFinite() && st->bg.allFinite() &&
               st->ba.norm() < 0.8 && st->bg.norm() < 0.15) {
      has_init = true;
      cur_ba = st->ba;
      cur_bg = st->bg;
    }
  }
  std::vector<ImuSample> pre_imu;
  {
    std::lock_guard<std::mutex> ilk(st->imu_mtx);
    pre_imu.assign(st->recent_imu.begin(), st->recent_imu.end());
  }
  {
    std::lock_guard<std::mutex> tlk(st->tune_mtx);
    st->tune_imu.clear();
    st->tune_frames.clear();
    st->tune_imu.reserve(24000);
    st->tune_frames.reserve(1200);
    st->tune_imu.insert(st->tune_imu.end(), pre_imu.begin(), pre_imu.end());
    st->tune_prior_ba = cur_ba;
    st->tune_prior_bg = cur_bg;
    st->tune_has_prior = has_init;
    st->tune_cancel.store(false, std::memory_order_relaxed);
    st->tune_trials_done.store(0, std::memory_order_relaxed);
    st->tune_trials_total.store(0, std::memory_order_relaxed);
    st->tune_recording.store(true, std::memory_order_release);
  }
  __android_log_print(ANDROID_LOG_INFO, VTAG,
                      "ZUPT Auto-Tune capture started (pre_imu=%zu prior=%d)",
                      pre_imu.size(), has_init ? 1 : 0);
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioZuptTuneStopRecord(
    JNIEnv *env, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  jint counts[2] = {0, 0};
  if (st) {
    std::lock_guard<std::mutex> tlk(st->tune_mtx);
    st->tune_recording.store(false, std::memory_order_release);
    counts[0] = static_cast<jint>(st->tune_imu.size());
    counts[1] = static_cast<jint>(st->tune_frames.size());
  }
  jintArray out = env->NewIntArray(2);
  if (out) env->SetIntArrayRegion(out, 0, 2, counts);
  return out;
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioZuptTuneCancel(
    JNIEnv *, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st) return;
  st->tune_recording.store(false, std::memory_order_relaxed);
  st->tune_cancel.store(true, std::memory_order_relaxed);
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioZuptTuneGetProgress(
    JNIEnv *env, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  jint prog[2] = {0, 0};
  if (st) {
    prog[0] = st->tune_trials_done.load(std::memory_order_relaxed);
    prog[1] = st->tune_trials_total.load(std::memory_order_relaxed);
  }
  jintArray out = env->NewIntArray(2);
  if (out) env->SetIntArrayRegion(out, 0, 2, prog);
  return out;
}

/**
 * Headless closed-loop SuperVINS replay auto-tuner against optical ChArUco ground truth.
 * Evaluates Stage-1 ([0]=ZUPT OFF, [1]=Current, [2..11]=Auto-Adjust grid) + Stage-2 (3 local
 * refinements around the Stage-1 winner) on the buffered (IMU + tracked featureFrame) stream.
 *
 * Writes 24 doubles to [outResultJ]:
 *   [0]  best_enabled (0/1)        [1]  best_auto_adjust (0/1)
 *   [2]  best_flow_coh_pxps        [3]  best_sigma_vel_mps         [4] best_sigma_pos_m
 *   [5]  best_ate_mm               [6]  best_still_drift_mm        [7] best_slow_step_rms_mm
 *   [8]  best_max_snap_mm          [9]  best_score_mm              [10] best_matched_frames
 *   [11] off_ate_mm                [12] off_still_drift_mm         [13] off_max_snap_mm       [14] off_score_mm
 *   [15] cur_ate_mm                [16] cur_still_drift_mm         [17] cur_max_snap_mm       [18] cur_score_mm
 *   [19] total_trials_run          [20] elapsed_sec                [21] best_reboots
 *   [22] gt_span_sec               [23] best_p95_step_err_mm
 */
extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioZuptTuneRun(
    JNIEnv *env, jclass, jlong h,
    jdoubleArray gtTsJ, jdoubleArray gtXyzJ,
    jboolean curEnabled, jboolean curAutoAdjust,
    jdouble curFlowCoh, jdouble curFlowMed, jdouble curFlowP75,
    jdouble curMeanGyro, jdouble curPeakGyro, jdouble curAccStd,
    jdouble curSigmaVel, jdouble curSigmaPos,
    jdoubleArray outResultJ) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !gtTsJ || !gtXyzJ || !outResultJ) return JNI_FALSE;
  if (env->GetArrayLength(outResultJ) < 24) return JNI_FALSE;

  const jsize n_gt = env->GetArrayLength(gtTsJ);
  if (n_gt < 35 || env->GetArrayLength(gtXyzJ) < n_gt * 3) return JNI_FALSE;

  std::vector<double> gt_ts_raw(static_cast<size_t>(n_gt));
  std::vector<double> gt_xyz_raw(static_cast<size_t>(n_gt) * 3);
  env->GetDoubleArrayRegion(gtTsJ, 0, n_gt, gt_ts_raw.data());
  env->GetDoubleArrayRegion(gtXyzJ, 0, n_gt * 3, gt_xyz_raw.data());

  std::vector<supervins::ZuptPoseSample> gt_pts;
  gt_pts.reserve(static_cast<size_t>(n_gt));
  for (jsize i = 0; i < n_gt; ++i) {
    const double t = gt_ts_raw[i];
    const Eigen::Vector3d p(gt_xyz_raw[i * 3 + 0], gt_xyz_raw[i * 3 + 1], gt_xyz_raw[i * 3 + 2]);
    if (std::isfinite(t) && p.allFinite() && (gt_pts.empty() || t > gt_pts.back().ts)) {
      gt_pts.push_back(supervins::ZuptPoseSample{t, p});
    }
  }
  if (gt_pts.size() < 35) return JNI_FALSE;

  std::vector<ImuSample> imu_copy;
  std::vector<VioState::RecordedFeatureFrame> frames_copy;
  Eigen::Vector3d prior_ba = Eigen::Vector3d::Zero();
  Eigen::Vector3d prior_bg = Eigen::Vector3d::Zero();
  bool has_prior = false;
  {
    std::lock_guard<std::mutex> tlk(st->tune_mtx);
    st->tune_recording.store(false, std::memory_order_release);
    imu_copy = st->tune_imu;
    frames_copy = st->tune_frames;
    prior_ba = st->tune_prior_ba;
    prior_bg = st->tune_prior_bg;
    has_prior = st->tune_has_prior;
  }
  if (imu_copy.size() < 200 || frames_copy.size() < 60) {
    __android_log_print(ANDROID_LOG_WARN, VTAG,
                        "ZUPT Auto-Tune insufficient data: imu=%zu frames=%zu gt=%zu",
                        imu_copy.size(), frames_copy.size(), gt_pts.size());
    return JNI_FALSE;
  }

  ZuptConfig cur_cfg;
  cur_cfg.enabled = (curEnabled == JNI_TRUE);
  cur_cfg.auto_adjust = (curAutoAdjust == JNI_TRUE);
  if (std::isfinite(curMeanGyro) && curMeanGyro > 0.0) cur_cfg.max_mean_gyro_radps = curMeanGyro;
  if (std::isfinite(curPeakGyro) && curPeakGyro > 0.0) cur_cfg.max_peak_gyro_radps = curPeakGyro;
  if (std::isfinite(curAccStd) && curAccStd > 0.0) cur_cfg.max_acc_std_mps2 = curAccStd;
  if (std::isfinite(curFlowCoh) && curFlowCoh > 0.0) cur_cfg.max_flow_coh_rate_pxps = curFlowCoh;
  if (std::isfinite(curFlowMed) && curFlowMed > 0.0) cur_cfg.max_flow_med_rate_pxps = curFlowMed;
  if (std::isfinite(curFlowP75) && curFlowP75 > 0.0) cur_cfg.max_flow_p75_rate_pxps = curFlowP75;
  if (std::isfinite(curSigmaVel) && curSigmaVel > 0.0) cur_cfg.sigma_vel_mps = curSigmaVel;
  cur_cfg.sigma_pos_m = (std::isfinite(curSigmaPos) && curSigmaPos > 0.0) ? curSigmaPos : 0.0;

  // Use the exact analysis (Wide) camera extrinsic lever arm so replayed positions match
  // ChArUco CAM_X/Y/Z with 0.0 mm lever-arm offset across all 4 modes (Stereo UW+Wide,
  // Stereo Wide+UW, Mono Wide, Mono UW).
  const Eigen::Vector3d t_IC_wide =
      (st->cfg.cam0_is_uw && st->cfg.has_cam1_extrinsic) ? st->t_IC1 : st->t_IC;

  auto stage1 = supervins::buildZuptAutoTuneStage1(cur_cfg);
  const int planned_total = static_cast<int>(stage1.size()) + 3;
  st->tune_trials_done.store(0, std::memory_order_relaxed);
  st->tune_trials_total.store(planned_total, std::memory_order_relaxed);
  st->tune_cancel.store(false, std::memory_order_relaxed);
  st->tune_solving.store(true, std::memory_order_release);

  // Wait for any in-flight live frontend/backend frame to exit cleanly before spawning replay threads
  // so 100% of performance cores serve replay and static factor matrices are never mutated mid-run.
  {
    std::lock_guard<std::mutex> flk(st->frame_mtx);
    std::lock_guard<std::mutex> ebk(st->est_backend_mtx);
  }

  struct SolveGuard {
    VioState *s;
    ~SolveGuard() {
      if (!s->shutting_down.load(std::memory_order_relaxed)) {
        // Reset live Estimator, frontend tracks, loop map, and queued jobs on a clean slate
        // with the calibrated disk bias prior (not drifted live ba) and re-seeded recent IMU.
        std::lock_guard<std::mutex> flk(s->frame_mtx);
        std::lock_guard<std::mutex> blk(s->backend_mtx);
        std::lock_guard<std::mutex> ebk(s->est_backend_mtx);
        std::lock_guard<std::mutex> ilk(s->imu_mtx);
        std::lock_guard<std::mutex> slk(s->state_mtx);
        s->backend_queue.clear();
        s->prev_cam1_un.clear();
        s->prev_cam1_ts = -1.0;
        s->last_cam_ts = -1.0;
        s->pending_frontend_reset.store(false, std::memory_order_release);
        supervins::CameraModel cam;
        cam.fx = s->cfg.fx; cam.fy = s->cfg.fy; cam.cx = s->cfg.cx; cam.cy = s->cfg.cy;
        cam.k1 = s->cfg.k1; cam.k2 = s->cfg.k2; cam.p1 = s->cfg.p1; cam.p2 = s->cfg.p2;
        cam.width = s->cfg.width; cam.height = s->cfg.height;
        s->frontend.reset(cam);
        if (s->est) {
          s->est->clearState();
          s->est->setParameter(false);
          if (s->has_disk_prior) {
            s->est->setInitialBiasPrior(s->disk_prior_ba, s->disk_prior_bg);
          }
          s->est->setZuptConfig(s->zupt_cfg);
          const double seed_from = std::max(0.0, s->last_imu_ts - 0.15);
          for (const auto &im : s->recent_imu) {
            if (im.ts >= seed_from) {
              s->est->inputIMU(im.ts, im.acc, im.gyr);
            }
          }
        }
        if (s->loop_closer) {
          s->loop_closer->reset();
        }
        s->pending_persistent_map_reset.store(true, std::memory_order_release);
        s->local_map_size.store(0, std::memory_order_relaxed);
        s->local_map_frozen.store(0, std::memory_order_relaxed);
        s->local_map_hits.store(0, std::memory_order_relaxed);
        s->local_map_active_inliers.store(0, std::memory_order_relaxed);
        s->local_map_ba_locked.store(false, std::memory_order_relaxed);
        s->initialized = false;
        s->init_ready_to_move = false;
        s->zupt_active = false;
        s->zupt_weight = 0.0;
        s->state_history.clear();
        s->predicted_pts_snapshot.clear();
        s->landmarks_world_xyz.clear();
        s->reboot_epoch_.fetch_add(1, std::memory_order_acq_rel);
        s->tune_solving.store(false, std::memory_order_release);
      } else {
        s->tune_solving.store(false, std::memory_order_release);
      }
      s->backend_space_cv.notify_all();
      s->backend_cv.notify_all();
      std::lock_guard<std::mutex> tlk(s->tune_mtx);
      s->tune_imu.clear();
      s->tune_frames.clear();
      s->tune_imu.shrink_to_fit();
      s->tune_frames.shrink_to_fit();
    }
  } guard{st};

  const auto t_start = std::chrono::steady_clock::now();

  auto runTrial = [&](const ZuptConfig &cand) -> supervins::ZuptTuneMetrics {
    if (st->shutting_down.load(std::memory_order_relaxed) ||
        st->tune_cancel.load(std::memory_order_relaxed)) {
      return supervins::ZuptTuneMetrics{};
    }
    auto est = std::make_unique<Estimator>();
    est->setCeresNumThreads(1);
    est->setSolverTimeOverride(0.12);  // Prevent premature 28 ms Ceres cutoffs across 4x1-thread workers
    est->setParameter(false);
    if (has_prior) {
      est->setInitialBiasPrior(prior_ba, prior_bg);
    }
    est->setZuptConfig(cand);

    std::vector<supervins::ZuptPoseSample> vio_pts;
    vio_pts.reserve(frames_copy.size());
    size_t imu_idx = 0;
    bool was_init = false;
    int reboots = 0;

    for (size_t fi = 0; fi < frames_copy.size(); ++fi) {
      if (st->shutting_down.load(std::memory_order_relaxed) ||
          st->tune_cancel.load(std::memory_order_relaxed)) {
        return supervins::ZuptTuneMetrics{};
      }
      const auto &fr = frames_copy[fi];
      const double need_imu_t = fr.ts + est->td + 0.005;
      while (imu_idx < imu_copy.size() && imu_copy[imu_idx].ts <= need_imu_t) {
        est->inputIMU(imu_copy[imu_idx].ts, imu_copy[imu_idx].acc, imu_copy[imu_idx].gyr);
        ++imu_idx;
      }
      const double prev_before = est->prevTime;
      est->inputFeature(fr.ts, fr.packet, fr.cam0_readout_sec);
      if (est->prevTime == prev_before) {
        std::lock_guard<std::mutex> blk(est->mBuf);
        while (!est->featureBuf.empty()) est->featureBuf.pop();
        continue;
      }
      const bool is_init = (est->solver_flag.load(std::memory_order_relaxed) == Estimator::NON_LINEAR);
      if (was_init && !is_init) ++reboots;
      was_init = is_init;
      if (is_init) {
        const int idx = std::max(0, std::min(WINDOW_SIZE, est->frame_count));
        const Eigen::Vector3d p_wide = est->Ps[idx] + est->Rs[idx] * t_IC_wide;
        if (p_wide.allFinite()) {
          vio_pts.push_back(supervins::ZuptPoseSample{fr.ts, p_wide});
        }
      }
    }
    return supervins::evaluateZuptReplayAgainstGt(vio_pts, gt_pts, reboots);
  };

  auto runBatchParallel = [&](const std::vector<ZuptConfig> &batch, int total_hint)
      -> std::vector<supervins::ZuptTuneMetrics> {
    std::vector<supervins::ZuptTuneMetrics> metrics(batch.size());
    if (batch.empty()) return metrics;
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t max_workers = static_cast<size_t>(std::max(1u, std::min(4u, hw ? hw : 4u)));
    const size_t n_workers = std::min(batch.size(), max_workers);
    std::atomic<size_t> next_i{0};
    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (size_t w = 0; w < n_workers; ++w) {
      workers.emplace_back([&, w]() {
        for (;;) {
          if (st->shutting_down.load(std::memory_order_relaxed) ||
              st->tune_cancel.load(std::memory_order_relaxed)) {
            return;
          }
          const size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
          if (i >= batch.size()) return;
          const auto &c = batch[i];
          const auto m = runTrial(c);
          metrics[i] = m;
          const int done_now = st->tune_trials_done.fetch_add(1, std::memory_order_relaxed) + 1;
          __android_log_print(
              ANDROID_LOG_INFO, VTAG,
              "ZUPT Auto-Tune trial %d/%d (w%zu): en=%d auto=%d flow=%.1f sigV=%.3f sigP=%.4f -> "
              "valid=%d n=%d ATE=%.2fmm still=%.2fmm slow=%.2fmm snap=%.2fmm score=%.2f",
              done_now, total_hint, w, c.enabled ? 1 : 0, c.auto_adjust ? 1 : 0,
              c.max_flow_coh_rate_pxps, c.sigma_vel_mps, c.sigma_pos_m,
              m.valid ? 1 : 0, m.matched, m.ate_rmse_mm, m.still_drift_mm,
              m.slow_step_rms_mm, m.max_snap_mm, m.score_mm);
        }
      });
    }
    for (auto &th : workers) {
      if (th.joinable()) th.join();
    }
    return metrics;
  };

  std::vector<std::pair<ZuptConfig, supervins::ZuptTuneMetrics>> results;
  results.reserve(static_cast<size_t>(planned_total));

  int best_idx = -1;
  int best_on_idx = -1;
  int max_matched = 0;

  const auto stage1_metrics = runBatchParallel(stage1, planned_total);
  if (st->shutting_down.load(std::memory_order_relaxed) ||
      st->tune_cancel.load(std::memory_order_relaxed)) {
    return JNI_FALSE;
  }
  for (size_t i = 0; i < stage1.size(); ++i) {
    results.push_back(std::make_pair(stage1[i], stage1_metrics[i]));
    if (stage1_metrics[i].valid && stage1_metrics[i].matched > max_matched) {
      max_matched = stage1_metrics[i].matched;
    }
  }

  // Pick Stage-1 winner (requiring >= 70% of max matched frames so a late-init trial can't cheat).
  const int min_matched = std::max(35, (max_matched * 7) / 10);
  for (int i = 0; i < static_cast<int>(results.size()); ++i) {
    const auto &m = results[i].second;
    if (!m.valid || m.matched < min_matched) continue;
    if (best_idx < 0 || m.score_mm < results[best_idx].second.score_mm) best_idx = i;
    if (results[i].first.enabled &&
        (best_on_idx < 0 || m.score_mm < results[best_on_idx].second.score_mm)) {
      best_on_idx = i;
    }
  }

  // Stage-2 local refinement around the best Stage-1 ZUPT-ON candidate (3 parallel workers).
  if (best_on_idx >= 0) {
    auto stage2 = supervins::buildZuptAutoTuneStage2(results[best_on_idx].first);
    const int final_total = static_cast<int>(stage1.size() + stage2.size());
    st->tune_trials_total.store(final_total, std::memory_order_relaxed);
    const auto stage2_metrics = runBatchParallel(stage2, final_total);
    if (st->shutting_down.load(std::memory_order_relaxed) ||
        st->tune_cancel.load(std::memory_order_relaxed)) {
      return JNI_FALSE;
    }
    for (size_t i = 0; i < stage2.size(); ++i) {
      results.push_back(std::make_pair(stage2[i], stage2_metrics[i]));
      const auto &m = stage2_metrics[i];
      if (m.valid && m.matched >= min_matched &&
          (best_idx < 0 || m.score_mm < results[best_idx].second.score_mm)) {
        best_idx = static_cast<int>(results.size()) - 1;
      }
    }
  }

  if (best_idx < 0 || results.size() < 2) return JNI_FALSE;

  const double elapsed_sec = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - t_start).count();
  const auto &win_cfg = results[best_idx].first;
  const auto &win_m = results[best_idx].second;
  const auto &off_m = results[0].second;
  const auto &cur_m = results[1].second;

  jdouble out24[24] = {
      win_cfg.enabled ? 1.0 : 0.0,
      win_cfg.auto_adjust ? 1.0 : 0.0,
      win_cfg.max_flow_coh_rate_pxps,
      win_cfg.sigma_vel_mps,
      win_cfg.sigma_pos_m,
      win_m.ate_rmse_mm,
      win_m.still_drift_mm,
      win_m.slow_step_rms_mm,
      win_m.max_snap_mm,
      win_m.score_mm,
      static_cast<double>(win_m.matched),
      off_m.ate_rmse_mm,
      off_m.still_drift_mm,
      off_m.max_snap_mm,
      off_m.score_mm,
      cur_m.ate_rmse_mm,
      cur_m.still_drift_mm,
      cur_m.max_snap_mm,
      cur_m.score_mm,
      static_cast<double>(results.size()),
      elapsed_sec,
      static_cast<double>(win_m.reboots),
      win_m.span_sec,
      win_m.p95_step_err_mm,
  };
  env->SetDoubleArrayRegion(outResultJ, 0, 24, out24);
  return JNI_TRUE;
}

/**
 * Headless closed-loop SuperVINS replay tuner for Accelerometer Trust (ACC_N scale) against a
 * known-distance (~30 cm) optical ChArUco ground-truth travel.
 *
 * Uses per-thread ScopedImuNoiseOverride (100% thread-safe across 4 parallel replay workers!)
 * with ZUPT disabled during replay so pure visual-inertial scale & 30 cm travel accuracy decide
 * the optimal accelerometer noise multiplier.
 *
 * Writes 22 doubles to [outResultJ]:
 *   [0]  best_acc_scale      [1]  best_acc_n          [2]  best_ate_mm
 *   [3]  best_dist_err_mm    [4]  best_scale_err_pct  [5]  best_scale_ratio
 *   [6]  best_step_rms_mm    [7]  best_max_snap_mm    [8]  best_score_mm
 *   [9]  best_matched        [10] best_reboots
 *   [11] gt_span_cm          [12] gt_path_cm          [13] best_vio_span_cm
 *   [14] tight1x_ate_mm      [15] tight1x_dist_err_mm [16] tight1x_scale_err_pct [17] tight1x_score_mm
 *   [18] cur_ate_mm          [19] cur_dist_err_mm     [20] cur_score_mm
 *   [21] total_trials_run
 */
extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioImuTrustTuneRun(
    JNIEnv *env, jclass, jlong h,
    jdoubleArray gtTsJ, jdoubleArray gtXyzJ,
    jdouble curAccScale, jdouble curGyrScale,
    jdoubleArray outResultJ) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !gtTsJ || !gtXyzJ || !outResultJ) return JNI_FALSE;
  if (env->GetArrayLength(outResultJ) < 22) return JNI_FALSE;

  const jsize n_gt = env->GetArrayLength(gtTsJ);
  if (n_gt < 25 || env->GetArrayLength(gtXyzJ) < n_gt * 3) return JNI_FALSE;

  std::vector<double> gt_ts_raw(static_cast<size_t>(n_gt));
  std::vector<double> gt_xyz_raw(static_cast<size_t>(n_gt) * 3);
  env->GetDoubleArrayRegion(gtTsJ, 0, n_gt, gt_ts_raw.data());
  env->GetDoubleArrayRegion(gtXyzJ, 0, n_gt * 3, gt_xyz_raw.data());

  std::vector<supervins::ZuptPoseSample> gt_pts;
  gt_pts.reserve(static_cast<size_t>(n_gt));
  for (jsize i = 0; i < n_gt; ++i) {
    const double t = gt_ts_raw[i];
    const Eigen::Vector3d p(gt_xyz_raw[i * 3 + 0], gt_xyz_raw[i * 3 + 1], gt_xyz_raw[i * 3 + 2]);
    if (std::isfinite(t) && p.allFinite() && (gt_pts.empty() || t > gt_pts.back().ts)) {
      gt_pts.push_back(supervins::ZuptPoseSample{t, p});
    }
  }
  if (gt_pts.size() < 25) return JNI_FALSE;

  std::vector<ImuSample> imu_copy;
  std::vector<VioState::RecordedFeatureFrame> frames_copy;
  Eigen::Vector3d prior_ba = Eigen::Vector3d::Zero();
  Eigen::Vector3d prior_bg = Eigen::Vector3d::Zero();
  bool has_prior = false;
  {
    std::lock_guard<std::mutex> tlk(st->tune_mtx);
    st->tune_recording.store(false, std::memory_order_release);
    imu_copy = st->tune_imu;
    frames_copy = st->tune_frames;
    prior_ba = st->tune_prior_ba;
    prior_bg = st->tune_prior_bg;
    has_prior = st->tune_has_prior;
  }
  if (imu_copy.size() < 200 || frames_copy.size() < 40) {
    __android_log_print(ANDROID_LOG_WARN, VTAG,
                        "IMU Trust 30cm Tune insufficient data: imu=%zu frames=%zu gt=%zu",
                        imu_copy.size(), frames_copy.size(), gt_pts.size());
    return JNI_FALSE;
  }

  const Eigen::Vector3d t_IC_wide =
      (st->cfg.cam0_is_uw && st->cfg.has_cam1_extrinsic) ? st->t_IC1 : st->t_IC;
  const double base_acc_n = st->cfg.acc_n;
  const double base_acc_w = st->cfg.acc_w;
  const double base_gyr_n = st->cfg.gyr_n;
  const double base_gyr_w = st->cfg.gyr_w;
  const double g_sc = std::clamp(double(curGyrScale), 0.4, 6.0);
  const double eff_gyr_n = std::clamp(base_gyr_n * g_sc, 0.002, 0.12);
  const double eff_gyr_w = std::clamp(base_gyr_w, 0.0002, 0.02);

  auto stage1 = supervins::buildImuTrustStage1(curAccScale);
  const int planned_total = static_cast<int>(stage1.size()) + 4;
  st->tune_trials_done.store(0, std::memory_order_relaxed);
  st->tune_trials_total.store(planned_total, std::memory_order_relaxed);
  st->tune_cancel.store(false, std::memory_order_relaxed);
  st->tune_solving.store(true, std::memory_order_release);

  {
    std::lock_guard<std::mutex> flk(st->frame_mtx);
    std::lock_guard<std::mutex> ebk(st->est_backend_mtx);
  }

  struct ImuSolveGuard {
    VioState *s;
    ~ImuSolveGuard() {
      if (!s->shutting_down.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> flk(s->frame_mtx);
        std::lock_guard<std::mutex> blk(s->backend_mtx);
        std::lock_guard<std::mutex> ebk(s->est_backend_mtx);
        std::lock_guard<std::mutex> ilk(s->imu_mtx);
        std::lock_guard<std::mutex> slk(s->state_mtx);
        s->backend_queue.clear();
        s->prev_cam1_un.clear();
        s->prev_cam1_ts = -1.0;
        s->last_cam_ts = -1.0;
        s->pending_frontend_reset.store(false, std::memory_order_release);
        supervins::CameraModel cam;
        cam.fx = s->cfg.fx; cam.fy = s->cfg.fy; cam.cx = s->cfg.cx; cam.cy = s->cfg.cy;
        cam.k1 = s->cfg.k1; cam.k2 = s->cfg.k2; cam.p1 = s->cfg.p1; cam.p2 = s->cfg.p2;
        cam.width = s->cfg.width; cam.height = s->cfg.height;
        s->frontend.reset(cam);
        if (s->est) {
          s->est->clearState();
          s->est->setParameter(false);
          if (s->has_disk_prior) s->est->setInitialBiasPrior(s->disk_prior_ba, s->disk_prior_bg);
          s->est->setZuptConfig(s->zupt_cfg);
          const double seed_from = std::max(0.0, s->last_imu_ts - 0.15);
          for (const auto &im : s->recent_imu) {
            if (im.ts >= seed_from) {
              s->est->inputIMU(im.ts, im.acc, im.gyr);
            }
          }
        }
        if (s->loop_closer) s->loop_closer->reset();
        s->pending_persistent_map_reset.store(true, std::memory_order_release);
        s->local_map_size.store(0, std::memory_order_relaxed);
        s->local_map_frozen.store(0, std::memory_order_relaxed);
        s->local_map_hits.store(0, std::memory_order_relaxed);
        s->local_map_active_inliers.store(0, std::memory_order_relaxed);
        s->local_map_ba_locked.store(false, std::memory_order_relaxed);
        s->initialized = false;
        s->init_ready_to_move = false;
        s->zupt_active = false;
        s->zupt_weight = 0.0;
        s->state_history.clear();
        s->predicted_pts_snapshot.clear();
        s->landmarks_world_xyz.clear();
        s->reboot_epoch_.fetch_add(1, std::memory_order_acq_rel);
        s->tune_solving.store(false, std::memory_order_release);
      } else {
        s->tune_solving.store(false, std::memory_order_release);
      }
      s->backend_space_cv.notify_all();
      s->backend_cv.notify_all();
      std::lock_guard<std::mutex> tlk(s->tune_mtx);
      s->tune_imu.clear();
      s->tune_frames.clear();
      s->tune_imu.shrink_to_fit();
      s->tune_frames.shrink_to_fit();
    }
  } guard{st};

  auto runTrial = [&](double acc_scale) -> supervins::ImuTrustMetrics {
    if (st->shutting_down.load(std::memory_order_relaxed) ||
        st->tune_cancel.load(std::memory_order_relaxed)) {
      return supervins::ImuTrustMetrics{};
    }
    const double a_sc = std::clamp(acc_scale, 0.8, 16.0);
    const double eff_acc_n = std::clamp(base_acc_n * a_sc, 0.03, 2.00);
    const double eff_acc_w = std::clamp(base_acc_w, 0.002, 0.05);
    ScopedImuNoiseOverride noise_scope(eff_acc_n, eff_acc_w, eff_gyr_n, eff_gyr_w);

    auto est = std::make_unique<Estimator>();
    est->setCeresNumThreads(1);
    est->setSolverTimeOverride(0.12);
    est->setParameter(false);
    if (has_prior) {
      est->setInitialBiasPrior(prior_ba, prior_bg);
    }
    // Keep ZUPT OFF during 30 cm travel replay so pure visual-inertial scale/position accuracy is measured.
    ZuptConfig zupt_off;
    zupt_off.enabled = false;
    est->setZuptConfig(zupt_off);

    std::vector<supervins::ZuptPoseSample> vio_pts;
    vio_pts.reserve(frames_copy.size());
    size_t imu_idx = 0;
    bool was_init = false;
    int reboots = 0;

    for (size_t fi = 0; fi < frames_copy.size(); ++fi) {
      if (st->shutting_down.load(std::memory_order_relaxed) ||
          st->tune_cancel.load(std::memory_order_relaxed)) {
        return supervins::ImuTrustMetrics{};
      }
      const auto &fr = frames_copy[fi];
      const double need_imu_t = fr.ts + est->td + 0.005;
      while (imu_idx < imu_copy.size() && imu_copy[imu_idx].ts <= need_imu_t) {
        est->inputIMU(imu_copy[imu_idx].ts, imu_copy[imu_idx].acc, imu_copy[imu_idx].gyr);
        ++imu_idx;
      }
      const double prev_before = est->prevTime;
      est->inputFeature(fr.ts, fr.packet, fr.cam0_readout_sec);
      if (est->prevTime == prev_before) {
        std::lock_guard<std::mutex> blk(est->mBuf);
        while (!est->featureBuf.empty()) est->featureBuf.pop();
        continue;
      }
      const bool is_init = (est->solver_flag.load(std::memory_order_relaxed) == Estimator::NON_LINEAR);
      if (was_init && !is_init) ++reboots;
      was_init = is_init;
      if (is_init) {
        const int idx = std::max(0, std::min(WINDOW_SIZE, est->frame_count));
        const Eigen::Vector3d p_wide = est->Ps[idx] + est->Rs[idx] * t_IC_wide;
        if (p_wide.allFinite()) {
          vio_pts.push_back(supervins::ZuptPoseSample{fr.ts, p_wide});
        }
      }
    }
    return supervins::evaluateImuTrustReplayAgainstGt(vio_pts, gt_pts, reboots);
  };

  auto runBatchParallel = [&](const std::vector<double> &batch, int total_hint)
      -> std::vector<supervins::ImuTrustMetrics> {
    std::vector<supervins::ImuTrustMetrics> metrics(batch.size());
    if (batch.empty()) return metrics;
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t max_workers = static_cast<size_t>(std::max(1u, std::min(4u, hw ? hw : 4u)));
    const size_t n_workers = std::min(batch.size(), max_workers);
    std::atomic<size_t> next_i{0};
    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (size_t w = 0; w < n_workers; ++w) {
      workers.emplace_back([&, w]() {
        for (;;) {
          if (st->shutting_down.load(std::memory_order_relaxed) ||
              st->tune_cancel.load(std::memory_order_relaxed)) {
            return;
          }
          const size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
          if (i >= batch.size()) return;
          const double sc = batch[i];
          const auto m = runTrial(sc);
          metrics[i] = m;
          const int done_now = st->tune_trials_done.fetch_add(1, std::memory_order_relaxed) + 1;
          __android_log_print(
              ANDROID_LOG_INFO, VTAG,
              "IMU Trust 30cm trial %d/%d (w%zu): acc=%.2fx(%.3f) -> valid=%d span=%.1f/%.1fcm "
              "distErr=%.1fmm scale=%.2f%% ate=%.1fmm step=%.2fmm reb=%d score=%.2fmm",
              done_now, total_hint, w, sc, std::clamp(base_acc_n * sc, 0.03, 2.00),
              m.valid ? 1 : 0, m.vio_span_cm, m.gt_span_cm, m.dist_err_mm, m.scale_err_pct,
              m.ate_rmse_mm, m.step_rms_mm, m.reboots, m.score_mm);
        }
      });
    }
    for (auto &th : workers) {
      if (th.joinable()) th.join();
    }
    return metrics;
  };

  std::vector<std::pair<double, supervins::ImuTrustMetrics>> results;
  results.reserve(static_cast<size_t>(planned_total));

  const auto stage1_metrics = runBatchParallel(stage1, planned_total);
  if (st->shutting_down.load(std::memory_order_relaxed) ||
      st->tune_cancel.load(std::memory_order_relaxed)) {
    return JNI_FALSE;
  }

  int max_matched = 0;
  for (size_t i = 0; i < stage1.size(); ++i) {
    results.emplace_back(stage1[i], stage1_metrics[i]);
    if (stage1_metrics[i].valid && stage1_metrics[i].matched > max_matched) {
      max_matched = stage1_metrics[i].matched;
    }
  }
  const int min_matched = std::max(25, (max_matched * 7) / 10);
  int best_idx = -1;
  for (int i = 0; i < static_cast<int>(results.size()); ++i) {
    const auto &m = results[i].second;
    if (!m.valid || m.matched < min_matched) continue;
    if (best_idx < 0 || m.score_mm < results[best_idx].second.score_mm) best_idx = i;
  }

  // Stage-2 local refinement around the Stage-1 winner
  if (best_idx >= 0) {
    auto stage2 = supervins::buildImuTrustStage2(results[best_idx].first, stage1);
    const int final_total = static_cast<int>(stage1.size() + stage2.size());
    st->tune_trials_total.store(final_total, std::memory_order_relaxed);
    const auto stage2_metrics = runBatchParallel(stage2, final_total);
    if (st->shutting_down.load(std::memory_order_relaxed) ||
        st->tune_cancel.load(std::memory_order_relaxed)) {
      return JNI_FALSE;
    }
    for (size_t i = 0; i < stage2.size(); ++i) {
      results.emplace_back(stage2[i], stage2_metrics[i]);
      const auto &m = stage2_metrics[i];
      if (m.valid && m.matched >= min_matched && m.score_mm < results[best_idx].second.score_mm) {
        best_idx = static_cast<int>(results.size()) - 1;
      }
    }
  }

  if (best_idx < 0) return JNI_FALSE;

  const double win_sc = results[best_idx].first;
  const double win_acc_n = std::clamp(base_acc_n * win_sc, 0.03, 2.00);
  const auto &win_m = results[best_idx].second;
  const auto &t1_m = results[0].second;
  const auto &cur_m = results[1].second;

  jdouble out22[22] = {
      win_sc,
      win_acc_n,
      win_m.ate_rmse_mm,
      win_m.dist_err_mm,
      win_m.scale_err_pct,
      win_m.scale_ratio,
      win_m.step_rms_mm,
      win_m.max_snap_mm,
      win_m.score_mm,
      static_cast<double>(win_m.matched),
      static_cast<double>(win_m.reboots),
      win_m.gt_span_cm,
      win_m.gt_path_cm,
      win_m.vio_span_cm,
      t1_m.ate_rmse_mm,
      t1_m.dist_err_mm,
      t1_m.scale_err_pct,
      t1_m.score_mm,
      cur_m.ate_rmse_mm,
      cur_m.dist_err_mm,
      cur_m.score_mm,
      static_cast<double>(results.size()),
  };
  env->SetDoubleArrayRegion(outResultJ, 0, 22, out22);
  return JNI_TRUE;
}

/**
 * NEON-accelerated pixel-centered grayscale downsampler for VIO (`1920x1440 -> 640x480` exact
 * 3x3 area box; `960x720 -> 640x480` exact pixel-centered bilinear). Replaces Kotlin loops that
 * spiked to 11–17 ms and allocated 614 KB/frame on `vio-vis`.
 */
extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeDownsampleGray(
    JNIEnv *env, jclass,
    jbyteArray srcJ, jint srcStride, jint srcW, jint srcH,
    jbyteArray dstJ, jint dstW, jint dstH) {
  if (!srcJ || !dstJ || srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0 || srcStride < srcW) {
    return JNI_FALSE;
  }
  const jsize srcLen = env->GetArrayLength(srcJ);
  const jsize dstLen = env->GetArrayLength(dstJ);
  const int64_t needSrc = (int64_t)(srcH - 1) * srcStride + srcW;
  const int64_t needDst = (int64_t)dstW * dstH;
  if (srcLen < needSrc || dstLen < needDst) return JNI_FALSE;

  jbyte *srcPtr = static_cast<jbyte *>(env->GetPrimitiveArrayCritical(srcJ, nullptr));
  if (!srcPtr) return JNI_FALSE;
  jbyte *dstPtr = static_cast<jbyte *>(env->GetPrimitiveArrayCritical(dstJ, nullptr));
  if (!dstPtr) {
    env->ReleasePrimitiveArrayCritical(srcJ, srcPtr, JNI_ABORT);
    return JNI_FALSE;
  }

  const cv::Mat srcMat(srcH, srcW, CV_8UC1, reinterpret_cast<uint8_t *>(srcPtr), (size_t)srcStride);
  cv::Mat dstMat(dstH, dstW, CV_8UC1, reinterpret_cast<uint8_t *>(dstPtr), (size_t)dstW);
  if (srcW == dstW && srcH == dstH) {
    srcMat.copyTo(dstMat);
  } else if (srcW >= dstW * 2 && srcH >= dstH * 2) {
    cv::resize(srcMat, dstMat, cv::Size(dstW, dstH), 0.0, 0.0, cv::INTER_AREA);
  } else {
    cv::resize(srcMat, dstMat, cv::Size(dstW, dstH), 0.0, 0.0, cv::INTER_LINEAR);
  }

  env->ReleasePrimitiveArrayCritical(dstJ, dstPtr, 0);
  env->ReleasePrimitiveArrayCritical(srcJ, srcPtr, JNI_ABORT);
  return JNI_TRUE;
}

/**
 * Zero-copy direct-ByteBuffer variant of nativeDownsampleGray: reads directly from Camera2's
 * native Y plane (e.g. 4080x3060 = 12.5 MB) and writes the NEON-downsampled 960x720 (691 KB)
 * grayscale frame straight into a Java pool, avoiding 100 MB+ heap pools and full-res copies.
 */
extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeDownsampleGrayBuffer(
    JNIEnv *env, jclass,
    jobject srcBufJ, jint srcStride, jint srcW, jint srcH,
    jbyteArray dstJ, jint dstW, jint dstH) {
  if (!srcBufJ || !dstJ || srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0 || srcStride < srcW) {
    return JNI_FALSE;
  }
  void *rawSrc = env->GetDirectBufferAddress(srcBufJ);
  const jlong srcCap = env->GetDirectBufferCapacity(srcBufJ);
  const jsize dstLen = env->GetArrayLength(dstJ);
  const int64_t needSrc = (int64_t)(srcH - 1) * srcStride + srcW;
  const int64_t needDst = (int64_t)dstW * dstH;
  if (!rawSrc || srcCap < needSrc || dstLen < needDst) return JNI_FALSE;

  jbyte *dstPtr = static_cast<jbyte *>(env->GetPrimitiveArrayCritical(dstJ, nullptr));
  if (!dstPtr) return JNI_FALSE;

  const cv::Mat srcMat(srcH, srcW, CV_8UC1, reinterpret_cast<uint8_t *>(rawSrc), (size_t)srcStride);
  cv::Mat dstMat(dstH, dstW, CV_8UC1, reinterpret_cast<uint8_t *>(dstPtr), (size_t)dstW);
  if (srcW == dstW && srcH == dstH) {
    srcMat.copyTo(dstMat);
  } else if (srcW >= dstW * 2 && srcH >= dstH * 2) {
    cv::resize(srcMat, dstMat, cv::Size(dstW, dstH), 0.0, 0.0, cv::INTER_AREA);
  } else {
    cv::resize(srcMat, dstMat, cv::Size(dstW, dstH), 0.0, 0.0, cv::INTER_LINEAR);
  }

  env->ReleasePrimitiveArrayCritical(dstJ, dstPtr, 0);
  return JNI_TRUE;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativePinCurrentThreadToPrime(
    JNIEnv *env, jclass, jstring tagJ) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "prime";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  // Keep caller's existing Android HandlerThread priority (nice_val = 0 leaves priority unchanged).
  return (jint)supervins::pinCurrentThreadToCluster(supervins::CpuCluster::PRIME, tag.c_str(), 0);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativePinCurrentThreadToBig(
    JNIEnv *env, jclass, jstring tagJ) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "big";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  // Route es-proc (and its 2-thread Rayon laser pool) onto dedicated BIG_LASER cores (cpu3..4)
  // so full-res laser extraction never contends with VIO on BIG_VIO (cpu5..6).
  return (jint)supervins::pinCurrentThreadToCluster(supervins::CpuCluster::BIG_LASER, tag.c_str(), 0);
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeSetVioVisNpuBusy(
    JNIEnv *, jclass, jboolean busy) {
  sp_npu_vio_vis_set_busy(busy ? 1 : 0);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativePinCurrentThreadToLittle(
    JNIEnv *env, jclass, jstring tagJ, jint niceVal) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "little";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  return (jint)supervins::pinCurrentThreadToCluster(supervins::CpuCluster::LITTLE, tag.c_str(), (int)niceVal);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeUnpinCurrentThread(
    JNIEnv *env, jclass, jstring tagJ) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "all";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  return (jint)supervins::pinCurrentThreadToCluster(supervins::CpuCluster::ALL_CORES, tag.c_str(), 0);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioPrecomputeStereo(
    JNIEnv *env, jclass, jlong h, jbyteArray gray0J, jbyteArray gray1J, jdouble ts) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !st->stereo_thread.joinable() ||
      !std::isfinite(ts) || !gray0J) {
    return JNI_FALSE;
  }
  const jsize g0Len = env->GetArrayLength(gray0J);
  int g0W = 0, g0H = 0;
  if (g0Len == PYR_W * PYR_H) {
    g0W = PYR_W; g0H = PYR_H;
  } else if (g0Len == CAM_W * CAM_H) {
    g0W = CAM_W; g0H = CAM_H;
  } else {
    return JNI_FALSE;
  }
  int g1W = 0, g1H = 0;
  if (gray1J != nullptr && st->stereo_active && st->stereo_rect_ready) {
    const jsize g1Len = env->GetArrayLength(gray1J);
    if (g1Len == PYR_W * PYR_H) {
      g1W = PYR_W; g1H = PYR_H;
    } else if (g1Len == CAM_W * CAM_H) {
      g1W = CAM_W; g1H = CAM_H;
    }
  }
  const bool wantGray1 = (g1W > 0 && g1H > 0);
  cv::Mat g0(g0H, g0W, CV_8UC1);
  void *p0 = env->GetPrimitiveArrayCritical(gray0J, nullptr);
  if (!p0) return JNI_FALSE;
  std::memcpy(g0.data, p0, (size_t)g0W * (size_t)g0H);
  env->ReleasePrimitiveArrayCritical(gray0J, p0, JNI_ABORT);

  cv::Mat g1;
  if (wantGray1) {
    g1.create(g1H, g1W, CV_8UC1);
    void *p1 = env->GetPrimitiveArrayCritical(gray1J, nullptr);
    if (p1) {
      std::memcpy(g1.data, p1, (size_t)g1W * (size_t)g1H);
      env->ReleasePrimitiveArrayCritical(gray1J, p1, JNI_ABORT);
    } else {
      g1.release();
    }
  }

  std::unique_lock<std::mutex> slk(st->stereo_mtx);
  if (st->stereo_req_pending) {
    // Cancel any stale unclaimed precompute so we don't stall waiting for an abandoned frame.
    st->stereo_cancel.store(true, std::memory_order_release);
  }
  st->stereo_cv.wait(slk, [&] {
    return !st->stereo_req_pending || st->shutting_down.load(std::memory_order_relaxed);
  });
  if (st->shutting_down.load(std::memory_order_relaxed)) return JNI_FALSE;
  st->stereo_cancel.store(false, std::memory_order_release);
  st->stereo_in0 = std::move(g0);
  st->stereo_in1 = std::move(g1);
  st->stereo_pre_ts = ts;
  st->stereo_pre_has_cam1 = !st->stereo_in1.empty();
  st->cam0_pyr.clear();
  st->cam0_pyr_done = false;
  st->stereo_req_pending = true;
  st->stereo_req_done = false;
  slk.unlock();
  st->stereo_cv.notify_one();
  return JNI_TRUE;
}
