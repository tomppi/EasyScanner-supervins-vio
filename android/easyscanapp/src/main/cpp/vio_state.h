#pragma once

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
#include "optical_flow_pyr_pool.h"
#include "parallel_pyrlk.h"
#include "supervins/estimator/estimator.h"
#include "supervins/estimator/parameters.h"
#include "supervins/utility/landmark_quality.h"
#include "vio_landmark_policy.h"
#include "supervins/utility/zupt_autotune.h"
#include "supervins/utility/imu_trust_autotune.h"
#include "supervins_config.h"
#include "supervins_frontend.h"
#include "raco_object_roi.h"
#include "vio_loop_closure.h"
#include "offline_raco_aliked_lg.h"
#include "laser_post_ba_refiner.h"
#include "vk_compute_hub.h"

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
extern "C" void sp_set_track_priors_640(const float *xy, const float *boost, int count);


namespace vio_internal {

constexpr int CAM_W = 640;
constexpr int CAM_H = 480;
constexpr int DEFAULT_PYR_W = 960;
constexpr int DEFAULT_PYR_H = 720;
constexpr int DESC_DIM = 64;

inline bool detectGrayDims(jsize len, int pyr_w, int pyr_h, int &outW, int &outH) {
  if (pyr_w > 0 && pyr_h > 0 && len == static_cast<jsize>(pyr_w) * static_cast<jsize>(pyr_h)) {
    outW = pyr_w;
    outH = pyr_h;
    return true;
  }
  if (len == 1920 * 1440) {
    outW = 1920;
    outH = 1440;
    return true;
  }
  if (len == 1440 * 1080) {
    outW = 1440;
    outH = 1080;
    return true;
  }
  if (len == DEFAULT_PYR_W * DEFAULT_PYR_H) {
    outW = DEFAULT_PYR_W;
    outH = DEFAULT_PYR_H;
    return true;
  }
  if (len == CAM_W * CAM_H) {
    outW = CAM_W;
    outH = CAM_H;
    return true;
  }
  return false;
}

/// Fast bilinear-centered (2*kR+1)x(2*kR+1) grayscale patch extraction around a 640x480 keypoint
/// mapped onto `gray` (960x720 -> scale = 1.5, 1920x1440 -> scale = 3.0). All samples share one
/// fractional offset (fx, fy), so only 4 bilinear weights are computed per keypoint (< 0.2 ms/KF).
template <int kR>
static bool extractPatchSquare(
    const cv::Mat &gray, float u640, float v640, float scale, uint8_t *out) {
  constexpr int kS = 2 * kR + 1;
  if (!out || gray.empty() || gray.type() != CV_8UC1 ||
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
  uint8_t *dst = out;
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

static bool extractPatch15x15(
    const cv::Mat &gray, float u640, float v640, float scale, uint8_t *out225) {
  return extractPatchSquare<supervins::OfflineGlobalRacoBa::kPatchRadius>(gray, u640, v640, scale, out225);
}

static bool extractPatch21x21(
    const cv::Mat &gray, float u640, float v640, float scale, uint8_t *out441) {
  return extractPatchSquare<supervins::OfflineGlobalRacoBa::kWidePatchRadius>(gray, u640, v640, scale, out441);
}

static std::shared_ptr<const std::vector<uint8_t>> copyGrayMatToSharedVec(const cv::Mat &gray) {
  if (gray.empty() || gray.type() != CV_8UC1 || gray.cols <= 0 || gray.rows <= 0) return nullptr;
  const size_t w = static_cast<size_t>(gray.cols);
  const size_t h = static_cast<size_t>(gray.rows);
  auto vec = std::make_shared<std::vector<uint8_t>>(w * h);
  if (gray.isContinuous()) {
    std::memcpy(vec->data(), gray.data, w * h);
  } else {
    for (int r = 0; r < gray.rows; ++r) {
      std::memcpy(vec->data() + static_cast<size_t>(r) * w, gray.ptr<uint8_t>(r), w);
    }
  }
  return vec;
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
  int st_cov = 0;
  double st_epi_gate = 3.0;
  double st_epi_med = 0.0;
  bool st_has_epi_med = false;
  double st_raw_dx_med = 0.0;
  double st_raw_dy_med = 0.0;
  bool st_has_raw_d = false;
  double st_cam1_fx_sc = 1.0;
  double st_cam1_fy_sc = 1.0;
  double st_cam1_dcx = 0.0;
  double st_cam1_dcy = 0.0;
  double cam1_eff_dt_sec = 0.0;
  Eigen::Vector3d omega_imu = Eigen::Vector3d::Zero();
  bool have_omega_imu = false;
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
  std::vector<float> t_desc;
  std::vector<uint8_t> t_desc_valid;
  std::vector<Eigen::Vector3f> t_cov;
  std::vector<float> raw_kp;
  std::vector<float> raw_desc;
  std::vector<float> raw_cov;
  int raw_n = 0;
  cv::Mat gray0_hi;   // Zero-copy ref to immutable 960x720 cam0 gray for BA keyframe patches
  cv::Mat gray1_full; // Conditionally copied full-res Wide (e.g. 1920x1440) luma near 5 cm KFs only
  std::unordered_map<int, cv::Point2f> st_cam1_raw_uv; // Canonical 640x480 raw cam1 pixel seeds (near KFs only)
  uint32_t vio_epoch = 0;
};

struct StereoMatchJob {
  BackendJob base_job;
  bool have_gray1 = false;
  bool run_stereo = false;
  bool is_init_now = false;
  bool near_kf_snapshot = false;
  bool have_gyr = false;
  bool have_vel_cam0 = false;
  bool has_cam0_focus_corr = false;
  double cam1_ro = 0.0;
  double cam1_dt_sec = 0.0;
  double med_depth_m = 0.45;
  Eigen::Matrix3d R_WI_now = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d R_IC1_now = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_IC_now = Eigen::Vector3d::Zero();
  Eigen::Vector3d t_IC1_now = Eigen::Vector3d::Zero();
  Eigen::Vector3d v_IinW_now = Eigen::Vector3d::Zero();
  Eigen::Vector3d omega_cam0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d vel_cam0 = Eigen::Vector3d::Zero();
  std::map<int, Eigen::Vector3d> predicted_pts;
  std::unordered_set<int> new_born_ids;
  supervins::VioPyr pyr0;
  supervins::VioPyr pyr1;
  int pyr_levels = 3;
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
  std::vector<float> landmarks_world_cov6; // 6 floats/pt: symmetric Sigma_3D [xx,xy,xz,yy,yz,zz] (m^2)
  std::vector<float> live_landmarks_world_xyz;
  std::atomic<int64_t> last_landmarks_query_ns{0};
  bool stereo_active = false;
  std::deque<PoseSnapshot> state_history;
  std::map<int, Eigen::Vector3d> predicted_pts_snapshot;
  std::unordered_map<int, Eigen::Vector3d> solved_world_pts_snapshot;
  Eigen::Matrix3d prev_track_R_WC = Eigen::Matrix3d::Identity();
  Eigen::Vector3d prev_track_p_CinW = Eigen::Vector3d::Zero();
  double prev_track_ts = -1.0;
  bool has_prev_track_pose = false;
  struct TrackPoseEntry {
    double ts = -1.0;
    Eigen::Matrix3d R_WC = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_CinW = Eigen::Vector3d::Zero();
  };
  std::deque<TrackPoseEntry> recent_track_poses;
  std::atomic<uint32_t> reboot_epoch_{0};
  std::atomic<bool> pending_frontend_reset{false};
  std::atomic<bool> pending_st_cam1_reset{false};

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
  int pyr_w = DEFAULT_PYR_W;
  int pyr_h = DEFAULT_PYR_H;
  double pyr_scale = 1.5;
  double pyr_scale_y = 1.5;
  int stereo_lk_win = 21;
  cv::Mat rect_map0_xy;
  cv::Mat rect_map0_interp;
  cv::Mat rect_map1_xy;
  cv::Mat rect_map1_interp;
  cv::Mat rect_overlap_mask;
  struct OverlapPhotoSample {
    float nx0 = 0.0f;
    float ny0 = 0.0f;
    float nx1 = 0.0f;
    float ny1 = 0.0f;
  };
  std::vector<OverlapPhotoSample> stereo_photo_samples;
  std::atomic<uint64_t> stereo_gpu_frames{0};
  std::atomic<uint64_t> stereo_cpu_frames{0};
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
  bool stereo_eager_mono = false;
  std::atomic<bool> stereo_cancel{false};
  std::atomic<int> stereo_lk_levels{3};
  int stereo_pyr_levels = 3;
  std::atomic<float> stereo_epi_px{3.0f};
  std::atomic<int> cam0_iso{0};
  std::atomic<int> cam1_iso{0};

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
  cv::Mat stereo_pre_saved_g0;
  cv::Mat stereo_pre_saved_g1;
  std::vector<cv::Mat> pre_gray_pool;
  supervins::VioPyr cam0_pyr;
  supervins::VioPyr stereo_pyr0;
  supervins::VioPyr stereo_pyr1;

  // Stage-2 pipelined `stereo0 <-> stereo1` PyrLK worker (`vio-st-match` on BIG_VIO): runs 100%
  // of stereo matching off `vio-vis` (PRIME) before handing completed packets to `vio-backend`.
  std::thread stereo_match_thread;
  std::mutex st_match_mtx;
  std::mutex st_match_exec_mtx;
  std::condition_variable st_match_cv;
  std::condition_variable st_match_space_cv;
  std::deque<StereoMatchJob> st_match_queue;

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
  std::atomic<int> last_lg_matches_snapshot{0};
  std::atomic<double> last_lg_ms_snapshot{0.0};

  // Backend-thread-only per-feature 3D world convergence & creep guard: suppresses landmarks whose
  // 3D world estimate is still shifting between Ceres solves (or creeping along edges/reflections)
  // so only rock-solid multi-solve locked 3D points enter live/mem overlays and loop anchors.
  using StableLandmarkEntry = supervins::StableLandmarkEntry;
  std::unordered_map<int, StableLandmarkEntry> stable_landmarks;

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
  std::atomic<bool> near_kf_snapshot_hint{false};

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

inline supervins::CameraModel makeCam1Model(
    const supervins::SuperVinsConfig &cfg,
    double fx_sc = 1.0, double fy_sc = 1.0, double dcx = 0.0, double dcy = 0.0) {
  supervins::CameraModel cam;
  cam.fx = cfg.cam1_fx;
  cam.fy = cfg.cam1_fy;
  cam.cx = cfg.cam1_cx;
  cam.cy = cfg.cam1_cy;
  cam.k1 = cfg.cam1_k1;
  cam.k2 = cfg.cam1_k2;
  cam.p1 = cfg.cam1_p1;
  cam.p2 = cfg.cam1_p2;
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
    const supervins::Drift6DoF drift = st->loop_closer->peekSmoothDrift6DoF();
    const Eigen::Matrix3d R = drift.R();
    if (R.allFinite() && drift.t.allFinite() &&
        ((R - Eigen::Matrix3d::Identity()).squaredNorm() > 1e-16 || drift.t.squaredNorm() > 0.0)) {
      R_align = R;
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


extern std::mutex g_param_mtx;
void applySuperVinsParametersLocked(const supervins::SuperVinsConfig &cfg);

constexpr int STEREO_LK_DEFAULT_LEVELS = 3;  // default maxLevel=3 at 960x720, 4 at 1920x1440; configurable 1..4 live in Settings

// Maps live Camera2 SENSOR_SENSITIVITY (ISO) to a conservative 3x3 edge-preserving bilateral range
// sigma in 8-bit luma units: exact 0.0 (100% bypass) for ISO <= 400, smooth ramp up to ISO 600,
// then shot-noise sqrt(ISO) scaling capped at 20.0 so sharp edges/corners are never smeared.
inline float bilateralSigmaRForIso(int iso) {
  if (iso <= 400) return 0.0f;
  const float base = std::min(20.0f, 0.35f * std::sqrt(static_cast<float>(iso)));
  if (iso < 600) {
    return base * (static_cast<float>(iso - 400) / 200.0f);
  }
  return base;
}

// Fast 256-entry integer-LUT 3x3 bilateral fallback matching stereo_rect_pyr.comp (used only when
// VkComputeHub is contended by Pre-Scan/Offline BA or unavailable).
inline cv::Mat bilateral3x3Cpu(const cv::Mat &src, float sigma_r) {
  if (src.empty() || src.type() != CV_8UC1 || sigma_r < 0.5f || src.cols < 3 || src.rows < 3) {
    return src;
  }
  uint16_t lut_ax[256];
  uint16_t lut_dg[256];
  const double inv_2sig2 = 0.5 / (static_cast<double>(sigma_r) * static_cast<double>(sigma_r));
  for (int d = 0; d < 256; ++d) {
    const double rw = std::exp(-static_cast<double>(d * d) * inv_2sig2);
    lut_ax[d] = static_cast<uint16_t>(std::lround(256.0 * 0.60653066 * rw));
    lut_dg[d] = static_cast<uint16_t>(std::lround(256.0 * 0.36787944 * rw));
  }
  cv::Mat dst(src.rows, src.cols, CV_8UC1);
  const int w = src.cols;
  const int h = src.rows;
  for (int y = 0; y < h; ++y) {
    const uint8_t *rm1 = src.ptr<uint8_t>(std::max(0, y - 1));
    const uint8_t *r0 = src.ptr<uint8_t>(y);
    const uint8_t *rp1 = src.ptr<uint8_t>(std::min(h - 1, y + 1));
    uint8_t *out = dst.ptr<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      const int xm1 = (x > 0) ? (x - 1) : 0;
      const int xp1 = (x + 1 < w) ? (x + 1) : (w - 1);
      const int c = r0[x];
      uint32_t wsum = 256u;
      uint32_t sum = static_cast<uint32_t>(c) * 256u;

      const int a0 = r0[xm1], a1 = r0[xp1], a2 = rm1[x], a3 = rp1[x];
      uint32_t wa;
      wa = lut_ax[std::abs(a0 - c)]; sum += wa * a0; wsum += wa;
      wa = lut_ax[std::abs(a1 - c)]; sum += wa * a1; wsum += wa;
      wa = lut_ax[std::abs(a2 - c)]; sum += wa * a2; wsum += wa;
      wa = lut_ax[std::abs(a3 - c)]; sum += wa * a3; wsum += wa;

      const int d0 = rm1[xm1], d1 = rm1[xp1], d2 = rp1[xm1], d3 = rp1[xp1];
      uint32_t wd;
      wd = lut_dg[std::abs(d0 - c)]; sum += wd * d0; wsum += wd;
      wd = lut_dg[std::abs(d1 - c)]; sum += wd * d1; wsum += wd;
      wd = lut_dg[std::abs(d2 - c)]; sum += wd * d2; wsum += wd;
      wd = lut_dg[std::abs(d3 - c)]; sum += wd * d3; wsum += wd;

      out[x] = static_cast<uint8_t>((sum + (wsum >> 1)) / wsum);
    }
  }
  return dst;
}

// Worker & pipeline entry points implemented in dedicated translation units.
void stereoWorkerLoop(VioState *st);
void executeStereoMatchStage(VioState *st, StereoMatchJob &sjob);
void stereoMatchWorkerLoopFwd(VioState *st);
void backendWorkerLoop(VioState *st);
bool propagateRawImuStateAtFrame(
    VioState *st, double ts,
    Eigen::Matrix3d &R_WI_out,
    Eigen::Vector3d &p_IinW_out,
    Eigen::Vector3d &v_IinW_out,
    Eigen::Matrix3d &R_IC_out,
    Eigen::Vector3d &t_IC_out);
bool computePoseAndTwistAtFrame(
    VioState *st, double ts,
    Eigen::Vector3d &p_cam, Eigen::Vector4d &q_cam,
    Eigen::Vector3d *omega_cam_out, Eigen::Vector3d *vel_cam_out,
    bool read_only = false);

}  // namespace vio_internal
