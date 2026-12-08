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
#include <vector>

#include <android/log.h>
#include <Eigen/Dense>
#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include "cpu_topology.h"
#include "supervins/estimator/estimator.h"
#include "supervins/estimator/parameters.h"
#include "supervins/utility/landmark_quality.h"
#include "supervins/utility/zupt_autotune.h"
#include "supervins_config.h"
#include "supervins_frontend.h"
#include "vio_loop_closure.h"

#define VTAG "SuperVinsJni"

extern "C" int sp_lightglue_init(const char *libDir, const char *modelPath);
extern "C" int sp_lightglue_ready();
extern "C" int sp_lightglue_match(const float *kp0, const float *desc0, int n0,
                                  const float *kp1, const float *desc1, int n1,
                                  int *pairs, int maxPairs);
extern "C" int sp_loop_lightglue_init(const char *libDir, const char *modelPath);
extern "C" int sp_loop_lightglue_ready();
extern "C" int sp_loop_lightglue_match(const float *kp0, const float *desc0, int n0,
                                       const float *kp1, const float *desc1, int n1,
                                       int *pairs, int maxPairs);
extern "C" void sp_lightglue_set_vio_threshold(float v);
extern "C" void sp_lightglue_set_loop_threshold(float v);

namespace {

constexpr int CAM_W = 640;
constexpr int CAM_H = 480;
constexpr int DESC_DIM = 64;

struct ImuSample {
  double ts = 0.0;
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();
  Eigen::Vector3d gyr = Eigen::Vector3d::Zero();
};

struct BackendJob {
  double ts = 0.0;
  supervins::FeaturePacket packet;
  int stereo_obs = 0;
  int tracked_cnt = 0;
  int total_cnt = 0;
  double track_ms = 0.0;
  double stereo_ms = 0.0;
  std::vector<int> t_ids;
  std::vector<cv::Point2f> t_kp;
  std::vector<std::vector<float>> t_desc;
  std::vector<float> raw_kp;
  std::vector<float> raw_desc;
  int raw_n = 0;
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
  bool rect_horizontal = true;
  double inter_cam_dt_sec = 0.0;
  std::unordered_map<int, Eigen::Vector2d> prev_cam1_un;
  double prev_cam1_ts = -1.0;
  int last_stereo_obs = 0;

  // Dedicated stereo rectification + pyramid worker (overlaps with LighterGlue HTP NPU inference).
  std::thread stereo_thread;
  std::mutex stereo_mtx;
  std::condition_variable stereo_cv;
  bool stereo_req_pending = false;
  bool stereo_req_done = false;

  // Instrumental ChArUco ZUPT Auto-Tuner capture buffer & headless replay state.
  struct RecordedFeatureFrame {
    double ts = 0.0;
    std::map<int, std::vector<std::pair<int, Eigen::Matrix<double, 7, 1>>>> packet;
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

  // Smoothed per-stage timing telemetry (backend thread only).
  double avg_track_ms = 0.0;
  double avg_stereo_ms = 0.0;
  double avg_opt_ms = 0.0;
  double avg_ceres_ms = 0.0;
  double avg_marg_ms = 0.0;

  // Universal LightGlue Virtual-Anchor Loop Closure (5 cm keyframes + 4-DoF pose graph).
  std::unique_ptr<supervins::VioLoopCloser> loop_closer;

  std::atomic<bool> shutting_down{false};
};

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
  MAX_CNT = cfg.max_cnt;
  MIN_DIST = cfg.min_dist;
  F_THRESHOLD = 1.0;
  ransacReprojThreshold = cfg.ransac_reproj_px;
  MATCHER_THRESHOLD = cfg.matcher_threshold;
  ACC_N = cfg.acc_n;
  ACC_W = cfg.acc_w;
  GYR_N = cfg.gyr_n;
  GYR_W = cfg.gyr_w;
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

constexpr int STEREO_LK_WIN = 15;
constexpr int STEREO_LK_LEVELS = 3;

void stereoWorkerLoop(VioState *st) {
  // Runs during vio-vis's 15 ms QNN-HTP wait; pin to PRIME so it never preempts Ceres on BIG cores.
  supervins::pinCurrentThreadToCluster(supervins::CpuCluster::PRIME, "vio-stereo", -4);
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

    std::vector<cv::Mat> pyr0, pyr1;
    if (!g0.empty() && !g1.empty()) {
      cv::Mat rect0, rect1;
      cv::remap(g0, rect0, st->rect_map0_xy, st->rect_map0_interp, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
      cv::remap(g1, rect1, st->rect_map1_xy, st->rect_map1_interp, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);

      // Photometric linear gain+offset matching over the valid stereo overlap so independent
      // Wide/UW exposures & aperture differences (e.g. f/1.8 vs f/2.2) do not break PyrLK's
      // brightness-constancy assumption. Runs in ~0.2 ms via 2x2 subsampled stats + 256-B LUT.
      if (!st->rect_overlap_mask.empty()) {
        double sum0 = 0.0, sum1 = 0.0, sq0 = 0.0, sq1 = 0.0;
        int cnt = 0;
        for (int y = 0; y < CAM_H; y += 2) {
          const uint8_t *p0 = rect0.ptr<uint8_t>(y);
          const uint8_t *p1 = rect1.ptr<uint8_t>(y);
          const uint8_t *pm = st->rect_overlap_mask.ptr<uint8_t>(y);
          for (int x = 0; x < CAM_W; x += 2) {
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
          const size_t nbytes = (size_t)CAM_W * (size_t)CAM_H;
          for (size_t i = 0; i < nbytes; ++i) {
            d1[i] = lut[d1[i]];
          }
        }
      }

      cv::buildOpticalFlowPyramid(rect0, pyr0, cv::Size(STEREO_LK_WIN, STEREO_LK_WIN), STEREO_LK_LEVELS, true);
      cv::buildOpticalFlowPyramid(rect1, pyr1, cv::Size(STEREO_LK_WIN, STEREO_LK_WIN), STEREO_LK_LEVELS, true);
    }

    {
      std::lock_guard<std::mutex> lk(st->stereo_mtx);
      st->stereo_pyr0 = std::move(pyr0);
      st->stereo_pyr1 = std::move(pyr1);
      st->stereo_in0.release();
      st->stereo_in1.release();
      st->stereo_req_pending = false;
      st->stereo_req_done = true;
    }
    st->stereo_cv.notify_all();
  }
}

void backendWorkerLoop(VioState *st) {
  // Pin BEFORE Estimator::optimization() creates its persistent ceres::Context ThreadPool and
  // marginalize() spawns worker pthreads so all 4 solver threads run 1:1 on the 4 BIG cores.
  supervins::pinCurrentThreadToCluster(supervins::CpuCluster::BIG, "vio-backend", -4);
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

    try {
      // Serialize live Estimator access against ZUPT Auto-Tune start/reset handoff; while the
      // headless replay solver is running, drop queued live feature jobs cleanly.
      std::lock_guard<std::mutex> ebk(st->est_backend_mtx);
      if (st->tune_solving.load(std::memory_order_acquire)) {
        continue;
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
          st->tune_frames.push_back(VioState::RecordedFeatureFrame{job.ts, job.packet});
        }
      }

      const auto t_opt0 = std::chrono::steady_clock::now();
      const double prev_before = st->est->prevTime;
      st->est->inputFeature(job.ts, job.packet);
      const double opt_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_opt0).count();
      const bool processed = (st->est->prevTime != prev_before);
      if (!processed) {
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
          (st->cfg.fx > 50.0 && st->cfg.fy > 50.0) ? 0.5 * (st->cfg.fx + st->cfg.fy) : 450.0;
      std::vector<Eigen::Vector3d> obs_rays_scratch;
      obs_rays_scratch.reserve(WINDOW_SIZE + 1);
      if (is_init && R_WI_cur.allFinite() && p_IinW_cur.allFinite() &&
          R_IC_cur.allFinite() && t_IC_cur.allFinite()) {
        const supervins::Drift4DoF drift =
            (st->loop_closer && st->loop_closer->isEnabled())
                ? st->loop_closer->peekSmoothDrift()
                : supervins::Drift4DoF{};
        const bool has_drift = (drift.yaw != 0.0 || drift.t.squaredNorm() > 0.0);
        const Eigen::Matrix3d Rz = has_drift ? drift.R() : Eigen::Matrix3d::Identity();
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
        for (const auto &f : st->est->f_manager.feature) {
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
          Eigen::Vector3d p_w = q.p_w;
          if (has_drift) {
            p_w = Rz * p_w + drift.t;
          }
          if (!p_w.allFinite()) continue;
          scored.push_back(ScoredLandmark{q.quality_score, p_w.cast<float>()});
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
        rebooted = st->initialized && !is_init;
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
        st->stereo_obs_snapshot = is_init ? job.stereo_obs : 0;
        st->landmarks_world_xyz.swap(landmarks_world_tmp);
        if (is_init) {
          if (!st->state_history.empty() && job.ts <= st->state_history.back().pose_cam_ts) {
            st->state_history.clear();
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
      if (rebooted && st->loop_closer) {
        __android_log_print(ANDROID_LOG_WARN, VTAG,
                            "SuperVINS reboot detected (epoch=%u); resetting VioLoopCloser map", new_epoch);
        st->loop_closer->reset();
      }

      // Universal Virtual-Anchor Loop Closure: snapshot a 3D landmark keyframe every 5 cm / 10 deg
      // using SuperVINS's own Ceres-converged feature depths + XFeat 64-D descriptors (non-blocking).
      if (is_init && st->loop_closer && R_WI_cur.allFinite() && p_IinW_cur.allFinite()) {
        const Eigen::Vector3d p_CinW_cur = p_IinW_cur + R_WI_cur * t_IC_cur;
        if (st->loop_closer->shouldSnapshot(p_CinW_cur, R_WC_cur, job.ts)) {
          supervins::CameraModel cam;
          cam.fx = st->cfg.fx; cam.fy = st->cfg.fy; cam.cx = st->cfg.cx; cam.cy = st->cfg.cy;
          cam.k1 = st->cfg.k1; cam.k2 = st->cfg.k2; cam.p1 = st->cfg.p1; cam.p2 = st->cfg.p2;
          cam.width = st->cfg.width; cam.height = st->cfg.height;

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

          supervins::VirtualAnchorKeyframe kf;
          kf.ts = job.ts;
          kf.p_IinW_vio = p_IinW_cur;
          kf.R_WI_vio = R_WI_cur;
          kf.p_CinW_vio = p_CinW_cur;
          kf.R_WC_vio = R_WC_cur;
          kf.R_IC = R_IC_cur;
          kf.t_IC = t_IC_cur;
          kf.kp.reserve((size_t)supervins::LOOP_MAX_KF_KP * 2);
          kf.un.reserve((size_t)supervins::LOOP_MAX_KF_KP * 2);
          kf.desc.reserve((size_t)supervins::LOOP_MAX_KF_KP * supervins::LOOP_DESC_DIM);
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
            kf.desc.insert(kf.desc.end(), job.t_desc[i].begin(), job.t_desc[i].end());
            kf.has_3d.push_back(it3->second.quality);
            kf.p3d_cam.push_back(it3->second.p_cam);
            kf.n_kp++;
            kf.n_3d++;
          }

          for (int i = 0; i < job.raw_n && kf.n_kp < supervins::LOOP_MAX_KF_KP; ++i) {
            const float ux = job.raw_kp[i * 2];
            const float uy = job.raw_kp[i * 2 + 1];
            bool dup = false;
            for (int k = 0; k < kf.n_3d; ++k) {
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
            const float *dptr = job.raw_desc.data() + (size_t)i * DESC_DIM;
            kf.desc.insert(kf.desc.end(), dptr, dptr + DESC_DIM);
            kf.has_3d.push_back(0);
            kf.p3d_cam.emplace_back(0.0f, 0.0f, 0.0f);
            kf.n_kp++;
          }

          st->loop_closer->submitKeyframe(std::move(kf));
        }
      }

      if (st->processed_frames % 60 == 0) {
        __android_log_print(
            ANDROID_LOG_INFO, VTAG,
            "SuperVINS frame=%u init=%d fc=%d tracks=%d/%d stereoObs=%d laserF=%d zupt=%d "
            "track=%.1fms st=%.1fms opt=%.1fms(ceres=%.1f+marg=%.1f) td=%.4fs p=(%.3f,%.3f,%.3f) |v|=%.3f",
            st->processed_frames, is_init ? 1 : 0, st->est->frame_count,
            job.tracked_cnt, job.total_cnt,
            job.stereo_obs,
            st->est->last_laser_factors_,
            st->est->last_zupt_count_,
            st->avg_track_ms, st->avg_stereo_ms, st->avg_opt_ms,
            st->avg_ceres_ms, st->avg_marg_ms,
            st->est->td, st->est->Ps[idx].x(), st->est->Ps[idx].y(), st->est->Ps[idx].z(),
            st->est->Vs[idx].norm());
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
  // When VIO frontend/stereo run on a dedicated single PRIME core (e.g. Fold5 cpu7 @ 3.36 GHz),
  // keep OpenCV single-threaded so remap/PyrLK run inline with zero worker-thread contention.
  const int cv_target_threads = (supervins::cachedCpuTopology().prime.size() == 1) ? 1 : 2;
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
      cv::Mat K0 = (cv::Mat_<double>(3, 3) << cfg.fx, 0.0, cfg.cx, 0.0, cfg.fy, cfg.cy, 0.0, 0.0, 1.0);
      cv::Mat D0 = (cv::Mat_<double>(1, 4) << cfg.k1, cfg.k2, cfg.p1, cfg.p2);
      cv::Mat K1 = (cv::Mat_<double>(3, 3) << cfg.cam1_fx, 0.0, cfg.cam1_cx, 0.0, cfg.cam1_fy, cfg.cam1_cy, 0.0, 0.0, 1.0);
      cv::Mat D1 = (cv::Mat_<double>(1, 4) << cfg.cam1_k1, cfg.cam1_k2, cfg.cam1_p1, cfg.cam1_p2);
      cv::Mat Rcv = (cv::Mat_<double>(3, 3) <<
          R_c1_c0(0, 0), R_c1_c0(0, 1), R_c1_c0(0, 2),
          R_c1_c0(1, 0), R_c1_c0(1, 1), R_c1_c0(1, 2),
          R_c1_c0(2, 0), R_c1_c0(2, 1), R_c1_c0(2, 2));
      cv::Mat tcv = (cv::Mat_<double>(3, 1) << t_c1_c0.x(), t_c1_c0.y(), t_c1_c0.z());
      cv::Mat R0cv, R1cv, P0cv, P1cv, Qcv;
      const cv::Size sz(CAM_W, CAM_H);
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
        cv::Mat k = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(17, 17));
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
      st->rect_horizontal = std::fabs(st->rect_p1_tx) >= std::fabs(st->rect_p1_ty);
      const double baseline_px_m = st->rect_horizontal ? std::fabs(st->rect_p1_tx) : std::fabs(st->rect_p1_ty);
      if (std::isfinite(st->rect_fx) && st->rect_fx > 50.0 && baseline_px_m > 0.5) {
        st->stereo_rect_ready = true;
        __android_log_print(
            ANDROID_LOG_INFO, VTAG,
            "Stereo rectify ready: f_rect=%.1f B=%.2fmm axis=%s P1_t=%.3f interCamDt=%.2fms",
            st->rect_fx, t_c1_c0.norm() * 1000.0,
            st->rect_horizontal ? "X" : "Y",
            st->rect_horizontal ? st->rect_p1_tx : st->rect_p1_ty,
            st->inter_cam_dt_sec * 1000.0);
      }
    } catch (const std::exception &e) {
      __android_log_print(ANDROID_LOG_WARN, VTAG, "stereoRectify init failed: %s", e.what());
      st->stereo_rect_ready = false;
    }
  }

  if (st->stereo_active && st->stereo_rect_ready) {
    st->stereo_thread = std::thread(stereoWorkerLoop, st);
  }
  st->backend_thread = std::thread(backendWorkerLoop, st);

  __android_log_print(
      ANDROID_LOG_INFO, VTAG,
      "SuperVINS created (stereo=%d, mt=1, cvThreads=%d, maxCnt=%d, iter=%d, solverMs=%.0f): K=[%.1f,%.1f,%.1f,%.1f] dist=[%.3f,%.3f,%.4f,%.4f] td=%.4fs(est=%d) "
      "acc_n=%.3f gyr_n=%.4f R_IC=[%.3f,%.3f,%.3f; %.3f,%.3f,%.3f; %.3f,%.3f,%.3f] t_IC=[%.4f,%.4f,%.4f]",
      st->stereo_active ? 1 : 0, cv::getNumThreads(), cfg.max_cnt, cfg.max_num_iterations, cfg.max_solver_time * 1000.0,
      cfg.fx, cfg.fy, cfg.cx, cfg.cy, cfg.k1, cfg.k2, cfg.p1, cfg.p2,
      cfg.td, cfg.estimate_td, cfg.acc_n, cfg.gyr_n,
      cfg.R_IC(0, 0), cfg.R_IC(0, 1), cfg.R_IC(0, 2),
      cfg.R_IC(1, 0), cfg.R_IC(1, 1), cfg.R_IC(1, 2),
      cfg.R_IC(2, 0), cfg.R_IC(2, 1), cfg.R_IC(2, 2),
      cfg.t_IC.x(), cfg.t_IC.y(), cfg.t_IC.z());
  return true;
}

}  // namespace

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
    jdouble cam1FxScale, jdouble cam1FyScale, jdouble cam1DCxPx, jdouble cam1DCyPx,
    jfloatArray kpJ, jfloatArray descJ) {
  thread_local bool t_vis_pinned = false;
  if (!t_vis_pinned) {
    t_vis_pinned = true;
    supervins::pinCurrentThreadToCluster(supervins::CpuCluster::PRIME, "vio-vis", -4);
  }
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !std::isfinite(ts)) return JNI_FALSE;
  if (!gray0J || env->GetArrayLength(gray0J) != CAM_W * CAM_H) return JNI_FALSE;
  const bool haveGray1 = (gray1J != nullptr && env->GetArrayLength(gray1J) == CAM_W * CAM_H);

  const jsize kp_len = env->GetArrayLength(kpJ);
  const jsize desc_len = env->GetArrayLength(descJ);
  const int n = kp_len / 2;
  if (kp_len % 2 != 0 || desc_len % DESC_DIM != 0 || desc_len / DESC_DIM != n) return JNI_FALSE;

  try {
    std::lock_guard<std::mutex> flk(st->frame_mtx);
    if (st->shutting_down.load(std::memory_order_relaxed) ||
        st->tune_solving.load(std::memory_order_acquire) ||
        !st->est || !(ts > st->last_cam_ts)) {
      return JNI_FALSE;
    }

    bool is_init_now = false;
    double td_now = 0.0;
    Eigen::Vector3d bg_now = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_WI_now = Eigen::Matrix3d::Identity();
    Eigen::Vector3d v_IinW_now = Eigen::Vector3d::Zero();
    std::map<int, Eigen::Vector3d> predicted_pts;
    {
      std::lock_guard<std::mutex> slk(st->state_mtx);
      is_init_now = st->initialized;
      td_now = st->current_td;
      bg_now = st->bg;
      R_WI_now = st->R_WI;
      v_IinW_now = st->v_IinW;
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
      if (++st->skipped_imu_frames % 60 == 1) {
        __android_log_print(ANDROID_LOG_WARN, VTAG,
                            "Skipped SuperVINS frame: waiting for IMU to cover ts+td (total=%u, td=%.4fs)",
                            st->skipped_imu_frames, td_now);
      }
      return JNI_FALSE;
    }

    cv::Mat gray0(CAM_H, CAM_W, CV_8UC1);
    std::vector<float> kp(kp_len), desc(desc_len);
    env->GetByteArrayRegion(gray0J, 0, CAM_W * CAM_H, reinterpret_cast<jbyte *>(gray0.data));
    if (env->ExceptionCheck()) return JNI_FALSE;
    cv::Mat gray1;
    if (haveGray1 && st->stereo_active && st->stereo_rect_ready) {
      gray1.create(CAM_H, CAM_W, CV_8UC1);
      env->GetByteArrayRegion(gray1J, 0, CAM_W * CAM_H, reinterpret_cast<jbyte *>(gray1.data));
      if (env->ExceptionCheck()) return JNI_FALSE;
    }
    if (n > 0) {
      env->GetFloatArrayRegion(kpJ, 0, kp_len, kp.data());
      if (env->ExceptionCheck()) return JNI_FALSE;
      env->GetFloatArrayRegion(descJ, 0, desc_len, desc.data());
      if (env->ExceptionCheck()) return JNI_FALSE;
    }

    const Eigen::Vector3d omega_imu = have_gyr ? Eigen::Vector3d(gyr_at_frame - bg_now) : Eigen::Vector3d::Zero();
    const bool run_stereo = st->stereo_active && st->stereo_rect_ready && !gray1.empty() &&
                            st->stereo_thread.joinable() && omega_imu.allFinite() && omega_imu.norm() < 2.2;

    // Kick stereo rectification + photometric LUT + pyramid construction on stereo_thread BEFORE
    // trackFrame() so it overlaps completely with LighterGlue HTP NPU inference (~14 ms).
    bool stereo_kicked = false;
    if (run_stereo) {
      std::lock_guard<std::mutex> slk(st->stereo_mtx);
      st->stereo_in0 = gray0;
      st->stereo_in1 = gray1;
      st->stereo_req_pending = true;
      st->stereo_req_done = false;
      stereo_kicked = true;
      st->stereo_cv.notify_one();
    }

    // Destructor-backed RAII guard ensures stereo_thread always finishes before gray0/gray1 go out
    // of scope or the next frame overwrites stereo_in0/1, even if trackFrame() throws (RT-P2-10).
    struct StereoPrepGuard {
      VioState *st;
      bool &kicked;
      void await(std::vector<cv::Mat> *out_pyr0, std::vector<cv::Mat> *out_pyr1) {
        if (!kicked) return;
        kicked = false;
        std::unique_lock<std::mutex> slk(st->stereo_mtx);
        st->stereo_cv.wait(slk, [&] {
          return st->stereo_req_done || st->shutting_down.load(std::memory_order_relaxed);
        });
        if (out_pyr0) *out_pyr0 = std::move(st->stereo_pyr0);
        else st->stereo_pyr0.clear();
        if (out_pyr1) *out_pyr1 = std::move(st->stereo_pyr1);
        else st->stereo_pyr1.clear();
        st->stereo_req_done = false;
      }
      ~StereoPrepGuard() { await(nullptr, nullptr); }
    } stereoPrepGuard{st, stereo_kicked};

    const auto t_track0 = std::chrono::steady_clock::now();
    // Track SuperPoint features on cam0 with LightGlue + 3D prediction gating + F-RANSAC + velocities.
    auto packet = st->frontend.trackFrame(ts, gray0, kp.data(), desc.data(), n, predicted_pts);
    const double track_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_track0).count();
    if (packet.empty()) {
      stereoPrepGuard.await(nullptr, nullptr);
      return JNI_FALSE;
    }

    // True paired-image Stereo + IMU matching using the prebuilt pyramids from stereo_thread.
    const auto t_st0 = std::chrono::steady_clock::now();
    int stereoObs = 0;
    std::unordered_map<int, Eigen::Vector2d> next_cam1_un;
    if (st->stereo_active && st->stereo_rect_ready && !gray1.empty()) {
      if (run_stereo) {
        std::vector<cv::Mat> pyr0, pyr1;
        stereoPrepGuard.await(&pyr0, &pyr1);

        const Eigen::Vector3d omega_cam1 = st->R_IC1.transpose() * omega_imu;
        const Eigen::Vector3d omega_r1 = st->R_r1_c1 * omega_cam1;
        const double raw_cam1_dt = (std::isfinite(cam1DtSec) ? cam1DtSec : 0.0) + st->inter_cam_dt_sec;
        const double eff_inter_cam_dt = std::clamp(raw_cam1_dt, -0.05, 0.05);
        const Eigen::Matrix3d R_dt_fwd = expSO3(-omega_r1 * eff_inter_cam_dt);
        const Eigen::Matrix3d R_dt_inv = expSO3(omega_r1 * eff_inter_cam_dt);

        // Compensate cam1 translational motion during eff_inter_cam_dt = t_c1 - t_c0 in rectified
        // frame r1. On a ~15.5 mm baseline, even 15 cm/s orbit speed over a 10 ms shutter offset
        // shifts cam1 by 1.5 mm (~10% directional baseline error!) unless explicitly undone.
        Eigen::Vector3d dp_r1 = Eigen::Vector3d::Zero();
        bool stereo_motion_too_fast = false;
        if (is_init_now && R_WI_now.allFinite() && v_IinW_now.allFinite()) {
          const Eigen::Vector3d v_c1_W = v_IinW_now + R_WI_now * omega_imu.cross(st->t_IC1);
          const Eigen::Vector3d v_c1_local = st->R_IC1.transpose() * (R_WI_now.transpose() * v_c1_W);
          dp_r1 = (st->R_r1_c1 * v_c1_local) * eff_inter_cam_dt;
          if (!dp_r1.allFinite()) dp_r1.setZero();
          const double phys_B = (st->t_IC - st->t_IC1).norm();
          if (phys_B > 1e-4 && dp_r1.norm() > 0.25 * phys_B) {
            stereo_motion_too_fast = true;
          }
        }

        std::vector<int> cand_ids;
        std::vector<cv::Point2f> pts_r0;
        std::vector<cv::Point2f> pts_r1;
        std::vector<cv::Point2f> pts_r1_seed;
        if (!stereo_motion_too_fast) {
          cand_ids.reserve(packet.size());
          pts_r0.reserve(packet.size());
          pts_r1.reserve(packet.size());
          pts_r1_seed.reserve(packet.size());
        }

        // Compute median rectified scene depth from active Ceres landmarks so even brand-new
        // stereo points start near true close-range disparity (~20-35 px at 20-35 cm) instead of
        // jumping cold from zero disparity (Z = inf).
        double med_depth_m = 0.45;
        if (!stereo_motion_too_fast && !predicted_pts.empty()) {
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
            med_depth_m = std::clamp(zs[zs.size() / 2], 0.15, 2.20);
          }
        }
        const double Tx_seed = st->rect_p1_tx / st->rect_fx;
        const double Ty_seed = st->rect_p1_ty / st->rect_fy;

        const bool have_mask = !st->rect_overlap_mask.empty();
        for (const auto &kv : packet) {
          if (stereo_motion_too_fast) break;
          if (kv.second.empty()) continue;
          const auto &obs0 = kv.second[0].second;
          const Eigen::Vector3d ray0(obs0[0], obs0[1], 1.0);
          const Eigen::Vector3d p_r0 = st->R_r0_c0 * ray0;
          if (p_r0.z() <= 0.1) continue;
          const double inv_zr0 = 1.0 / p_r0.z();
          const double xr0 = p_r0.x() * inv_zr0;
          const double yr0 = p_r0.y() * inv_zr0;
          const double u0 = st->rect_fx * xr0 + st->rect_cx;
          const double v0 = st->rect_fy * yr0 + st->rect_cy;
          if (!std::isfinite(u0) || !std::isfinite(v0) ||
              u0 < 8.0 || u0 > CAM_W - 9.0 || v0 < 8.0 || v0 > CAM_H - 9.0) {
            continue;
          }

          // Per-landmark 3D depth seed from Ceres (or median scene depth for newly born tracks).
          double z_seed = med_depth_m;
          auto it_p = predicted_pts.find(kv.first);
          if (it_p != predicted_pts.end()) {
            const Eigen::Vector3d pr_pred = st->R_r0_c0 * it_p->second;
            if (pr_pred.allFinite() && pr_pred.z() >= 0.12 && pr_pred.z() <= 2.50) {
              z_seed = pr_pred.z();
            }
          }
          const Eigen::Vector3d p_r0_3d(xr0 * z_seed, yr0 * z_seed, z_seed);
          const Eigen::Vector3d p_r1_sync = p_r0_3d + Eigen::Vector3d(Tx_seed, Ty_seed, 0.0) - dp_r1;
          const Eigen::Vector3d p_guess = R_dt_fwd * p_r1_sync;
          double ug = u0, vg = v0;
          if (p_guess.allFinite() && p_guess.z() > 0.08) {
            const double tu = st->rect_fx * (p_guess.x() / p_guess.z()) + st->rect_cx;
            const double tv = st->rect_fy * (p_guess.y() / p_guess.z()) + st->rect_cy;
            if (std::isfinite(tu) && std::isfinite(tv) &&
                tu >= 4.0 && tu <= CAM_W - 5.0 && tv >= 4.0 && tv <= CAM_H - 5.0) {
              ug = tu;
              vg = tv;
            }
          }
          if (have_mask && !st->rect_overlap_mask.at<uchar>((int)vg, (int)ug)) {
            continue;
          }
          cand_ids.push_back(kv.first);
          pts_r0.emplace_back((float)u0, (float)v0);
          pts_r1.emplace_back((float)ug, (float)vg);
          pts_r1_seed.emplace_back((float)ug, (float)vg);
        }

        if (!pts_r0.empty() && !pyr0.empty() && !pyr1.empty()) {
          std::vector<uchar> st_fwd, st_bwd;
          std::vector<float> err_fwd, err_bwd;
          const auto term = cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 20, 0.02);
          cv::calcOpticalFlowPyrLK(pyr0, pyr1, pts_r0, pts_r1, st_fwd, err_fwd,
                                   cv::Size(STEREO_LK_WIN, STEREO_LK_WIN), STEREO_LK_LEVELS, term,
                                   cv::OPTFLOW_USE_INITIAL_FLOW);
          // Seed backward stereo PyrLK by subtracting ONLY the predicted disparity shift (not
          // snapping to pts_r0), so large close-range disparities (>25 px) pass FB check while
          // bogus forward jumps still start far from pts_r0 and fail FB verification.
          std::vector<cv::Point2f> pts_r0_back(pts_r0.size());
          for (size_t k = 0; k < pts_r0.size(); ++k) {
            pts_r0_back[k] = pts_r1[k] - (pts_r1_seed[k] - pts_r0[k]);
          }
          cv::calcOpticalFlowPyrLK(pyr1, pyr0, pts_r1, pts_r0_back, st_bwd, err_bwd,
                                   cv::Size(STEREO_LK_WIN, STEREO_LK_WIN), STEREO_LK_LEVELS, term,
                                   cv::OPTFLOW_USE_INITIAL_FLOW);

          const double dt_frame = (st->prev_cam1_ts > 0.0) ? (ts - st->prev_cam1_ts) : 0.0;
          const bool valid_dt = (dt_frame > 1e-4 && dt_frame < 0.5);
          const double p1_t = st->rect_horizontal ? st->rect_p1_tx : st->rect_p1_ty;
          const Eigen::Matrix3d R_c1_r1 = st->R_r1_c1.transpose();

          // Exact per-frame focus-breathing + VCM principal-point correction for autofocus cam1 (Wide):
          // transforms rays unrectified under static K1_ref to exact current-focus K1(D) with zero map rebuild.
          const double fx_sc = (std::isfinite(cam1FxScale) && cam1FxScale >= 0.90 && cam1FxScale <= 1.10) ? cam1FxScale : 1.0;
          const double fy_sc = (std::isfinite(cam1FyScale) && cam1FyScale >= 0.90 && cam1FyScale <= 1.10) ? cam1FyScale : 1.0;
          const double dcx = (std::isfinite(cam1DCxPx) && std::fabs(cam1DCxPx) <= 20.0) ? cam1DCxPx : 0.0;
          const double dcy = (std::isfinite(cam1DCyPx) && std::fabs(cam1DCyPx) <= 20.0) ? cam1DCyPx : 0.0;
          const bool has_cam1_focus_corr =
              st->cam1_fx0 > 10.0 && st->cam1_fy0 > 10.0 &&
              (std::fabs(fx_sc - 1.0) > 1e-5 || std::fabs(fy_sc - 1.0) > 1e-5 ||
               std::fabs(dcx) > 1e-3 || std::fabs(dcy) > 1e-3);
          const double inv_fx_sc = 1.0 / fx_sc;
          const double inv_fy_sc = 1.0 / fy_sc;
          const double dcx_norm = has_cam1_focus_corr ? (dcx / st->cam1_fx0) : 0.0;
          const double dcy_norm = has_cam1_focus_corr ? (dcy / st->cam1_fy0) : 0.0;

          for (size_t k = 0; k < cand_ids.size(); ++k) {
            if (!st_fwd[k] || !st_bwd[k]) continue;
            const cv::Point2f &p0 = pts_r0[k];
            const cv::Point2f &p1 = pts_r1[k];
            const cv::Point2f &pb = pts_r0_back[k];
            if (!std::isfinite(p1.x) || !std::isfinite(p1.y) ||
                p1.x < 4.0f || p1.x > CAM_W - 5.0f || p1.y < 4.0f || p1.y > CAM_H - 5.0f) {
              continue;
            }
            if (have_mask && !st->rect_overlap_mask.at<uchar>((int)p1.y, (int)p1.x)) {
              continue;
            }
            const float fbx = pb.x - p0.x;
            const float fby = pb.y - p0.y;
            if (fbx * fbx + fby * fby > 0.75f * 0.75f) continue;

            Eigen::Vector3d ray_r1(
                ((double)p1.x - st->rect_cx) / st->rect_fx,
                ((double)p1.y - st->rect_cy) / st->rect_fy,
                1.0);
            if (has_cam1_focus_corr) {
              const Eigen::Vector3d pc1_ref = R_c1_r1 * ray_r1;
              if (!pc1_ref.allFinite() || pc1_ref.z() <= 0.1) continue;
              const double inv_z = 1.0 / pc1_ref.z();
              const double x_true = (pc1_ref.x() * inv_z - dcx_norm) * inv_fx_sc;
              const double y_true = (pc1_ref.y() * inv_z - dcy_norm) * inv_fy_sc;
              ray_r1 = st->R_r1_c1 * Eigen::Vector3d(x_true, y_true, 1.0);
              if (!ray_r1.allFinite() || ray_r1.z() <= 0.1) continue;
            }
            const Eigen::Vector3d ray_r1_sync = R_dt_inv * ray_r1;
            if (!ray_r1_sync.allFinite() || ray_r1_sync.z() <= 0.1) continue;
            const double x0_r = ((double)p0.x - st->rect_cx) / st->rect_fx;
            const double y0_r = ((double)p0.y - st->rect_cy) / st->rect_fy;
            const double x1_obs = ray_r1_sync.x() / ray_r1_sync.z();
            const double y1_obs = ray_r1_sync.y() / ray_r1_sync.z();

            // Exact asynchronous stereo depth & synthetic simultaneous t0 ray:
            //   x1_obs = (X + Tx - dp_r1.x) / (Z - dp_r1.z)
            //   => Z = ((Tx - dp_r1.x) + x1_obs * dp_r1.z) / (x1_obs - x0_r)
            const double Tx = st->rect_p1_tx / st->rect_fx;
            const double Ty = st->rect_p1_ty / st->rect_fy;
            double depth_m = -1.0;
            if (st->rect_horizontal) {
              const double dx_obs = x1_obs - x0_r;
              const double bx_eff = (Tx - dp_r1.x()) + x1_obs * dp_r1.z();
              if (dx_obs * bx_eff <= 0.0 || std::fabs(dx_obs * st->rect_fx) < 2.0) continue;
              depth_m = bx_eff / dx_obs;
            } else {
              const double dy_obs = y1_obs - y0_r;
              const double by_eff = (Ty - dp_r1.y()) + y1_obs * dp_r1.z();
              if (dy_obs * by_eff <= 0.0 || std::fabs(dy_obs * st->rect_fy) < 2.0) continue;
              depth_m = by_eff / dy_obs;
            }
            if (!std::isfinite(depth_m) || depth_m < 0.10 || depth_m > 2.20 ||
                depth_m <= dp_r1.z() + 0.05) {
              continue;
            }
            const double z1_t1 = depth_m - dp_r1.z();
            const Eigen::Vector3d ray_r1_sim(
                (x1_obs * z1_t1 + dp_r1.x()) / depth_m,
                (y1_obs * z1_t1 + dp_r1.y()) / depth_m,
                1.0);
            const double u1_sync = st->rect_fx * ray_r1_sim.x() + st->rect_cx;
            const double v1_sync = st->rect_fy * ray_r1_sim.y() + st->rect_cy;

            const double epi_err = st->rect_horizontal ? std::fabs(v1_sync - (double)p0.y)
                                                       : std::fabs(u1_sync - (double)p0.x);
            if (epi_err > 1.5) continue;
            const double disp = st->rect_horizontal ? (u1_sync - (double)p0.x)
                                                    : (v1_sync - (double)p0.y);
            if (disp * p1_t <= 0.0 || std::fabs(disp) < 2.0) continue;

            const Eigen::Vector3d p_c1 = R_c1_r1 * ray_r1_sim;
            if (!p_c1.allFinite() || p_c1.z() <= 0.1) continue;
            const double xn1 = p_c1.x() / p_c1.z();
            const double yn1 = p_c1.y() / p_c1.z();
            if (!std::isfinite(xn1) || !std::isfinite(yn1) || std::fabs(xn1) > 2.5 || std::fabs(yn1) > 2.5) {
              continue;
            }

            const int fid = cand_ids[k];
            double vx1 = 0.0, vy1 = 0.0;
            if (valid_dt) {
              auto pit = st->prev_cam1_un.find(fid);
              if (pit != st->prev_cam1_un.end()) {
                vx1 = std::clamp((xn1 - pit->second.x()) / dt_frame, -5.0, 5.0);
                vy1 = std::clamp((yn1 - pit->second.y()) / dt_frame, -5.0, 5.0);
              }
            }
            next_cam1_un[fid] = Eigen::Vector2d(xn1, yn1);

            Eigen::Matrix<double, 7, 1> obs1;
            obs1 << xn1, yn1, 1.0, u1_sync, v1_sync, vx1, vy1;
            packet[fid].emplace_back(1, obs1);
            stereoObs++;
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
    job.packet = std::move(packet);
    job.stereo_obs = stereoObs;
    job.tracked_cnt = st->frontend.lastTrackedCount();
    job.total_cnt = st->frontend.lastTotalCount();
    job.track_ms = track_ms;
    job.stereo_ms = stereo_ms;
    job.t_ids = st->frontend.prevIds();
    job.t_kp = st->frontend.prevKp();
    job.t_desc = st->frontend.prevDesc();
    job.raw_kp = std::move(kp);
    job.raw_desc = std::move(desc);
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
    JNIEnv *env, jclass, jlong h, jbyteArray grayJ, jdouble ts, jfloatArray kpJ, jfloatArray descJ) {
  return feedFrameInternal(env, h, grayJ, nullptr, ts, 0.0, 1.0, 1.0, 0.0, 0.0, kpJ, descJ);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioFeedStereoFrame(
    JNIEnv *env, jclass, jlong h, jbyteArray gray0J, jbyteArray gray1J,
    jdouble ts, jdouble cam1DtSec,
    jdouble cam1FxScale, jdouble cam1FyScale, jdouble cam1DCxPx, jdouble cam1DCyPx,
    jfloatArray kpJ, jfloatArray descJ) {
  return feedFrameInternal(
      env, h, gray0J, gray1J, ts, cam1DtSec,
      cam1FxScale, cam1FyScale, cam1DCxPx, cam1DCyPx, kpJ, descJ);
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
    bool read_only = false) {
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
          break;
        }
      }
      // If ts is still marginally older than our oldest cached snapshot (<= 40 ms), clamp to it.
      if (ts < base_cam_ts && (base_cam_ts - ts) <= 0.04) {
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
        seg_zupt = v_IinW.norm() < 0.008;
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
    if (seg_zupt) {
      v_IinW.setZero();
    }
    R_WI = q.toRotationMatrix();
  }

  // Apply smooth 4-DoF gravity-preserving world alignment from Universal Virtual-Anchor Loop Closure.
  // Because Rz(yaw) preserves +Z gravity and world-frame velocities rotate identically with R_WI,
  // IMU dynamics inside the estimator stay untouched and camera-frame twist (omega_C, vel_C) is exact.
  // Read-only queries use peekSmoothDrift() so out-of-order lookups never mutate the live EMA or log.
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
    out8[6] = static_cast<double>(st->initialized ? st->stereo_obs_snapshot : 0);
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
  const std::vector<float> pts = st->loop_closer->exportAnchorPointsWorld(cap);
  const jsize nPts = static_cast<jsize>(std::min<size_t>(static_cast<size_t>(cap), pts.size() / 3));
  if (nPts > 0) {
    env->SetFloatArrayRegion(outXyzJ, 0, nPts * 3, pts.data());
  }
  return nPts;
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
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioResetLoopMap(JNIEnv *, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->loop_closer) return;
  st->loop_closer->reset();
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
  if (st->est) {
    st->est->setZuptConfig(cfg);
  }
  ZuptConfig eff = st->est ? st->est->last_effective_zupt_cfg_ : cfg;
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
    has_init = st->initialized && st->ba.allFinite() && st->bg.allFinite();
    if (has_init) {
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
  // ChArUco CAM_X/Y/Z with 0.0 mm lever-arm offset in both Stereo (cam1=Wide) and Mono (cam0=Wide).
  const Eigen::Vector3d t_IC_wide = st->stereo_active ? st->t_IC1 : st->t_IC;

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
    bool has_prior;
    Eigen::Vector3d prior_ba;
    Eigen::Vector3d prior_bg;
    ~SolveGuard() {
      if (!s->shutting_down.load(std::memory_order_relaxed)) {
        // Reset live Estimator, frontend tracks, loop map, and queued jobs on a clean slate
        // with the pre-solve converged bias prior so live VIO never integrates a multi-second
        // gap or triggers post-solve reboot cascades.
        std::lock_guard<std::mutex> flk(s->frame_mtx);
        std::lock_guard<std::mutex> blk(s->backend_mtx);
        std::lock_guard<std::mutex> ebk(s->est_backend_mtx);
        std::lock_guard<std::mutex> ilk(s->imu_mtx);
        std::lock_guard<std::mutex> slk(s->state_mtx);
        s->backend_queue.clear();
        s->prev_cam1_un.clear();
        s->prev_cam1_ts = -1.0;
        s->last_cam_ts = -1.0;
        supervins::CameraModel cam;
        cam.fx = s->cfg.fx; cam.fy = s->cfg.fy; cam.cx = s->cfg.cx; cam.cy = s->cfg.cy;
        cam.k1 = s->cfg.k1; cam.k2 = s->cfg.k2; cam.p1 = s->cfg.p1; cam.p2 = s->cfg.p2;
        cam.width = s->cfg.width; cam.height = s->cfg.height;
        s->frontend.reset(cam);
        if (s->est) {
          s->est->clearState();
          s->est->setParameter(false);
          if (has_prior) {
            s->est->setInitialBiasPrior(prior_ba, prior_bg);
          }
          s->est->setZuptConfig(s->zupt_cfg);
        }
        if (s->loop_closer) {
          s->loop_closer->reset();
        }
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
  } guard{st, has_prior, prior_ba, prior_bg};

  const auto t_start = std::chrono::steady_clock::now();

  auto runTrial = [&](const ZuptConfig &cand) -> supervins::ZuptTuneMetrics {
    if (st->shutting_down.load(std::memory_order_relaxed) ||
        st->tune_cancel.load(std::memory_order_relaxed)) {
      return supervins::ZuptTuneMetrics{};
    }
    auto est = std::make_unique<Estimator>();
    est->setCeresNumThreads(1);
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
      est->inputFeature(fr.ts, fr.packet);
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

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativePinCurrentThreadToPrime(
    JNIEnv *env, jclass, jstring tagJ) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "prime";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  // Keep caller's existing Android HandlerThread priority (nice_val = 0 leaves priority unchanged).
  return (jint)supervins::pinCurrentThreadToCluster(supervins::CpuCluster::PRIME, tag.c_str(), 0);
}
