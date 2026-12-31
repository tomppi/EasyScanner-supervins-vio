#include "vio_state.h"

namespace vio_internal {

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

}  // namespace vio_internal

using namespace vio_internal;

namespace {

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

static std::atomic<double> g_default_kf_dist_m{0.025};
static std::atomic<double> g_default_kf_angle_deg{7.0};
static std::atomic<double> g_default_kf_hb_sec{0.80};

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
  st->loop_closer->setSnapshotSpacing(
      g_default_kf_dist_m.load(std::memory_order_relaxed),
      g_default_kf_angle_deg.load(std::memory_order_relaxed),
      g_default_kf_hb_sec.load(std::memory_order_relaxed));
  {
    bool skip_live_wide = false;
    if (FILE *fp = std::fopen((config_dir + "/pc_offload_skip_wide_patches").c_str(), "rb")) {
      std::fclose(fp);
      skip_live_wide = true;
    }
    st->loop_closer->setSkipLiveWidePatches(skip_live_wide);
  }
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
  st->pyr_w = std::clamp(cfg.stereo_pyr_width, CAM_W, 1920);
  st->pyr_h = std::clamp(cfg.stereo_pyr_height, CAM_H, 1440);
  st->pyr_scale = static_cast<double>(st->pyr_w) / static_cast<double>(CAM_W);
  st->pyr_scale_y = static_cast<double>(st->pyr_h) / static_cast<double>(CAM_H);
  st->stereo_lk_win = (st->pyr_w >= 1440) ? 25 : 21;
  const int default_lk_levels = (st->pyr_w >= 1440) ? 4 : 3;
  st->stereo_lk_levels.store(default_lk_levels, std::memory_order_relaxed);
  st->stereo_pyr_levels = default_lk_levels;
  st->stereo_rect_ready = false;
  st->frontend.clearRectifiedCam0();
  st->stereo_photo_samples.clear();
  if (st->stereo_active && st->loop_closer) {
    st->loop_closer->setCam1Intrinsics(
        cfg.cam1_fx, cfg.cam1_fy, cfg.cam1_cx, cfg.cam1_cy, cfg.width, cfg.height,
        cfg.cam1_k1, cfg.cam1_k2, cfg.cam1_p1, cfg.cam1_p2);
  }

  if (st->stereo_active) {
    try {
      const Eigen::Matrix3d R_c1_c0 = cfg.R_IC1.transpose() * cfg.R_IC;
      const Eigen::Vector3d t_c1_c0 = cfg.R_IC1.transpose() * (cfg.t_IC - cfg.t_IC1);
      // Pixel-centered scaled intrinsics for dynamic stereo rectification & PyrLK (exact ray identity).
      const double fx0_hi = cfg.fx * st->pyr_scale;
      const double fy0_hi = cfg.fy * st->pyr_scale_y;
      const double cx0_hi = (cfg.cx + 0.5) * st->pyr_scale - 0.5;
      const double cy0_hi = (cfg.cy + 0.5) * st->pyr_scale_y - 0.5;
      const double fx1_hi = cfg.cam1_fx * st->pyr_scale;
      const double fy1_hi = cfg.cam1_fy * st->pyr_scale_y;
      const double cx1_hi = (cfg.cam1_cx + 0.5) * st->pyr_scale - 0.5;
      const double cy1_hi = (cfg.cam1_cy + 0.5) * st->pyr_scale_y - 0.5;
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
      const cv::Size sz(st->pyr_w, st->pyr_h);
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
        const int erode_k = std::max(11, (static_cast<int>(std::lround(25.0 * (st->pyr_scale / 1.5))) | 1));
        cv::Mat k = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(erode_k, erode_k));
        cv::erode(both, st->rect_overlap_mask, k);

        // Precompute sparse valid stereo overlap pairs (~1,200 points) for zero-lag ~15 us
        // photometric exposure matching inside the GPU stereo_rect_pyr shader.
        const int pstep = std::max(8, st->pyr_w / 48);
        st->stereo_photo_samples.reserve(2048);
        const float inv_pw = 1.0f / static_cast<float>(st->pyr_w);
        const float inv_ph = 1.0f / static_cast<float>(st->pyr_h);
        for (int y = pstep / 2; y < st->pyr_h; y += pstep) {
          const uint8_t *pm = st->rect_overlap_mask.ptr<uint8_t>(y);
          const cv::Vec2s *m0p = st->rect_map0_xy.ptr<cv::Vec2s>(y);
          const cv::Vec2s *m1p = st->rect_map1_xy.ptr<cv::Vec2s>(y);
          for (int x = pstep / 2; x < st->pyr_w; x += pstep) {
            if (!pm[x]) continue;
            const int sx0 = m0p[x][0], sy0 = m0p[x][1];
            const int sx1 = m1p[x][0], sy1 = m1p[x][1];
            if (sx0 >= 0 && sx0 < st->pyr_w && sy0 >= 0 && sy0 < st->pyr_h &&
                sx1 >= 0 && sx1 < st->pyr_w && sy1 >= 0 && sy1 < st->pyr_h) {
              st->stereo_photo_samples.push_back(VioState::OverlapPhotoSample{
                  (static_cast<float>(sx0) + 0.5f) * inv_pw,
                  (static_cast<float>(sy0) + 0.5f) * inv_ph,
                  (static_cast<float>(sx1) + 0.5f) * inv_pw,
                  (static_cast<float>(sy1) + 0.5f) * inv_ph,
              });
            }
          }
        }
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
        st->frontend.setRectifiedCam0(
            st->pyr_w, st->pyr_h,
            st->rect_fx, st->rect_fy, st->rect_cx, st->rect_cy,
            st->R_r0_c0, st->stereo_lk_win,
            st->rect_map0_xy, st->rect_map0_interp);
        const bool vk_stereo_ok = supervins::VkComputeHub::instance().isStereoAvailable();
        __android_log_print(
            ANDROID_LOG_INFO, VTAG,
            "Stereo rectify %dx%d ready (vk=%d, lvl=%d, win=%d, photoPts=%zu, unifiedCam0=1): f_rect=%.1f B=%.2fmm axis=%s P1_t=%.3f interCamDt=%.2fms",
            st->pyr_w, st->pyr_h, vk_stereo_ok ? 1 : 0, default_lk_levels, st->stereo_lk_win,
            st->stereo_photo_samples.size(), st->rect_fx, t_c1_c0.norm() * 1000.0,
            st->rect_horizontal ? "X" : "Y",
            st->rect_horizontal ? st->rect_p1_tx : st->rect_p1_ty,
            st->inter_cam_dt_sec * 1000.0);
      }
    } catch (const std::exception &e) {
      __android_log_print(ANDROID_LOG_WARN, VTAG, "stereoRectify init failed: %s", e.what());
      st->stereo_rect_ready = false;
      st->frontend.clearRectifiedCam0();
    }
  }

  // Always launch the pyramid/stereo worker, Stage-2 stereo PyrLK matcher, and Stage-3 Ceres backend.
  st->stereo_thread = std::thread(stereoWorkerLoop, st);
  st->stereo_match_thread = std::thread(stereoMatchWorkerLoopFwd, st);
  st->backend_thread = std::thread(backendWorkerLoop, st);

  __android_log_print(
      ANDROID_LOG_INFO, VTAG,
      "SuperVINS created (stereo=%d, pyr=%dx%d, rs=%d, mt=1, cvThreads=%d, maxCnt=%d, iter=%d, solverMs=%.0f): K=[%.1f,%.1f,%.1f,%.1f] dist=[%.3f,%.3f,%.4f,%.4f] td=%.4fs(est=%d) "
      "acc_n=%.3f gyr_n=%.4f R_IC=[%.3f,%.3f,%.3f; %.3f,%.3f,%.3f; %.3f,%.3f,%.3f] t_IC=[%.4f,%.4f,%.4f]",
      st->stereo_active ? 1 : 0, st->pyr_w, st->pyr_h, ROLLING_SHUTTER, cv::getNumThreads(), cfg.max_cnt, cfg.max_num_iterations, cfg.max_solver_time * 1000.0,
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
  supervins::setGlobalObjectBox3D(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, false);
  supervins::clearTrack3DGate();
  supervins::setObjectRoi640(0.0f, 0.0f, 0.0f, 0.0f, false);
  sp_set_user_track_roi_poly(nullptr, nullptr, 0, 0.70f, 0);
  sp_set_track_priors_640(nullptr, nullptr, 0);
  st->stereo_cancel.store(true, std::memory_order_release);
  st->imu_ready.notify_all();
  st->stereo_cv.notify_all();
  st->st_match_cv.notify_all();
  st->st_match_space_cv.notify_all();
  st->backend_cv.notify_all();
  st->backend_space_cv.notify_all();
  if (st->stereo_thread.joinable()) {
    st->stereo_thread.join();
  }
  if (st->stereo_match_thread.joinable()) {
    st->stereo_match_thread.join();
  }
  if (st->backend_thread.joinable()) {
    st->backend_thread.join();
  }
  if (st->loop_closer) {
    st->loop_closer->shutdown();
  }
  supervins::adpfPauseSession();
  {
    std::lock_guard<std::mutex> flk(st->frame_mtx);
    std::lock_guard<std::mutex> mlk(st->st_match_mtx);
    std::lock_guard<std::mutex> melk(st->st_match_exec_mtx);
    std::lock_guard<std::mutex> blk(st->backend_mtx);
    std::lock_guard<std::mutex> ilk(st->imu_mtx);
    std::lock_guard<std::mutex> slk(st->state_mtx);
    st->st_match_queue.clear();
    st->backend_queue.clear();
    st->loop_closer.reset();
    st->est.reset();
    st->initialized = false;
    st->state_history.clear();
    st->predicted_pts_snapshot.clear();
    st->solved_world_pts_snapshot.clear();
    st->has_prev_track_pose = false;
    st->prev_track_ts = -1.0;
    st->landmarks_world_xyz.clear();
    st->landmarks_world_cov6.clear();
    st->live_landmarks_world_xyz.clear();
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
    jfloatArray kpJ, jfloatArray descJ, jfloatArray covJ,
    jbyteArray gray1FullJ = nullptr, jint g1FullStride = 0, jint g1FullW = 0, jint g1FullH = 0,
    jdouble detTs = -1.0) {
  thread_local bool t_vis_pinned = false;
  if (!t_vis_pinned) {
    t_vis_pinned = true;
    // Run `vio-vis` on `BIG_VIO` (`cpu5..6`, nice -8) and keep `PRIME` (`cpu7` @ 3.36 GHz) parked
    // in deep C-state idle so sustained 60 Hz scanning never triggers a 95 C `cpuss` thermal cap.
    supervins::pinCurrentThreadToCluster(supervins::vioVisCluster(), "vio-vis", -8);
  } else {
    supervins::ensureCurrentThreadPinnedPeriodic(supervins::vioVisCluster(), "vio-vis", -8);
  }
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !std::isfinite(ts)) return JNI_FALSE;
  if (!gray0J) return JNI_FALSE;
  const jsize g0Len = env->GetArrayLength(gray0J);
  int g0W = 0, g0H = 0;
  if (!detectGrayDims(g0Len, st->pyr_w, st->pyr_h, g0W, g0H)) {
    return JNI_FALSE;
  }
  int g1W = 0, g1H = 0;
  if (gray1J != nullptr) {
    const jsize g1Len = env->GetArrayLength(gray1J);
    detectGrayDims(g1Len, st->pyr_w, st->pyr_h, g1W, g1H);
  }
  const bool haveGray1 = (g1W > 0 && g1H > 0);
  const double cam0_ro = (std::isfinite(cam0ReadoutSec) && cam0ReadoutSec > 1e-5 && cam0ReadoutSec <= 0.060)
                             ? cam0ReadoutSec : 0.0;
  const double cam1_ro = (std::isfinite(cam1ReadoutSec) && cam1ReadoutSec > 1e-5 && cam1ReadoutSec <= 0.060)
                             ? cam1ReadoutSec : 0.0;

  const jsize kp_len = kpJ ? env->GetArrayLength(kpJ) : 0;
  const jsize desc_len = descJ ? env->GetArrayLength(descJ) : 0;
  const int n = kp_len / 2;
  if (kp_len < 0 || desc_len < 0 || kp_len % 2 != 0 || desc_len % DESC_DIM != 0 || desc_len / DESC_DIM != n) return JNI_FALSE;

  try {
    std::lock_guard<std::mutex> flk(st->frame_mtx);
    auto cancelMatchingPrecompute = [&]() {
      std::lock_guard<std::mutex> slk(st->stereo_mtx);
      if (st->stereo_pre_ts == ts) {
        if (st->stereo_req_pending) {
          st->stereo_cancel.store(true, std::memory_order_release);
        }
        st->stereo_pre_saved_g0.release();
        st->stereo_pre_saved_g1.release();
      }
    };
    if (st->pending_frontend_reset.exchange(false, std::memory_order_acq_rel)) {
      supervins::CameraModel cam;
      cam.fx = st->cfg.fx; cam.fy = st->cfg.fy; cam.cx = st->cfg.cx; cam.cy = st->cfg.cy;
      cam.k1 = st->cfg.k1; cam.k2 = st->cfg.k2; cam.p1 = st->cfg.p1; cam.p2 = st->cfg.p2;
      cam.width = st->cfg.width; cam.height = st->cfg.height;
      st->frontend.reset(cam);
      st->pending_st_cam1_reset.store(true, std::memory_order_release);
      st->last_cam_ts = -1.0;
      st->has_prev_track_pose = false;
      st->prev_track_ts = -1.0;
      st->recent_track_poses.clear();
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
    Eigen::Vector3d p_IinW_now = Eigen::Vector3d::Zero();
    Eigen::Vector3d v_IinW_now = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_IC_now = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_IC_now = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_IC1_now = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_IC1_now = Eigen::Vector3d::Zero();
    std::map<int, Eigen::Vector3d> predicted_pts;
    std::unordered_map<int, Eigen::Vector3d> solved_world_pts;
    {
      std::lock_guard<std::mutex> slk(st->state_mtx);
      is_init_now = st->initialized;
      td_now = st->current_td;
      bg_now = st->bg;
      R_WI_now = st->R_WI;
      p_IinW_now = st->p_IinW;
      v_IinW_now = st->v_IinW;
      R_IC_now = st->R_IC;
      t_IC_now = st->t_IC;
      R_IC1_now = st->R_IC1;
      t_IC1_now = st->t_IC1;
      solved_world_pts = st->solved_world_pts_snapshot;
      if (solved_world_pts.empty()) {
        predicted_pts = st->predicted_pts_snapshot;
      }
    }
    bool near_kf_snapshot = false;
    if (is_init_now && st->stereo_active && st->loop_closer && st->loop_closer->isEnabled()) {
      const Eigen::Vector3d p_CinW_now = p_IinW_now + R_WI_now * t_IC_now;
      const Eigen::Matrix3d R_WC_now = R_WI_now * R_IC_now;
      if (p_CinW_now.allFinite() && R_WC_now.allFinite()) {
        near_kf_snapshot = st->loop_closer->isNearSnapshot(p_CinW_now, R_WC_now, ts);
      }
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

    // Propagate raw W_vio pose & velocity to THIS exact camera timestamp (`ts + td_now`) using the
    // buffered 480 Hz IMU samples, then project solved 3D world landmarks into `cam0(ts)`.
    // Eliminates fixed-dt `predictPtsInNextFrame()` overshoot/lag on non-uniform 60 Hz KLT cycles.
    bool have_cur_track_pose = false;
    Eigen::Matrix3d R_WC_track_ts = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_CinW_track_ts = Eigen::Vector3d::Zero();
    bool have_rel_se3_seed = false;
    Eigen::Matrix3d dR_c0_from_prev = Eigen::Matrix3d::Identity();
    Eigen::Vector3d dt_c0_from_prev = Eigen::Vector3d::Zero();
    if (is_init_now) {
      Eigen::Matrix3d R_WI_prop = R_WI_now;
      Eigen::Vector3d p_IinW_prop = p_IinW_now;
      Eigen::Vector3d v_IinW_prop = v_IinW_now;
      Eigen::Matrix3d R_IC_prop = R_IC_now;
      Eigen::Vector3d t_IC_prop = t_IC_now;
      if (propagateRawImuStateAtFrame(
              st, ts, R_WI_prop, p_IinW_prop, v_IinW_prop, R_IC_prop, t_IC_prop)) {
        R_WI_now = R_WI_prop;
        p_IinW_now = p_IinW_prop;
        v_IinW_now = v_IinW_prop;
        R_IC_now = R_IC_prop;
        t_IC_now = t_IC_prop;
      }
      if (R_WI_now.allFinite() && p_IinW_now.allFinite() && R_IC_now.allFinite() && t_IC_now.allFinite()) {
        R_WC_track_ts = R_WI_now * R_IC_now;
        p_CinW_track_ts = p_IinW_now + R_WI_now * t_IC_now;
        have_cur_track_pose = R_WC_track_ts.allFinite() && p_CinW_track_ts.allFinite();
      }
      if (have_cur_track_pose) {
        const Eigen::Matrix3d R_CW_ts = R_WC_track_ts.transpose();
        if (!solved_world_pts.empty()) {
          predicted_pts.clear();
          for (const auto &wkv : solved_world_pts) {
            const Eigen::Vector3d p_cam = R_CW_ts * (wkv.second - p_CinW_track_ts);
            if (p_cam.allFinite() && p_cam.z() > 0.06) {
              predicted_pts.emplace(wkv.first, p_cam);
            }
          }
        }
        if (st->has_prev_track_pose && st->prev_track_ts > 0.0 &&
            (ts - st->prev_track_ts) > 1e-4 && (ts - st->prev_track_ts) <= 0.15) {
          dR_c0_from_prev = R_CW_ts * st->prev_track_R_WC;
          dt_c0_from_prev = R_CW_ts * (st->prev_track_p_CinW - p_CinW_track_ts);
          have_rel_se3_seed = dR_c0_from_prev.allFinite() && dt_c0_from_prev.allFinite();
        }
      }
    }

    cv::Mat gray0;
    cv::Mat saved_g1_pre;
    {
      std::lock_guard<std::mutex> slk(st->stereo_mtx);
      if (st->stereo_pre_ts == ts &&
          !st->stereo_pre_saved_g0.empty() &&
          st->stereo_pre_saved_g0.rows == g0H &&
          st->stereo_pre_saved_g0.cols == g0W) {
        gray0 = st->stereo_pre_saved_g0;
        if (!st->stereo_pre_saved_g1.empty()) {
          saved_g1_pre = st->stereo_pre_saved_g1;
        }
      }
    }
    std::vector<float> kp(kp_len), desc(desc_len);
    std::vector<float> cov;
    const bool haveCov = (covJ != nullptr && n > 0 && env->GetArrayLength(covJ) == n * 3);
    if (haveCov) cov.resize((size_t)n * 3);
    if (gray0.empty()) {
      {
        std::lock_guard<std::mutex> slk(st->stereo_mtx);
        for (auto &m : st->pre_gray_pool) {
          if (m.rows == g0H && m.cols == g0W && m.type() == CV_8UC1 && m.u &&
              __atomic_load_n(&m.u->refcount, __ATOMIC_ACQUIRE) == 1) {
            gray0 = m;
            break;
          }
        }
        if (gray0.empty()) {
          gray0.create(g0H, g0W, CV_8UC1);
          if (st->pre_gray_pool.size() < 16u) st->pre_gray_pool.push_back(gray0);
        }
      }
      env->GetByteArrayRegion(gray0J, 0, g0W * g0H, reinterpret_cast<jbyte *>(gray0.data));
      if (env->ExceptionCheck()) {
        cancelMatchingPrecompute();
        return JNI_FALSE;
      }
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
          if (!run_stereo && st->stereo_pre_has_cam1 && st->stereo_req_pending &&
              !(st->stereo_active && st->stereo_rect_ready)) {
            // Monocular fallback only: when unified stereo0 is active, keep Pass-1 stereo0 alive for trackFrame.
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
          {
            std::lock_guard<std::mutex> slk(st->stereo_mtx);
            for (auto &m : st->pre_gray_pool) {
              if (m.rows == g1H && m.cols == g1W && m.type() == CV_8UC1 && m.u &&
                  __atomic_load_n(&m.u->refcount, __ATOMIC_ACQUIRE) == 1) {
                gray1 = m;
                break;
              }
            }
            if (gray1.empty()) {
              gray1.create(g1H, g1W, CV_8UC1);
              if (st->pre_gray_pool.size() < 16u) st->pre_gray_pool.push_back(gray1);
            }
          }
          env->GetByteArrayRegion(gray1J, 0, g1W * g1H, reinterpret_cast<jbyte *>(gray1.data));
          if (env->ExceptionCheck()) return JNI_FALSE;
          if (saved_g1_pre.empty()) {
            saved_g1_pre = gray1;
          }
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
          st->stereo_eager_mono = true;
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
      void await(supervins::VioPyr *out_pyr0, supervins::VioPyr *out_pyr1, int *out_levels = nullptr) {
        if (!kicked) return;
        kicked = false;
        const bool want_out = (out_pyr0 != nullptr || out_pyr1 != nullptr);
        if (!want_out) {
          st->stereo_cancel.store(true, std::memory_order_release);
        }
        std::unique_lock<std::mutex> slk(st->stereo_mtx);
        if (want_out && !supervins::VkComputeHub::instance().isPyrLkAvailable()) {
          while (!st->stereo_req_done && !st->shutting_down.load(std::memory_order_relaxed)) {
            slk.unlock();
            const bool helped = supervins::ParallelPyrBuilder::instance().helpActiveTask();
            slk.lock();
            if (st->stereo_req_done || st->shutting_down.load(std::memory_order_relaxed)) break;
            if (!helped) {
              st->stereo_cv.wait_for(slk, std::chrono::microseconds(250), [&] {
                return st->stereo_req_done || st->shutting_down.load(std::memory_order_relaxed);
              });
            }
          }
        } else {
          st->stereo_cv.wait(slk, [&] {
            return st->stereo_req_done || st->shutting_down.load(std::memory_order_relaxed);
          });
        }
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
        st->stereo_pre_saved_g0.release();
        st->stereo_pre_saved_g1.release();
      }
      ~StereoPrepGuard() { await(nullptr, nullptr); }
    } stereoPrepGuard{st, stereo_kicked};

    auto awaitCam0Pyr = [&](supervins::VioPyr &out_pyr) -> bool {
      if (!stereo_kicked) return false;
      std::unique_lock<std::mutex> slk(st->stereo_mtx);
      if (supervins::VkComputeHub::instance().isPyrLkAvailable()) {
        st->stereo_cv.wait(slk, [&] {
          return st->cam0_pyr_done || st->shutting_down.load(std::memory_order_relaxed);
        });
      } else {
        while (!st->cam0_pyr_done && !st->shutting_down.load(std::memory_order_relaxed)) {
          slk.unlock();
          const bool helped = supervins::ParallelPyrBuilder::instance().helpActiveTask();
          slk.lock();
          if (st->cam0_pyr_done || st->shutting_down.load(std::memory_order_relaxed)) break;
          if (!helped) {
            st->stereo_cv.wait_for(slk, std::chrono::microseconds(250), [&] {
              return st->cam0_pyr_done || st->shutting_down.load(std::memory_order_relaxed);
            });
          }
        }
      }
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
    const bool is_async_det_feed = (n > 0 && std::isfinite(detTs) && detTs > 0.0 && detTs < ts - 2e-4);
    bool have_det_se3_seed = false;
    Eigen::Matrix3d dR_c0_from_det = Eigen::Matrix3d::Identity();
    Eigen::Vector3d dt_c0_from_det = Eigen::Vector3d::Zero();
    if (is_async_det_feed && have_cur_track_pose && !st->recent_track_poses.empty()) {
      const Eigen::Matrix3d R_CW_ts = R_WC_track_ts.transpose();
      for (auto it = st->recent_track_poses.rbegin(); it != st->recent_track_poses.rend(); ++it) {
        if (std::fabs(it->ts - detTs) <= 2e-4) {
          dR_c0_from_det = R_CW_ts * it->R_WC;
          dt_c0_from_det = R_CW_ts * (it->p_CinW - p_CinW_track_ts);
          have_det_se3_seed = dR_c0_from_det.allFinite() && dt_c0_from_det.allFinite();
          break;
        }
      }
    }
    supervins::WarpedDetectionsOut warped_det_out;
    // Track RaCo-C / XFeat features on cam0 with LightGlue + 1920x1440 seeded PyrLK + PoseLib + 2x2 covs.
    auto packet = st->frontend.trackFrame(
        ts, gray0,
        n > 0 ? kp.data() : nullptr,
        n > 0 ? desc.data() : nullptr,
        n, predicted_pts,
        haveCov ? cov.data() : nullptr, awaitCam0Pyr,
        have_gyr ? &omega_cam0 : nullptr,
        have_vel_cam0 ? &vel_cam0 : nullptr,
        med_depth_m,
        have_rel_se3_seed ? &dR_c0_from_prev : nullptr,
        have_rel_se3_seed ? &dt_c0_from_prev : nullptr,
        is_async_det_feed ? static_cast<double>(detTs) : -1.0,
        have_det_se3_seed ? &dR_c0_from_det : nullptr,
        have_det_se3_seed ? &dt_c0_from_det : nullptr,
        is_async_det_feed ? &warped_det_out : nullptr);
    st->last_lg_matches_snapshot.store(st->frontend.lastLgMatches(), std::memory_order_relaxed);
    st->last_lg_ms_snapshot.store(st->frontend.lastLgMs(), std::memory_order_relaxed);
    int eff_raw_n = n;
    if (is_async_det_feed) {
      kp = std::move(warped_det_out.kp_xy);
      desc = std::move(warped_det_out.desc);
      cov = std::move(warped_det_out.cov);
      eff_raw_n = warped_det_out.count;
    }
    const double track_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_track0).count();
    if (packet.empty()) {
      stereoPrepGuard.await(nullptr, nullptr);
      return JNI_FALSE;
    }
    if (have_cur_track_pose) {
      st->prev_track_R_WC = R_WC_track_ts;
      st->prev_track_p_CinW = p_CinW_track_ts;
      st->prev_track_ts = ts;
      st->has_prev_track_pose = true;
      st->recent_track_poses.push_back(VioState::TrackPoseEntry{ts, R_WC_track_ts, p_CinW_track_ts});
      while (st->recent_track_poses.size() > 16u) st->recent_track_poses.pop_front();
    } else {
      st->has_prev_track_pose = false;
      st->prev_track_ts = -1.0;
      st->recent_track_poses.clear();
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

    const double stCam1FxSc = (std::isfinite(cam1FxScale) && cam1FxScale >= 0.90 && cam1FxScale <= 1.10) ? cam1FxScale : 1.0;
    const double stCam1FySc = (std::isfinite(cam1FyScale) && cam1FyScale >= 0.90 && cam1FyScale <= 1.10) ? cam1FyScale : 1.0;
    const double stCam1Dcx = (std::isfinite(cam1DCxPx) && std::fabs(cam1DCxPx) <= 20.0) ? cam1DCxPx : 0.0;
    const double stCam1Dcy = (std::isfinite(cam1DCyPx) && std::fabs(cam1DCyPx) <= 20.0) ? cam1DCyPx : 0.0;
    const bool stOmegaSkip = st->stereo_active && st->stereo_rect_ready && haveGray1 && !run_stereo;
    const double eff_cam1_dt_job = std::clamp(
        (std::isfinite(cam1DtSec) ? cam1DtSec : 0.0) + st->inter_cam_dt_sec, -0.05, 0.05);

    // Harvest precomputed `stereo0` + `stereo1` pyramid slabs (Pass 2 `stereo1` already ran on
    // Adreno 740 concurrently with `trackFrame`!) so `stereo_thread` is immediately ready for the
    // next 60 Hz frame while Stage-2 `vio-st-match` runs `stereo0 <-> stereo1` PyrLK off `vio-vis`.
    StereoMatchJob sjob;
    sjob.have_gray1 = haveGray1;
    sjob.run_stereo = run_stereo;
    sjob.is_init_now = is_init_now;
    sjob.near_kf_snapshot = near_kf_snapshot;
    sjob.have_gyr = have_gyr;
    sjob.have_vel_cam0 = have_vel_cam0;
    sjob.has_cam0_focus_corr = has_cam0_focus_corr;
    sjob.cam1_ro = cam1_ro;
    sjob.cam1_dt_sec = cam1DtSec;
    sjob.med_depth_m = med_depth_m;
    sjob.R_WI_now = R_WI_now;
    sjob.R_IC1_now = R_IC1_now;
    sjob.t_IC_now = t_IC_now;
    sjob.t_IC1_now = t_IC1_now;
    sjob.v_IinW_now = v_IinW_now;
    sjob.omega_cam0 = omega_cam0;
    sjob.vel_cam0 = vel_cam0;
    sjob.predicted_pts = std::move(predicted_pts);
    sjob.new_born_ids = std::move(new_born_ids);
    sjob.pyr_levels = STEREO_LK_DEFAULT_LEVELS;
    if (st->stereo_active && st->stereo_rect_ready && haveGray1 && run_stereo) {
      stereoPrepGuard.await(&sjob.pyr0, &sjob.pyr1, &sjob.pyr_levels);
    } else if (st->stereo_active) {
      stereoPrepGuard.await(nullptr, nullptr);
    }

    st->last_cam_ts = ts;

    BackendJob &job = sjob.base_job;
    job.ts = ts;
    job.cam0_readout_sec = cam0_ro;
    job.packet = std::move(packet);
    job.st_cam1_fx_sc = stCam1FxSc;
    job.st_cam1_fy_sc = stCam1FySc;
    job.st_cam1_dcx = stCam1Dcx;
    job.st_cam1_dcy = stCam1Dcy;
    job.cam1_eff_dt_sec = eff_cam1_dt_job;
    job.omega_imu = omega_imu;
    job.have_omega_imu = have_gyr && omega_imu.allFinite();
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
    job.vio_epoch = frame_epoch;
    if (is_init_now && st->loop_closer && st->loop_closer->isEnabled()) {
      job.t_ids = st->frontend.prevIds();
      job.t_kp = st->frontend.prevKp();
      // Pack descriptors into one flat contiguous `N * DESC_DIM` vector (1 alloc instead of ~200
      // small heap allocations/frame); copied unconditionally so KFs never drop 3D tracked anchors.
      const auto &src_desc = st->frontend.prevDesc();
      const size_t n_td = src_desc.size();
      job.t_desc.assign(n_td * static_cast<size_t>(DESC_DIM), 0.0f);
      job.t_desc_valid.assign(n_td, 0u);
      for (size_t i = 0; i < n_td; ++i) {
        if (src_desc[i].size() == static_cast<size_t>(DESC_DIM)) {
          std::memcpy(job.t_desc.data() + i * static_cast<size_t>(DESC_DIM),
                      src_desc[i].data(),
                      static_cast<size_t>(DESC_DIM) * sizeof(float));
          job.t_desc_valid[i] = 1u;
        }
      }
      job.t_cov = st->frontend.prevCov();
      // Zero-copy shallow cv::Mat ref (~5 ns): gray0 is freshly allocated & never mutated after fill.
      job.gray0_hi = gray0;
    }
    // Keep `near_kf_snapshot_hint` owned strictly by `vio-backend` (cleared right when a KF is
    // actually submitted, instead of prematurely wiped on every `vio-vis` frame) so FrameProcessor
    // keeps full 1920x1440 Wide luma throughout the KF approach window, AND keep the zero-copy
    // `saved_g1_pre` fallback active whenever `g1FullW >= st->pyr_w` so 100% of KFs carry Wide luma.
    if (eff_raw_n > 0 &&
        (near_kf_snapshot ||
         (is_init_now && st->stereo_active && st->loop_closer && st->loop_closer->isEnabled() &&
          g1FullW >= st->pyr_w)) &&
        gray1FullJ != nullptr &&
        g1FullW >= CAM_W && g1FullH >= CAM_H &&
        g1FullW <= 4200 && g1FullH <= 3200 &&
        g1FullStride >= g1FullW &&
        st->cfg.width > 0 && st->cfg.height > 0 &&
        g1FullW * st->cfg.height == g1FullH * st->cfg.width) {
      const jsize full_len = env->GetArrayLength(gray1FullJ);
      const int64_t req_len =
          static_cast<int64_t>(g1FullStride) * static_cast<int64_t>(g1FullH - 1) + g1FullW;
      if (full_len >= req_len) {
        if (!saved_g1_pre.empty() && saved_g1_pre.cols == g1FullW && saved_g1_pre.rows == g1FullH &&
            saved_g1_pre.type() == CV_8UC1) {
          // Zero-copy shallow ref (~5 ns) to the exact 1920x1440 gray1 already staged by precompute.
          job.gray1_full = saved_g1_pre;
        } else {
          // Reuse pooled 1920x1440 cv::Mat buffers on `vio-vis` (refcount == 1 means backend finished)
          // to eliminate ~24/s 2.76 MB heap mmap/munmap churn.
          thread_local std::vector<cv::Mat> full_g1_pool;
          cv::Mat g1_full;
          for (auto &m : full_g1_pool) {
            if (m.rows == g1FullH && m.cols == g1FullW && m.type() == CV_8UC1 && m.u &&
                __atomic_load_n(&m.u->refcount, __ATOMIC_ACQUIRE) == 1) {
              g1_full = m;
              break;
            }
          }
          if (g1_full.empty()) {
            g1_full.create(g1FullH, g1FullW, CV_8UC1);
            if (full_g1_pool.size() < 3u) full_g1_pool.push_back(g1_full);
          }
          bool copy_ok = false;
          if (g1FullStride == g1FullW) {
            env->GetByteArrayRegion(
                gray1FullJ, 0, g1FullW * g1FullH, reinterpret_cast<jbyte *>(g1_full.data));
            copy_ok = !env->ExceptionCheck();
            if (!copy_ok) env->ExceptionClear();
          } else {
            thread_local std::vector<uint8_t> fullScratch;
            if (static_cast<int64_t>(fullScratch.size()) < req_len) {
              fullScratch.resize(static_cast<size_t>(req_len));
            }
            env->GetByteArrayRegion(
                gray1FullJ, 0, static_cast<jsize>(req_len), reinterpret_cast<jbyte *>(fullScratch.data()));
            if (!env->ExceptionCheck()) {
              const uint8_t *raw_ptr = fullScratch.data();
              for (int r = 0; r < g1FullH; ++r) {
                std::memcpy(g1_full.ptr<uint8_t>(r), raw_ptr + static_cast<size_t>(r) * g1FullStride,
                            static_cast<size_t>(g1FullW));
              }
              copy_ok = true;
            } else {
              env->ExceptionClear();
            }
          }
          if (copy_ok) {
            job.gray1_full = std::move(g1_full);
          }
        }
      }
    }
    job.raw_kp = std::move(kp);
    job.raw_desc = std::move(desc);
    job.raw_cov = std::move(cov);
    job.raw_n = eff_raw_n;

    {
      std::unique_lock<std::mutex> mlk(st->st_match_mtx);
      st->st_match_space_cv.wait(mlk, [&] {
        return st->st_match_queue.size() < 2u || st->shutting_down.load(std::memory_order_relaxed);
      });
      if (st->shutting_down.load(std::memory_order_relaxed)) return JNI_FALSE;
      st->st_match_queue.push_back(std::move(sjob));
    }
    st->st_match_cv.notify_one();
    return JNI_TRUE;
  } catch (const std::exception &e) {
    __android_log_print(ANDROID_LOG_ERROR, VTAG, "feedFrame exception: %s", e.what());
    return JNI_FALSE;
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioMarkAsyncDetAnchor(
    JNIEnv *, jclass, jlong h, jdouble anchorTs) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !std::isfinite(anchorTs)) return;
  st->frontend.markDetAnchorTimestamp(static_cast<double>(anchorTs));
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioFeedFrame(
    JNIEnv *env, jclass, jlong h, jbyteArray grayJ, jdouble ts,
    jdouble cam0FxScale, jdouble cam0FyScale, jdouble cam0DCxPx, jdouble cam0DCyPx,
    jdouble cam0ReadoutSec, jfloatArray kpJ, jfloatArray descJ, jfloatArray covJ,
    jdouble detTs) {
  return feedFrameInternal(env, h, grayJ, nullptr, ts, 0.0,
                           cam0FxScale, cam0FyScale, cam0DCxPx, cam0DCyPx,
                           1.0, 1.0, 0.0, 0.0,
                           cam0ReadoutSec, 0.0, kpJ, descJ, covJ,
                           nullptr, 0, 0, 0, detTs);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioFeedStereoFrame(
    JNIEnv *env, jclass, jlong h, jbyteArray gray0J, jbyteArray gray1J,
    jdouble ts, jdouble cam1DtSec,
    jdouble cam0FxScale, jdouble cam0FyScale, jdouble cam0DCxPx, jdouble cam0DCyPx,
    jdouble cam1FxScale, jdouble cam1FyScale, jdouble cam1DCxPx, jdouble cam1DCyPx,
    jdouble cam0ReadoutSec, jdouble cam1ReadoutSec,
    jfloatArray kpJ, jfloatArray descJ, jfloatArray covJ,
    jbyteArray gray1FullJ, jint g1FullStride, jint g1FullW, jint g1FullH,
    jdouble detTs) {
  return feedFrameInternal(
      env, h, gray0J, gray1J, ts, cam1DtSec,
      cam0FxScale, cam0FyScale, cam0DCxPx, cam0DCyPx,
      cam1FxScale, cam1FyScale, cam1DCxPx, cam1DCyPx,
      cam0ReadoutSec, cam1ReadoutSec, kpJ, descJ, covJ,
      gray1FullJ, g1FullStride, g1FullW, g1FullH, detTs);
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
  thread_local std::vector<float> buf;
  buf.resize((size_t)n * 3);
  env->GetFloatArrayRegion(xyzMmJ, 0, n * 3, buf.data());
  if (env->ExceptionCheck()) return;
  thread_local std::vector<Eigen::Vector3d> ray_depth;
  ray_depth.clear();
  if (ray_depth.capacity() < (size_t)n) ray_depth.reserve((size_t)n);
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

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioFeedLaserPointsWithTransform(
    JNIEnv *env, jclass, jlong h, jdouble ts, jfloatArray xyzMmJ, jint count, jdoubleArray t16J) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !st->est ||
      !xyzMmJ || count < 3 || !std::isfinite(ts)) return;
  // Early-exit BEFORE copying 36 KB over JNI or transforming points when < 14 ms since last scan.
  if (!st->est->shouldAcceptLaserTimestamp(ts)) return;

  const jsize len = env->GetArrayLength(xyzMmJ);
  const int n = std::min<int>(count, len / 3);
  if (n < 3) return;

  bool hasT = false;
  double t[12] = {};
  if (t16J && env->GetArrayLength(t16J) >= 12) {
    env->GetDoubleArrayRegion(t16J, 0, 12, t);
    if (env->ExceptionCheck()) return;
    hasT = true;
  }

  thread_local std::vector<float> buf;
  buf.resize(static_cast<size_t>(n) * 3u);
  env->GetFloatArrayRegion(xyzMmJ, 0, n * 3, buf.data());
  if (env->ExceptionCheck()) return;

  thread_local std::vector<Eigen::Vector3d> ray_depth;
  ray_depth.clear();
  if (ray_depth.capacity() < static_cast<size_t>(n)) ray_depth.reserve(static_cast<size_t>(n));
  if (hasT) {
    const double t0 = t[0], t1 = t[1], t2 = t[2], txMm = t[3] * 1000.0;
    const double t4 = t[4], t5 = t[5], t6 = t[6], tyMm = t[7] * 1000.0;
    const double t8 = t[8], t9 = t[9], t10 = t[10], tzMm = t[11] * 1000.0;
    for (int i = 0; i < n; ++i) {
      const double x0 = static_cast<double>(buf[i * 3]);
      const double y0 = static_cast<double>(buf[i * 3 + 1]);
      const double z0 = static_cast<double>(buf[i * 3 + 2]);
      const double x = static_cast<double>(static_cast<float>(t0 * x0 + t1 * y0 + t2 * z0 + txMm)) * 1e-3;
      const double y = static_cast<double>(static_cast<float>(t4 * x0 + t5 * y0 + t6 * z0 + tyMm)) * 1e-3;
      const double z = static_cast<double>(static_cast<float>(t8 * x0 + t9 * y0 + t10 * z0 + tzMm)) * 1e-3;
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z < 0.06 || z > 2.5) continue;
      ray_depth.emplace_back(x / z, y / z, z);
    }
  } else {
    for (int i = 0; i < n; ++i) {
      const double x = buf[i * 3] * 1e-3;
      const double y = buf[i * 3 + 1] * 1e-3;
      const double z = buf[i * 3 + 2] * 1e-3;
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z < 0.06 || z > 2.5) continue;
      ray_depth.emplace_back(x / z, y / z, z);
    }
  }
  if (ray_depth.size() >= 3) {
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
  const jsize arrLen = out8J ? env->GetArrayLength(out8J) : 0;
  if (!st || !out8J || arrLen < 8) return JNI_FALSE;
  jdouble outBuf[11] = {};
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    outBuf[0] = (st->initialized && st->zupt_active) ? 1.0 : 0.0;
    outBuf[1] = std::isfinite(st->current_td) ? st->current_td : 0.0;
    outBuf[2] = static_cast<double>(st->reboot_epoch_.load(std::memory_order_acquire));
    outBuf[3] = std::isfinite(st->grav_cam0.x()) ? st->grav_cam0.x() : 0.0;
    outBuf[4] = std::isfinite(st->grav_cam0.y()) ? st->grav_cam0.y() : 0.0;
    outBuf[5] = std::isfinite(st->grav_cam0.z()) ? st->grav_cam0.z() : 1.0;
    outBuf[6] = static_cast<double>(st->stereo_obs_snapshot);
    outBuf[7] = static_cast<double>(st->initialized ? (st->landmarks_world_xyz.size() / 3) : 0);
  }
  outBuf[8] = static_cast<double>(st->last_lg_matches_snapshot.load(std::memory_order_relaxed));
  outBuf[9] = st->last_lg_ms_snapshot.load(std::memory_order_relaxed);
  outBuf[10] = static_cast<double>(st->last_total_track_count.load(std::memory_order_relaxed));
  env->SetDoubleArrayRegion(out8J, 0, std::min<jsize>(arrLen, 11), outBuf);
  return JNI_TRUE;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetLandmarksWorld(
    JNIEnv *env, jclass, jlong h, jfloatArray outXyzJ, jint maxPts) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !outXyzJ || maxPts <= 0) return 0;
  st->last_landmarks_query_ns.store(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count(),
      std::memory_order_relaxed);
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
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetLandmarksWorldWithCov(
    JNIEnv *env, jclass, jlong h, jfloatArray outXyzJ, jfloatArray outCov6J, jint maxPts) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !outXyzJ || maxPts <= 0) return 0;
  st->last_landmarks_query_ns.store(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count(),
      std::memory_order_relaxed);
  const jsize arrLen = env->GetArrayLength(outXyzJ);
  int cap = std::min<int>(static_cast<int>(maxPts), static_cast<int>(arrLen / 3));
  const bool wantCov = (outCov6J != nullptr);
  if (wantCov) {
    cap = std::min<int>(cap, static_cast<int>(env->GetArrayLength(outCov6J) / 6));
  }
  if (cap <= 0) return 0;
  std::vector<float> snap_xyz;
  std::vector<float> snap_cov;
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    if (!st->initialized || st->landmarks_world_xyz.empty()) return 0;
    const size_t availPts = st->landmarks_world_xyz.size() / 3;
    const size_t nPts = std::min<size_t>(static_cast<size_t>(cap), availPts);
    snap_xyz.assign(st->landmarks_world_xyz.begin(), st->landmarks_world_xyz.begin() + nPts * 3);
    if (wantCov) {
      if (st->landmarks_world_cov6.size() >= nPts * 6) {
        snap_cov.assign(st->landmarks_world_cov6.begin(), st->landmarks_world_cov6.begin() + nPts * 6);
      } else {
        snap_cov.assign(nPts * 6, 0.0f);
      }
    }
  }
  const jsize nPts = static_cast<jsize>(snap_xyz.size() / 3);
  if (nPts > 0) {
    env->SetFloatArrayRegion(outXyzJ, 0, nPts * 3, snap_xyz.data());
    if (wantCov && snap_cov.size() >= static_cast<size_t>(nPts) * 6) {
      env->SetFloatArrayRegion(outCov6J, 0, nPts * 6, snap_cov.data());
    }
  }
  return nPts;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetLiveLandmarksWorld(
    JNIEnv *env, jclass, jlong h, jfloatArray outXyzJ, jint maxPts) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !outXyzJ || maxPts <= 0) return 0;
  st->last_landmarks_query_ns.store(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count(),
      std::memory_order_relaxed);
  const jsize arrLen = env->GetArrayLength(outXyzJ);
  const int cap = std::min<int>(static_cast<int>(maxPts), static_cast<int>(arrLen / 3));
  if (cap <= 0) return 0;
  std::vector<float> snap;
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    if (!st->initialized) return 0;
    const auto &src = !st->live_landmarks_world_xyz.empty()
        ? st->live_landmarks_world_xyz
        : st->landmarks_world_xyz;
    if (src.empty()) return 0;
    const size_t availPts = src.size() / 3;
    const size_t nPts = std::min<size_t>(static_cast<size_t>(cap), availPts);
    snap.assign(src.begin(), src.begin() + nPts * 3);
  }
  const jsize nPts = static_cast<jsize>(snap.size() / 3);
  if (nPts > 0) {
    env->SetFloatArrayRegion(outXyzJ, 0, nPts * 3, snap.data());
  }
  return nPts;
}

// Projects active frontend tracks to `ts` using 480 Hz IMU-propagated pose (`solved_world_pts_snapshot`
// + relative SE(3) / rotation seed for newly born 1-frame tracks) and writes 640x480 hysteresis priors
// into `sp_tflite.cpp` right before `runXFeat` executes on `vio-vis`.
extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSyncTrackPriorsAt(
    JNIEnv *, jclass, jlong h, jdouble ts) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !std::isfinite(ts)) {
    sp_set_track_priors_640(nullptr, nullptr, 0);
    return;
  }
  if (st->pending_frontend_reset.load(std::memory_order_acquire)) {
    sp_set_track_priors_640(nullptr, nullptr, 0);
    return;
  }
  std::lock_guard<std::mutex> flk(st->frame_mtx);
  const auto &pIds = st->frontend.prevIds();
  const auto &pAges = st->frontend.prevAge();
  const auto &pKps = st->frontend.prevKp();
  const auto &pUns = st->frontend.prevUn();
  const size_t nPrev = std::min({pIds.size(), pAges.size(), pKps.size(), pUns.size()});
  if (nPrev == 0) {
    sp_set_track_priors_640(nullptr, nullptr, 0);
    return;
  }

  bool is_init_now = false;
  Eigen::Matrix3d R_WI_now = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_IinW_now = Eigen::Vector3d::Zero();
  Eigen::Vector3d v_IinW_now = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_IC_now = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_IC_now = Eigen::Vector3d::Zero();
  std::unordered_map<int, Eigen::Vector3d> solved_world_pts;
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    is_init_now = st->initialized;
    if (is_init_now) {
      R_WI_now = st->R_WI;
      p_IinW_now = st->p_IinW;
      v_IinW_now = st->v_IinW;
      R_IC_now = st->R_IC;
      t_IC_now = st->t_IC;
      solved_world_pts = st->solved_world_pts_snapshot;
    }
  }

  bool have_pose = false;
  Eigen::Matrix3d R_CW_ts = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_CinW_ts = Eigen::Vector3d::Zero();
  bool have_rel = false;
  Eigen::Matrix3d dR_c0_from_prev = Eigen::Matrix3d::Identity();
  Eigen::Vector3d dt_c0_from_prev = Eigen::Vector3d::Zero();
  if (is_init_now) {
    Eigen::Matrix3d R_WI_prop = R_WI_now;
    Eigen::Vector3d p_IinW_prop = p_IinW_now;
    Eigen::Vector3d v_IinW_prop = v_IinW_now;
    Eigen::Matrix3d R_IC_prop = R_IC_now;
    Eigen::Vector3d t_IC_prop = t_IC_now;
    if (propagateRawImuStateAtFrame(
            st, ts, R_WI_prop, p_IinW_prop, v_IinW_prop, R_IC_prop, t_IC_prop)) {
      R_WI_now = R_WI_prop;
      p_IinW_now = p_IinW_prop;
      v_IinW_now = v_IinW_prop;
      R_IC_now = R_IC_prop;
      t_IC_now = t_IC_prop;
    }
    if (R_WI_now.allFinite() && p_IinW_now.allFinite() && R_IC_now.allFinite() && t_IC_now.allFinite()) {
      const Eigen::Matrix3d R_WC_ts = R_WI_now * R_IC_now;
      p_CinW_ts = p_IinW_now + R_WI_now * t_IC_now;
      if (R_WC_ts.allFinite() && p_CinW_ts.allFinite()) {
        R_CW_ts = R_WC_ts.transpose();
        have_pose = true;
        if (st->has_prev_track_pose && st->prev_track_ts > 0.0 &&
            (ts - st->prev_track_ts) > 1e-4 && (ts - st->prev_track_ts) <= 0.15) {
          dR_c0_from_prev = R_CW_ts * st->prev_track_R_WC;
          dt_c0_from_prev = R_CW_ts * (st->prev_track_p_CinW - p_CinW_ts);
          have_rel = dR_c0_from_prev.allFinite() && dt_c0_from_prev.allFinite();
        }
      }
    }
  }

  const supervins::CameraModel &cam = st->frontend.currentCamera();
  const int W = (cam.width > 0) ? cam.width : CAM_W;
  const int H = (cam.height > 0) ? cam.height : CAM_H;
  float priorXY[400];
  float priorBoost[200];
  int outN = 0;
  constexpr double kDefaultZ = 0.45;
  auto emitPriorSlot = [&](size_t i, float boostVal) {
    cv::Point2f pred = pKps[i];
    bool projected = false;
    if (have_pose && !solved_world_pts.empty()) {
      auto it = solved_world_pts.find(pIds[i]);
      if (it != solved_world_pts.end()) {
        const Eigen::Vector3d p_cam = R_CW_ts * (it->second - p_CinW_ts);
        cv::Point2f uv;
        if (p_cam.allFinite() && p_cam.z() > 0.06 && cam.project(p_cam, uv) &&
            std::isfinite(uv.x) && std::isfinite(uv.y)) {
          pred = uv;
          projected = true;
        }
      }
    }
    if (!projected && have_rel) {
      const Eigen::Vector3d p_prev(pUns[i].x() * kDefaultZ, pUns[i].y() * kDefaultZ, kDefaultZ);
      const Eigen::Vector3d p_cur = dR_c0_from_prev * p_prev + dt_c0_from_prev;
      cv::Point2f uv;
      if (p_cur.allFinite() && p_cur.z() > 0.06 && cam.project(p_cur, uv) &&
          std::isfinite(uv.x) && std::isfinite(uv.y)) {
        pred = uv;
      }
    }
    if (!std::isfinite(pred.x) || !std::isfinite(pred.y)) return;
    if (pred.x < 2.0f || pred.y < 2.0f || pred.x > (float)(W - 3) || pred.y > (float)(H - 3)) return;
    priorXY[2 * outN] = pred.x;
    priorXY[2 * outN + 1] = pred.y;
    priorBoost[outN] = boostVal;
    ++outN;
  };
  // Pass 1: Verified multi-frame tracks (`age >= 2`) get full hysteresis + rank tie-breaker.
  for (size_t i = 0; i < nPrev && outN < 200; ++i) {
    if (pAges[i] < 2) continue;
    emitPriorSlot(i, (pAges[i] >= 4) ? 1.45f : 1.25f);
  }
  // Pass 2: Newly spawned `age == 1` detections get a primary-only (`p.v > THRESH_PRIMARY`)
  // Top-200 rank tie-breaker (`1.15f`) so fresh corners mature cleanly to `age >= 2` instead
  // of churning out of Top-200 on frame 2.
  for (size_t i = 0; i < nPrev && outN < 200; ++i) {
    if (pAges[i] != 1) continue;
    emitPriorSlot(i, 1.15f);
  }
  sp_set_track_priors_640(priorXY, priorBoost, outN);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetStableTrackedKp640(
    JNIEnv *env, jclass, jlong h, jint minAge, jfloatArray outKpXyJ) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !outKpXyJ) return 0;
  const jsize capFloats = env->GetArrayLength(outKpXyJ);
  const int maxPts = static_cast<int>(capFloats / 2);
  if (maxPts <= 0) return 0;
  const int reqAge = std::max(1, static_cast<int>(minAge));
  std::vector<float> tmp;
  tmp.reserve(static_cast<size_t>(std::min(maxPts, 300)) * 2u);
  {
    std::lock_guard<std::mutex> flk(st->frame_mtx);
    const auto &pKps = st->frontend.prevKp();
    const auto &pAges = st->frontend.prevAge();
    const size_t n = std::min(pKps.size(), pAges.size());
    for (size_t i = 0; i < n && static_cast<int>(tmp.size() / 2u) < maxPts; ++i) {
      if (pAges[i] >= reqAge && std::isfinite(pKps[i].x) && std::isfinite(pKps[i].y)) {
        tmp.push_back(pKps[i].x);
        tmp.push_back(pKps[i].y);
      }
    }
  }
  if (!tmp.empty()) {
    env->SetFloatArrayRegion(outKpXyJ, 0, static_cast<jsize>(tmp.size()), tmp.data());
    if (env->ExceptionCheck()) {
      env->ExceptionClear();
      return 0;
    }
  }
  return static_cast<jint>(tmp.size() / 2u);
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
  const int req_lvl = std::clamp(static_cast<int>(maxLevel), 1, 4);
  // At >=1440w stereo pyramid resolution (e.g. 1920x1440), keep >=4 levels (0..4) so large
  // close-range disparities (~120 px at 15 cm) stay well inside the coarsest PyrLK window.
  const int lvl = (st->pyr_w >= 1440) ? std::clamp(std::max(req_lvl + 1, 4), 3, 4) : req_lvl;
  const int prev = st->stereo_lk_levels.exchange(lvl, std::memory_order_relaxed);
  if (prev != lvl) {
    __android_log_print(
        ANDROID_LOG_INFO, VTAG,
        "Stereo PyrLK pyramid levels updated: maxLevel=%d (%d levels, 0..%d; req=%d @ %dx%d)",
        lvl, lvl + 1, lvl, req_lvl, st->pyr_w, st->pyr_h);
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
    const float eff_epi = epi * static_cast<float>(st->pyr_scale / 1.5);
    __android_log_print(
        ANDROID_LOG_INFO, VTAG,
        "Stereo epipolar gate updated: maxEpi=%.2f px @ %dx%d (%.2f px @ 960x720, %.2f px @ 640x480)",
        eff_epi, st->pyr_w, st->pyr_h, epi, epi / 1.5f);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetCameraIso(
    JNIEnv *, jclass, jlong h, jint cam0Iso, jint cam1Iso) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st) return;
  const int c0 = std::clamp(static_cast<int>(cam0Iso), 0, 25600);
  const int c1 = std::clamp(static_cast<int>(cam1Iso), 0, 25600);
  const int prev0 = st->cam0_iso.exchange(c0, std::memory_order_relaxed);
  const int prev1 = st->cam1_iso.exchange(c1, std::memory_order_relaxed);
  const float sr0 = bilateralSigmaRForIso(c0);
  const float sr1 = bilateralSigmaRForIso(c1);
  if (std::fabs(sr0 - bilateralSigmaRForIso(prev0)) >= 0.5f ||
      std::fabs(sr1 - bilateralSigmaRForIso(prev1)) >= 0.5f) {
    __android_log_print(
        ANDROID_LOG_INFO, VTAG,
        "PyrLK ISO bilateral updated: cam0_iso=%d (sigma_r=%.1f) cam1_iso=%d (sigma_r=%.1f)",
        c0, sr0, c1, sr1);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioResetLoopMap(JNIEnv *, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st) return;
  if (st->loop_closer) st->loop_closer->reset();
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

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetPreScanBaLockStatus(
    JNIEnv *env, jclass, jlong h, jintArray out2J) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->loop_closer || !out2J || env->GetArrayLength(out2J) < 2) return JNI_FALSE;
  jint out2[2] = {
      static_cast<jint>(st->loop_closer->fixedAnchorCount()),
      static_cast<jint>(st->loop_closer->lockedAnchorPointCount()),
  };
  env->SetIntArrayRegion(out2J, 0, 2, out2);
  return JNI_TRUE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioIsNearLoopSnapshot(JNIEnv *, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed)) return JNI_FALSE;
  return st->near_kf_snapshot_hint.load(std::memory_order_relaxed) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSetKeyframeSpacing(
    JNIEnv *, jclass, jlong h, jfloat distMm, jfloat angleDeg, jfloat heartbeatSec) {
  const double dm = std::clamp(static_cast<double>(distMm) * 0.001, 0.001, 0.250);
  const double ad = std::clamp(static_cast<double>(angleDeg), 0.25, 30.0);
  const double hb = std::clamp(static_cast<double>(heartbeatSec), 0.05, 5.0);
  g_default_kf_dist_m.store(dm, std::memory_order_relaxed);
  g_default_kf_angle_deg.store(ad, std::memory_order_relaxed);
  g_default_kf_hb_sec.store(hb, std::memory_order_relaxed);
  auto *st = reinterpret_cast<VioState *>(h);
  if (st && !st->shutting_down.load(std::memory_order_relaxed) && st->loop_closer) {
    st->loop_closer->setSnapshotSpacing(dm, ad, hb);
    __android_log_print(
        ANDROID_LOG_INFO, VTAG,
        "VIO keyframe capture spacing updated: dist=%.1f mm, angle=%.2f deg, heartbeat=%.2f s (unlimited KFs)",
        dm * 1000.0, ad, hb);
  }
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

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioGetPoseGraphDeltas6DoF(JNIEnv *env, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->loop_closer) return nullptr;
  std::vector<double> deltas = st->loop_closer->exportPoseGraphDeltas6DoF();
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
