#include "supervins_frontend.h"
#include "optical_flow_pyr_pool.h"
#include "parallel_pyrlk.h"
#include "raco_object_roi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include <android/log.h>
#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <PoseLib/robust.h>

#define FTAG "SuperVinsTrack"

extern "C" int sp_lightglue_ready();
extern "C" int sp_lightglue_max_kp();
extern "C" int sp_lightglue_match(const float *kp0, const float *desc0, int n0,
                                  const float *kp1, const float *desc1, int n1,
                                  int *pairs, int maxPairs);
extern "C" float sp_lightglue_last_avg_score();
extern "C" void sp_npu_vio_vis_set_busy(int busy);
extern "C" void sp_set_track_priors_640(const float *xy, const float *boost, int count);

namespace supervins {

namespace {

constexpr int LG_MAX_KP = 200;
constexpr int CERES_MAX_FEATURES = 180;
constexpr int DESC_DIM = 64;

std::atomic<int> g_max_tracks{200};
std::atomic<float> g_min_dist{5.0f};
std::atomic<int> g_lightglue_on{1};
std::atomic<int> g_klt_fallback_on{0};
std::atomic<float> g_ransac_px{4.0f};
std::atomic<int> g_reacq_enabled{0};

std::atomic<float> g_band_cx{0.f}, g_band_cy{0.f}, g_band_nx{0.f}, g_band_ny{1.f}, g_band_hw{0.f};
std::atomic<int> g_band_on{0};

inline bool laserBandHit(float x, float y) {
  if (!g_band_on.load(std::memory_order_relaxed)) return false;
  const float d = g_band_nx.load(std::memory_order_relaxed) * (x - g_band_cx.load(std::memory_order_relaxed)) +
                  g_band_ny.load(std::memory_order_relaxed) * (y - g_band_cy.load(std::memory_order_relaxed));
  return std::fabs(d) < g_band_hw.load(std::memory_order_relaxed);
}

inline bool inBounds(const cv::Point2f &p, int w, int h) {
  return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= 2.0f && p.y >= 2.0f && p.x <= w - 3.0f && p.y <= h - 3.0f;
}

// Refine keypoints to true sub-pixel corners in `gray`'s native resolution (1920x1440, 960x720,
// or 640x480) via exact pixel-centered scaling and local gradient-orthogonality cornerSubPix,
// skipping features < 8 px from the border and clamping shifts tightly in canonical 640x480 px.
void refineCornerSubPixSafe(
    const cv::Mat &gray, std::vector<cv::Point2f> &pts,
    int canonW, int canonH, float maxShiftPx = 1.25f,
    int maxIter = 15, double eps = 0.01) {
  if (pts.empty() || gray.empty() || gray.type() != CV_8UC1 || canonW <= 0 || canonH <= 0) return;
  const int pyrW = gray.cols, pyrH = gray.rows;
  const float sx = (float)pyrW / (float)canonW;
  const float sy = (float)pyrH / (float)canonH;
  const float invSx = 1.0f / sx;
  const float invSy = 1.0f / sy;
  const int winHalf = (sx > 2.25f) ? 5 : 4;
  constexpr float kMinBorderPx = 8.0f;
  const float pyrMargin = std::max(kMinBorderPx, (float)(winHalf + 1));
  std::vector<cv::Point2f> work;
  std::vector<size_t> mapIdx;
  work.reserve(pts.size());
  mapIdx.reserve(pts.size());
  for (size_t i = 0; i < pts.size(); ++i) {
    const cv::Point2f &p = pts[i];
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) continue;
    if (p.x < kMinBorderPx || p.y < kMinBorderPx ||
        p.x > (float)canonW - kMinBorderPx - 1.0f || p.y > (float)canonH - kMinBorderPx - 1.0f) {
      continue;
    }
    const float px = (p.x + 0.5f) * sx - 0.5f;
    const float py = (p.y + 0.5f) * sy - 0.5f;
    if (px >= pyrMargin && py >= pyrMargin &&
        px <= (float)pyrW - pyrMargin - 1.0f && py <= (float)pyrH - pyrMargin - 1.0f) {
      work.emplace_back(px, py);
      mapIdx.push_back(i);
    }
  }
  if (work.empty()) return;
  auto crit = cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, maxIter, eps);
  cv::cornerSubPix(gray, work, cv::Size(winHalf, winHalf), cv::Size(-1, -1), crit);
  const float maxShift2 = maxShiftPx * maxShiftPx;
  for (size_t k = 0; k < work.size(); ++k) {
    const size_t idx = mapIdx[k];
    const cv::Point2f &orig = pts[idx];
    const cv::Point2f ref((work[k].x + 0.5f) * invSx - 0.5f, (work[k].y + 0.5f) * invSy - 0.5f);
    const float dx = ref.x - orig.x, dy = ref.y - orig.y;
    if (inBounds(ref, canonW, canonH) && !laserBandHit(ref.x, ref.y) && (dx * dx + dy * dy) <= maxShift2) {
      pts[idx] = ref;
    }
  }
}

}  // namespace

void setLaserBand(float cx, float cy, float nx, float ny, float half_width, int on) {
  g_band_cx.store(cx, std::memory_order_relaxed);
  g_band_cy.store(cy, std::memory_order_relaxed);
  g_band_nx.store(nx, std::memory_order_relaxed);
  g_band_ny.store(ny, std::memory_order_relaxed);
  g_band_hw.store(half_width, std::memory_order_relaxed);
  g_band_on.store(on ? 1 : 0, std::memory_order_relaxed);
}

void setTrackCaps(int maxTracks, float minNewDist) {
  const int mt = std::max(20, std::min(LG_MAX_KP, maxTracks));
  const float md = std::max(2.0f, std::min(60.0f, minNewDist));
  g_max_tracks.store(mt, std::memory_order_relaxed);
  g_min_dist.store(md, std::memory_order_relaxed);
}

void setLightGlueEnabled(int enabled) {
  g_lightglue_on.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

void setKltFallbackEnabled(int enabled) {
  g_klt_fallback_on.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

void setRansacThresholdPx(float px) {
  g_ransac_px.store(std::max(1.0f, std::min(10.0f, px)), std::memory_order_relaxed);
}

void setReacqEnabled(int enabled) {
  g_reacq_enabled.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

bool wantsCam0SeedPyr() {
  // Overlap full multi-level (maxLevel = 3) cam0 pyramid construction on vio-stereo with
  // LighterGlue HTP inference whenever LighterGlue is active (ensureCurPyr validates depth >= 3).
  return g_lightglue_on.load(std::memory_order_relaxed) != 0 &&
         sp_lightglue_ready() != 0;
}

void SuperVinsFrontend::reset(const CameraModel &cam) {
  base_cam_ = cam;
  cam_ = cam;
  prev_size_ = cv::Size(0, 0);
  prev_pyr_.clear();
  prev_pyr_max_level_ = 0;
  prev_pyr_win_ = 0;
  prev_ts_ = -1.0;
  next_id_ = 1;
  inlier_rate_hist_.clear();
  log_counter_ = 0;
  last_tracked_ = 0;
  last_total_ = 0;
  last_lg_matches_ = 0;
  last_lg_ms_ = 0.0;
  prev_kp_.clear();
  prev_un_.clear();
  prev_ids_.clear();
  prev_age_.clear();
  prev_desc_.clear();
  prev_cov_.clear();
  emitted_ids_.clear();
  det_anchor_ts_.store(-1.0, std::memory_order_release);
  saved_det_size_ = cv::Size(0, 0);
  saved_det_pyr_.clear();
  saved_det_max_level_ = 0;
  saved_det_win_ = 0;
  saved_det_ts_ = -1.0;
  sp_set_track_priors_640(nullptr, nullptr, 0);
}

FeaturePacket SuperVinsFrontend::trackFrame(
    double timestamp,
    const cv::Mat &gray,
    const float *kp_xy,
    const float *desc,
    int n_det,
    const std::map<int, Eigen::Vector3d> &predicted_pts_cam,
    const float *kp_cov,
    const std::function<bool(std::vector<cv::Mat> &)> &await_cam0_pyr,
    const Eigen::Vector3d *omega_cam0,
    const Eigen::Vector3d *vel_cam0,
    double med_depth_m,
    const Eigen::Matrix3d *dR_cam0_from_prev,
    const Eigen::Vector3d *dt_cam0_from_prev,
    double det_timestamp,
    const Eigen::Matrix3d *dR_cur_from_det,
    const Eigen::Vector3d *dt_cur_from_det,
    WarpedDetectionsOut *warped_det_out) {
  FeaturePacket packet;
  if (gray.empty() || gray.channels() != 1) return packet;

  const int W = (cam_.width > 0) ? cam_.width : 640;
  const int H = (cam_.height > 0) ? cam_.height : 480;
  const int pyrW = gray.cols;
  const int pyrH = gray.rows;
  const float sx = (float)pyrW / (float)W;
  const float sy = (float)pyrH / (float)H;
  const float invSx = 1.0f / sx;
  const float invSy = 1.0f / sy;
  const bool hiResPyr = (sx > 1.25f && sy > 1.25f);
  const bool useRect0 = rect_cam0_.enabled && rect_cam0_.pyr_w == pyrW && rect_cam0_.pyr_h == pyrH;
  auto toPyr = [&](const cv::Point2f &p, cv::Point2f &out) -> bool {
    if (!useRect0) {
      out = cv::Point2f((p.x + 0.5f) * sx - 0.5f, (p.y + 0.5f) * sy - 0.5f);
      return std::isfinite(out.x) && std::isfinite(out.y);
    }
    const Eigen::Vector2d un = base_cam_.undistort(p.x, p.y);
    const Eigen::Vector3d pr = rect_cam0_.R_r0_c0 * Eigen::Vector3d(un.x(), un.y(), 1.0);
    if (!pr.allFinite() || pr.z() <= 0.1) return false;
    const double ur = rect_cam0_.rect_fx * (pr.x() / pr.z()) + rect_cam0_.rect_cx;
    const double vr = rect_cam0_.rect_fy * (pr.y() / pr.z()) + rect_cam0_.rect_cy;
    if (!std::isfinite(ur) || !std::isfinite(vr)) return false;
    out = cv::Point2f((float)ur, (float)vr);
    return inBounds(out, pyrW, pyrH);
  };
  auto fromPyr = [&](const cv::Point2f &p, cv::Point2f &out) -> bool {
    if (!useRect0) {
      out = cv::Point2f((p.x + 0.5f) * invSx - 0.5f, (p.y + 0.5f) * invSy - 0.5f);
      return std::isfinite(out.x) && std::isfinite(out.y);
    }
    if (!inBounds(p, pyrW, pyrH)) return false;
    const Eigen::Vector3d ray_r(
        ((double)p.x - rect_cam0_.rect_cx) / rect_cam0_.rect_fx,
        ((double)p.y - rect_cam0_.rect_cy) / rect_cam0_.rect_fy,
        1.0);
    const Eigen::Vector3d p_c0 = rect_cam0_.R_c0_r0 * ray_r;
    return base_cam_.project(p_c0, out);
  };
  const float min_dist = g_min_dist.load(std::memory_order_relaxed);
  const float min_dist2 = min_dist * min_dist;
  const int cfg_max_tracks = g_max_tracks.load(std::memory_order_relaxed);
  const bool use_lg = g_lightglue_on.load(std::memory_order_relaxed) != 0 && sp_lightglue_ready() != 0;
  const int lg_cap = use_lg ? std::max(16, std::min(LG_MAX_KP, sp_lightglue_max_kp())) : LG_MAX_KP;
  const int max_tracks = use_lg ? std::min(cfg_max_tracks, lg_cap) : cfg_max_tracks;

  // Step 1: Collect top score-ranked RaCo-C / XFeat detections after bounds & laser-band mask.
  // Do NOT apply greedy large-radius suppression before LightGlue: swapping score order between nearby
  // corners across frames destroys repeatability and halves LightGlue match counts. Spatial spacing
  // (min_dist) is enforced in Step 4 when adding NEW untracked points.
  std::vector<cv::Point2f> det_kp;
  std::vector<std::vector<float>> det_desc;
  std::vector<Eigen::Vector3f> det_cov;
  const int det_cap = use_lg ? lg_cap : std::max(cfg_max_tracks, 150);
  det_kp.reserve(std::min(std::max(n_det, 0), det_cap));
  det_desc.reserve(std::min(std::max(n_det, 0), det_cap));
  det_cov.reserve(std::min(std::max(n_det, 0), det_cap));

  for (int i = 0; i < n_det && (int)det_kp.size() < det_cap; ++i) {
    cv::Point2f p(kp_xy[2 * i], kp_xy[2 * i + 1]);
    if (!inBounds(p, W, H) || laserBandHit(p.x, p.y)) continue;
    det_kp.push_back(p);
    std::vector<float> d(DESC_DIM);
    std::memcpy(d.data(), desc + (size_t)i * DESC_DIM, DESC_DIM * sizeof(float));
    det_desc.push_back(std::move(d));
    if (kp_cov != nullptr) {
      det_cov.emplace_back(kp_cov[3 * i], kp_cov[3 * i + 1], kp_cov[3 * i + 2]);
    } else {
      det_cov.emplace_back(0.0f, 0.0f, 0.0f);
    }
  }

  std::vector<cv::Point2f> tracked_kp;
  std::vector<Eigen::Vector2d> tracked_un;
  std::vector<Eigen::Vector2d> tracked_prev_un;
  std::vector<cv::Point2f> tracked_prev_kp;
  std::vector<int> tracked_ids;
  std::vector<int> tracked_age;
  std::vector<std::vector<float>> tracked_desc;
  std::vector<Eigen::Vector3f> tracked_cov;
  std::vector<char> det_used(det_kp.size(), 0);

  int lg_matches = 0;
  int lg_gated = 0;
  int lg_refined = 0;
  int klt_carried = 0;
  float lg_avg_conf = 0.0f;
  bool f_degenerate = false;
  const char *pl_mode = "none";

  // Always maintain a multi-level (maxLevel = 3) cam0 optical-flow pyramid so fast motion tracks
  // cleanly across 1920x1440 / 960x720 / 640x480 whenever KLT runs or seeded PyrLK refines matches.
  const int kLkWin = hiResPyr ? 21 : 15;
  const bool klt_bridge_on = (g_klt_fallback_on.load(std::memory_order_relaxed) != 0);
  const bool is_async_det = (n_det > 0 && det_timestamp > 0.0 && det_timestamp < timestamp - 2e-4);
  const int cur_pyr_max_level = 3;
  const int min_req_pyr_level = (use_lg && !klt_bridge_on && !is_async_det) ? 1 : cur_pyr_max_level;
  const int cur_pyr_win = kLkWin;
  int built_pyr_level = cur_pyr_max_level;
  std::vector<cv::Mat> cur_pyr;
  double lg_ms = 0.0, pyr_wait_ms = 0.0, lk_ms = 0.0, pl_ms = 0.0;
  auto ensureCurPyr = [&]() {
    if (!cur_pyr.empty()) return;
    const auto t_pyr0 = std::chrono::steady_clock::now();
    if (await_cam0_pyr && await_cam0_pyr(cur_pyr) && !cur_pyr.empty() &&
        cur_pyr[0].cols == pyrW && cur_pyr[0].rows == pyrH) {
      const bool has_deriv = (cur_pyr.size() >= 2 && cur_pyr[1].type() == CV_16SC2);
      const int avail_levels = has_deriv
          ? (static_cast<int>(cur_pyr.size()) / 2 - 1)
          : (static_cast<int>(cur_pyr.size()) - 1);
      if (avail_levels >= min_req_pyr_level) {
        built_pyr_level = std::min(avail_levels, cur_pyr_max_level);
        pyr_wait_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pyr0).count();
        return;
      }
    }
    cur_pyr.clear();
#if defined(__ANDROID__)
    built_pyr_level = 0;
    __android_log_print(
        ANDROID_LOG_ERROR, FTAG,
        "GPU cam0 pyramid unavailable (has_provider=%d want=%dx%d minLvl=%d) — CPU pyramid fallback disabled!",
        await_cam0_pyr ? 1 : 0, pyrW, pyrH, min_req_pyr_level);
    pyr_wait_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_pyr0).count();
    return;
#else
    cv::Mat pyr_src = gray;
    int build_win = cur_pyr_win;
    if (useRect0 && !rect_cam0_.map_xy.empty()) {
      cv::remap(gray, pyr_src, rect_cam0_.map_xy, rect_cam0_.map_interp,
                cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
      build_win = std::max(cur_pyr_win, rect_cam0_.lk_win);
    }
    built_pyr_level = ParallelPyrBuilder::instance().buildFromCpuMat(
        pyr_src, cur_pyr_max_level, build_win, cur_pyr);
    if (built_pyr_level < 0) {
      built_pyr_level = cv::buildOpticalFlowPyramid(
          pyr_src, cur_pyr, cv::Size(build_win, build_win), cur_pyr_max_level, true);
    }
    pyr_wait_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_pyr0).count();
#endif
  };
  auto sharedPyrLevel = [&]() -> int {
    return std::max(0, std::min(prev_pyr_max_level_, built_pyr_level));
  };
  const int shared_pyr_win = (prev_pyr_win_ > 0) ? std::min(prev_pyr_win_, cur_pyr_win) : cur_pyr_win;

  // Step 1b: Async `vio-npu` forward optical-flow alignment (`T_det` -> `T_cur` on 1920x1440 `stereo0`).
  // When `RaCo` + `XFeatDesc` ran asynchronously on `T_det` while `vio-vis` tracked `T_det..T_cur`
  // continuously at 60 Hz, propagate `det_kp` from `saved_det_pyr_(T_det)` onto `cur_pyr(T_cur)`
  // with 480 Hz IMU-integrated relative SE(3) seeding + forward-backward sub-pixel PyrLK.
  bool async_det_ready = false;
  if (warped_det_out != nullptr) {
    warped_det_out->kp_xy.clear();
    warped_det_out->desc.clear();
    warped_det_out->cov.clear();
    warped_det_out->count = 0;
  }
  if (is_async_det) {
    const double det_gap = timestamp - det_timestamp;
    const bool have_anchor_pyr =
        saved_det_ts_ > 0.0 &&
        std::fabs(saved_det_ts_ - det_timestamp) <= 2e-4 &&
        saved_det_size_ == gray.size() &&
        !saved_det_pyr_.empty() &&
        det_gap > 0.0 && det_gap <= 0.16 &&
        !det_kp.empty();
    if (!have_anchor_pyr) {
      det_kp.clear();
      det_desc.clear();
      det_cov.clear();
      det_used.clear();
      if (saved_det_ts_ > 0.0 && saved_det_ts_ <= det_timestamp + 2e-4) {
        saved_det_pyr_.clear();
        saved_det_ts_ = -1.0;
      }
    } else {
      ensureCurPyr();
      const auto t_w0 = std::chrono::steady_clock::now();
      const int warp_lvl = std::max(0, std::min({3, saved_det_max_level_, built_pyr_level}));
      const int warp_win = (saved_det_win_ > 0)
          ? std::min({kLkWin, saved_det_win_, cur_pyr_win})
          : std::min(kLkWin, cur_pyr_win);
      const double eff_det_z = (std::isfinite(med_depth_m) && med_depth_m >= 0.10) ? med_depth_m : 0.45;
      const bool have_det_se3 =
          (dR_cur_from_det != nullptr && dt_cur_from_det != nullptr &&
           dR_cur_from_det->allFinite() && dt_cur_from_det->allFinite());

      std::vector<size_t> det_valid_b;
      std::vector<cv::Point2f> det_pyr_pts;
      std::vector<cv::Point2f> det_fwd_seed;
      std::vector<cv::Point2f> det_fwd;
      det_valid_b.reserve(det_kp.size());
      det_pyr_pts.reserve(det_kp.size());
      det_fwd_seed.reserve(det_kp.size());
      det_fwd.reserve(det_kp.size());

      for (size_t b = 0; b < det_kp.size(); ++b) {
        cv::Point2f p0_pyr;
        if (!toPyr(det_kp[b], p0_pyr)) continue;
        det_valid_b.push_back(b);
        det_pyr_pts.push_back(p0_pyr);
        cv::Point2f seed_pyr = p0_pyr;
        if (have_det_se3) {
          const Eigen::Vector2d un_b = cam_.undistort(det_kp[b].x, det_kp[b].y);
          const Eigen::Vector3d p_det(un_b.x() * eff_det_z, un_b.y() * eff_det_z, eff_det_z);
          const Eigen::Vector3d p_cur = (*dR_cur_from_det) * p_det + (*dt_cur_from_det);
          cv::Point2f pred_px, pred_pyr;
          if (p_cur.z() > 0.08 && cam_.project(p_cur, pred_px) && inBounds(pred_px, W, H) &&
              toPyr(pred_px, pred_pyr)) {
            seed_pyr = pred_pyr;
          }
        }
        det_fwd_seed.push_back(seed_pyr);
        det_fwd.push_back(seed_pyr);
      }

      std::vector<cv::Point2f> warped_kp;
      std::vector<std::vector<float>> warped_desc;
      std::vector<Eigen::Vector3f> warped_cov;
      if (!det_pyr_pts.empty() && !cur_pyr.empty()) {
        const auto crit_w = cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 14, 0.02);
        std::vector<uchar> wst1, wst2;
        std::vector<float> werr;
        parallelCalcOpticalFlowPyrLK(
            saved_det_pyr_, cur_pyr, det_pyr_pts, det_fwd, wst1, werr,
            cv::Size(warp_win, warp_win), warp_lvl, crit_w, cv::OPTFLOW_USE_INITIAL_FLOW);

        std::vector<size_t> wb_map;
        std::vector<cv::Point2f> wb_fwd;
        std::vector<cv::Point2f> wb_prev;
        std::vector<cv::Point2f> wb_canon;
        wb_map.reserve(det_pyr_pts.size());
        wb_fwd.reserve(det_pyr_pts.size());
        wb_prev.reserve(det_pyr_pts.size());
        wb_canon.reserve(det_pyr_pts.size());
        for (size_t s = 0; s < det_pyr_pts.size(); ++s) {
          if (!wst1[s]) continue;
          cv::Point2f fwdCanon;
          if (!fromPyr(det_fwd[s], fwdCanon)) continue;
          if (!inBounds(fwdCanon, W, H) || laserBandHit(fwdCanon.x, fwdCanon.y)) continue;
          wb_map.push_back(s);
          wb_fwd.push_back(det_fwd[s]);
          wb_canon.push_back(fwdCanon);
          wb_prev.push_back(det_fwd[s] - (det_fwd_seed[s] - det_pyr_pts[s]));
        }
        if (!wb_fwd.empty()) {
          parallelCalcOpticalFlowPyrLK(
              cur_pyr, saved_det_pyr_, wb_fwd, wb_prev, wst2, werr,
              cv::Size(warp_win, warp_win), warp_lvl, crit_w, cv::OPTFLOW_USE_INITIAL_FLOW);
          warped_kp.reserve(wb_map.size());
          warped_desc.reserve(wb_map.size());
          warped_cov.reserve(wb_map.size());
          const float max_warp_fb = hiResPyr ? 0.45f : 0.50f;
          for (size_t j = 0; j < wb_map.size(); ++j) {
            if (!wst2[j]) continue;
            const size_t s = wb_map[j];
            const size_t b = det_valid_b[s];
            cv::Point2f bwdCanon;
            if (!fromPyr(wb_prev[j], bwdCanon)) continue;
            if (cv::norm(bwdCanon - det_kp[b]) > max_warp_fb) continue;
            warped_kp.push_back(wb_canon[j]);
            warped_desc.push_back(std::move(det_desc[b]));
            warped_cov.push_back(det_cov[b]);
          }
        }
      }
      // Immediately release the anchor slab back to PyramidSlabPool (`refcount -> 1`).
      saved_det_pyr_.clear();
      saved_det_ts_ = -1.0;
      lk_ms += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_w0).count();

      if (warped_kp.size() >= 12u) {
        det_kp = std::move(warped_kp);
        det_desc = std::move(warped_desc);
        det_cov = std::move(warped_cov);
        det_used.assign(det_kp.size(), 0);
        async_det_ready = true;
        if (warped_det_out != nullptr) {
          const size_t wn = det_kp.size();
          warped_det_out->count = static_cast<int>(wn);
          warped_det_out->kp_xy.resize(wn * 2u);
          warped_det_out->desc.resize(wn * static_cast<size_t>(DESC_DIM));
          if (kp_cov != nullptr) warped_det_out->cov.resize(wn * 3u);
          for (size_t i = 0; i < wn; ++i) {
            warped_det_out->kp_xy[2u * i] = det_kp[i].x;
            warped_det_out->kp_xy[2u * i + 1u] = det_kp[i].y;
            std::memcpy(warped_det_out->desc.data() + i * static_cast<size_t>(DESC_DIM),
                        det_desc[i].data(), static_cast<size_t>(DESC_DIM) * sizeof(float));
            if (kp_cov != nullptr) {
              warped_det_out->cov[3u * i + 0u] = det_cov[i].x();
              warped_det_out->cov[3u * i + 1u] = det_cov[i].y();
              warped_det_out->cov[3u * i + 2u] = det_cov[i].z();
            }
          }
        }
      } else {
        det_kp.clear();
        det_desc.clear();
        det_cov.clear();
        det_used.clear();
      }
    }
  }

  // Step 2: Frame-to-frame matching against previous frame.
  // Live 60 Hz mode (`kp_cov == nullptr`) runs NPU XFeat + LighterGlue on every frame (zero
  // interleaved KLT frames) AND polishes every matched track + newly spawned point to ~0.05 px
  // on the already-built Vulkan GPU 1920x1440 `stereo0` pyramid (`fast_npu_hi_refine`).
  const bool fast_npu_hi_refine = use_lg && !is_async_det && det_kp.size() >= 2 && kp_cov == nullptr && !klt_bridge_on;
  if (prev_size_ == gray.size() &&
      (!prev_pyr_.empty() || (use_lg && !is_async_det && det_kp.size() >= 2)) &&
      !prev_kp_.empty()) {
    std::vector<char> prev_matched(prev_kp_.size(), 0);
    std::vector<char> prev_gated(prev_kp_.size(), 0);

    const bool have_rel_se3 =
        (dR_cam0_from_prev != nullptr && dt_cam0_from_prev != nullptr &&
         dR_cam0_from_prev->allFinite() && dt_cam0_from_prev->allFinite());
    const double rel_trans_m = have_rel_se3 ? dt_cam0_from_prev->norm() : 0.0;
    const double omega_norm = (omega_cam0 != nullptr && omega_cam0->allFinite()) ? omega_cam0->norm() : 0.0;
    const bool calm_stationary_gate = have_rel_se3 && rel_trans_m < 0.0020 && omega_norm < 0.25;

    // Rolling-shutter-safe rigid static-scene guard on LighterGlue matches:
    //  1) 480 Hz IMU-propagated 3D world landmark reprojection gate (20 px vs legacy 90 px) blocks
    //     repetitive ChArUco jumps & gross reflection jumps without killing 80 deg/s rolling-shutter UW tracks.
    //  2) Calm/stationary 480 Hz IMU pure-rotation gate (`|dt| < 2 mm` & `|omega| < 14 deg/s`, where
    //     rolling-shutter skew across 480 rows is < 0.35 px) rejects moving objects/shimmer > 5.5 px
    //     even on brand-new age 1..3 tracks before 3D depth exists.
    auto passesRigidMatchGate = [&](int a, const cv::Point2f &cur_pt) -> bool {
      auto it_pred = predicted_pts_cam.find(prev_ids_[a]);
      if (it_pred != predicted_pts_cam.end()) {
        cv::Point2f pred_px;
        if (cam_.project(it_pred->second, pred_px)) {
          if (cv::norm(cur_pt - pred_px) > 20.0f) {
            return false;
          }
        }
      }
      if (calm_stationary_gate && a >= 0 && static_cast<size_t>(a) < prev_un_.size()) {
        const Eigen::Vector3d ray_prev(prev_un_[a].x(), prev_un_[a].y(), 1.0);
        const Eigen::Vector3d p_rot = ((*dR_cam0_from_prev) * ray_prev) * 0.45 + (*dt_cam0_from_prev);
        cv::Point2f uv_pred;
        if (p_rot.allFinite() && cam_.project(p_rot, uv_pred)) {
          if (cv::norm(cur_pt - uv_pred) > 5.5f) {
            return false;
          }
        }
      }
      return true;
    };

    if (!is_async_det && use_lg && det_kp.size() >= 2 && prev_desc_.size() == prev_kp_.size()) {
      const int n_prev = std::min((int)prev_kp_.size(), lg_cap);
      const int n_cur = std::min((int)det_kp.size(), lg_cap);

      thread_local std::vector<float> pk, pd, ck, cd;
      thread_local std::vector<int> pairs;
      pk.resize((size_t)n_prev * 2);
      pd.resize((size_t)n_prev * DESC_DIM);
      ck.resize((size_t)n_cur * 2);
      cd.resize((size_t)n_cur * DESC_DIM);
      for (int i = 0; i < n_prev; ++i) {
        pk[2 * i] = prev_kp_[i].x;
        pk[2 * i + 1] = prev_kp_[i].y;
        std::memcpy(pd.data() + (size_t)i * DESC_DIM, prev_desc_[i].data(), DESC_DIM * sizeof(float));
      }
      for (int i = 0; i < n_cur; ++i) {
        ck[2 * i] = det_kp[i].x;
        ck[2 * i + 1] = det_kp[i].y;
        std::memcpy(cd.data() + (size_t)i * DESC_DIM, det_desc[i].data(), DESC_DIM * sizeof(float));
      }

      pairs.assign((size_t)n_prev * 2, -1);
      const auto t_lg0 = std::chrono::steady_clock::now();
      const int np = sp_lightglue_match(pk.data(), pd.data(), n_prev, ck.data(), cd.data(), n_cur, pairs.data(), n_prev);
      // Release the vio-vis HTP priority hint immediately after LighterGlue finishes so background
      // vio-loop / SplatLock can use Hexagon HTP during PoseLib without waiting for feed return.
      sp_npu_vio_vis_set_busy(0);
      lg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lg0).count();
      lg_matches = np;
      lg_avg_conf = sp_lightglue_last_avg_score();

      std::vector<int> cand_a, cand_b;
      std::vector<cv::Point2f> lk_seed;
      std::vector<size_t> lk_sub_k;
      std::vector<cv::Point2f> lk_prev, lk_fwd;
      cand_a.reserve(np);
      cand_b.reserve(np);
      lk_seed.reserve(np);
      lk_sub_k.reserve(np);
      lk_prev.reserve(np);
      lk_fwd.reserve(np);

      for (int m = 0; m < np; ++m) {
        const int a = pairs[2 * m];
        const int b = pairs[2 * m + 1];
        if (a < 0 || a >= n_prev || b < 0 || b >= n_cur) continue;
        if (prev_matched[a] || det_used[b]) continue;

        if (!passesRigidMatchGate(a, det_kp[b])) {
          lg_gated++;
          prev_gated[a] = 1;
          continue;
        }

        prev_matched[a] = 1;
        det_used[b] = 1;
        const size_t k_idx = cand_a.size();
        cand_a.push_back(a);
        cand_b.push_back(b);
        lk_seed.push_back(det_kp[b]);
        cv::Point2f p0_pyr, p1_pyr;
        if (toPyr(prev_kp_[a], p0_pyr) && toPyr(det_kp[b], p1_pyr)) {
          lk_sub_k.push_back(k_idx);
          lk_prev.push_back(p0_pyr);
          lk_fwd.push_back(p1_pyr);
        }
      }

      if (!cand_a.empty()) {
        // Sub-pixel 1920x1440 refinement of NPU LighterGlue matches on the zero-copy Vulkan
        // `stereo0` pyramid (`fast_npu_hi_refine` uses 1-level 8-iter PyrLK + 11x11 cornerSubPix).
        ensureCurPyr();
        const auto t_lk0 = std::chrono::steady_clock::now();
        std::vector<char> lk_accepted(cand_a.size(), 0);
        std::vector<cv::Point2f> lk_refined_canon(cand_a.size());
        if (!lk_sub_k.empty() && !prev_pyr_.empty() && !cur_pyr.empty()) {
          const int want_lvl = fast_npu_hi_refine ? 1 : (hiResPyr ? 2 : 1);
          const int ref_level = std::min(want_lvl, sharedPyrLevel());
          const int ref_win = std::min(fast_npu_hi_refine ? (hiResPyr ? 17 : 15) : kLkWin, shared_pyr_win);
          const float maxFbCanonPx = hiResPyr ? 0.35f : 0.40f;
          const float maxSeedDevPx = fast_npu_hi_refine ? 1.75f : 2.0f;
          auto crit = cv::TermCriteria(
              cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
              fast_npu_hi_refine ? 8 : 12,
              fast_npu_hi_refine ? 0.025 : 0.02);
          std::vector<uchar> st1, st2;
          std::vector<float> err;
          parallelCalcOpticalFlowPyrLK(prev_pyr_, cur_pyr, lk_prev, lk_fwd, st1, err, cv::Size(ref_win, ref_win), ref_level, crit, cv::OPTFLOW_USE_INITIAL_FLOW);

          // Bit-exact forward pre-filter BEFORE backward PyrLK: skip backward LK for any point
          // already rejected by forward status, bounds, laser band, or seed deviation.
          std::vector<size_t> bwd_sub_idx;
          std::vector<cv::Point2f> bwd_fwd;
          std::vector<cv::Point2f> bwd_prev;
          std::vector<cv::Point2f> fwd_canon_keep;
          bwd_sub_idx.reserve(lk_sub_k.size());
          bwd_fwd.reserve(lk_sub_k.size());
          bwd_prev.reserve(lk_sub_k.size());
          fwd_canon_keep.reserve(lk_sub_k.size());
          for (size_t s = 0; s < lk_sub_k.size(); ++s) {
            if (!st1[s]) continue;
            const size_t k = lk_sub_k[s];
            cv::Point2f fwdCanon;
            if (!fromPyr(lk_fwd[s], fwdCanon)) continue;
            if (inBounds(fwdCanon, W, H) && !laserBandHit(fwdCanon.x, fwdCanon.y) &&
                cv::norm(fwdCanon - lk_seed[k]) <= maxSeedDevPx) {
              bwd_sub_idx.push_back(s);
              bwd_fwd.push_back(lk_fwd[s]);
              bwd_prev.push_back(lk_prev[s]);
              fwd_canon_keep.push_back(fwdCanon);
            }
          }
          if (!bwd_fwd.empty()) {
            parallelCalcOpticalFlowPyrLK(cur_pyr, prev_pyr_, bwd_fwd, bwd_prev, st2, err, cv::Size(ref_win, ref_win), ref_level, crit, cv::OPTFLOW_USE_INITIAL_FLOW);
            for (size_t j = 0; j < bwd_sub_idx.size(); ++j) {
              if (!st2[j]) continue;
              const size_t s = bwd_sub_idx[j];
              const size_t k = lk_sub_k[s];
              cv::Point2f bwdCanon;
              if (fromPyr(bwd_prev[j], bwdCanon) &&
                  cv::norm(bwdCanon - prev_kp_[cand_a[k]]) <= maxFbCanonPx) {
                lk_accepted[k] = 1;
                lk_refined_canon[k] = fwd_canon_keep[j];
              }
            }
          }
        }

        // Evaluate 1920x1440 cornerSubPix fallback for any match that bypassed PyrLK.
        std::vector<cv::Point2f> fallback_seeds;
        std::vector<size_t> fallback_k;
        for (size_t k = 0; k < cand_a.size(); ++k) {
          if (!lk_accepted[k]) {
            fallback_seeds.push_back(lk_seed[k]);
            fallback_k.push_back(k);
          }
        }
        if (!fallback_seeds.empty()) {
          if (fast_npu_hi_refine) {
            refineCornerSubPixSafe(gray, fallback_seeds, W, H, 0.85f, 8, 0.025);
          } else if (kp_cov == nullptr) {
            refineCornerSubPixSafe(gray, fallback_seeds, W, H, 1.0f, 15, 0.01);
          } else {
            refineCornerSubPixSafe(gray, fallback_seeds, W, H, 0.65f, 8, 0.02);
          }
          for (size_t j = 0; j < fallback_k.size(); ++j) lk_seed[fallback_k[j]] = fallback_seeds[j];
        }
        lk_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lk0).count();

        for (size_t k = 0; k < cand_a.size(); ++k) {
          const int a = cand_a[k];
          const int b = cand_b[k];
          cv::Point2f pt = lk_seed[k];
          if (lk_accepted[k]) {
            pt = lk_refined_canon[k];
            lg_refined++;
          }
          tracked_kp.push_back(pt);
          tracked_un.push_back(cam_.undistort(pt.x, pt.y));
          tracked_prev_kp.push_back(prev_kp_[a]);
          tracked_prev_un.push_back(prev_un_[a]);
          tracked_ids.push_back(prev_ids_[a]);
          tracked_age.push_back(prev_age_[a] + 1);
          tracked_desc.push_back(det_desc[b]);
          tracked_cov.push_back(det_cov[b]);
        }
      }

      // Optional track-continuity PyrLK bridge (OFF by default; togglable in Settings -> Development).
      if (klt_bridge_on) {
        std::vector<int> um_idx;
        um_idx.reserve(prev_kp_.size());
        for (size_t i = 0; i < prev_kp_.size(); ++i) {
          if (!prev_matched[i] && !prev_gated[i]) {
            um_idx.push_back((int)i);
          }
        }
        // Prefer carrying longer-lived tracks first so GlobalSFM and Ceres (>=4 obs) stay well-constrained.
        std::stable_sort(um_idx.begin(), um_idx.end(), [&](int a, int b) {
          return prev_age_[a] > prev_age_[b];
        });
        const int bridge_cap = std::max(0, max_tracks - 15 - (int)tracked_kp.size());
        if (!um_idx.empty() && bridge_cap > 0) {
          ensureCurPyr();
          std::vector<int> um_valid_idx;
          std::vector<cv::Point2f> um_prev;
          um_valid_idx.reserve(um_idx.size());
          um_prev.reserve(um_idx.size());
          for (int idx : um_idx) {
            cv::Point2f p0_pyr;
            if (toPyr(prev_kp_[idx], p0_pyr)) {
              um_valid_idx.push_back(idx);
              um_prev.push_back(p0_pyr);
            }
          }
          if (!um_valid_idx.empty() && !prev_pyr_.empty() && !cur_pyr.empty()) {
          auto crit = cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 20, 0.02);
          std::vector<cv::Point2f> um_fwd, um_bwd;
          std::vector<uchar> st1, st2;
          std::vector<float> err;
          const int bridge_level = std::min(3, sharedPyrLevel());
          const int bridge_win = std::min(kLkWin, shared_pyr_win);
          parallelCalcOpticalFlowPyrLK(prev_pyr_, cur_pyr, um_prev, um_fwd, st1, err, cv::Size(bridge_win, bridge_win), bridge_level, crit);
          parallelCalcOpticalFlowPyrLK(cur_pyr, prev_pyr_, um_fwd, um_bwd, st2, err, cv::Size(bridge_win, bridge_win), bridge_level, crit);
          std::vector<int> bridge_a;
          std::vector<cv::Point2f> bridge_pts;
          bridge_a.reserve(std::min<size_t>(um_valid_idx.size(), static_cast<size_t>(bridge_cap)));
          bridge_pts.reserve(std::min<size_t>(um_valid_idx.size(), static_cast<size_t>(bridge_cap)));
          for (size_t k = 0; k < um_valid_idx.size() && (int)bridge_pts.size() < bridge_cap; ++k) {
            if (!st1[k] || !st2[k]) continue;
            cv::Point2f fwdCanon, bwdCanon;
            if (!fromPyr(um_fwd[k], fwdCanon) || !fromPyr(um_bwd[k], bwdCanon)) continue;
            if (!inBounds(fwdCanon, W, H) || laserBandHit(fwdCanon.x, fwdCanon.y)) continue;
            const int a = um_valid_idx[k];
            if (cv::norm(bwdCanon - prev_kp_[a]) > 0.5f) continue;
            bridge_a.push_back(a);
            bridge_pts.push_back(fwdCanon);
          }
          if (!bridge_pts.empty()) {
            refineCornerSubPixSafe(gray, bridge_pts, W, H, (kp_cov != nullptr) ? 0.50f : 0.75f, 8, 0.02);
          }
          for (size_t j = 0; j < bridge_pts.size(); ++j) {
            const int a = bridge_a[j];
            const cv::Point2f &fwdCanon = bridge_pts[j];
            // Refresh descriptor from an unused nearby SuperPoint detection if within 4 px.
            int near_det = -1;
            float best_d2 = 16.0f;
            for (size_t b = 0; b < det_kp.size(); ++b) {
              if (det_used[b]) continue;
              const float dx = fwdCanon.x - det_kp[b].x;
              const float dy = fwdCanon.y - det_kp[b].y;
              const float d2 = dx * dx + dy * dy;
              if (d2 < best_d2) {
                best_d2 = d2;
                near_det = (int)b;
              }
            }
            if (near_det >= 0) det_used[near_det] = 1;
            tracked_kp.push_back(fwdCanon);
            tracked_un.push_back(cam_.undistort(fwdCanon.x, fwdCanon.y));
            tracked_prev_kp.push_back(prev_kp_[a]);
            tracked_prev_un.push_back(prev_un_[a]);
            tracked_ids.push_back(prev_ids_[a]);
            tracked_age.push_back(prev_age_[a] + 1);
            tracked_desc.push_back(near_det >= 0 ? det_desc[near_det] : prev_desc_[a]);
            const Eigen::Vector3f carriedCov = (a < (int)prev_cov_.size())
                ? Eigen::Vector3f(prev_cov_[a] * 1.15f)
                : Eigen::Vector3f(0.0f, 0.0f, 0.0f);
            tracked_cov.push_back(near_det >= 0 ? det_cov[near_det] : carriedCov);
            klt_carried++;
          }
          }
        }
      }
    } else {
      // Multi-level KLT tracking on 60 Hz interleaved frames (`n_det == 0`) or when LightGlue NPU
      // is disabled, seeded with exact 480 Hz IMU-pose-projected 3D world landmarks (`ts + td`)
      // + exact 480 Hz IMU relative SE(3) fallback for newly born 1-frame tracks (~1.5 ms PyrLK).
      sp_npu_vio_vis_set_busy(0);
      ensureCurPyr();
      const auto t_lk0 = std::chrono::steady_clock::now();
      const int fb_win = std::min(kLkWin, shared_pyr_win);
      const double seed_dt = (prev_ts_ > 0.0 && timestamp > prev_ts_) ? (timestamp - prev_ts_) : 0.0;
      const double eff_med_z = (std::isfinite(med_depth_m) && med_depth_m >= 0.10) ? med_depth_m : 0.45;
      const bool have_se3_seed =
          (dR_cam0_from_prev != nullptr && dt_cam0_from_prev != nullptr &&
           dR_cam0_from_prev->allFinite() && dt_cam0_from_prev->allFinite() &&
           seed_dt >= 0.002 && seed_dt <= 0.15);
      const bool have_gyro_seed =
          (omega_cam0 != nullptr && omega_cam0->allFinite() && seed_dt >= 0.002 && seed_dt <= 0.10);
      const bool have_vel_seed =
          (have_gyro_seed && vel_cam0 != nullptr && vel_cam0->allFinite() &&
           std::isfinite(med_depth_m) && med_depth_m >= 0.10);
      const double inv_med_z = have_vel_seed ? (1.0 / med_depth_m) : 0.0;
      std::vector<size_t> valid_prev_idx;
      std::vector<cv::Point2f> prev_pyr_pts;
      std::vector<cv::Point2f> fwd_seed;
      std::vector<cv::Point2f> fwd;
      valid_prev_idx.reserve(prev_kp_.size());
      prev_pyr_pts.reserve(prev_kp_.size());
      fwd_seed.reserve(prev_kp_.size());
      fwd.reserve(prev_kp_.size());
      size_t seeded_cnt = 0;
      for (size_t i = 0; i < prev_kp_.size(); ++i) {
        cv::Point2f p0_pyr;
        if (!toPyr(prev_kp_[i], p0_pyr)) continue;
        valid_prev_idx.push_back(i);
        prev_pyr_pts.push_back(p0_pyr);
        cv::Point2f seed_pyr = p0_pyr;
        bool seeded = false;
        if (i < prev_ids_.size()) {
          auto it_pred = predicted_pts_cam.find(prev_ids_[i]);
          if (it_pred != predicted_pts_cam.end()) {
            cv::Point2f pred_px, pred_pyr;
            if (cam_.project(it_pred->second, pred_px) && inBounds(pred_px, W, H) &&
                toPyr(pred_px, pred_pyr)) {
              seed_pyr = pred_pyr;
              seeded = true;
            }
          }
        }
        if (!seeded && have_se3_seed && i < prev_un_.size()) {
          const Eigen::Vector3d p_prev(
              prev_un_[i].x() * eff_med_z, prev_un_[i].y() * eff_med_z, eff_med_z);
          const Eigen::Vector3d p_cur = (*dR_cam0_from_prev) * p_prev + (*dt_cam0_from_prev);
          cv::Point2f pred_px, pred_pyr;
          if (p_cur.z() > 0.08 && cam_.project(p_cur, pred_px) && inBounds(pred_px, W, H) &&
              toPyr(pred_px, pred_pyr)) {
            seed_pyr = pred_pyr;
            seeded = true;
          }
        }
        if (!seeded && have_gyro_seed && i < prev_un_.size()) {
          const Eigen::Vector3d w_dt = (*omega_cam0) * seed_dt;
          const Eigen::Vector3d ray(prev_un_[i].x(), prev_un_[i].y(), 1.0);
          Eigen::Vector3d p_rot = ray - w_dt.cross(ray);
          if (have_vel_seed) {
            p_rot -= (*vel_cam0) * (seed_dt * inv_med_z);
          }
          cv::Point2f pred_px, pred_pyr;
          if (p_rot.z() > 0.15 && cam_.project(p_rot, pred_px) && inBounds(pred_px, W, H) &&
              toPyr(pred_px, pred_pyr)) {
            seed_pyr = pred_pyr;
            seeded = true;
          }
        }
        if (seeded) ++seeded_cnt;
        fwd_seed.push_back(seed_pyr);
        fwd.push_back(seed_pyr);
      }
      // When exact 480 Hz IMU + 3D world seeds cover >= 50% of tracks, residual motion is < 2..8 px
      // at 1920x1440, so maxLevel = 2 (+/-42 px basin around the seed, identical to NPU ref_level)
      // avoids level-3 (240x180) 168x168-px background blur perturbation and converges in ~1.4 ms!
      const bool well_seeded = !prev_pyr_pts.empty() && (seeded_cnt * 2u >= prev_pyr_pts.size());
      const int fb_level = std::min(well_seeded ? (hiResPyr ? 2 : 1) : 3, sharedPyrLevel());
      const auto crit = cv::TermCriteria(
          cv::TermCriteria::COUNT | cv::TermCriteria::EPS, well_seeded ? 12 : 16, 0.02);
      std::vector<uchar> st1, st2;
      std::vector<float> err;
      if (!prev_pyr_pts.empty() && !prev_pyr_.empty() && !cur_pyr.empty()) {
        parallelCalcOpticalFlowPyrLK(
            prev_pyr_, cur_pyr, prev_pyr_pts, fwd, st1, err,
            cv::Size(fb_win, fb_win), fb_level, crit, cv::OPTFLOW_USE_INITIAL_FLOW);
      } else {
        st1.assign(prev_pyr_pts.size(), 0);
      }
      std::vector<size_t> bwd_map;
      std::vector<cv::Point2f> bwd_fwd;
      std::vector<cv::Point2f> bwd_prev;
      std::vector<cv::Point2f> bwd_fwd_canon;
      bwd_map.reserve(prev_pyr_pts.size());
      bwd_fwd.reserve(prev_pyr_pts.size());
      bwd_prev.reserve(prev_pyr_pts.size());
      bwd_fwd_canon.reserve(prev_pyr_pts.size());
      for (size_t k = 0; k < prev_pyr_pts.size(); ++k) {
        if (!st1[k]) continue;
        cv::Point2f fwdCanon;
        if (!fromPyr(fwd[k], fwdCanon)) continue;
        if (!inBounds(fwdCanon, W, H) || laserBandHit(fwdCanon.x, fwdCanon.y)) continue;
        bwd_map.push_back(k);
        bwd_fwd.push_back(fwd[k]);
        bwd_fwd_canon.push_back(fwdCanon);
        // Subtract ONLY the predicted motion delta (not snapping to prev_pyr_pts[k]) so true
        // large-flow matches stay within ~1-5 px of prev_pyr_pts[k] while bogus forward jumps
        // start far from prev_pyr_pts[k] and fail forward-backward verification cleanly.
        bwd_prev.push_back(fwd[k] - (fwd_seed[k] - prev_pyr_pts[k]));
      }
      std::vector<size_t> klt_idx;
      std::vector<cv::Point2f> klt_pts;
      if (!bwd_fwd.empty()) {
        parallelCalcOpticalFlowPyrLK(
            cur_pyr, prev_pyr_, bwd_fwd, bwd_prev, st2, err,
            cv::Size(fb_win, fb_win), fb_level, crit, cv::OPTFLOW_USE_INITIAL_FLOW);
        klt_idx.reserve(bwd_map.size());
        klt_pts.reserve(bwd_map.size());
        for (size_t j = 0; j < bwd_map.size(); ++j) {
          if (!st2[j]) continue;
          const size_t k = bwd_map[j];
          const size_t orig_i = valid_prev_idx[k];
          cv::Point2f bwdCanon;
          if (!fromPyr(bwd_prev[j], bwdCanon)) continue;
          if (cv::norm(bwdCanon - prev_kp_[orig_i]) > 0.5f) continue;
          klt_idx.push_back(orig_i);
          klt_pts.push_back(bwd_fwd_canon[j]);
        }
      }
      // Every survivor in `klt_pts` already converged under 21x21 sub-pixel forward+backward PyrLK
      // (eps = 0.02, FB <= 0.50 px) — matching NPU frames' `lk_accepted` path without redundant
      // single-threaded 15x15 cornerSubPix across all ~135 points at 1920x1440 (~15 ms saved).
      lk_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lk0).count();
      for (size_t j = 0; j < klt_pts.size(); ++j) {
        const size_t i = klt_idx[j];
        const cv::Point2f &fwdCanon = klt_pts[j];
        prev_matched[i] = 1;
        int refresh_det = -1;
        if (async_det_ready && !det_kp.empty()) {
          float best_d2 = 12.25f;  // 3.5 px in canonical 640x480
          const bool have_prev_d = (i < prev_desc_.size() && prev_desc_[i].size() == static_cast<size_t>(DESC_DIM));
          for (size_t b = 0; b < det_kp.size(); ++b) {
            if (det_used[b]) continue;
            const float dx = fwdCanon.x - det_kp[b].x;
            const float dy = fwdCanon.y - det_kp[b].y;
            const float d2 = dx * dx + dy * dy;
            if (d2 >= best_d2) continue;
            if (have_prev_d) {
              float dot = 0.0f;
              const float *pa = prev_desc_[i].data();
              const float *pb = det_desc[b].data();
              for (int d = 0; d < DESC_DIM; ++d) dot += pa[d] * pb[d];
              if (dot < 0.65f) continue;
            }
            best_d2 = d2;
            refresh_det = static_cast<int>(b);
          }
          if (refresh_det >= 0) det_used[refresh_det] = 1;
        }
        tracked_kp.push_back(fwdCanon);
        tracked_un.push_back(cam_.undistort(fwdCanon.x, fwdCanon.y));
        tracked_prev_kp.push_back(prev_kp_[i]);
        tracked_prev_un.push_back(prev_un_[i]);
        tracked_ids.push_back(prev_ids_[i]);
        tracked_age.push_back(prev_age_[i] + 1);
        tracked_desc.push_back(refresh_det >= 0 ? det_desc[refresh_det] : prev_desc_[i]);
        if (refresh_det >= 0) {
          tracked_cov.push_back(det_cov[refresh_det]);
        } else {
          tracked_cov.push_back(i < prev_cov_.size()
              ? Eigen::Vector3f(prev_cov_[i] * 1.15f)
              : Eigen::Vector3f(0.0f, 0.0f, 0.0f));
        }
        klt_carried++;
      }

      // Self-healing LighterGlue re-anchoring on async-warped NPU frames whenever fast motion blur
      // or brief occlusion drops KLT survival below 75% (or < 65 tracks): zero HTP cost during
      // smooth 60 Hz tracking, instant NPU re-anchoring on sudden whip-pans!
      if (async_det_ready && use_lg && prev_desc_.size() == prev_kp_.size() &&
          (klt_pts.size() * 4u < prev_kp_.size() * 3u || klt_pts.size() < 65u)) {
        std::vector<int> um_prev_map;
        std::vector<int> um_det_map;
        um_prev_map.reserve(prev_kp_.size());
        um_det_map.reserve(det_kp.size());
        for (size_t i = 0; i < prev_kp_.size() && static_cast<int>(um_prev_map.size()) < lg_cap; ++i) {
          if (!prev_matched[i]) um_prev_map.push_back(static_cast<int>(i));
        }
        for (size_t b = 0; b < det_kp.size() && static_cast<int>(um_det_map.size()) < lg_cap; ++b) {
          if (!det_used[b]) um_det_map.push_back(static_cast<int>(b));
        }
        const int n_prev_um = static_cast<int>(um_prev_map.size());
        const int n_cur_um = static_cast<int>(um_det_map.size());
        if (n_prev_um >= 4 && n_cur_um >= 4) {
          std::vector<float> pk(static_cast<size_t>(n_prev_um) * 2u);
          std::vector<float> pd(static_cast<size_t>(n_prev_um) * DESC_DIM);
          std::vector<float> ck(static_cast<size_t>(n_cur_um) * 2u);
          std::vector<float> cd(static_cast<size_t>(n_cur_um) * DESC_DIM);
          for (int i = 0; i < n_prev_um; ++i) {
            const int a = um_prev_map[i];
            pk[2 * i] = prev_kp_[a].x;
            pk[2 * i + 1] = prev_kp_[a].y;
            std::memcpy(pd.data() + static_cast<size_t>(i) * DESC_DIM,
                        prev_desc_[a].data(), DESC_DIM * sizeof(float));
          }
          for (int j = 0; j < n_cur_um; ++j) {
            const int b = um_det_map[j];
            ck[2 * j] = det_kp[b].x;
            ck[2 * j + 1] = det_kp[b].y;
            std::memcpy(cd.data() + static_cast<size_t>(j) * DESC_DIM,
                        det_desc[b].data(), DESC_DIM * sizeof(float));
          }
          std::vector<int> pairs(static_cast<size_t>(n_prev_um) * 2u, -1);
          const auto t_lg0 = std::chrono::steady_clock::now();
          const int np = sp_lightglue_match(
              pk.data(), pd.data(), n_prev_um, ck.data(), cd.data(), n_cur_um, pairs.data(), n_prev_um);
          lg_ms = std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t_lg0).count();
          lg_matches = np;
          lg_avg_conf = sp_lightglue_last_avg_score();
          for (int m = 0; m < np; ++m) {
            const int ia = pairs[2 * m];
            const int ib = pairs[2 * m + 1];
            if (ia < 0 || ia >= n_prev_um || ib < 0 || ib >= n_cur_um) continue;
            const int a = um_prev_map[ia];
            const int b = um_det_map[ib];
            if (prev_matched[a] || det_used[b]) continue;
            if (!passesRigidMatchGate(a, det_kp[b])) {
              lg_gated++;
              continue;
            }
            prev_matched[a] = 1;
            det_used[b] = 1;
            const cv::Point2f &pt = det_kp[b];  // Already 1920x1440 PyrLK-refined during Step 1b warp
            tracked_kp.push_back(pt);
            tracked_un.push_back(cam_.undistort(pt.x, pt.y));
            tracked_prev_kp.push_back(prev_kp_[a]);
            tracked_prev_un.push_back(prev_un_[a]);
            tracked_ids.push_back(prev_ids_[a]);
            tracked_age.push_back(prev_age_[a] + 1);
            tracked_desc.push_back(det_desc[b]);
            tracked_cov.push_back(det_cov[b]);
          }
        }
      }
    }

    // Step 3: PoseLib v2.0.5 geometric verification:
    //  - Moving frames (avg_disp >= 1.5 px): 5-pt calibrated Essential LO-RANSAC + Cauchy nonlinear
    //    refinement + exact Sampson-error inlier mask.
    //  - Stationary / pure-rotation / planar-degenerate frames (avg_disp < 1.5 px or Essential
    //    degeneracy guard): 4-pt Homography LO-RANSAC + Cauchy bundle refinement catches gross
    //    LighterGlue outliers without killing valid tracks when translation baseline is near zero.
    if (tracked_kp.size() >= 8) {
      const auto t_pl0 = std::chrono::steady_clock::now();
      float disp_sum = 0.0f;
      for (size_t i = 0; i < tracked_kp.size(); ++i) {
        disp_sum += (float)cv::norm(tracked_kp[i] - tracked_prev_kp[i]);
      }
      const float avg_disp = disp_sum / (float)tracked_kp.size();
      const double max_f = std::max(cam_.fx, cam_.fy);
      if (max_f > 1.0) {
        std::vector<poselib::Point2D> pts0, pts1;
        pts0.reserve(tracked_kp.size());
        pts1.reserve(tracked_kp.size());
        for (size_t i = 0; i < tracked_kp.size(); ++i) {
          pts0.emplace_back(tracked_prev_un[i].x(), tracked_prev_un[i].y());
          pts1.emplace_back(tracked_un[i].x(), tracked_un[i].y());
        }
        const double ransac_px = std::max(1.0, (double)g_ransac_px.load(std::memory_order_relaxed));
        const double norm_thresh = ransac_px / max_f;
        const float hist_rate = historicalInlierRate();

        poselib::RansacOptions ransacOpt;
        ransacOpt.max_iterations = 150;
        ransacOpt.min_iterations = 10;
        ransacOpt.success_prob = 0.99;
        ransacOpt.max_epipolar_error = norm_thresh;
        ransacOpt.max_reproj_error = norm_thresh;
        ransacOpt.seed = 42;

        poselib::BundleOptions bundleOpt;
        bundleOpt.max_iterations = 12;
        bundleOpt.loss_type = poselib::BundleOptions::CAUCHY;
        bundleOpt.loss_scale = norm_thresh;

        std::vector<char> chosen_mask;
        size_t chosen_inliers = 0;
        bool verified = false;
        std::vector<char> valid_maskE;
        size_t valid_inlE = 0;

        if (avg_disp >= 1.5f) {
          poselib::CameraPose relPose;
          std::vector<char> maskE;
          const poselib::RansacStats statsE = poselib::ransac_relpose(pts0, pts1, ransacOpt, &relPose, &maskE);
          size_t inlE = (maskE.size() == tracked_kp.size()) ? statsE.num_inliers : 0;
          if (inlE >= 8) {
            std::vector<poselib::Point2D> inl0, inl1;
            inl0.reserve(inlE);
            inl1.reserve(inlE);
            for (size_t i = 0; i < tracked_kp.size(); ++i) {
              if (maskE[i]) {
                inl0.push_back(pts0[i]);
                inl1.push_back(pts1[i]);
              }
            }
            poselib::refine_relpose(inl0, inl1, &relPose, bundleOpt);
            const Eigen::Matrix3d R = relPose.R();
            const Eigen::Vector3d t = relPose.t;
            if (R.allFinite() && t.allFinite()) {
              Eigen::Matrix3d tx;
              tx << 0.0, -t.z(), t.y(),
                    t.z(), 0.0, -t.x(),
                    -t.y(), t.x(), 0.0;
              const Eigen::Matrix3d E = tx * R;
              const Eigen::Matrix3d Et = E.transpose();
              const double thr2 = norm_thresh * norm_thresh;
              std::vector<char> refMask(tracked_kp.size(), 0);
              size_t refInl = 0;
              for (size_t i = 0; i < tracked_kp.size(); ++i) {
                const Eigen::Vector3d x0(pts0[i].x(), pts0[i].y(), 1.0);
                const Eigen::Vector3d x1(pts1[i].x(), pts1[i].y(), 1.0);
                const Eigen::Vector3d Ex0 = E * x0;
                const Eigen::Vector3d Etx1 = Et * x1;
                const double num = x1.dot(Ex0);
                const double den = Ex0.x() * Ex0.x() + Ex0.y() * Ex0.y() +
                                   Etx1.x() * Etx1.x() + Etx1.y() * Etx1.y();
                if (den > 1e-18 && (num * num) <= thr2 * den) {
                  refMask[i] = 1;
                  refInl++;
                }
              }
              if (refInl >= inlE) {
                maskE = std::move(refMask);
                inlE = refInl;
              }
            }
          }
          if (maskE.size() == tracked_kp.size() && inlE >= 10) {
            chosen_mask = std::move(maskE);
            chosen_inliers = inlE;
            verified = true;
            pl_mode = "PL-E";
          } else if (maskE.size() == tracked_kp.size() && inlE >= 8) {
            valid_maskE = std::move(maskE);
            valid_inlE = inlE;
          }
        }

        // Stationary, pure-rotation (`avg_disp < 1.5 px`), or <10-inlier planar fallback:
        // PoseLib 4-pt Homography LO-RANSAC + Cauchy BA (~0.2 ms; never double-runs when PL-E >= 10).
        if (!verified) {
          Eigen::Matrix3d Hmat = Eigen::Matrix3d::Identity();
          std::vector<char> maskH;
          const poselib::RansacStats statsH = poselib::estimate_homography(
              pts0, pts1, ransacOpt, bundleOpt, &Hmat, &maskH);
          const size_t inlH = (maskH.size() == tracked_kp.size()) ? statsH.num_inliers : 0;
          if (valid_inlE >= 8 && valid_inlE >= inlH) {
            chosen_mask = std::move(valid_maskE);
            chosen_inliers = valid_inlE;
            verified = true;
            pl_mode = "PL-E";
          } else if (maskH.size() == tracked_kp.size() && inlH >= 8) {
            chosen_mask = std::move(maskH);
            chosen_inliers = inlH;
            verified = true;
            pl_mode = "PL-H";
          }
        }

        if (!verified) {
          f_degenerate = true;
          pl_mode = "deg";
        } else {
          const float cur_rate = (float)chosen_inliers / (float)tracked_kp.size();
          inlier_rate_hist_.push_back(cur_rate);
          if (inlier_rate_hist_.size() > kInlierHistWindow) inlier_rate_hist_.pop_front();
          if (chosen_inliers < tracked_kp.size()) {
            std::vector<cv::Point2f> fk, fpk;
            std::vector<Eigen::Vector2d> fun, fpun;
            std::vector<int> fid, fa;
            std::vector<std::vector<float>> fd;
            std::vector<Eigen::Vector3f> fc;
            fk.reserve(chosen_inliers); fpk.reserve(chosen_inliers);
            fun.reserve(chosen_inliers); fpun.reserve(chosen_inliers);
            fid.reserve(chosen_inliers); fa.reserve(chosen_inliers);
            fd.reserve(chosen_inliers); fc.reserve(chosen_inliers);
            for (size_t i = 0; i < tracked_kp.size(); ++i) {
              if (!chosen_mask[i]) continue;
              fk.push_back(tracked_kp[i]);
              fpk.push_back(tracked_prev_kp[i]);
              fun.push_back(tracked_un[i]);
              fpun.push_back(tracked_prev_un[i]);
              fid.push_back(tracked_ids[i]);
              fa.push_back(tracked_age[i]);
              fd.push_back(std::move(tracked_desc[i]));
              fc.push_back(tracked_cov[i]);
            }
            tracked_kp = std::move(fk);
            tracked_prev_kp = std::move(fpk);
            tracked_un = std::move(fun);
            tracked_prev_un = std::move(fpun);
            tracked_ids = std::move(fid);
            tracked_age = std::move(fa);
            tracked_desc = std::move(fd);
            tracked_cov = std::move(fc);
          }
        }
      } else {
        f_degenerate = true;
        pl_mode = "deg";
      }
      pl_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pl0).count();
    }
  }

  // Step 4: Enforce min_dist spacing among tracked points (prefer longer tracks) + replenish with new SuperPoint detections.
  const ObjectRoi2D obj_roi = getObjectRoi640();
  Track3DGateSnapshot gate3d;
  if (obj_roi.active && obj_roi.is3DBox) {
    snapshotTrack3DGate(gate3d);
  }
  int demoted_3d_cnt = 0;
  auto trackInObj = [&](int fid, const cv::Point2f &pt) -> bool {
    if (!obj_roi.active) return false;
    if (gate3d.active) {
      const int8_t cls = gate3d.classify(fid);
      if (cls > 0) return true;
      if (cls < 0) return false;  // Confirmed outside 3D Scan Box (wall/table behind or clutter in front)
    }
    return obj_roi.contains(pt.x, pt.y);
  };
  const bool obj_roi_quota_on = obj_roi.validForQuota((float)W, (float)H);
  const bool obj_roi_strict = obj_roi.userExplicit || obj_roi.is3DBox;
  const int obj_track_quota = obj_roi_quota_on
      ? std::max(1, std::min(max_tracks, (int)std::ceil(max_tracks * obj_roi.quota)))
      : 0;
  auto computeMaxOutside = [](int inCount, int capTotal, float q) -> int {
    if (inCount < 20) return capTotal;  // Box off-screen/empty: keep full wide-FOV VIO alive
    const float qc = std::clamp(q, 0.10f, 0.95f);
    constexpr int kMinTotalVio = kMinTotalVioFeatures;
    const int byRatio = (int)std::ceil((double)inCount * (1.0 - (double)qc) / (double)qc);
    const int floorOut = std::max(0, kMinTotalVio - inCount);
    return std::min(std::max(0, capTotal - inCount), std::max(byRatio, floorOut));
  };
  int max_outside_tracked = max_tracks;
  if (obj_roi_quota_on && obj_roi_strict) {
    int avail_in = 0;
    for (size_t i = 0; i < tracked_kp.size(); ++i) {
      const bool in2d = obj_roi.contains(tracked_kp[i].x, tracked_kp[i].y);
      const bool in3d = trackInObj(tracked_ids[i], tracked_kp[i]);
      if (in2d && !in3d) ++demoted_3d_cnt;
      if (in3d) ++avail_in;
    }
    for (size_t b = 0; b < det_kp.size(); ++b) {
      if (!det_used[b] && obj_roi.contains(det_kp[b].x, det_kp[b].y)) ++avail_in;
    }
    const int capped_in = std::min(obj_track_quota, avail_in);
    max_outside_tracked = computeMaxOutside(capped_in, max_tracks, obj_roi.quota);
  }

  std::vector<size_t> order(tracked_kp.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    if (obj_roi_quota_on && obj_roi_strict) {
      const bool in_a = trackInObj(tracked_ids[a], tracked_kp[a]);
      const bool in_b = trackInObj(tracked_ids[b], tracked_kp[b]);
      if (in_a != in_b) return in_a;
    }
    return tracked_age[a] > tracked_age[b];
  });

  std::vector<cv::Point2f> all_kp;
  std::vector<Eigen::Vector2d> all_un;
  std::vector<Eigen::Vector2d> all_vel;
  std::vector<int> all_ids;
  std::vector<int> all_age;
  std::vector<std::vector<float>> all_desc;
  std::vector<Eigen::Vector3f> all_cov;
  all_kp.reserve(max_tracks);
  all_un.reserve(max_tracks);
  all_vel.reserve(max_tracks);
  all_ids.reserve(max_tracks);
  all_age.reserve(max_tracks);
  all_desc.reserve(max_tracks);
  all_cov.reserve(max_tracks);

  const double dt = (prev_ts_ > 0.0) ? (timestamp - prev_ts_) : 0.0;
  const bool valid_dt = (dt > 1e-4 && dt < 1.0);
  int kept_outside_tracked = 0;

  for (size_t idx : order) {
    if ((int)all_kp.size() >= max_tracks) break;
    const cv::Point2f &pt = tracked_kp[idx];
    const bool pt_in_roi = obj_roi_quota_on && trackInObj(tracked_ids[idx], pt);
    if (obj_roi_quota_on && obj_roi_strict && !pt_in_roi && kept_outside_tracked >= max_outside_tracked) {
      continue;
    }
    bool crowded = false;
    // Only collapse true sub-NMS duplicates (4 px); never discard distinct matched LightGlue tracks.
    for (const auto &q : all_kp) {
      const float dx = pt.x - q.x;
      const float dy = pt.y - q.y;
      if (dx * dx + dy * dy < 16.0f) {
        crowded = true;
        break;
      }
    }
    if (crowded) continue;
    Eigen::Vector2d vel(0.0, 0.0);
    if (valid_dt) {
      vel = (tracked_un[idx] - tracked_prev_un[idx]) / dt;
      if (!vel.allFinite()) vel.setZero();
    }
    all_kp.push_back(pt);
    all_un.push_back(tracked_un[idx]);
    all_vel.push_back(vel);
    all_ids.push_back(tracked_ids[idx]);
    all_age.push_back(tracked_age[idx]);
    all_desc.push_back(std::move(tracked_desc[idx]));
    all_cov.push_back(tracked_cov[idx]);
    if (!pt_in_roi) ++kept_outside_tracked;
  }
  const int kept_tracked = (int)all_kp.size();

  // Refine newly born keypoints to sub-pixel corners BEFORE they enter Ceres/PyrLK.
  std::vector<cv::Point2f> new_pts;
  std::vector<size_t> new_det_idx;
  new_pts.reserve(std::max(0, max_tracks - (int)all_kp.size()));
  new_det_idx.reserve(std::max(0, max_tracks - (int)all_kp.size()));
  // Allow 4 px spacing inside the 3D Scan Box (matching tracked dedup) instead of 7 px so small
  // scanned objects pack dense crisp tracks instead of starving down to ~110 features.
  const float min_dist2_in = (obj_roi_quota_on && obj_roi_strict) ? std::min(min_dist2, 16.0f) : min_dist2;
  auto tryAddNewDet = [&](size_t b, float d2_lim) -> bool {
    if (det_used[b]) return false;
    const cv::Point2f &pt = det_kp[b];
    for (const auto &q : all_kp) {
      const float dx = pt.x - q.x;
      const float dy = pt.y - q.y;
      if (dx * dx + dy * dy < d2_lim) return false;
    }
    for (const auto &q : new_pts) {
      const float dx = pt.x - q.x;
      const float dy = pt.y - q.y;
      if (dx * dx + dy * dy < d2_lim) return false;
    }
    det_used[b] = 1;
    new_pts.push_back(pt);
    new_det_idx.push_back(b);
    return true;
  };
  int cur_obj_tracks = 0;
  if (obj_roi_quota_on) {
    for (size_t i = 0; i < all_kp.size(); ++i) if (trackInObj(all_ids[i], all_kp[i])) ++cur_obj_tracks;
    for (size_t b = 0; b < det_kp.size() &&
         (int)(all_kp.size() + new_pts.size()) < max_tracks &&
         cur_obj_tracks < obj_track_quota; ++b) {
      if (det_used[b]) continue;
      if (!obj_roi.contains(det_kp[b].x, det_kp[b].y)) continue;
      if (tryAddNewDet(b, min_dist2_in)) ++cur_obj_tracks;
    }
  }
  const int max_outside_final = (obj_roi_quota_on && obj_roi_strict)
      ? computeMaxOutside(cur_obj_tracks, max_tracks, obj_roi.quota)
      : max_tracks;
  int cur_outside_tracks = kept_outside_tracked;
  for (size_t b = 0; b < det_kp.size() && (int)(all_kp.size() + new_pts.size()) < max_tracks; ++b) {
    const bool in_box = obj_roi_quota_on && obj_roi.contains(det_kp[b].x, det_kp[b].y);
    if (obj_roi_quota_on && obj_roi_strict && !in_box && cur_outside_tracks >= max_outside_final) {
      continue;
    }
    const float d2 = (obj_roi_strict && in_box) ? min_dist2_in : min_dist2;
    if (tryAddNewDet(b, d2) && !in_box) {
      ++cur_outside_tracks;
    }
  }
  if (!async_det_ready) {
    if (fast_npu_hi_refine) {
      refineCornerSubPixSafe(gray, new_pts, W, H, 0.90f, 8, 0.025);
    } else if (kp_cov == nullptr) {
      refineCornerSubPixSafe(gray, new_pts, W, H, 1.25f, 15, 0.01);
    } else if (!use_lg || klt_bridge_on) {
      refineCornerSubPixSafe(gray, new_pts, W, H, 0.65f, 8, 0.02);
    }
  }
  const bool haveInitOmega = (omega_cam0 != nullptr && omega_cam0->allFinite());
  const bool haveInitVel = (vel_cam0 != nullptr && vel_cam0->allFinite() &&
                            std::isfinite(med_depth_m) && med_depth_m >= 0.12 && med_depth_m <= 4.0);
  const double invMedZ = haveInitVel ? (1.0 / med_depth_m) : 0.0;
  int added = 0;
  for (size_t j = 0; j < new_pts.size(); ++j) {
    const cv::Point2f &pt = new_pts[j];
    const size_t b = new_det_idx[j];
    const Eigen::Vector2d un = cam_.undistort(pt.x, pt.y);
    Eigen::Vector2d initVel = Eigen::Vector2d::Zero();
    if (haveInitOmega) {
      const double x = un.x(), y = un.y();
      const double wx = omega_cam0->x(), wy = omega_cam0->y(), wz = omega_cam0->z();
      double vx = x * y * wx - (1.0 + x * x) * wy + y * wz;
      double vy = (1.0 + y * y) * wx - x * y * wy - x * wz;
      if (haveInitVel) {
        vx += (-vel_cam0->x() + x * vel_cam0->z()) * invMedZ;
        vy += (-vel_cam0->y() + y * vel_cam0->z()) * invMedZ;
      }
      if (std::isfinite(vx) && std::isfinite(vy)) {
        initVel.x() = std::clamp(vx, -5.0, 5.0);
        initVel.y() = std::clamp(vy, -5.0, 5.0);
      }
    }
    all_kp.push_back(pt);
    all_un.push_back(un);
    all_vel.push_back(initVel);
    all_ids.push_back(next_id_++);
    all_age.push_back(1);
    all_desc.push_back(det_desc[b]);
    all_cov.push_back(det_cov[b]);
    added++;
  }

  // Step 5: Sticky Top-200 selection for SuperVINS Ceres BA + stereo matching.
  // Keep ALL 300 tracks in prev_* for dense LighterGlue matching, PoseLib verification, and
  // LoopMatcher keyframes, while emitting at most CERES_MAX_FEATURES (200) to FeatureManager:
  //  1) Continuing Ceres tracks (in emitted_ids_) are ALWAYS kept first (zero frame-gap holes).
  //  2) Vacant slots are filled from the 300-track pool ranked by (age desc, lowest RaCo-C
  //     2x2 covariance trace), preferring spatially well-spread (>= 14 px) promotions first.
  const int ceres_cap = std::min((int)all_kp.size(), std::min(cfg_max_tracks, CERES_MAX_FEATURES));
  std::vector<size_t> emit_idx;
  emit_idx.reserve(ceres_cap);
  if ((int)all_kp.size() <= ceres_cap) {
    for (size_t i = 0; i < all_kp.size(); ++i) emit_idx.push_back(i);
  } else {
    auto covTrace = [&](size_t i) -> float {
      const Eigen::Vector3f &c = all_cov[i];
      return (c.x() > 0.0f && c.z() > 0.0f) ? (c.x() + c.z()) : 4.5f;
    };
    std::vector<size_t> continuing;
    std::vector<size_t> candidates;
    continuing.reserve(ceres_cap);
    candidates.reserve(all_kp.size());
    for (size_t i = 0; i < all_kp.size(); ++i) {
      if (emitted_ids_.count(all_ids[i]) > 0) {
        continuing.push_back(i);
      } else {
        candidates.push_back(i);
      }
    }
    if (obj_roi_quota_on && obj_roi_strict) {
      // Active 3D Scan Box gate (or explicit user ROI): guarantee at least obj_roi.quota (e.g. 70-95%)
      // of Ceres slots to points inside the 3D box (continuing inside first, then inside
      // candidates, then continuing outside, then remaining outside/inside candidates).
      const int obj_ceres_quota = std::max(1, std::min(ceres_cap, (int)std::ceil(ceres_cap * obj_roi.quota)));
      auto rankCmp = [&](size_t a, size_t b) {
        if (all_age[a] != all_age[b]) return all_age[a] > all_age[b];
        return covTrace(a) < covTrace(b);
      };
      std::vector<size_t> cont_in, cont_out, cand_in, cand_out;
      for (size_t idx : continuing) {
        if (trackInObj(all_ids[idx], all_kp[idx])) cont_in.push_back(idx);
        else cont_out.push_back(idx);
      }
      for (size_t idx : candidates) {
        if (trackInObj(all_ids[idx], all_kp[idx])) cand_in.push_back(idx);
        else cand_out.push_back(idx);
      }
      std::stable_sort(cont_in.begin(), cont_in.end(), rankCmp);
      std::stable_sort(cont_out.begin(), cont_out.end(), rankCmp);
      std::stable_sort(cand_in.begin(), cand_in.end(), rankCmp);
      std::stable_sort(cand_out.begin(), cand_out.end(), rankCmp);

      // Always preserve ALL continuing Ceres tracks (`cont_in` AND `cont_out`) first so new
      // `age == 1` 3D Scan Box candidates (`cand_in`) never evict active multi-frame Ceres tracks
      // mid-window (which previously caused `long_track_num < 25` -> 60/60 MARGIN_OLD & 220+ feat bloat).
      for (size_t idx : cont_in) {
        if ((int)emit_idx.size() >= ceres_cap) break;
        emit_idx.push_back(idx);
      }
      int obj_emitted = (int)emit_idx.size();
      for (size_t idx : cont_out) {
        if ((int)emit_idx.size() >= ceres_cap) break;
        emit_idx.push_back(idx);
      }
      std::vector<char> cand_in_used(cand_in.size(), 0);
      constexpr float kObjSpreadDist2 = 8.0f * 8.0f;
      for (size_t ci = 0; ci < cand_in.size() && (int)emit_idx.size() < ceres_cap && obj_emitted < obj_ceres_quota; ++ci) {
        const cv::Point2f &pt = all_kp[cand_in[ci]];
        bool near = false;
        for (size_t ei : emit_idx) {
          const float dx = pt.x - all_kp[ei].x;
          const float dy = pt.y - all_kp[ei].y;
          if (dx * dx + dy * dy < kObjSpreadDist2) { near = true; break; }
        }
        if (!near) {
          emit_idx.push_back(cand_in[ci]);
          cand_in_used[ci] = 1;
          ++obj_emitted;
        }
      }
      for (size_t ci = 0; ci < cand_in.size() && (int)emit_idx.size() < ceres_cap && obj_emitted < obj_ceres_quota; ++ci) {
        if (!cand_in_used[ci]) {
          emit_idx.push_back(cand_in[ci]);
          cand_in_used[ci] = 1;
          ++obj_emitted;
        }
      }
      constexpr float kSpreadDist2 = 14.0f * 14.0f;
      std::vector<char> cand_out_used(cand_out.size(), 0);
      for (size_t ci = 0; ci < cand_out.size() && (int)emit_idx.size() < ceres_cap; ++ci) {
        const cv::Point2f &pt = all_kp[cand_out[ci]];
        bool near = false;
        for (size_t ei : emit_idx) {
          const float dx = pt.x - all_kp[ei].x;
          const float dy = pt.y - all_kp[ei].y;
          if (dx * dx + dy * dy < kSpreadDist2) { near = true; break; }
        }
        if (!near) {
          emit_idx.push_back(cand_out[ci]);
          cand_out_used[ci] = 1;
        }
      }
      for (size_t ci = 0; ci < cand_in.size() && (int)emit_idx.size() < ceres_cap; ++ci) {
        if (!cand_in_used[ci]) emit_idx.push_back(cand_in[ci]);
      }
      for (size_t ci = 0; ci < cand_out.size() && (int)emit_idx.size() < ceres_cap; ++ci) {
        if (!cand_out_used[ci]) emit_idx.push_back(cand_out[ci]);
      }
    } else {
      if ((int)continuing.size() > ceres_cap) {
        std::stable_sort(continuing.begin(), continuing.end(), [&](size_t a, size_t b) {
          if (all_age[a] != all_age[b]) return all_age[a] > all_age[b];
          return covTrace(a) < covTrace(b);
        });
        continuing.resize(ceres_cap);
      }
      emit_idx = std::move(continuing);

      if ((int)emit_idx.size() < ceres_cap && !candidates.empty()) {
        std::stable_sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
          if (all_age[a] != all_age[b]) return all_age[a] > all_age[b];
          return covTrace(a) < covTrace(b);
        });
        constexpr float kSpreadDist2 = 14.0f * 14.0f;
        constexpr float kObjSpreadDist2 = 10.0f * 10.0f;
        std::vector<char> cand_picked(candidates.size(), 0);
        // Pass 0 (when 3D Scan Box active): ensure up to quota of Ceres tracks sit inside the 3D box.
        if (obj_roi_quota_on) {
          int obj_emitted = 0;
          for (size_t ei : emit_idx) if (trackInObj(all_ids[ei], all_kp[ei])) ++obj_emitted;
          const int obj_ceres_quota = std::max(1, (int)std::ceil(ceres_cap * obj_roi.quota));
          for (size_t ci = 0; ci < candidates.size() && (int)emit_idx.size() < ceres_cap && obj_emitted < obj_ceres_quota; ++ci) {
            const cv::Point2f &pt = all_kp[candidates[ci]];
            if (!trackInObj(all_ids[candidates[ci]], pt)) continue;
            bool near = false;
            for (size_t ei : emit_idx) {
              const float dx = pt.x - all_kp[ei].x;
              const float dy = pt.y - all_kp[ei].y;
              if (dx * dx + dy * dy < kObjSpreadDist2) {
                near = true;
                break;
              }
            }
            if (!near) {
              emit_idx.push_back(candidates[ci]);
              cand_picked[ci] = 1;
              ++obj_emitted;
            }
          }
        }
        // Pass 1: spatially spread promotions across the 640x480 image.
        for (size_t ci = 0; ci < candidates.size() && (int)emit_idx.size() < ceres_cap; ++ci) {
          if (cand_picked[ci]) continue;
          const cv::Point2f &pt = all_kp[candidates[ci]];
          bool near = false;
          for (size_t ei : emit_idx) {
            const float dx = pt.x - all_kp[ei].x;
            const float dy = pt.y - all_kp[ei].y;
            if (dx * dx + dy * dy < kSpreadDist2) {
              near = true;
              break;
            }
          }
          if (!near) {
            emit_idx.push_back(candidates[ci]);
            cand_picked[ci] = 1;
          }
        }
        // Pass 2: fill any remaining slots by (age desc, lowest covariance trace).
        for (size_t ci = 0; ci < candidates.size() && (int)emit_idx.size() < ceres_cap; ++ci) {
          if (!cand_picked[ci]) emit_idx.push_back(candidates[ci]);
        }
      }
    }
  }

  std::unordered_set<int> next_emitted;
  next_emitted.reserve(emit_idx.size() * 2 + 16);
  int cov_cnt = 0;
  int obj_emit_cnt = 0;
  for (size_t i : emit_idx) {
    Eigen::Matrix<double, 10, 1> feat;
    feat << all_un[i].x(), all_un[i].y(), 1.0,
            (double)all_kp[i].x, (double)all_kp[i].y,
            all_vel[i].x(), all_vel[i].y(),
            (double)all_cov[i].x(), (double)all_cov[i].y(), (double)all_cov[i].z();
    if (all_cov[i].x() > 0.0f && all_cov[i].z() > 0.0f) cov_cnt++;
    if (obj_roi.active && trackInObj(all_ids[i], all_kp[i])) obj_emit_cnt++;
    packet[all_ids[i]].emplace_back(0, feat);
    next_emitted.insert(all_ids[i]);
  }
  emitted_ids_ = std::move(next_emitted);

  last_tracked_ = kept_tracked;
  last_total_ = (int)all_kp.size();
  last_obj_count_ = obj_emit_cnt;
  last_demoted_3d_ = demoted_3d_cnt;
  last_lg_matches_ = lg_matches;
  last_lg_ms_ = lg_ms;
  if (++log_counter_ % 30 == 0) {
    int age4 = 0;
    for (int a : all_age) if (a >= 4) age4++;
    __android_log_print(ANDROID_LOG_INFO, FTAG,
                        "mode=%s pl=%s cov=%d/%zu obj=%d(3dOut=%d) det=%d/%d lg=%d(%.1fms) pyr=%.1fms lk=%.1fms plMs=%.1fms conf=%.2f gated=%d ref=%d klt=%d fdeg=%d tracked=%d age4=%d added=%d total=%d inlier=%.2f",
                        use_lg ? "LightGlue" : "KLT", pl_mode, cov_cnt, emit_idx.size(), obj_emit_cnt, demoted_3d_cnt,
                        (int)det_kp.size(), n_det,
                        lg_matches, lg_ms, pyr_wait_ms, lk_ms, pl_ms, lg_avg_conf, lg_gated, lg_refined, klt_carried,
                        f_degenerate ? 1 : 0,
                        kept_tracked, age4, added, last_total_, historicalInlierRate());
  }

  const double anchor_ts = det_anchor_ts_.load(std::memory_order_acquire);
  const bool want_anchor_pyr = (anchor_ts > 0.0 && std::fabs(timestamp - anchor_ts) <= 2e-4);
  ensureCurPyr();
  if (want_anchor_pyr) {
    saved_det_pyr_ = cur_pyr;
    saved_det_size_ = gray.size();
    saved_det_max_level_ = built_pyr_level;
    saved_det_win_ = cur_pyr_win;
    saved_det_ts_ = timestamp;
  }
  prev_size_ = gray.size();
  prev_pyr_ = std::move(cur_pyr);
  prev_pyr_max_level_ = built_pyr_level;
  prev_pyr_win_ = cur_pyr_win;
  prev_ts_ = timestamp;
  prev_kp_ = std::move(all_kp);
  prev_un_ = std::move(all_un);
  prev_ids_ = std::move(all_ids);
  prev_age_ = std::move(all_age);
  prev_desc_ = std::move(all_desc);
  prev_cov_ = std::move(all_cov);
  return packet;
}

}  // namespace supervins
