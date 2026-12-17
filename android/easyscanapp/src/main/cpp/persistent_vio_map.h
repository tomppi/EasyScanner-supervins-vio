#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <PoseLib/robust.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "raco_object_roi.h"
#include "supervins_frontend.h"
#include "supervins/factor/splat_landmark_factor.h"

namespace supervins {

/// Full-scan persistent 3D landmark map for live SuperVINS sliding-window VIO.
///
/// SuperVINS's sliding window (`WINDOW_SIZE = 10`) marginalizes and forgets feature tracks
/// a few seconds after they leave the camera's field of view. `PersistentVioMap` remembers
/// up to `kMaxLandmarks` (100,000) multi-view-verified 3D landmarks in `W_vio` for the entire
/// scan (never evicted mid-scan; cleared only on VIO reboot/reset), allowing up to 3 running-average
/// multi-view position refinements before freezing each landmark's original `W_vio` 3D anchor so
/// drift never contaminates it (BA-locked landmarks remain permanently frozen).
///
/// Whenever the camera pans back over a previously scanned region (2 seconds or 5 minutes
/// later, including completing a 360° orbit), `matchFrame()` performs fast frustum culling,
/// viewing-cone gating, spatial-gated 64-D XFeat mutual-nearest-neighbor matching, and
/// PoseLib LambdaTwist P3P LO-RANSAC + Cauchy nonlinear BA + IMU gravity verification,
/// emitting spatially-bucketed 2D-3D anchors directly into `FastSchurLM` / Ceres.
class PersistentVioMap {
public:
  static constexpr int kDescDim = 64;
  static constexpr int kPatchRadius = 7;
  static constexpr int kPatchSize = 15;
  static constexpr float kMinPatchStd = 4.0f;
  static constexpr double kZnccMinScore = 0.72;
  static constexpr double kZnccMaxShiftCanonPx = 2.5;
  static constexpr double kZnccAcceptReprojPx = 1.2;
  static constexpr size_t kMaxLandmarks = 100000;
  static constexpr double kDedupCellM = 0.0025;        // 2.5 mm spatial dedup cell
  static constexpr double kDedupDist2M = 0.0025 * 0.0025;
  static constexpr float kDedupDescCos = 0.76f;
  static constexpr double kFreezeGapSec = 1.2;         // freeze p_w once track leaves window
  static constexpr uint8_t kMaxPosRefinements = 3;     // running-average refinements before freezing
  static constexpr double kMinRevisitAgeSec = 0.45;    // ignore landmarks still in current pass
  static constexpr double kMinMapWarmupSec = 0.80;
  static constexpr double kMinDepthM = 0.08;
  static constexpr double kMaxDepthM = 2.50;
  static constexpr float kViewConeMinDot = 0.573576f;       // cos(55 deg) for fast MNN
  static constexpr float kViewConeWideMinDot = 0.374607f;   // cos(68 deg) for LighterGlue fallback
  static constexpr float kSearchRadiusPx = 75.0f;
  static constexpr float kLgMaxDispPx = 220.0f;
  static constexpr double kLgFallbackCooldownSec = 1.50;    // low-duty LighterGlue recovery (prevents NPU/thermal stall)
  static constexpr double kLgFallbackMissWindowSec = 1.00;  // only invoke LG fallback after >= 1.0s without MNN hit
  static constexpr int kLgMaxLandmarks = 400;
  static constexpr float kMnnMinCos = 0.78f;
  static constexpr float kMnnMinMargin = 0.035f;
  static constexpr double kPnpInlierPx = 2.4;
  static constexpr double kMaxMedReprojPx = 1.95;
  static constexpr double kMaxGravErrDeg = 2.2;
  static constexpr double kMaxShiftM = 0.12;
  static constexpr double kMaxRotDeg = 12.0;
  static constexpr int kMinInliers = 10;
  static constexpr int kMinInliersRoi = 8;
  static constexpr double kMinSpanMajorPx = 45.0;
  static constexpr double kMinSpanMinorPx = 25.0;
  static constexpr int kMaxObsPerFrame = 96;
  static constexpr double kRelockHighlightSec = 1.5; // Highlight re-observed memory points for 1.5 s
  static constexpr int kMaxRenderPoints = 20000;
  static constexpr uint8_t kRenderFlagFrozen = 1u;
  static constexpr uint8_t kRenderFlagInRoi = 2u;
  static constexpr uint8_t kRenderFlagRelocked = 4u;
  static constexpr uint8_t kRenderFlagBaLocked = 8u;

  /// Optional LighterGlue 2D-to-3D fallback matcher callback (kp0/desc0 = projected map landmarks,
  /// kp1/desc1 = live RaCo-C detections; writes [lm_idx, det_idx, ...] into `out_pairs`).
  using LgMatchFn = std::function<int(
      const float *kp0, const float *desc0, int n0,
      const float *kp1, const float *desc1, int n1,
      int *out_pairs, int max_pairs)>;

  struct BundledLandmark {
    Eigen::Vector3d p_w = Eigen::Vector3d::Zero();
    Eigen::Vector3f view_dirs[4] = {
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
    };
    uint8_t num_views = 1;
    float desc[kDescDim] = {};
    float cov_xx = 1.0f;
    float cov_xy = 0.0f;
    float cov_yy = 1.0f;
    int obs_count = 2;
    float max_parallax_deg = 0.0f;
    float rms_reproj_px = 0.0f;
    bool in_roi = false;
    bool spans_loop = false;
    bool has_laser_depth = false;
    bool has_patch = false;
    uint8_t patch15[15 * 15] = {};
  };

  struct IngestCandidate {
    int fid = -1;
    Eigen::Vector3d p_w = Eigen::Vector3d::Zero();
    Eigen::Vector3d view_dir = Eigen::Vector3d(0.0, 0.0, 1.0); // unit vector (p_w - p_cam)
    const float *desc = nullptr;                                // 64-D L2-normalized XFeat
    float cov_xx = 1.0f;
    float cov_xy = 0.0f;
    float cov_yy = 1.0f;
    double quality_score = 0.0;
    bool in_roi = false;
    bool has_patch = false;
    uint8_t patch15[15 * 15] = {};
  };

  /// Extracts a bilinear-sampled 15x15 uint8 grayscale patch centered at `(u_px, v_px)` in
  /// full-resolution `luma` (`w x h`, row stride `stride`). Rejects out-of-bounds centers or
  /// low-contrast flat patches (population std < 4.0).
  static bool extractPatch15(
      const uint8_t *luma, int w, int h, int stride,
      float u_px, float v_px, uint8_t out_patch[15 * 15]) {
    if (!luma || !out_patch || w < 16 || h < 16 || stride < w ||
        !std::isfinite(u_px) || !std::isfinite(v_px)) {
      return false;
    }
    const int ix = static_cast<int>(std::floor(u_px));
    const int iy = static_cast<int>(std::floor(v_px));
    if (ix < kPatchRadius || ix > w - kPatchRadius - 2 ||
        iy < kPatchRadius || iy > h - kPatchRadius - 2) {
      return false;
    }
    const float fx = u_px - static_cast<float>(ix);
    const float fy = v_px - static_cast<float>(iy);
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    uint8_t tmp[kPatchSize * kPatchSize];
    int64_t sum = 0;
    int64_t sum2 = 0;
    uint8_t *dst = tmp;
    for (int dy = -kPatchRadius; dy <= kPatchRadius; ++dy) {
      const uint8_t *r0 =
          luma + static_cast<size_t>(iy + dy) * static_cast<size_t>(stride) + (ix - kPatchRadius);
      const uint8_t *r1 = r0 + stride;
      for (int k = 0; k < kPatchSize; ++k) {
        const float val = w00 * static_cast<float>(r0[k]) +
                          w10 * static_cast<float>(r0[k + 1]) +
                          w01 * static_cast<float>(r1[k]) +
                          w11 * static_cast<float>(r1[k + 1]);
        const int iv = std::clamp(static_cast<int>(val + 0.5f), 0, 255);
        *dst++ = static_cast<uint8_t>(iv);
        sum += iv;
        sum2 += static_cast<int64_t>(iv) * iv;
      }
    }
    constexpr double kInvN = 1.0 / static_cast<double>(kPatchSize * kPatchSize);
    const double mean = static_cast<double>(sum) * kInvN;
    const double var = static_cast<double>(sum2) * kInvN - mean * mean;
    if (!std::isfinite(var) || var < static_cast<double>(kMinPatchStd * kMinPatchStd)) {
      return false;
    }
    std::memcpy(out_patch, tmp, sizeof(tmp));
    return true;
  }

  struct MatchStats {
    bool accepted = false;
    bool used_lighterglue = false;
    int projected = 0;
    int mnn_pairs = 0;
    int pnp_inliers = 0;
    int emitted = 0;
    int zncc_refined = 0;
    double med_reproj_px = 0.0;
    double grav_err_deg = 0.0;
    double shift_mm = 0.0;
    double rot_deg = 0.0;
    double match_ms = 0.0;
    const char *reject_reason = "";
  };

  struct Telemetry {
    int total_landmarks = 0;
    int frozen_landmarks = 0;
    int roi_landmarks = 0;
    int ba_landmarks = 0;
    bool ba_locked = false;
    int match_calls = 0;
    int total_hits = 0;
    int lg_fallback_calls = 0;
    int lg_fallback_hits = 0;
    int last_inliers = 0;
    int last_emitted = 0;
    double avg_match_ms = 0.0;
    int rej_proj = 0;
    int rej_mnn = 0;
    int rej_ransac = 0;
    int rej_inliers = 0;
    int rej_ratio = 0;
    int rej_reproj = 0;
    int rej_span = 0;
    int rej_gravity = 0;
    int rej_jump = 0;
    int rej_other = 0;
  };

  PersistentVioMap() {
    landmarks_.reserve(2048);
    pos_f_.reserve(2048);
  }

  void reset() {
    std::lock_guard<std::mutex> mlk(map_mtx_);
    landmarks_.clear();
    pos_f_.clear();
    dedup_grid_.clear();
    fid_to_idx_.clear();
    first_ingest_ts_ = -1.0;
    last_ts_ = -1.0;
    last_hit_ts_ = -1e9;
    last_lg_fallback_ts_ = -1e9;
    ba_locked_ = false;
    ba_landmarks_ = 0;
    ba_locked_atomic_.store(false, std::memory_order_relaxed);
    total_hits_ = 0;
    lg_fallback_calls_ = 0;
    lg_fallback_hits_ = 0;
    last_inliers_ = 0;
    last_emitted_ = 0;
    avg_match_ms_ = 0.0;
    match_calls_ = 0;
    rej_proj_ = rej_mnn_ = rej_ransac_ = rej_inliers_ = rej_ratio_ = 0;
    rej_reproj_ = rej_span_ = rej_gravity_ = rej_jump_ = rej_other_ = 0;
    ++epoch_;
    publishTelemetrySnapshot();
  }

  /// Re-classifies every memorized 3D landmark against the active 3D Scan Box (in displayed
  /// world coordinates `R_align * p_w + t_align`) so moving/resizing/placing the 3D box
  /// immediately updates on-object priority, relocalization gating, and VIO Points coloring.
  int reclassifyWith3DBox(
      const ObjectBox3D &box,
      const Eigen::Matrix3d &R_align,
      const Eigen::Vector3d &t_align,
      double marginM = 0.015) {
    std::lock_guard<std::mutex> mlk(map_mtx_);
    int insideCnt = 0;
    for (auto &lm : landmarks_) {
      if (!box.active) {
        lm.in_roi = false;
      } else {
        const Eigen::Vector3d pw = R_align * lm.p_w + t_align;
        const bool inside = pw.allFinite() && box.containsWorld3D(pw.x(), pw.y(), pw.z(), marginM);
        lm.in_roi = inside;
        if (inside) ++insideCnt;
      }
    }
    publishTelemetrySnapshot();
    return insideCnt;
  }

  /// Replaces pre-scan landmarks with globally bundle-adjusted 6-DoF 3D object points so
  /// live VIO locks onto a zero-drift, multi-view consistent markerless 3D jig from Frame 1.
  int installBundledMap(double ts, const std::vector<BundledLandmark> &pts) {
    if (pts.empty()) return 0;
    std::lock_guard<std::mutex> mlk(map_mtx_);
    landmarks_.clear();
    pos_f_.clear();
    dedup_grid_.clear();
    fid_to_idx_.clear();

    const size_t cap = std::min(pts.size(), kMaxLandmarks);
    landmarks_.reserve(cap);
    pos_f_.reserve(cap);

    const double base_ts = std::isfinite(ts) && ts > 0.0 ? ts : (last_ts_ > 0.0 ? last_ts_ : 10.0);
    int installed = 0;
    for (const auto &b : pts) {
      if (landmarks_.size() >= kMaxLandmarks) break;
      if (!b.p_w.allFinite()) continue;
      float norm_desc[kDescDim];
      if (!normalizeDesc64(b.desc, norm_desc)) continue;

      Landmark lm;
      lm.p_w = b.p_w;
      std::memcpy(lm.desc, norm_desc, sizeof(norm_desc));
      const uint8_t nv = std::min<uint8_t>(b.num_views, 4);
      lm.num_views = 0;
      for (uint8_t vi = 0; vi < nv; ++vi) {
        if (b.view_dirs[vi].allFinite() && b.view_dirs[vi].squaredNorm() > 1e-6f) {
          lm.view_dirs[lm.num_views++] = b.view_dirs[vi].normalized();
        }
      }
      if (lm.num_views == 0) continue;
      lm.cov_xx = sanitizeCovDiag(b.cov_xx);
      lm.cov_xy = sanitizeCovOff(b.cov_xy);
      lm.cov_yy = sanitizeCovDiag(b.cov_yy);
      const double para_bonus = std::isfinite(b.max_parallax_deg)
          ? std::clamp(static_cast<double>(b.max_parallax_deg), 0.0, 60.0) * 0.5
          : 0.0;
      const double reproj_pen = std::isfinite(b.rms_reproj_px)
          ? std::clamp(static_cast<double>(b.rms_reproj_px), 0.0, 3.0) * 10.0
          : 0.0;
      lm.quality_score = 100.0 + static_cast<double>(std::max(2, b.obs_count)) * 10.0 +
                         para_bonus - reproj_pen +
                         (b.spans_loop ? 25.0 : 0.0) +
                         (b.has_laser_depth ? 30.0 : 0.0);
      lm.created_ts = base_ts - kFreezeGapSec - 1.0;
      lm.last_tracked_ts = base_ts - kFreezeGapSec - 1.0;
      lm.last_matched_ts = 0.0;
      lm.orig_fid = -1;
      lm.frozen = true;
      lm.from_ba = true;
      lm.in_roi = b.in_roi;
      lm.pos_refine_count = kMaxPosRefinements;
      lm.has_patch = b.has_patch;
      if (b.has_patch) {
        std::memcpy(lm.patch15, b.patch15, sizeof(lm.patch15));
      }
      lm.revisit_hits = 0;

      const uint32_t idx = static_cast<uint32_t>(landmarks_.size());
      landmarks_.push_back(lm);
      pos_f_.push_back(b.p_w.cast<float>());
      dedup_grid_[cellKey(b.p_w)].push_back(idx);
      ++installed;
    }

    if (installed > 0) {
      first_ingest_ts_ = base_ts - kMinMapWarmupSec - 1.0;
      last_ts_ = std::max(last_ts_, base_ts);
      last_hit_ts_ = -1e9;
      last_lg_fallback_ts_ = -1e9;
      ba_locked_ = true;
      ba_landmarks_ = installed;
      ba_locked_atomic_.store(true, std::memory_order_relaxed);
      ++epoch_;
    }
    publishTelemetrySnapshot();
    return installed;
  }

  bool baLocked() const { return ba_locked_atomic_.load(std::memory_order_relaxed); }
  uint32_t epoch() const {
    std::lock_guard<std::mutex> mlk(map_mtx_);
    return epoch_;
  }
  size_t size() const {
    std::lock_guard<std::mutex> mlk(map_mtx_);
    return landmarks_.size();
  }

  Telemetry telemetry() const {
    std::lock_guard<std::mutex> lk(tel_mtx_);
    return tel_snapshot_;
  }

  /// Thread-safe O(N) snapshot of all memorized & active 3D landmarks in raw W_vio as packed
  /// `[wx, wy, wz, flags]` (4 floats per point, up to `max_pts`), prioritized:
  /// re-locked (`4`) > in-ROI frozen (`3`) > in-ROI active (`2`) > frozen (`1`) > active (`0`).
  int copyRenderSnapshot(std::vector<float> &out_xyzw, int max_pts) const {
    out_xyzw.clear();
    if (max_pts <= 0) return 0;
    std::lock_guard<std::mutex> lk(tel_mtx_);
    const int avail = static_cast<int>(render_snapshot_.size() / 4);
    const int take = std::min(avail, max_pts);
    if (take <= 0) return 0;
    out_xyzw.assign(render_snapshot_.begin(), render_snapshot_.begin() + static_cast<size_t>(take) * 4);
    return take;
  }

  /// Thread-safe export of converged memorized landmarks currently inside the forward camera
  /// frustum (raw W_vio metres), prioritizing BA-locked & frozen multi-view landmarks. Used to
  /// keep `nativeVioGetLandmarksWorld` dense during slow sweeps (e.g. board-free laser calibration)
  /// when the 10-frame sliding window alone has low parallax (`lm=0`).
  int copyFrustumLandmarks(
      const Eigen::Matrix3d &R_WC,
      const Eigen::Vector3d &p_CinW,
      double min_z_m,
      double max_z_m,
      int max_pts,
      std::vector<Eigen::Vector3d> &out_pw) const {
    out_pw.clear();
    if (max_pts <= 0 || !R_WC.allFinite() || !p_CinW.allFinite()) return 0;
    std::lock_guard<std::mutex> lk(map_mtx_);
    if (landmarks_.empty()) return 0;
    struct Cand {
      double score;
      Eigen::Vector3d p_w;
    };
    std::vector<Cand> cands;
    cands.reserve(std::min<size_t>(landmarks_.size(), 256));
    const Eigen::Matrix3d R_CW = R_WC.transpose();
    for (const auto &lm : landmarks_) {
      if (!lm.p_w.allFinite()) continue;
      const Eigen::Vector3d p_c = R_CW * (lm.p_w - p_CinW);
      const double z = p_c.z();
      if (z < min_z_m || z > max_z_m) continue;
      if (std::fabs(p_c.x() / z) > 0.90 || std::fabs(p_c.y() / z) > 0.75) continue;
      const double sc = (lm.from_ba ? 4.0 : 0.0) +
                        (lm.frozen ? 1.5 : 0.5) +
                        std::min<double>(static_cast<double>(lm.num_views), 4.0) * 0.5 +
                        std::min<double>(lm.quality_score, 10.0) * 0.1 +
                        (0.4 / std::max(0.15, z));
      cands.push_back(Cand{sc, lm.p_w});
    }
    if (cands.empty()) return 0;
    const size_t take = std::min<size_t>(static_cast<size_t>(max_pts), cands.size());
    if (cands.size() > take) {
      std::partial_sort(
          cands.begin(), cands.begin() + take, cands.end(),
          [](const Cand &a, const Cand &b) { return a.score > b.score; });
    }
    out_pw.reserve(take);
    for (size_t i = 0; i < take; ++i) {
      out_pw.push_back(cands[i].p_w);
    }
    return static_cast<int>(out_pw.size());
  }

  /// Export persistent local-map & per-gate rejection stats as compact JSON for `vio_loop_report.json`.
  std::string exportReportJson() const {
    const Telemetry t = telemetry();
    char buf[640];
    std::snprintf(
        buf, sizeof(buf),
        "{\"total_landmarks\":%d,\"frozen_landmarks\":%d,\"roi_landmarks\":%d,"
        "\"ba_locked\":%s,\"ba_landmarks\":%d,"
        "\"match_calls\":%d,\"total_hits\":%d,\"lg_calls\":%d,\"lg_hits\":%d,"
        "\"last_inliers\":%d,\"last_emitted\":%d,"
        "\"avg_match_ms\":%.3f,\"rej\":{\"proj\":%d,\"mnn\":%d,\"ransac\":%d,"
        "\"inliers\":%d,\"ratio\":%d,\"reproj\":%d,\"span\":%d,\"gravity\":%d,"
        "\"jump\":%d,\"other\":%d}}",
        t.total_landmarks, t.frozen_landmarks, t.roi_landmarks,
        t.ba_locked ? "true" : "false", t.ba_landmarks,
        t.match_calls, t.total_hits, t.lg_fallback_calls, t.lg_fallback_hits,
        t.last_inliers, t.last_emitted,
        t.avg_match_ms,
        t.rej_proj, t.rej_mnn, t.rej_ransac, t.rej_inliers, t.rej_ratio,
        t.rej_reproj, t.rej_span, t.rej_gravity, t.rej_jump, t.rej_other);
    return std::string(buf);
  }

  /// Ingests converged multi-view landmarks from the current SuperVINS window and freezes
  /// any landmarks whose track has left the active `FeatureManager` window.
  void ingestFromWindow(
      double ts,
      const std::unordered_set<int> &active_fids,
      const std::vector<IngestCandidate> &cands) {
    if (!std::isfinite(ts)) return;
    std::lock_guard<std::mutex> mlk(map_mtx_);
    if (first_ingest_ts_ < 0.0) first_ingest_ts_ = ts;

    // 1. Mark active landmarks still tracked in the sliding window and freeze departed ones
    //    once they have stayed out of the active window for >= kFreezeGapSec.
    for (auto it = fid_to_idx_.begin(); it != fid_to_idx_.end();) {
      const int fid = it->first;
      const uint32_t idx = it->second;
      if (idx >= landmarks_.size()) {
        it = fid_to_idx_.erase(it);
        continue;
      }
      auto &lm = landmarks_[idx];
      if (active_fids.count(fid) != 0) {
        lm.last_tracked_ts = ts;
        ++it;
      } else if (ts - lm.last_tracked_ts >= kFreezeGapSec) {
        lm.frozen = true;
        if (lm.orig_fid == fid) lm.orig_fid = -1;
        it = fid_to_idx_.erase(it);
      } else {
        ++it;
      }
    }

    // 2. Insert or refine converged multi-view candidates.
    for (const auto &c : cands) {
      if (!c.desc || !c.p_w.allFinite() || !c.view_dir.allFinite()) continue;
      const double vd_norm = c.view_dir.norm();
      if (vd_norm < 1e-6) continue;
      const Eigen::Vector3f vd = (c.view_dir / vd_norm).cast<float>();

      float norm_desc[kDescDim];
      if (!normalizeDesc64(c.desc, norm_desc)) continue;

      // Case A: this FeatureManager track is already mapped to a landmark.
      auto it_fid = fid_to_idx_.find(c.fid);
      if (it_fid != fid_to_idx_.end() && it_fid->second < landmarks_.size()) {
        const uint32_t idx = it_fid->second;
        auto &lm = landmarks_[idx];
        lm.last_tracked_ts = ts;
        if (isGlobalObjectBox3DActive()) {
          lm.in_roi = c.in_roi;
        } else if (c.in_roi) {
          lm.in_roi = true;
        }
        if (!lm.from_ba && !lm.frozen && c.quality_score > lm.quality_score) {
          applyRunningAvgRefinement(lm, idx, c, norm_desc, vd);
        } else {
          addViewDir(lm, vd);
          if (!lm.from_ba && !lm.has_patch && c.has_patch) {
            std::memcpy(lm.patch15, c.patch15, sizeof(lm.patch15));
            lm.has_patch = true;
          }
        }
        continue;
      }

      // Case B: spatial + descriptor dedup against existing remembered landmarks (2.5 mm neighborhood).
      const int64_t key = cellKey(c.p_w);
      int dup_idx = findDuplicate(c.p_w, norm_desc);
      if (dup_idx >= 0) {
        const uint32_t uidx = static_cast<uint32_t>(dup_idx);
        auto &lm = landmarks_[uidx];
        // Once a landmark has been out of view for >= kFreezeGapSec, permanently lock its original
        // W_vio anchor position before refreshing last_tracked_ts so revisits never drift the map!
        if (!lm.frozen && (ts - lm.last_tracked_ts) >= kFreezeGapSec) {
          lm.frozen = true;
        }
        lm.last_tracked_ts = ts;
        if (isGlobalObjectBox3DActive()) {
          lm.in_roi = c.in_roi;
        } else if (c.in_roi) {
          lm.in_roi = true;
        }
        // Allow up to kMaxPosRefinements (3) running-average multi-view position refinements on
        // non-BA-locked landmarks before freezing (BA-locked landmarks remain permanently frozen).
        if (!lm.from_ba && !lm.frozen && lm.pos_refine_count < kMaxPosRefinements) {
          applyRunningAvgRefinement(lm, uidx, c, norm_desc, vd);
        } else {
          addViewDir(lm, vd);
          if (!lm.from_ba && !lm.has_patch && c.has_patch) {
            std::memcpy(lm.patch15, c.patch15, sizeof(lm.patch15));
            lm.has_patch = true;
          }
        }
        if (!lm.from_ba && c.fid >= 0) {
          lm.orig_fid = c.fid;
          fid_to_idx_[c.fid] = uidx;
        }
        continue;
      }

      // Case C: brand-new unique 3D landmark (up to kMaxLandmarks across the entire scan).
      // Once the pre-scan 3D map is globally BA-locked, freeze the 3D landmark jig in place
      // (no drifting live points added during the laser scan; Clear memory unlocks).
      if (ba_locked_) continue;
      // When the 3D Scan Box gate is active, ONLY memorize 3D landmarks inside the 3D box so
      // background room/bed/pillow clutter never bloats memory or hijacks relocalization!
      if (isGlobalObjectBox3DActive() && !c.in_roi) continue;
      if (landmarks_.size() >= kMaxLandmarks) continue;
      Landmark lm;
      lm.p_w = c.p_w;
      std::memcpy(lm.desc, norm_desc, sizeof(norm_desc));
      lm.view_dirs[0] = vd;
      lm.num_views = 1;
      lm.cov_xx = sanitizeCovDiag(c.cov_xx);
      lm.cov_xy = sanitizeCovOff(c.cov_xy);
      lm.cov_yy = sanitizeCovDiag(c.cov_yy);
      lm.quality_score = c.quality_score;
      lm.created_ts = ts;
      lm.last_tracked_ts = ts;
      lm.orig_fid = c.fid;
      lm.frozen = false;
      lm.in_roi = c.in_roi;
      lm.pos_refine_count = 0;
      lm.has_patch = c.has_patch;
      if (c.has_patch) {
        std::memcpy(lm.patch15, c.patch15, sizeof(lm.patch15));
      }
      lm.revisit_hits = 0;

      const uint32_t new_idx = static_cast<uint32_t>(landmarks_.size());
      landmarks_.push_back(lm);
      pos_f_.push_back(c.p_w.cast<float>());
      dedup_grid_[key].push_back(new_idx);
      if (c.fid >= 0) {
        fid_to_idx_[c.fid] = new_idx;
      }
    }
    last_ts_ = ts;
    publishTelemetrySnapshot();
  }

  /// Projects remembered full-scan landmarks not currently tracked in `active_fids` into the
  /// live frame, matches against live RaCo-C / XFeat detections within `kSearchRadiusPx`,
  /// verifies with PoseLib LambdaTwist P3P LO-RANSAC + Cauchy BA + IMU gravity gate, and
  /// outputs spatially-bucketed 2D-3D observations ready for `Estimator::inputLocalMapObservations`.
  /// When `out_inlier_raw_pw != nullptr`, also emits every PoseLib-verified `(raw_kp_idx, p_w)`
  /// inlier so `VirtualAnchorKeyframe` inherits converged full-scan 3D depth on revisited points.
  MatchStats matchFrame(
      double ts,
      const Eigen::Matrix3d &R_WC_pred,
      const Eigen::Vector3d &p_CinW_pred,
      const CameraModel &cam,
      const std::unordered_set<int> &active_fids,
      const float *kp_xy,
      const float *desc,
      const float *cov3,
      int n_det,
      SplatObsFrame &out_frame,
      std::vector<std::pair<int, Eigen::Vector3d>> *out_inlier_raw_pw = nullptr,
      const LgMatchFn &lg_fallback = nullptr,
      const uint8_t *live_luma = nullptr,
      int live_w = 0,
      int live_h = 0,
      int live_stride = 0) {
    MatchStats st;
    out_frame = SplatObsFrame{};
    if (out_inlier_raw_pw) out_inlier_raw_pw->clear();
    if (!std::isfinite(ts) || !R_WC_pred.allFinite() || !p_CinW_pred.allFinite() ||
        !kp_xy || !desc || n_det < kMinInliersRoi) {
      st.reject_reason = "input";
      return st;
    }
    const int eff_live_stride = (live_stride > 0) ? live_stride : live_w;
    const bool have_live_luma =
        (live_luma != nullptr && live_w >= 64 && live_h >= 64 && eff_live_stride >= live_w);
    std::lock_guard<std::mutex> mlk(map_mtx_);
    if (landmarks_.size() < static_cast<size_t>(kMinInliersRoi) ||
        first_ingest_ts_ < 0.0 || (ts - first_ingest_ts_) < kMinMapWarmupSec) {
      st.reject_reason = "warmup";
      return st;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const double focal_px = (cam.fx > 50.0 && cam.fy > 50.0) ? 0.5 * (cam.fx + cam.fy) : 450.0;
    const float w_f = static_cast<float>(cam.width > 0 ? cam.width : 640);
    const float h_f = static_cast<float>(cam.height > 0 ? cam.height : 480);

    // 1. Fast frustum + view-cone culling over L2-cached pos_f_.
    //    `cells` holds standard <=55 deg MNN candidates; `wide_pool` also retains 55..68 deg
    //    oblique candidates solely for the optional throttled LighterGlue fallback.
    const Eigen::Matrix3f R_CW_f = R_WC_pred.transpose().cast<float>();
    const Eigen::Vector3f p_cam_f = p_CinW_pred.cast<float>();
    const Eigen::Vector3f r0 = R_CW_f.row(0);
    const Eigen::Vector3f r1 = R_CW_f.row(1);
    const Eigen::Vector3f r2 = R_CW_f.row(2);
    const float min_z_f = static_cast<float>(kMinDepthM);
    const float max_z_f = static_cast<float>(kMaxDepthM);

    struct ProjLm {
      uint32_t lm_idx;
      float u;
      float v;
      float score;
    };
    constexpr int kCellCols = 8;
    constexpr int kCellRows = 6;
    constexpr int kMaxPerCell = 10;
    std::array<std::vector<ProjLm>, kCellCols * kCellRows> cells;
    for (auto &c : cells) c.reserve(12);
    const bool allow_lg = static_cast<bool>(lg_fallback) &&
                          (ts - last_lg_fallback_ts_) >= kLgFallbackCooldownSec &&
                          (ts - last_hit_ts_) >= kLgFallbackMissWindowSec;
    std::vector<ProjLm> std_pool;
    std_pool.reserve(256);
    std::vector<ProjLm> wide_pool;
    if (allow_lg) wide_pool.reserve(256);

    const bool strict_box_3d = isGlobalObjectBox3DActive();
    const ObjectRoi2D roi_box = getObjectRoi640();
    const size_t n_lm = pos_f_.size();
    float lm_min_u = w_f, lm_max_u = 0.0f, lm_min_v = h_f, lm_max_v = 0.0f;
    float wide_min_u = w_f, wide_max_u = 0.0f, wide_min_v = h_f, wide_max_v = 0.0f;
    bool has_context_std = false;
    for (size_t i = 0; i < n_lm; ++i) {
      auto &lm = landmarks_[i];
      // Keep verified multi-view BA desk/context anchors (`lm.from_ba`) even when 3D Box gate
      // is active so compact objects preserve wide-FoV rotation lock alongside dense object anchors.
      if (strict_box_3d && !lm.in_roi && !lm.from_ba) continue;
      const Eigen::Vector3f d = pos_f_[i] - p_cam_f;
      const float z = r2.dot(d);
      if (z < min_z_f || z > max_z_f) continue;
      const float x = r0.dot(d);
      const float y = r1.dot(d);
      const float inv_z = 1.0f / z;
      if (std::fabs(x * inv_z) > 1.75f || std::fabs(y * inv_z) > 1.45f) continue;

      if (!lm.frozen) {
        if ((ts - lm.last_tracked_ts) < kMinRevisitAgeSec) continue;
        if ((ts - lm.last_tracked_ts) >= kFreezeGapSec) lm.frozen = true;
      }
      if (!lm.from_ba && lm.orig_fid >= 0 && active_fids.count(lm.orig_fid) != 0) continue;

      // Viewing-cone consistency: avoids matching opposite side of symmetric objects.
      const float d_norm = std::sqrt(d.squaredNorm());
      if (d_norm < 1e-4f) continue;
      const Eigen::Vector3f vdir = d / d_norm;
      float best_vdot = -1.0f;
      for (uint8_t vi = 0; vi < lm.num_views; ++vi) {
        best_vdot = std::max(best_vdot, vdir.dot(lm.view_dirs[vi]));
      }
      const bool in_std_cone = (best_vdot >= kViewConeMinDot);
      const bool in_wide_cone = allow_lg && (best_vdot >= kViewConeWideMinDot);
      if (!in_std_cone && !in_wide_cone) continue;

      cv::Point2f uv;
      if (!cam.project(Eigen::Vector3d(x, y, z), uv)) continue;
      if (uv.x < -kSearchRadiusPx || uv.x > w_f + kSearchRadiusPx ||
          uv.y < -kSearchRadiusPx || uv.y > h_f + kSearchRadiusPx) {
        continue;
      }

      const float pri = (lm.from_ba ? 150.0f : 0.0f) +
                        (lm.in_roi ? 100.0f : 0.0f) +
                        std::min(25.0f, static_cast<float>(lm.revisit_hits) * 4.0f) +
                        static_cast<float>(lm.quality_score);
      const ProjLm plm{static_cast<uint32_t>(i), uv.x, uv.y, pri};
      if (in_std_cone) {
        std_pool.push_back(plm);
        if (!lm.in_roi) has_context_std = true;
        lm_min_u = std::min(lm_min_u, uv.x);
        lm_max_u = std::max(lm_max_u, uv.x);
        lm_min_v = std::min(lm_min_v, uv.y);
        lm_max_v = std::max(lm_max_v, uv.y);
      }
      if (in_wide_cone && uv.x >= 0.0f && uv.x < w_f && uv.y >= 0.0f && uv.y < h_f) {
        wide_pool.push_back(plm);
        wide_min_u = std::min(wide_min_u, uv.x);
        wide_max_u = std::max(wide_max_u, uv.x);
        wide_min_v = std::min(wide_min_v, uv.y);
        wide_max_v = std::max(wide_max_v, uv.y);
      }
    }

    // Dynamically size the 8x6 spatial bucket grid:
    // - Pure in-box pool: tight around the 3D Scan Box so compact objects tile all 48 cells.
    // - Mixed in-box + BA context pool: keep ALL high-priority in-box landmarks in their own
    //   box-tight cells AND tile verified BA desk/context landmarks across the full 640x480 frame!
    float grid_x0 = 0.0f, grid_y0 = 0.0f, grid_w = w_f, grid_h = h_f;
    if (strict_box_3d && !has_context_std) {
      if (roi_box.active && (roi_box.x1 - roi_box.x0) >= 12.0f && (roi_box.y1 - roi_box.y0) >= 12.0f) {
        constexpr float kGridPadPx = 6.0f;
        grid_x0 = std::max(0.0f, roi_box.x0 - kGridPadPx);
        grid_y0 = std::max(0.0f, roi_box.y0 - kGridPadPx);
        const float gx1 = std::min(w_f, roi_box.x1 + kGridPadPx);
        const float gy1 = std::min(h_f, roi_box.y1 + kGridPadPx);
        grid_w = std::max(12.0f, gx1 - grid_x0);
        grid_h = std::max(12.0f, gy1 - grid_y0);
      } else if (static_cast<int>(std_pool.size()) >= kMinInliersRoi &&
                 (lm_max_u - lm_min_u) >= 12.0f && (lm_max_v - lm_min_v) >= 12.0f) {
        constexpr float kGridPadPx = 6.0f;
        grid_x0 = std::max(0.0f, lm_min_u - kGridPadPx);
        grid_y0 = std::max(0.0f, lm_min_v - kGridPadPx);
        const float gx1 = std::min(w_f, lm_max_u + kGridPadPx);
        const float gy1 = std::min(h_f, lm_max_v + kGridPadPx);
        grid_w = std::max(12.0f, gx1 - grid_x0);
        grid_h = std::max(12.0f, gy1 - grid_y0);
      } else if (static_cast<int>(wide_pool.size()) >= kMinInliersRoi &&
                 (wide_max_u - wide_min_u) >= 12.0f && (wide_max_v - wide_min_v) >= 12.0f) {
        constexpr float kGridPadPx = 6.0f;
        grid_x0 = std::max(0.0f, wide_min_u - kGridPadPx);
        grid_y0 = std::max(0.0f, wide_min_v - kGridPadPx);
        const float gx1 = std::min(w_f, wide_max_u + kGridPadPx);
        const float gy1 = std::min(h_f, wide_max_v + kGridPadPx);
        grid_w = std::max(12.0f, gx1 - grid_x0);
        grid_h = std::max(12.0f, gy1 - grid_y0);
      }
    }
    const float inv_grid_w = 1.0f / grid_w;
    const float inv_grid_h = 1.0f / grid_h;

    std::vector<ProjLm> roi_reserved;
    if (strict_box_3d && has_context_std) {
      roi_reserved.reserve(128);
    }
    for (const auto &plm : std_pool) {
      if (strict_box_3d && has_context_std && landmarks_[plm.lm_idx].in_roi) {
        roi_reserved.push_back(plm);
        continue;
      }
      const int cx = std::clamp(static_cast<int>((plm.u - grid_x0) * kCellCols * inv_grid_w), 0, kCellCols - 1);
      const int cy = std::clamp(static_cast<int>((plm.v - grid_y0) * kCellRows * inv_grid_h), 0, kCellRows - 1);
      cells[static_cast<size_t>(cy * kCellCols + cx)].push_back(plm);
    }

    std::vector<ProjLm> proj;
    proj.reserve(kCellCols * kCellRows * kMaxPerCell + roi_reserved.size());
    if (!roi_reserved.empty()) {
      constexpr size_t kMaxRoiProj = 160;
      if (roi_reserved.size() > kMaxRoiProj) {
        std::partial_sort(roi_reserved.begin(), roi_reserved.begin() + kMaxRoiProj, roi_reserved.end(),
                          [](const ProjLm &a, const ProjLm &b) { return a.score > b.score; });
        roi_reserved.resize(kMaxRoiProj);
      }
      proj.insert(proj.end(), roi_reserved.begin(), roi_reserved.end());
    }
    const int per_cell_cap = (strict_box_3d && has_context_std) ? 6 : kMaxPerCell;
    for (auto &cell : cells) {
      if (cell.empty()) continue;
      if (static_cast<int>(cell.size()) > per_cell_cap) {
        std::partial_sort(cell.begin(), cell.begin() + per_cell_cap, cell.end(),
                          [](const ProjLm &a, const ProjLm &b) { return a.score > b.score; });
        cell.resize(static_cast<size_t>(per_cell_cap));
      }
      proj.insert(proj.end(), cell.begin(), cell.end());
    }
    st.projected = static_cast<int>(proj.size());
    if (st.projected < kMinInliersRoi && static_cast<int>(wide_pool.size()) < kMinInliersRoi) {
      st.reject_reason = "proj";
      recordMatchTime(t0, st);
      return st;
    }

    // Normalize live descriptors once (reused by both MNN and optional LighterGlue fallback).
    std::vector<float> det_desc(static_cast<size_t>(n_det) * kDescDim);
    std::vector<uint8_t> det_valid(static_cast<size_t>(n_det), 0);
    for (int k = 0; k < n_det; ++k) {
      if (normalizeDesc64(desc + static_cast<size_t>(k) * kDescDim,
                          det_desc.data() + static_cast<size_t>(k) * kDescDim)) {
        det_valid[static_cast<size_t>(k)] = 1;
      }
    }

    struct Corr {
      int det_idx;
      uint32_t lm_idx;
      Eigen::Vector2d uv_norm;
      float kp_x;
      float kp_y;
      float sim;
    };

    // Shared PoseLib LambdaTwist P3P LO-RANSAC + Cauchy BA + IMU gravity + 2D span + jump gate.
    auto verifyAndEmit = [&](const std::vector<Corr> &corrs_in, MatchStats &out_st) -> bool {
      if (static_cast<int>(corrs_in.size()) < kMinInliersRoi) {
        out_st.reject_reason = "mnn";
        return false;
      }
      std::vector<poselib::Point2D> pImg;
      std::vector<poselib::Point3D> pObj;
      pImg.reserve(corrs_in.size());
      pObj.reserve(corrs_in.size());
      for (const auto &c : corrs_in) {
        pImg.emplace_back(c.uv_norm.x(), c.uv_norm.y());
        const auto &pw = landmarks_[c.lm_idx].p_w;
        pObj.emplace_back(pw.x(), pw.y(), pw.z());
      }

      const double reproj_norm = kPnpInlierPx / focal_px;
      poselib::RansacOptions ropt;
      ropt.max_iterations = 250;
      ropt.min_iterations = 30;
      ropt.success_prob = 0.995;
      ropt.max_reproj_error = reproj_norm;
      ropt.seed = 42;

      poselib::CameraPose pose;
      std::vector<char> inliers;
      const poselib::RansacStats rstats = poselib::ransac_pnp(pImg, pObj, ropt, &pose, &inliers);
      if (rstats.num_inliers < kMinInliersRoi || inliers.size() != corrs_in.size()) {
        out_st.pnp_inliers = rstats.num_inliers;
        out_st.reject_reason = "ransac";
        return false;
      }

      std::vector<poselib::Point2D> iImg;
      std::vector<poselib::Point3D> iObj;
      iImg.reserve(static_cast<size_t>(rstats.num_inliers));
      iObj.reserve(static_cast<size_t>(rstats.num_inliers));
      for (size_t i = 0; i < corrs_in.size(); ++i) {
        if (inliers[i]) {
          iImg.push_back(pImg[i]);
          iObj.push_back(pObj[i]);
        }
      }
      poselib::BundleOptions bopt;
      bopt.loss_type = poselib::BundleOptions::CAUCHY;
      bopt.loss_scale = reproj_norm;
      poselib::bundle_adjust(iImg, iObj, &pose, bopt);

      const Eigen::Matrix3d R_CW_pnp = pose.R();
      const Eigen::Vector3d t_CW_pnp = pose.t;
      if (!R_CW_pnp.allFinite() || !t_CW_pnp.allFinite()) {
        out_st.reject_reason = "nan_pose";
        return false;
      }
      const Eigen::Matrix3d R_WC_pnp = R_CW_pnp.transpose();
      const Eigen::Vector3d p_CinW_pnp = -R_WC_pnp * t_CW_pnp;

      struct VerifiedInlier {
        size_t corr_idx;
        double err_px;
        bool in_roi;
        bool from_ba;
      };
      std::vector<VerifiedInlier> vinl;
      vinl.reserve(corrs_in.size());
      std::vector<double> errs;
      errs.reserve(corrs_in.size());
      const ObjectRoi2D roi = getObjectRoi640();
      const bool box3d_on = isGlobalObjectBox3DActive();
      int roi_inl_cnt = 0;

      for (size_t i = 0; i < corrs_in.size(); ++i) {
        const auto &c = corrs_in[i];
        const Eigen::Vector3d pc = R_CW_pnp * landmarks_[c.lm_idx].p_w + t_CW_pnp;
        if (!pc.allFinite() || pc.z() <= kMinDepthM || pc.z() > 8.0) continue;
        const double err_px =
            std::hypot(pc.x() / pc.z() - c.uv_norm.x(), pc.y() / pc.z() - c.uv_norm.y()) * focal_px;
        if (!std::isfinite(err_px) || err_px > kPnpInlierPx) continue;
        // When the 3D Scan Box gate is active, trust true 3D landmark containment (`lm.in_roi`)
        // strictly — never let a background wall landmark seen through the 2D box silhouette pass!
        const bool in_r = box3d_on
            ? landmarks_[c.lm_idx].in_roi
            : ((roi.active && roi.contains(c.kp_x, c.kp_y)) || landmarks_[c.lm_idx].in_roi);
        if (in_r) ++roi_inl_cnt;
        vinl.push_back(VerifiedInlier{i, err_px, in_r, landmarks_[c.lm_idx].from_ba});
        errs.push_back(err_px);
      }

      out_st.pnp_inliers = static_cast<int>(vinl.size());
      const bool roi_heavy = ((roi.active || box3d_on) && out_st.pnp_inliers > 0 && roi_inl_cnt * 10 >= out_st.pnp_inliers * 6);
      const int min_need = roi_heavy ? kMinInliersRoi : kMinInliers;
      if (out_st.pnp_inliers < min_need) {
        out_st.reject_reason = "inliers";
        return false;
      }
      const double inl_ratio = static_cast<double>(out_st.pnp_inliers) / static_cast<double>(corrs_in.size());
      if (inl_ratio < 0.35 && out_st.pnp_inliers < 16) {
        out_st.reject_reason = "ratio";
        return false;
      }

      std::nth_element(errs.begin(), errs.begin() + errs.size() / 2, errs.end());
      out_st.med_reproj_px = errs[errs.size() / 2];
      if (!std::isfinite(out_st.med_reproj_px) || out_st.med_reproj_px > kMaxMedReprojPx) {
        out_st.reject_reason = "reproj";
        return false;
      }

      constexpr int kOutCols = 8;
      constexpr int kOutRows = 6;
      constexpr int kOutBuckets = kOutCols * kOutRows;
      double min_x = 1e9, max_x = -1e9, min_y = 1e9, max_y = -1e9;
      bool bucket_hit[kOutBuckets] = {};
      int buckets_used = 0;
      for (const auto &vi : vinl) {
        const auto &c = corrs_in[vi.corr_idx];
        min_x = std::min(min_x, static_cast<double>(c.kp_x));
        max_x = std::max(max_x, static_cast<double>(c.kp_x));
        min_y = std::min(min_y, static_cast<double>(c.kp_y));
        max_y = std::max(max_y, static_cast<double>(c.kp_y));
        const int bx = std::clamp(static_cast<int>((c.kp_x - grid_x0) * kOutCols * inv_grid_w), 0, kOutCols - 1);
        const int by = std::clamp(static_cast<int>((c.kp_y - grid_y0) * kOutRows * inv_grid_h), 0, kOutRows - 1);
        const int bi = by * kOutCols + bx;
        if (!bucket_hit[bi]) {
          bucket_hit[bi] = true;
          ++buckets_used;
        }
      }
      const double span_x = max_x - min_x;
      const double span_y = max_y - min_y;
      if (buckets_used < 3 ||
          std::max(span_x, span_y) < kMinSpanMajorPx ||
          std::min(span_x, span_y) < kMinSpanMinorPx) {
        out_st.reject_reason = "span";
        return false;
      }

      const Eigen::Vector3d up_imu = R_WC_pred.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
      const Eigen::Vector3d up_pnp = R_WC_pnp.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
      const double gcos = std::clamp(up_imu.dot(up_pnp), -1.0, 1.0);
      out_st.grav_err_deg = std::acos(gcos) * (180.0 / M_PI);
      if (!std::isfinite(out_st.grav_err_deg) || out_st.grav_err_deg > kMaxGravErrDeg) {
        out_st.reject_reason = "gravity";
        return false;
      }

      const double shift_m = (p_CinW_pnp - p_CinW_pred).norm();
      const Eigen::Matrix3d dR = R_WC_pred.transpose() * R_WC_pnp;
      const double rot_cos = std::clamp(0.5 * (dR.trace() - 1.0), -1.0, 1.0);
      const double rot_deg = std::acos(rot_cos) * (180.0 / M_PI);
      out_st.shift_mm = shift_m * 1000.0;
      out_st.rot_deg = rot_deg;
      if (!std::isfinite(shift_m) || shift_m > kMaxShiftM ||
          !std::isfinite(rot_deg) || rot_deg > kMaxRotDeg) {
        out_st.reject_reason = "jump";
        return false;
      }

      std::array<std::vector<VerifiedInlier>, kOutBuckets> bkts;
      for (const auto &vi : vinl) {
        const auto &c = corrs_in[vi.corr_idx];
        const int bx = std::clamp(static_cast<int>((c.kp_x - grid_x0) * kOutCols * inv_grid_w), 0, kOutCols - 1);
        const int by = std::clamp(static_cast<int>((c.kp_y - grid_y0) * kOutRows * inv_grid_h), 0, kOutRows - 1);
        bkts[static_cast<size_t>(by * kOutCols + bx)].push_back(vi);
      }
      for (auto &b : bkts) {
        std::sort(b.begin(), b.end(), [&](const VerifiedInlier &a, const VerifiedInlier &c2) {
          if (a.from_ba != c2.from_ba) return a.from_ba > c2.from_ba;
          if (a.in_roi != c2.in_roi) return a.in_roi > c2.in_roi;
          return a.err_px < c2.err_px;
        });
      }

      out_frame = SplatObsFrame{};
      out_frame.ts = ts;
      out_frame.anchor_epoch = epoch_;
      out_frame.is_klt = false;
      out_frame.reproj_px = static_cast<float>(out_st.med_reproj_px);
      out_frame.obs.reserve(kMaxObsPerFrame);

      int ba_emitted = 0;
      out_st.zncc_refined = 0;
      auto emitOne = [&](const VerifiedInlier &vi) {
        const auto &c = corrs_in[vi.corr_idx];
        auto &lm = landmarks_[c.lm_idx];
        lm.last_matched_ts = ts;
        lm.revisit_hits++;
        if (lm.from_ba) ++ba_emitted;

        Eigen::Vector2d emit_uv = c.uv_norm;
        if (have_live_luma && lm.has_patch) {
          const Eigen::Vector3d pc = R_CW_pnp * lm.p_w + t_CW_pnp;
          cv::Point2f uv_proj(c.kp_x, c.kp_y);
          const bool has_proj = pc.allFinite() && pc.z() > kMinDepthM && cam.project(pc, uv_proj);
          double ref_u = static_cast<double>(c.kp_x);
          double ref_v = static_cast<double>(c.kp_y);
          double ref_zncc = -1.0;
          if (refineObsWithZncc(
                  lm.patch15, live_luma, live_w, live_h, eff_live_stride,
                  c.kp_x, c.kp_y, w_f, h_f,
                  has_proj ? uv_proj.x : c.kp_x, has_proj ? uv_proj.y : c.kp_y, has_proj,
                  ref_u, ref_v, ref_zncc)) {
            const Eigen::Vector2d ref_un = cam.undistort(ref_u, ref_v);
            if (ref_un.allFinite() && pc.allFinite() && pc.z() > kMinDepthM) {
              const double ref_err_px =
                  std::hypot(pc.x() / pc.z() - ref_un.x(), pc.y() / pc.z() - ref_un.y()) * focal_px;
              if (std::isfinite(ref_err_px) &&
                  (ref_err_px < vi.err_px || ref_err_px <= kZnccAcceptReprojPx)) {
                emit_uv = ref_un;
                ++out_st.zncc_refined;
              }
            }
          }
        }

        double cxx = lm.cov_xx;
        double cxy = lm.cov_xy;
        double cyy = lm.cov_yy;
        if (cov3) {
          const double dxx = sanitizeCovDiag(cov3[c.det_idx * 3 + 0]);
          const double dxy = sanitizeCovOff(cov3[c.det_idx * 3 + 1]);
          const double dyy = sanitizeCovDiag(cov3[c.det_idx * 3 + 2]);
          cxx = 0.5 * (cxx + dxx);
          cxy = 0.5 * (cxy + dxy);
          cyy = 0.5 * (cyy + dyy);
        }
        out_frame.obs.push_back(SplatLandmarkObs{lm.p_w, emit_uv, cxx, cxy, cyy});
      };

      // When mixing on-object (`in_roi`) and wide-FoV BA desk/context inliers, guarantee up to
      // half of `kMaxObsPerFrame` (48) go directly to on-object inliers even on a small 36 mm
      // model occupying only 1–2 full-frame buckets, then fill the rest round-robin across the
      // full-frame 8x6 buckets for wide-angle rotation stability.
      std::vector<uint8_t> emitted_corr(corrs_in.size(), 0);
      if (box3d_on && roi_inl_cnt > 0 && roi_inl_cnt < static_cast<int>(vinl.size())) {
        std::vector<VerifiedInlier> roi_list;
        roi_list.reserve(static_cast<size_t>(roi_inl_cnt));
        for (const auto &vi : vinl) {
          if (vi.in_roi) roi_list.push_back(vi);
        }
        std::sort(roi_list.begin(), roi_list.end(), [](const VerifiedInlier &a, const VerifiedInlier &c2) {
          if (a.from_ba != c2.from_ba) return a.from_ba > c2.from_ba;
          return a.err_px < c2.err_px;
        });
        const int roi_reserve_cap = kMaxObsPerFrame / 2;
        for (const auto &vi : roi_list) {
          if (static_cast<int>(out_frame.obs.size()) >= roi_reserve_cap) break;
          emitted_corr[vi.corr_idx] = 1;
          emitOne(vi);
        }
      }
      bool progressed = true;
      for (int round = 0; progressed && static_cast<int>(out_frame.obs.size()) < kMaxObsPerFrame; ++round) {
        progressed = false;
        for (int bi = 0; bi < kOutBuckets && static_cast<int>(out_frame.obs.size()) < kMaxObsPerFrame; ++bi) {
          if (round >= static_cast<int>(bkts[static_cast<size_t>(bi)].size())) continue;
          progressed = true;
          const auto &vi = bkts[static_cast<size_t>(bi)][static_cast<size_t>(round)];
          if (emitted_corr[vi.corr_idx]) continue;
          emitted_corr[vi.corr_idx] = 1;
          emitOne(vi);
        }
      }
      out_st.emitted = static_cast<int>(out_frame.obs.size());
      out_frame.source_kind = (ba_emitted * 2 >= out_st.emitted && ba_emitted > 0) ? 4 : 3;
      if (out_st.emitted < 6) {
        out_st.reject_reason = "emit";
        return false;
      }
      out_st.accepted = true;
      out_st.reject_reason = "";
      if (out_inlier_raw_pw) {
        out_inlier_raw_pw->clear();
        out_inlier_raw_pw->reserve(vinl.size());
        for (const auto &vi : vinl) {
          const auto &c = corrs_in[vi.corr_idx];
          out_inlier_raw_pw->emplace_back(c.det_idx, landmarks_[c.lm_idx].p_w);
        }
      }
      return true;
    };

    // 2. Fast spatial-gated 64-D XFeat Mutual Nearest Neighbor (MNN) + margin test.
    if (st.projected >= kMinInliersRoi) {
      const int n_proj = static_cast<int>(proj.size());
      const float rad2 = kSearchRadiusPx * kSearchRadiusPx;

      std::vector<int> best_lm_for_det(static_cast<size_t>(n_det), -1);
      std::vector<float> best_sim_det(static_cast<size_t>(n_det), -1.0f);
      std::vector<float> second_sim_det(static_cast<size_t>(n_det), -1.0f);
      std::vector<int> best_det_for_lm(static_cast<size_t>(n_proj), -1);
      std::vector<float> best_sim_lm(static_cast<size_t>(n_proj), -1.0f);

      for (int k = 0; k < n_det; ++k) {
        if (!det_valid[static_cast<size_t>(k)]) continue;
        const float kx = kp_xy[k * 2];
        const float ky = kp_xy[k * 2 + 1];
        const float *dk = det_desc.data() + static_cast<size_t>(k) * kDescDim;

        int best_m = -1;
        float b1 = -1.0f;
        float b2 = -1.0f;
        for (int m = 0; m < n_proj; ++m) {
          const float dx = kx - proj[static_cast<size_t>(m)].u;
          const float dy = ky - proj[static_cast<size_t>(m)].v;
          if (dx * dx + dy * dy > rad2) continue;
          const float sim = dot64(dk, landmarks_[proj[static_cast<size_t>(m)].lm_idx].desc);
          if (sim > b1) {
            b2 = b1;
            b1 = sim;
            best_m = m;
          } else if (sim > b2) {
            b2 = sim;
          }
          if (sim > best_sim_lm[static_cast<size_t>(m)]) {
            best_sim_lm[static_cast<size_t>(m)] = sim;
            best_det_for_lm[static_cast<size_t>(m)] = k;
          }
        }
        best_lm_for_det[static_cast<size_t>(k)] = best_m;
        best_sim_det[static_cast<size_t>(k)] = b1;
        second_sim_det[static_cast<size_t>(k)] = b2;
      }

      std::vector<Corr> corrs;
      corrs.reserve(64);
      for (int k = 0; k < n_det; ++k) {
        const int m = best_lm_for_det[static_cast<size_t>(k)];
        if (m < 0) continue;
        if (best_det_for_lm[static_cast<size_t>(m)] != k) continue;
        const float b1 = best_sim_det[static_cast<size_t>(k)];
        const float b2 = second_sim_det[static_cast<size_t>(k)];
        if (b1 < kMnnMinCos) continue;
        if (b2 > 0.0f && (b1 - b2) < kMnnMinMargin) continue;

        const float kx = kp_xy[k * 2];
        const float ky = kp_xy[k * 2 + 1];
        const Eigen::Vector2d un = cam.undistort(kx, ky);
        if (!un.allFinite()) continue;
        corrs.push_back(Corr{k, proj[static_cast<size_t>(m)].lm_idx, un, kx, ky, b1});
      }
      st.mnn_pairs = static_cast<int>(corrs.size());
      if (verifyAndEmit(corrs, st)) {
        ++total_hits_;
        last_inliers_ = st.pnp_inliers;
        last_emitted_ = st.emitted;
        last_hit_ts_ = ts;
        last_ts_ = std::max(last_ts_, ts);
        recordMatchTime(t0, st);
        return st;
      }
    }

    // 3. Throttled LighterGlue 2D-to-3D fallback for steep oblique angles (<= 68 deg) / glare
    //    when fast MNN failed despite having projected memorized landmarks in frustum.
    const bool eligible_for_lg =
        allow_lg &&
        static_cast<int>(wide_pool.size()) >= kMinInliersRoi &&
        std::strcmp(st.reject_reason, "gravity") != 0 &&
        std::strcmp(st.reject_reason, "jump") != 0;
    if (eligible_for_lg) {
      const double prev_lg_ts = last_lg_fallback_ts_;
      last_lg_fallback_ts_ = ts;
      ++lg_fallback_calls_;
      if (static_cast<int>(wide_pool.size()) > kLgMaxLandmarks) {
        std::partial_sort(
            wide_pool.begin(), wide_pool.begin() + kLgMaxLandmarks, wide_pool.end(),
            [](const ProjLm &a, const ProjLm &b) { return a.score > b.score; });
        wide_pool.resize(kLgMaxLandmarks);
      }
      const int n_lg = static_cast<int>(wide_pool.size());
      std::vector<float> lm_kp(static_cast<size_t>(n_lg) * 2);
      std::vector<float> lm_desc(static_cast<size_t>(n_lg) * kDescDim);
      for (int m = 0; m < n_lg; ++m) {
        lm_kp[static_cast<size_t>(m) * 2 + 0] = wide_pool[static_cast<size_t>(m)].u;
        lm_kp[static_cast<size_t>(m) * 2 + 1] = wide_pool[static_cast<size_t>(m)].v;
        std::memcpy(lm_desc.data() + static_cast<size_t>(m) * kDescDim,
                    landmarks_[wide_pool[static_cast<size_t>(m)].lm_idx].desc,
                    static_cast<size_t>(kDescDim) * sizeof(float));
      }
      std::vector<int> lg_pairs(static_cast<size_t>(kLgMaxLandmarks) * 2);
      const int n_match = lg_fallback(
          lm_kp.data(), lm_desc.data(), n_lg,
          kp_xy, det_desc.data(), n_det,
          lg_pairs.data(), kLgMaxLandmarks);
      if (n_match < 0) {
        // Non-blocking HTP NPU busy this frame: don't burn cooldown or count a miss; retry next frame.
        --lg_fallback_calls_;
        last_lg_fallback_ts_ = prev_lg_ts;
      } else if (n_match >= kMinInliersRoi) {
        const float max_d2 = kLgMaxDispPx * kLgMaxDispPx;
        std::vector<Corr> lg_corrs;
        lg_corrs.reserve(static_cast<size_t>(n_match));
        for (int p = 0; p < n_match; ++p) {
          const int m = lg_pairs[static_cast<size_t>(p) * 2 + 0];
          const int k = lg_pairs[static_cast<size_t>(p) * 2 + 1];
          if (m < 0 || m >= n_lg || k < 0 || k >= n_det || !det_valid[static_cast<size_t>(k)]) continue;
          const float kx = kp_xy[k * 2];
          const float ky = kp_xy[k * 2 + 1];
          const float dx = kx - wide_pool[static_cast<size_t>(m)].u;
          const float dy = ky - wide_pool[static_cast<size_t>(m)].v;
          if (dx * dx + dy * dy > max_d2) continue;
          const Eigen::Vector2d un = cam.undistort(kx, ky);
          if (!un.allFinite()) continue;
          lg_corrs.push_back(Corr{k, wide_pool[static_cast<size_t>(m)].lm_idx, un, kx, ky, 0.90f});
        }
        MatchStats lg_st = st;
        lg_st.used_lighterglue = true;
        lg_st.mnn_pairs = static_cast<int>(lg_corrs.size());
        if (verifyAndEmit(lg_corrs, lg_st)) {
          st = lg_st;
          ++total_hits_;
          ++lg_fallback_hits_;
          last_inliers_ = st.pnp_inliers;
          last_emitted_ = st.emitted;
          last_hit_ts_ = ts;
          last_ts_ = std::max(last_ts_, ts);
          recordMatchTime(t0, st);
          return st;
        } else if (lg_st.reject_reason && lg_st.reject_reason[0] != '\0' &&
                   std::strcmp(lg_st.reject_reason, "mnn") != 0) {
          st.reject_reason = lg_st.reject_reason;
        }
      }
    }

    recordMatchTime(t0, st);
    return st;
  }

private:
  struct Landmark {
    Eigen::Vector3d p_w = Eigen::Vector3d::Zero();
    float desc[kDescDim] = {};
    Eigen::Vector3f view_dirs[4] = {
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
        Eigen::Vector3f(0.0f, 0.0f, 1.0f),
    };
    uint8_t num_views = 0;
    float cov_xx = 1.0f;
    float cov_xy = 0.0f;
    float cov_yy = 1.0f;
    double quality_score = 0.0;
    double created_ts = 0.0;
    double last_tracked_ts = 0.0;
    double last_matched_ts = 0.0;
    int orig_fid = -1;
    bool frozen = false;
    bool from_ba = false;
    bool in_roi = false;
    uint8_t pos_refine_count = 0;
    bool has_patch = false;
    uint8_t patch15[15 * 15] = {};
    uint32_t revisit_hits = 0;
  };

  static constexpr int kZnccTplN = 37;

  static const int8_t *znccDx() {
    static constexpr int8_t kDx[kZnccTplN] = {
        -1,  0,  1,
        -2, -1,  0,  1,  2,
        -3, -2, -1,  0,  1,  2,  3,
        -3, -2, -1,  0,  1,  2,  3,
        -3, -2, -1,  0,  1,  2,  3,
        -2, -1,  0,  1,  2,
        -1,  0,  1
    };
    return kDx;
  }

  static const int8_t *znccDy() {
    static constexpr int8_t kDy[kZnccTplN] = {
        -3, -3, -3,
        -2, -2, -2, -2, -2,
        -1, -1, -1, -1, -1, -1, -1,
         0,  0,  0,  0,  0,  0,  0,
         1,  1,  1,  1,  1,  1,  1,
         2,  2,  2,  2,  2,
         3,  3,  3
    };
    return kDy;
  }

  /// Fast guarded 37-tap circular ZNCC sub-pixel refinement (coarse integer ±2 px search +
  /// 5-iter inverse-compositional Gauss-Newton polish on `live_luma` with exact pixel-centered
  /// canonical-to-live scaling).
  static bool refineObsWithZncc(
      const uint8_t patch15[15 * 15],
      const uint8_t *live_luma,
      int live_w,
      int live_h,
      int live_stride,
      float u_canon,
      float v_canon,
      float canon_w,
      float canon_h,
      float u_proj_canon,
      float v_proj_canon,
      bool has_proj_hint,
      double &out_u_canon,
      double &out_v_canon,
      double &out_zncc) {
    if (!patch15 || !live_luma || live_w < 64 || live_h < 64 || live_stride < live_w ||
        canon_w <= 0.0f || canon_h <= 0.0f) {
      return false;
    }

    const int8_t *kDx = znccDx();
    const int8_t *kDy = znccDy();
    constexpr double kInvN = 1.0 / static_cast<double>(kZnccTplN);
    constexpr double kMinNorm2 = static_cast<double>(kZnccTplN) *
                                 static_cast<double>(kMinPatchStd * kMinPatchStd);

    // 1. Build unit-sphere 37-tap circular ZNCC template + exact tangent-space Jacobian.
    double T[kZnccTplN], Tx[kZnccTplN], Ty[kZnccTplN];
    double sum_T = 0.0, sum_Tx = 0.0, sum_Ty = 0.0;
    for (int k = 0; k < kZnccTplN; ++k) {
      const int idx = (kPatchRadius + int(kDy[k])) * kPatchSize + (kPatchRadius + int(kDx[k]));
      const double v = static_cast<double>(patch15[idx]);
      const double vx = 0.5 * (static_cast<double>(patch15[idx + 1]) -
                               static_cast<double>(patch15[idx - 1]));
      const double vy = 0.5 * (static_cast<double>(patch15[idx + kPatchSize]) -
                               static_cast<double>(patch15[idx - kPatchSize]));
      T[k] = v;
      Tx[k] = vx;
      Ty[k] = vy;
      sum_T += v;
      sum_Tx += vx;
      sum_Ty += vy;
    }
    const double mean_T = sum_T * kInvN;
    double norm2_T = 0.0;
    for (int k = 0; k < kZnccTplN; ++k) {
      const double d = T[k] - mean_T;
      norm2_T += d * d;
    }
    if (!std::isfinite(norm2_T) || norm2_T < kMinNorm2) return false;
    const double inv_norm_T = 1.0 / std::sqrt(norm2_T);

    const double mean_Tx = sum_Tx * kInvN;
    const double mean_Ty = sum_Ty * kInvN;
    double T0[kZnccTplN], gx[kZnccTplN], gy[kZnccTplN];
    double dot_x = 0.0, dot_y = 0.0;
    for (int k = 0; k < kZnccTplN; ++k) {
      T0[k] = (T[k] - mean_T) * inv_norm_T;
      gx[k] = (Tx[k] - mean_Tx) * inv_norm_T;
      gy[k] = (Ty[k] - mean_Ty) * inv_norm_T;
      dot_x += gx[k] * T0[k];
      dot_y += gy[k] * T0[k];
    }
    double h00 = 0.0, h01 = 0.0, h11 = 0.0;
    for (int k = 0; k < kZnccTplN; ++k) {
      gx[k] -= dot_x * T0[k];
      gy[k] -= dot_y * T0[k];
      h00 += gx[k] * gx[k];
      h01 += gx[k] * gy[k];
      h11 += gy[k] * gy[k];
    }
    const double tr = h00 + h11;
    const double disc = std::hypot(h00 - h11, 2.0 * h01);
    const double lam_max = 0.5 * (tr + disc);
    const double lam_min = 0.5 * (tr - disc);
    if (!std::isfinite(lam_min) || !std::isfinite(lam_max) ||
        lam_min < 0.01 || lam_max > 36.0 * lam_min) {
      return false;
    }
    const double det = h00 * h11 - h01 * h01;
    if (!std::isfinite(det) || det <= 1e-12) return false;
    const double inv_det = 1.0 / det;
    const double h00_inv = h11 * inv_det;
    const double h01_inv = -h01 * inv_det;
    const double h11_inv = h00 * inv_det;

    // 2. Exact pixel-centered scaling from canonical 640x480 -> live_w x live_h.
    const double sx = static_cast<double>(live_w) / static_cast<double>(canon_w);
    const double sy = static_cast<double>(live_h) / static_cast<double>(canon_h);
    const double inv_sx = 1.0 / sx;
    const double inv_sy = 1.0 / sy;
    const double u_live0 = (static_cast<double>(u_canon) + 0.5) * sx - 0.5;
    const double v_live0 = (static_cast<double>(v_canon) + 0.5) * sy - 0.5;

    auto withinCanonShift = [&](double ul, double vl, double max_shift) -> bool {
      const double du_c = (ul - u_live0) * inv_sx;
      const double dv_c = (vl - v_live0) * inv_sy;
      return (du_c * du_c + dv_c * dv_c) <= (max_shift * max_shift);
    };

    // Fast 37-tap bilinear evaluator on live_luma (shared fractional weights across all 37 taps).
    auto evalLive = [&](double cx, double cy, double W0_out[kZnccTplN], double &zncc_out) -> bool {
      if (!std::isfinite(cx) || !std::isfinite(cy)) return false;
      const int ix = static_cast<int>(std::floor(cx));
      const int iy = static_cast<int>(std::floor(cy));
      if (ix < 3 || ix > live_w - 5 || iy < 3 || iy > live_h - 5) return false;
      const double fx = cx - static_cast<double>(ix);
      const double fy = cy - static_cast<double>(iy);
      const double w00 = (1.0 - fx) * (1.0 - fy);
      const double w10 = fx * (1.0 - fy);
      const double w01 = (1.0 - fx) * fy;
      const double w11 = fx * fy;

      double W[kZnccTplN];
      double sum_W = 0.0;
      const uint8_t *base = live_luma + static_cast<size_t>(iy) * static_cast<size_t>(live_stride) + ix;
      for (int k = 0; k < kZnccTplN; ++k) {
        const uint8_t *p = base + static_cast<ptrdiff_t>(kDy[k]) * live_stride + kDx[k];
        const double val = w00 * static_cast<double>(p[0]) +
                           w10 * static_cast<double>(p[1]) +
                           w01 * static_cast<double>(p[live_stride]) +
                           w11 * static_cast<double>(p[live_stride + 1]);
        W[k] = val;
        sum_W += val;
      }
      const double mean_W = sum_W * kInvN;
      double norm2_W = 0.0;
      for (int k = 0; k < kZnccTplN; ++k) {
        const double d = W[k] - mean_W;
        norm2_W += d * d;
      }
      if (!std::isfinite(norm2_W) || norm2_W < kMinNorm2) return false;
      const double inv_norm_W = 1.0 / std::sqrt(norm2_W);
      double dot = 0.0;
      for (int k = 0; k < kZnccTplN; ++k) {
        const double wn = (W[k] - mean_W) * inv_norm_W;
        W0_out[k] = wn;
        dot += wn * T0[k];
      }
      if (!std::isfinite(dot)) return false;
      zncc_out = dot;
      return true;
    };

    // Integer-only 37-tap evaluator for coarse search (zero bilinear overhead).
    auto evalLiveInt = [&](int ix, int iy, double &zncc_out) -> bool {
      if (ix < 3 || ix > live_w - 4 || iy < 3 || iy > live_h - 4) return false;
      double W[kZnccTplN];
      int sum_W = 0;
      const uint8_t *base = live_luma + static_cast<size_t>(iy) * static_cast<size_t>(live_stride) + ix;
      for (int k = 0; k < kZnccTplN; ++k) {
        const int v = static_cast<int>(base[static_cast<ptrdiff_t>(kDy[k]) * live_stride + kDx[k]]);
        W[k] = static_cast<double>(v);
        sum_W += v;
      }
      const double mean_W = static_cast<double>(sum_W) * kInvN;
      double norm2_W = 0.0;
      for (int k = 0; k < kZnccTplN; ++k) {
        const double d = W[k] - mean_W;
        norm2_W += d * d;
      }
      if (!std::isfinite(norm2_W) || norm2_W < kMinNorm2) return false;
      const double inv_norm_W = 1.0 / std::sqrt(norm2_W);
      double dot = 0.0;
      for (int k = 0; k < kZnccTplN; ++k) {
        dot += ((W[k] - mean_W) * inv_norm_W) * T0[k];
      }
      if (!std::isfinite(dot)) return false;
      zncc_out = dot;
      return true;
    };

    // 3. Coarse integer search (±2 px, scaled if live_luma is hi-res).
    double cur_W0[kZnccTplN];
    double cur_u = u_live0;
    double cur_v = v_live0;
    double cur_z = -2.0;
    bool have_cur = evalLive(u_live0, v_live0, cur_W0, cur_z);

    const int iu0 = static_cast<int>(std::lround(u_live0));
    const int iv0 = static_cast<int>(std::lround(v_live0));
    int best_iu = iu0;
    int best_iv = iv0;
    double best_int_z = have_cur ? cur_z : -2.0;
    bool found_better_int = false;

    auto probeInt = [&](int tx, int ty) {
      if (!withinCanonShift(static_cast<double>(tx), static_cast<double>(ty),
                            kZnccMaxShiftCanonPx + 0.5)) {
        return;
      }
      double zc = -2.0;
      if (evalLiveInt(tx, ty, zc) && zc > best_int_z) {
        best_int_z = zc;
        best_iu = tx;
        best_iv = ty;
        found_better_int = true;
      }
    };

    // Exact ±2 px coarse integer search around raw RaCo coordinate.
    for (int dy = -2; dy <= 2; ++dy) {
      for (int dx = -2; dx <= 2; ++dx) {
        probeInt(iu0 + dx, iv0 + dy);
      }
    }
    // Also probe exact ±2 px around PoseLib-projected landmark center (crucial at 1920x1440 where
    // 1.5 canonical px raw RaCo error is 4.5 live px while PoseLib projection is within ~0.5 live px).
    if (has_proj_hint && std::isfinite(u_proj_canon) && std::isfinite(v_proj_canon)) {
      const double u_proj_live = (static_cast<double>(u_proj_canon) + 0.5) * sx - 0.5;
      const double v_proj_live = (static_cast<double>(v_proj_canon) + 0.5) * sy - 0.5;
      const int iup = static_cast<int>(std::lround(u_proj_live));
      const int ivp = static_cast<int>(std::lround(v_proj_live));
      if (std::abs(iup - iu0) > 0 || std::abs(ivp - iv0) > 0) {
        for (int dy = -2; dy <= 2; ++dy) {
          for (int dx = -2; dx <= 2; ++dx) {
            probeInt(iup + dx, ivp + dy);
          }
        }
      }
    }

    if (found_better_int) {
      double int_W0[kZnccTplN];
      double int_z = -2.0;
      if (evalLive(static_cast<double>(best_iu), static_cast<double>(best_iv), int_W0, int_z) &&
          (!have_cur || int_z > cur_z)) {
        cur_u = static_cast<double>(best_iu);
        cur_v = static_cast<double>(best_iv);
        cur_z = int_z;
        std::memcpy(cur_W0, int_W0, sizeof(cur_W0));
        have_cur = true;
      }
    }
    if (!have_cur) return false;

    // 4. 5-iteration inverse-compositional Gauss-Newton sub-pixel polish.
    double cand_W0[kZnccTplN];
    for (int iter = 0; iter < 5; ++iter) {
      double b0 = 0.0, b1 = 0.0;
      for (int k = 0; k < kZnccTplN; ++k) {
        const double r = cur_W0[k] - T0[k];
        b0 += gx[k] * r;
        b1 += gy[k] * r;
      }
      double du = -(h00_inv * b0 + h01_inv * b1);
      double dv = -(h01_inv * b0 + h11_inv * b1);
      if (!std::isfinite(du) || !std::isfinite(dv)) break;
      const double step = std::hypot(du, dv);
      if (step < 0.005) break;
      if (step > 0.75) {
        const double s = 0.75 / step;
        du *= s;
        dv *= s;
      }

      bool improved = false;
      for (int ls = 0; ls < 2; ++ls) {
        const double alpha = (ls == 0) ? 1.0 : 0.5;
        const double cu = cur_u + alpha * du;
        const double cv = cur_v + alpha * dv;
        if (!withinCanonShift(cu, cv, kZnccMaxShiftCanonPx + 0.25)) continue;
        double cz = -2.0;
        if (evalLive(cu, cv, cand_W0, cz) && cz > cur_z) {
          cur_u = cu;
          cur_v = cv;
          cur_z = cz;
          std::memcpy(cur_W0, cand_W0, sizeof(cur_W0));
          improved = true;
          break;
        }
      }
      if (!improved) break;
    }

    const double ref_u = (cur_u + 0.5) * inv_sx - 0.5;
    const double ref_v = (cur_v + 0.5) * inv_sy - 0.5;
    if (!std::isfinite(ref_u) || !std::isfinite(ref_v) ||
        ref_u < 0.0 || ref_u >= static_cast<double>(canon_w) ||
        ref_v < 0.0 || ref_v >= static_cast<double>(canon_h)) {
      return false;
    }
    const double shift_canon = std::hypot(ref_u - static_cast<double>(u_canon),
                                          ref_v - static_cast<double>(v_canon));
    if (cur_z < kZnccMinScore || shift_canon > kZnccMaxShiftCanonPx) {
      return false;
    }
    out_u_canon = ref_u;
    out_v_canon = ref_v;
    out_zncc = cur_z;
    return true;
  }

  void applyRunningAvgRefinement(
      Landmark &lm,
      uint32_t idx,
      const IngestCandidate &c,
      const float *norm_desc,
      const Eigen::Vector3f &vd) {
    if (lm.from_ba || lm.frozen || lm.pos_refine_count >= kMaxPosRefinements) return;
    const double n_prev = static_cast<double>(1u + lm.pos_refine_count);
    const Eigen::Vector3d p_avg = (lm.p_w * n_prev + c.p_w) / (n_prev + 1.0);
    if (!p_avg.allFinite()) return;
    const int64_t old_key = cellKey(lm.p_w);
    const int64_t new_key = cellKey(p_avg);
    lm.p_w = p_avg;
    pos_f_[idx] = p_avg.cast<float>();
    lm.pos_refine_count = static_cast<uint8_t>(lm.pos_refine_count + 1u);
    if (c.quality_score > lm.quality_score) {
      lm.quality_score = c.quality_score;
      std::memcpy(lm.desc, norm_desc, sizeof(lm.desc));
      lm.cov_xx = sanitizeCovDiag(c.cov_xx);
      lm.cov_xy = sanitizeCovOff(c.cov_xy);
      lm.cov_yy = sanitizeCovDiag(c.cov_yy);
      if (c.has_patch) {
        std::memcpy(lm.patch15, c.patch15, sizeof(lm.patch15));
        lm.has_patch = true;
      }
    } else if (!lm.has_patch && c.has_patch) {
      std::memcpy(lm.patch15, c.patch15, sizeof(lm.patch15));
      lm.has_patch = true;
    }
    addViewDir(lm, vd);
    if (old_key != new_key) {
      moveDedupCell(idx, old_key, new_key);
    }
    if (lm.pos_refine_count >= kMaxPosRefinements) {
      lm.frozen = true;
    }
  }

  static float sanitizeCovDiag(float v) {
    return (std::isfinite(v) && v > 0.05f && v < 100.0f) ? v : 1.0f;
  }
  static float sanitizeCovOff(float v) {
    return (std::isfinite(v) && std::fabs(v) < 50.0f) ? v : 0.0f;
  }

  static bool normalizeDesc64(const float *src, float *dst) {
    float s2 = 0.0f;
    for (int i = 0; i < kDescDim; ++i) {
      const float v = src[i];
      if (!std::isfinite(v)) return false;
      s2 += v * v;
    }
    if (s2 < 1e-8f) return false;
    const float inv = 1.0f / std::sqrt(s2);
    for (int i = 0; i < kDescDim; ++i) dst[i] = src[i] * inv;
    return true;
  }

  static float dot64(const float *a, const float *b) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < kDescDim; i += 8) {
      acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
      acc1 = vmlaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float sum = 0.0f;
    for (int i = 0; i < kDescDim; ++i) sum += a[i] * b[i];
    return sum;
#endif
  }

  static int64_t packCell(int ix, int iy, int iz) {
    const uint64_t ux = static_cast<uint64_t>(ix + 524288) & 0xFFFFFu;
    const uint64_t uy = static_cast<uint64_t>(iy + 524288) & 0xFFFFFu;
    const uint64_t uz = static_cast<uint64_t>(iz + 524288) & 0xFFFFFu;
    return static_cast<int64_t>((ux << 40) | (uy << 20) | uz);
  }

  static int64_t cellKey(const Eigen::Vector3d &p) {
    const int ix = static_cast<int>(std::floor(p.x() / kDedupCellM));
    const int iy = static_cast<int>(std::floor(p.y() / kDedupCellM));
    const int iz = static_cast<int>(std::floor(p.z() / kDedupCellM));
    return packCell(ix, iy, iz);
  }

  void moveDedupCell(uint32_t idx, int64_t old_key, int64_t new_key) {
    auto it = dedup_grid_.find(old_key);
    if (it != dedup_grid_.end()) {
      auto &vec = it->second;
      for (size_t i = 0; i < vec.size(); ++i) {
        if (vec[i] == idx) {
          vec[i] = vec.back();
          vec.pop_back();
          break;
        }
      }
      if (vec.empty()) dedup_grid_.erase(it);
    }
    dedup_grid_[new_key].push_back(idx);
  }

  int findDuplicate(const Eigen::Vector3d &p_w, const float *norm_desc) const {
    const int ix0 = static_cast<int>(std::floor(p_w.x() / kDedupCellM));
    const int iy0 = static_cast<int>(std::floor(p_w.y() / kDedupCellM));
    const int iz0 = static_cast<int>(std::floor(p_w.z() / kDedupCellM));
    int best_idx = -1;
    float best_sim = kDedupDescCos;
    double best_d2 = kDedupDist2M + 1.0;
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          auto it = dedup_grid_.find(packCell(ix0 + dx, iy0 + dy, iz0 + dz));
          if (it == dedup_grid_.end()) continue;
          for (uint32_t idx : it->second) {
            const auto &lm = landmarks_[idx];
            const double d2 = (lm.p_w - p_w).squaredNorm();
            if (d2 > kDedupDist2M) continue;
            const float sim = dot64(norm_desc, lm.desc);
            if (sim < kDedupDescCos) continue;
            if (best_idx < 0 || sim > best_sim + 1e-4f ||
                (std::fabs(sim - best_sim) <= 1e-4f && d2 < best_d2)) {
              best_sim = sim;
              best_d2 = d2;
              best_idx = static_cast<int>(idx);
            }
          }
        }
      }
    }
    return best_idx;
  }

  static void addViewDir(Landmark &lm, const Eigen::Vector3f &vd) {
    if (lm.num_views == 0) {
      lm.view_dirs[0] = vd;
      lm.num_views = 1;
      return;
    }
    if (lm.num_views >= 4) return;
    for (uint8_t vi = 0; vi < lm.num_views; ++vi) {
      if (lm.view_dirs[vi].dot(vd) >= 0.90f) return;  // < ~26 deg from existing view
    }
    lm.view_dirs[lm.num_views++] = vd;
  }

  void publishTelemetrySnapshot() {
    Telemetry t;
    const bool strict_box_3d = isGlobalObjectBox3DActive();
    const size_t n_lm = landmarks_.size();
    int total_vis = 0, frozen = 0, in_r = 0, from_ba = 0;
    for (const auto &lm : landmarks_) {
      if (strict_box_3d && !lm.in_roi && !lm.from_ba) continue;
      ++total_vis;
      if (lm.frozen) ++frozen;
      if (lm.in_roi) ++in_r;
      if (lm.from_ba) ++from_ba;
    }
    t.total_landmarks = total_vis;
    t.frozen_landmarks = frozen;
    t.roi_landmarks = in_r;
    t.ba_landmarks = from_ba;
    t.ba_locked = ba_locked_;
    t.match_calls = match_calls_;
    t.total_hits = total_hits_;
    t.lg_fallback_calls = lg_fallback_calls_;
    t.lg_fallback_hits = lg_fallback_hits_;
    t.last_inliers = last_inliers_;
    t.last_emitted = last_emitted_;
    t.avg_match_ms = avg_match_ms_;
    t.rej_proj = rej_proj_;
    t.rej_mnn = rej_mnn_;
    t.rej_ransac = rej_ransac_;
    t.rej_inliers = rej_inliers_;
    t.rej_ratio = rej_ratio_;
    t.rej_reproj = rej_reproj_;
    t.rej_span = rej_span_;
    t.rej_gravity = rej_gravity_;
    t.rej_jump = rej_jump_;
    t.rej_other = rej_other_;

    // Pack prioritized render snapshot [wx, wy, wz, flags] (up to kMaxRenderPoints).
    const size_t cap = std::min(static_cast<size_t>(total_vis), static_cast<size_t>(kMaxRenderPoints));
    std::vector<float> snap;
    snap.reserve(cap * 4);
    auto appendBucket = [&](int want_tier) {
      for (size_t i = 0; i < n_lm && snap.size() < cap * 4; ++i) {
        const auto &lm = landmarks_[i];
        if (strict_box_3d && !lm.in_roi && !lm.from_ba) continue;
        const bool relocked = (lm.last_matched_ts > 0.0 && last_ts_ > 0.0 &&
                               (last_ts_ - lm.last_matched_ts) <= kRelockHighlightSec);
        const int tier = relocked ? 0
                         : (lm.from_ba && lm.in_roi) ? 1
                         : (lm.in_roi && lm.frozen) ? 2
                         : (lm.from_ba) ? 3
                         : (lm.in_roi) ? 4
                         : 5;
        if (tier != want_tier) continue;
        const uint8_t flags = static_cast<uint8_t>(
            (lm.frozen ? kRenderFlagFrozen : 0u) |
            (lm.in_roi ? kRenderFlagInRoi : 0u) |
            (relocked ? kRenderFlagRelocked : 0u) |
            (lm.from_ba ? kRenderFlagBaLocked : 0u));
        const Eigen::Vector3f &pf = pos_f_[i];
        snap.push_back(pf.x());
        snap.push_back(pf.y());
        snap.push_back(pf.z());
        snap.push_back(static_cast<float>(flags));
      }
    };
    if (static_cast<size_t>(total_vis) <= cap) {
      for (size_t i = 0; i < n_lm; ++i) {
        const auto &lm = landmarks_[i];
        if (strict_box_3d && !lm.in_roi && !lm.from_ba) continue;
        const bool relocked = (lm.last_matched_ts > 0.0 && last_ts_ > 0.0 &&
                               (last_ts_ - lm.last_matched_ts) <= kRelockHighlightSec);
        const uint8_t flags = static_cast<uint8_t>(
            (lm.frozen ? kRenderFlagFrozen : 0u) |
            (lm.in_roi ? kRenderFlagInRoi : 0u) |
            (relocked ? kRenderFlagRelocked : 0u) |
            (lm.from_ba ? kRenderFlagBaLocked : 0u));
        const Eigen::Vector3f &pf = pos_f_[i];
        snap.push_back(pf.x());
        snap.push_back(pf.y());
        snap.push_back(pf.z());
        snap.push_back(static_cast<float>(flags));
      }
    } else {
      for (int tier = 0; tier <= 5 && snap.size() < cap * 4; ++tier) {
        appendBucket(tier);
      }
    }

    std::lock_guard<std::mutex> lk(tel_mtx_);
    tel_snapshot_ = t;
    render_snapshot_.swap(snap);
  }

  void recordMatchTime(const std::chrono::steady_clock::time_point &t0, MatchStats &st) {
    st.match_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++match_calls_;
    const double a = (match_calls_ <= 1) ? 1.0 : 0.15;
    avg_match_ms_ += a * (st.match_ms - avg_match_ms_);
    if (!st.accepted && st.reject_reason && st.reject_reason[0] != '\0') {
      if (std::strcmp(st.reject_reason, "proj") == 0) ++rej_proj_;
      else if (std::strcmp(st.reject_reason, "mnn") == 0) ++rej_mnn_;
      else if (std::strcmp(st.reject_reason, "ransac") == 0) ++rej_ransac_;
      else if (std::strcmp(st.reject_reason, "inliers") == 0) ++rej_inliers_;
      else if (std::strcmp(st.reject_reason, "ratio") == 0) ++rej_ratio_;
      else if (std::strcmp(st.reject_reason, "reproj") == 0) ++rej_reproj_;
      else if (std::strcmp(st.reject_reason, "span") == 0) ++rej_span_;
      else if (std::strcmp(st.reject_reason, "gravity") == 0) ++rej_gravity_;
      else if (std::strcmp(st.reject_reason, "jump") == 0) ++rej_jump_;
      else ++rej_other_;
    }
    publishTelemetrySnapshot();
  }

  mutable std::mutex map_mtx_;
  std::vector<Landmark> landmarks_;
  std::vector<Eigen::Vector3f> pos_f_;
  std::unordered_map<int64_t, std::vector<uint32_t>> dedup_grid_;
  std::unordered_map<int, uint32_t> fid_to_idx_;
  double first_ingest_ts_ = -1.0;
  double last_ts_ = -1.0;
  double last_hit_ts_ = -1e9;
  double last_lg_fallback_ts_ = -1e9;
  uint32_t epoch_ = 1;
  bool ba_locked_ = false;
  int ba_landmarks_ = 0;
  std::atomic<bool> ba_locked_atomic_{false};
  int total_hits_ = 0;
  int lg_fallback_calls_ = 0;
  int lg_fallback_hits_ = 0;
  int last_inliers_ = 0;
  int last_emitted_ = 0;
  double avg_match_ms_ = 0.0;
  int match_calls_ = 0;
  int rej_proj_ = 0, rej_mnn_ = 0, rej_ransac_ = 0, rej_inliers_ = 0, rej_ratio_ = 0;
  int rej_reproj_ = 0, rej_span_ = 0, rej_gravity_ = 0, rej_jump_ = 0, rej_other_ = 0;
  mutable std::mutex tel_mtx_;
  Telemetry tel_snapshot_;
  std::vector<float> render_snapshot_;
};

} // namespace supervins
