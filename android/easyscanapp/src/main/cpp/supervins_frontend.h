#pragma once

#include <atomic>
#include <cmath>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core/core.hpp>

namespace supervins {

/// Calibrated pinhole + Brown-Conrady (radtan) camera model for 640x480 VIO frames.
struct CameraModel {
  double fx = 432.0;
  double fy = 432.0;
  double cx = 320.0;
  double cy = 240.0;
  double k1 = 0.0;
  double k2 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
  int width = 640;
  int height = 480;

  /// Returns a copy compensated for per-frame autofocus breathing & VCM principal-point shift.
  CameraModel withFocusCorrection(double fx_sc, double fy_sc, double dcx, double dcy) const {
    CameraModel c = *this;
    if (std::isfinite(fx_sc) && fx_sc >= 0.90 && fx_sc <= 1.10) c.fx *= fx_sc;
    if (std::isfinite(fy_sc) && fy_sc >= 0.90 && fy_sc <= 1.10) c.fy *= fy_sc;
    if (std::isfinite(dcx) && std::fabs(dcx) <= 20.0) c.cx += dcx;
    if (std::isfinite(dcy) && std::fabs(dcy) <= 20.0) c.cy += dcy;
    return c;
  }

  /// Iterative Brown-Conrady undistortion: distorted pixel (u, v) -> normalized plane (x, y).
  Eigen::Vector2d undistort(double u, double v) const {
    const double x0 = (u - cx) / fx;
    const double y0 = (v - cy) / fy;
    if (k1 == 0.0 && k2 == 0.0 && p1 == 0.0 && p2 == 0.0) {
      return Eigen::Vector2d(x0, y0);
    }
    double x = x0;
    double y = y0;
    for (int iter = 0; iter < 12; ++iter) {
      const double r2 = x * x + y * y;
      if (r2 > 9.0) break;
      const double rad = 1.0 + r2 * (k1 + r2 * k2);
      const double dRad = k1 + 2.0 * r2 * k2;
      const double fxv = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - x0;
      const double fyv = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - y0;
      if (fxv * fxv + fyv * fyv < 1e-20) break;
      const double j00 = rad + 2.0 * x * x * dRad + 2.0 * p1 * y + 6.0 * p2 * x;
      const double j01 = 2.0 * x * y * dRad + 2.0 * p1 * x + 2.0 * p2 * y;
      const double j11 = rad + 2.0 * y * y * dRad + 2.0 * p2 * x + 6.0 * p1 * y;
      const double det = j00 * j11 - j01 * j01;
      if (std::fabs(det) < 1e-12 || !std::isfinite(det)) break;
      x -= (j11 * fxv - j01 * fyv) / det;
      y -= (-j01 * fxv + j00 * fyv) / det;
    }
    return Eigen::Vector2d(x, y);
  }

  /// Forward Brown-Conrady projection: camera-frame 3D point -> distorted pixel (u, v).
  bool project(const Eigen::Vector3d &p_cam, cv::Point2f &out) const {
    if (!p_cam.allFinite() || p_cam.z() <= 0.05) return false;
    const double x = p_cam.x() / p_cam.z();
    const double y = p_cam.y() / p_cam.z();
    const double r2 = x * x + y * y;
    if (!std::isfinite(r2) || r2 > 4.0) return false;
    const double rad = 1.0 + r2 * (k1 + r2 * k2);
    const double xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    const double yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    const double u = fx * xd + cx;
    const double v = fy * yd + cy;
    if (!std::isfinite(u) || !std::isfinite(v)) return false;
    out = cv::Point2f((float)u, (float)v);
    return true;
  }
};

using FeaturePacket = std::map<int, std::vector<std::pair<int, Eigen::Matrix<double, 10, 1>>>>;

/// Compacted detections warped from an async `vio-npu` anchor timestamp `det_timestamp` onto the
/// live `timestamp` frame at full 1920x1440 `stereo0` sub-pixel accuracy.
struct WarpedDetectionsOut {
  std::vector<float> kp_xy;
  std::vector<float> desc;
  std::vector<float> cov;
  int count = 0;
};

/// SuperVINS front-end tracker:
///  - Spatially spaced RaCo-C / XFeat detections (min_dist px, laser-band masked)
///  - LightGlue NPU frame-to-frame matching (with optional KLT fallback)
///  - SuperVINS 3D landmark prediction gating
///  - Sub-pixel PyrLK refinement (preserving LightGlue matches when PyrLK rejects)
///  - PoseLib v2.0.5 5-pt Essential LO-RANSAC + Cauchy refinement (with 4-pt Homography fallback)
///  - Exact Brown-Conrady undistortion + normalized velocity + optional 2x2 RaCo-C spatial covariance
class SuperVinsFrontend {
public:
  void reset(const CameraModel &cam);

  /// Apply per-frame focus-breathing + VCM principal-point shift to cam0 (no-op when identity).
  void setFrameCameraCorrection(double fx_sc, double fy_sc, double dcx, double dcy) {
    cam_ = base_cam_.withFocusCorrection(fx_sc, fy_sc, dcx, dcy);
  }
  const CameraModel &baseCamera() const { return base_cam_; }
  const CameraModel &activeCamera() const { return cam_; }

  /// Unifies cam0 temporal PyrLK onto the stereo-rectified `stereo0` pyramid (eliminating the
  /// redundant 3rd `mono` 1920x1440 pyramid when stereo is active). Preserved across `reset(cam)`.
  void setRectifiedCam0(
      int pyr_w, int pyr_h,
      double rect_fx, double rect_fy, double rect_cx, double rect_cy,
      const Eigen::Matrix3d &R_r0_c0,
      int lk_win,
      const cv::Mat &map_xy,
      const cv::Mat &map_interp) {
    rect_cam0_.enabled = (pyr_w >= 64 && pyr_h >= 64 && rect_fx > 10.0 && rect_fy > 10.0 && R_r0_c0.allFinite());
    rect_cam0_.pyr_w = pyr_w;
    rect_cam0_.pyr_h = pyr_h;
    rect_cam0_.rect_fx = rect_fx;
    rect_cam0_.rect_fy = rect_fy;
    rect_cam0_.rect_cx = rect_cx;
    rect_cam0_.rect_cy = rect_cy;
    rect_cam0_.R_r0_c0 = R_r0_c0;
    rect_cam0_.R_c0_r0 = R_r0_c0.transpose();
    rect_cam0_.lk_win = std::max(15, lk_win);
    rect_cam0_.map_xy = map_xy;
    rect_cam0_.map_interp = map_interp;
    prev_pyr_.clear();
    saved_det_pyr_.clear();
    saved_det_ts_ = -1.0;
  }
  void clearRectifiedCam0() {
    rect_cam0_ = RectCam0Config{};
    prev_pyr_.clear();
    saved_det_pyr_.clear();
    saved_det_ts_ = -1.0;
  }
  bool hasRectifiedCam0() const { return rect_cam0_.enabled; }

  /// Marks the camera timestamp whose `stereo0` pyramid slab should be retained (zero-copy shallow
  /// ref) so async `vio-npu` detections (`RaCo` + `XFeatDesc`) can be forward-tracked to `T_cur`.
  void markDetAnchorTimestamp(double anchor_ts) {
    det_anchor_ts_.store(anchor_ts, std::memory_order_release);
  }

  /// Process one camera frame and emit SuperVINS feature observations with normalized velocities
  /// and optional 2x2 spatial covariances [sxx, sxy, syy] in canonical 640x480 px^2.
  /// `gray` may be 960x720 (native high-res PyrLK refinement) or 640x480; keypoints are mapped
  /// with exact pixel-centered scaling so sub-pixel PyrLK runs at `gray`'s full resolution.
  FeaturePacket trackFrame(
      double timestamp,
      const cv::Mat &gray,
      const float *kp_xy,
      const float *desc,
      int n_det,
      const std::map<int, Eigen::Vector3d> &predicted_pts_cam,
      const float *kp_cov = nullptr,
      const std::function<bool(std::vector<cv::Mat> &)> &await_cam0_pyr = {},
      const Eigen::Vector3d *omega_cam0 = nullptr,
      const Eigen::Vector3d *vel_cam0 = nullptr,
      double med_depth_m = 0.45,
      const Eigen::Matrix3d *dR_cam0_from_prev = nullptr,
      const Eigen::Vector3d *dt_cam0_from_prev = nullptr,
      double det_timestamp = -1.0,
      const Eigen::Matrix3d *dR_cur_from_det = nullptr,
      const Eigen::Vector3d *dt_cur_from_det = nullptr,
      WarpedDetectionsOut *warped_det_out = nullptr);

  int lastTrackedCount() const { return last_tracked_; }
  int lastTotalCount() const { return last_total_; }
  int lastObjCount() const { return last_obj_count_; }
  int lastDemoted3DCount() const { return last_demoted_3d_; }
  int lastLgMatches() const { return last_lg_matches_; }
  double lastLgMs() const { return last_lg_ms_; }
  const std::vector<int> &prevIds() const { return prev_ids_; }
  const std::vector<int> &prevAge() const { return prev_age_; }
  const std::vector<cv::Point2f> &prevKp() const { return prev_kp_; }
  const std::vector<Eigen::Vector2d> &prevUn() const { return prev_un_; }
  const std::vector<std::vector<float>> &prevDesc() const { return prev_desc_; }
  const std::vector<Eigen::Vector3f> &prevCov() const { return prev_cov_; }
  const CameraModel &currentCamera() const { return cam_; }

private:
  float historicalInlierRate() const {
    if (inlier_rate_hist_.empty()) return 0.90f;
    float sum = 0.0f;
    for (float r : inlier_rate_hist_) sum += r;
    return sum / static_cast<float>(inlier_rate_hist_.size());
  }

  struct RectCam0Config {
    bool enabled = false;
    int pyr_w = 0;
    int pyr_h = 0;
    double rect_fx = 0.0;
    double rect_fy = 0.0;
    double rect_cx = 0.0;
    double rect_cy = 0.0;
    Eigen::Matrix3d R_r0_c0 = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d R_c0_r0 = Eigen::Matrix3d::Identity();
    int lk_win = 21;
    cv::Mat map_xy;
    cv::Mat map_interp;
  } rect_cam0_;

  CameraModel base_cam_;
  CameraModel cam_;
  cv::Size prev_size_{0, 0};
  std::vector<cv::Mat> prev_pyr_;
  int prev_pyr_max_level_ = 0;
  int prev_pyr_win_ = 0;
  double prev_ts_ = -1.0;

  // Retained single pyramid slab for the in-flight async `vio-npu` detection frame (`T_det`).
  std::atomic<double> det_anchor_ts_{-1.0};
  cv::Size saved_det_size_{0, 0};
  std::vector<cv::Mat> saved_det_pyr_;
  int saved_det_max_level_ = 0;
  int saved_det_win_ = 0;
  double saved_det_ts_ = -1.0;
  int next_id_ = 1;
  std::deque<float> inlier_rate_hist_;
  static constexpr size_t kInlierHistWindow = 15;
  int log_counter_ = 0;
  int last_tracked_ = 0;
  int last_total_ = 0;
  int last_obj_count_ = 0;
  int last_demoted_3d_ = 0;
  int last_lg_matches_ = 0;
  double last_lg_ms_ = 0.0;

  std::vector<cv::Point2f> prev_kp_;
  std::vector<Eigen::Vector2d> prev_un_;
  std::vector<int> prev_ids_;
  std::vector<int> prev_age_;
  std::vector<std::vector<float>> prev_desc_;
  std::vector<Eigen::Vector3f> prev_cov_;
  // Feature IDs emitted into the previous Ceres FeaturePacket (sticky top-200 selection prevents
  // frame-gap discontinuities in FeatureManager while keeping all 300 tracks alive for LighterGlue).
  std::unordered_set<int> emitted_ids_;
};

void setLaserBand(float cx, float cy, float nx, float ny, float half_width, int on);
void setTrackCaps(int maxTracks, float minNewDist);
void setLightGlueEnabled(int enabled);
void setKltFallbackEnabled(int enabled);
void setRansacThresholdPx(float px);
void setReacqEnabled(int enabled);
bool wantsCam0SeedPyr();

}  // namespace supervins
