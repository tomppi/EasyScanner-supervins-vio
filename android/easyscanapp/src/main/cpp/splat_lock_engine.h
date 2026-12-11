#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>

namespace splatlock {

enum class LockState : int {
  IDLE = 0,
  LOADING = 1,
  SEARCHING = 2,
  LOCKED = 3,
  RELOCALIZING = 4,
  ERROR = 5,
};

struct CameraModel640 {
  double fx = 445.0;
  double fy = 445.0;
  double cx = 320.0;
  double cy = 240.0;
  double k1 = 0.0;
  double k2 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
};

struct KeyframePose {
  float c2w[16];     // row-major 4x4 camera-to-world in PLY metric world frame
  float k_norm[4];   // [fxN, fyN, cxN, cyN] (all <= 0 -> use live cam0 intrinsics)
};

struct LockStatus {
  int state = 0;           // LockState
  int gaussians = 0;
  int keyframes = 0;
  int inliers = 0;
  float reproj_px = 0.0f;
  float delta_mm = 0.0f;
  float delta_deg = 0.0f;
  float render_ms = 0.0f;
  float match_ms = 0.0f;
  int lock_count = 0;
  int using_vulkan = 0;
  int has_preview = 0;
  float ar_hole_pct = 0.0f;
  float ar_amber_pct = 0.0f;
  float lock_hz = 0.0f;
  int klt_mode = 0;
};

class SplatLockVulkan;

/**
 * Native 2-World Gaussian Splat <-> Live VIO Synchronization Engine.
 *
 * Loads a metric 3DGS .ply, pre-indexes RACO-C + XFeat landmarks from rendered splat keyframes
 * (Vulkan RGB+Depth+Alpha rasterizer with CPU fallback), and runs a dedicated async lock worker
 * thread (~4 Hz) that:
 *   1) Cold-start relocalizes live RACO-C frames against splat keyframes -> PoseLib PnP -> Stage-2
 *      Render-and-Match snap (~0.9 mm accuracy, 100% recall with zero pose prior).
 *   2) Continuously locks drifted VIO via Render-and-Match + RACO 2x2 covariance-weighted Huber
 *      Gauss-Newton SE(3) refinement, maintaining a smooth SE(3) alignment `T_splat_from_vio`.
 */
class SplatLockEngine {
 public:
  static constexpr int kW = 640;
  static constexpr int kH = 480;
  static constexpr int kLiveRgbW = 320;
  static constexpr int kLiveRgbH = 240;
  static constexpr int kPrevW = 640;
  static constexpr int kPrevH = 480;
  static constexpr int kMaxKp = 300;
  static constexpr int kDescDim = 64;

  explicit SplatLockEngine(const CameraModel640& cam);
  ~SplatLockEngine();

  SplatLockEngine(const SplatLockEngine&) = delete;
  SplatLockEngine& operator=(const SplatLockEngine&) = delete;

  void updateCameraModel(const CameraModel640& cam);

  // Begins async load of a 3DGS PLY + optional Real-Photo Sparse-SfM anchor sidecar (.sfmmap.bin)
  // + keyframe indexing and starts the lock worker thread.
  bool loadAsync(
      int64_t sp_handle,
      const std::string& ply_path,
      const std::vector<KeyframePose>& keyframes,
      const std::string& sfm_map_path = "");

  // Hot-swaps an updated PLY + appends newly added keyframes WITHOUT breaking the active SE(3) lock.
  bool hotSwapPlyAsync(
      const std::string& ply_path,
      const std::vector<KeyframePose>& new_keyframes);

  // Stops worker thread and frees all GPU/CPU splat buffers.
  void clear();

  // Synchronously invalidates any LOCKED alignment, clears queued Ceres splat observations,
  // and drops stale pending frames on SuperVINS reboot so post-reboot poses never inherit
  // pre-reboot T_sv_active / cw_drift.
  void onVioReboot(uint32_t new_epoch);

  // Non-blocking submission of the latest live VIO frame's raw pose, RACO-C features, and optional 640x480 gray image.
  void submitLiveFrame(
      double ts,
      uint32_t vio_epoch,
      const Eigen::Matrix3d& R_WC_raw,
      const Eigen::Vector3d& p_CinW_raw,
      const float* kps_xy,
      const float* descs_64,
      const float* covs_3,
      int n_kp,
      const uint8_t* gray640 = nullptr);

  // Non-blocking submission of downscaled 320x240 live camera RGB for AR Diff & laser subtraction.
  void submitLiveRgb320(const uint8_t* rgb320x240);

  // Non-blocking update of the live red laser stripe exclusion mask in raw 640x480 cam0 coords.
  // Excludes laser stripe pixels from Virtual-Eye KLT seeding, photometric gain/bias, and tracking.
  void setLaserMask(
      const float* pts640_xy,
      int n_pts,
      float band_cx,
      float band_cy,
      float band_nx,
      float band_ny,
      float band_hw,
      bool band_on);

  // Fast lock-free/low-overhead query for computePoseAndTwistAtFrame().
  // Returns true when loading, searching, locked, or relocalizing.
  bool isActive() const {
    const int s = state_.load(std::memory_order_acquire);
    return s == static_cast<int>(LockState::LOADING) ||
           s == static_cast<int>(LockState::SEARCHING) ||
           s == static_cast<int>(LockState::LOCKED) ||
           s == static_cast<int>(LockState::RELOCALIZING);
  }

  // True only when actively locked to the splat/SfM world (not searching or coasting in relocalize).
  bool isLocked() const {
    return state_.load(std::memory_order_acquire) == static_cast<int>(LockState::LOCKED);
  }

  // Toggle Tier-2 locked periodic Real-Photo SfM (1.5 s) and KLT-miss LightGlue re-locking.
  // When false, 2-World stays on pure 640x480 Virtual-Eye KLT after initial cold-start lock.
  void setPeriodicRelockEnabled(bool enabled) {
    periodic_relock_enabled_.store(enabled, std::memory_order_release);
  }
  bool isPeriodicRelockEnabled() const {
    return periodic_relock_enabled_.load(std::memory_order_acquire);
  }

  struct AlignmentState {
    bool has_alignment = false;
    bool is_locked = false;
    Eigen::Matrix3d R_sv_active = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_sv_active = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_sv_base = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_sv_base = Eigen::Vector3d::Zero();
    double cw_yaw = 0.0;
    Eigen::Vector3d cw_t = Eigen::Vector3d::Zero();
  };

  bool getAlignmentTransform(Eigen::Matrix3d& R_sv, Eigen::Vector3d& t_sv) const;
  bool getBaseAlignmentTransform(Eigen::Matrix3d& R_sv_base, Eigen::Vector3d& t_sv_base) const;
  AlignmentState getAlignmentState() const;
  LockStatus getStatus() const;

  // Cross-World Loop Closure event: fired when real-world VIO drifted during an unseen dropout
  // or rapid motion and then re-locked to the solid virtual splat world. Carries the exact 4-DoF
  // drift (cw_yaw, cw_t) in the frozen base W_vio frame so VioLoopCloser can close the entire
  // drifted real-world segment onto the virtual world with zero seam.
  struct CrossWorldLoopEvent {
    double ts = 0.0;
    Eigen::Matrix3d R_WC_raw = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_CinW_raw = Eigen::Vector3d::Zero();
    double cw_yaw = 0.0;
    Eigen::Vector3d cw_t = Eigen::Vector3d::Zero();
    double shift_mm = 0.0;
    double yaw_deg = 0.0;
    double grav_err_deg = 0.0;
    int inliers = 0;
    float reproj_px = 0.0f;
    uint8_t source_kind = 0;  // 0 = Splat LG, 1 = 640x480 KLT, 2 = Real-Photo SfM
  };
  using CrossWorldLoopCallback = std::function<void(const CrossWorldLoopEvent&)>;
  void setCrossWorldLoopCallback(CrossWorldLoopCallback cb);

  // Called whenever a 6-DoF base re-anchor overwrites an existing T_sv_base (incompatible world
  // frame) so VioLoopCloser resets instead of mixing anchors across incompatible base frames.
  using BaseReanchorCallback = std::function<void()>;
  void setBaseReanchorCallback(BaseReanchorCallback cb);

  // Tightly-coupled Ceres observation batch: PoseLib-verified 2D-3D correspondences mapped into
  // SuperVINS's gravity-aligned world frame W_vio via the frozen rigid anchor T_sv_anchor^{-1}.
  struct TightObs {
    Eigen::Vector3d p_w_vio = Eigen::Vector3d::Zero();
    Eigen::Vector2d uv_norm = Eigen::Vector2d::Zero();
    float cov_xx = 1.0f;
    float cov_xy = 0.0f;
    float cov_yy = 1.0f;
  };
  struct TightObsBatch {
    double ts = 0.0;
    uint32_t anchor_epoch = 0;
    bool is_klt = true;
    uint8_t source_kind = 1;  // 0 = Splat LG, 1 = Splat 640x480 KLT, 2 = Real-Photo Sparse-SfM
    float reproj_px = 0.0f;
    std::vector<TightObs> obs;
  };
  using TightObsCallback = std::function<void(TightObsBatch&&)>;
  using ClearObsCallback = std::function<void()>;
  void setTightCouplingCallbacks(TightObsCallback on_obs, ClearObsCallback on_clear);

  // Copies latest 320x240 RGBA overlay: mode=0 -> rendered splat Ghost, mode=1 -> AR Diff (laser+holes+gaps).
  bool copyPreviewRgba(uint8_t* out_rgba, int w, int h, int mode) const;

  // Filters live triangulated LASER_CAM points (mm) against the locked splat's metric depth & alpha buffers:
  // rejects gross multi-path reflections > max_depth_err_mm off solid splat surfaces (alpha >= 0.72),
  // while keeping 100% of points on the surface and inside uncovered splat holes (alpha < 0.72).
  // out_stats4 = [kept, rejected, hole_pts, median_surface_delta_mm].
  bool filterLaserPoints(
      const double c2w_live_16[16],
      const float* pts_cam_mm,
      int count,
      float max_depth_err_mm,
      uint8_t* out_keep_mask,
      float out_stats4[4]) const;

  // Copies up to max_pts subsampled opaque Gaussian positions (x, y, z) in metric meters.
  int copySplatPoints(float* out_xyz, int max_pts) const;

 private:
  struct SplatScene {
    int G = 0;
    int sh_degree = 0;
    int d_sh = 1;
    std::vector<float> means;      // [G * 3]
    std::vector<float> cov9;       // [G * 9]
    std::vector<float> opacities;  // [G]
    std::vector<float> sh;         // [G * d_sh * 3]
    Eigen::Vector3f center = Eigen::Vector3f::Zero();
    float robust_radius = 0.5f;
  };

  struct IndexedKeyframe {
    Eigen::Matrix4f c2w = Eigen::Matrix4f::Identity();
    float K[9] = {};
    int n_kp = 0;
    std::vector<float> kps;      // [n_kp * 2]
    std::vector<float> covs;     // [n_kp * 3]
    std::vector<float> descs;    // [n_kp * 64]
    std::vector<float> pts3d;    // [n_kp * 3] in digital world meters
    std::vector<uint8_t> valid;  // [n_kp] 1 if smooth median depth & alpha >= 0.78
  };

  // Real-Photo Sparse-SfM 3D Anchor Keyframe loaded from <stem>.sfmmap.bin (exact bundle-adjusted
  // metric 3D points paired with 64-D XFeat descriptors sampled directly on the crisp real photos).
  struct SfmAnchorKeyframe {
    Eigen::Matrix4f c2w = Eigen::Matrix4f::Identity();
    float k_norm[4] = {};
    int n_pts = 0;
    std::vector<float> kps;      // [n_pts * 2] 640x480 pixel coords
    std::vector<float> pts3d;    // [n_pts * 3] bundle-adjusted metric 3D world coords (m)
    std::vector<float> descs;    // [n_pts * 64] L2-normalized real-photo XFeat descriptors
    std::vector<float> err_px;   // [n_pts] 640-scale BA reprojection error (px)
    float global_desc[kDescDim] = {};
  };

  struct LaserMaskState {
    bool band_on = false;
    float band_cx = 0.0f;
    float band_cy = 0.0f;
    float band_nx = 0.0f;
    float band_ny = 1.0f;
    float band_hw = 22.0f;
    std::vector<float> pts_xy;   // up to 128 subsampled raw 640x480 stripe (x, y) coords
    std::chrono::steady_clock::time_point updated_tp{};
    bool has_update = false;
  };

  struct LiveFrame {
    uint64_t seq = 0;
    double ts = 0.0;
    uint32_t epoch = 0;
    Eigen::Matrix3d R_WC_raw = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_CinW_raw = Eigen::Vector3d::Zero();
    int n_kp = 0;
    std::vector<float> kps;
    std::vector<float> descs;
    std::vector<float> covs;
    std::vector<uint8_t> gray640;
  };

  struct VerifiedInlier {
    Eigen::Vector3d p_splat = Eigen::Vector3d::Zero();
    Eigen::Vector2d uv_pinhole = Eigen::Vector2d::Zero();
    float cov_xx = 1.0f;
    float cov_xy = 0.0f;
    float cov_yy = 1.0f;
    float reproj_px = 0.0f;
  };

  struct PnpResult {
    bool ok = false;
    Eigen::Matrix3d R_WC = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_CinW = Eigen::Vector3d::Zero();
    int inliers = 0;
    float med_reproj_px = 99.0f;
    std::vector<VerifiedInlier> inlier_corrs;
  };

  bool loadPly(const std::string& path, SplatScene& out);
  bool loadSfmMap(const std::string& path, std::vector<SfmAnchorKeyframe>& out);
  void renderViewRes(
      const SplatScene& scene,
      const float c2w[16],
      const float K[9],
      int W,
      int H,
      std::vector<uint8_t>& out_rgb_u8,
      std::vector<float>& out_depth,
      std::vector<float>& out_alpha);
  void renderView(
      const SplatScene& scene,
      const float c2w[16],
      const float K[9],
      std::vector<uint8_t>& out_rgb_u8,
      std::vector<float>& out_depth,
      std::vector<float>& out_alpha);

  void backprojectSplatKps(
      const float* kps_xy,
      int n_kp,
      const std::vector<float>& depth,
      const std::vector<float>& alpha,
      const float c2w[16],
      const float K[9],
      std::vector<float>& out_pts3d,
      std::vector<uint8_t>& out_valid) const;

  void undistortLiveKps(const float* raw_xy, int n_kp, std::vector<Eigen::Vector2d>& out_pinhole) const;

  PnpResult solvePoseWithRacoCov(
      const std::vector<Eigen::Vector3d>& pts3d,
      const std::vector<Eigen::Vector2d>& pts2d_pinhole,
      const std::vector<Eigen::Vector3f>& cov_live,
      const std::vector<Eigen::Vector3f>& cov_splat,
      const CameraModel640& cam,
      int max_ransac_iters = 800,
      double max_reproj_err = 4.0) const;

  void workerMain(
      int64_t sp_handle,
      std::string ply_path,
      std::string sfm_map_path,
      std::vector<KeyframePose> init_kfs);
  void updateOverlaysFromLockedRender(
      const std::vector<uint8_t>& rgb_img,
      const std::vector<float>& depth_img,
      const std::vector<float>& alpha_img,
      int w,
      int h,
      const Eigen::Matrix3d& R_ref,
      const Eigen::Vector3d& t_ref,
      const float K_ref[9],
      bool build_rgba = true);

  struct LockedSplatFrame {
    bool valid = false;
    int w = kW;
    int h = kH;
    Eigen::Matrix3d R_ref = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_ref = Eigen::Vector3d::Zero();
    float K_ref[9] = {};
    std::vector<float> depth;
    std::vector<float> alpha;
  };

  mutable std::mutex cam_mtx_;
  CameraModel640 cam_;

  std::atomic<int> state_{static_cast<int>(LockState::IDLE)};
  std::atomic<bool> stop_req_{false};
  std::atomic<bool> periodic_relock_enabled_{true};

  std::unique_ptr<SplatLockVulkan> vk_;
  SplatScene scene_;
  std::vector<float> rgb_f_scratch_;
  std::vector<IndexedKeyframe> keyframes_;
  std::vector<SfmAnchorKeyframe> sfm_keyframes_;
  mutable std::mutex scene_pts_mtx_;
  std::vector<float> subsampled_pts_;

  // Latest live frame mailbox (single slot, non-blocking overwrite)
  std::mutex frame_mtx_;
  std::condition_variable frame_cv_;
  LiveFrame pending_frame_;
  uint64_t frame_seq_ = 0;

  // Latest downscaled 320x240 live RGB for AR Diff + laser background subtraction
  mutable std::mutex live_rgb_mtx_;
  std::vector<uint8_t> live_rgb320_;

  // Latest live red laser stripe exclusion mask (raw 640x480 cam0 coords)
  mutable std::mutex laser_mask_mtx_;
  LaserMaskState laser_mask_;

  // Latest locked splat RGB+Depth+Alpha snapshot for <0.15ms laser point gating
  mutable std::mutex splat_frame_mtx_;
  LockedSplatFrame locked_splat_frame_;

  // Smooth SE(3) world-to-world transform:
  //   T_sv_base = frozen base transform established at initial lock (never shifts on 4-DoF CW loops)
  //   T_sv      = T_sv_base * D_cw(cw_yaw_, cw_t_) = active transform for live poses & Ceres factors
  mutable std::mutex align_mtx_;
  bool has_alignment_ = false;
  Eigen::Matrix3d R_sv_base_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_sv_base_ = Eigen::Vector3d::Zero();
  double cw_yaw_ = 0.0;
  Eigen::Vector3d cw_t_ = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_sv_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_sv_ = Eigen::Vector3d::Zero();
  uint32_t locked_epoch_ = 0;
  uint32_t anchor_epoch_ = 0;
  std::atomic<uint32_t> min_valid_epoch_{0};

  // Optional callbacks for tightly-coupled Ceres fusion inside SuperVINS Estimator
  mutable std::mutex tight_cb_mtx_;
  TightObsCallback tight_obs_cb_;
  ClearObsCallback tight_clear_cb_;

  // Optional callbacks into VioLoopCloser for retroactive 4-DoF Cross-World Loop Closure
  // and 6-DoF base re-anchor synchronization
  mutable std::mutex cw_cb_mtx_;
  CrossWorldLoopCallback cw_loop_cb_;
  BaseReanchorCallback base_reanchor_cb_;

  // Diagnostics & optional 320x240 RGBA rendered previews (Ghost & AR Diff)
  mutable std::mutex status_mtx_;
  LockStatus status_;
  std::vector<uint8_t> preview_ghost_rgba_;
  std::vector<uint8_t> preview_ardiff_rgba_;

  // Pending hot-swap request from live delayed ReSplat refinement queue (zero lock interruption)
  std::mutex hotswap_mtx_;
  bool hotswap_pending_ = false;
  std::string hotswap_ply_path_;
  std::vector<KeyframePose> hotswap_new_kfs_;

  std::thread worker_;
};

}  // namespace splatlock
