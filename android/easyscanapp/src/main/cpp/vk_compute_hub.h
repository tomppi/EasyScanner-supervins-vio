#pragma once

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)
#include <opencv2/core.hpp>
#endif

namespace supervins {

/// Shared Vulkan 1.1 + KHR compute hub for Adreno 740 (Android API 29+).
///
/// Provides GPU-accelerated batched 64-D MNN descriptor matching (FP16) and
/// coarse-to-fine 37-tap circular affine ZNCC alignment over full-resolution
/// grayscale VkImage2DArray buckets.
///
/// On non-Android platforms or host test builds (VIO_LOOP_HOST_TEST /
/// GLOBAL_RACO_BA_HOST_TEST), all methods compile as lightweight inline no-op
/// stubs returning false without requiring <vulkan/vulkan.h>.
class VkComputeHub {
 public:
  static VkComputeHub& instance();
  bool isAvailable();

  /// Batched GPU 64-D L2-normalized Mutual Nearest Neighbor matcher with
  /// symmetric cosine-distance Lowe ratio filtering:
  ///   (1 - best1) <= max_ratio^2 * (1 - best2), best1 >= min_dot
  ///
  /// - `all_descs` holds `total_descs * 64` floats (64 floats per descriptor).
  /// - `kf_desc_offsets[k]` and `kf_desc_counts[k]` are in descriptor units.
  /// - `out_pair_matches` is resized to `pairs.size()`, each entry holding flat
  ///   `[i0, j0, i1, j1, ...]` pairs (at most `max_matches_per_pair` pairs).
  /// Returns false if GPU matching is unavailable or limits are exceeded
  /// (callers should fall back cleanly to CPU matching).
  bool matchMnn64Batch(
      const float* all_descs,
      int total_descs,
      const int* kf_desc_offsets,
      const int* kf_desc_counts,
      const std::vector<std::pair<int, int>>& pairs,
      float min_dot,
      float max_ratio,
      int max_matches_per_pair,
      std::vector<std::vector<int>>& out_pair_matches);

  /// Batched GPU 128-D L2-normalized Mutual Nearest Neighbor matcher for offline ALIKED descriptors
  /// (same exact symmetric Lowe ratio semantics as matchMnn64Batch, supporting up to 2048 kp/KF).
  bool matchMnn128Batch(
      const float* all_descs,
      int total_descs,
      const int* kf_desc_offsets,
      const int* kf_desc_counts,
      const std::vector<std::pair<int, int>>& pairs,
      float min_dot,
      float max_ratio,
      int max_matches_per_pair,
      std::vector<std::vector<int>>& out_pair_matches);

  struct FullImageView {
    const uint8_t* luma = nullptr;  // row-major w*h grayscale Y8
    int width = 0;
    int height = 0;
  };

  struct ZnccJob {
    int ref_img_idx = -1;
    int tgt_img_idx = -1;
    float ref_u = 0.0f;
    float ref_v = 0.0f;
    float tgt_u = 0.0f;
    float tgt_v = 0.0f;
    float a00 = 1.0f, a01 = 0.0f, a10 = 0.0f, a11 = 1.0f;
    float max_shift_px = 6.0f;
    float min_zncc = 0.82f;
    float tpl_scale = 1.0f;
  };

  struct ZnccResult {
    float du = 0.0f;
    float dv = 0.0f;
    float zncc = -1.0f;
    float zncc0 = -1.0f;
    int32_t valid = 0;
  };

  /// Batched GPU coarse-to-fine 37-tap circular affine ZNCC alignment over
  /// full-resolution grayscale images uploaded to VK_FORMAT_R8_UNORM 2D arrays.
  /// Returns false if GPU ZNCC is unavailable or an allocation/submission fails
  /// (callers should fall back cleanly to CPU alignment).
  bool alignZnccBatch(
      const std::vector<FullImageView>& images,
      const std::vector<ZnccJob>& jobs,
      std::vector<ZnccResult>& out_results);

  struct StereoRectCameraParams {
    // Source camera intrinsics at the raw input image's resolution (pixel-centered).
    float fx_src = 0.0f;
    float fy_src = 0.0f;
    float cx_src = 0.0f;
    float cy_src = 0.0f;
    float k1 = 0.0f;
    float k2 = 0.0f;
    float p1 = 0.0f;
    float p2 = 0.0f;
    // Row-major 3x3 rotation mapping rectified ray -> unrectified camera ray (R_rect^T).
    float R_c_from_r[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    // Optional linear photometric gain/offset matching applied to valid pixels (e.g. cam1 -> cam0).
    float photo_gain = 1.0f;
    float photo_offset = 0.0f;
    bool apply_photo = false;
    // Optional ISO-adaptive 3x3 edge-preserving bilateral range sigma (8-bit luma units; 0 = bypass).
    float bilat_sigma_r = 0.0f;
  };

  struct StereoRectConfig {
    int dst_w = 960;
    int dst_h = 720;
    float rect_fx = 0.0f;
    float rect_fy = 0.0f;
    float rect_cx = 0.0f;
    float rect_cy = 0.0f;
    int max_level = 3;    // 0..4 (builds max_level + 1 levels: 0..max_level)
    int lk_win_size = 21;
    StereoRectCameraParams cam0;
    StereoRectCameraParams cam1;
  };

  bool isStereoAvailable();
  bool isLaserGateAvailable();

  struct alignas(16) UwRayJob {
    float uMid = 0.0f;
    float vMid = 0.0f;
    float tx = 1.0f;
    float ty = 0.0f;
    uint32_t flags = 0u;  // bit 0: valid (rayState==2), bit 1: wideParallelToEpi
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
  };
  static_assert(sizeof(UwRayJob) == 32, "UwRayJob must match GLSL std430");

  struct alignas(16) UwRayResult {
    int32_t pkCount = 0;
    int32_t pkSc[4] = {0, 0, 0, 0};
    uint32_t pkParMask = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    float pkS[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float pkU[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float pkV[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  };
  static_assert(sizeof(UwRayResult) == 80, "UwRayResult must match GLSL std430");

  struct UwPlaneGateConfig {
    int uwW = 0;
    int uwH = 0;
    int yRowBase = 0;
    int uwYStride = 0;
    int uwYLen = 0;
    int uvRowBase = 0;
    int uwUvStride = 0;
    int uwUvPixStride = 0;
    int uwULen = 0;
    int uwVLen = 0;
    int mode = 1;
    int searchHalf = 36;
    int sh1 = 12;
    int sh2 = 20;
    int smR = 2;
    int stepChk = 4;
    int perpStep1 = 2;
    float mergeSep = 5.0f;
    float earlyExitCap = 30.0f;
    float uwScale = 2.0f;
  };

  /// GPU Vulkan 1.1 compute Phase-1 epipolar 1D ridge profile & prominence peak scan for the
  /// Ultrawide stereo laser reflection gate (`uwGate`). `fillYuv` copies the compact active UW
  /// row band straight into Vulkan host-mapped staging memory (zero extra CPU copy).
  bool runUwPlaneGatePhase1(
      const UwPlaneGateConfig& cfg,
      const std::function<bool(uint8_t* dstY, uint8_t* dstU, uint8_t* dstV)>& fillYuv,
      const std::vector<UwRayJob>& jobs,
      std::vector<UwRayResult>& out_results);

  struct alignas(16) LaserRidgePointIn {
    float px = 0.0f;
    float py = 0.0f;
    float nx = 0.0f;
    float ny = 1.0f;
  };
  static_assert(sizeof(LaserRidgePointIn) == 16, "LaserRidgePointIn must match GLSL vec4");

  struct LaserRidgeConfig {
    int width = 0;
    int height = 0;
    int yRowBase = 0;
    int yRowHi = 0;
    int yStride = 0;
    int yBandLen = 0;
    int uvRowBase = 0;
    int uvRowHi = 0;
    int uvStride = 0;
    int uvPixStride = 0;
    int uvBandLen = 0;
    int coreOff = 3;
    int midDist = 5;
    int shDist = 13;
    int shOuter = 22;
    int mode = 1;
    // 0 = separate U/V buffers; 1 = NV12 interleaved [U,V] in buf_wide_u; 2 = NV21 interleaved [V,U] in buf_wide_u.
    int uvInterleaved = 0;
  };

  struct CachedWideYuvBand {
    const uint8_t* y = nullptr;
    const uint8_t* u = nullptr;
    const uint8_t* v = nullptr;
    int yRowBase = 0;
    int yRowHi = 0;
    int yBandLen = 0;
    int uvRowBase = 0;
    int uvRowHi = 0;
    int uvBandLen = 0;
    int width = 0;
    int height = 0;
    int yStride = 0;
    int uvStride = 0;
    int uvPixStride = 0;
  };

  /// GPU Vulkan 1.1 compute Narrow-Ridge Laser Stripe Verifier (`LaserStripeFilter`).
  /// Stages the active Wide YUV band into HOST_CACHED Vulkan memory so subsequent DiodeRayV3
  /// on the exact same Wide frame can reuse it without a second uncached gralloc copy.
  bool classifyLaserRidgePoints(
      const LaserRidgeConfig& cfg,
      const uint8_t* srcYPtr,
      const std::function<bool(uint8_t* dstY, uint8_t* dstU, uint8_t* dstV)>& fillYuv,
      const std::vector<LaserRidgePointIn>& pts,
      std::vector<int8_t>& out_codes);

  /// Zero-copy borrow of the HOST_CACHED Wide YUV band staged by [classifyLaserRidgePoints]
  /// for the exact same Camera2 DirectByteBuffer pointer (`srcYPtr`) when `[needYRowLo..needYRowHi]`
  /// falls inside the already-staged band.
  bool tryBorrowCachedWideYuvBand(
      const uint8_t* srcYPtr,
      int width,
      int height,
      int yStride,
      int uvStride,
      int uvPixStride,
      int needYRowLo,
      int needYRowHi,
      CachedWideYuvBand& out_band);

  struct alignas(16) VoxelHashSlot {
    uint32_t key_lo = 0xFFFFFFFFu;
    uint32_t key_hi = 0xFFFFFFFFu;
    int32_t out_idx = -1;
    uint32_t pad = 0u;
  };
  static_assert(sizeof(VoxelHashSlot) == 16, "VoxelHashSlot must match GLSL uvec4");

  /// Vulkan 1.3 GPU post-scan laser exporter normal estimator:
  /// Pass 1: 27/125-neighbor camera-oriented PCA (single-pass local-origin covariance + 3x3 Jacobi)
  /// Pass 2: 26-neighbor bilateral crease-preserving normal smoothing in one command buffer.
  bool estimateVoxelCameraNormalsGpu(
      size_t hash_capacity,
      const std::function<void(VoxelHashSlot* dst)>& fill_hash_slots,
      const int32_t* vox_coords3,
      const float* out_xyz_m,
      const float* out_cam_m,
      const float* out_weights,
      int count,
      float vox_m,
      std::vector<float>& out_normals);

#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)
  /// Fused Vulkan 1.1 GPU stereo undistort+rectify + multi-level Gaussian pyramid for cam0 and cam1
  /// in one batched command-buffer submission, outputting OpenCV PyrLK-ready padded pyramids with
  /// precomputed CV_16SC2 Scharr derivatives (`[img0, deriv0, img1, deriv1, ...]`).
  /// Non-blocking against active Pre-Scan/Offline BA GPU batches (returns false immediately if the
  /// hub mutex is contended so live VIO falls back cleanly to CPU without stalling).
  bool rectifyAndPyramidStereo(
      const cv::Mat& raw0,
      const cv::Mat& raw1,
      const StereoRectConfig& cfg,
      std::vector<cv::Mat>& out_pyr0,
      std::vector<cv::Mat>& out_pyr1);

  /// Single-camera Vulkan 1.1 GPU 3x3 ISO-adaptive edge-preserving bilateral filter + multi-level
  /// Gaussian pyramid + padded NEON Scharr derivatives for cam0 temporal PyrLK.
  /// Non-blocking against active Pre-Scan/Offline BA GPU batches (returns false if contended).
  bool buildMonoPyramid(
      const cv::Mat& raw,
      int max_level,
      int lk_win_size,
      float bilat_sigma_r,
      std::vector<cv::Mat>& out_pyr);

  /// Fused single-upload, single-submit Vulkan 1.1 GPU pyramid builder for BOTH cam0 temporal
  /// mono PyrLK (`out_mono_pyr`, notified immediately via `on_mono_ready` as soon as its row-striped
  /// NEON Scharr finishes) AND cam0/cam1 rectified stereo PyrLK (`out_stereo_pyr0`, `out_stereo_pyr1`).
  /// Uses a short bounded lock wait so background `vio-loop` MNN64 batches (~1 ms) never force live
  /// VIO onto the CPU fallback, and backs all output `cv::Mat`s with zero-alloc `PyramidSlabPool` slabs.
  bool buildVioPyramids(
      const cv::Mat& raw0,
      const cv::Mat& raw1,
      bool want_mono,
      int mono_max_level,
      int mono_lk_win,
      float mono_bilat_sigma_r,
      bool want_stereo,
      const StereoRectConfig& stereo_cfg,
      std::vector<cv::Mat>& out_mono_pyr,
      const std::function<void(std::vector<cv::Mat>&)>& on_mono_ready,
      std::vector<cv::Mat>& out_stereo_pyr0,
      std::vector<cv::Mat>& out_stereo_pyr1,
      bool eager_cam0 = false,
      const std::atomic<bool>* cancel_flag = nullptr);
#endif

  VkComputeHub(const VkComputeHub&) = delete;
  VkComputeHub& operator=(const VkComputeHub&) = delete;

 private:
  VkComputeHub();
  ~VkComputeHub();

#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)
  struct Impl;
  Impl* impl_ = nullptr;
#endif
};

#if !defined(__ANDROID__) || defined(VIO_LOOP_HOST_TEST) || defined(GLOBAL_RACO_BA_HOST_TEST)

inline VkComputeHub::VkComputeHub() = default;
inline VkComputeHub::~VkComputeHub() = default;

inline VkComputeHub& VkComputeHub::instance() {
  static VkComputeHub hub;
  return hub;
}

inline bool VkComputeHub::isAvailable() { return false; }
inline bool VkComputeHub::isStereoAvailable() { return false; }
inline bool VkComputeHub::isLaserGateAvailable() { return false; }

inline bool VkComputeHub::runUwPlaneGatePhase1(
    const UwPlaneGateConfig& /*cfg*/,
    const std::function<bool(uint8_t*, uint8_t*, uint8_t*)>& /*fillYuv*/,
    const std::vector<UwRayJob>& /*jobs*/,
    std::vector<UwRayResult>& /*out_results*/) {
  return false;
}

inline bool VkComputeHub::classifyLaserRidgePoints(
    const LaserRidgeConfig& /*cfg*/,
    const uint8_t* /*srcYPtr*/,
    const std::function<bool(uint8_t*, uint8_t*, uint8_t*)>& /*fillYuv*/,
    const std::vector<LaserRidgePointIn>& /*pts*/,
    std::vector<int8_t>& /*out_codes*/) {
  return false;
}

inline bool VkComputeHub::tryBorrowCachedWideYuvBand(
    const uint8_t* /*srcYPtr*/,
    int /*width*/,
    int /*height*/,
    int /*yStride*/,
    int /*uvStride*/,
    int /*uvPixStride*/,
    int /*needYRowLo*/,
    int /*needYRowHi*/,
    CachedWideYuvBand& /*out_band*/) {
  return false;
}

inline bool VkComputeHub::matchMnn64Batch(
    const float* /*all_descs*/,
    int /*total_descs*/,
    const int* /*kf_desc_offsets*/,
    const int* /*kf_desc_counts*/,
    const std::vector<std::pair<int, int>>& /*pairs*/,
    float /*min_dot*/,
    float /*max_ratio*/,
    int /*max_matches_per_pair*/,
    std::vector<std::vector<int>>& /*out_pair_matches*/) {
  return false;
}

inline bool VkComputeHub::matchMnn128Batch(
    const float* /*all_descs*/,
    int /*total_descs*/,
    const int* /*kf_desc_offsets*/,
    const int* /*kf_desc_counts*/,
    const std::vector<std::pair<int, int>>& /*pairs*/,
    float /*min_dot*/,
    float /*max_ratio*/,
    int /*max_matches_per_pair*/,
    std::vector<std::vector<int>>& /*out_pair_matches*/) {
  return false;
}

inline bool VkComputeHub::alignZnccBatch(
    const std::vector<FullImageView>& /*images*/,
    const std::vector<ZnccJob>& /*jobs*/,
    std::vector<ZnccResult>& /*out_results*/) {
  return false;
}

inline bool VkComputeHub::estimateVoxelCameraNormalsGpu(
    size_t /*hash_capacity*/,
    const std::function<void(VoxelHashSlot*)>& /*fill_hash_slots*/,
    const int32_t* /*vox_coords3*/,
    const float* /*out_xyz_m*/,
    const float* /*out_cam_m*/,
    const float* /*out_weights*/,
    int /*count*/,
    float /*vox_m*/,
    std::vector<float>& /*out_normals*/) {
  return false;
}

#endif  // host / non-Android stub

}  // namespace supervins
