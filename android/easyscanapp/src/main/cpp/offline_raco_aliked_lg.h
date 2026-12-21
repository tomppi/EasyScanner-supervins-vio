#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace supervins {

/// Dedicated offline high-resolution FP32/FP16 feature extraction & matching engine for
/// Post-Scan Global 6-DoF BA:
///   - High-res 896x672 (or 640x480) RaCo (1024-2048 keypoints + full-res 2x2 Cholesky covariance)
///   - Full ALIKED-n16 (128-D L2-normalized deformable descriptors)
///   - Full 9-layer LightGlue+ (`raco_aliked_lightglue.pth`, K=1024)
///   - Isolated private CPU `xfeat_desc` 64-D sampler for Pre-Scan BA anchor relocalization
///
/// Completely decoupled from live 30 Hz VIO (`raco_tflite.cpp`, `sp_tflite.cpp`, `lg_tflite.cpp`)
/// and Pre-Scan BA:
/// - Zero shared mutexes, zero shared interpreters, zero live-VIO startup overhead.
/// - Post-Scan Global BA runs at full FP32 compute on Adreno 740 (`QNN-GPU-FP32`, with
///   `QNN-HTP-FP16 -> QNN-GPU-FP16 -> CPU-XNNPACK` fallback) and maps extracted keypoints &
///   anisotropic covariances cleanly into canonical 640x480 coordinates.
class OfflineRacoAlikedLg {
 public:
  static constexpr int kImgW = 640;
  static constexpr int kImgH = 480;
  static constexpr int kAlikedDescDim = 128;
  static constexpr int kXFeatDescDim = 64;

  static OfflineRacoAlikedLg& instance();

  /// Record file paths for lazy initialization (lightweight, never loads models).
  void configure(
      const std::string& libDir,
      const std::string& racoModelPath,
      const std::string& alikedModelPath,
      const std::string& lgModelPath,
      const std::string& xfeatDescModelPath);

  bool isConfigured() const;

  /// Lazy-load RaCo + ALIKED + LightGlue+ models (idempotent, thread-safe).
  /// `preferGpuFp32=true`  (Post-Scan Global BA mixed FP32+FP16):
  ///   RaCo & ALIKED: QNN-GPU-FP32 -> QNN-HTP-FP16 -> QNN-GPU-FP16 -> CPU-XNNPACK.
  ///   LightGlue+:    QNN-HTP-FP16 (4.7x faster, 100% match parity) -> QNN-GPU-FP32 -> CPU-XNNPACK.
  /// `preferGpuFp32=false` (fast FP16 mode):      QNN-GPU-FP16 -> QNN-HTP-FP16 -> CPU-XNNPACK.
  bool ensureLoaded(bool preferGpuFp32 = true);

  /// Active model extraction resolution (e.g. 896x672), read dynamically from the loaded RaCo tensor.
  int extractWidth() const;
  int extractHeight() const;

  /// Release all offline TFLite interpreters and delegates to free RAM/VRAM.
  void release();

  /// Extract up to `maxKp` (clamped to ALIKED model slot capacity, e.g. 1536) high-res FP16
  /// RaCo keypoints (canonical 640x480 px), full-res 2x2 covariances [sxx, sxy, syy], and
  /// 128-D L2-normalized ALIKED descriptors from an arbitrary-resolution Y8 luma frame.
  bool extractKeyframe(
      const uint8_t* luma,
      int srcW,
      int srcH,
      int maxKp,
      std::vector<float>& outKp640,
      std::vector<float>& outCov3,
      std::vector<float>& outDesc128,
      int& outN);

  /// Match two keyframes' 128-D ALIKED descriptors & canonical 640x480 keypoints with
  /// full 9-layer unquantized FP16 LightGlue+ (`raco_aliked_lightglue.pth`).
  /// Writes `[ia0, ib0, ia1, ib1, ...]` into `outPairs` and returns match count.
  int matchLightGluePlus(
      const float* kp0_640,
      const float* desc0_128,
      int n0,
      const float* kp1_640,
      const float* desc1_128,
      int n1,
      int* outPairs,
      int maxPairs,
      float scoreThresh = 0.10f,
      int imgW = kImgW,
      int imgH = kImgH);

  /// Sample 64-D L2-normalized XFeat descriptors at canonical 640x480 `(u, v)` locations
  /// using a private CPU-only `xfeat_desc.tflite` interpreter (zero contention with live VIO).
  /// Used during Pre-Scan BA Lock so live 30 Hz VIO relocalizes seamlessly against offline BA anchors.
  bool sampleXFeatDesc64(
      const uint8_t* luma,
      int srcW,
      int srcH,
      const float* kpsXY640,
      int n,
      std::vector<float>& outDesc64);

  /// Human-readable backend summary, e.g. "RaCo:QNN-GPU-FP16|ALIKED:QNN-GPU-FP16|LG+:QNN-GPU-FP16".
  std::string backendSummary() const;

  /// Run an on-device synthetic benchmark comparing active delegate init/infer latency & match count.
  std::string runSelfTestBenchmark();

  OfflineRacoAlikedLg(const OfflineRacoAlikedLg&) = delete;
  OfflineRacoAlikedLg& operator=(const OfflineRacoAlikedLg&) = delete;

 private:
  OfflineRacoAlikedLg();
  ~OfflineRacoAlikedLg();

#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)
  struct Impl;
  Impl* impl_ = nullptr;
#endif
};

#if !defined(__ANDROID__) || defined(VIO_LOOP_HOST_TEST) || defined(GLOBAL_RACO_BA_HOST_TEST)

inline OfflineRacoAlikedLg::OfflineRacoAlikedLg() = default;
inline OfflineRacoAlikedLg::~OfflineRacoAlikedLg() = default;
inline OfflineRacoAlikedLg& OfflineRacoAlikedLg::instance() {
  static OfflineRacoAlikedLg inst;
  return inst;
}
inline void OfflineRacoAlikedLg::configure(
    const std::string&, const std::string&, const std::string&, const std::string&, const std::string&) {}
inline bool OfflineRacoAlikedLg::isConfigured() const { return false; }
inline bool OfflineRacoAlikedLg::ensureLoaded(bool) { return false; }
inline int OfflineRacoAlikedLg::extractWidth() const { return kImgW; }
inline int OfflineRacoAlikedLg::extractHeight() const { return kImgH; }
inline void OfflineRacoAlikedLg::release() {}
inline bool OfflineRacoAlikedLg::extractKeyframe(
    const uint8_t*, int, int, int, std::vector<float>&, std::vector<float>&, std::vector<float>&, int&) {
  return false;
}
inline int OfflineRacoAlikedLg::matchLightGluePlus(
    const float*, const float*, int, const float*, const float*, int, int*, int, float) {
  return 0;
}
inline bool OfflineRacoAlikedLg::sampleXFeatDesc64(
    const uint8_t*, int, int, const float*, int, std::vector<float>&) {
  return false;
}
inline std::string OfflineRacoAlikedLg::backendSummary() const { return "HOST-STUB"; }
inline std::string OfflineRacoAlikedLg::runSelfTestBenchmark() { return "HOST-STUB"; }

#endif

}  // namespace supervins
