#pragma once

#include <atomic>
#include <cstdint>

#if defined(__ANDROID__) && !defined(STEREO_LASER_HOST_TEST)
#include <android/log.h>
#include <dlfcn.h>
#endif

namespace rust_wide_yuv_cache {

// High-resolution laser optimization gate: <= 2048 (1920x1440 and below) stays on the
// untouched confirmed code path; > 2048 (4000x3000 / 4080x3060) uses zero-copy borrows.
constexpr int kHighResMinDim = 2048;

struct BorrowedWideYuv {
  const uint8_t* y = nullptr;
  int yCacheOff = 0;
  int yValidBytes = 0;
  const uint8_t* uv = nullptr;
  int uvCacheOff = 0;
  int uvValidBytes = 0;
  int uvInterleaved = 0;  // 1 = NV12 [U, V, ...], 2 = NV21 [V, U, ...]
  int yStride = 0;
  int uvStride = 0;
  int yRowBase = 0;
  int yRowHi = -1;
  int uvRowBase = 0;
  int uvRowHi = -1;
};

using BorrowCachedWideYuvFn = int32_t (*)(
    const uint8_t* src_y_ptr,
    int32_t width, int32_t height,
    int32_t y_stride, int32_t uv_stride, int32_t uv_interleaved,
    const uint8_t** out_y_ptr, int32_t* out_y_cache_off, int32_t* out_y_valid_bytes,
    const uint8_t** out_uv_ptr, int32_t* out_uv_cache_off, int32_t* out_uv_valid_bytes);

inline bool tryBorrow(
    const uint8_t* srcYPtr,
    int width, int height,
    int yStride, int uvStride, int uvInterleaved,
    BorrowedWideYuv& out) {
  out = {};
  if (!srcYPtr || width <= 0 || height <= 0 || yStride <= 0 || uvStride <= 0 ||
      (uvInterleaved != 1 && uvInterleaved != 2)) {
    return false;
  }
#if defined(__ANDROID__) && !defined(STEREO_LASER_HOST_TEST)
  static const BorrowCachedWideYuvFn sFn = []() -> BorrowCachedWideYuvFn {
    void* sym = nullptr;
    const char* via = "none";
    // Android Bionic loads System.loadLibrary() DSOs with RTLD_LOCAL, so
    // dlsym(RTLD_DEFAULT, ...) from libsupervins_jni.so cannot see symbols
    // exported by libeasyscanner_core.so. Grab the already-loaded DSO handle
    // inside the shared classloader namespace first.
    if (void* lib = dlopen("libeasyscanner_core.so", RTLD_NOLOAD | RTLD_LAZY)) {
      sym = dlsym(lib, "easyscan_borrow_cached_wide_yuv");
      if (sym) via = "RTLD_NOLOAD";
    }
    if (!sym) {
      if (void* lib = dlopen("libeasyscanner_core.so", RTLD_LAZY)) {
        sym = dlsym(lib, "easyscan_borrow_cached_wide_yuv");
        if (sym) via = "dlopen";
      }
    }
    if (!sym) {
      sym = dlsym(RTLD_DEFAULT, "easyscan_borrow_cached_wide_yuv");
      if (sym) via = "RTLD_DEFAULT";
    }
    __android_log_print(
        sym ? ANDROID_LOG_INFO : ANDROID_LOG_WARN,
        "RustWideYuvCache",
        "easyscan_borrow_cached_wide_yuv resolve=%s via=%s err=%s",
        sym ? "OK" : "MISS",
        via,
        sym ? "none" : (dlerror() ? dlerror() : "null"));
    return reinterpret_cast<BorrowCachedWideYuvFn>(sym);
  }();
  if (!sFn) return false;

  const uint8_t* yPtr = nullptr;
  const uint8_t* uvPtr = nullptr;
  int32_t yOff = 0, yLen = 0, uvOff = 0, uvLen = 0;
  if (sFn(srcYPtr, width, height, yStride, uvStride, uvInterleaved,
          &yPtr, &yOff, &yLen, &uvPtr, &uvOff, &uvLen) != 1) {
    return false;
  }
  if (!yPtr || !uvPtr || yOff < 0 || yLen <= 0 || uvOff < 0 || uvLen <= 1) {
    return false;
  }
  if ((yOff % yStride) != 0 || (uvOff % uvStride) != 0) {
    return false;
  }
  const int yRowBase = yOff / yStride;
  const int uvRowBase = uvOff / uvStride;
  const int yRowsCovered = (yLen >= width) ? ((yLen - width) / yStride + 1) : 0;
  const int uvMinRowSpan = (width >= 2) ? (width - 1) : 1;
  const int uvRowsCovered = (uvLen > uvMinRowSpan) ? ((uvLen - 1 - uvMinRowSpan) / uvStride + 1) : 0;
  if (yRowsCovered <= 0 || uvRowsCovered <= 0) {
    return false;
  }
  out.y = yPtr;
  out.yCacheOff = yOff;
  out.yValidBytes = yLen;
  out.uv = uvPtr;
  out.uvCacheOff = uvOff;
  out.uvValidBytes = uvLen;
  out.uvInterleaved = uvInterleaved;
  out.yStride = yStride;
  out.uvStride = uvStride;
  out.yRowBase = yRowBase;
  out.yRowHi = yRowBase + yRowsCovered - 1;
  out.uvRowBase = uvRowBase;
  out.uvRowHi = uvRowBase + uvRowsCovered - 1;
  return true;
#else
  (void)srcYPtr; (void)width; (void)height; (void)yStride; (void)uvStride; (void)uvInterleaved;
  return false;
#endif
}

// Helper to detect NV12 (1) / NV21 (2) from Camera2 U/V plane pointers and pixel stride.
inline int detectUvInterleaved(
    const uint8_t* uPtr, const uint8_t* vPtr, int uvPixelStride) {
  if (uvPixelStride != 2 || !uPtr || !vPtr) return 0;
  if (vPtr == uPtr + 1) return 1;  // NV12: [U, V, ...]
  if (uPtr == vPtr + 1) return 2;  // NV21: [V, U, ...]
  return 0;
}

using GpuClassifyRidgeHiFn = int32_t (*)(
    const uint8_t* src_y_ptr,
    int32_t width, int32_t height,
    int32_t y_stride, int32_t uv_stride, int32_t uv_interleaved,
    int32_t y_row_lo, int32_t y_row_hi,
    int32_t uv_row_lo, int32_t uv_row_hi,
    int32_t core_off, int32_t mid_dist, int32_t sh_dist, int32_t sh_outer,
    int32_t mode,
    const float* pts_xy_nxny, int32_t count,
    int8_t* out_codes);

// VRAM-fused High-Res (> 2048) GPU ridge classification directly against Rust GpuLaserPass1's
// already-uploaded VRAM y_buf and uv_buf (zero 18 MB Wide YUV copy, zero BIG CPU cores).
inline bool tryGpuClassifyRidgeHi(
    const uint8_t* srcYPtr,
    int width, int height,
    int yStride, int uvStride, int uvInterleaved,
    int yRowLo, int yRowHi,
    int uvRowLo, int uvRowHi,
    int coreOff, int midDist, int shDist, int shOuter,
    int mode,
    const float* ptsXyNxNy, int count,
    int8_t* outCodes) {
  if (!srcYPtr || !ptsXyNxNy || !outCodes || count <= 0 ||
      width <= 0 || height <= 0 || (uvInterleaved != 1 && uvInterleaved != 2)) {
    return false;
  }
#if defined(__ANDROID__) && !defined(STEREO_LASER_HOST_TEST)
  static const GpuClassifyRidgeHiFn sFn = []() -> GpuClassifyRidgeHiFn {
    void* sym = nullptr;
    const char* via = "none";
    if (void* lib = dlopen("libeasyscanner_core.so", RTLD_NOLOAD | RTLD_LAZY)) {
      sym = dlsym(lib, "easyscan_gpu_classify_ridge_hi");
      if (sym) via = "RTLD_NOLOAD";
    }
    if (!sym) {
      if (void* lib = dlopen("libeasyscanner_core.so", RTLD_LAZY)) {
        sym = dlsym(lib, "easyscan_gpu_classify_ridge_hi");
        if (sym) via = "dlopen";
      }
    }
    if (!sym) {
      sym = dlsym(RTLD_DEFAULT, "easyscan_gpu_classify_ridge_hi");
      if (sym) via = "RTLD_DEFAULT";
    }
    __android_log_print(
        sym ? ANDROID_LOG_INFO : ANDROID_LOG_WARN,
        "RustWideYuvCache",
        "easyscan_gpu_classify_ridge_hi resolve=%s via=%s err=%s",
        sym ? "OK" : "MISS",
        via,
        sym ? "none" : (dlerror() ? dlerror() : "null"));
    return reinterpret_cast<GpuClassifyRidgeHiFn>(sym);
  }();
  if (!sFn) return false;
  return sFn(
             srcYPtr, width, height, yStride, uvStride, uvInterleaved,
             yRowLo, yRowHi, uvRowLo, uvRowHi,
             coreOff, midDist, shDist, shOuter, mode,
             ptsXyNxNy, count, outCodes) == 1;
#else
  (void)srcYPtr; (void)width; (void)height; (void)yStride; (void)uvStride; (void)uvInterleaved;
  (void)yRowLo; (void)yRowHi; (void)uvRowLo; (void)uvRowHi;
  (void)coreOff; (void)midDist; (void)shDist; (void)shOuter; (void)mode;
  (void)ptsXyNxNy; (void)count; (void)outCodes;
  return false;
#endif
}

}  // namespace rust_wide_yuv_cache
