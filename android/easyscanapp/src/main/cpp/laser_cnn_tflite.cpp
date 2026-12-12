#include <jni.h>
#include <android/log.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>
#include <sys/stat.h>

#include "tensorflow/lite/core/c/c_api.h"
#include "QnnTFLiteDelegate.h"

#define LCLOG(...) __android_log_print(ANDROID_LOG_INFO, "LASER_CNN", __VA_ARGS__)
#define LCLOGW(...) __android_log_print(ANDROID_LOG_WARN, "LASER_CNN", __VA_ARGS__)

namespace {

constexpr int CNN_W = 960;
constexpr int CNN_H = 720;
constexpr int CNN_N = CNN_W * CNN_H;

struct LaserCnnEngine {
  std::vector<uint8_t> modelBytes;
  TfLiteModel* model = nullptr;
  TfLiteInterpreter* interp = nullptr;
  TfLiteDelegate* qnn = nullptr;
  TfLiteTensor* inTensor = nullptr;
  TfLiteTensor* outTensor = nullptr;

  bool ready = false;
  bool usingQnn = false;
  bool usingHtp = false;
  bool gpuFallbackTried = false;
  bool nanFallbackDone = false;
  std::string backendName = "OFF";
  std::string savedLibDir;
  std::string savedModelPath;

  std::vector<float> inBuf = std::vector<float>((size_t)CNN_N * 4, 0.f);
  std::vector<float> outBuf = std::vector<float>((size_t)CNN_N, 0.f);
  std::vector<float> excessBuf = std::vector<float>((size_t)CNN_N, 0.f);
  std::vector<uint8_t> yDown = std::vector<uint8_t>((size_t)CNN_N, 0);
  std::vector<uint8_t> uDown = std::vector<uint8_t>((size_t)(CNN_W / 2) * (CNN_H / 2), 128);
  std::vector<uint8_t> vDown = std::vector<uint8_t>((size_t)(CNN_W / 2) * (CNN_H / 2), 128);
};

std::mutex g_mtx;
LaserCnnEngine* g_eng = nullptr;

uint32_t fnv1a32(const uint8_t* data, size_t n) {
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < n; ++i) {
    h ^= data[i];
    h *= 16777619u;
  }
  return h;
}

void destroyInterpreter(LaserCnnEngine* e) {
  if (!e) return;
  if (e->interp) { TfLiteInterpreterDelete(e->interp); e->interp = nullptr; }
  if (e->qnn) { TfLiteQnnDelegateDelete(e->qnn); e->qnn = nullptr; }
  e->inTensor = nullptr;
  e->outTensor = nullptr;
  e->usingQnn = false;
  e->usingHtp = false;
  e->ready = false;
}

void destroyAll(LaserCnnEngine* e) {
  if (!e) return;
  destroyInterpreter(e);
  if (e->model) { TfLiteModelDelete(e->model); e->model = nullptr; }
  delete e;
}

bool bindTensors(LaserCnnEngine* e) {
  if (!e || !e->interp) return false;
  if (TfLiteInterpreterGetInputTensorCount(e->interp) < 1 ||
      TfLiteInterpreterGetOutputTensorCount(e->interp) < 1) {
    return false;
  }
  auto* inp = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(e->interp, 0));
  auto* out = const_cast<TfLiteTensor*>(TfLiteInterpreterGetOutputTensor(e->interp, 0));
  const size_t wantIn = (size_t)CNN_N * 4 * sizeof(float);
  const size_t wantOut = (size_t)CNN_N * sizeof(float);
  if (!inp || !out ||
      TfLiteTensorByteSize(inp) != wantIn ||
      TfLiteTensorByteSize(out) != wantOut) {
    LCLOGW("tensor byte mismatch: in=%zu (want %zu) out=%zu (want %zu)",
           inp ? TfLiteTensorByteSize(inp) : 0, wantIn,
           out ? TfLiteTensorByteSize(out) : 0, wantOut);
    return false;
  }
  e->inTensor = inp;
  e->outTensor = out;
  return true;
}

bool initCpuFallback(LaserCnnEngine* e) {
  destroyInterpreter(e);
  auto* opts = TfLiteInterpreterOptionsCreate();
  TfLiteInterpreterOptionsSetNumThreads(opts, 4);
  e->interp = TfLiteInterpreterCreate(e->model, opts);
  TfLiteInterpreterOptionsDelete(opts);
  if (!e->interp || TfLiteInterpreterAllocateTensors(e->interp) != kTfLiteOk || !bindTensors(e)) {
    destroyInterpreter(e);
    e->backendName = "FAILED";
    return false;
  }
  e->usingQnn = false;
  e->backendName = "CPU-4T";
  e->ready = true;
  LCLOG("LaserCNN ready on CPU-4T fallback");
  return true;
}

bool initGpuFp16Fallback(LaserCnnEngine* e) {
  if (!e || e->savedLibDir.empty()) return false;
  destroyInterpreter(e);
  auto t0 = std::chrono::steady_clock::now();
  std::string modelStr = e->savedModelPath;
  auto slash = modelStr.find_last_of('/');
  std::string cacheDir = (slash != std::string::npos ? modelStr.substr(0, slash) : ".") + "/qnn-cache";
  mkdir(cacheDir.c_str(), 0755);
  std::string gpuCache = cacheDir + "/gpu_fp16";
  mkdir(gpuCache.c_str(), 0755);
  std::string backend = e->savedLibDir + "/libQnnGpu.so";

  auto qopt = TfLiteQnnDelegateOptionsDefault();
  qopt.backend_type = kGpuBackend;
  qopt.library_path = backend.c_str();
  qopt.gpu_options.precision = kGpuFp16;
  qopt.gpu_options.performance_mode = kGpuHigh;
  qopt.gpu_options.kernel_repo_dir = gpuCache.c_str();
  qopt.log_level = kLogLevelWarn;

  TfLiteDelegate* del = TfLiteQnnDelegateCreate(&qopt);
  if (!del) return false;
  auto* opts = TfLiteInterpreterOptionsCreate();
  TfLiteInterpreterOptionsSetNumThreads(opts, 4);
  TfLiteInterpreterOptionsAddDelegate(opts, del);
  TfLiteInterpreter* interp = TfLiteInterpreterCreate(e->model, opts);
  TfLiteInterpreterOptionsDelete(opts);
  if (interp && TfLiteInterpreterAllocateTensors(interp) == kTfLiteOk) {
    e->qnn = del;
    e->interp = interp;
    if (bindTensors(e)) {
      e->usingQnn = true;
      e->usingHtp = false;
      e->backendName = "QNN-GPU-FP16";
      e->ready = true;
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      LCLOG("LaserCNN runtime fallback to QNN-GPU-FP16 ready in %.0f ms", ms);
      return true;
    }
    e->qnn = nullptr;
    e->interp = nullptr;
  }
  if (interp) TfLiteInterpreterDelete(interp);
  TfLiteQnnDelegateDelete(del);
  return false;
}

bool initQnnCascade(LaserCnnEngine* e, const char* libDir, const char* modelPath,
                    const std::string& tokenBase, std::chrono::steady_clock::time_point t0) {
  std::string skelDir(libDir ? libDir : "");
  std::string modelStr(modelPath ? modelPath : "");
  auto slash = modelStr.find_last_of('/');
  std::string cacheDir = (slash != std::string::npos ? modelStr.substr(0, slash) : ".") + "/qnn-cache";
  mkdir(cacheDir.c_str(), 0755);

  auto tryDelegate = [&](const char* label, bool isHtp, TfLiteQnnDelegateOptions& qopt) -> bool {
    TfLiteDelegate* del = TfLiteQnnDelegateCreate(&qopt);
    if (!del) return false;
    auto* opts = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetNumThreads(opts, 4);
    TfLiteInterpreterOptionsAddDelegate(opts, del);
    TfLiteInterpreter* interp = TfLiteInterpreterCreate(e->model, opts);
    TfLiteInterpreterOptionsDelete(opts);
    if (interp && TfLiteInterpreterAllocateTensors(interp) == kTfLiteOk) {
      e->qnn = del;
      e->interp = interp;
      if (bindTensors(e)) {
        e->usingQnn = true;
        e->usingHtp = isHtp;
        e->backendName = label;
        e->ready = true;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        LCLOG("LaserCNN %s delegate ready in %.0f ms (%dx%d)", label, ms, CNN_W, CNN_H);
        return true;
      }
      e->qnn = nullptr;
      e->interp = nullptr;
    }
    if (interp) TfLiteInterpreterDelete(interp);
    TfLiteQnnDelegateDelete(del);
    return false;
  };

  // Tier 1: Qualcomm Hexagon HTP FP16 NPU (Unsigned PD) — post-processing runs after VIO stops,
  // so Hexagon HTP HMX has 100% exclusive bandwidth for full-resolution 960x720 inference.
  {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kHtpBackend;
    std::string backend = skelDir + "/libQnnHtp.so";
    std::string token = tokenBase + "_htp";
    qopt.library_path = backend.c_str();
    qopt.skel_library_dir = skelDir.c_str();
    qopt.cache_dir = cacheDir.c_str();
    qopt.model_token = token.c_str();
    qopt.htp_options.performance_mode = kHtpBurst;
    qopt.htp_options.precision = kHtpFp16;
    qopt.htp_options.pd_session = kHtpUnsignedPd;
    qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
    qopt.htp_options.useConvHmx = true;
    qopt.htp_options.useFoldRelu = true;
    qopt.log_level = kLogLevelWarn;
    if (tryDelegate("QNN-HTP", true, qopt)) return true;
  }

  // Tier 2: Qualcomm Hexagon HTP FP16 NPU (Signed PD fallback).
  {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kHtpBackend;
    std::string backend = skelDir + "/libQnnHtp.so";
    std::string token = tokenBase + "_htp_s";
    qopt.library_path = backend.c_str();
    qopt.skel_library_dir = skelDir.c_str();
    qopt.cache_dir = cacheDir.c_str();
    qopt.model_token = token.c_str();
    qopt.htp_options.performance_mode = kHtpBurst;
    qopt.htp_options.precision = kHtpFp16;
    qopt.htp_options.pd_session = kHtpSignedPd;
    qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
    qopt.htp_options.useConvHmx = true;
    qopt.htp_options.useFoldRelu = true;
    qopt.log_level = kLogLevelWarn;
    if (tryDelegate("QNN-HTP-Signed", true, qopt)) return true;
  }

  // Tier 3: Qualcomm Adreno GPU FP16 delegate fallback.
  {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kGpuBackend;
    std::string backend = skelDir + "/libQnnGpu.so";
    std::string gpuCache = cacheDir + "/gpu_fp16";
    mkdir(gpuCache.c_str(), 0755);
    qopt.library_path = backend.c_str();
    qopt.gpu_options.precision = kGpuFp16;
    qopt.gpu_options.performance_mode = kGpuHigh;
    qopt.gpu_options.kernel_repo_dir = gpuCache.c_str();
    qopt.log_level = kLogLevelWarn;
    if (tryDelegate("QNN-GPU-FP16", false, qopt)) return true;
  }

  // Tier 4: Qualcomm Adreno GPU FP32 delegate fallback.
  {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kGpuBackend;
    std::string backend = skelDir + "/libQnnGpu.so";
    std::string gpuCache = cacheDir + "/gpu_fp32";
    mkdir(gpuCache.c_str(), 0755);
    qopt.library_path = backend.c_str();
    qopt.gpu_options.precision = kGpuFp32;
    qopt.gpu_options.performance_mode = kGpuHigh;
    qopt.gpu_options.kernel_repo_dir = gpuCache.c_str();
    qopt.log_level = kLogLevelWarn;
    if (tryDelegate("QNN-GPU", false, qopt)) return true;
  }

  return false;
}

inline void writePhysicsPixel(float rf, float gf, float bf, bool isGreen, float* dst4, float* outExcess) {
  const float prim = isGreen ? gf : rf;
  const float opp = isGreen ? std::max(rf, bf) : std::max(gf, bf);
  const float excess = std::max(0.f, prim - opp);
  const float luma = 0.299f * rf + 0.587f * gf + 0.114f * bf;
  dst4[0] = prim;
  dst4[1] = opp;
  dst4[2] = excess;
  dst4[3] = luma;
  if (outExcess) *outExcess = excess;
}

void fillPhysicsInputFromArgb(
    const uint32_t* argb, int srcW, int srcH, bool isGreen,
    float* dstNhwc4, float* dstExcess) {
  constexpr float kInv255 = 1.0f / 255.0f;
  if (srcW == CNN_W && srcH == CNN_H) {
    for (int i = 0; i < CNN_N; ++i) {
      const uint32_t p = argb[i];
      const float rf = static_cast<float>((p >> 16) & 0xFFu) * kInv255;
      const float gf = static_cast<float>((p >> 8) & 0xFFu) * kInv255;
      const float bf = static_cast<float>(p & 0xFFu) * kInv255;
      writePhysicsPixel(rf, gf, bf, isGreen, dstNhwc4 + i * 4, dstExcess ? (dstExcess + i) : nullptr);
    }
    return;
  }

  // Bilinear resize when source resolution differs from 384x288.
  const float sx = static_cast<float>(srcW) / static_cast<float>(CNN_W);
  const float sy = static_cast<float>(srcH) / static_cast<float>(CNN_H);
  for (int dy = 0; dy < CNN_H; ++dy) {
    const float fy = std::clamp((dy + 0.5f) * sy - 0.5f, 0.f, static_cast<float>(srcH - 1));
    const int y0 = static_cast<int>(fy);
    const int y1 = std::min(srcH - 1, y0 + 1);
    const float wy = fy - static_cast<float>(y0);
    const uint32_t* row0 = argb + (size_t)y0 * srcW;
    const uint32_t* row1 = argb + (size_t)y1 * srcW;
    for (int dx = 0; dx < CNN_W; ++dx) {
      const float fx = std::clamp((dx + 0.5f) * sx - 0.5f, 0.f, static_cast<float>(srcW - 1));
      const int x0 = static_cast<int>(fx);
      const int x1 = std::min(srcW - 1, x0 + 1);
      const float wx = fx - static_cast<float>(x0);
      const uint32_t p00 = row0[x0], p10 = row0[x1], p01 = row1[x0], p11 = row1[x1];
      const float w00 = (1.f - wx) * (1.f - wy);
      const float w10 = wx * (1.f - wy);
      const float w01 = (1.f - wx) * wy;
      const float w11 = wx * wy;
      const float rf = (w00 * ((p00 >> 16) & 0xFFu) + w10 * ((p10 >> 16) & 0xFFu) +
                        w01 * ((p01 >> 16) & 0xFFu) + w11 * ((p11 >> 16) & 0xFFu)) * kInv255;
      const float gf = (w00 * ((p00 >> 8) & 0xFFu) + w10 * ((p10 >> 8) & 0xFFu) +
                        w01 * ((p01 >> 8) & 0xFFu) + w11 * ((p11 >> 8) & 0xFFu)) * kInv255;
      const float bf = (w00 * (p00 & 0xFFu) + w10 * (p10 & 0xFFu) +
                        w01 * (p01 & 0xFFu) + w11 * (p11 & 0xFFu)) * kInv255;
      const int idx = dy * CNN_W + dx;
      writePhysicsPixel(rf, gf, bf, isGreen, dstNhwc4 + idx * 4, dstExcess ? (dstExcess + idx) : nullptr);
    }
  }
}

bool outputIsFiniteAndValid(const std::vector<float>& out) {
  for (size_t i = 0; i < out.size(); ++i) {
    const float v = out[i];
    if (!std::isfinite(v) || v < -0.05f || v > 1.05f) return false;
  }
  return true;
}

/**
 * Full-coverage area-box YUV_420_888 -> 384x288 physics-channel tensor [prim, opp, excess, luma].
 * Reads directly from Camera2 DirectByteBuffers with zero intermediate NV21/ARGB/JPEG copies
 * and matches `nativeDownsampleYuvToNv21`'s exact area-box coverage so live inference sees the
 * identical input distribution as offline training/post-processing.
 */
void fillPhysicsInputFromYuv(
    const uint8_t* ySrc, jlong yCap,
    const uint8_t* uSrc, jlong uCap,
    const uint8_t* vSrc, jlong vCap,
    int yRowStride, int uvRowStride, int uvPixStride,
    int srcW, int srcH, bool isGreen,
    LaserCnnEngine* e, bool wantExcess) {
  // 1. Area-box downsample Y -> 384x288
  uint8_t* yDst = e->yDown.data();
  if (srcW == CNN_W * 5 && srcH == CNN_H * 5) {
    // Hot fast path for 1920x1440 (Fold5 default): fixed 5x5 block sum (25 pixels -> *1311 >> 15).
    for (int dy = 0; dy < CNN_H; ++dy) {
      const int sy0 = dy * 5;
      const uint8_t* r0 = ySrc + (jlong)(sy0 + 0) * yRowStride;
      const uint8_t* r1 = ySrc + (jlong)(sy0 + 1) * yRowStride;
      const uint8_t* r2 = ySrc + (jlong)(sy0 + 2) * yRowStride;
      const uint8_t* r3 = ySrc + (jlong)(sy0 + 3) * yRowStride;
      const uint8_t* r4 = ySrc + (jlong)(sy0 + 4) * yRowStride;
      if ((jlong)(sy0 + 4) * yRowStride + srcW > yCap) {
        std::memset(yDst + (size_t)dy * CNN_W, 0, CNN_W);
        continue;
      }
      uint8_t* dstRow = yDst + (size_t)dy * CNN_W;
      for (int dx = 0; dx < CNN_W; ++dx) {
        const int sx0 = dx * 5;
        uint32_t s =
            (uint32_t)r0[sx0] + r0[sx0 + 1] + r0[sx0 + 2] + r0[sx0 + 3] + r0[sx0 + 4] +
            (uint32_t)r1[sx0] + r1[sx0 + 1] + r1[sx0 + 2] + r1[sx0 + 3] + r1[sx0 + 4] +
            (uint32_t)r2[sx0] + r2[sx0 + 1] + r2[sx0 + 2] + r2[sx0 + 3] + r2[sx0 + 4] +
            (uint32_t)r3[sx0] + r3[sx0 + 1] + r3[sx0 + 2] + r3[sx0 + 3] + r3[sx0 + 4] +
            (uint32_t)r4[sx0] + r4[sx0 + 1] + r4[sx0 + 2] + r4[sx0 + 3] + r4[sx0 + 4];
        dstRow[dx] = static_cast<uint8_t>((s + 12u) / 25u);
      }
    }
  } else {
    for (int dy = 0; dy < CNN_H; ++dy) {
      const int sy0 = (dy * srcH) / CNN_H;
      const int sy1 = std::min(srcH, std::max(sy0 + 1, ((dy + 1) * srcH) / CNN_H));
      uint8_t* dstRow = yDst + (size_t)dy * CNN_W;
      for (int dx = 0; dx < CNN_W; ++dx) {
        const int sx0 = (dx * srcW) / CNN_W;
        const int sx1 = std::min(srcW, std::max(sx0 + 1, ((dx + 1) * srcW) / CNN_W));
        uint32_t sum = 0, cnt = 0;
        for (int sy = sy0; sy < sy1; ++sy) {
          const jlong rowOff = (jlong)sy * yRowStride;
          if (rowOff + sx1 > yCap) continue;
          const uint8_t* row = ySrc + rowOff;
          for (int sx = sx0; sx < sx1; ++sx) {
            sum += row[sx];
            cnt++;
          }
        }
        dstRow[dx] = cnt > 0 ? static_cast<uint8_t>((sum + (cnt >> 1)) / cnt) : 0;
      }
    }
  }

  // 2. Area-box downsample U, V -> 192x144
  constexpr int dstCw = CNN_W / 2;
  constexpr int dstCh = CNN_H / 2;
  const int srcCw = srcW / 2;
  const int srcCh = srcH / 2;
  const jlong uvMinCap = std::min(uCap, vCap);
  uint8_t* uDst = e->uDown.data();
  uint8_t* vDst = e->vDown.data();

  if (srcCw == dstCw * 5 && srcCh == dstCh * 5 && uvPixStride == 2) {
    // Fast unrolled 5x5 path for interleaved NV12/NV21 chroma (960x720 -> 192x144).
    const jlong maxColOff = (jlong)(srcCw - 1) * 2;
    for (int dy = 0; dy < dstCh; ++dy) {
      const int sy0 = dy * 5;
      uint8_t* uRow = uDst + (size_t)dy * dstCw;
      uint8_t* vRow = vDst + (size_t)dy * dstCw;
      if ((jlong)(sy0 + 4) * uvRowStride + maxColOff >= uvMinCap) {
        std::memset(uRow, 128, dstCw);
        std::memset(vRow, 128, dstCw);
        continue;
      }
      const uint8_t* u0 = uSrc + (jlong)(sy0 + 0) * uvRowStride;
      const uint8_t* u1 = uSrc + (jlong)(sy0 + 1) * uvRowStride;
      const uint8_t* u2 = uSrc + (jlong)(sy0 + 2) * uvRowStride;
      const uint8_t* u3 = uSrc + (jlong)(sy0 + 3) * uvRowStride;
      const uint8_t* u4 = uSrc + (jlong)(sy0 + 4) * uvRowStride;
      const uint8_t* v0 = vSrc + (jlong)(sy0 + 0) * uvRowStride;
      const uint8_t* v1 = vSrc + (jlong)(sy0 + 1) * uvRowStride;
      const uint8_t* v2 = vSrc + (jlong)(sy0 + 2) * uvRowStride;
      const uint8_t* v3 = vSrc + (jlong)(sy0 + 3) * uvRowStride;
      const uint8_t* v4 = vSrc + (jlong)(sy0 + 4) * uvRowStride;
      for (int dx = 0; dx < dstCw; ++dx) {
        const int off = dx * 10;
        const uint32_t su =
            (uint32_t)u0[off] + u0[off + 2] + u0[off + 4] + u0[off + 6] + u0[off + 8] +
            (uint32_t)u1[off] + u1[off + 2] + u1[off + 4] + u1[off + 6] + u1[off + 8] +
            (uint32_t)u2[off] + u2[off + 2] + u2[off + 4] + u2[off + 6] + u2[off + 8] +
            (uint32_t)u3[off] + u3[off + 2] + u3[off + 4] + u3[off + 6] + u3[off + 8] +
            (uint32_t)u4[off] + u4[off + 2] + u4[off + 4] + u4[off + 6] + u4[off + 8];
        const uint32_t sv =
            (uint32_t)v0[off] + v0[off + 2] + v0[off + 4] + v0[off + 6] + v0[off + 8] +
            (uint32_t)v1[off] + v1[off + 2] + v1[off + 4] + v1[off + 6] + v1[off + 8] +
            (uint32_t)v2[off] + v2[off + 2] + v2[off + 4] + v2[off + 6] + v2[off + 8] +
            (uint32_t)v3[off] + v3[off + 2] + v3[off + 4] + v3[off + 6] + v3[off + 8] +
            (uint32_t)v4[off] + v4[off + 2] + v4[off + 4] + v4[off + 6] + v4[off + 8];
        uRow[dx] = static_cast<uint8_t>((su + 12u) / 25u);
        vRow[dx] = static_cast<uint8_t>((sv + 12u) / 25u);
      }
    }
  } else {
    for (int dy = 0; dy < dstCh; ++dy) {
      const int sy0 = (dy * srcCh) / dstCh;
      const int sy1 = std::min(srcCh, std::max(sy0 + 1, ((dy + 1) * srcCh) / dstCh));
      uint8_t* uRow = uDst + (size_t)dy * dstCw;
      uint8_t* vRow = vDst + (size_t)dy * dstCw;
      for (int dx = 0; dx < dstCw; ++dx) {
        const int sx0 = (dx * srcCw) / dstCw;
        const int sx1 = std::min(srcCw, std::max(sx0 + 1, ((dx + 1) * srcCw) / dstCw));
        uint32_t sumU = 0, sumV = 0, cnt = 0;
        for (int sy = sy0; sy < sy1; ++sy) {
          const jlong rowOff = (jlong)sy * uvRowStride;
          for (int sx = sx0; sx < sx1; ++sx) {
            const jlong idx = rowOff + (jlong)sx * uvPixStride;
            if (idx >= uvMinCap) continue;
            sumU += uSrc[idx];
            sumV += vSrc[idx];
            cnt++;
          }
        }
        if (cnt > 0) {
          uRow[dx] = static_cast<uint8_t>((sumU + (cnt >> 1)) / cnt);
          vRow[dx] = static_cast<uint8_t>((sumV + (cnt >> 1)) / cnt);
        } else {
          uRow[dx] = 128;
          vRow[dx] = 128;
        }
      }
    }
  }

  // 3. Fused JFIF BT.601 YUV -> RGB -> physics 4-channel tensor [prim, opp, excess, luma]
  constexpr float kInv255 = 1.0f / 255.0f;
  float* dst4 = e->inBuf.data();
  float* dstEx = wantExcess ? e->excessBuf.data() : nullptr;
  for (int dy = 0; dy < CNN_H; ++dy) {
    const uint8_t* yRow = yDst + (size_t)dy * CNN_W;
    const uint8_t* uRow = uDst + (size_t)(dy >> 1) * dstCw;
    const uint8_t* vRow = vDst + (size_t)(dy >> 1) * dstCw;
    const int base = dy * CNN_W;
    for (int dx = 0; dx < CNN_W; ++dx) {
      const int yv = yRow[dx];
      const int cb = (int)uRow[dx >> 1] - 128;
      const int cr = (int)vRow[dx >> 1] - 128;
      const int r = std::clamp(yv + ((359 * cr + 128) >> 8), 0, 255);
      const int g = std::clamp(yv - ((88 * cb + 183 * cr + 128) >> 8), 0, 255);
      const int b = std::clamp(yv + ((454 * cb + 128) >> 8), 0, 255);
      const int idx = base + dx;
      writePhysicsPixel(
          r * kInv255, g * kInv255, b * kInv255, isGreen,
          dst4 + (size_t)idx * 4,
          dstEx ? (dstEx + idx) : nullptr);
    }
  }
}

int invokeLoadedInput(LaserCnnEngine* e) {
  auto runOnce = [&]() -> int {
    if (TfLiteTensorCopyFromBuffer(e->inTensor, e->inBuf.data(),
                                   e->inBuf.size() * sizeof(float)) != kTfLiteOk) {
      return -6;
    }
    if (TfLiteInterpreterInvoke(e->interp) != kTfLiteOk) {
      return -7;
    }
    if (TfLiteTensorCopyToBuffer(e->outTensor, e->outBuf.data(),
                                 e->outBuf.size() * sizeof(float)) != kTfLiteOk) {
      return -8;
    }
    if (!outputIsFiniteAndValid(e->outBuf)) {
      return -9;
    }
    return 0;
  };

  int rc = runOnce();
  if (rc == 0) return 0;

  // If HTP fails invoke or emits non-finite values at full resolution, drop down to QNN-GPU-FP16 first.
  if (e->usingHtp && !e->gpuFallbackTried) {
    e->gpuFallbackTried = true;
    LCLOGW("Invoke/output issue (rc=%d) on %s; switching to QNN-GPU-FP16", rc, e->backendName.c_str());
    if (initGpuFp16Fallback(e)) {
      rc = runOnce();
      if (rc == 0) return 0;
    }
  }

  // Final safety fallback to CPU-4T if any QNN backend fails at runtime.
  if (e->usingQnn && !e->nanFallbackDone) {
    e->nanFallbackDone = true;
    LCLOGW("Invoke/output issue (rc=%d) on %s; switching to CPU-4T", rc, e->backendName.c_str());
    if (initCpuFallback(e)) {
      rc = runOnce();
      if (rc == 0) return 0;
    }
  }
  return rc;
}

}  // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_LaserCnnNpu_nativeInit(
    JNIEnv* env, jclass, jstring libDirJ, jstring modelPathJ) {
  const char* libDir = libDirJ ? env->GetStringUTFChars(libDirJ, nullptr) : nullptr;
  const char* modelPath = modelPathJ ? env->GetStringUTFChars(modelPathJ, nullptr) : nullptr;
  if (!modelPath) {
    if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
    return JNI_FALSE;
  }

  std::lock_guard<std::mutex> lk(g_mtx);
  if (g_eng && g_eng->ready && g_eng->savedModelPath == modelPath) {
    if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
    env->ReleaseStringUTFChars(modelPathJ, modelPath);
    return JNI_TRUE;
  }
  if (g_eng) {
    destroyAll(g_eng);
    g_eng = nullptr;
  }

  auto t0 = std::chrono::steady_clock::now();
  std::ifstream ifs(modelPath, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    LCLOGW("cannot open model file: %s", modelPath);
    if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
    env->ReleaseStringUTFChars(modelPathJ, modelPath);
    return JNI_FALSE;
  }
  const std::streamsize sz = ifs.tellg();
  constexpr std::streamsize kMaxModelBytes = 256LL * 1024LL * 1024LL;
  if (sz <= 0 || sz > kMaxModelBytes) {
    LCLOGW("invalid model size (%lld) for %s", (long long)sz, modelPath);
    if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
    env->ReleaseStringUTFChars(modelPathJ, modelPath);
    return JNI_FALSE;
  }
  ifs.seekg(0, std::ios::beg);
  auto* e = new LaserCnnEngine();
  e->savedLibDir = libDir ? libDir : "";
  e->savedModelPath = modelPath;
  e->modelBytes.resize(static_cast<size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(e->modelBytes.data()), sz)) {
    LCLOGW("failed reading model bytes (%lld)", (long long)sz);
    destroyAll(e);
    if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
    env->ReleaseStringUTFChars(modelPathJ, modelPath);
    return JNI_FALSE;
  }

  e->model = TfLiteModelCreate(e->modelBytes.data(), e->modelBytes.size());
  if (!e->model) {
    LCLOGW("TfLiteModelCreate failed");
    destroyAll(e);
    if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
    env->ReleaseStringUTFChars(modelPathJ, modelPath);
    return JNI_FALSE;
  }

  char hexBuf[16];
  std::snprintf(hexBuf, sizeof(hexBuf), "%08x", fnv1a32(e->modelBytes.data(), e->modelBytes.size()));
  std::string tokenBase = std::string("laser_stripe_unet_") + hexBuf;

  bool ok = false;
  if (libDir && libDir[0] != '\0') {
    ok = initQnnCascade(e, libDir, modelPath, tokenBase, t0);
  }
  if (!ok) {
    ok = initCpuFallback(e);
  }
  if (!ok) {
    destroyAll(e);
    if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
    env->ReleaseStringUTFChars(modelPathJ, modelPath);
    return JNI_FALSE;
  }

  g_eng = e;
  if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
  env->ReleaseStringUTFChars(modelPathJ, modelPath);
  return JNI_TRUE;
}

JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_LaserCnnNpu_nativeBackend(JNIEnv* env, jclass) {
  std::lock_guard<std::mutex> lk(g_mtx);
  const char* name = (g_eng && g_eng->ready) ? g_eng->backendName.c_str() : "OFF";
  return env->NewStringUTF(name);
}

JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_LaserCnnNpu_nativeIsHardwareAccelerated(JNIEnv*, jclass) {
  std::lock_guard<std::mutex> lk(g_mtx);
  return (g_eng && g_eng->ready && g_eng->usingQnn) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jdouble JNICALL
Java_com_rawmechatronics_easyscanner_LaserCnnNpu_nativeSegmentArgb(
    JNIEnv* env, jclass,
    jintArray argbJ, jint srcW, jint srcH, jboolean isGreen,
    jfloatArray outProbJ, jfloatArray outExcessJ) {
  if (!argbJ || !outProbJ || srcW <= 0 || srcH <= 0) return -1.0;
  if (static_cast<int64_t>(env->GetArrayLength(argbJ)) < static_cast<int64_t>(srcW) * srcH) return -2.0;
  if (env->GetArrayLength(outProbJ) < CNN_N) return -3.0;
  const bool wantExcess = (outExcessJ != nullptr && env->GetArrayLength(outExcessJ) >= CNN_N);

  std::lock_guard<std::mutex> lk(g_mtx);
  if (!g_eng || !g_eng->ready || !g_eng->interp) return -4.0;

  jint* argbPtr = env->GetIntArrayElements(argbJ, nullptr);
  if (!argbPtr) return -5.0;

  auto t0 = std::chrono::steady_clock::now();
  fillPhysicsInputFromArgb(
      reinterpret_cast<const uint32_t*>(argbPtr), srcW, srcH, isGreen == JNI_TRUE,
      g_eng->inBuf.data(), wantExcess ? g_eng->excessBuf.data() : nullptr);
  env->ReleaseIntArrayElements(argbJ, argbPtr, JNI_ABORT);

  const int rc = invokeLoadedInput(g_eng);
  if (rc != 0) return static_cast<double>(rc);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  env->SetFloatArrayRegion(outProbJ, 0, CNN_N, g_eng->outBuf.data());
  if (wantExcess) {
    env->SetFloatArrayRegion(outExcessJ, 0, CNN_N, g_eng->excessBuf.data());
  }
  return ms;
}

/**
 * Zero-copy live YUV_420_888 -> Hexagon HTP NPU segmentation (~4.5 ms total on Fold5).
 * Safe to invoke concurrently with CPU laser.rs processing since it reads DirectByteBuffers
 * read-only and never touches Java Buffer positions.
 */
JNIEXPORT jdouble JNICALL
Java_com_rawmechatronics_easyscanner_LaserCnnNpu_nativeSegmentYuv(
    JNIEnv* env, jclass,
    jobject yBufObj, jobject uBufObj, jobject vBufObj,
    jint yRowStride, jint uvRowStride, jint uvPixStride,
    jint srcW, jint srcH, jboolean isGreen,
    jfloatArray outProbJ, jfloatArray outExcessJ, jintArray outRoi5J) {
  if (!yBufObj || !uBufObj || !vBufObj || !outProbJ || srcW <= 0 || srcH <= 0 ||
      yRowStride <= 0 || uvRowStride <= 0 || uvPixStride <= 0) {
    return -1.0;
  }
  if (env->GetArrayLength(outProbJ) < CNN_N) return -3.0;
  const bool wantExcess = (outExcessJ != nullptr && env->GetArrayLength(outExcessJ) >= CNN_N);
  const bool wantRoi = (outRoi5J != nullptr && env->GetArrayLength(outRoi5J) >= 5);

  const auto* ySrc = static_cast<const uint8_t*>(env->GetDirectBufferAddress(yBufObj));
  const auto* uSrc = static_cast<const uint8_t*>(env->GetDirectBufferAddress(uBufObj));
  const auto* vSrc = static_cast<const uint8_t*>(env->GetDirectBufferAddress(vBufObj));
  const jlong yCap = env->GetDirectBufferCapacity(yBufObj);
  const jlong uCap = env->GetDirectBufferCapacity(uBufObj);
  const jlong vCap = env->GetDirectBufferCapacity(vBufObj);
  if (!ySrc || !uSrc || !vSrc || yCap <= 0 || uCap <= 0 || vCap <= 0) return -2.0;

  std::lock_guard<std::mutex> lk(g_mtx);
  if (!g_eng || !g_eng->ready || !g_eng->interp) return -4.0;

  auto t0 = std::chrono::steady_clock::now();
  fillPhysicsInputFromYuv(
      ySrc, yCap, uSrc, uCap, vSrc, vCap,
      yRowStride, uvRowStride, uvPixStride,
      srcW, srcH, isGreen == JNI_TRUE,
      g_eng, wantExcess);

  const int rc = invokeLoadedInput(g_eng);
  if (rc != 0) return static_cast<double>(rc);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  constexpr float kRoiProbThresh = 0.16f;
  bool skipArrayCopy = false;
  if (wantRoi) {
    int minU = CNN_W, minV = CNN_H, maxU = -1, maxV = -1;
    float maxP = 0.f;
    const float* p = g_eng->outBuf.data();
    for (int y = 0; y < CNN_H; ++y) {
      const float* row = p + (size_t)y * CNN_W;
      for (int x = 0; x < CNN_W; ++x) {
        const float pv = row[x];
        if (pv > maxP) maxP = pv;
        if (pv >= kRoiProbThresh) {
          if (x < minU) minU = x;
          if (x > maxU) maxU = x;
          if (y < minV) minV = y;
          if (y > maxV) maxV = y;
        }
      }
    }
    const jint roi5[5] = {
        minU, minV, maxU, maxV,
        std::clamp(static_cast<int>(std::lround(maxP * 10000.f)), 0, 10000),
    };
    env->SetIntArrayRegion(outRoi5J, 0, 5, roi5);
    // When no laser pixel exceeds kRoiProbThresh (< BRIDGE_PROB_THRESH 0.20), caller fast-paths
    // directly with empty laser layers and avoids copying 884 KB across JNI every frame.
    skipArrayCopy = (maxU < minU || maxP < kRoiProbThresh);
  }

  if (!skipArrayCopy) {
    env->SetFloatArrayRegion(outProbJ, 0, CNN_N, g_eng->outBuf.data());
    if (wantExcess) {
      env->SetFloatArrayRegion(outExcessJ, 0, CNN_N, g_eng->excessBuf.data());
    }
  }
  return ms;
}

/**
 * Full-coverage area-box YUV_420_888 -> compact NV21 downsampler (e.g. 1920x1440 -> 384x288).
 * Runs in <0.4 ms on Snapdragon 8 Gen 2 so 60 FPS capture never drops frames and thin 2-px laser
 * lines are never skipped by naive strided point-sampling.
 */
JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_LaserCnnNpu_nativeDownsampleYuvToNv21(
    JNIEnv* env, jclass,
    jobject yBufObj, jobject uBufObj, jobject vBufObj,
    jint yRowStride, jint uvRowStride, jint uvPixStride,
    jint srcW, jint srcH, jint dstW, jint dstH,
    jbyteArray outNv21J) {
  if (!yBufObj || !uBufObj || !vBufObj || !outNv21J) return JNI_FALSE;
  if (srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0 || (dstW & 1) || (dstH & 1) ||
      yRowStride <= 0 || uvRowStride <= 0 || uvPixStride <= 0) {
    return JNI_FALSE;
  }
  const int dstYSize = dstW * dstH;
  const int dstTotal = dstYSize + dstYSize / 2;
  if (env->GetArrayLength(outNv21J) < dstTotal) return JNI_FALSE;

  const auto* ySrc = static_cast<const uint8_t*>(env->GetDirectBufferAddress(yBufObj));
  const auto* uSrc = static_cast<const uint8_t*>(env->GetDirectBufferAddress(uBufObj));
  const auto* vSrc = static_cast<const uint8_t*>(env->GetDirectBufferAddress(vBufObj));
  const jlong yCap = env->GetDirectBufferCapacity(yBufObj);
  const jlong uCap = env->GetDirectBufferCapacity(uBufObj);
  const jlong vCap = env->GetDirectBufferCapacity(vBufObj);
  if (!ySrc || !uSrc || !vSrc || yCap <= 0 || uCap <= 0 || vCap <= 0) return JNI_FALSE;

  jbyte* dstSigned = env->GetByteArrayElements(outNv21J, nullptr);
  if (!dstSigned) return JNI_FALSE;
  auto* dst = reinterpret_cast<uint8_t*>(dstSigned);

  // Luma Y plane: fast 1:1 row copy when native resolution matches (960x720 -> 960x720), else area-box average
  if (srcW == dstW && srcH == dstH) {
    if (yRowStride == dstW && (jlong)dstYSize <= yCap) {
      std::memcpy(dst, ySrc, static_cast<size_t>(dstYSize));
    } else {
      for (int dy = 0; dy < dstH; ++dy) {
        const jlong rowOff = (jlong)dy * yRowStride;
        uint8_t* dstRow = dst + (size_t)dy * dstW;
        if (rowOff + dstW <= yCap) {
          std::memcpy(dstRow, ySrc + rowOff, static_cast<size_t>(dstW));
        } else {
          std::memset(dstRow, 0, static_cast<size_t>(dstW));
        }
      }
    }
  } else {
    for (int dy = 0; dy < dstH; ++dy) {
      const int sy0 = (dy * srcH) / dstH;
      const int sy1 = std::min(srcH, std::max(sy0 + 1, ((dy + 1) * srcH) / dstH));
      uint8_t* dstRow = dst + (size_t)dy * dstW;
      for (int dx = 0; dx < dstW; ++dx) {
        const int sx0 = (dx * srcW) / dstW;
        const int sx1 = std::min(srcW, std::max(sx0 + 1, ((dx + 1) * srcW) / dstW));
        uint32_t sum = 0;
        uint32_t cnt = 0;
        for (int sy = sy0; sy < sy1; ++sy) {
          const jlong rowOff = (jlong)sy * yRowStride;
          if (rowOff + sx1 > yCap) continue;
          const uint8_t* row = ySrc + rowOff;
          for (int sx = sx0; sx < sx1; ++sx) {
            sum += row[sx];
            cnt++;
          }
        }
        dstRow[dx] = cnt > 0 ? static_cast<uint8_t>((sum + (cnt >> 1)) / cnt) : 0;
      }
    }
  }

  // Interleaved VU chroma plane (NV21): fast 1:1 copy when native resolution matches, else area-box average
  const int srcCw = srcW / 2;
  const int srcCh = srcH / 2;
  const int dstCw = dstW / 2;
  const int dstCh = dstH / 2;
  uint8_t* dstVu = dst + dstYSize;
  const jlong uvMinCap = std::min(uCap, vCap);

  if (srcCw == dstCw && srcCh == dstCh) {
    const bool alreadyNv21 = (uvPixStride == 2 && (vSrc + 1 == uSrc));
    const jlong maxColOff = (jlong)(dstCw - 1) * uvPixStride;
    for (int dy = 0; dy < dstCh; ++dy) {
      const jlong rowOff = (jlong)dy * uvRowStride;
      uint8_t* vuRow = dstVu + (size_t)dy * dstW;
      if (rowOff + maxColOff >= uvMinCap) {
        std::memset(vuRow, 128, static_cast<size_t>(dstW));
        continue;
      }
      if (alreadyNv21 && rowOff + dstW <= vCap) {
        std::memcpy(vuRow, vSrc + rowOff, static_cast<size_t>(dstW));
      } else {
        const uint8_t* vRow = vSrc + rowOff;
        const uint8_t* uRow = uSrc + rowOff;
        for (int dx = 0; dx < dstCw; ++dx) {
          const jlong off = (jlong)dx * uvPixStride;
          vuRow[dx * 2] = vRow[off];
          vuRow[dx * 2 + 1] = uRow[off];
        }
      }
    }
  } else {
    for (int dy = 0; dy < dstCh; ++dy) {
      const int sy0 = (dy * srcCh) / dstCh;
      const int sy1 = std::min(srcCh, std::max(sy0 + 1, ((dy + 1) * srcCh) / dstCh));
      uint8_t* vuRow = dstVu + (size_t)dy * dstW;
      for (int dx = 0; dx < dstCw; ++dx) {
        const int sx0 = (dx * srcCw) / dstCw;
        const int sx1 = std::min(srcCw, std::max(sx0 + 1, ((dx + 1) * srcCw) / dstCw));
        uint32_t sumU = 0, sumV = 0, cnt = 0;
        for (int sy = sy0; sy < sy1; ++sy) {
          const jlong rowOff = (jlong)sy * uvRowStride;
          for (int sx = sx0; sx < sx1; ++sx) {
            const jlong idx = rowOff + (jlong)sx * uvPixStride;
            if (idx >= uvMinCap) continue;
            sumU += uSrc[idx];
            sumV += vSrc[idx];
            cnt++;
          }
        }
        if (cnt > 0) {
          vuRow[dx * 2] = static_cast<uint8_t>((sumV + (cnt >> 1)) / cnt);
          vuRow[dx * 2 + 1] = static_cast<uint8_t>((sumU + (cnt >> 1)) / cnt);
        } else {
          vuRow[dx * 2] = 128;
          vuRow[dx * 2 + 1] = 128;
        }
      }
    }
  }

  env->ReleaseByteArrayElements(outNv21J, dstSigned, 0);
  return JNI_TRUE;
}

JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_LaserCnnNpu_nativeClose(JNIEnv*, jclass) {
  std::lock_guard<std::mutex> lk(g_mtx);
  if (g_eng) {
    destroyAll(g_eng);
    g_eng = nullptr;
  }
}

}  // extern "C"
