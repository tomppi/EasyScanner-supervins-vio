// Native TFLite + QNN Hexagon HTP runner for HTP-optimized cvg/RaCo variants
// (Option A: raco_fast 1.9G MACs, Option B: raco_ranker 0.67G MACs, Option C: raco_cov 4.75G MACs)
// plus XFeat hybrid keypoint fusion & PoseLib (BSD-3-Clause) 5-pt / 4-pt LO-RANSAC verification.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifndef RACO_DOWNSAMPLE_ONLY
#include <jni.h>
#include <android/log.h>
#include <sys/stat.h>

#include <mutex>
#include <string>
#include <thread>

#include <Eigen/Dense>
#include "PoseLib/robust.h"
#include "raco_object_roi.h"
#if !defined(RACO_DOWNSAMPLE_ONLY)
#include "flight_log.h"
#endif
#include "tensorflow/lite/core/c/c_api.h"
#include "QnnTFLiteDelegate.h"

#define RACO_LOG(...) __android_log_print(ANDROID_LOG_INFO, "RACOTFLITE", __VA_ARGS__)
#define RACO_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "RACOTFLITE", __VA_ARGS__)
#endif

namespace {

constexpr int RACO_W = 384;
constexpr int RACO_H = 288;
constexpr int HALF_W = RACO_W / 2;  // 192
constexpr int HALF_H = RACO_H / 2;  // 144

constexpr int VARIANT_FAST = 0;    // Opt A: in [1,288,384,3] -> score [1,288,384,1] + rank [1,144,192,1]
constexpr int VARIANT_RANKER = 1;  // Opt B: in [1,144,192,3] -> rank [1,144,192,1]
constexpr int VARIANT_COV = 2;     // Opt C: in [1,288,384,3] -> score [1,288,384,1] + aux [1,144,192,4]
constexpr int NUM_VARIANTS = 3;

constexpr int RACO_BORDER = 4;
constexpr int RACO_CANDIDATE_CAP = 2048;
constexpr float RACO_SUBPIX_TEMP = 0.5f;
constexpr float OUT_W = 640.0f;
constexpr float OUT_H = 480.0f;
constexpr float SCALE_X = OUT_W / (float)RACO_W;
constexpr float SCALE_Y = OUT_H / (float)RACO_H;

inline float clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline int clamp255(int v) {
  return v < 0 ? 0 : (v > 255 ? 255 : v);
}

#ifndef RACO_DOWNSAMPLE_ONLY
struct RaCoEngine {
  int variant = VARIANT_FAST;
  int inW = RACO_W;
  int inH = RACO_H;
  TfLiteModel* model = nullptr;
  TfLiteInterpreter* interp = nullptr;
  TfLiteDelegate* qnn = nullptr;
  TfLiteTensor* in_img = nullptr;
  const TfLiteTensor* out_score = nullptr;  // [1, 288, 384, 1] (variants 0, 2)
  const TfLiteTensor* out_aux = nullptr;    // [1, 144, 192, 1 or 4]
  int auxCh = 1;
  bool in_is_int16 = false;
  int16_t rgb_lut[256] = {0};
  std::vector<float> in_buf;
  std::vector<float> score_buf;
  std::vector<float> aux_buf;
  const float* score_ptr = nullptr;
  const float* aux_ptr = nullptr;
  std::string backendName = "OFF";
  bool ready = false;
};

std::mutex g_raco_mtx;
RaCoEngine* g_engines[NUM_VARIANTS] = {nullptr, nullptr, nullptr};

inline float softplusStable(float v) {
  if (v > 20.0f) return v;
  if (v < -20.0f) return std::exp(v);
  return std::log1p(std::exp(v));
}

void destroyInterp(RaCoEngine* e) {
  if (!e) return;
  if (e->interp) { TfLiteInterpreterDelete(e->interp); e->interp = nullptr; }
  if (e->qnn) { TfLiteQnnDelegateDelete(e->qnn); e->qnn = nullptr; }
  e->in_img = nullptr;
  e->out_score = nullptr;
  e->out_aux = nullptr;
}

bool bindTensors(RaCoEngine* e) {
  if (!e || !e->interp) return false;
  if (TfLiteInterpreterGetInputTensorCount(e->interp) < 1) return false;
  e->in_img = TfLiteInterpreterGetInputTensor(e->interp, 0);
  if (!e->in_img) return false;
  const TfLiteType inTy = TfLiteTensorType(e->in_img);
  const bool isI16 = (inTy == kTfLiteInt16);
  const bool isF32 = (inTy == kTfLiteFloat32);
  if (!isI16 && !isF32) return false;
  const size_t expectedIn = (size_t)e->inW * e->inH * 3 * (isI16 ? sizeof(int16_t) : sizeof(float));
  if (TfLiteTensorByteSize(e->in_img) != expectedIn) return false;
  e->in_is_int16 = isI16;
  if (isI16) {
    const TfLiteQuantizationParams qp = TfLiteTensorQuantizationParams(e->in_img);
    const float invScale = (qp.scale > 0.0f) ? (1.0f / qp.scale) : 32767.0f;
    for (int v = 0; v < 256; ++v) {
      const int q = (int)std::lrintf((v / 255.0f) * invScale) + qp.zero_point;
      e->rgb_lut[v] = (int16_t)(q < -32768 ? -32768 : (q > 32767 ? 32767 : q));
    }
  }

  e->out_score = nullptr;
  e->out_aux = nullptr;
  const int no = TfLiteInterpreterGetOutputTensorCount(e->interp);
  for (int i = 0; i < no; ++i) {
    const TfLiteTensor* t = TfLiteInterpreterGetOutputTensor(e->interp, i);
    if (!t || TfLiteTensorNumDims(t) != 4) continue;
    const int dh = TfLiteTensorDim(t, 1);
    const int dw = TfLiteTensorDim(t, 2);
    const int dc = TfLiteTensorDim(t, 3);
    if (dh == RACO_H && dw == RACO_W && dc == 1) {
      e->out_score = t;
    } else if (dh == HALF_H && dw == HALF_W && (dc == 1 || dc == 4)) {
      e->out_aux = t;
      e->auxCh = dc;
    }
  }

  if (e->variant == VARIANT_RANKER) return e->out_aux != nullptr && e->auxCh == 1;
  if (e->variant == VARIANT_FAST) return e->out_score != nullptr && e->out_aux != nullptr && e->auxCh == 1;
  if (e->variant == VARIANT_COV) return e->out_score != nullptr && e->out_aux != nullptr && e->auxCh == 4;
  return false;
}

bool sanityCheckEngine(RaCoEngine* e) {
  if (!e || !e->interp || !e->in_img || !e->out_aux) return false;
  if (!e->in_is_int16) e->in_buf.resize((size_t)e->inW * e->inH * 3);
  if (e->out_score) e->score_buf.resize((size_t)RACO_W * RACO_H);
  e->aux_buf.resize((size_t)HALF_W * HALF_H * e->auxCh);

  if (e->in_is_int16) {
    auto* dst16 = static_cast<int16_t*>(TfLiteTensorData(e->in_img));
    if (!dst16) return false;
    for (int y = 0; y < e->inH; ++y) {
      for (int x = 0; x < e->inW; ++x) {
        const float u = (float)x / (float)(e->inW - 1);
        const float v = (float)y / (float)(e->inH - 1);
        const float checker = (((x / 12) + (y / 12)) & 1) ? 0.85f : 0.15f;
        const int r = std::min(255, std::max(0, (int)((0.5f * checker + 0.5f * u) * 255.0f)));
        const int g = std::min(255, std::max(0, (int)((0.5f * checker + 0.5f * v) * 255.0f)));
        const int b = std::min(255, std::max(0, (int)((0.5f * checker + 0.25f * (u + v)) * 255.0f)));
        const size_t idx = ((size_t)y * e->inW + x) * 3;
        dst16[idx + 0] = e->rgb_lut[r];
        dst16[idx + 1] = e->rgb_lut[g];
        dst16[idx + 2] = e->rgb_lut[b];
      }
    }
  } else {
    for (int y = 0; y < e->inH; ++y) {
      for (int x = 0; x < e->inW; ++x) {
        const float u = (float)x / (float)(e->inW - 1);
        const float v = (float)y / (float)(e->inH - 1);
        const float checker = (((x / 12) + (y / 12)) & 1) ? 0.85f : 0.15f;
        const size_t idx = ((size_t)y * e->inW + x) * 3;
        e->in_buf[idx + 0] = 0.5f * checker + 0.5f * u;
        e->in_buf[idx + 1] = 0.5f * checker + 0.5f * v;
        e->in_buf[idx + 2] = 0.5f * checker + 0.25f * (u + v);
      }
    }
    if (TfLiteTensorCopyFromBuffer(e->in_img, e->in_buf.data(), e->in_buf.size() * sizeof(float)) != kTfLiteOk) return false;
  }
  if (TfLiteInterpreterInvoke(e->interp) != kTfLiteOk) return false;
  if (e->out_score &&
      TfLiteTensorCopyToBuffer(e->out_score, e->score_buf.data(), e->score_buf.size() * sizeof(float)) != kTfLiteOk) {
    return false;
  }
  if (TfLiteTensorCopyToBuffer(e->out_aux, e->aux_buf.data(), e->aux_buf.size() * sizeof(float)) != kTfLiteOk) return false;

  double rMin = 1e30, rMax = -1e30;
  for (int y = 2; y < HALF_H - 2; y += 2) {
    for (int x = 2; x < HALF_W - 2; x += 2) {
      const float* p = e->aux_buf.data() + ((size_t)y * HALF_W + x) * e->auxCh;
      for (int c = 0; c < e->auxCh; ++c) {
        if (!std::isfinite(p[c])) return false;
      }
      if (p[0] < rMin) rMin = p[0];
      if (p[0] > rMax) rMax = p[0];
    }
  }
  if ((rMax - rMin) <= 1e-3) return false;

  if (e->out_score) {
    double sMin = 1e30, sMax = -1e30;
    for (int y = RACO_BORDER; y < RACO_H - RACO_BORDER; y += 4) {
      for (int x = RACO_BORDER; x < RACO_W - RACO_BORDER; x += 4) {
        const float s = e->score_buf[(size_t)y * RACO_W + x];
        if (!std::isfinite(s)) return false;
        if (s < sMin) sMin = s;
        if (s > sMax) sMax = s;
      }
    }
    if ((sMax - sMin) <= 1e-3) return false;
  }
  return true;
}

const char* variantTokenName(int variant) {
  switch (variant) {
    case VARIANT_FAST: return "raco_fast_v8_w8a16_i16";
    case VARIANT_RANKER: return "raco_ranker_v8_w8a16_i16";
    case VARIANT_COV: return "raco_cov_v8_w8a16_i16";
    default: return "raco_v8_w8a16_i16";
  }
}

bool initRaCoCascade(RaCoEngine* e, const char* libDir, const char* modelPath) {
  auto t0 = std::chrono::steady_clock::now();
  std::string skelDir(libDir ? libDir : "");
  std::string modelStr(modelPath ? modelPath : "");
  auto slash = modelStr.find_last_of('/');
  std::string cacheDir = (slash != std::string::npos ? modelStr.substr(0, slash) : ".") + "/qnn-cache";
  mkdir(cacheDir.c_str(), 0755);
  const std::string vTok(variantTokenName(e->variant));

  auto tryQnn = [&](const char* label, TfLiteQnnDelegateOptions& qopt) -> bool {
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
      e->backendName = label;
      if (bindTensors(e) && sanityCheckEngine(e)) {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        RACO_LOG("RaCo[v%d] %s ready in %.0f ms", e->variant, label, ms);
        supervins::flightSetStatus("NPU_RACO", supervins::SubsysState::OK,
                                   "v%d %s ready (%.0fms)", e->variant, label, ms);
        supervins::flightLog(supervins::FlightLevel::OK, "NPU_RACO",
                             "RaCo[v%d] %s initialized in %.0f ms", e->variant, label, ms);
        return true;
      }
      destroyInterp(e);
      return false;
    }
    if (interp) TfLiteInterpreterDelete(interp);
    TfLiteQnnDelegateDelete(del);
    return false;
  };

  if (!skelDir.empty()) {
    // Tier 1: QNN Hexagon HTP W8A16 Quantized + HMX + O3 + 8MB VTCM + 4 HVX threads (Unsigned PD)
    // Tier 1: QNN Hexagon HTP W8A16 Quantized + HMX + O3 (Unsigned PD; note DLBC is unsupported on HTP V73)
    {
      auto qopt = TfLiteQnnDelegateOptionsDefault();
      qopt.backend_type = kHtpBackend;
      std::string backend = skelDir + "/libQnnHtp.so";
      std::string token = vTok + "_htp_q_o3_hmx";
      qopt.library_path = backend.c_str();
      qopt.skel_library_dir = skelDir.c_str();
      qopt.cache_dir = cacheDir.c_str();
      qopt.model_token = token.c_str();
      qopt.htp_options.performance_mode = kHtpBalanced;
      qopt.htp_options.precision = kHtpQuantized;
      qopt.htp_options.pd_session = kHtpUnsignedPd;
      qopt.htp_options.optimization_strategy = kHtpOptimizeForInferenceO3;
      qopt.htp_options.useConvHmx = true;
      qopt.htp_options.useFoldRelu = true;
      qopt.htp_options.vtcm_size = 8;
      qopt.htp_options.num_hvx_threads = 4;
      qopt.graph_priority = kQnnPriorityHigh;
      qopt.log_level = kLogLevelWarn;
      if (tryQnn("QNN-HTP-W8A16", qopt)) return true;
    }
    // Tier 2: QNN Hexagon HTP W8A16 Quantized + HMX + O2 (Unsigned PD)
    {
      auto qopt = TfLiteQnnDelegateOptionsDefault();
      qopt.backend_type = kHtpBackend;
      std::string backend = skelDir + "/libQnnHtp.so";
      std::string token = vTok + "_htp_q_o2_hmx";
      qopt.library_path = backend.c_str();
      qopt.skel_library_dir = skelDir.c_str();
      qopt.cache_dir = cacheDir.c_str();
      qopt.model_token = token.c_str();
      qopt.htp_options.performance_mode = kHtpBalanced;
      qopt.htp_options.precision = kHtpQuantized;
      qopt.htp_options.pd_session = kHtpUnsignedPd;
      qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
      qopt.htp_options.useConvHmx = true;
      qopt.htp_options.useFoldRelu = true;
      qopt.htp_options.vtcm_size = 8;
      qopt.htp_options.num_hvx_threads = 4;
      qopt.graph_priority = kQnnPriorityHigh;
      qopt.log_level = kLogLevelWarn;
      if (tryQnn("QNN-HTP-W8A16", qopt)) return true;
    }
    // Tier 3: QNN Hexagon HTP W8A16 Quantized (Signed PD)
    {
      auto qopt = TfLiteQnnDelegateOptionsDefault();
      qopt.backend_type = kHtpBackend;
      std::string backend = skelDir + "/libQnnHtp.so";
      std::string token = vTok + "_htp_q_signed";
      qopt.library_path = backend.c_str();
      qopt.skel_library_dir = skelDir.c_str();
      qopt.cache_dir = cacheDir.c_str();
      qopt.model_token = token.c_str();
      qopt.htp_options.performance_mode = kHtpBalanced;
      qopt.htp_options.precision = kHtpQuantized;
      qopt.htp_options.pd_session = kHtpSignedPd;
      qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
      qopt.htp_options.useConvHmx = true;
      qopt.htp_options.useFoldRelu = true;
      qopt.graph_priority = kQnnPriorityHigh;
      qopt.log_level = kLogLevelWarn;
      if (tryQnn("QNN-HTP-W8A16-S", qopt)) return true;
    }
    // Tier 4: QNN Adreno GPU FP16
    {
      auto qopt = TfLiteQnnDelegateOptionsDefault();
      qopt.backend_type = kGpuBackend;
      std::string backend = skelDir + "/libQnnGpu.so";
      std::string gpuCache = cacheDir + "/gpu_" + vTok;
      mkdir(gpuCache.c_str(), 0755);
      qopt.library_path = backend.c_str();
      qopt.gpu_options.precision = kGpuFp16;
      qopt.gpu_options.performance_mode = kGpuHigh;
      qopt.gpu_options.kernel_repo_dir = gpuCache.c_str();
      qopt.log_level = kLogLevelWarn;
      if (tryQnn("QNN-GPU", qopt)) return true;
    }
  }

  __android_log_print(
      ANDROID_LOG_ERROR, "RACOTFLITE",
      "RaCo[v%d] QNN HTP/GPU delegate FAILED — CPU XNNPACK fallback disabled!", e->variant);
  supervins::flightSetStatus("NPU_RACO", supervins::SubsysState::FAIL,
                             "RaCo[v%d] QNN HTP/GPU delegate FAILED", e->variant);
  supervins::flightLog(supervins::FlightLevel::FAIL, "NPU_RACO",
                       "RaCo[v%d] QNN HTP/GPU delegate FAILED (CPU fallback disabled)", e->variant);
  return false;
}
#endif  // !RACO_DOWNSAMPLE_ONLY

// 1D exact pixel-center area/box-filter span in Q8 fixed point (256 == full pixel weight 1.0).
// For downsampling (scale >= 1.0): integrates exact continuous overlap over
// `[roi0 + d * scale, roi0 + (d + 1) * scale]` so destination pixel center `(d + 0.5)` maps to
// source pixel center `roi0 + (d + 0.5) * scale - 0.5` with zero 0.5-px bias and full anti-aliasing.
// For upsampling (scale < 1.0, e.g. UV when srcW = 640 -> dstW = 384): exact pixel-center bilinear.
struct AreaSpan {
  int start = 0;
  int count = 1;
  uint16_t wFirst = 256;
  uint16_t wLast = 0;
  uint32_t sumW = 256;
  uint32_t mulX = 65536;  // round(2^28 / (16 * sumW)) for Q4*Q8 -> Q0 reduction
};

inline void buildAreaSpans(
    float roi0, float scale, int srcLen, int dstLen, AreaSpan* out, bool& allUniformBox) {
  allUniformBox = (scale >= 1.0f);
  for (int d = 0; d < dstLen; ++d) {
    AreaSpan sp;
    if (scale < 1.0f) {
      const float cx = clampf(roi0 + ((float)d + 0.5f) * scale - 0.5f, 0.0f, (float)(srcLen - 1));
      const int x0 = std::clamp((int)std::floor(cx), 0, srcLen - 1);
      const int x1 = std::min(srcLen - 1, x0 + 1);
      const float frac = cx - (float)x0;
      const uint16_t w1 = (uint16_t)std::clamp((int)std::lround(frac * 256.0f), 0, 256);
      const uint16_t w0 = (uint16_t)(256u - w1);
      if (x0 == x1 || w1 == 0) {
        sp.start = x0;
        sp.count = 1;
        sp.wFirst = 256;
        sp.wLast = 0;
        sp.sumW = 256;
      } else if (w0 == 0) {
        sp.start = x1;
        sp.count = 1;
        sp.wFirst = 256;
        sp.wLast = 0;
        sp.sumW = 256;
      } else {
        sp.start = x0;
        sp.count = 2;
        sp.wFirst = w0;
        sp.wLast = w1;
        sp.sumW = 256;
      }
      allUniformBox = false;
    } else {
      const float f0 = clampf(roi0 + (float)d * scale, 0.0f, (float)srcLen);
      const float f1 = clampf(roi0 + (float)(d + 1) * scale, 0.0f, (float)srcLen);
      int x0 = std::clamp((int)std::floor(f0), 0, srcLen - 1);
      int x1 = std::clamp((int)std::ceil(f1) - 1, x0, srcLen - 1);
      while (x0 < x1 && ((float)(x0 + 1) - f0) < 1e-3f) ++x0;
      while (x1 > x0 && (f1 - (float)x1) < 1e-3f) --x1;
      if (x0 == x1) {
        sp.start = x0;
        sp.count = 1;
        sp.wFirst = 256;
        sp.wLast = 0;
        sp.sumW = 256;
      } else {
        const float ov0 = clampf((float)(x0 + 1) - f0, 0.0f, 1.0f);
        const float ov1 = clampf(f1 - (float)x1, 0.0f, 1.0f);
        const uint16_t w0 = (uint16_t)std::clamp((int)std::lround(ov0 * 256.0f), 1, 256);
        const uint16_t w1 = (uint16_t)std::clamp((int)std::lround(ov1 * 256.0f), 1, 256);
        sp.start = x0;
        sp.count = x1 - x0 + 1;
        sp.wFirst = w0;
        sp.wLast = w1;
        sp.sumW = (uint32_t)w0 + (uint32_t)w1 + (uint32_t)(sp.count - 2) * 256u;
        if (w0 != 256u || w1 != 256u) allUniformBox = false;
      }
    }
    const uint64_t denom = 16ULL * (uint64_t)sp.sumW;
    sp.mulX = (uint32_t)(((1ULL << 28) + (denom >> 1)) / denom);
    out[d] = sp;
  }
}

// Fast vertical unweighted sum of `nRows` contiguous uint8 rows (e.g. 5 rows for 1920x1440 -> 384x288).
inline void sumVerticalUniformU8ToU16(
    const uint8_t* base, int stride, int len, int nRows, uint16_t* dst) {
  int x = 0;
  if (nRows == 5) {
    const uint8_t* r0 = base;
    const uint8_t* r1 = r0 + stride;
    const uint8_t* r2 = r1 + stride;
    const uint8_t* r3 = r2 + stride;
    const uint8_t* r4 = r3 + stride;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; x + 16 <= len; x += 16) {
      const uint8x16_t v0 = vld1q_u8(r0 + x);
      const uint8x16_t v1 = vld1q_u8(r1 + x);
      const uint8x16_t v2 = vld1q_u8(r2 + x);
      const uint8x16_t v3 = vld1q_u8(r3 + x);
      const uint8x16_t v4 = vld1q_u8(r4 + x);
      uint16x8_t lo = vaddl_u8(vget_low_u8(v0), vget_low_u8(v1));
      uint16x8_t hi = vaddl_u8(vget_high_u8(v0), vget_high_u8(v1));
      lo = vaddw_u8(lo, vget_low_u8(v2));
      hi = vaddw_u8(hi, vget_high_u8(v2));
      lo = vaddw_u8(lo, vget_low_u8(v3));
      hi = vaddw_u8(hi, vget_high_u8(v3));
      lo = vaddw_u8(lo, vget_low_u8(v4));
      hi = vaddw_u8(hi, vget_high_u8(v4));
      vst1q_u16(dst + x, lo);
      vst1q_u16(dst + x + 8, hi);
    }
#endif
    for (; x < len; ++x) {
      dst[x] = (uint16_t)((uint16_t)r0[x] + r1[x] + r2[x] + r3[x] + r4[x]);
    }
    return;
  }
#if defined(__ARM_NEON) || defined(__aarch64__)
  for (; x + 16 <= len; x += 16) {
    const uint8x16_t v0 = vld1q_u8(base + x);
    uint16x8_t lo = vmovl_u8(vget_low_u8(v0));
    uint16x8_t hi = vmovl_u8(vget_high_u8(v0));
    const uint8_t* rp = base + stride + x;
    for (int r = 1; r < nRows; ++r, rp += stride) {
      const uint8x16_t vr = vld1q_u8(rp);
      lo = vaddw_u8(lo, vget_low_u8(vr));
      hi = vaddw_u8(hi, vget_high_u8(vr));
    }
    vst1q_u16(dst + x, lo);
    vst1q_u16(dst + x + 8, hi);
  }
#endif
  for (; x < len; ++x) {
    uint16_t s = base[x];
    const uint8_t* rp = base + stride + x;
    for (int r = 1; r < nRows; ++r, rp += stride) {
      s = (uint16_t)(s + *rp);
    }
    dst[x] = s;
  }
}

// General Q8-weighted vertical reduction of `ys.count` uint8 rows into Q4 fixed-point `dstQ4[0..len-1]`.
inline void accumVerticalQ4(
    const uint8_t* plane, int stride, int minX, int len, const AreaSpan& ys, uint16_t* dstQ4) {
  const uint8_t* rFirst = plane + (size_t)ys.start * (size_t)stride + minX;
  if (ys.count == 1) {
    int x = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; x + 16 <= len; x += 16) {
      const uint8x16_t v = vld1q_u8(rFirst + x);
      vst1q_u16(dstQ4 + x, vshlq_n_u16(vmovl_u8(vget_low_u8(v)), 4));
      vst1q_u16(dstQ4 + x + 8, vshlq_n_u16(vmovl_u8(vget_high_u8(v)), 4));
    }
#endif
    for (; x < len; ++x) dstQ4[x] = (uint16_t)((uint16_t)rFirst[x] << 4);
    return;
  }
  const uint8_t* rLast = plane + (size_t)(ys.start + ys.count - 1) * (size_t)stride + minX;
  const uint32_t w0 = ys.wFirst;
  const uint32_t w1 = ys.wLast;
  const uint64_t mulY = ((16ULL << 20) + (ys.sumW >> 1)) / (uint64_t)ys.sumW;
  if (ys.count == 2) {
    for (int x = 0; x < len; ++x) {
      const uint32_t acc = (uint32_t)rFirst[x] * w0 + (uint32_t)rLast[x] * w1;
      dstQ4[x] = (uint16_t)(((uint64_t)acc * mulY + (1ULL << 19)) >> 20);
    }
    return;
  }
  // 3+ rows: accumulate interior full-weight rows first, then blend top/bottom fractional rows.
  const int midRows = ys.count - 2;
  const uint8_t* rMid = rFirst + stride;
  int x = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
  for (; x + 16 <= len; x += 16) {
    const uint8x16_t vm0 = vld1q_u8(rMid + x);
    uint16x8_t mlo = vmovl_u8(vget_low_u8(vm0));
    uint16x8_t mhi = vmovl_u8(vget_high_u8(vm0));
    const uint8_t* rp = rMid + stride + x;
    for (int r = 1; r < midRows; ++r, rp += stride) {
      const uint8x16_t vr = vld1q_u8(rp);
      mlo = vaddw_u8(mlo, vget_low_u8(vr));
      mhi = vaddw_u8(mhi, vget_high_u8(vr));
    }
    uint16_t midBuf[16];
    vst1q_u16(midBuf, mlo);
    vst1q_u16(midBuf + 8, mhi);
    for (int k = 0; k < 16; ++k) {
      const uint32_t acc = (uint32_t)rFirst[x + k] * w0 +
                           ((uint32_t)midBuf[k] << 8) +
                           (uint32_t)rLast[x + k] * w1;
      dstQ4[x + k] = (uint16_t)(((uint64_t)acc * mulY + (1ULL << 19)) >> 20);
    }
  }
#endif
  for (; x < len; ++x) {
    uint32_t mid = 0;
    const uint8_t* rp = rMid + x;
    for (int r = 0; r < midRows; ++r, rp += stride) mid += *rp;
    const uint32_t acc = (uint32_t)rFirst[x] * w0 + (mid << 8) + (uint32_t)rLast[x] * w1;
    dstQ4[x] = (uint16_t)(((uint64_t)acc * mulY + (1ULL << 19)) >> 20);
  }
}

// Vertical Q4 reduction for chroma planes (supports planar uvPixStride=1 and NV12/NV21 uvPixStride=2).
inline void accumVerticalUvQ4(
    const uint8_t* uPlane, const uint8_t* vPlane,
    int uvStride, int uvPixStride, int minUx, int uvLen,
    const AreaSpan& uys, uint16_t* uDstQ4, uint16_t* vDstQ4) {
  if (uvPixStride == 1) {
    accumVerticalQ4(uPlane, uvStride, minUx, uvLen, uys, uDstQ4);
    accumVerticalQ4(vPlane, uvStride, minUx, uvLen, uys, vDstQ4);
    return;
  }
  const size_t xOff = (size_t)minUx * (size_t)uvPixStride;
  const uint8_t* uFirst = uPlane + (size_t)uys.start * (size_t)uvStride + xOff;
  const uint8_t* vFirst = vPlane + (size_t)uys.start * (size_t)uvStride + xOff;
  if (uys.count == 1) {
    for (int x = 0; x < uvLen; ++x) {
      const size_t o = (size_t)x * (size_t)uvPixStride;
      uDstQ4[x] = (uint16_t)((uint16_t)uFirst[o] << 4);
      vDstQ4[x] = (uint16_t)((uint16_t)vFirst[o] << 4);
    }
    return;
  }
  const uint8_t* uLast = uPlane + (size_t)(uys.start + uys.count - 1) * (size_t)uvStride + xOff;
  const uint8_t* vLast = vPlane + (size_t)(uys.start + uys.count - 1) * (size_t)uvStride + xOff;
  const uint32_t w0 = uys.wFirst;
  const uint32_t w1 = uys.wLast;
  const uint64_t mulY = ((16ULL << 20) + (uys.sumW >> 1)) / (uint64_t)uys.sumW;
  const int midRows = uys.count - 2;
  const bool interleavedUV = (uvPixStride == 2 && (vPlane == uPlane + 1 || uPlane == vPlane + 1));
  int x = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
  if (interleavedUV) {
    const bool vFirstInPair = (uPlane == vPlane + 1);
    const uint8_t* pairPlane = vFirstInPair ? vPlane : uPlane;
    const uint8_t* pFirst = pairPlane + (size_t)uys.start * (size_t)uvStride + xOff;
    const uint8_t* pLast = pairPlane + (size_t)(uys.start + uys.count - 1) * (size_t)uvStride + xOff;
    for (; x + 8 <= uvLen; x += 8) {
      const uint8x8x2_t d0 = vld2_u8(pFirst + x * 2);
      const uint8x8x2_t dL = vld2_u8(pLast + x * 2);
      uint16x8_t m0 = vdupq_n_u16(0);
      uint16x8_t m1 = vdupq_n_u16(0);
      const uint8_t* rp = pFirst + uvStride + x * 2;
      for (int r = 0; r < midRows; ++r, rp += uvStride) {
        const uint8x8x2_t dm = vld2_u8(rp);
        m0 = vaddw_u8(m0, dm.val[0]);
        m1 = vaddw_u8(m1, dm.val[1]);
      }
      uint8_t a0[8], a1[8], b0[8], b1[8];
      uint16_t c0[8], c1[8];
      vst1_u8(a0, d0.val[0]);
      vst1_u8(a1, d0.val[1]);
      vst1_u8(b0, dL.val[0]);
      vst1_u8(b1, dL.val[1]);
      vst1q_u16(c0, m0);
      vst1q_u16(c1, m1);
      uint16_t* dst0 = vFirstInPair ? vDstQ4 : uDstQ4;
      uint16_t* dst1 = vFirstInPair ? uDstQ4 : vDstQ4;
      for (int k = 0; k < 8; ++k) {
        const uint32_t acc0 = (uint32_t)a0[k] * w0 + ((uint32_t)c0[k] << 8) + (uint32_t)b0[k] * w1;
        const uint32_t acc1 = (uint32_t)a1[k] * w0 + ((uint32_t)c1[k] << 8) + (uint32_t)b1[k] * w1;
        dst0[x + k] = (uint16_t)(((uint64_t)acc0 * mulY + (1ULL << 19)) >> 20);
        dst1[x + k] = (uint16_t)(((uint64_t)acc1 * mulY + (1ULL << 19)) >> 20);
      }
    }
  }
#else
  (void)interleavedUV;
#endif
  for (; x < uvLen; ++x) {
    const size_t o = (size_t)x * (size_t)uvPixStride;
    uint32_t uMid = 0, vMid = 0;
    const uint8_t* urp = uFirst + uvStride + o;
    const uint8_t* vrp = vFirst + uvStride + o;
    for (int r = 0; r < midRows; ++r, urp += uvStride, vrp += uvStride) {
      uMid += *urp;
      vMid += *vrp;
    }
    const uint32_t uAcc = (uint32_t)uFirst[o] * w0 + (uMid << 8) + (uint32_t)uLast[o] * w1;
    const uint32_t vAcc = (uint32_t)vFirst[o] * w0 + (vMid << 8) + (uint32_t)vLast[o] * w1;
    uDstQ4[x] = (uint16_t)(((uint64_t)uAcc * mulY + (1ULL << 19)) >> 20);
    vDstQ4[x] = (uint16_t)(((uint64_t)vAcc * mulY + (1ULL << 19)) >> 20);
  }
}

inline int evalHorizSpanQ4(const uint16_t* rowQ4, int minX, const AreaSpan& xs) {
  const uint16_t* p = rowQ4 + (xs.start - minX);
  if (xs.count == 1) {
    return clamp255((int)((p[0] + 8u) >> 4));
  }
  uint32_t acc = (uint32_t)p[0] * xs.wFirst;
  uint32_t mid = 0;
  for (int k = 1; k < xs.count - 1; ++k) {
    mid += p[k];
  }
  acc += (mid << 8) + (uint32_t)p[xs.count - 1] * xs.wLast;
  return clamp255((int)(((uint64_t)acc * xs.mulX + (1ULL << 27)) >> 28));
}

inline int evalSafePlaneArea(
    const uint8_t* plane, int planeLen, int stride, int pixStride,
    const AreaSpan& xs, const AreaSpan& ys) {
  uint64_t num = 0;
  uint64_t den = 0;
  for (int ry = 0; ry < ys.count; ++ry) {
    const uint32_t wy = (ys.count == 1) ? ys.wFirst
                        : ((ry == 0) ? ys.wFirst : ((ry == ys.count - 1) ? ys.wLast : 256u));
    const int rowOff = (ys.start + ry) * stride;
    if (rowOff < 0) continue;
    for (int rx = 0; rx < xs.count; ++rx) {
      const int idx = rowOff + (xs.start + rx) * pixStride;
      if (idx < 0 || idx >= planeLen) continue;
      const uint32_t wx = (xs.count == 1) ? xs.wFirst
                          : ((rx == 0) ? xs.wFirst : ((rx == xs.count - 1) ? xs.wLast : 256u));
      const uint64_t w = (uint64_t)wy * (uint64_t)wx;
      num += w * (uint64_t)plane[idx];
      den += w;
    }
  }
  if (den == 0) return 0;
  return clamp255((int)((num + (den >> 1)) / den));
}

// Fast anti-aliased area/box-averaged BT.601 YUV->RGB with exact pixel-center coordinate mapping,
// writing quantized int16 directly into TFLite input tensor.
// Optional centered cropFrac in [0.5, 1.0] focuses RaCo onto the inner FOV at higher effective density.
void fillRgbFromYuvInt16(
    const uint8_t* yPlane, int yLen,
    const uint8_t* uPlane, int uLen,
    const uint8_t* vPlane, int vLen,
    int yStride, int uvStride, int uvPixStride,
    int srcW, int srcH,
    int dstW, int dstH,
    const int16_t* rgbLut,
    int16_t* dstRgb,
    float cropFrac = 1.0f) {
  if (!yPlane || !rgbLut || !dstRgb || srcW <= 0 || srcH <= 0 ||
      dstW <= 0 || dstH <= 0 || dstW > RACO_W || dstH > RACO_H || yStride < srcW) {
    return;
  }
  const bool haveChroma = (uPlane != nullptr && vPlane != nullptr && uvStride > 0 && uvPixStride > 0);
  const float cf = clampf(cropFrac, 0.50f, 1.0f);
  const float roiW = (float)srcW * cf;
  const float roiH = (float)srcH * cf;
  const float roiX0 = 0.5f * ((float)srcW - roiW);
  const float roiY0 = 0.5f * ((float)srcH - roiH);
  const float fxScale = roiW / (float)dstW;
  const float fyScale = roiH / (float)dstH;

  AreaSpan yXSpans[RACO_W];
  AreaSpan yYSpans[RACO_H];
  bool uniX = false, uniY = false;
  buildAreaSpans(roiX0, fxScale, srcW, dstW, yXSpans, uniX);
  buildAreaSpans(roiY0, fyScale, srcH, dstH, yYSpans, uniY);
  const bool uniformYBox = uniX && uniY;

  const int minSrcX = yXSpans[0].start;
  const int maxSrcX = yXSpans[dstW - 1].start + yXSpans[dstW - 1].count - 1;
  const int activeYWidth = maxSrcX - minSrcX + 1;

  AreaSpan uvXSpans[RACO_W];
  AreaSpan uvYSpans[RACO_H];
  int uvx0Tab[RACO_W];
  int uvx1Tab[RACO_W];
  int minUvX = 0, maxUvX = 0, activeUvWidth = 0;
  int uvW = 0, uvH = 0;
  if (haveChroma) {
    uvW = std::max(1, (srcW + 1) >> 1);
    uvH = std::max(1, (srcH + 1) >> 1);
    bool dummyUx = false, dummyUy = false;
    buildAreaSpans(roiX0 * 0.5f, fxScale * 0.5f, uvW, dstW, uvXSpans, dummyUx);
    buildAreaSpans(roiY0 * 0.5f, fyScale * 0.5f, uvH, dstH, uvYSpans, dummyUy);
    minUvX = uvXSpans[0].start;
    maxUvX = uvXSpans[dstW - 1].start + uvXSpans[dstW - 1].count - 1;
    activeUvWidth = maxUvX - minUvX + 1;
    for (int dx = 0; dx < dstW; ++dx) {
      const int ux0 = uvXSpans[dx].start;
      const int ux1 = std::min(uvW - 1, ux0 + std::max(0, uvXSpans[dx].count - 1));
      uvx0Tab[dx] = ux0 * uvPixStride;
      uvx1Tab[dx] = ux1 * uvPixStride;
    }
  }

  // Branchless 768-entry clamped LUT indexed by `v in [-256..511]` via `lutMid[v]`:
  // BT.601 YUV->RGB values lie strictly within [-227..+481], eliminating 6 clamp branches/pixel.
  int16_t clampedLut[768];
  const int16_t lutLo = rgbLut[0];
  const int16_t lutHi = rgbLut[255];
  for (int i = 0; i < 256; ++i) clampedLut[i] = lutLo;
  std::memcpy(clampedLut + 256, rgbLut, 256 * sizeof(int16_t));
  for (int i = 512; i < 768; ++i) clampedLut[i] = lutHi;
  const int16_t* const lutMid = clampedLut + 256;

  constexpr int kStackW = 4096;
  uint16_t yStackBuf[kStackW];
  uint16_t uStackBuf[kStackW / 2];
  uint16_t vStackBuf[kStackW / 2];
  std::vector<uint16_t> yHeapBuf, uHeapBuf, vHeapBuf;
  uint16_t* yRowTmp = yStackBuf;
  if (activeYWidth > kStackW) {
    yHeapBuf.resize((size_t)activeYWidth);
    yRowTmp = yHeapBuf.data();
  }
  uint16_t* uRowTmp = uStackBuf;
  uint16_t* vRowTmp = vStackBuf;
  if (haveChroma && activeUvWidth > (kStackW / 2)) {
    uHeapBuf.resize((size_t)activeUvWidth);
    vHeapBuf.resize((size_t)activeUvWidth);
    uRowTmp = uHeapBuf.data();
    vRowTmp = vHeapBuf.data();
  }

  for (int dy = 0; dy < dstH; ++dy) {
    const AreaSpan& ys = yYSpans[dy];
    const int yFirstOff = ys.start * yStride + minSrcX;
    const int yLastOff = (ys.start + ys.count - 1) * yStride + maxSrcX;
    const bool yRowSafe = (yFirstOff >= 0 && yLastOff < yLen);

    bool uvRowSafe = false;
    if (haveChroma) {
      const AreaSpan& uys = uvYSpans[dy];
      const int uvFirstOff = uys.start * uvStride + minUvX * uvPixStride;
      const int uvLastOff = (uys.start + uys.count - 1) * uvStride + maxUvX * uvPixStride;
      uvRowSafe = (uvFirstOff >= 0 && uvLastOff < uLen && uvLastOff < vLen);
    }

    int16_t* rowOut = dstRgb + (size_t)dy * (size_t)dstW * 3;

    if (yRowSafe && (!haveChroma || uvRowSafe)) {
      const bool useFastUniformY = uniformYBox && ys.count <= 255;
      if (useFastUniformY) {
        sumVerticalUniformU8ToU16(
            yPlane + (size_t)ys.start * (size_t)yStride + minSrcX,
            yStride, activeYWidth, ys.count, yRowTmp);
      } else {
        accumVerticalQ4(yPlane, yStride, minSrcX, activeYWidth, ys, yRowTmp);
      }

      if (useFastUniformY) {
        const int boxW = yXSpans[0].count;
        const bool fixedBoxW = (yXSpans[dstW - 1].count == boxW);
        const uint32_t denomFixed = (uint32_t)(ys.count * boxW);
        const uint32_t mulFixed = (uint32_t)(((1ULL << 20) + (denomFixed >> 1)) / denomFixed);

        if (haveChroma) {
          // Fast 2x2 box average on half-res 4:2:0 UV spanning each dst pixel's chroma cell
          // (zero vertical UV scratch pass, 3 adds + 1 shift per channel!).
          const AreaSpan& uys = uvYSpans[dy];
          const int uy0 = uys.start;
          const int uy1 = std::min(uvH - 1, uy0 + std::max(0, uys.count - 1));
          const uint8_t* uR0 = uPlane + (size_t)uy0 * (size_t)uvStride;
          const uint8_t* uR1 = uPlane + (size_t)uy1 * (size_t)uvStride;
          const uint8_t* vR0 = vPlane + (size_t)uy0 * (size_t)uvStride;
          const uint8_t* vR1 = vPlane + (size_t)uy1 * (size_t)uvStride;
          const bool contiguous5 = (fixedBoxW && boxW == 5 &&
                                    (yXSpans[dstW - 1].start - minSrcX) == (dstW - 1) * 5);
          if (contiguous5) {
            const uint16_t* yp = yRowTmp;
            int16_t* outP = rowOut;
            if (uvPixStride == 2 && (vPlane == uPlane + 1 || uPlane == vPlane + 1)) {
              const bool vFirst = (uPlane == vPlane + 1);
              const uint8_t* pR0 = vFirst ? vR0 : uR0;
              const uint8_t* pR1 = vFirst ? vR1 : uR1;
              for (int dx = 0; dx < dstW; ++dx, yp += 5, outP += 3) {
                const uint32_t ySum = (uint32_t)yp[0] + yp[1] + yp[2] + yp[3] + yp[4];
                const int Y = (int)((ySum * mulFixed + (1u << 19)) >> 20);
                const int ox0 = uvx0Tab[dx];
                const int ox1 = uvx1Tab[dx];
                const int c0 = (((int)pR0[ox0] + pR0[ox1] + pR1[ox0] + pR1[ox1] + 2) >> 2) - 128;
                const int c1 = (((int)pR0[ox0 + 1] + pR0[ox1 + 1] + pR1[ox0 + 1] + pR1[ox1 + 1] + 2) >> 2) - 128;
                const int U = vFirst ? c1 : c0;
                const int V = vFirst ? c0 : c1;
                outP[0] = lutMid[Y + ((359 * V + 128) >> 8)];
                outP[1] = lutMid[Y - ((88 * U + 183 * V + 128) >> 8)];
                outP[2] = lutMid[Y + ((454 * U + 128) >> 8)];
              }
            } else {
              for (int dx = 0; dx < dstW; ++dx, yp += 5, outP += 3) {
                const uint32_t ySum = (uint32_t)yp[0] + yp[1] + yp[2] + yp[3] + yp[4];
                const int Y = (int)((ySum * mulFixed + (1u << 19)) >> 20);
                const int ox0 = uvx0Tab[dx];
                const int ox1 = uvx1Tab[dx];
                const int U = (((int)uR0[ox0] + uR0[ox1] + uR1[ox0] + uR1[ox1] + 2) >> 2) - 128;
                const int V = (((int)vR0[ox0] + vR0[ox1] + vR1[ox0] + vR1[ox1] + 2) >> 2) - 128;
                outP[0] = lutMid[Y + ((359 * V + 128) >> 8)];
                outP[1] = lutMid[Y - ((88 * U + 183 * V + 128) >> 8)];
                outP[2] = lutMid[Y + ((454 * U + 128) >> 8)];
              }
            }
          } else {
            int16_t* outP = rowOut;
            for (int dx = 0; dx < dstW; ++dx, outP += 3) {
              const AreaSpan& xs = yXSpans[dx];
              const uint16_t* yp = yRowTmp + (xs.start - minSrcX);
              uint32_t ySum = 0;
              for (int k = 0; k < xs.count; ++k) ySum += yp[k];
              const uint32_t mul = (fixedBoxW && xs.count == boxW)
                                       ? mulFixed
                                       : (uint32_t)(((1ULL << 20) + ((uint32_t)(ys.count * xs.count) >> 1)) /
                                                    (uint32_t)(ys.count * xs.count));
              const int Y = clamp255((int)((ySum * mul + (1u << 19)) >> 20));
              const int ox0 = uvx0Tab[dx];
              const int ox1 = uvx1Tab[dx];
              const int U = (((int)uR0[ox0] + uR0[ox1] + uR1[ox0] + uR1[ox1] + 2) >> 2) - 128;
              const int V = (((int)vR0[ox0] + vR0[ox1] + vR1[ox0] + vR1[ox1] + 2) >> 2) - 128;
              outP[0] = lutMid[Y + ((359 * V + 128) >> 8)];
              outP[1] = lutMid[Y - ((88 * U + 183 * V + 128) >> 8)];
              outP[2] = lutMid[Y + ((454 * U + 128) >> 8)];
            }
          }
        } else {
          for (int dx = 0; dx < dstW; ++dx) {
            const AreaSpan& xs = yXSpans[dx];
            const uint16_t* yp = yRowTmp + (xs.start - minSrcX);
            uint32_t ySum = 0;
            if (xs.count == 5) {
              ySum = (uint32_t)yp[0] + yp[1] + yp[2] + yp[3] + yp[4];
            } else {
              for (int k = 0; k < xs.count; ++k) ySum += yp[k];
            }
            const uint32_t mul = (fixedBoxW && xs.count == boxW)
                                     ? mulFixed
                                     : (uint32_t)(((1ULL << 20) + ((uint32_t)(ys.count * xs.count) >> 1)) /
                                                  (uint32_t)(ys.count * xs.count));
            const int16_t q = rgbLut[clamp255((int)((ySum * mul + (1u << 19)) >> 20))];
            rowOut[dx * 3 + 0] = q;
            rowOut[dx * 3 + 1] = q;
            rowOut[dx * 3 + 2] = q;
          }
        }
      } else if (haveChroma) {
        accumVerticalUvQ4(
            uPlane, vPlane, uvStride, uvPixStride, minUvX, activeUvWidth,
            uvYSpans[dy], uRowTmp, vRowTmp);
        for (int dx = 0; dx < dstW; ++dx) {
          const int Y = evalHorizSpanQ4(yRowTmp, minSrcX, yXSpans[dx]);
          const int U = evalHorizSpanQ4(uRowTmp, minUvX, uvXSpans[dx]) - 128;
          const int V = evalHorizSpanQ4(vRowTmp, minUvX, uvXSpans[dx]) - 128;
          rowOut[dx * 3 + 0] = rgbLut[clamp255(Y + ((359 * V + 128) >> 8))];
          rowOut[dx * 3 + 1] = rgbLut[clamp255(Y - ((88 * U + 183 * V + 128) >> 8))];
          rowOut[dx * 3 + 2] = rgbLut[clamp255(Y + ((454 * U + 128) >> 8))];
        }
      } else {
        for (int dx = 0; dx < dstW; ++dx) {
          const int16_t q = rgbLut[evalHorizSpanQ4(yRowTmp, minSrcX, yXSpans[dx])];
          rowOut[dx * 3 + 0] = q;
          rowOut[dx * 3 + 1] = q;
          rowOut[dx * 3 + 2] = q;
        }
      }
    } else {
      for (int dx = 0; dx < dstW; ++dx) {
        const int Y = evalSafePlaneArea(yPlane, yLen, yStride, 1, yXSpans[dx], ys);
        if (haveChroma) {
          const int U = evalSafePlaneArea(uPlane, uLen, uvStride, uvPixStride, uvXSpans[dx], uvYSpans[dy]) - 128;
          const int V = evalSafePlaneArea(vPlane, vLen, uvStride, uvPixStride, uvXSpans[dx], uvYSpans[dy]) - 128;
          rowOut[dx * 3 + 0] = rgbLut[clamp255(Y + ((359 * V + 128) >> 8))];
          rowOut[dx * 3 + 1] = rgbLut[clamp255(Y - ((88 * U + 183 * V + 128) >> 8))];
          rowOut[dx * 3 + 2] = rgbLut[clamp255(Y + ((454 * U + 128) >> 8))];
        } else {
          const int16_t q = rgbLut[Y];
          rowOut[dx * 3 + 0] = q;
          rowOut[dx * 3 + 1] = q;
          rowOut[dx * 3 + 2] = q;
        }
      }
    }
  }
}

inline const int16_t* identityRgbLut256() {
  static const auto kLut = []() {
    std::array<int16_t, 256> lut{};
    for (int i = 0; i < 256; ++i) lut[(size_t)i] = (int16_t)i;
    return lut;
  }();
  return kLut.data();
}

void fillRgbFromYuv(
    const uint8_t* yPlane, int yLen,
    const uint8_t* uPlane, int uLen,
    const uint8_t* vPlane, int vLen,
    int yStride, int uvStride, int uvPixStride,
    int srcW, int srcH,
    int dstW, int dstH,
    float* dstRgb,
    float cropFrac = 1.0f) {
  if (!yPlane || !dstRgb || srcW <= 0 || srcH <= 0 ||
      dstW <= 0 || dstH <= 0 || dstW > RACO_W || dstH > RACO_H || yStride < srcW) {
    return;
  }
  // Reuse exact integer anti-aliased area downsampling with identity LUT [0..255] -> float [0..1].
  std::vector<int16_t> tmp((size_t)dstW * (size_t)dstH * 3);
  fillRgbFromYuvInt16(
      yPlane, yLen, uPlane, uLen, vPlane, vLen,
      yStride, uvStride, uvPixStride,
      srcW, srcH, dstW, dstH, identityRgbLut256(), tmp.data(), cropFrac);
  constexpr float kInv255 = 1.0f / 255.0f;
  const size_t total = tmp.size();
  for (size_t i = 0; i < total; ++i) {
    dstRgb[i] = (float)tmp[i] * kInv255;
  }
}

// Anti-aliased area-averaged RGB uint8 -> int16/float downsampling with exact pixel-center alignment.
void fillRgbFromRgbInt16(
    const uint8_t* srcRgb, int srcW, int srcH, int dstW, int dstH,
    const int16_t* rgbLut, int16_t* dstRgb) {
  if (!srcRgb || !rgbLut || !dstRgb || srcW <= 0 || srcH <= 0 ||
      dstW <= 0 || dstH <= 0 || dstW > RACO_W || dstH > RACO_H) {
    return;
  }
  const float fxScale = (float)srcW / (float)dstW;
  const float fyScale = (float)srcH / (float)dstH;
  AreaSpan xSpans[RACO_W];
  AreaSpan ySpans[RACO_H];
  bool dummyX = false, dummyY = false;
  buildAreaSpans(0.0f, fxScale, srcW, dstW, xSpans, dummyX);
  buildAreaSpans(0.0f, fyScale, srcH, dstH, ySpans, dummyY);

  const int stride = srcW * 3;
  for (int dy = 0; dy < dstH; ++dy) {
    const AreaSpan& ys = ySpans[dy];
    int16_t* dstRow = dstRgb + (size_t)dy * (size_t)dstW * 3;
    for (int dx = 0; dx < dstW; ++dx) {
      const AreaSpan& xs = xSpans[dx];
      uint64_t rSum = 0, gSum = 0, bSum = 0, wSum = 0;
      for (int ry = 0; ry < ys.count; ++ry) {
        const uint32_t wy = (ys.count == 1) ? ys.wFirst
                            : ((ry == 0) ? ys.wFirst : ((ry == ys.count - 1) ? ys.wLast : 256u));
        const uint8_t* sRow = srcRgb + (size_t)(ys.start + ry) * (size_t)stride;
        for (int rx = 0; rx < xs.count; ++rx) {
          const uint32_t wx = (xs.count == 1) ? xs.wFirst
                              : ((rx == 0) ? xs.wFirst : ((rx == xs.count - 1) ? xs.wLast : 256u));
          const uint64_t w = (uint64_t)wy * (uint64_t)wx;
          const uint8_t* p = sRow + (size_t)(xs.start + rx) * 3;
          rSum += w * p[0];
          gSum += w * p[1];
          bSum += w * p[2];
          wSum += w;
        }
      }
      const uint64_t half = wSum >> 1;
      dstRow[dx * 3 + 0] = rgbLut[clamp255((int)((rSum + half) / wSum))];
      dstRow[dx * 3 + 1] = rgbLut[clamp255((int)((gSum + half) / wSum))];
      dstRow[dx * 3 + 2] = rgbLut[clamp255((int)((bSum + half) / wSum))];
    }
  }
}

void fillRgbFromRgbFloat(
    const uint8_t* srcRgb, int srcW, int srcH, int dstW, int dstH, float* dstRgb) {
  if (!srcRgb || !dstRgb || srcW <= 0 || srcH <= 0 ||
      dstW <= 0 || dstH <= 0 || dstW > RACO_W || dstH > RACO_H) {
    return;
  }
  std::vector<int16_t> tmp((size_t)dstW * (size_t)dstH * 3);
  fillRgbFromRgbInt16(srcRgb, srcW, srcH, dstW, dstH, identityRgbLut256(), tmp.data());
  constexpr float kInv255 = 1.0f / 255.0f;
  for (size_t i = 0; i < tmp.size(); ++i) {
    dstRgb[i] = (float)tmp[i] * kInv255;
  }
}

}  // namespace

#ifndef RACO_DOWNSAMPLE_ONLY

namespace {

inline float sampleAuxHalfBilinear(const float* auxBuf, int auxCh, int ch, bool applySoftplus, float x640, float y640) {
  // Map OpenCV pixel-center 640x480 coords -> [0 .. HALF_W-1] x [0 .. HALF_H-1] (align_corners=False)
  const float cx = clampf((x640 + 0.5f) * ((float)HALF_W / OUT_W) - 0.5f, 0.0f, (float)(HALF_W - 1));
  const float cy = clampf((y640 + 0.5f) * ((float)HALF_H / OUT_H) - 0.5f, 0.0f, (float)(HALF_H - 1));
  const int x0 = (int)std::floor(cx);
  const int y0 = (int)std::floor(cy);
  const int x1 = std::min(HALF_W - 1, x0 + 1);
  const int y1 = std::min(HALF_H - 1, y0 + 1);
  const float ax = cx - (float)x0;
  const float ay = cy - (float)y0;
  auto at = [&](int px, int py) -> float {
    float v = auxBuf[((size_t)py * HALF_W + px) * auxCh + ch];
    return applySoftplus ? softplusStable(v) : v;
  };
  const float v00 = at(x0, y0);
  const float v10 = at(x1, y0);
  const float v01 = at(x0, y1);
  const float v11 = at(x1, y1);
  return (1.0f - ay) * ((1.0f - ax) * v00 + ax * v10) + ay * ((1.0f - ax) * v01 + ax * v11);
}

struct RaCoCand {
  int x;
  int y;
  float rawScore;
};

struct RaCoKeypoint {
  float x640;
  float y640;
  float rank;
  float sxx;
  float sxy;
  float syy;
};

void populateAuxForKeypoint(const RaCoEngine* e, RaCoKeypoint& kp) {
  const float* aux = e->aux_ptr ? e->aux_ptr : e->aux_buf.data();
  kp.rank = sampleAuxHalfBilinear(aux, e->auxCh, 0, false, kp.x640, kp.y640);
  if (e->auxCh >= 4) {
    const float L11 = sampleAuxHalfBilinear(aux, e->auxCh, 1, true, kp.x640, kp.y640);
    const float L21 = sampleAuxHalfBilinear(aux, e->auxCh, 2, false, kp.x640, kp.y640);
    const float L22 = sampleAuxHalfBilinear(aux, e->auxCh, 3, true, kp.x640, kp.y640);
    kp.sxx = (L11 * L11) * (SCALE_X * SCALE_X);
    kp.sxy = (L11 * L21) * (SCALE_X * SCALE_Y);
    kp.syy = (L21 * L21 + L22 * L22) * (SCALE_Y * SCALE_Y);
  } else {
    kp.sxx = kp.sxy = kp.syy = 0.0f;
  }
}

void extractRaCoKeypoints(
    const RaCoEngine* e,
    std::vector<RaCoKeypoint>& outKps,
    const supervins::ObjectRoi2D& objRoi = supervins::ObjectRoi2D{},
    bool isCropped = false,
    float offX640 = 0.0f,
    float offY640 = 0.0f,
    float cf = 1.0f) {
  outKps.clear();
  if (!e->out_score) return;
  const float* sc = e->score_ptr ? e->score_ptr : e->score_buf.data();
  std::vector<RaCoCand> cands;
  cands.reserve(4096);
  // Unrolled 3x3 NMS with horizontal early-skip: if v > row[x+1], then x+1 cannot be a peak.
  for (int y = RACO_BORDER; y < RACO_H - RACO_BORDER; ++y) {
    const float* rPrev = sc + (size_t)(y - 1) * RACO_W;
    const float* rCurr = rPrev + RACO_W;
    const float* rNext = rCurr + RACO_W;
    for (int x = RACO_BORDER; x < RACO_W - RACO_BORDER; ++x) {
      const float v = rCurr[x];
      const float rVal = rCurr[x + 1];
      if (v < rVal) continue;
      const float lVal = rCurr[x - 1];
      if (v >= lVal &&
          v >= rPrev[x - 1] && v >= rPrev[x] && v >= rPrev[x + 1] &&
          v >= rNext[x - 1] && v >= rNext[x] && v >= rNext[x + 1]) {
        if (v > lVal || v > rVal ||
            v > rPrev[x - 1] || v > rPrev[x] || v > rPrev[x + 1] ||
            v > rNext[x - 1] || v > rNext[x] || v > rNext[x + 1]) {
          cands.push_back({x, y, v});
        }
      }
      if (v > rVal) ++x;  // x+1 is strictly smaller than x, cannot be a 3x3 maximum
    }
  }
  if ((int)cands.size() > RACO_CANDIDATE_CAP) {
    if (objRoi.validForQuota()) {
      // Reserve candidate headroom inside the active tracking ROI BEFORE truncation so strong
      // background room clutter can never push target-region peaks out of the 2048 candidate pool.
      auto inRoi = [&](const RaCoCand& c) -> bool {
        float x640 = ((float)c.x + 0.5f) * SCALE_X - 0.5f;
        float y640 = ((float)c.y + 0.5f) * SCALE_Y - 0.5f;
        if (isCropped) {
          x640 = offX640 + cf * (x640 + 0.5f) - 0.5f;
          y640 = offY640 + cf * (y640 + 0.5f) - 0.5f;
        }
        return objRoi.contains(x640, y640);
      };
      std::vector<RaCoCand> inside;
      std::vector<RaCoCand> outside;
      inside.reserve(cands.size() / 2);
      outside.reserve(cands.size());
      for (const auto& c : cands) {
        if (inRoi(c)) inside.push_back(c); else outside.push_back(c);
      }
      const int wantIn = std::min((int)inside.size(),
          std::max(1, (int)std::ceil(RACO_CANDIDATE_CAP * std::clamp(objRoi.quota, 0.35f, 0.95f))));
      if ((int)inside.size() > wantIn) {
        std::nth_element(inside.begin(), inside.begin() + wantIn, inside.end(),
                         [](const RaCoCand& a, const RaCoCand& b) { return a.rawScore > b.rawScore; });
        inside.resize((size_t)wantIn);
      }
      const int wantOut = std::min((int)outside.size(), std::max(0, RACO_CANDIDATE_CAP - (int)inside.size()));
      if ((int)outside.size() > wantOut) {
        std::nth_element(outside.begin(), outside.begin() + wantOut, outside.end(),
                         [](const RaCoCand& a, const RaCoCand& b) { return a.rawScore > b.rawScore; });
        outside.resize((size_t)wantOut);
      }
      cands = std::move(inside);
      cands.insert(cands.end(), outside.begin(), outside.end());
    } else {
      std::nth_element(
          cands.begin(), cands.begin() + RACO_CANDIDATE_CAP, cands.end(),
          [](const RaCoCand& a, const RaCoCand& b) { return a.rawScore > b.rawScore; });
      cands.resize(RACO_CANDIDATE_CAP);
    }
  }

  constexpr float kInvTemp = 1.0f / RACO_SUBPIX_TEMP;
  outKps.reserve(cands.size());
  for (const auto& c : cands) {
    // Center pixel is guaranteed to be the 3x3 maximum (maxL = c.rawScore, exp(0) = 1.0f).
    const float maxL = c.rawScore;
    const float* rPrev = sc + (size_t)(c.y - 1) * RACO_W + c.x;
    const float* rCurr = rPrev + RACO_W;
    const float* rNext = rCurr + RACO_W;
    const float w00 = std::exp((rPrev[-1] - maxL) * kInvTemp);
    const float w01 = std::exp((rPrev[ 0] - maxL) * kInvTemp);
    const float w02 = std::exp((rPrev[ 1] - maxL) * kInvTemp);
    const float w10 = std::exp((rCurr[-1] - maxL) * kInvTemp);
    const float w12 = std::exp((rCurr[ 1] - maxL) * kInvTemp);
    const float w20 = std::exp((rNext[-1] - maxL) * kInvTemp);
    const float w21 = std::exp((rNext[ 0] - maxL) * kInvTemp);
    const float w22 = std::exp((rNext[ 1] - maxL) * kInvTemp);
    const float sumW = 1.0f + w00 + w01 + w02 + w10 + w12 + w20 + w21 + w22;
    const float offX = (w02 + w12 + w22) - (w00 + w10 + w20);
    const float offY = (w20 + w21 + w22) - (w00 + w01 + w02);
    const float invSum = 1.0f / sumW;
    const float subX = (float)c.x + offX * invSum;
    const float subY = (float)c.y + offY * invSum;
    RaCoKeypoint kp;
    // Exact pixel-center mapping from 384x288 back to 640x480 OpenCV coordinates (zero +0.5 px bias).
    kp.x640 = clampf((subX + 0.5f) * SCALE_X - 0.5f, 0.0f, OUT_W - 1.0f);
    kp.y640 = clampf((subY + 0.5f) * SCALE_Y - 0.5f, 0.0f, OUT_H - 1.0f);
    populateAuxForKeypoint(e, kp);
    outKps.push_back(kp);
  }
}

void dedupAppend(std::vector<RaCoKeypoint>& dst, const std::vector<RaCoKeypoint>& src, int targetCap, float minDistPx) {
  const float minDist2 = minDistPx * minDistPx;
  for (const auto& p : src) {
    if ((int)dst.size() >= targetCap) break;
    bool dup = false;
    for (const auto& q : dst) {
      const float dx = p.x640 - q.x640;
      const float dy = p.y640 - q.y640;
      if (dx * dx + dy * dy < minDist2) { dup = true; break; }
    }
    if (!dup) dst.push_back(p);
  }
}

jint initVariantImpl(JNIEnv* env, int variant, jstring libDirJ, jstring modelPathJ) {
  if (variant < 0 || variant >= NUM_VARIANTS) return -4;
  std::lock_guard<std::mutex> lock(g_raco_mtx);
  if (g_engines[variant] && g_engines[variant]->ready) return 0;

  if (g_engines[variant]) {
    destroyInterp(g_engines[variant]);
    if (g_engines[variant]->model) TfLiteModelDelete(g_engines[variant]->model);
    delete g_engines[variant];
    g_engines[variant] = nullptr;
  }

  const char* libDir = libDirJ ? env->GetStringUTFChars(libDirJ, nullptr) : nullptr;
  const char* modelPath = modelPathJ ? env->GetStringUTFChars(modelPathJ, nullptr) : nullptr;
  if (!modelPath) {
    if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
    return -1;
  }

  auto* e = new RaCoEngine();
  e->variant = variant;
  e->inW = (variant == VARIANT_RANKER) ? HALF_W : RACO_W;
  e->inH = (variant == VARIANT_RANKER) ? HALF_H : RACO_H;
  e->model = TfLiteModelCreateFromFile(modelPath);
  if (!e->model) {
    RACO_LOGW("RaCo[v%d] model load failed: %s", variant, modelPath);
    delete e;
    if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
    env->ReleaseStringUTFChars(modelPathJ, modelPath);
    return -2;
  }

  const bool ok = initRaCoCascade(e, libDir, modelPath);
  if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
  env->ReleaseStringUTFChars(modelPathJ, modelPath);

  if (!ok) {
    TfLiteModelDelete(e->model);
    delete e;
    return -3;
  }
  e->ready = true;
  g_engines[variant] = e;
  return 0;
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRaCoInitVariant(
    JNIEnv* env, jclass, jint variant, jstring libDirJ, jstring modelPathJ) {
  return initVariantImpl(env, (int)variant, libDirJ, modelPathJ);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRaCoInit(
    JNIEnv* env, jclass, jstring libDirJ, jstring modelPathJ) {
  return initVariantImpl(env, VARIANT_COV, libDirJ, modelPathJ);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRaCoVariantReady(JNIEnv*, jclass, jint variant) {
  if (variant < 0 || variant >= NUM_VARIANTS) return JNI_FALSE;
  std::lock_guard<std::mutex> lock(g_raco_mtx);
  return (g_engines[variant] && g_engines[variant]->ready) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRaCoReady(JNIEnv*, jclass) {
  std::lock_guard<std::mutex> lock(g_raco_mtx);
  for (int i = 0; i < NUM_VARIANTS; ++i) {
    if (g_engines[i] && g_engines[i]->ready) return JNI_TRUE;
  }
  return JNI_FALSE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRaCoVariantBackend(JNIEnv* env, jclass, jint variant) {
  if (variant < 0 || variant >= NUM_VARIANTS) return env->NewStringUTF("OFF");
  std::lock_guard<std::mutex> lock(g_raco_mtx);
  return env->NewStringUTF((g_engines[variant] && g_engines[variant]->ready) ? g_engines[variant]->backendName.c_str() : "OFF");
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRaCoBackend(JNIEnv* env, jclass) {
  std::lock_guard<std::mutex> lock(g_raco_mtx);
  for (int i = 0; i < NUM_VARIANTS; ++i) {
    if (g_engines[i] && g_engines[i]->ready) return env->NewStringUTF(g_engines[i]->backendName.c_str());
  }
  return env->NewStringUTF("OFF");
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRaCoRelease(JNIEnv*, jclass) {
  std::lock_guard<std::mutex> lock(g_raco_mtx);
  for (int i = 0; i < NUM_VARIANTS; ++i) {
    RaCoEngine* e = g_engines[i];
    if (!e) continue;
    destroyInterp(e);
    if (e->model) TfLiteModelDelete(e->model);
    delete e;
    g_engines[i] = nullptr;
  }
}

// mergeMode:
//   0 = Pure RaCo (variant 0=Fast Opt A, variant 2=Cov Opt C)
//   1 = XFeat + RaCo Ranker (variant 1=Ranker Opt B; scores extraKpsXY -> top maxKp)
//   2 = Union (RaCo + XFeat extraKpsXY) sorted by RaCo Ranker + dedup(4px) -> top maxKp
//   3 = Mix (top maxKp/2 RaCo + dedup XFeat extraKpsXY up to maxKp)
// Output: [N, inferMs, postMs, hasCov(0|1), x0, y0, rank0, sxx0, sxy0, syy0, ...]
static jfloatArray detectVariantYuvImpl(
    JNIEnv* env,
    jint variant,
    jbyteArray yJ, jbyteArray uJ, jbyteArray vJ,
    jint yStride, jint uvStride, jint uvPixStride,
    jint srcW, jint srcH, jint maxKp,
    jfloatArray extraKpsXYJ, jint extraCount, jint mergeMode,
    jfloat cropFrac) {
  if (variant < 0 || variant >= NUM_VARIANTS) return nullptr;
  std::lock_guard<std::mutex> lock(g_raco_mtx);
  RaCoEngine* e = g_engines[variant];
  if (!e || !e->ready || !yJ || srcW <= 0 || srcH <= 0) return nullptr;

  const float cf = std::isfinite(cropFrac) ? clampf(cropFrac, 0.50f, 1.0f) : 1.0f;
  const bool isCropped = (cf < 0.9999f);
  const float offX640 = 0.5f * (1.0f - cf) * OUT_W;
  const float offY640 = 0.5f * (1.0f - cf) * OUT_H;
  const float cf2 = cf * cf;

  const int cap = std::max(16, std::min(1024, (int)maxKp));
  const jsize yLen = env->GetArrayLength(yJ);
  const jsize uLen = uJ ? env->GetArrayLength(uJ) : 0;
  const jsize vLen = vJ ? env->GetArrayLength(vJ) : 0;

  int16_t* dst16 = nullptr;
  if (e->in_is_int16) {
    dst16 = static_cast<int16_t*>(TfLiteTensorData(e->in_img));
    if (!dst16) return nullptr;
  }

  auto tPrep0 = std::chrono::steady_clock::now();
  if (yLen <= 0) {
    return nullptr;
  }
  // Copy into thread-local native scratch buffers via GetByteArrayRegion instead of
  // GetPrimitiveArrayCritical so ART's Concurrent Mark-Compact GC is never pinned on vio-npu.
  thread_local std::vector<uint8_t> yScratch, uScratch, vScratch;
  if (static_cast<jsize>(yScratch.size()) < yLen) yScratch.resize(static_cast<size_t>(yLen));
  env->GetByteArrayRegion(yJ, 0, yLen, reinterpret_cast<jbyte*>(yScratch.data()));
  const uint8_t* uPtr = nullptr;
  const uint8_t* vPtr = nullptr;
  if (uJ && uLen > 0) {
    if (static_cast<jsize>(uScratch.size()) < uLen) uScratch.resize(static_cast<size_t>(uLen));
    env->GetByteArrayRegion(uJ, 0, uLen, reinterpret_cast<jbyte*>(uScratch.data()));
    uPtr = uScratch.data();
  }
  if (vJ && vLen > 0) {
    if (static_cast<jsize>(vScratch.size()) < vLen) vScratch.resize(static_cast<size_t>(vLen));
    env->GetByteArrayRegion(vJ, 0, vLen, reinterpret_cast<jbyte*>(vScratch.data()));
    vPtr = vScratch.data();
  }
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return nullptr;
  }
  const uint8_t* yPtr = yScratch.data();

  if (e->in_is_int16) {
    fillRgbFromYuvInt16(
        yPtr, (int)yLen,
        uPtr, (int)uLen,
        vPtr, (int)vLen,
        yStride, uvStride, uvPixStride, srcW, srcH, e->inW, e->inH, e->rgb_lut, dst16, cf);
  } else {
    fillRgbFromYuv(
        yPtr, (int)yLen,
        uPtr, (int)uLen,
        vPtr, (int)vLen,
        yStride, uvStride, uvPixStride, srcW, srcH, e->inW, e->inH, e->in_buf.data(), cf);
  }

  auto t0 = std::chrono::steady_clock::now();
  const double prepMs = std::chrono::duration<double, std::milli>(t0 - tPrep0).count();
  if (!e->in_is_int16 &&
      TfLiteTensorCopyFromBuffer(e->in_img, e->in_buf.data(), e->in_buf.size() * sizeof(float)) != kTfLiteOk) {
    return nullptr;
  }
  if (TfLiteInterpreterInvoke(e->interp) != kTfLiteOk) return nullptr;
  if (e->out_score) {
    const auto* directSc = static_cast<const float*>(TfLiteTensorData(e->out_score));
    if (directSc) {
      e->score_ptr = directSc;
    } else {
      if (TfLiteTensorCopyToBuffer(e->out_score, e->score_buf.data(), e->score_buf.size() * sizeof(float)) != kTfLiteOk) return nullptr;
      e->score_ptr = e->score_buf.data();
    }
  } else {
    e->score_ptr = nullptr;
  }
  const auto* directAux = static_cast<const float*>(TfLiteTensorData(e->out_aux));
  if (directAux) {
    e->aux_ptr = directAux;
  } else {
    if (TfLiteTensorCopyToBuffer(e->out_aux, e->aux_buf.data(), e->aux_buf.size() * sizeof(float)) != kTfLiteOk) return nullptr;
    e->aux_ptr = e->aux_buf.data();
  }
  auto t1 = std::chrono::steady_clock::now();
  const double inferMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

  // Optional XFeat candidate keypoints (already in 640x480 coordinates)
  std::vector<RaCoKeypoint> extraKps;
  if (extraKpsXYJ != nullptr && extraCount > 0) {
    const jsize exLen = env->GetArrayLength(extraKpsXYJ);
    const int nEx = std::min((int)extraCount, (int)(exLen / 2));
    if (nEx > 0) {
      std::vector<float> tmp((size_t)nEx * 2);
      env->GetFloatArrayRegion(extraKpsXYJ, 0, (jsize)(nEx * 2), tmp.data());
      extraKps.reserve(nEx);
      for (int i = 0; i < nEx; ++i) {
        RaCoKeypoint kp;
        const float xf = clampf(tmp[2 * i], 0.0f, OUT_W - 1.0f);
        const float yf = clampf(tmp[2 * i + 1], 0.0f, OUT_H - 1.0f);
        if (isCropped) {
          const float xc = ((xf + 0.5f) - offX640) / cf - 0.5f;
          const float yc = ((yf + 0.5f) - offY640) / cf - 0.5f;
          if (xc < 0.0f || xc > OUT_W - 1.0f || yc < 0.0f || yc > OUT_H - 1.0f) continue;
          kp.x640 = xc;
          kp.y640 = yc;
          populateAuxForKeypoint(e, kp);
          kp.x640 = xf;
          kp.y640 = yf;
          kp.sxx *= cf2;
          kp.sxy *= cf2;
          kp.syy *= cf2;
        } else {
          kp.x640 = xf;
          kp.y640 = yf;
          populateAuxForKeypoint(e, kp);
        }
        extraKps.push_back(kp);
      }
    }
  }

  std::vector<RaCoKeypoint> finalKps;
  if (mergeMode == 1 || variant == VARIANT_RANKER) {
    // Opt B: XFeat candidates re-ranked by RaCo Ranker
    finalKps = std::move(extraKps);
    if ((int)finalKps.size() > cap) {
      std::partial_sort(finalKps.begin(), finalKps.begin() + cap, finalKps.end(),
                        [](const RaCoKeypoint& a, const RaCoKeypoint& b) { return a.rank > b.rank; });
      finalKps.resize(cap);
    } else {
      std::sort(finalKps.begin(), finalKps.end(),
                [](const RaCoKeypoint& a, const RaCoKeypoint& b) { return a.rank > b.rank; });
    }
  } else {
    const auto objRoi = supervins::getObjectRoi640();
    std::vector<RaCoKeypoint> racoKps;
    extractRaCoKeypoints(e, racoKps, objRoi, isCropped, offX640, offY640, cf);
    if (isCropped) {
      // Exact pixel-center mapping from cropped 640x480 back into full-frame 640x480 coordinates,
      // and variance scaling by cropFrac^2 so anisotropic RaCo covariance matches full-frame pixels.
      for (auto& kp : racoKps) {
        kp.x640 = clampf(offX640 + cf * (kp.x640 + 0.5f) - 0.5f, 0.0f, OUT_W - 1.0f);
        kp.y640 = clampf(offY640 + cf * (kp.y640 + 0.5f) - 0.5f, 0.0f, OUT_H - 1.0f);
        kp.sxx *= cf2;
        kp.sxy *= cf2;
        kp.syy *= cf2;
      }
    }

    if (mergeMode == 2 && !extraKps.empty()) {
      // Union (top-600 RaCo + XFeat candidates) -> sort by RaCo Ranker -> dedup(4px) -> top cap
      if ((int)racoKps.size() > 600) {
        std::partial_sort(racoKps.begin(), racoKps.begin() + 600, racoKps.end(),
                          [](const RaCoKeypoint& a, const RaCoKeypoint& b) { return a.rank > b.rank; });
        racoKps.resize(600);
      }
      racoKps.insert(racoKps.end(), extraKps.begin(), extraKps.end());
      std::sort(racoKps.begin(), racoKps.end(),
                [](const RaCoKeypoint& a, const RaCoKeypoint& b) { return a.rank > b.rank; });
      finalKps.reserve(cap);
      dedupAppend(finalKps, racoKps, cap, 4.0f);
    } else if (mergeMode == 3 && !extraKps.empty()) {
      // Mix: top cap/2 RaCo + dedup XFeat up to cap
      const int halfCap = cap / 2;
      if ((int)racoKps.size() > halfCap) {
        std::partial_sort(racoKps.begin(), racoKps.begin() + halfCap, racoKps.end(),
                          [](const RaCoKeypoint& a, const RaCoKeypoint& b) { return a.rank > b.rank; });
        racoKps.resize(halfCap);
      } else {
        std::sort(racoKps.begin(), racoKps.end(),
                  [](const RaCoKeypoint& a, const RaCoKeypoint& b) { return a.rank > b.rank; });
      }
      finalKps = std::move(racoKps);
      finalKps.reserve(cap);
      dedupAppend(finalKps, extraKps, cap, 4.0f);
    } else {
      // Pure RaCo (Opt A or Opt C) with adjustable viewfinder ROI (70%+) or 3D-Scan-Box (35%) quota
      int objPicked = 0;
      supervins::selectTopKWithObjectRoi(racoKps, cap, objRoi, e->auxCh >= 4, objRoi.quota, &objPicked);
      finalKps = std::move(racoKps);
      (void)objPicked;
    }
  }

  auto t2 = std::chrono::steady_clock::now();
  const double postMs = std::chrono::duration<double, std::milli>(t2 - t1).count();

  static int s_log_cnt[NUM_VARIANTS] = {0, 0, 0};
  if (++s_log_cnt[variant] % 20 == 1) {
    const auto objRoi = supervins::getObjectRoi640();
    int objCnt = 0;
    if (objRoi.active) {
      for (const auto& k : finalKps) if (objRoi.contains(k.x640, k.y640)) ++objCnt;
    }
    if (isCropped) {
      RACO_LOG("RaCo[v%d m%d %s crop=%.2f] prep=%.2fms infer=%.1fms post=%.1fms kp=%zu obj=%d",
               variant, (int)mergeMode, e->backendName.c_str(), cf, prepMs, inferMs, postMs, finalKps.size(), objCnt);
    } else {
      RACO_LOG("RaCo[v%d m%d %s] prep=%.2fms infer=%.1fms post=%.1fms kp=%zu obj=%d",
               variant, (int)mergeMode, e->backendName.c_str(), prepMs, inferMs, postMs, finalKps.size(), objCnt);
    }
  }

  std::vector<float> out;
  out.reserve(4 + finalKps.size() * 6);
  out.push_back((float)finalKps.size());
  out.push_back((float)inferMs);
  out.push_back((float)postMs);
  out.push_back(e->auxCh >= 4 ? 1.0f : 0.0f);
  for (const auto& k : finalKps) {
    out.push_back(k.x640);
    out.push_back(k.y640);
    out.push_back(k.rank);
    out.push_back(k.sxx);
    out.push_back(k.sxy);
    out.push_back(k.syy);
  }

  jfloatArray arr = env->NewFloatArray((jsize)out.size());
  if (!arr) return nullptr;
  env->SetFloatArrayRegion(arr, 0, (jsize)out.size(), out.data());
  return arr;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRaCoDetectVariantYuv(
    JNIEnv* env, jclass,
    jint variant,
    jbyteArray yJ, jbyteArray uJ, jbyteArray vJ,
    jint yStride, jint uvStride, jint uvPixStride,
    jint srcW, jint srcH, jint maxKp,
    jfloatArray extraKpsXYJ, jint extraCount, jint mergeMode) {
  return detectVariantYuvImpl(
      env, variant, yJ, uJ, vJ, yStride, uvStride, uvPixStride,
      srcW, srcH, maxKp, extraKpsXYJ, extraCount, mergeMode, 1.0f);
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRaCoDetectVariantYuvCrop(
    JNIEnv* env, jclass,
    jint variant,
    jbyteArray yJ, jbyteArray uJ, jbyteArray vJ,
    jint yStride, jint uvStride, jint uvPixStride,
    jint srcW, jint srcH, jint maxKp,
    jfloatArray extraKpsXYJ, jint extraCount, jint mergeMode,
    jfloat cropFrac) {
  return detectVariantYuvImpl(
      env, variant, yJ, uJ, vJ, yStride, uvStride, uvPixStride,
      srcW, srcH, maxKp, extraKpsXYJ, extraCount, mergeMode, cropFrac);
}

// PoseLib 5-pt calibrated relative-pose LO-RANSAC + Cauchy nonlinear refinement
// (with 4-pt homography fallback for stationary / near-zero-parallax frames).
// Output: [inliers, total, rotDeg, poselibMs, solverMode(1=PL-E, 2=PL-H, 0=none), mask0..mask_{total-1}]
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativePoseLibVerifyMatches(
    JNIEnv* env, jclass,
    jfloatArray kp0J, jfloatArray kp1J, jintArray pairsJ,
    jdouble fx, jdouble fy, jdouble cx, jdouble cy,
    jdoubleArray dist4J, jdouble ransacPx) {
  if (!kp0J || !kp1J || !pairsJ) return nullptr;

  const jsize kp0Len = env->GetArrayLength(kp0J);
  const jsize kp1Len = env->GetArrayLength(kp1J);
  const jsize pairsLen = env->GetArrayLength(pairsJ);
  if (pairsLen < 1) return nullptr;

  std::vector<int> pairs(pairsLen);
  env->GetIntArrayRegion(pairsJ, 0, pairsLen, pairs.data());
  const int count = std::min(pairs[0], (int)((pairsLen - 1) / 2));
  if (count <= 0) {
    float hdr[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    jfloatArray arr = env->NewFloatArray(5);
    if (arr) env->SetFloatArrayRegion(arr, 0, 5, hdr);
    return arr;
  }

  std::vector<float> kp0(kp0Len), kp1(kp1Len);
  env->GetFloatArrayRegion(kp0J, 0, kp0Len, kp0.data());
  env->GetFloatArrayRegion(kp1J, 0, kp1Len, kp1.data());

  const int n0 = (int)(kp0Len / 2);
  const int n1 = (int)(kp1Len / 2);

  std::vector<poselib::Point2D> pts0, pts1;
  std::vector<int> validPairIdx;
  pts0.reserve(count);
  pts1.reserve(count);
  validPairIdx.reserve(count);
  double dispSum = 0.0;
  for (int i = 0; i < count; ++i) {
    const int a = pairs[1 + i * 2];
    const int b = pairs[2 + i * 2];
    if (a < 0 || a >= n0 || b < 0 || b >= n1) continue;
    const double x0 = kp0[a * 2], y0 = kp0[a * 2 + 1];
    const double x1 = kp1[b * 2], y1 = kp1[b * 2 + 1];
    pts0.emplace_back(x0, y0);
    pts1.emplace_back(x1, y1);
    validPairIdx.push_back(i);
    dispSum += std::hypot(x1 - x0, y1 - y0);
  }

  std::vector<float> out(5 + count, 0.f);
  out[1] = (float)count;
  if (pts0.size() < 5) {
    jfloatArray arr = env->NewFloatArray((jsize)out.size());
    if (arr) env->SetFloatArrayRegion(arr, 0, (jsize)out.size(), out.data());
    return arr;
  }

  const double fSafeX = (fx > 10.0) ? fx : 520.0;
  const double fSafeY = (fy > 10.0) ? fy : 520.0;
  const double cSafeX = (cx > 1.0 && cx < OUT_W) ? cx : (OUT_W * 0.5);
  const double cSafeY = (cy > 1.0 && cy < OUT_H) ? cy : (OUT_H * 0.5);

  double d4[4] = {0.0, 0.0, 0.0, 0.0};
  bool hasDist = false;
  if (dist4J && env->GetArrayLength(dist4J) >= 4) {
    env->GetDoubleArrayRegion(dist4J, 0, 4, d4);
    hasDist = (std::abs(d4[0]) + std::abs(d4[1]) + std::abs(d4[2]) + std::abs(d4[3])) > 1e-6;
  }

  poselib::Camera cam = hasDist
      ? poselib::Camera("OPENCV", {fSafeX, fSafeY, cSafeX, cSafeY, d4[0], d4[1], d4[2], d4[3]}, (int)OUT_W, (int)OUT_H)
      : poselib::Camera("PINHOLE", {fSafeX, fSafeY, cSafeX, cSafeY}, (int)OUT_W, (int)OUT_H);

  const double threshPx = std::max(0.5, std::min(10.0, (double)ransacPx));
  const double avgDisp = dispSum / (double)pts0.size();

  auto t0 = std::chrono::steady_clock::now();

  poselib::RansacOptions rOpt;
  rOpt.max_iterations = 500;
  rOpt.min_iterations = 30;
  rOpt.success_prob = 0.999;
  rOpt.max_epipolar_error = threshPx;
  rOpt.max_reproj_error = threshPx * 1.5;
  rOpt.seed = 42;

  poselib::BundleOptions bOpt;
  bOpt.max_iterations = 25;
  bOpt.loss_type = poselib::BundleOptions::CAUCHY;
  bOpt.loss_scale = threshPx;

  poselib::CameraPose relPose;
  std::vector<char> inlMask;
  const poselib::RansacStats statsE = poselib::estimate_relative_pose(
      pts0, pts1, cam, cam, rOpt, bOpt, &relPose, &inlMask);
  size_t bestInl = (inlMask.size() == pts0.size()) ? statsE.num_inliers : 0;
  int solverMode = (bestInl >= 5) ? 1 : 0;
  double rotDeg = 0.0;
  if (solverMode == 1) {
    const Eigen::Matrix3d R = relPose.R();
    const double tr = std::max(-1.0, std::min(1.0, (R.trace() - 1.0) * 0.5));
    rotDeg = std::acos(tr) * (180.0 / M_PI);
  }

  if (avgDisp < 1.5 && (solverMode == 0 || bestInl * 2 < pts0.size())) {
    Eigen::Matrix3d H = Eigen::Matrix3d::Identity();
    std::vector<char> hMask;
    const poselib::RansacStats statsH = poselib::estimate_homography(
        pts0, pts1, rOpt, bOpt, &H, &hMask);
    if (hMask.size() == pts0.size() && statsH.num_inliers > bestInl) {
      bestInl = statsH.num_inliers;
      inlMask = std::move(hMask);
      solverMode = 2;
      Eigen::Matrix3d K;
      K << fSafeX, 0.0, cSafeX,
           0.0, fSafeY, cSafeY,
           0.0, 0.0, 1.0;
      Eigen::Matrix3d Rapprox = K.inverse() * H * K;
      Eigen::JacobiSVD<Eigen::Matrix3d> svd(Rapprox, Eigen::ComputeFullU | Eigen::ComputeFullV);
      Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
      if (R.determinant() < 0.0) {
        Eigen::Matrix3d U = svd.matrixU();
        U.col(2) *= -1.0;
        R = U * svd.matrixV().transpose();
      }
      const double tr = std::max(-1.0, std::min(1.0, (R.trace() - 1.0) * 0.5));
      rotDeg = std::acos(tr) * (180.0 / M_PI);
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  const double poselibMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

  out[0] = (float)bestInl;
  out[1] = (float)count;
  out[2] = (float)rotDeg;
  out[3] = (float)poselibMs;
  out[4] = (float)solverMode;
  if (inlMask.size() == pts0.size()) {
    for (size_t k = 0; k < pts0.size(); ++k) {
      out[5 + validPairIdx[k]] = inlMask[k] ? 1.0f : 0.0f;
    }
  }

  jfloatArray arr = env->NewFloatArray((jsize)out.size());
  if (!arr) return nullptr;
  env->SetFloatArrayRegion(arr, 0, (jsize)out.size(), out.data());
  return arr;
}

namespace {
int racoDetectRgb640Impl(
    const uint8_t* rgb640x480, int maxKp, float* outKpsXY, float* outCovs3, bool* outHasCov) {
  if (outHasCov) *outHasCov = false;
  if (!rgb640x480 || !outKpsXY || maxKp <= 0) return 0;
  std::lock_guard<std::mutex> lock(g_raco_mtx);
  RaCoEngine* e = (g_engines[VARIANT_COV] && g_engines[VARIANT_COV]->ready)
      ? g_engines[VARIANT_COV]
      : ((g_engines[VARIANT_FAST] && g_engines[VARIANT_FAST]->ready) ? g_engines[VARIANT_FAST] : nullptr);
  if (!e || !e->in_img || !e->out_score || !e->out_aux) return 0;

  const int cap = std::max(16, std::min(1024, maxKp));
  const int dstW = e->inW;
  const int dstH = e->inH;

  if (e->in_is_int16) {
    auto* dst16 = static_cast<int16_t*>(TfLiteTensorData(e->in_img));
    if (!dst16) return 0;
    fillRgbFromRgbInt16(rgb640x480, (int)OUT_W, (int)OUT_H, dstW, dstH, e->rgb_lut, dst16);
  } else {
    fillRgbFromRgbFloat(rgb640x480, (int)OUT_W, (int)OUT_H, dstW, dstH, e->in_buf.data());
    if (TfLiteTensorCopyFromBuffer(e->in_img, e->in_buf.data(), e->in_buf.size() * sizeof(float)) != kTfLiteOk) {
      return 0;
    }
  }

  if (TfLiteInterpreterInvoke(e->interp) != kTfLiteOk) return 0;

  const auto* directSc = static_cast<const float*>(TfLiteTensorData(e->out_score));
  if (directSc) {
    e->score_ptr = directSc;
  } else {
    if (TfLiteTensorCopyToBuffer(e->out_score, e->score_buf.data(), e->score_buf.size() * sizeof(float)) != kTfLiteOk) return 0;
    e->score_ptr = e->score_buf.data();
  }
  const auto* directAux = static_cast<const float*>(TfLiteTensorData(e->out_aux));
  if (directAux) {
    e->aux_ptr = directAux;
  } else {
    if (TfLiteTensorCopyToBuffer(e->out_aux, e->aux_buf.data(), e->aux_buf.size() * sizeof(float)) != kTfLiteOk) return 0;
    e->aux_ptr = e->aux_buf.data();
  }

  std::vector<RaCoKeypoint> kps;
  extractRaCoKeypoints(e, kps);
  if ((int)kps.size() > cap) {
    std::partial_sort(kps.begin(), kps.begin() + cap, kps.end(),
                      [](const RaCoKeypoint& a, const RaCoKeypoint& b) { return a.rank > b.rank; });
    kps.resize(cap);
  } else {
    std::sort(kps.begin(), kps.end(),
              [](const RaCoKeypoint& a, const RaCoKeypoint& b) { return a.rank > b.rank; });
  }

  const bool hasCov = (e->auxCh >= 4);
  if (outHasCov) *outHasCov = hasCov;
  const int n = (int)kps.size();
  for (int i = 0; i < n; ++i) {
    outKpsXY[i * 2 + 0] = kps[i].x640;
    outKpsXY[i * 2 + 1] = kps[i].y640;
    if (outCovs3) {
      if (hasCov) {
        outCovs3[i * 3 + 0] = kps[i].sxx;
        outCovs3[i * 3 + 1] = kps[i].sxy;
        outCovs3[i * 3 + 2] = kps[i].syy;
      } else {
        outCovs3[i * 3 + 0] = 1.5f;
        outCovs3[i * 3 + 1] = 0.0f;
        outCovs3[i * 3 + 2] = 1.5f;
      }
    }
  }
  return n;
}
}  // namespace

// JNI wrapper for offline Parallax SfM: RGB 640x480 -> [N, hasCov(0|1), x0, y0, sxx0, sxy0, syy0, ...]
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRaCoDetectRgb640(
    JNIEnv* env, jclass, jbyteArray rgb640J, jint maxKp) {
  if (!rgb640J || maxKp <= 0) return nullptr;
  constexpr jsize kExpected = 640 * 480 * 3;
  if (env->GetArrayLength(rgb640J) < kExpected) return nullptr;
  const int cap = std::max(16, std::min(1024, (int)maxKp));
  std::vector<uint8_t> rgb((size_t)kExpected);
  env->GetByteArrayRegion(rgb640J, 0, kExpected, reinterpret_cast<jbyte*>(rgb.data()));
  std::vector<float> kps((size_t)cap * 2);
  std::vector<float> covs((size_t)cap * 3);
  bool hasCov = false;
  const int n = racoDetectRgb640Impl(rgb.data(), cap, kps.data(), covs.data(), &hasCov);
  if (n <= 0) return nullptr;
  std::vector<float> out(2 + (size_t)n * 5);
  out[0] = (float)n;
  out[1] = hasCov ? 1.0f : 0.0f;
  for (int i = 0; i < n; ++i) {
    out[2 + i * 5 + 0] = kps[i * 2 + 0];
    out[2 + i * 5 + 1] = kps[i * 2 + 1];
    out[2 + i * 5 + 2] = covs[i * 3 + 0];
    out[2 + i * 5 + 3] = covs[i * 3 + 1];
    out[2 + i * 5 + 4] = covs[i * 3 + 2];
  }
  jfloatArray arr = env->NewFloatArray((jsize)out.size());
  if (!arr) return nullptr;
  env->SetFloatArrayRegion(arr, 0, (jsize)out.size(), out.data());
  return arr;
}
#endif  // !RACO_DOWNSAMPLE_ONLY
