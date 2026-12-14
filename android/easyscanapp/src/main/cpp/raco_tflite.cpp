// Native TFLite + QNN Hexagon HTP runner for HTP-optimized cvg/RaCo variants
// (Option A: raco_fast 1.9G MACs, Option B: raco_ranker 0.67G MACs, Option C: raco_cov 4.75G MACs)
// plus XFeat hybrid keypoint fusion & PoseLib (BSD-3-Clause) 5-pt / 4-pt LO-RANSAC verification.
#include <jni.h>
#include <android/log.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>
#include "PoseLib/robust.h"
#include "raco_object_roi.h"
#include "tensorflow/lite/core/c/c_api.h"
#include "QnnTFLiteDelegate.h"

#define RACO_LOG(...) __android_log_print(ANDROID_LOG_INFO, "RACOTFLITE", __VA_ARGS__)
#define RACO_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "RACOTFLITE", __VA_ARGS__)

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

inline float clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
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
      qopt.htp_options.performance_mode = kHtpBurst;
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
      qopt.htp_options.performance_mode = kHtpBurst;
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
      qopt.htp_options.performance_mode = kHtpBurst;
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

  // Tier 5: CPU XNNPACK (4 threads)
  auto* opts = TfLiteInterpreterOptionsCreate();
  TfLiteInterpreterOptionsSetNumThreads(opts, 4);
  e->interp = TfLiteInterpreterCreate(e->model, opts);
  TfLiteInterpreterOptionsDelete(opts);
  if (!e->interp || TfLiteInterpreterAllocateTensors(e->interp) != kTfLiteOk) {
    destroyInterp(e);
    return false;
  }
  e->backendName = "CPU";
  if (!bindTensors(e) || !sanityCheckEngine(e)) {
    destroyInterp(e);
    return false;
  }
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  RACO_LOG("RaCo[v%d] CPU fallback ready in %.0f ms", e->variant, ms);
  return true;
}

inline int clamp255(int v) {
  return v < 0 ? 0 : (v > 255 ? 255 : v);
}

// Fast fixed-point BT.601 YUV->RGB with precomputed column LUT writing int16 directly into TFLite input.
// Optional centered cropFrac in [0.5, 1.0] focuses RaCo onto the inner FOV at higher effective pixel density.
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
  const bool haveChroma = (uPlane != nullptr && vPlane != nullptr && uvStride > 0 && uvPixStride > 0);
  const float cf = clampf(cropFrac, 0.50f, 1.0f);
  const float roiW = (float)srcW * cf;
  const float roiH = (float)srcH * cf;
  const float roiX0 = 0.5f * ((float)srcW - roiW);
  const float roiY0 = 0.5f * ((float)srcH - roiH);
  const float fxScale = roiW / (float)dstW;
  const float fyScale = roiH / (float)dstH;
  int sxTab[RACO_W];
  int uvxTab[RACO_W];
  for (int dx = 0; dx < dstW; ++dx) {
    int sx = (int)(roiX0 + (dx + 0.5f) * fxScale);
    if (sx < 0) sx = 0;
    else if (sx >= srcW) sx = srcW - 1;
    sxTab[dx] = sx;
    uvxTab[dx] = (sx >> 1) * uvPixStride;
  }
  const int maxSx = (dstW > 0) ? sxTab[dstW - 1] : 0;
  const int maxUvx = (dstW > 0) ? uvxTab[dstW - 1] : 0;

  for (int dy = 0; dy < dstH; ++dy) {
    int sy = (int)(roiY0 + (dy + 0.5f) * fyScale);
    if (sy < 0) sy = 0;
    else if (sy >= srcH) sy = srcH - 1;
    const int yRowOff = sy * yStride;
    const int uvRowOff = (sy >> 1) * uvStride;
    int16_t* rowOut = dstRgb + (size_t)dy * dstW * 3;
    const bool yRowSafe = (yRowOff >= 0 && yRowOff + maxSx < yLen);
    const bool uvRowSafe = haveChroma && (uvRowOff >= 0 && uvRowOff + maxUvx < uLen && uvRowOff + maxUvx < vLen);
    if (yRowSafe && uvRowSafe) {
      const uint8_t* yRow = yPlane + yRowOff;
      const uint8_t* uRow = uPlane + uvRowOff;
      const uint8_t* vRow = vPlane + uvRowOff;
      for (int dx = 0; dx < dstW; ++dx) {
        const int Y = (int)yRow[sxTab[dx]];
        const int uvx = uvxTab[dx];
        const int U = (int)uRow[uvx] - 128;
        const int V = (int)vRow[uvx] - 128;
        // BT.601 fixed-point (Q8): 1.402≈359/256, 0.3441≈88/256, 0.7141≈183/256, 1.772≈454/256
        const int r = clamp255(Y + ((359 * V + 128) >> 8));
        const int g = clamp255(Y - ((88 * U + 183 * V + 128) >> 8));
        const int b = clamp255(Y + ((454 * U + 128) >> 8));
        rowOut[dx * 3 + 0] = rgbLut[r];
        rowOut[dx * 3 + 1] = rgbLut[g];
        rowOut[dx * 3 + 2] = rgbLut[b];
      }
    } else if (yRowSafe && !haveChroma) {
      const uint8_t* yRow = yPlane + yRowOff;
      for (int dx = 0; dx < dstW; ++dx) {
        const int16_t q = rgbLut[yRow[sxTab[dx]]];
        rowOut[dx * 3 + 0] = q;
        rowOut[dx * 3 + 1] = q;
        rowOut[dx * 3 + 2] = q;
      }
    } else {
      for (int dx = 0; dx < dstW; ++dx) {
        const int yIdx = yRowOff + sxTab[dx];
        const int Y = (yIdx >= 0 && yIdx < yLen) ? (int)yPlane[yIdx] : 0;
        if (haveChroma) {
          const int uvIdx = uvRowOff + uvxTab[dx];
          const int U = (uvIdx >= 0 && uvIdx < uLen) ? ((int)uPlane[uvIdx] - 128) : 0;
          const int V = (uvIdx >= 0 && uvIdx < vLen) ? ((int)vPlane[uvIdx] - 128) : 0;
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

void fillRgbFromYuv(
    const uint8_t* yPlane, int yLen,
    const uint8_t* uPlane, int uLen,
    const uint8_t* vPlane, int vLen,
    int yStride, int uvStride, int uvPixStride,
    int srcW, int srcH,
    int dstW, int dstH,
    float* dstRgb,
    float cropFrac = 1.0f) {
  const bool haveChroma = (uPlane != nullptr && vPlane != nullptr && uvStride > 0 && uvPixStride > 0);
  const float cf = clampf(cropFrac, 0.50f, 1.0f);
  const float roiW = (float)srcW * cf;
  const float roiH = (float)srcH * cf;
  const float roiX0 = 0.5f * ((float)srcW - roiW);
  const float roiY0 = 0.5f * ((float)srcH - roiH);
  const float fxScale = roiW / (float)dstW;
  const float fyScale = roiH / (float)dstH;
  constexpr float kInv255 = 1.0f / 255.0f;
  int sxTab[RACO_W];
  int uvxTab[RACO_W];
  for (int dx = 0; dx < dstW; ++dx) {
    int sx = (int)(roiX0 + (dx + 0.5f) * fxScale);
    if (sx < 0) sx = 0;
    else if (sx >= srcW) sx = srcW - 1;
    sxTab[dx] = sx;
    uvxTab[dx] = (sx >> 1) * uvPixStride;
  }
  for (int dy = 0; dy < dstH; ++dy) {
    int sy = (int)(roiY0 + (dy + 0.5f) * fyScale);
    if (sy < 0) sy = 0;
    else if (sy >= srcH) sy = srcH - 1;
    const int yRowOff = sy * yStride;
    const int uvRowOff = (sy >> 1) * uvStride;
    float* rowOut = dstRgb + (size_t)dy * dstW * 3;
    for (int dx = 0; dx < dstW; ++dx) {
      const int yIdx = yRowOff + sxTab[dx];
      const int Y = (yIdx >= 0 && yIdx < yLen) ? (int)yPlane[yIdx] : 0;
      if (haveChroma) {
        const int uvIdx = uvRowOff + uvxTab[dx];
        const int U = (uvIdx >= 0 && uvIdx < uLen) ? ((int)uPlane[uvIdx] - 128) : 0;
        const int V = (uvIdx >= 0 && uvIdx < vLen) ? ((int)vPlane[uvIdx] - 128) : 0;
        rowOut[dx * 3 + 0] = clamp255(Y + ((359 * V + 128) >> 8)) * kInv255;
        rowOut[dx * 3 + 1] = clamp255(Y - ((88 * U + 183 * V + 128) >> 8)) * kInv255;
        rowOut[dx * 3 + 2] = clamp255(Y + ((454 * U + 128) >> 8)) * kInv255;
      } else {
        const float g = Y * kInv255;
        rowOut[dx * 3 + 0] = g;
        rowOut[dx * 3 + 1] = g;
        rowOut[dx * 3 + 2] = g;
      }
    }
  }
}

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
  // Zero-copy ART pinning avoids copying 5.5 MB of 1920x1440 YUV planes per frame.
  auto* yPtr = static_cast<jbyte*>(env->GetPrimitiveArrayCritical(yJ, nullptr));
  auto* uPtr = (yPtr && uJ) ? static_cast<jbyte*>(env->GetPrimitiveArrayCritical(uJ, nullptr)) : nullptr;
  auto* vPtr = (yPtr && vJ) ? static_cast<jbyte*>(env->GetPrimitiveArrayCritical(vJ, nullptr)) : nullptr;
  if (!yPtr) {
    return nullptr;
  }

  if (e->in_is_int16) {
    fillRgbFromYuvInt16(
        reinterpret_cast<const uint8_t*>(yPtr), (int)yLen,
        reinterpret_cast<const uint8_t*>(uPtr), (int)uLen,
        reinterpret_cast<const uint8_t*>(vPtr), (int)vLen,
        yStride, uvStride, uvPixStride, srcW, srcH, e->inW, e->inH, e->rgb_lut, dst16, cf);
  } else {
    fillRgbFromYuv(
        reinterpret_cast<const uint8_t*>(yPtr), (int)yLen,
        reinterpret_cast<const uint8_t*>(uPtr), (int)uLen,
        reinterpret_cast<const uint8_t*>(vPtr), (int)vLen,
        yStride, uvStride, uvPixStride, srcW, srcH, e->inW, e->inH, e->in_buf.data(), cf);
  }

  if (vPtr) env->ReleasePrimitiveArrayCritical(vJ, vPtr, JNI_ABORT);
  if (uPtr) env->ReleasePrimitiveArrayCritical(uJ, uPtr, JNI_ABORT);
  env->ReleasePrimitiveArrayCritical(yJ, yPtr, JNI_ABORT);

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
  const float fxScale = (float)OUT_W / (float)dstW;
  const float fyScale = (float)OUT_H / (float)dstH;
  int sxTab[RACO_W];
  for (int dx = 0; dx < dstW; ++dx) {
    int sx = (int)((dx + 0.5f) * fxScale);
    if (sx >= (int)OUT_W) sx = (int)OUT_W - 1;
    sxTab[dx] = sx;
  }

  if (e->in_is_int16) {
    auto* dst16 = static_cast<int16_t*>(TfLiteTensorData(e->in_img));
    if (!dst16) return 0;
    for (int dy = 0; dy < dstH; ++dy) {
      int sy = (int)((dy + 0.5f) * fyScale);
      if (sy >= (int)OUT_H) sy = (int)OUT_H - 1;
      const uint8_t* srcRow = rgb640x480 + (size_t)sy * (int)OUT_W * 3;
      int16_t* dstRow = dst16 + (size_t)dy * dstW * 3;
      for (int dx = 0; dx < dstW; ++dx) {
        const uint8_t* p = srcRow + (size_t)sxTab[dx] * 3;
        dstRow[dx * 3 + 0] = e->rgb_lut[p[0]];
        dstRow[dx * 3 + 1] = e->rgb_lut[p[1]];
        dstRow[dx * 3 + 2] = e->rgb_lut[p[2]];
      }
    }
  } else {
    constexpr float kInv255 = 1.0f / 255.0f;
    for (int dy = 0; dy < dstH; ++dy) {
      int sy = (int)((dy + 0.5f) * fyScale);
      if (sy >= (int)OUT_H) sy = (int)OUT_H - 1;
      const uint8_t* srcRow = rgb640x480 + (size_t)sy * (int)OUT_W * 3;
      float* dstRow = e->in_buf.data() + (size_t)dy * dstW * 3;
      for (int dx = 0; dx < dstW; ++dx) {
        const uint8_t* p = srcRow + (size_t)sxTab[dx] * 3;
        dstRow[dx * 3 + 0] = p[0] * kInv255;
        dstRow[dx * 3 + 1] = p[1] * kInv255;
        dstRow[dx * 3 + 2] = p[2] * kInv255;
      }
    }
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
