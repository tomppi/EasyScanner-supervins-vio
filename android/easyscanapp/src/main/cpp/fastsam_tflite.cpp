#include <jni.h>
#include <android/log.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#include <sys/stat.h>

#include "fastsam_selector.h"
#include "tensorflow/lite/core/c/c_api.h"
#include "QnnTFLiteDelegate.h"

#define FSLOG(...) __android_log_print(ANDROID_LOG_INFO, "FASTSAM", __VA_ARGS__)
#define FSLOGW(...) __android_log_print(ANDROID_LOG_WARN, "FASTSAM", __VA_ARGS__)

namespace {

constexpr int FS_IN_W = 640;
constexpr int FS_IN_H = 640;
constexpr int FS_NUM_ANCHORS = 8400;
constexpr int FS_PROTO_H = 160;
constexpr int FS_PROTO_W = 160;
constexpr int FS_PROTO_C = 32;
constexpr float FS_CONF_THRESH = 0.25f;
constexpr float FS_NMS_IOU = 0.70f;
constexpr int FS_MAX_CANDS = 48;

struct FastSamEngine {
  TfLiteModel* model = nullptr;
  TfLiteInterpreter* interp = nullptr;
  TfLiteDelegate* qnn = nullptr;

  TfLiteTensor* in_img = nullptr;             // [1, 640, 640, 3] int16 (W8A16) or float32 RGB [0..1]
  const TfLiteTensor* out_boxes = nullptr;    // [1, 8400, 4] xyxy in 0..640
  const TfLiteTensor* out_scores = nullptr;   // [1, 8400] [0..1]
  const TfLiteTensor* out_coeffs = nullptr;   // [1, 8400, 32]
  const TfLiteTensor* out_protos = nullptr;   // [1, 160, 160, 32] NHWC

  bool in_is_i16 = false;
  bool boxes_is_i16 = false;
  bool scores_is_i16 = false;
  bool coeffs_is_i16 = false;
  bool protos_is_i16 = false;

  TfLiteQuantizationParams boxes_qp{1.0f, 0};
  TfLiteQuantizationParams scores_qp{1.0f, 0};
  TfLiteQuantizationParams coeffs_qp{1.0f, 0};
  TfLiteQuantizationParams protos_qp{1.0f, 0};

  int16_t rgb_lut_i16[256] = {};
  int16_t pad_i16 = 0;

  std::vector<float> in_buf_f32;
  std::vector<int16_t> in_buf_i16;
  std::vector<float> boxes_buf;
  std::vector<float> scores_buf;
  std::vector<float> coeffs_buf;
  std::vector<float> protos_buf;
  std::vector<int16_t> boxes_i16_buf;
  std::vector<int16_t> scores_i16_buf;
  std::vector<int16_t> coeffs_i16_buf;
  std::vector<int16_t> protos_i16_buf;
  std::vector<uint8_t> y_buf;
  std::vector<uint8_t> u_buf;
  std::vector<uint8_t> v_buf;
  uint8_t grid_y[fastsam::kMaskBytes] = {};
  uint8_t grid_u[fastsam::kMaskBytes] = {};
  uint8_t grid_v[fastsam::kMaskBytes] = {};
  uint8_t grid_grad[fastsam::kMaskBytes] = {};
  uint8_t hires_mask[fastsam::kHiResMaskBytes] = {};

  bool ready = false;
  std::string backend = "OFF";
};

std::mutex g_fs_mtx;
std::atomic<bool> g_fs_ready{false};
FastSamEngine* g_fs = nullptr;

std::string tname(const TfLiteTensor* t) {
  const char* n = t ? TfLiteTensorName(t) : nullptr;
  return n ? std::string(n) : std::string();
}

size_t elemSize(TfLiteType ty) {
  return (ty == kTfLiteInt16) ? sizeof(int16_t) : (ty == kTfLiteFloat32 ? sizeof(float) : 0);
}

bool mapAndVerify(FastSamEngine* e) {
  e->in_img = nullptr;
  e->out_boxes = e->out_scores = e->out_coeffs = e->out_protos = nullptr;
  if (!e->interp) return false;
  if (TfLiteInterpreterGetInputTensorCount(e->interp) < 1 ||
      TfLiteInterpreterGetOutputTensorCount(e->interp) < 4) {
    return false;
  }
  e->in_img = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(e->interp, 0));
  const TfLiteType inTy = TfLiteTensorType(e->in_img);
  const size_t inElem = elemSize(inTy);
  if (inElem == 0 || TfLiteTensorByteSize(e->in_img) != (size_t)FS_IN_W * FS_IN_H * 3 * inElem) {
    FSLOGW("FastSAM unsupported input type=%d bytes=%zu", (int)inTy, TfLiteTensorByteSize(e->in_img));
    return false;
  }
  e->in_is_i16 = (inTy == kTfLiteInt16);
  if (e->in_is_i16) {
    const TfLiteQuantizationParams qp = TfLiteTensorQuantizationParams(e->in_img);
    const float invScale = (qp.scale > 0.0f) ? (1.0f / qp.scale) : 32767.0f;
    for (int v = 0; v < 256; ++v) {
      const int q = (int)std::lrintf((v / 255.0f) * invScale) + qp.zero_point;
      e->rgb_lut_i16[v] = (int16_t)(q < -32768 ? -32768 : (q > 32767 ? 32767 : q));
    }
    e->pad_i16 = e->rgb_lut_i16[114];
  }

  const int no = TfLiteInterpreterGetOutputTensorCount(e->interp);
  for (int i = 0; i < no; ++i) {
    const TfLiteTensor* t = TfLiteInterpreterGetOutputTensor(e->interp, i);
    const std::string n = tname(t);
    const size_t es = elemSize(TfLiteTensorType(t));
    if (es == 0) continue;
    const size_t ne = TfLiteTensorByteSize(t) / es;
    if (n.find("box") != std::string::npos || ne == (size_t)FS_NUM_ANCHORS * 4) {
      if (!e->out_boxes) e->out_boxes = t;
    } else if (n.find("score") != std::string::npos || ne == (size_t)FS_NUM_ANCHORS) {
      if (!e->out_scores) e->out_scores = t;
    } else if (n.find("coeff") != std::string::npos || ne == (size_t)FS_NUM_ANCHORS * FS_PROTO_C) {
      if (!e->out_coeffs) e->out_coeffs = t;
    } else if (n.find("proto") != std::string::npos || ne == (size_t)FS_PROTO_H * FS_PROTO_W * FS_PROTO_C) {
      if (!e->out_protos) e->out_protos = t;
    }
  }
  const bool ok = e->in_img && e->out_boxes && e->out_scores && e->out_coeffs && e->out_protos &&
                  TfLiteTensorByteSize(e->out_boxes) == (size_t)FS_NUM_ANCHORS * 4 * elemSize(TfLiteTensorType(e->out_boxes)) &&
                  TfLiteTensorByteSize(e->out_scores) == (size_t)FS_NUM_ANCHORS * elemSize(TfLiteTensorType(e->out_scores)) &&
                  TfLiteTensorByteSize(e->out_coeffs) == (size_t)FS_NUM_ANCHORS * FS_PROTO_C * elemSize(TfLiteTensorType(e->out_coeffs)) &&
                  TfLiteTensorByteSize(e->out_protos) == (size_t)FS_PROTO_H * FS_PROTO_W * FS_PROTO_C * elemSize(TfLiteTensorType(e->out_protos));
  if (!ok) {
    FSLOGW("FastSAM tensor contract mismatch: in=%zu box=%zu sc=%zu coef=%zu proto=%zu",
           e->in_img ? TfLiteTensorByteSize(e->in_img) : 0,
           e->out_boxes ? TfLiteTensorByteSize(e->out_boxes) : 0,
           e->out_scores ? TfLiteTensorByteSize(e->out_scores) : 0,
           e->out_coeffs ? TfLiteTensorByteSize(e->out_coeffs) : 0,
           e->out_protos ? TfLiteTensorByteSize(e->out_protos) : 0);
    return false;
  }
  e->boxes_is_i16 = (TfLiteTensorType(e->out_boxes) == kTfLiteInt16);
  e->scores_is_i16 = (TfLiteTensorType(e->out_scores) == kTfLiteInt16);
  e->coeffs_is_i16 = (TfLiteTensorType(e->out_coeffs) == kTfLiteInt16);
  e->protos_is_i16 = (TfLiteTensorType(e->out_protos) == kTfLiteInt16);
  e->boxes_qp = TfLiteTensorQuantizationParams(e->out_boxes);
  e->scores_qp = TfLiteTensorQuantizationParams(e->out_scores);
  e->coeffs_qp = TfLiteTensorQuantizationParams(e->out_coeffs);
  e->protos_qp = TfLiteTensorQuantizationParams(e->out_protos);
  return true;
}

bool tryInitDelegate(FastSamEngine* e, const char* label, TfLiteQnnDelegateOptions& qopt,
                     std::chrono::steady_clock::time_point t0) {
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
    e->backend = label;
    if (mapAndVerify(e)) {
      if (void* p = TfLiteTensorData(e->in_img)) {
        std::memset(p, 0, TfLiteTensorByteSize(e->in_img));
      }
      const auto tW0 = std::chrono::steady_clock::now();
      if (TfLiteInterpreterInvoke(interp) == kTfLiteOk) {
        const double warmMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tW0).count();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        FSLOG("FastSAM-S %s ready in %.0f ms (warmup=%.1f ms, in=%s)",
              label, ms, warmMs, e->in_is_i16 ? "INT16" : "FP32");
        return true;
      }
      FSLOGW("FastSAM-S %s warmup invoke failed; falling back", label);
    }
    TfLiteInterpreterDelete(interp);
    TfLiteQnnDelegateDelete(del);
    e->interp = nullptr;
    e->qnn = nullptr;
    e->backend = "OFF";
    return false;
  }
  if (interp) TfLiteInterpreterDelete(interp);
  TfLiteQnnDelegateDelete(del);
  return false;
}

inline float boxIou(const float* a, const float* b) {
  const float xx1 = std::max(a[0], b[0]);
  const float yy1 = std::max(a[1], b[1]);
  const float xx2 = std::min(a[2], b[2]);
  const float yy2 = std::min(a[3], b[3]);
  const float w = std::max(0.f, xx2 - xx1);
  const float h = std::max(0.f, yy2 - yy1);
  const float inter = w * h;
  if (inter <= 0.f) return 0.f;
  const float aa = std::max(0.f, a[2] - a[0]) * std::max(0.f, a[3] - a[1]);
  const float ab = std::max(0.f, b[2] - b[0]) * std::max(0.f, b[3] - b[1]);
  const float uni = aa + ab - inter;
  return (uni > 1e-6f) ? (inter / uni) : 0.f;
}

inline float dot32_f32(const float* a, const float* b) {
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  for (int c = 0; c < 32; c += 4) {
    s0 += a[c] * b[c];
    s1 += a[c + 1] * b[c + 1];
    s2 += a[c + 2] * b[c + 2];
    s3 += a[c + 3] * b[c + 3];
  }
  return (s0 + s1) + (s2 + s3);
}

inline int64_t dot32_i16(const int16_t* a, const int16_t* b) {
  int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int c = 0; c < 32; c += 4) {
    s0 += (int64_t)a[c] * (int64_t)b[c];
    s1 += (int64_t)a[c + 1] * (int64_t)b[c + 1];
    s2 += (int64_t)a[c + 2] * (int64_t)b[c + 2];
    s3 += (int64_t)a[c + 3] * (int64_t)b[c + 3];
  }
  return (s0 + s1) + (s2 + s3);
}

template <typename OutT>
void fillLetterboxRgbFromYuvT(
    const uint8_t* yPlane, const uint8_t* uPlane, const uint8_t* vPlane,
    int yStride, int uvStride, int uvPixStride, int srcW, int srcH,
    OutT* dstRgb, const OutT* byteLut, OutT padVal,
    float& outScale, int& outPadX, int& outPadY, int& outNewW, int& outNewH) {
  const float scale = std::min((float)FS_IN_W / (float)srcW, (float)FS_IN_H / (float)srcH);
  const int newW = std::max(1, std::min(FS_IN_W, (int)std::lround(srcW * scale)));
  const int newH = std::max(1, std::min(FS_IN_H, (int)std::lround(srcH * scale)));
  const int padX = (FS_IN_W - newW) / 2;
  const int padY = (FS_IN_H - newH) / 2;
  outScale = scale;
  outPadX = padX;
  outPadY = padY;
  outNewW = newW;
  outNewH = newH;

  if (padY > 0) {
    const int topElems = padY * FS_IN_W * 3;
    std::fill_n(dstRgb, topElems, padVal);
  }
  const int botStart = (padY + newH) * FS_IN_W * 3;
  const int totalElems = FS_IN_H * FS_IN_W * 3;
  if (botStart < totalElems) {
    std::fill_n(dstRgb + botStart, totalElems - botStart, padVal);
  }

  int sxTab[FS_IN_W];
  int uvxTab[FS_IN_W];
  const float invScaleX = (float)srcW / (float)newW;
  const float invScaleY = (float)srcH / (float)newH;
  for (int dx = 0; dx < newW; ++dx) {
    int sx = (int)((dx + 0.5f) * invScaleX);
    if (sx >= srcW) sx = srcW - 1;
    sxTab[dx] = sx;
    uvxTab[dx] = (sx >> 1) * uvPixStride;
  }

  const bool hasUv = (uPlane != nullptr && vPlane != nullptr && uvStride > 0 && uvPixStride > 0);
  for (int dy = 0; dy < newH; ++dy) {
    int sy = (int)((dy + 0.5f) * invScaleY);
    if (sy >= srcH) sy = srcH - 1;
    const uint8_t* yRow = yPlane + (size_t)sy * yStride;
    const uint8_t* uRow = hasUv ? (uPlane + (size_t)(sy >> 1) * uvStride) : nullptr;
    const uint8_t* vRow = hasUv ? (vPlane + (size_t)(sy >> 1) * uvStride) : nullptr;
    OutT* outRow = dstRgb + (size_t)(dy + padY) * FS_IN_W * 3;
    if (padX > 0) std::fill_n(outRow, padX * 3, padVal);
    OutT* activeRow = outRow + (size_t)padX * 3;
    if (hasUv) {
      for (int dx = 0; dx < newW; ++dx) {
        const int yv = (int)yRow[sxTab[dx]];
        const int uvo = uvxTab[dx];
        const int u = (int)uRow[uvo] - 128;
        const int v = (int)vRow[uvo] - 128;
        int ri = yv + ((359 * v) >> 8);
        int gi = yv - ((88 * u + 183 * v) >> 8);
        int bi = yv + ((454 * u) >> 8);
        ri = ri < 0 ? 0 : (ri > 255 ? 255 : ri);
        gi = gi < 0 ? 0 : (gi > 255 ? 255 : gi);
        bi = bi < 0 ? 0 : (bi > 255 ? 255 : bi);
        activeRow[dx * 3 + 0] = byteLut[ri];
        activeRow[dx * 3 + 1] = byteLut[gi];
        activeRow[dx * 3 + 2] = byteLut[bi];
      }
    } else {
      for (int dx = 0; dx < newW; ++dx) {
        const OutT g = byteLut[yRow[sxTab[dx]]];
        activeRow[dx * 3 + 0] = g;
        activeRow[dx * 3 + 1] = g;
        activeRow[dx * 3 + 2] = g;
      }
    }
    const int rightPad = FS_IN_W - (padX + newW);
    if (rightPad > 0) std::fill_n(outRow + (size_t)(padX + newW) * 3, rightPad * 3, padVal);
  }
}

void fillYuvGrid80x60(
    const uint8_t* yPlane, const uint8_t* uPlane, const uint8_t* vPlane,
    int yStride, int uvStride, int uvPixStride, int srcW, int srcH,
    uint8_t* gridY, uint8_t* gridU, uint8_t* gridV, uint8_t* gridGrad) {
  const bool hasUv = (uPlane != nullptr && vPlane != nullptr &&
                      gridU != nullptr && gridV != nullptr &&
                      uvStride > 0 && uvPixStride > 0);
  int sxA[fastsam::kMaskW];
  int sxB[fastsam::kMaskW];
  int uvxC[fastsam::kMaskW];
  for (int gx = 0; gx < fastsam::kMaskW; ++gx) {
    int xa = ((gx * 4 + 1) * srcW) / (fastsam::kMaskW * 4);
    int xb = ((gx * 4 + 3) * srcW) / (fastsam::kMaskW * 4);
    int xc = ((gx * 2 + 1) * srcW) / (fastsam::kMaskW * 2);
    if (xa >= srcW) xa = srcW - 1;
    if (xb >= srcW) xb = srcW - 1;
    if (xc >= srcW) xc = srcW - 1;
    sxA[gx] = xa;
    sxB[gx] = xb;
    uvxC[gx] = (xc >> 1) * uvPixStride;
  }

  for (int gy = 0; gy < fastsam::kMaskH; ++gy) {
    int ya = ((gy * 4 + 1) * srcH) / (fastsam::kMaskH * 4);
    int yb = ((gy * 4 + 3) * srcH) / (fastsam::kMaskH * 4);
    int yc = ((gy * 2 + 1) * srcH) / (fastsam::kMaskH * 2);
    if (ya >= srcH) ya = srcH - 1;
    if (yb >= srcH) yb = srcH - 1;
    if (yc >= srcH) yc = srcH - 1;
    const uint8_t* yRowA = yPlane + (size_t)ya * yStride;
    const uint8_t* yRowB = yPlane + (size_t)yb * yStride;
    const uint8_t* uRow = hasUv ? (uPlane + (size_t)(yc >> 1) * uvStride) : nullptr;
    const uint8_t* vRow = hasUv ? (vPlane + (size_t)(yc >> 1) * uvStride) : nullptr;
    const int base = gy * fastsam::kMaskW;
    for (int gx = 0; gx < fastsam::kMaskW; ++gx) {
      const int y00 = (int)yRowA[sxA[gx]];
      const int y01 = (int)yRowA[sxB[gx]];
      const int y10 = (int)yRowB[sxA[gx]];
      const int y11 = (int)yRowB[sxB[gx]];
      gridY[base + gx] = (uint8_t)((y00 + y01 + y10 + y11 + 2) >> 2);
      const int lo = std::min(std::min(y00, y01), std::min(y10, y11));
      const int hi = std::max(std::max(y00, y01), std::max(y10, y11));
      gridGrad[base + gx] = (uint8_t)(hi - lo);
      if (hasUv) {
        const int uvo = uvxC[gx];
        gridU[base + gx] = uRow[uvo];
        gridV[base + gx] = vRow[uvo];
      }
    }
  }

  for (int gy = 0; gy < fastsam::kMaskH; ++gy) {
    const int ym = gy > 0 ? gy - 1 : 0;
    const int yp = gy + 1 < fastsam::kMaskH ? gy + 1 : fastsam::kMaskH - 1;
    const int row = gy * fastsam::kMaskW;
    const int rowM = ym * fastsam::kMaskW;
    const int rowP = yp * fastsam::kMaskW;
    for (int gx = 0; gx < fastsam::kMaskW; ++gx) {
      const int xm = gx > 0 ? gx - 1 : 0;
      const int xp = gx + 1 < fastsam::kMaskW ? gx + 1 : fastsam::kMaskW - 1;
      const int dx = std::abs((int)gridY[row + xp] - (int)gridY[row + xm]);
      const int dy = std::abs((int)gridY[rowP + gx] - (int)gridY[rowM + gx]);
      const int nbr = (dx + dy) >> 1;
      const int g = std::max((int)gridGrad[row + gx], nbr);
      gridGrad[row + gx] = (uint8_t)(g > 255 ? 255 : g);
    }
  }
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeFastSamInit(
    JNIEnv* env, jclass, jstring libDirJ, jstring modelPathJ) {
  if (!libDirJ || !modelPathJ) return -1;
  const char* libDirC = env->GetStringUTFChars(libDirJ, nullptr);
  const char* modelPathC = env->GetStringUTFChars(modelPathJ, nullptr);
  std::string libDir(libDirC ? libDirC : "");
  std::string modelPath(modelPathC ? modelPathC : "");
  env->ReleaseStringUTFChars(libDirJ, libDirC);
  env->ReleaseStringUTFChars(modelPathJ, modelPathC);

  std::lock_guard<std::mutex> lk(g_fs_mtx);
  if (g_fs && g_fs->ready) {
    g_fs_ready.store(true, std::memory_order_release);
    return 0;
  }

  const auto t0 = std::chrono::steady_clock::now();
  auto* e = new FastSamEngine();
  e->model = TfLiteModelCreateFromFile(modelPath.c_str());
  if (!e->model) {
    FSLOGW("FastSAM model load failed: %s", modelPath.c_str());
    delete e;
    return -1;
  }

  const auto slash = modelPath.find_last_of('/');
  const std::string cacheDir = (slash != std::string::npos ? modelPath.substr(0, slash) : ".") + "/qnn-cache";
  mkdir(cacheDir.c_str(), 0755);
  const std::string baseName = (slash != std::string::npos ? modelPath.substr(slash + 1) : modelPath);

  bool ok = false;
  // Tier 1: QNN Hexagon HTP W8A16 Quantized + HMX + O3 + 8MB VTCM + 4 HVX threads (Low priority so
  // VIO always keeps NPU priority). Token matches existing cached QNN context binary on Fold5.
  {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kHtpBackend;
    std::string backend = libDir + "/libQnnHtp.so";
    std::string token = "fastsam_" + baseName + "_w8a16_v2_o3";
    qopt.library_path = backend.c_str();
    qopt.skel_library_dir = libDir.c_str();
    qopt.cache_dir = cacheDir.c_str();
    qopt.model_token = token.c_str();
    qopt.htp_options.performance_mode = kHtpBurst;
    qopt.htp_options.precision = kHtpQuantized;
    qopt.htp_options.pd_session = kHtpUnsignedPd;
    qopt.htp_options.useConvHmx = true;
    qopt.htp_options.useFoldRelu = true;
    qopt.htp_options.vtcm_size = 8;
    qopt.htp_options.num_hvx_threads = 4;
    qopt.htp_options.optimization_strategy = kHtpOptimizeForInferenceO3;
    qopt.graph_priority = kQnnPriorityLow;
    qopt.log_level = kLogLevelWarn;
    ok = tryInitDelegate(e, "QNN-HTP-W8A16", qopt, t0);
  }
  // Tier 2: QNN Hexagon HTP W8A16 Signed PD fallback.
  if (!ok) {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kHtpBackend;
    std::string backend = libDir + "/libQnnHtp.so";
    std::string token = "fastsam_" + baseName + "_w8a16_v2_signed";
    qopt.library_path = backend.c_str();
    qopt.skel_library_dir = libDir.c_str();
    qopt.cache_dir = cacheDir.c_str();
    qopt.model_token = token.c_str();
    qopt.htp_options.performance_mode = kHtpBurst;
    qopt.htp_options.precision = kHtpQuantized;
    qopt.htp_options.pd_session = kHtpSignedPd;
    qopt.htp_options.useConvHmx = true;
    qopt.htp_options.useFoldRelu = true;
    qopt.htp_options.vtcm_size = 8;
    qopt.htp_options.num_hvx_threads = 4;
    qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
    qopt.graph_priority = kQnnPriorityLow;
    qopt.log_level = kLogLevelWarn;
    ok = tryInitDelegate(e, "QNN-HTP-W8A16-S", qopt, t0);
  }
  // Tier 3: QNN Hexagon HTP FP16 fallback.
  if (!ok) {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kHtpBackend;
    std::string backend = libDir + "/libQnnHtp.so";
    std::string token = "fastsam_" + baseName + "_fp16_v2_o3";
    qopt.library_path = backend.c_str();
    qopt.skel_library_dir = libDir.c_str();
    qopt.cache_dir = cacheDir.c_str();
    qopt.model_token = token.c_str();
    qopt.htp_options.performance_mode = kHtpBurst;
    qopt.htp_options.precision = kHtpFp16;
    qopt.htp_options.pd_session = kHtpUnsignedPd;
    qopt.htp_options.useConvHmx = true;
    qopt.htp_options.useFoldRelu = true;
    qopt.htp_options.vtcm_size = 8;
    qopt.htp_options.num_hvx_threads = 4;
    qopt.htp_options.optimization_strategy = kHtpOptimizeForInferenceO3;
    qopt.graph_priority = kQnnPriorityLow;
    qopt.log_level = kLogLevelWarn;
    ok = tryInitDelegate(e, "QNN-HTP-FP16", qopt, t0);
  }
  // Tier 4: CPU XNNPACK 4-thread fallback.
  if (!ok) {
    auto* opts = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetNumThreads(opts, 4);
    e->interp = TfLiteInterpreterCreate(e->model, opts);
    TfLiteInterpreterOptionsDelete(opts);
    if (!e->interp || TfLiteInterpreterAllocateTensors(e->interp) != kTfLiteOk || !mapAndVerify(e)) {
      FSLOGW("FastSAM CPU fallback failed");
      if (e->interp) TfLiteInterpreterDelete(e->interp);
      TfLiteModelDelete(e->model);
      delete e;
      return -2;
    }
    e->backend = "CPU";
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    FSLOG("FastSAM-S CPU fallback ready in %.0f ms", ms);
  }

  e->ready = true;
  g_fs = e;
  g_fs_ready.store(true, std::memory_order_release);
  return 0;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeFastSamReady(JNIEnv*, jclass) {
  return g_fs_ready.load(std::memory_order_acquire) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeFastSamBackend(JNIEnv* env, jclass) {
  std::lock_guard<std::mutex> lk(g_fs_mtx);
  return env->NewStringUTF((g_fs && g_fs->ready) ? g_fs->backend.c_str() : "OFF");
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeFastSamClose(JNIEnv*, jclass) {
  g_fs_ready.store(false, std::memory_order_release);
  std::lock_guard<std::mutex> lk(g_fs_mtx);
  if (!g_fs) return;
  auto* e = g_fs;
  g_fs = nullptr;
  if (e->interp) TfLiteInterpreterDelete(e->interp);
  if (e->qnn) TfLiteQnnDelegateDelete(e->qnn);
  if (e->model) TfLiteModelDelete(e->model);
  delete e;
}

// One-shot FastSAM-S W8A16 segmentation at an explicit user tap `(tapU, tapV)` in normalized
// Wide sensor coordinates `[0..1] x [0..1]`.
// Outputs the crisp native-resolution 160x120 binary foreground mask (0 or 255) into
// `outMask160x120J`, strictly covering the tapped object with cast-shadow fringe trimmed.
// Returns float[12]: [found, x0, y0, x1, y1, cx, cy, areaFrac, score, inferMs, postMs, lockSource]
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeFastSamSegmentTapYuv(
    JNIEnv* env, jclass,
    jbyteArray yJ, jbyteArray uJ, jbyteArray vJ,
    jint yStride, jint uvStride, jint uvPixStride, jint srcW, jint srcH,
    jfloat tapU, jfloat tapV,
    jboolean strictTapOnly,
    jbyteArray outMask160x120J) {
  if (!yJ || !outMask160x120J || srcW < 32 || srcH < 32) return nullptr;
  if (env->GetArrayLength(outMask160x120J) < fastsam::kHiResMaskBytes) return nullptr;

  std::lock_guard<std::mutex> lk(g_fs_mtx);
  if (!g_fs || !g_fs->ready) return nullptr;
  FastSamEngine* e = g_fs;

  const auto tPrep0 = std::chrono::steady_clock::now();
  const jsize yLen = env->GetArrayLength(yJ);
  if (yLen < (jsize)((srcH - 1) * yStride + srcW)) return nullptr;

  if (e->y_buf.size() < (size_t)yLen) e->y_buf.resize((size_t)yLen);
  env->GetByteArrayRegion(yJ, 0, yLen, reinterpret_cast<jbyte*>(e->y_buf.data()));
  const uint8_t* uPtr = nullptr;
  const uint8_t* vPtr = nullptr;
  if (uJ && vJ && uvStride > 0 && uvPixStride > 0) {
    const jsize uLen = env->GetArrayLength(uJ);
    const jsize vLen = env->GetArrayLength(vJ);
    const int needUv = ((srcH / 2) - 1) * uvStride + ((srcW / 2) - 1) * uvPixStride + 1;
    if (uLen >= needUv && vLen >= needUv) {
      if (e->u_buf.size() < (size_t)uLen) e->u_buf.resize((size_t)uLen);
      if (e->v_buf.size() < (size_t)vLen) e->v_buf.resize((size_t)vLen);
      env->GetByteArrayRegion(uJ, 0, uLen, reinterpret_cast<jbyte*>(e->u_buf.data()));
      env->GetByteArrayRegion(vJ, 0, vLen, reinterpret_cast<jbyte*>(e->v_buf.data()));
      uPtr = e->u_buf.data();
      vPtr = e->v_buf.data();
    }
  }

  float scale = 1.f;
  int padX = 0, padY = 0, newW = FS_IN_W, newH = FS_IN_H;
  if (e->in_is_i16) {
    auto* directIn = static_cast<int16_t*>(TfLiteTensorData(e->in_img));
    int16_t* dstRgb = directIn;
    if (!dstRgb) {
      if (e->in_buf_i16.size() != (size_t)FS_IN_W * FS_IN_H * 3) e->in_buf_i16.resize((size_t)FS_IN_W * FS_IN_H * 3);
      dstRgb = e->in_buf_i16.data();
    }
    fillLetterboxRgbFromYuvT<int16_t>(
        e->y_buf.data(), uPtr, vPtr, yStride, uvStride, uvPixStride, srcW, srcH,
        dstRgb, e->rgb_lut_i16, e->pad_i16, scale, padX, padY, newW, newH);
    if (!directIn) {
      if (TfLiteTensorCopyFromBuffer(e->in_img, dstRgb, (size_t)FS_IN_W * FS_IN_H * 3 * sizeof(int16_t)) != kTfLiteOk) {
        return nullptr;
      }
    }
  } else {
    static const float* f32Lut = []() {
      static float t[256];
      for (int i = 0; i < 256; ++i) t[i] = (float)i * (1.0f / 255.0f);
      return t;
    }();
    auto* directIn = static_cast<float*>(TfLiteTensorData(e->in_img));
    float* dstRgb = directIn;
    if (!dstRgb) {
      if (e->in_buf_f32.size() != (size_t)FS_IN_W * FS_IN_H * 3) e->in_buf_f32.resize((size_t)FS_IN_W * FS_IN_H * 3);
      dstRgb = e->in_buf_f32.data();
    }
    fillLetterboxRgbFromYuvT<float>(
        e->y_buf.data(), uPtr, vPtr, yStride, uvStride, uvPixStride, srcW, srcH,
        dstRgb, f32Lut, 114.0f / 255.0f, scale, padX, padY, newW, newH);
    if (!directIn) {
      if (TfLiteTensorCopyFromBuffer(e->in_img, dstRgb, (size_t)FS_IN_W * FS_IN_H * 3 * sizeof(float)) != kTfLiteOk) {
        return nullptr;
      }
    }
  }

  fillYuvGrid80x60(
      e->y_buf.data(), uPtr, vPtr, yStride, uvStride, uvPixStride, srcW, srcH,
      e->grid_y, uPtr ? e->grid_u : nullptr, vPtr ? e->grid_v : nullptr, e->grid_grad);
  const auto tPrep1 = std::chrono::steady_clock::now();
  const double prepMs = std::chrono::duration<double, std::milli>(tPrep1 - tPrep0).count();

  const auto tInf0 = std::chrono::steady_clock::now();
  if (TfLiteInterpreterInvoke(e->interp) != kTfLiteOk) {
    FSLOGW("FastSAM invoke failed");
    return nullptr;
  }
  const auto tInf1 = std::chrono::steady_clock::now();
  const double inferMs = std::chrono::duration<double, std::milli>(tInf1 - tInf0).count();

  const float* scores = nullptr;
  if (e->scores_is_i16) {
    const auto* raw = static_cast<const int16_t*>(TfLiteTensorData(e->out_scores));
    if (!raw) {
      e->scores_i16_buf.resize(FS_NUM_ANCHORS);
      if (TfLiteTensorCopyToBuffer(e->out_scores, e->scores_i16_buf.data(), FS_NUM_ANCHORS * sizeof(int16_t)) != kTfLiteOk) return nullptr;
      raw = e->scores_i16_buf.data();
    }
    e->scores_buf.resize(FS_NUM_ANCHORS);
    const float sc = e->scores_qp.scale;
    const int zp = e->scores_qp.zero_point;
    for (int i = 0; i < FS_NUM_ANCHORS; ++i) {
      e->scores_buf[i] = ((int)raw[i] - zp) * sc;
    }
    scores = e->scores_buf.data();
  } else {
    scores = static_cast<const float*>(TfLiteTensorData(e->out_scores));
    if (!scores) {
      e->scores_buf.resize(FS_NUM_ANCHORS);
      if (TfLiteTensorCopyToBuffer(e->out_scores, e->scores_buf.data(), FS_NUM_ANCHORS * sizeof(float)) != kTfLiteOk) return nullptr;
      scores = e->scores_buf.data();
    }
  }

  std::vector<int> detIdx;
  detIdx.reserve(256);
  for (int i = 0; i < FS_NUM_ANCHORS; ++i) {
    if (scores[i] >= FS_CONF_THRESH) detIdx.push_back(i);
  }
  std::sort(detIdx.begin(), detIdx.end(), [&](int a, int b) { return scores[a] > scores[b]; });
  if (detIdx.size() > 256) detIdx.resize(256);

  const float* boxesF32 = nullptr;
  const int16_t* boxesI16 = nullptr;
  if (e->boxes_is_i16) {
    boxesI16 = static_cast<const int16_t*>(TfLiteTensorData(e->out_boxes));
    if (!boxesI16) {
      e->boxes_i16_buf.resize((size_t)FS_NUM_ANCHORS * 4);
      if (TfLiteTensorCopyToBuffer(e->out_boxes, e->boxes_i16_buf.data(), e->boxes_i16_buf.size() * sizeof(int16_t)) != kTfLiteOk) return nullptr;
      boxesI16 = e->boxes_i16_buf.data();
    }
  } else {
    boxesF32 = static_cast<const float*>(TfLiteTensorData(e->out_boxes));
    if (!boxesF32) {
      e->boxes_buf.resize((size_t)FS_NUM_ANCHORS * 4);
      if (TfLiteTensorCopyToBuffer(e->out_boxes, e->boxes_buf.data(), e->boxes_buf.size() * sizeof(float)) != kTfLiteOk) return nullptr;
      boxesF32 = e->boxes_buf.data();
    }
  }
  auto readBox = [&](int idx, float out4[4]) {
    if (e->boxes_is_i16) {
      const int16_t* q = boxesI16 + (size_t)idx * 4;
      const float sc = e->boxes_qp.scale;
      const int zp = e->boxes_qp.zero_point;
      out4[0] = ((int)q[0] - zp) * sc;
      out4[1] = ((int)q[1] - zp) * sc;
      out4[2] = ((int)q[2] - zp) * sc;
      out4[3] = ((int)q[3] - zp) * sc;
    } else {
      const float* p = boxesF32 + (size_t)idx * 4;
      out4[0] = p[0]; out4[1] = p[1]; out4[2] = p[2]; out4[3] = p[3];
    }
  };

  std::vector<int> kept;
  std::vector<float> keptBoxes;
  kept.reserve(FS_MAX_CANDS);
  keptBoxes.reserve(FS_MAX_CANDS * 4);
  for (int idx : detIdx) {
    if ((int)kept.size() >= FS_MAX_CANDS) break;
    float bi[4];
    readBox(idx, bi);
    if (bi[2] <= bi[0] + 4.f || bi[3] <= bi[1] + 4.f) continue;
    bool suppressed = false;
    for (size_t k = 0; k < kept.size(); ++k) {
      if (boxIou(bi, keptBoxes.data() + k * 4) > FS_NMS_IOU) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push_back(idx);
      keptBoxes.insert(keptBoxes.end(), bi, bi + 4);
    }
  }

  const bool useInt16Dot = e->coeffs_is_i16 && e->protos_is_i16 &&
                           e->coeffs_qp.zero_point == 0 && e->protos_qp.zero_point == 0 &&
                           e->coeffs_qp.scale > 0.0f && e->protos_qp.scale > 0.0f;

  const int16_t* coeffsI16 = nullptr;
  const int16_t* protosI16 = nullptr;
  const float* coeffsF32 = nullptr;
  const float* protosF32 = nullptr;
  if (useInt16Dot) {
    coeffsI16 = static_cast<const int16_t*>(TfLiteTensorData(e->out_coeffs));
    if (!coeffsI16) {
      e->coeffs_i16_buf.resize((size_t)FS_NUM_ANCHORS * FS_PROTO_C);
      if (TfLiteTensorCopyToBuffer(e->out_coeffs, e->coeffs_i16_buf.data(), e->coeffs_i16_buf.size() * sizeof(int16_t)) != kTfLiteOk) return nullptr;
      coeffsI16 = e->coeffs_i16_buf.data();
    }
    protosI16 = static_cast<const int16_t*>(TfLiteTensorData(e->out_protos));
    if (!protosI16) {
      e->protos_i16_buf.resize((size_t)FS_PROTO_H * FS_PROTO_W * FS_PROTO_C);
      if (TfLiteTensorCopyToBuffer(e->out_protos, e->protos_i16_buf.data(), e->protos_i16_buf.size() * sizeof(int16_t)) != kTfLiteOk) return nullptr;
      protosI16 = e->protos_i16_buf.data();
    }
  } else {
    if (e->coeffs_is_i16) {
      const auto* raw = static_cast<const int16_t*>(TfLiteTensorData(e->out_coeffs));
      if (!raw) {
        e->coeffs_i16_buf.resize((size_t)FS_NUM_ANCHORS * FS_PROTO_C);
        if (TfLiteTensorCopyToBuffer(e->out_coeffs, e->coeffs_i16_buf.data(), e->coeffs_i16_buf.size() * sizeof(int16_t)) != kTfLiteOk) return nullptr;
        raw = e->coeffs_i16_buf.data();
      }
      e->coeffs_buf.resize((size_t)FS_NUM_ANCHORS * FS_PROTO_C);
      const float sc = e->coeffs_qp.scale;
      const int zp = e->coeffs_qp.zero_point;
      for (size_t i = 0; i < e->coeffs_buf.size(); ++i) e->coeffs_buf[i] = ((int)raw[i] - zp) * sc;
      coeffsF32 = e->coeffs_buf.data();
    } else {
      coeffsF32 = static_cast<const float*>(TfLiteTensorData(e->out_coeffs));
      if (!coeffsF32) {
        e->coeffs_buf.resize((size_t)FS_NUM_ANCHORS * FS_PROTO_C);
        if (TfLiteTensorCopyToBuffer(e->out_coeffs, e->coeffs_buf.data(), e->coeffs_buf.size() * sizeof(float)) != kTfLiteOk) return nullptr;
        coeffsF32 = e->coeffs_buf.data();
      }
    }
    if (e->protos_is_i16) {
      const auto* raw = static_cast<const int16_t*>(TfLiteTensorData(e->out_protos));
      if (!raw) {
        e->protos_i16_buf.resize((size_t)FS_PROTO_H * FS_PROTO_W * FS_PROTO_C);
        if (TfLiteTensorCopyToBuffer(e->out_protos, e->protos_i16_buf.data(), e->protos_i16_buf.size() * sizeof(int16_t)) != kTfLiteOk) return nullptr;
        raw = e->protos_i16_buf.data();
      }
      e->protos_buf.resize((size_t)FS_PROTO_H * FS_PROTO_W * FS_PROTO_C);
      const float sc = e->protos_qp.scale;
      const int zp = e->protos_qp.zero_point;
      for (size_t i = 0; i < e->protos_buf.size(); ++i) e->protos_buf[i] = ((int)raw[i] - zp) * sc;
      protosF32 = e->protos_buf.data();
    } else {
      protosF32 = static_cast<const float*>(TfLiteTensorData(e->out_protos));
      if (!protosF32) {
        e->protos_buf.resize((size_t)FS_PROTO_H * FS_PROTO_W * FS_PROTO_C);
        if (TfLiteTensorCopyToBuffer(e->out_protos, e->protos_buf.data(), e->protos_buf.size() * sizeof(float)) != kTfLiteOk) return nullptr;
        protosF32 = e->protos_buf.data();
      }
    }
  }

  const float invNewW = 1.0f / (float)newW;
  const float invNewH = 1.0f / (float)newH;
  const float protoPerInX = (float)FS_PROTO_W / (float)FS_IN_W;  // 0.25
  const float protoPerInY = (float)FS_PROTO_H / (float)FS_IN_H;  // 0.25

  std::vector<fastsam::CandidateInstance> cands;
  cands.reserve(kept.size());
  for (size_t k = 0; k < kept.size(); ++k) {
    const int idx = kept[k];
    const float* b = keptBoxes.data() + k * 4;
    const float nx0 = std::clamp((b[0] - (float)padX) * invNewW, 0.f, 1.f);
    const float ny0 = std::clamp((b[1] - (float)padY) * invNewH, 0.f, 1.f);
    const float nx1 = std::clamp((b[2] - (float)padX) * invNewW, 0.f, 1.f);
    const float ny1 = std::clamp((b[3] - (float)padY) * invNewH, 0.f, 1.f);
    if (nx1 - nx0 < 0.02f || ny1 - ny0 < 0.02f) continue;

    fastsam::CandidateInstance ci;
    ci.score = scores[idx];
    ci.det_index = (int)k;
    const int gx0 = std::clamp((int)std::floor(nx0 * fastsam::kMaskW), 0, fastsam::kMaskW - 1);
    const int gy0 = std::clamp((int)std::floor(ny0 * fastsam::kMaskH), 0, fastsam::kMaskH - 1);
    const int gx1 = std::clamp((int)std::ceil(nx1 * fastsam::kMaskW) - 1, gx0, fastsam::kMaskW - 1);
    const int gy1 = std::clamp((int)std::ceil(ny1 * fastsam::kMaskH) - 1, gy0, fastsam::kMaskH - 1);

    int pixCnt = 0;
    float sumX = 0.f, sumY = 0.f;
    int minGx = fastsam::kMaskW, maxGx = -1, minGy = fastsam::kMaskH, maxGy = -1;
    if (useInt16Dot) {
      const int16_t* cf = coeffsI16 + (size_t)idx * FS_PROTO_C;
      for (int gy = gy0; gy <= gy1; ++gy) {
        const float inY = (float)padY + ((float)gy + 0.5f) * ((float)newH / (float)fastsam::kMaskH);
        const int py = std::clamp((int)(inY * protoPerInY), 0, FS_PROTO_H - 1);
        const int16_t* protoRow = protosI16 + (size_t)py * FS_PROTO_W * FS_PROTO_C;
        uint8_t* mRow = ci.mask + gy * fastsam::kMaskW;
        for (int gx = gx0; gx <= gx1; ++gx) {
          const float inX = (float)padX + ((float)gx + 0.5f) * ((float)newW / (float)fastsam::kMaskW);
          const int px = std::clamp((int)(inX * protoPerInX), 0, FS_PROTO_W - 1);
          if (dot32_i16(cf, protoRow + (size_t)px * FS_PROTO_C) > 0) {
            mRow[gx] = 255u;
            ++pixCnt;
            sumX += ((float)gx + 0.5f) / (float)fastsam::kMaskW;
            sumY += ((float)gy + 0.5f) / (float)fastsam::kMaskH;
            if (gx < minGx) minGx = gx;
            if (gx > maxGx) maxGx = gx;
            if (gy < minGy) minGy = gy;
            if (gy > maxGy) maxGy = gy;
          }
        }
      }
    } else {
      const float* cf = coeffsF32 + (size_t)idx * FS_PROTO_C;
      for (int gy = gy0; gy <= gy1; ++gy) {
        const float inY = (float)padY + ((float)gy + 0.5f) * ((float)newH / (float)fastsam::kMaskH);
        const int py = std::clamp((int)(inY * protoPerInY), 0, FS_PROTO_H - 1);
        const float* protoRow = protosF32 + (size_t)py * FS_PROTO_W * FS_PROTO_C;
        uint8_t* mRow = ci.mask + gy * fastsam::kMaskW;
        for (int gx = gx0; gx <= gx1; ++gx) {
          const float inX = (float)padX + ((float)gx + 0.5f) * ((float)newW / (float)fastsam::kMaskW);
          const int px = std::clamp((int)(inX * protoPerInX), 0, FS_PROTO_W - 1);
          if (dot32_f32(cf, protoRow + (size_t)px * FS_PROTO_C) > 0.0f) {
            mRow[gx] = 255u;
            ++pixCnt;
            sumX += ((float)gx + 0.5f) / (float)fastsam::kMaskW;
            sumY += ((float)gy + 0.5f) / (float)fastsam::kMaskH;
            if (gx < minGx) minGx = gx;
            if (gx > maxGx) maxGx = gx;
            if (gy < minGy) minGy = gy;
            if (gy > maxGy) maxGy = gy;
          }
        }
      }
    }
    if (pixCnt <= 0) continue;
    ci.pixel_count = pixCnt;
    ci.area_frac = (float)pixCnt / (float)fastsam::kMaskBytes;
    ci.cx = sumX / (float)pixCnt;
    ci.cy = sumY / (float)pixCnt;
    ci.x0 = (float)minGx / (float)fastsam::kMaskW;
    ci.y0 = (float)minGy / (float)fastsam::kMaskH;
    ci.x1 = (float)(maxGx + 1) / (float)fastsam::kMaskW;
    ci.y1 = (float)(maxGy + 1) / (float)fastsam::kMaskH;
    cands.push_back(std::move(ci));
  }

  fastsam::SelectionParams sp;
  sp.min_area_frac = 0.007f;
  sp.max_area_frac = 0.72f;
  sp.tap_u = tapU;
  sp.tap_v = tapV;
  sp.strict_tap_only = (strictTapOnly == JNI_TRUE);

  const fastsam::YuvGrid80x60 yuvGrid{
      e->grid_y,
      uPtr ? e->grid_u : nullptr,
      vPtr ? e->grid_v : nullptr,
      e->grid_grad};
  fastsam::scorePureShadowCandidates(cands, yuvGrid);

  const fastsam::SelectionResult sel = fastsam::selectTargetInstance(cands, sp);

  float res[12] = {0.f};
  res[9] = (float)inferMs;
  res[11] = (float)sel.lock_source;
  int trimCnt = 0;
  std::memset(e->hires_mask, 0, fastsam::kHiResMaskBytes);

  if (sel.best_idx >= 0 && sel.best_idx < (int)cands.size()) {
    fastsam::CandidateInstance win = cands[sel.best_idx];
    // Combine any flush adjacent co-object parts (e.g. lit + shaded + top faces of a box) on 80x60
    // before shadow-fringe check so shadow stats reflect the complete object.
    if (sel.merged_indices.size() > 1) {
      int mergedCnt = 0;
      float sumX80 = 0.f, sumY80 = 0.f;
      int minGx = fastsam::kMaskW, maxGx = -1, minGy = fastsam::kMaskH, maxGy = -1;
      for (int mi : sel.merged_indices) {
        if (mi < 0 || mi >= (int)cands.size() || mi == sel.best_idx) continue;
        const auto& part = cands[mi];
        for (int k = 0; k < fastsam::kMaskBytes; ++k) {
          if (part.mask[k] != 0u) win.mask[k] = 255u;
        }
      }
      for (int y = 0; y < fastsam::kMaskH; ++y) {
        for (int x = 0; x < fastsam::kMaskW; ++x) {
          if (win.mask[y * fastsam::kMaskW + x] != 0u) {
            ++mergedCnt;
            sumX80 += ((float)x + 0.5f) / (float)fastsam::kMaskW;
            sumY80 += ((float)y + 0.5f) / (float)fastsam::kMaskH;
            if (x < minGx) minGx = x;
            if (x > maxGx) maxGx = x;
            if (y < minGy) minGy = y;
            if (y > maxGy) maxGy = y;
          }
        }
      }
      if (mergedCnt > 0) {
        win.pixel_count = mergedCnt;
        win.area_frac = (float)mergedCnt / (float)fastsam::kMaskBytes;
        win.cx = sumX80 / (float)mergedCnt;
        win.cy = sumY80 / (float)mergedCnt;
        win.x0 = (float)minGx / (float)fastsam::kMaskW;
        win.y0 = (float)minGy / (float)fastsam::kMaskH;
        win.x1 = (float)(maxGx + 1) / (float)fastsam::kMaskW;
        win.y1 = (float)(maxGy + 1) / (float)fastsam::kMaskH;
      }
    }

    uint8_t trimmed80x60[fastsam::kMaskBytes] = {};
    trimCnt = fastsam::trimCastShadowFringe(win, yuvGrid, trimmed80x60);

    // Decode winning instance (+ any merged co-object parts) at crisp native 160x120 prototype
    // resolution, excluding ONLY cells actively shaved by `trimCastShadowFringe`.
    std::vector<int> decodeIds = sel.merged_indices;
    if (decodeIds.empty()) decodeIds.push_back(sel.best_idx);
    for (int ciIdx : decodeIds) {
      if (ciIdx < 0 || ciIdx >= (int)cands.size()) continue;
      const int kWin = cands[ciIdx].det_index;
      const int idxWin = (kWin >= 0 && kWin < (int)kept.size()) ? kept[kWin] : -1;
      if (idxWin < 0) continue;
      const float* b = keptBoxes.data() + (size_t)kWin * 4;
      const float nx0 = std::clamp((b[0] - (float)padX) * invNewW, 0.f, 1.f);
      const float ny0 = std::clamp((b[1] - (float)padY) * invNewH, 0.f, 1.f);
      const float nx1 = std::clamp((b[2] - (float)padX) * invNewW, 0.f, 1.f);
      const float ny1 = std::clamp((b[3] - (float)padY) * invNewH, 0.f, 1.f);
      const int hx0 = std::clamp((int)std::floor(nx0 * fastsam::kHiResMaskW), 0, fastsam::kHiResMaskW - 1);
      const int hy0 = std::clamp((int)std::floor(ny0 * fastsam::kHiResMaskH), 0, fastsam::kHiResMaskH - 1);
      const int hx1 = std::clamp((int)std::ceil(nx1 * fastsam::kHiResMaskW) - 1, hx0, fastsam::kHiResMaskW - 1);
      const int hy1 = std::clamp((int)std::ceil(ny1 * fastsam::kHiResMaskH) - 1, hy0, fastsam::kHiResMaskH - 1);

      for (int hy = hy0; hy <= hy1; ++hy) {
        const int cy80 = hy >> 1;
        const float inY = (float)padY + ((float)hy + 0.5f) * ((float)newH / (float)fastsam::kHiResMaskH);
        const int py = std::clamp((int)(inY * protoPerInY), 0, FS_PROTO_H - 1);
        uint8_t* dstRow = e->hires_mask + hy * fastsam::kHiResMaskW;
        for (int hx = hx0; hx <= hx1; ++hx) {
          if (dstRow[hx] != 0u) continue;
          const int cx80 = hx >> 1;
          if (trimmed80x60[cy80 * fastsam::kMaskW + cx80] != 0u) continue;
          const float inX = (float)padX + ((float)hx + 0.5f) * ((float)newW / (float)fastsam::kHiResMaskW);
          const int px = std::clamp((int)(inX * protoPerInX), 0, FS_PROTO_W - 1);
          const bool fg = useInt16Dot
              ? (dot32_i16(coeffsI16 + (size_t)idxWin * FS_PROTO_C,
                           protosI16 + ((size_t)py * FS_PROTO_W + (size_t)px) * FS_PROTO_C) > 0)
              : (dot32_f32(coeffsF32 + (size_t)idxWin * FS_PROTO_C,
                           protosF32 + ((size_t)py * FS_PROTO_W + (size_t)px) * FS_PROTO_C) > 0.0f);
          if (fg) dstRow[hx] = 255u;
        }
      }
    }
    // Seal any 1-px cracks along shared corner seams when multiple faces were merged.
    if (decodeIds.size() > 1) {
      uint8_t sealed[fastsam::kHiResMaskBytes];
      std::memcpy(sealed, e->hires_mask, fastsam::kHiResMaskBytes);
      for (int hy = 1; hy < fastsam::kHiResMaskH - 1; ++hy) {
        const int row = hy * fastsam::kHiResMaskW;
        for (int hx = 1; hx < fastsam::kHiResMaskW - 1; ++hx) {
          if (e->hires_mask[row + hx] != 0u) continue;
          const bool hBridge = e->hires_mask[row + hx - 1] != 0u && e->hires_mask[row + hx + 1] != 0u;
          const bool vBridge = e->hires_mask[row - fastsam::kHiResMaskW + hx] != 0u &&
                               e->hires_mask[row + fastsam::kHiResMaskW + hx] != 0u;
          if (hBridge || vBridge) sealed[row + hx] = 255u;
        }
      }
      std::memcpy(e->hires_mask, sealed, fastsam::kHiResMaskBytes);
    }

    int hiCnt = 0;
    float sumX = 0.f, sumY = 0.f;
    int minHx = fastsam::kHiResMaskW, maxHx = -1, minHy = fastsam::kHiResMaskH, maxHy = -1;
    for (int hy = 0; hy < fastsam::kHiResMaskH; ++hy) {
      const uint8_t* row = e->hires_mask + hy * fastsam::kHiResMaskW;
      for (int hx = 0; hx < fastsam::kHiResMaskW; ++hx) {
        if (row[hx] != 0u) {
          ++hiCnt;
          sumX += ((float)hx + 0.5f) / (float)fastsam::kHiResMaskW;
          sumY += ((float)hy + 0.5f) / (float)fastsam::kHiResMaskH;
          if (hx < minHx) minHx = hx;
          if (hx > maxHx) maxHx = hx;
          if (hy < minHy) minHy = hy;
          if (hy > maxHy) maxHy = hy;
        }
      }
    }
    // Safety fallback if 160x120 gating somehow produced <16 pixels: upsample trimmed 80x60 directly.
    if (hiCnt < 16) {
      hiCnt = 0;
      sumX = 0.f; sumY = 0.f;
      minHx = fastsam::kHiResMaskW; maxHx = -1;
      minHy = fastsam::kHiResMaskH; maxHy = -1;
      for (int hy = 0; hy < fastsam::kHiResMaskH; ++hy) {
        const uint8_t* srcRow = win.mask + (hy >> 1) * fastsam::kMaskW;
        uint8_t* dstRow = e->hires_mask + hy * fastsam::kHiResMaskW;
        for (int hx = 0; hx < fastsam::kHiResMaskW; ++hx) {
          if (srcRow[hx >> 1] != 0u) {
            dstRow[hx] = 255u;
            ++hiCnt;
            sumX += ((float)hx + 0.5f) / (float)fastsam::kHiResMaskW;
            sumY += ((float)hy + 0.5f) / (float)fastsam::kHiResMaskH;
            if (hx < minHx) minHx = hx;
            if (hx > maxHx) maxHx = hx;
            if (hy < minHy) minHy = hy;
            if (hy > maxHy) maxHy = hy;
          }
        }
      }
    }
    if (hiCnt >= 16) {
      env->SetByteArrayRegion(outMask160x120J, 0, fastsam::kHiResMaskBytes,
                              reinterpret_cast<const jbyte*>(e->hires_mask));
      res[0] = 1.f;
      res[1] = (float)minHx / (float)fastsam::kHiResMaskW;
      res[2] = (float)minHy / (float)fastsam::kHiResMaskH;
      res[3] = (float)(maxHx + 1) / (float)fastsam::kHiResMaskW;
      res[4] = (float)(maxHy + 1) / (float)fastsam::kHiResMaskH;
      res[5] = sumX / (float)hiCnt;
      res[6] = sumY / (float)hiCnt;
      res[7] = (float)hiCnt / (float)fastsam::kHiResMaskBytes;
      res[8] = win.score;
    }
  }
  const auto tPost1 = std::chrono::steady_clock::now();
  const double postMs = std::chrono::duration<double, std::milli>(tPost1 - tInf1).count();
  res[10] = (float)postMs;

  std::string topSummary;
  const int logTop = std::min((int)cands.size(), 4);
  for (int i = 0; i < logTop; ++i) {
    char buf[48];
    const auto& ci = cands[i];
    std::snprintf(buf, sizeof(buf), "%s%.1f%%@%.2f", i ? "," : "", ci.area_frac * 100.f, ci.score);
    topSummary += buf;
  }
  FSLOG("FastSAM-Tap [%s] tap=(%.3f,%.3f) prep=%.1fms infer=%.1fms post=%.1fms cands=%zu[%s] found=%d src=%d prom=%d merged=%zu area=%.1f%% trim=%d sc=%.2f",
        e->backend.c_str(), tapU, tapV, prepMs, inferMs, postMs, cands.size(), topSummary.c_str(),
        (int)res[0], sel.lock_source, sel.promoted_superset ? 1 : 0, sel.merged_indices.size(),
        res[7] * 100.f, trimCnt, res[8]);

  jfloatArray out = env->NewFloatArray(12);
  if (!out) return nullptr;
  env->SetFloatArrayRegion(out, 0, 12, res);
  return out;
}
