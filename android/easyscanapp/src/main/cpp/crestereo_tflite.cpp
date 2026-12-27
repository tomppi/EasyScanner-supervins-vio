#include <jni.h>
#include <android/log.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>
#include <sys/stat.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "tensorflow/lite/core/c/c_api.h"
#include "QnnTFLiteDelegate.h"

#define CLOG(...) __android_log_print(ANDROID_LOG_INFO, "CRESTEREO", __VA_ARGS__)
#define CLOGW(...) __android_log_print(ANDROID_LOG_WARN, "CRESTEREO", __VA_ARGS__)

namespace {

constexpr int W_FULL = 320;
constexpr int H_FULL = 240;
constexpr int W_HALF = 160;
constexpr int H_HALF = 120;
constexpr int N_FULL = W_FULL * H_FULL;
constexpr int N_HALF = W_HALF * H_HALF;

struct CreStereoEngine {
  std::vector<uint8_t> modelBytes;
  bool halfResMode = false;
  std::vector<int> halfResSkipNodes;
  bool iter4Int32Patched = false;
  TfLiteModel* model = nullptr;
  TfLiteInterpreter* interp = nullptr;
  TfLiteDelegate* qnn = nullptr;

  TfLiteTensor* leftFull = nullptr;
  TfLiteTensor* rightFull = nullptr;
  TfLiteTensor* leftHalf = nullptr;
  TfLiteTensor* rightHalf = nullptr;
  TfLiteTensor* outDisp = nullptr;

  bool isNchwFull = true;
  bool isNchwHalf = true;
  bool ready = false;
  bool usingQnn = false;
  std::string backendName = "OFF";
  std::string savedLibDir;
  std::string savedModelPath;
  int inferCount = 0;
  bool htpNanFallbackDone = false;

  // Precomputed rectification maps (320x240 float32 pixel coords into source Wide / UW frames).
  bool rectifyReady = false;
  bool leftIsUw = true;
  double fRectPx = 216.0;
  double baselineM = 0.01492;
  int wideW = 0, wideH = 0;
  int uwW = 0, uwH = 0;
  double savedWk[4] = {0, 0, 0, 0};
  double savedWd[5] = {0, 0, 0, 0, 0};
  double savedUk[4] = {0, 0, 0, 0};
  double savedUd[5] = {0, 0, 0, 0, 0};
  cv::Mat savedRl, savedRr;
  double uwFocalScale = 1.0;
  double rightShiftY = 0.0;
  bool uwCalibrated = false;
  bool scaleVerified = false;
  int scaleAttempts = 0;
  cv::Mat mapLeftX, mapLeftY;
  cv::Mat mapRightX, mapRightY;

  // Reusable staging buffers (zero per-frame heap churn, avoids pinning Java arrays via JNI).
  std::vector<uint8_t> tmpWideY, tmpWideU, tmpWideV;
  std::vector<uint8_t> tmpUwY, tmpUwU, tmpUwV;
  std::vector<uint8_t> rectLeftBgr = std::vector<uint8_t>(N_FULL * 3, 0);
  std::vector<uint8_t> rectRightBgr = std::vector<uint8_t>(N_FULL * 3, 0);
  // Dedicated zero-copy direct-ByteBuffer 320x240 rectification staging slot (filled on es-proc
  // in ~0.15 ms before img.close(), consumed on easyscan-crestereo by nativeInferStaged).
  std::vector<uint8_t> stagedLeftBgr = std::vector<uint8_t>(N_FULL * 3, 0);
  std::vector<uint8_t> stagedRightBgr = std::vector<uint8_t>(N_FULL * 3, 0);
  double stagedRectifyMs = 0.0;
  bool hasStagedPair = false;
  std::vector<float> inLeftFull = std::vector<float>(N_FULL * 3, 0.f);
  std::vector<float> inRightFull = std::vector<float>(N_FULL * 3, 0.f);
  std::vector<float> inLeftHalf = std::vector<float>(N_HALF * 3, 0.f);
  std::vector<float> inRightHalf = std::vector<float>(N_HALF * 3, 0.f);
  std::vector<float> halfFlowOut = std::vector<float>(N_HALF * 2, 0.f);
  std::vector<float> dispOut = std::vector<float>(N_FULL, 0.f);
  std::vector<float> depthOutTmp = std::vector<float>(N_FULL, 0.f);
  std::vector<uint8_t> outRgbTmp = std::vector<uint8_t>(N_FULL * 3, 0);

  // Phase 6C: CREStereo vertical epipolar residual (ch1 = dy) filter & Wide<->UW drift telemetry.
  bool hasDyStats = false;
  float lastDyMed = 0.0f;
  float lastDyRms = 0.0f;
  float lastDySlopeX = 0.0f;
  float lastDySlopeY = 0.0f;
  float lastDyRejPct = 0.0f;
  double dyEmaMed = 0.0;
  double dyEmaRms = 0.0;
  double dyEmaSlopeX = 0.0;
  double dyEmaSlopeY = 0.0;
  int dyEmaFrames = 0;
  int dyDriftWarnStreak = 0;
};

std::mutex g_cre_mtx;
CreStereoEngine* g_cre = nullptr;

std::string tensorName(const TfLiteTensor* t) {
  const char* n = t ? TfLiteTensorName(t) : nullptr;
  return n ? std::string(n) : std::string();
}

bool isNchwShape(const TfLiteTensor* t, int h, int w) {
  if (!t || TfLiteTensorNumDims(t) != 4) return true;
  return TfLiteTensorDim(t, 1) == 3 && TfLiteTensorDim(t, 2) == h && TfLiteTensorDim(t, 3) == w;
}

bool isNhwcShape(const TfLiteTensor* t, int h, int w) {
  if (!t || TfLiteTensorNumDims(t) != 4) return false;
  return TfLiteTensorDim(t, 1) == h && TfLiteTensorDim(t, 2) == w && TfLiteTensorDim(t, 3) == 3;
}

bool mapCreStereoTensors(CreStereoEngine* e) {
  e->leftFull = nullptr;
  e->rightFull = nullptr;
  e->leftHalf = nullptr;
  e->rightHalf = nullptr;
  e->outDisp = nullptr;

  int ni = TfLiteInterpreterGetInputTensorCount(e->interp);
  for (int i = 0; i < ni; i++) {
    auto* t = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(e->interp, i));
    std::string n = tensorName(t);
    size_t bytes = TfLiteTensorByteSize(t);
    CLOG("input[%d] name=%s bytes=%zu dims=%d (%d,%d,%d,%d)", i, n.c_str(), bytes,
         TfLiteTensorNumDims(t),
         TfLiteTensorNumDims(t) > 0 ? TfLiteTensorDim(t, 0) : -1,
         TfLiteTensorNumDims(t) > 1 ? TfLiteTensorDim(t, 1) : -1,
         TfLiteTensorNumDims(t) > 2 ? TfLiteTensorDim(t, 2) : -1,
         TfLiteTensorNumDims(t) > 3 ? TfLiteTensorDim(t, 3) : -1);
    if (n.find("left_image_dw2") != std::string::npos) e->leftHalf = t;
    else if (n.find("right_image_dw2") != std::string::npos) e->rightHalf = t;
    else if (n.find("left_image") != std::string::npos) e->leftFull = t;
    else if (n.find("right_image") != std::string::npos) e->rightFull = t;
  }
  const size_t fullBytes = (size_t)N_FULL * 3 * sizeof(float);
  const size_t halfBytes = (size_t)N_HALF * 3 * sizeof(float);

  if (e->halfResMode) {
    if ((!e->leftHalf || !e->rightHalf) && ni >= 2) {
      e->leftHalf = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(e->interp, 0));
      e->rightHalf = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(e->interp, 1));
    }
    if (TfLiteInterpreterGetOutputTensorCount(e->interp) > 0) {
      e->outDisp = const_cast<TfLiteTensor*>(TfLiteInterpreterGetOutputTensor(e->interp, 0));
    }
    const size_t halfFlowBytes = (size_t)N_HALF * 2 * sizeof(float);
    if (!e->leftHalf || !e->rightHalf || !e->outDisp ||
        TfLiteTensorByteSize(e->leftHalf) != halfBytes ||
        TfLiteTensorByteSize(e->rightHalf) != halfBytes ||
        TfLiteTensorByteSize(e->outDisp) != halfFlowBytes) {
      CLOGW("CREStereo half-res tensor mismatch: lh=%zu rh=%zu out=%zu",
            e->leftHalf ? TfLiteTensorByteSize(e->leftHalf) : 0,
            e->rightHalf ? TfLiteTensorByteSize(e->rightHalf) : 0,
            e->outDisp ? TfLiteTensorByteSize(e->outDisp) : 0);
      return false;
    }
    e->isNchwFull = true;
    e->isNchwHalf = isNchwShape(e->leftHalf, H_HALF, W_HALF) || !isNhwcShape(e->leftHalf, H_HALF, W_HALF);
    return true;
  }

  // Fallback positional mapping if names were stripped during export.
  if ((!e->leftFull || !e->rightFull || !e->leftHalf || !e->rightHalf) && ni >= 4) {
    e->leftFull = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(e->interp, 0));
    e->rightFull = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(e->interp, 1));
    e->leftHalf = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(e->interp, 2));
    e->rightHalf = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(e->interp, 3));
  }
  int no = TfLiteInterpreterGetOutputTensorCount(e->interp);
  for (int i = 0; i < no; i++) {
    auto* t = const_cast<TfLiteTensor*>(TfLiteInterpreterGetOutputTensor(e->interp, i));
    std::string n = tensorName(t);
    if (n.find("disparity") != std::string::npos || TfLiteTensorByteSize(t) == (size_t)N_FULL * sizeof(float)) {
      e->outDisp = t;
      break;
    }
  }
  if (!e->outDisp && no > 0) {
    e->outDisp = const_cast<TfLiteTensor*>(TfLiteInterpreterGetOutputTensor(e->interp, 0));
  }
  if (!e->leftFull || !e->rightFull || !e->leftHalf || !e->rightHalf || !e->outDisp) return false;

  const size_t outBytes = (size_t)N_FULL * sizeof(float);
  if (TfLiteTensorByteSize(e->leftFull) != fullBytes ||
      TfLiteTensorByteSize(e->rightFull) != fullBytes ||
      TfLiteTensorByteSize(e->leftHalf) != halfBytes ||
      TfLiteTensorByteSize(e->rightHalf) != halfBytes ||
      TfLiteTensorByteSize(e->outDisp) != outBytes) {
    CLOGW("CREStereo tensor size mismatch: lf=%zu rf=%zu lh=%zu rh=%zu out=%zu",
          TfLiteTensorByteSize(e->leftFull), TfLiteTensorByteSize(e->rightFull),
          TfLiteTensorByteSize(e->leftHalf), TfLiteTensorByteSize(e->rightHalf),
          TfLiteTensorByteSize(e->outDisp));
    return false;
  }
  e->isNchwFull = isNchwShape(e->leftFull, H_FULL, W_FULL) || !isNhwcShape(e->leftFull, H_FULL, W_FULL);
  e->isNchwHalf = isNchwShape(e->leftHalf, H_HALF, W_HALF) || !isNhwcShape(e->leftHalf, H_HALF, W_HALF);
  return true;
}

bool initCreStereoQnnCascade(CreStereoEngine* e, const char* libDir, const char* modelPath,
                             std::chrono::steady_clock::time_point t0) {
  std::string skelDir(libDir ? libDir : "");
  std::string modelStr(modelPath ? modelPath : "");
  auto slash = modelStr.find_last_of('/');
  std::string cacheDir = (slash != std::string::npos ? modelStr.substr(0, slash) : ".") + "/qnn-cache";
  mkdir(cacheDir.c_str(), 0755);

  auto tryDelegate = [&](const char* label, TfLiteQnnDelegateOptions& qopt) -> bool {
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
      e->usingQnn = true;
      e->backendName = label;
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      CLOG("CREStereo %s delegate ready in %.0f ms", label, ms);
      return true;
    }
    if (interp) TfLiteInterpreterDelete(interp);
    TfLiteQnnDelegateDelete(del);
    return false;
  };

  // Build FP16-safe node skip list for Qualcomm AI Hub CREStereo v0.67.0 (12,443 nodes):
  //   1. Nodes 530..884: LinearAttention (contains 1/eps and Rank-6 reshapes that overflow HTP FP16).
  //   2. 4 tiny convex_upsample tails (2348..2362, 3868..3882, 8150..8165, 12431..12442) where HTP FP16
  //      saturates to 65504*2 = 131008.0 px.
  //   3. When iter4's 20 GatherV2 index blocks are patched in-memory to INT32 (patchCreStereoIter4Int32),
  //      ALL 80 heavy [1,60,80,256] GatherV2 ops stay on Hexagon HTP NPU (10 partitions, 12,030 / 12,443
  //      = 96.7% NPU -> ~285 ms/frame with kHtpOptimizeForInference, 0.03 px agreement with CPU FP32,
  //      cached to disk for <1 s warm reload). If an unrecognized model variant wasn't patched, fall back
  //      to skipping the 20 iter4 gather clusters too (50 partitions, ~700 ms).
  static constexpr int kIter4GatherClusters[20][2] = {
      {8190, 8209},   {8407, 8426},   {8616, 8635},   {8833, 8852},   {9042, 9061},
      {9259, 9278},   {9468, 9487},   {9685, 9704},   {9894, 9913},   {10111, 10130},
      {10320, 10339}, {10537, 10556}, {10746, 10765}, {10963, 10982}, {11172, 11191},
      {11389, 11408}, {11598, 11617}, {11815, 11834}, {12024, 12043}, {12241, 12260},
  };
  std::vector<int> htpSkipNodes;
  if (e->halfResMode) {
    htpSkipNodes = e->halfResSkipNodes;
  } else {
    htpSkipNodes.reserve(e->iter4Int32Patched ? 420 : 820);
    for (int i = 530; i < 885; ++i) htpSkipNodes.push_back(i);
    for (int i = 2348; i <= 2362; ++i) htpSkipNodes.push_back(i);
    for (int i = 3868; i <= 3882; ++i) htpSkipNodes.push_back(i);
    for (int i = 8150; i <= 8165; ++i) htpSkipNodes.push_back(i);
    if (!e->iter4Int32Patched) {
      for (const auto& c : kIter4GatherClusters) {
        for (int i = c[0]; i <= c[1]; ++i) htpSkipNodes.push_back(i);
      }
    }
    for (int i = 12431; i <= 12442; ++i) htpSkipNodes.push_back(i);
  }

  const auto optStrat = (e->halfResMode || e->iter4Int32Patched) ? kHtpOptimizeForInference : kHtpOptimizeForPrepare;
  const bool foldRelu = (e->halfResMode || e->iter4Int32Patched);
  const char* tokenBase = e->halfResMode
      ? "crestereo_htp_half160_opt_v6"
      : (e->iter4Int32Patched ? "crestereo_htp_int32_opt_v5" : "crestereo_htp_fp16safe_v4");
  const char* htpLabel = e->halfResMode ? "QNN-HTP-160p" : "QNN-HTP";

  // Tier 1: QNN Hexagon HTP FP16 NPU (Unsigned PD — Snapdragon 8 Gen 2 / Fold5).
  {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kHtpBackend;
    std::string backend = skelDir + "/libQnnHtp.so";
    std::string token(tokenBase);
    qopt.library_path = backend.c_str();
    qopt.skel_library_dir = skelDir.c_str();
    qopt.cache_dir = cacheDir.c_str();
    qopt.model_token = token.c_str();
    qopt.htp_options.performance_mode = kHtpBurst;
    qopt.htp_options.precision = kHtpFp16;
    qopt.htp_options.pd_session = kHtpUnsignedPd;
    qopt.htp_options.optimization_strategy = optStrat;
    qopt.htp_options.useConvHmx = true;
    qopt.htp_options.useFoldRelu = foldRelu;
    qopt.skip_options.skip_delegate_node_ids = htpSkipNodes.data();
    qopt.skip_options.skip_delegate_node_ids_nr = (uint32_t)htpSkipNodes.size();
    qopt.log_level = kLogLevelWarn;
    if (tryDelegate(htpLabel, qopt)) return true;
  }
  // Tier 2: QNN Hexagon HTP FP16 NPU (Signed PD fallback).
  {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kHtpBackend;
    std::string backend = skelDir + "/libQnnHtp.so";
    std::string token = std::string(tokenBase) + "_signed";
    qopt.library_path = backend.c_str();
    qopt.skel_library_dir = skelDir.c_str();
    qopt.cache_dir = cacheDir.c_str();
    qopt.model_token = token.c_str();
    qopt.htp_options.performance_mode = kHtpBurst;
    qopt.htp_options.precision = kHtpFp16;
    qopt.htp_options.pd_session = kHtpSignedPd;
    qopt.htp_options.optimization_strategy = optStrat;
    qopt.htp_options.useConvHmx = true;
    qopt.htp_options.useFoldRelu = foldRelu;
    qopt.skip_options.skip_delegate_node_ids = htpSkipNodes.data();
    qopt.skip_options.skip_delegate_node_ids_nr = (uint32_t)htpSkipNodes.size();
    qopt.log_level = kLogLevelWarn;
    if (tryDelegate("QNN-HTP-Signed", qopt)) return true;
  }
  // Tier 3: QNN Adreno GPU FP32 fallback (for non-HTP devices).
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
    if (tryDelegate("QNN-GPU-FP32", qopt)) return true;
  }
  return false;
}

inline int clampInt(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

/**
 * Fused bilinear YUV420 -> rectified 320x240 BGR888 sampler (only touches the 76,800 destination pixels,
 * avoiding full-resolution YUV->RGB conversion overhead).
 */
void sampleRectifiedYuvToBgr(
    const uint8_t* yPlane, int yLen, int yStride,
    const uint8_t* uPlane, int uLen,
    const uint8_t* vPlane, int vLen,
    int uvStride, int uvPixStride,
    int srcW, int srcH,
    const cv::Mat& mapX, const cv::Mat& mapY,
    uint8_t* dstBgr) {
  const float* mx = mapX.ptr<float>(0);
  const float* my = mapY.ptr<float>(0);
  const int maxX = srcW - 1;
  const int maxY = srcH - 1;
  const int uvMaxIdx = std::min(uLen, vLen) - 1;
  const int yMaxIdx = yLen - 1;
  if (yMaxIdx < 0 || uvMaxIdx < 0) {
    std::memset(dstBgr, 0, N_FULL * 3);
    return;
  }
  for (int i = 0; i < N_FULL; ++i) {
    const float fx = mx[i];
    const float fy = my[i];
    uint8_t* out = dstBgr + i * 3;
    if (!(fx >= 0.f && fy >= 0.f && fx <= (float)maxX && fy <= (float)maxY)) {
      out[0] = 0; out[1] = 0; out[2] = 0;
      continue;
    }
    const int x0 = (int)fx;
    const int y0 = (int)fy;
    const int x1 = (x0 < maxX) ? (x0 + 1) : maxX;
    const int y1 = (y0 < maxY) ? (y0 + 1) : maxY;
    const float wx = fx - (float)x0;
    const float wy = fy - (float)y0;

    const int i00 = clampInt(y0 * yStride + x0, 0, yMaxIdx);
    const int i10 = clampInt(y0 * yStride + x1, 0, yMaxIdx);
    const int i01 = clampInt(y1 * yStride + x0, 0, yMaxIdx);
    const int i11 = clampInt(y1 * yStride + x1, 0, yMaxIdx);
    const float top = yPlane[i00] + (yPlane[i10] - yPlane[i00]) * wx;
    const float bot = yPlane[i01] + (yPlane[i11] - yPlane[i01]) * wx;
    const int yv = (int)(top + (bot - top) * wy + 0.5f);

    const int uvIdx = clampInt((y0 >> 1) * uvStride + (x0 >> 1) * uvPixStride, 0, uvMaxIdx);
    const int uv = (int)uPlane[uvIdx] - 128;
    const int vv = (int)vPlane[uvIdx] - 128;

    const int r = clampInt(yv + ((1436 * vv) >> 10), 0, 255);
    const int g = clampInt(yv - ((352 * uv + 731 * vv) >> 10), 0, 255);
    const int b = clampInt(yv + ((1815 * uv) >> 10), 0, 255);
    out[0] = (uint8_t)b;
    out[1] = (uint8_t)g;
    out[2] = (uint8_t)r;
  }
}

void packBgrToTensor(const uint8_t* bgr, int w, int h, bool nchw, std::vector<float>& dst) {
  const int n = w * h;
  constexpr float inv255 = 1.0f / 255.0f;
  if (nchw) {
    float* c0 = dst.data();
    float* c1 = dst.data() + n;
    float* c2 = dst.data() + 2 * n;
    for (int i = 0; i < n; ++i) {
      c0[i] = bgr[i * 3 + 0] * inv255;
      c1[i] = bgr[i * 3 + 1] * inv255;
      c2[i] = bgr[i * 3 + 2] * inv255;
    }
  } else {
    for (int i = 0; i < n * 3; ++i) {
      dst[i] = bgr[i] * inv255;
    }
  }
}

void downsample2x2PackBgr(const uint8_t* bgrFull, bool nchw, std::vector<float>& dstHalf) {
  constexpr float inv1020 = 1.0f / (4.0f * 255.0f);
  if (nchw) {
    float* c0 = dstHalf.data();
    float* c1 = dstHalf.data() + N_HALF;
    float* c2 = dstHalf.data() + 2 * N_HALF;
    for (int y = 0; y < H_HALF; ++y) {
      const uint8_t* r0 = bgrFull + (y * 2) * W_FULL * 3;
      const uint8_t* r1 = bgrFull + (y * 2 + 1) * W_FULL * 3;
      const int outRow = y * W_HALF;
      for (int x = 0; x < W_HALF; ++x) {
        const int sx = x * 6;
        const int idx = outRow + x;
        c0[idx] = (r0[sx + 0] + r0[sx + 3] + r1[sx + 0] + r1[sx + 3]) * inv1020;
        c1[idx] = (r0[sx + 1] + r0[sx + 4] + r1[sx + 1] + r1[sx + 4]) * inv1020;
        c2[idx] = (r0[sx + 2] + r0[sx + 5] + r1[sx + 2] + r1[sx + 5]) * inv1020;
      }
    }
  } else {
    float* out = dstHalf.data();
    for (int y = 0; y < H_HALF; ++y) {
      const uint8_t* r0 = bgrFull + (y * 2) * W_FULL * 3;
      const uint8_t* r1 = bgrFull + (y * 2 + 1) * W_FULL * 3;
      for (int x = 0; x < W_HALF; ++x) {
        const int sx = x * 6;
        const int o = (y * W_HALF + x) * 3;
        out[o + 0] = (r0[sx + 0] + r0[sx + 3] + r1[sx + 0] + r1[sx + 3]) * inv1020;
        out[o + 1] = (r0[sx + 1] + r0[sx + 4] + r1[sx + 1] + r1[sx + 4]) * inv1020;
        out[o + 2] = (r0[sx + 2] + r0[sx + 5] + r1[sx + 2] + r1[sx + 5]) * inv1020;
      }
    }
  }
}

void destroyEngineLocked() {
  if (!g_cre) return;
  if (g_cre->interp) TfLiteInterpreterDelete(g_cre->interp);
  if (g_cre->qnn) TfLiteQnnDelegateDelete(g_cre->qnn);
  if (g_cre->model) TfLiteModelDelete(g_cre->model);
  delete g_cre;
  g_cre = nullptr;
}

void rebuildRectifyMaps(CreStereoEngine* e, int& outOobL, int& outOobR) {
  cv::Mat K_wide = (cv::Mat_<double>(3, 3) <<
      e->savedWk[0], 0.0, e->savedWk[2],
      0.0, e->savedWk[1], e->savedWk[3],
      0.0, 0.0, 1.0);
  cv::Mat D_wide = (cv::Mat_<double>(1, 5) <<
      e->savedWd[0], e->savedWd[1], e->savedWd[2], e->savedWd[3], e->savedWd[4]);

  cv::Mat K_uw = (cv::Mat_<double>(3, 3) <<
      e->savedUk[0] * e->uwFocalScale, 0.0, e->savedUk[2],
      0.0, e->savedUk[1] * e->uwFocalScale, e->savedUk[3],
      0.0, 0.0, 1.0);
  cv::Mat D_uw = (cv::Mat_<double>(1, 5) <<
      e->savedUd[0], e->savedUd[1], e->savedUd[2], e->savedUd[3], e->savedUd[4]);

  const cv::Mat& K_left = e->leftIsUw ? K_uw : K_wide;
  const cv::Mat& D_left = e->leftIsUw ? D_uw : D_wide;
  const cv::Mat& K_right = e->leftIsUw ? K_wide : K_uw;
  const cv::Mat& D_right = e->leftIsUw ? D_wide : D_uw;
  const int leftSrcW = e->leftIsUw ? e->uwW : e->wideW;
  const int leftSrcH = e->leftIsUw ? e->uwH : e->wideH;
  const int rightSrcW = e->leftIsUw ? e->wideW : e->uwW;
  const int rightSrcH = e->leftIsUw ? e->wideH : e->uwH;

  // Choose rectified focal length zoomed IN slightly relative to Wide so 100% of rectified
  // 320x240 pixels fall strictly inside BOTH sensors (zero black border bars).
  const double fWide320 = e->savedWk[0] * ((double)W_FULL / std::max(1, e->wideW));
  double fRect = std::clamp(fWide320 * 1.06, 120.0, 600.0);
  int oobL = 0, oobR = 0;
  for (int attempt = 0; attempt < 8; ++attempt) {
    cv::Mat K_rect_l = (cv::Mat_<double>(3, 3) <<
        fRect, 0.0, W_FULL * 0.5,
        0.0, fRect, H_FULL * 0.5,
        0.0, 0.0, 1.0);
    cv::Mat K_rect_r = (cv::Mat_<double>(3, 3) <<
        fRect, 0.0, W_FULL * 0.5,
        0.0, fRect, H_FULL * 0.5 + e->rightShiftY,
        0.0, 0.0, 1.0);
    cv::initUndistortRectifyMap(K_left, D_left, e->savedRl, K_rect_l, cv::Size(W_FULL, H_FULL), CV_32FC1,
                                e->mapLeftX, e->mapLeftY);
    cv::initUndistortRectifyMap(K_right, D_right, e->savedRr, K_rect_r, cv::Size(W_FULL, H_FULL), CV_32FC1,
                                e->mapRightX, e->mapRightY);
    oobL = 0;
    oobR = 0;
    const float* mlx = e->mapLeftX.ptr<float>(0);
    const float* mly = e->mapLeftY.ptr<float>(0);
    const float* mrx = e->mapRightX.ptr<float>(0);
    const float* mry = e->mapRightY.ptr<float>(0);
    for (int i = 0; i < N_FULL; ++i) {
      if (!(mlx[i] >= 0.f && mly[i] >= 0.f && mlx[i] <= (float)(leftSrcW - 1) && mly[i] <= (float)(leftSrcH - 1))) {
        oobL++;
      }
      if (!(mrx[i] >= 0.f && mry[i] >= 0.f && mrx[i] <= (float)(rightSrcW - 1) && mry[i] <= (float)(rightSrcH - 1))) {
        oobR++;
      }
    }
    if (oobL == 0 && oobR == 0) break;
    fRect = std::min(600.0, fRect * 1.05);
  }
  e->fRectPx = fRect;
  outOobL = oobL;
  outOobR = oobR;
}

/**
 * Verifies relative focal scale between rectified Wide and Ultrawide once per session.
 * Some Android logical multi-camera HALs (e.g. Samsung Fold5 with CONTROL_ZOOM_RATIO=1.0)
 * digitally crop the physical Ultrawide stream without updating SCALER_CROP_REGION; this
 * recovers the exact crop multiplier (~1.54x) in ~12 ms and rebuilds the rectification maps.
 * Returns true if the maps were updated and the caller should re-sample the current frame.
 */
bool verifyAndCalibrateUwScale(CreStereoEngine* e) {
  if (e->uwCalibrated || e->scaleVerified || e->scaleAttempts >= 8) return false;
  const uint8_t* wideBgr = e->leftIsUw ? e->rectRightBgr.data() : e->rectLeftBgr.data();
  const uint8_t* uwBgr = e->leftIsUw ? e->rectLeftBgr.data() : e->rectRightBgr.data();

  constexpr float cx = W_FULL * 0.5f;
  constexpr float cy = H_FULL * 0.5f;
  struct Sample { float gx, gy, val; };
  Sample pts[15 * 15];
  int nPts = 0;
  double meanW = 0.0;
  // Use +-0.20*W/H grid radius so high UW HAL digital crop factors (up to 1.85x) and close-range
  // horizontal disparity stay well inside the 320x240 rectified bounds (P1-33).
  for (int j = -7; j <= 7; ++j) {
    float gy = j * (H_FULL * 0.20f / 7.0f);
    int iy = clampInt((int)std::lround(cy + gy), 0, H_FULL - 1);
    for (int i = -7; i <= 7; ++i) {
      float gx = i * (W_FULL * 0.20f / 7.0f);
      int ix = clampInt((int)std::lround(cx + gx), 0, W_FULL - 1);
      float v = (float)wideBgr[(iy * W_FULL + ix) * 3 + 1];
      pts[nPts++] = {gx, gy, v};
      meanW += v;
    }
  }
  meanW /= nPts;
  double varW = 0.0;
  for (int k = 0; k < nPts; ++k) {
    double d = pts[k].val - meanW;
    varW += d * d;
  }
  // Wait for a well-lit, textured frame before running scale verification.
  if (meanW < 25.0 || varW < 2500.0) return false;
  e->scaleAttempts++;

  const int minValid = (nPts * 3) / 4;  // Allow >= 75% in-bounds samples (P1-33).
  auto evalNcc = [&](float s, float ox, float oy) -> double {
    double sumW = 0.0, sumU = 0.0;
    float wvals[15 * 15];
    float uvals[15 * 15];
    int valid = 0;
    for (int k = 0; k < nPts; ++k) {
      int ix = (int)std::lround(cx + pts[k].gx * s + ox);
      int iy = (int)std::lround(cy + pts[k].gy * s + oy);
      if (ix < 0 || ix >= W_FULL || iy < 0 || iy >= H_FULL) continue;
      float wv = pts[k].val;
      float uv = (float)uwBgr[(iy * W_FULL + ix) * 3 + 1];
      wvals[valid] = wv;
      uvals[valid] = uv;
      sumW += wv;
      sumU += uv;
      valid++;
    }
    if (valid < minValid) return -1.0;
    double mW = sumW / valid;
    double mU = sumU / valid;
    double num = 0.0, vW = 0.0, vU = 0.0;
    for (int k = 0; k < valid; ++k) {
      double a = wvals[k] - mW;
      double b = uvals[k] - mU;
      num += a * b;
      vW += a * a;
      vU += b * b;
    }
    double den = std::sqrt(vW * vU);
    return den > 1e-6 ? (num / den) : -1.0;
  };

  // Mirror horizontal disparity offset range when Wide is Left (!leftIsUw) so positive
  // disparity u_left - u_right > 0 maps to negative ox = u_uw - u_wide (P1-33).
  const int oxMin = e->leftIsUw ? -16 : -32;
  const int oxMax = e->leftIsUw ? 32 : 16;

  // Baseline at s = 1.00.
  double r1 = -1.0;
  int ox1 = 0, oy1 = 0;
  for (int oy = -8; oy <= 8; oy += 2) {
    for (int ox = oxMin; ox <= oxMax; ox += 2) {
      double r = evalNcc(1.0f, (float)ox, (float)oy);
      if (r > r1) { r1 = r; ox1 = ox; oy1 = oy; }
    }
  }

  // Coarse search across s in [0.85 .. 1.85].
  double rBest = r1;
  float sBest = 1.0f;
  int oxBest = ox1, oyBest = oy1;
  for (int si = 85; si <= 185; si += 5) {
    float s = si * 0.01f;
    for (int oy = -8; oy <= 8; oy += 4) {
      for (int ox = oxMin; ox <= oxMax; ox += 4) {
        double r = evalNcc(s, (float)ox, (float)oy);
        if (r > rBest) { rBest = r; sBest = s; oxBest = ox; oyBest = oy; }
      }
    }
  }

  // Fine search around best scale & shift.
  double rFine = rBest;
  float sFine = sBest;
  int oxFine = oxBest, oyFine = oyBest;
  for (int ds = -4; ds <= 4; ++ds) {
    float s = sBest + ds * 0.01f;
    if (s < 0.75f || s > 2.0f) continue;
    for (int oy = oyBest - 4; oy <= oyBest + 4; oy += 1) {
      for (int ox = oxBest - 4; ox <= oxBest + 4; ox += 1) {
        double r = evalNcc(s, (float)ox, (float)oy);
        if (r > rFine) { rFine = r; sFine = s; oxFine = ox; oyFine = oy; }
      }
    }
  }

  if (rFine < 0.78) {
    CLOG("CREStereo auto-scale attempt %d: low NCC (r1=%.2f rBest=%.2f @ s=%.2f), waiting for texture",
         e->scaleAttempts, r1, rFine, sFine);
    return false;
  }

  bool changed = false;
  if (std::fabs(sFine - 1.0f) > 0.04f && rFine > r1 + 0.05) {
    e->uwFocalScale = std::clamp(e->uwFocalScale * (double)sFine, 0.5, 2.5);
    changed = true;
  }
  const int effOy = changed ? oyFine : oy1;
  if (std::fabs((double)effOy) >= 1.5 && std::fabs((double)effOy) <= 8.0) {
    const double deltaY = e->leftIsUw ? (double)effOy : -(double)effOy;
    e->rightShiftY = std::clamp(e->rightShiftY + deltaY, -10.0, 10.0);
    changed = true;
  }
  e->scaleVerified = true;
  int oobL = 0, oobR = 0;
  if (changed) {
    rebuildRectifyMaps(e, oobL, oobR);
  }
  CLOG("CREStereo auto-scale verified: uwScale=%.3f rightShiftY=%.1fpx (r1=%.2f -> rBest=%.2f @ s=%.3f ox=%d oy=%d) fRect=%.2f oob=%d/%d",
       e->uwFocalScale, e->rightShiftY, r1, rFine, sFine, oxFine, oyFine, e->fRectPx, oobL, oobR);
  return changed;
}

// In-memory TFLite flatbuffer patcher for Qualcomm AI Hub CREStereo v0.67.0:
// Moves the 4 Cast(float32->int32) ops in each of the 20 iter4 bilinear-sampler clusters BEFORE
// Mul(y, 82) + Add(x) so flat gather indices (0..5083) stay exact INT32 on Hexagon HTP instead of
// losing precision above 2048 in FP16 (which caused DMA Error 1100 and forced 80 GatherV2 ops to CPU).
bool patchCreStereoIter4Int32(std::vector<uint8_t>& buf) {
  auto rdU32 = [&](size_t o) -> uint32_t { uint32_t v; std::memcpy(&v, buf.data() + o, 4); return v; };
  auto rdI32 = [&](size_t o) -> int32_t { int32_t v; std::memcpy(&v, buf.data() + o, 4); return v; };
  auto rdU16 = [&](size_t o) -> uint16_t { uint16_t v; std::memcpy(&v, buf.data() + o, 2); return v; };
  auto wrU32 = [&](size_t o, uint32_t v) { std::memcpy(buf.data() + o, &v, 4); };
  auto wrI32 = [&](size_t o, int32_t v) { std::memcpy(buf.data() + o, &v, 4); };
  auto fieldOff = [&](size_t tbl, int fi) -> size_t {
    size_t vt = tbl - (size_t)rdI32(tbl);
    uint16_t vlen = rdU16(vt);
    size_t pos = 4 + 2 * (size_t)fi;
    if (pos >= vlen) return 0;
    uint16_t fo = rdU16(vt + pos);
    return fo ? (tbl + fo) : 0;
  };
  auto vec = [&](size_t tbl, int fi) -> std::pair<uint32_t, size_t> {
    size_t fo = fieldOff(tbl, fi);
    if (!fo) return {0, 0};
    size_t v = fo + rdU32(fo);
    return {rdU32(v), v + 4};
  };

  if (buf.size() < 64) return false;
  const size_t root = rdU32(0);
  const auto opcVec = vec(root, 1);
  const auto bufVec = vec(root, 4);
  const auto sgVec = vec(root, 2);
  if (sgVec.first < 1) return false;
  std::vector<int32_t> opcodes(opcVec.first);
  for (uint32_t i = 0; i < opcVec.first; ++i) {
    size_t t = opcVec.second + 4 * i + rdU32(opcVec.second + 4 * i);
    size_t f3 = fieldOff(t, 3), f0 = fieldOff(t, 0);
    opcodes[i] = f3 ? rdI32(f3) : (f0 ? (int32_t)buf[f0] : 0);
  }
  const size_t sg = sgVec.second + rdU32(sgVec.second);
  const auto tVec = vec(sg, 0);
  const auto opsVec = vec(sg, 3);
  const size_t tBase = tVec.second;
  const size_t opsBase = opsVec.second;
  if (opsVec.first != 12443 || tVec.first <= 216) return false;

  // Verify constant tensor 216 is float32(82.0).
  const size_t t216 = tBase + 4 * 216 + rdU32(tBase + 4 * 216);
  const size_t fbi = fieldOff(t216, 2);
  if (!fbi) return false;
  const uint32_t bi216 = rdU32(fbi);
  if (bi216 >= bufVec.first) return false;
  const size_t b216 = bufVec.second + 4 * bi216 + rdU32(bufVec.second + 4 * bi216);
  const auto b216Data = vec(b216, 0);
  if (b216Data.first != 4) return false;
  float val82 = 0.f;
  std::memcpy(&val82, buf.data() + b216Data.second, 4);
  if (std::fabs(val82 - 82.0f) > 1e-4f) return false;

  static constexpr int kStarts[20] = {
      8190,  8407,  8616,  8833,  9042,  9259,  9468,  9685,  9894,  10111,
      10320, 10537, 10746, 10963, 11172, 11389, 11598, 11815, 12024, 12241,
  };
  static constexpr int kTmpl[20] = {
      104, 18, 0, 22, 53, 36, 0, 22, 53, 36, 8, 18, 0, 22, 53, 36, 0, 22, 53, 36,
  };
  for (int s : kStarts) {
    for (int k = 0; k < 20; ++k) {
      size_t op = opsBase + 4 * (s + k) + rdU32(opsBase + 4 * (s + k));
      size_t f0 = fieldOff(op, 0);
      uint32_t oc = f0 ? rdU32(f0) : 0;
      if (oc >= opcVec.first || opcodes[oc] != kTmpl[k]) return false;
    }
  }

  buf.reserve(buf.size() + 32768);
  while (buf.size() % 4) buf.push_back(0);
  const size_t sharedVt = buf.size();
  const uint16_t vt[6] = {12, 20, 4, 16, 8, 12};
  buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(vt), reinterpret_cast<const uint8_t*>(vt) + 12);

  auto setTensorInt32 = [&](int32_t ti) {
    size_t slot = tBase + 4 * (size_t)ti;
    size_t oldT = slot + rdU32(slot);
    auto shVec = vec(oldT, 0);
    std::vector<int32_t> shape(shVec.first);
    for (uint32_t j = 0; j < shVec.first; ++j) shape[j] = rdI32(shVec.second + 4 * j);
    size_t bf = fieldOff(oldT, 2);
    uint32_t bufIdx = bf ? rdU32(bf) : 0;
    size_t nf = fieldOff(oldT, 3);
    std::string name;
    if (nf) {
      size_t ns = nf + rdU32(nf);
      uint32_t nlen = rdU32(ns);
      name.assign(reinterpret_cast<const char*>(buf.data() + ns + 4), nlen);
    }
    while (buf.size() % 4) buf.push_back(0);
    size_t tbl = buf.size();
    buf.resize(tbl + 20, 0);
    size_t shOff = buf.size();
    buf.resize(shOff + 4 + 4 * shape.size(), 0);
    wrU32(shOff, (uint32_t)shape.size());
    for (size_t j = 0; j < shape.size(); ++j) wrI32(shOff + 4 + 4 * j, shape[j]);
    size_t nmOff = buf.size();
    buf.resize(nmOff + 4 + name.size() + 1, 0);
    wrU32(nmOff, (uint32_t)name.size());
    if (!name.empty()) std::memcpy(buf.data() + nmOff + 4, name.data(), name.size());
    while (buf.size() % 4) buf.push_back(0);

    wrI32(tbl + 0, (int32_t)(tbl - sharedVt));
    wrU32(tbl + 4, (uint32_t)(shOff - (tbl + 4)));
    wrU32(tbl + 8, bufIdx);
    wrU32(tbl + 12, (uint32_t)(nmOff - (tbl + 12)));
    buf[tbl + 16] = 2;  // TensorType_INT32
    wrU32(slot, (uint32_t)(tbl - slot));
  };

  setTensorInt32(216);
  wrI32(b216Data.second, 82);

  auto opVecs = [&](size_t op) {
    return std::make_pair(vec(op, 1).second, vec(op, 2).second);
  };

  for (int s : kStarts) {
    size_t p[20];
    for (int k = 0; k < 20; ++k) p[k] = opsBase + 4 * (s + k) + rdU32(opsBase + 4 * (s + k));
    int32_t y1 = rdI32(opVecs(p[0]).second);
    int32_t y0 = rdI32(opVecs(p[10]).second);
    int32_t x0 = rdI32(opVecs(p[2]).first + 4);
    int32_t a0 = rdI32(opVecs(p[2]).second);
    int32_t x1 = rdI32(opVecs(p[6]).first + 4);
    int32_t a1 = rdI32(opVecs(p[6]).second);
    int32_t y1m = rdI32(opVecs(p[1]).second);
    int32_t y0m = rdI32(opVecs(p[11]).second);
    int32_t a2 = rdI32(opVecs(p[12]).second);
    int32_t a3 = rdI32(opVecs(p[16]).second);
    int32_t r0 = rdI32(opVecs(p[3]).second);
    int32_t r1 = rdI32(opVecs(p[7]).second);
    int32_t r2 = rdI32(opVecs(p[13]).second);
    int32_t r3 = rdI32(opVecs(p[17]).second);
    int32_t c0 = rdI32(opVecs(p[4]).second);
    int32_t c1 = rdI32(opVecs(p[8]).second);
    int32_t c2 = rdI32(opVecs(p[14]).second);
    int32_t c3 = rdI32(opVecs(p[18]).second);

    for (int32_t ti : {y1m, y0m, a0, a1, a2, a3, r0, r1, r2, r3}) setTensorInt32(ti);

    auto wire1 = [&](size_t op, int32_t i0, int32_t o0) {
      auto io = opVecs(op);
      wrI32(io.first, i0);
      wrI32(io.second, o0);
    };
    auto wire2 = [&](size_t op, int32_t i0, int32_t i1, int32_t o0) {
      auto io = opVecs(op);
      wrI32(io.first, i0);
      wrI32(io.first + 4, i1);
      wrI32(io.second, o0);
    };

    wire1(p[4], y1, y1m);
    wire1(p[8], y0, y0m);
    wire1(p[14], x0, a0);
    wire1(p[18], x1, a1);
    wire2(p[1], y1m, 216, a2);
    wire2(p[11], y0m, 216, a3);
    wire1(p[3], a2, r0);
    wire1(p[7], a3, r1);
    wire1(p[13], a0, r2);
    wire1(p[17], a1, r3);
    wire2(p[2], r0, r2, c0);
    wire2(p[6], r0, r3, c1);
    wire2(p[12], r1, r2, c2);
    wire2(p[16], r1, r3, c3);

    static constexpr int kOrder[20] = {0, 10, 4, 8, 14, 18, 1, 11, 3, 7, 13, 17, 2, 6, 12, 16, 5, 9, 15, 19};
    for (int nj = 0; nj < 20; ++nj) {
      size_t slot = opsBase + 4 * (s + nj);
      wrU32(slot, (uint32_t)(p[kOrder[nj]] - slot));
    }
  }
  return true;
}

// Truncates Qualcomm AI Hub CREStereo v0.67.0 in-memory to Pass 1 (half-res 160x120 output tensor
// 8450 [1,2,120,160]) and dead-code-prunes the 268 unused 320x240 fnet ops -> 7,893 ops total
// (~77 ms / ~13 FPS on Fold5 Hexagon HTP NPU with 0.02 px accuracy and zero iter4 FP16 overflow).
bool truncateCreStereoHalfRes(std::vector<uint8_t>& buf, std::vector<int>& outSkipNodes) {
  auto rdU32 = [&](size_t o) -> uint32_t { uint32_t v; std::memcpy(&v, buf.data() + o, 4); return v; };
  auto rdI32 = [&](size_t o) -> int32_t { int32_t v; std::memcpy(&v, buf.data() + o, 4); return v; };
  auto rdU16 = [&](size_t o) -> uint16_t { uint16_t v; std::memcpy(&v, buf.data() + o, 2); return v; };
  auto wrU32 = [&](size_t o, uint32_t v) { std::memcpy(buf.data() + o, &v, 4); };
  auto wrI32 = [&](size_t o, int32_t v) { std::memcpy(buf.data() + o, &v, 4); };
  auto fieldOff = [&](size_t tbl, int fi) -> size_t {
    size_t vt = tbl - (size_t)rdI32(tbl);
    uint16_t vlen = rdU16(vt);
    size_t pos = 4 + 2 * (size_t)fi;
    if (pos >= vlen) return 0;
    uint16_t fo = rdU16(vt + pos);
    return fo ? (tbl + fo) : 0;
  };
  auto vec = [&](size_t tbl, int fi) -> std::pair<uint32_t, size_t> {
    size_t fo = fieldOff(tbl, fi);
    if (!fo) return {0, 0};
    size_t v = fo + rdU32(fo);
    return {rdU32(v), v + 4};
  };

  if (buf.size() < 64) return false;
  const size_t root = rdU32(0);
  const auto sgVec = vec(root, 2);
  if (sgVec.first < 1) return false;
  const size_t sg = sgVec.second + rdU32(sgVec.second);
  const auto tVec = vec(sg, 0);
  const auto inVec = vec(sg, 1);
  const auto outVec = vec(sg, 2);
  const auto opsVec = vec(sg, 3);
  if (opsVec.first != 12443 || tVec.first <= 8450 || outVec.first < 1) return false;

  // Verify tensor 8450 has shape [1, 2, 120, 160].
  const size_t t8450 = tVec.second + 4 * 8450 + rdU32(tVec.second + 4 * 8450);
  const auto sh = vec(t8450, 0);
  if (sh.first != 4 || rdI32(sh.second) != 1 || rdI32(sh.second + 4) != 2 ||
      rdI32(sh.second + 8) != 120 || rdI32(sh.second + 12) != 160) {
    return false;
  }

  // Backward reachability from tensor 8450 across ops 0..8160.
  std::vector<int> prod(tVec.first, -1);
  std::vector<std::vector<int>> opIns(8161);
  std::vector<size_t> opPtrs(8161);
  for (int i = 0; i <= 8160; ++i) {
    size_t op = opsVec.second + 4 * i + rdU32(opsVec.second + 4 * i);
    opPtrs[i] = op;
    auto iv = vec(op, 1);
    auto ov = vec(op, 2);
    opIns[i].resize(iv.first);
    for (uint32_t j = 0; j < iv.first; ++j) opIns[i][j] = rdI32(iv.second + 4 * j);
    for (uint32_t j = 0; j < ov.first; ++j) {
      int o = rdI32(ov.second + 4 * j);
      if (o >= 0 && o < (int)tVec.first) prod[o] = i;
    }
  }
  std::vector<uint8_t> neededOp(8161, 0), seenT(tVec.first, 0);
  std::vector<int> stack = {8450};
  seenT[8450] = 1;
  while (!stack.empty()) {
    int t = stack.back();
    stack.pop_back();
    int op = prod[t];
    if (op >= 0 && !neededOp[op]) {
      neededOp[op] = 1;
      for (int inp : opIns[op]) {
        if (inp >= 0 && inp < (int)tVec.first && !seenT[inp]) {
          seenT[inp] = 1;
          stack.push_back(inp);
        }
      }
    }
  }

  outSkipNodes.clear();
  auto isSensitive = [](int origIdx) {
    return (origIdx >= 530 && origIdx < 885) ||
           (origIdx >= 2348 && origIdx <= 2362) ||
           (origIdx >= 3868 && origIdx <= 3882) ||
           (origIdx >= 8150 && origIdx <= 8160);
  };
  int newCount = 0;
  for (int i = 0; i <= 8160; ++i) {
    if (!neededOp[i]) continue;
    size_t slot = opsVec.second + 4 * newCount;
    wrU32(slot, (uint32_t)(opPtrs[i] - slot));
    if (isSensitive(i)) outSkipNodes.push_back(newCount);
    newCount++;
  }
  wrU32(opsVec.second - 4, (uint32_t)newCount);
  wrI32(outVec.second, 8450);

  int newIn = 0;
  for (uint32_t j = 0; j < inVec.first; ++j) {
    int ti = rdI32(inVec.second + 4 * j);
    if (ti >= 0 && ti < (int)tVec.first && seenT[ti]) {
      wrI32(inVec.second + 4 * newIn, ti);
      newIn++;
    }
  }
  if (newIn == 2) wrU32(inVec.second - 4, 2);
  return true;
}

void readDisparityToFull(CreStereoEngine* e) {
  if (!e->halfResMode) {
    e->hasDyStats = false;
    TfLiteTensorCopyToBuffer(e->outDisp, e->dispOut.data(), N_FULL * sizeof(float));
    return;
  }
  TfLiteTensorCopyToBuffer(e->outDisp, e->halfFlowOut.data(), N_HALF * 2 * sizeof(float));
  // Channel 0 of [1, 2, 120, 160] is horizontal disparity `dx` in 160x120 px units (= 0.5x full-res disp).
  // Channel 1 is vertical epipolar residual `dy` in 160x120 px units (= 0.5x full-res dy).
  // Phase 6C:
  //  1) Measure running median, RMS, and linear x/y slopes of full-res `dy` to monitor Wide<->UW
  //     epipolar calibration drift automatically.
  //  2) Bilinearly upsample both `dx` and `dy` 2x to 320x240 and reject occluded/specular/mismatched
  //     disparity pixels where `|dy_full| > 0.75 px` (zeroed cleanly, never NaN).
  const float* srcDx = e->halfFlowOut.data();
  const float* srcDy = e->halfFlowOut.data() + N_HALF;
  float* dst = e->dispOut.data();

  thread_local std::vector<float> dySamples;
  dySamples.clear();
  dySamples.reserve(N_HALF);
  double dySqSum = 0.0;
  double fitCnt = 0.0;
  double sumDyFit = 0.0;
  double sumX = 0.0, sumY = 0.0, sumXX = 0.0, sumYY = 0.0;
  double sumXDy = 0.0, sumYDy = 0.0;
  for (int hy = 0; hy < H_HALF; ++hy) {
    const double yn = (static_cast<double>(hy) + 0.5) / static_cast<double>(H_HALF) - 0.5;
    const float* rx = srcDx + hy * W_HALF;
    const float* ry = srcDy + hy * W_HALF;
    for (int hx = 0; hx < W_HALF; ++hx) {
      const float dx = rx[hx];
      const float dy = ry[hx];
      if (!std::isfinite(dx) || !std::isfinite(dy)) continue;
      if (std::fabs(dx) < 0.20f || std::fabs(dx) > 250.0f) continue;
      const float dyFull = 2.0f * dy;
      if (std::fabs(dyFull) > 20.0f) continue;
      dySamples.push_back(dyFull);
      dySqSum += static_cast<double>(dyFull) * static_cast<double>(dyFull);
      if (std::fabs(dyFull) <= 2.5f) {
        const double xn = (static_cast<double>(hx) + 0.5) / static_cast<double>(W_HALF) - 0.5;
        fitCnt += 1.0;
        sumDyFit += static_cast<double>(dyFull);
        sumX += xn;
        sumY += yn;
        sumXX += xn * xn;
        sumYY += yn * yn;
        sumXDy += xn * static_cast<double>(dyFull);
        sumYDy += yn * static_cast<double>(dyFull);
      }
    }
  }

  float dyMed = 0.0f, dyRms = 0.0f, dySlopeX = 0.0f, dySlopeY = 0.0f;
  if (!dySamples.empty()) {
    const size_t mid = dySamples.size() / 2;
    std::nth_element(dySamples.begin(), dySamples.begin() + mid, dySamples.end());
    dyMed = dySamples[mid];
    dyRms = static_cast<float>(std::sqrt(dySqSum / static_cast<double>(dySamples.size())));
    if (fitCnt >= 64.0) {
      const double meanX = sumX / fitCnt;
      const double meanY = sumY / fitCnt;
      const double meanDy = sumDyFit / fitCnt;
      const double varX = sumXX - fitCnt * meanX * meanX;
      const double varY = sumYY - fitCnt * meanY * meanY;
      if (varX > 1e-4) {
        dySlopeX = static_cast<float>((sumXDy - fitCnt * meanX * meanDy) / varX);
      }
      if (varY > 1e-4) {
        dySlopeY = static_cast<float>((sumYDy - fitCnt * meanY * meanDy) / varY);
      }
    }
  }

  constexpr float kMaxEpipolarDyPx = 0.75f;
  int activeDispPx = 0;
  int dyRejectedPx = 0;
  for (int y = 0; y < H_FULL; ++y) {
    const float fy = std::clamp((y + 0.5f) * 0.5f - 0.5f, 0.0f, (float)(H_HALF - 1));
    const int y0 = (int)fy;
    const int y1 = (y0 + 1 < H_HALF) ? (y0 + 1) : y0;
    const float wy = fy - (float)y0;
    const float* rx0 = srcDx + y0 * W_HALF;
    const float* rx1 = srcDx + y1 * W_HALF;
    const float* ry0 = srcDy + y0 * W_HALF;
    const float* ry1 = srcDy + y1 * W_HALF;
    float* outRow = dst + y * W_FULL;
    for (int x = 0; x < W_FULL; ++x) {
      const float fx = std::clamp((x + 0.5f) * 0.5f - 0.5f, 0.0f, (float)(W_HALF - 1));
      const int x0 = (int)fx;
      const int x1 = (x0 + 1 < W_HALF) ? (x0 + 1) : x0;
      const float wx = fx - (float)x0;
      const float topX = rx0[x0] + (rx0[x1] - rx0[x0]) * wx;
      const float botX = rx1[x0] + (rx1[x1] - rx1[x0]) * wx;
      const float dxFull = 2.0f * (topX + (botX - topX) * wy);
      const float topY = ry0[x0] + (ry0[x1] - ry0[x0]) * wx;
      const float botY = ry1[x0] + (ry1[x1] - ry1[x0]) * wx;
      const float dyFull = 2.0f * (topY + (botY - topY) * wy);
      const bool active = std::isfinite(dxFull) && std::fabs(dxFull) > 0.35f;
      if (active) ++activeDispPx;
      if (!std::isfinite(dyFull) || std::fabs(dyFull) > kMaxEpipolarDyPx) {
        if (active) ++dyRejectedPx;
        outRow[x] = 0.0f;
      } else {
        outRow[x] = dxFull;
      }
    }
  }

  e->hasDyStats = !dySamples.empty();
  e->lastDyMed = dyMed;
  e->lastDyRms = dyRms;
  e->lastDySlopeX = dySlopeX;
  e->lastDySlopeY = dySlopeY;
  e->lastDyRejPct = (activeDispPx > 0)
      ? (100.0f * static_cast<float>(dyRejectedPx) / static_cast<float>(activeDispPx))
      : 0.0f;
  if (e->hasDyStats) {
    ++e->dyEmaFrames;
    const double alpha = (e->dyEmaFrames <= 5) ? (1.0 / static_cast<double>(e->dyEmaFrames)) : 0.12;
    e->dyEmaMed += alpha * (static_cast<double>(dyMed) - e->dyEmaMed);
    e->dyEmaRms += alpha * (static_cast<double>(dyRms) - e->dyEmaRms);
    e->dyEmaSlopeX += alpha * (static_cast<double>(dySlopeX) - e->dyEmaSlopeX);
    e->dyEmaSlopeY += alpha * (static_cast<double>(dySlopeY) - e->dyEmaSlopeY);
    const bool highDrift = (std::fabs(e->dyEmaMed) > 0.45) || (e->dyEmaRms > 0.65) ||
                           (std::fabs(e->dyEmaSlopeX) > 0.60) || (std::fabs(e->dyEmaSlopeY) > 0.60);
    if (highDrift) {
      ++e->dyDriftWarnStreak;
      if (e->dyDriftWarnStreak == 10 || (e->dyDriftWarnStreak > 10 && (e->dyDriftWarnStreak % 30) == 0)) {
        CLOGW("Wide<->UW epipolar drift alert (streak=%d): dyEma[med=%+.2fpx rms=%.2fpx sx=%+.2f sy=%+.2f] rej=%.1f%%",
              e->dyDriftWarnStreak, e->dyEmaMed, e->dyEmaRms, e->dyEmaSlopeX, e->dyEmaSlopeY, e->lastDyRejPct);
      }
    } else {
      e->dyDriftWarnStreak = 0;
    }
  }
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_CreStereoRunner_nativeInit(
    JNIEnv* env, jclass, jstring jLibDir, jstring jModelPath) {
  std::lock_guard<std::mutex> lck(g_cre_mtx);
  if (g_cre && g_cre->ready) return 0;
  destroyEngineLocked();

  if (!jModelPath) return -1;
  const char* libDir = jLibDir ? env->GetStringUTFChars(jLibDir, nullptr) : nullptr;
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    if (libDir) env->ReleaseStringUTFChars(jLibDir, libDir);
    return -1;
  }
  const char* modelPath = env->GetStringUTFChars(jModelPath, nullptr);
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    if (libDir) env->ReleaseStringUTFChars(jLibDir, libDir);
    if (modelPath) env->ReleaseStringUTFChars(jModelPath, modelPath);
    return -1;
  }
  auto releaseStrings = [&]() {
    if (libDir) env->ReleaseStringUTFChars(jLibDir, libDir);
    if (modelPath) env->ReleaseStringUTFChars(jModelPath, modelPath);
  };

  if (!modelPath || !modelPath[0]) {
    releaseStrings();
    return -1;
  }

  auto t0 = std::chrono::steady_clock::now();
  auto* e = new CreStereoEngine();
  {
    std::ifstream ifs(modelPath, std::ios::binary | std::ios::ate);
    if (ifs) {
      const auto sz = ifs.tellg();
      constexpr std::streamoff kMaxModelBytes = 256LL * 1024LL * 1024LL;
      if (sz > 64 && sz <= kMaxModelBytes) {
        e->modelBytes.resize((size_t)sz);
        ifs.seekg(0);
        ifs.read(reinterpret_cast<char*>(e->modelBytes.data()), sz);
        if (ifs && truncateCreStereoHalfRes(e->modelBytes, e->halfResSkipNodes)) {
          e->halfResMode = true;
          e->model = TfLiteModelCreate(e->modelBytes.data(), e->modelBytes.size());
          CLOG("CREStereo half-res 160x120 fast mode active (7,893 ops, 95%% HTP NPU, 8 partitions)");
        } else if (ifs && patchCreStereoIter4Int32(e->modelBytes)) {
          e->iter4Int32Patched = true;
          e->model = TfLiteModelCreate(e->modelBytes.data(), e->modelBytes.size());
          CLOG("CREStereo iter4 INT32 gather-index patch applied (96.7%% HTP NPU, 10 partitions)");
        } else {
          e->modelBytes.clear();
        }
      }
    }
  }
  if (!e->model) {
    e->model = TfLiteModelCreateFromFile(modelPath);
  }
  if (!e->model) {
    CLOGW("CREStereo model load failed: %s", modelPath);
    delete e;
    releaseStrings();
    return -1;
  }

  if (!initCreStereoQnnCascade(e, libDir, modelPath, t0)) {
    __android_log_print(
        ANDROID_LOG_ERROR, "CRESTEREO",
        "CREStereo QNN HTP/GPU delegate FAILED — CPU XNNPACK fallback disabled!");
    TfLiteModelDelete(e->model);
    delete e;
    releaseStrings();
    return -2;
  }

  if (!mapCreStereoTensors(e)) {
    if (e->interp) TfLiteInterpreterDelete(e->interp);
    if (e->qnn) TfLiteQnnDelegateDelete(e->qnn);
    TfLiteModelDelete(e->model);
    delete e;
    releaseStrings();
    return -3;
  }

  e->savedLibDir = libDir ? libDir : "";
  e->savedModelPath = modelPath ? modelPath : "";
  e->ready = true;
  g_cre = e;
  CLOG("CREStereo ready (backend=%s, nchwFull=%d, nchwHalf=%d)",
       e->backendName.c_str(), e->isNchwFull ? 1 : 0, e->isNchwHalf ? 1 : 0);
  releaseStrings();
  return 0;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_CreStereoRunner_nativeBackendName(JNIEnv* env, jclass) {
  std::lock_guard<std::mutex> lck(g_cre_mtx);
  const char* name = (g_cre && g_cre->ready) ? g_cre->backendName.c_str() : "OFF";
  return env->NewStringUTF(name);
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_com_rawmechatronics_easyscanner_CreStereoRunner_nativeConfigureRectify(
    JNIEnv* env, jclass,
    jint wideW, jint wideH, jdoubleArray jWideK, jdoubleArray jWideD,
    jint uwW, jint uwH, jdoubleArray jUwK, jdoubleArray jUwD,
    jdoubleArray jTWideFromUw, jboolean jUwCalibrated) {
  std::lock_guard<std::mutex> lck(g_cre_mtx);
  if (!g_cre || !g_cre->ready) return nullptr;
  if (wideW <= 0 || wideH <= 0 || uwW <= 0 || uwH <= 0) return nullptr;
  if (!jWideK || !jWideD || !jUwK || !jUwD || !jTWideFromUw) return nullptr;
  if (env->GetArrayLength(jWideK) < 4 || env->GetArrayLength(jWideD) < 5 ||
      env->GetArrayLength(jUwK) < 4 || env->GetArrayLength(jUwD) < 5 ||
      env->GetArrayLength(jTWideFromUw) < 16) {
    return nullptr;
  }

  double wk[4], wd[5], uk[4], ud[5], tWu[16];
  env->GetDoubleArrayRegion(jWideK, 0, 4, wk);
  env->GetDoubleArrayRegion(jWideD, 0, 5, wd);
  env->GetDoubleArrayRegion(jUwK, 0, 4, uk);
  env->GetDoubleArrayRegion(jUwD, 0, 5, ud);
  env->GetDoubleArrayRegion(jTWideFromUw, 0, 16, tWu);
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return nullptr;
  }
  auto allFinite = [](const double* a, int n) {
    for (int i = 0; i < n; ++i) if (!std::isfinite(a[i])) return false;
    return true;
  };
  if (!allFinite(wk, 4) || !allFinite(wd, 5) || !allFinite(uk, 4) ||
      !allFinite(ud, 5) || !allFinite(tWu, 16) ||
      wk[0] <= 1.0 || wk[1] <= 1.0 || uk[0] <= 1.0 || uk[1] <= 1.0) {
    return nullptr;
  }

  // R_wu, t_wu: X_wide = R_wu * X_uw + t_wu.
  cv::Matx33d R_wu(
      tWu[0], tWu[1], tWu[2],
      tWu[4], tWu[5], tWu[6],
      tWu[8], tWu[9], tWu[10]);
  cv::Vec3d t_wu(tWu[3], tWu[7], tWu[11]);
  cv::Matx33d R_uw = R_wu.t();
  cv::Vec3d t_uw = -(R_uw * t_wu); // optical centre of Wide expressed in UW frame

  const double B = cv::norm(t_wu);
  if (B < 1e-4) return nullptr;

  // Pick Left camera so the vector from O_left -> O_right aligns with +X (or +Y if vertical),
  // guaranteeing horizontal rectified epipolar lines and positive disparity d = u_left - u_right = +f*B/Z.
  const bool vertical = std::fabs(t_uw[1]) > std::fabs(t_uw[0]);
  const bool leftIsUw = vertical ? (t_uw[1] >= 0.0) : (t_uw[0] >= 0.0);

  cv::Vec3d bInLeft = leftIsUw ? t_uw : t_wu;
  cv::Matx33d R_left_from_right = leftIsUw ? R_uw : R_wu;

  cv::Vec3d e1 = bInLeft * (1.0 / B);
  cv::Vec3d zRef(0.0, 0.0, 1.0);
  cv::Vec3d e2 = zRef.cross(e1);
  double e2n = cv::norm(e2);
  if (e2n < 1e-6) {
    e2 = cv::Vec3d(0.0, 1.0, 0.0);
  } else {
    e2 *= (1.0 / e2n);
  }
  cv::Vec3d e3 = e1.cross(e2);
  e3 *= (1.0 / std::max(1e-9, cv::norm(e3)));
  // Keep +Z_rect pointing forward into the scene.
  if (e3.dot(zRef) < 0.0) {
    e2 = -e2;
    e3 = -e3;
  }

  cv::Matx33d R_rect_left(
      e1[0], e1[1], e1[2],
      e2[0], e2[1], e2[2],
      e3[0], e3[1], e3[2]);
  cv::Matx33d R_rect_right = R_rect_left * R_left_from_right;

  std::memcpy(g_cre->savedWk, wk, sizeof(wk));
  std::memcpy(g_cre->savedWd, wd, sizeof(wd));
  std::memcpy(g_cre->savedUk, uk, sizeof(uk));
  std::memcpy(g_cre->savedUd, ud, sizeof(ud));
  g_cre->savedRl = cv::Mat(R_rect_left).clone();
  g_cre->savedRr = cv::Mat(R_rect_right).clone();
  g_cre->leftIsUw = leftIsUw;
  g_cre->baselineM = B;
  g_cre->wideW = wideW;
  g_cre->wideH = wideH;
  g_cre->uwW = uwW;
  g_cre->uwH = uwH;
  g_cre->uwFocalScale = 1.0;
  g_cre->rightShiftY = 0.0;
  g_cre->uwCalibrated = (jUwCalibrated == JNI_TRUE);
  g_cre->scaleVerified = g_cre->uwCalibrated;
  g_cre->scaleAttempts = 0;

  int oobL = 0, oobR = 0;
  rebuildRectifyMaps(g_cre, oobL, oobR);
  g_cre->hasStagedPair = false;
  g_cre->rectifyReady = true;

  CLOG("CREStereo rectify configured: left=%s fRect=%.2fpx B=%.2fmm wide=%dx%d(fx=%.1f) uw=%dx%d(fx=%.1f cal=%d) oobL=%d oobR=%d",
       leftIsUw ? "UW" : "WIDE", g_cre->fRectPx, B * 1000.0, wideW, wideH, wk[0], uwW, uwH, uk[0],
       g_cre->uwCalibrated ? 1 : 0, oobL, oobR);

  // Transform from Rectified-Left camera frame into Wide camera frame:
  //   X_wide = R_wide_from_rectL * X_rectL + t_wide_from_rectL
  const cv::Matx33d R_left_from_rectL = R_rect_left.t();
  const cv::Matx33d R_wide_from_rectL = leftIsUw ? (R_wu * R_left_from_rectL) : R_left_from_rectL;
  const cv::Vec3d t_wide_from_rectL = leftIsUw ? t_wu : cv::Vec3d(0.0, 0.0, 0.0);

  jdoubleArray out = env->NewDoubleArray(15);
  if (!out || env->ExceptionCheck()) {
    if (env->ExceptionCheck()) env->ExceptionClear();
    return nullptr;
  }
  double info[15] = {
      g_cre->fRectPx, B, leftIsUw ? 1.0 : 0.0,
      R_wide_from_rectL(0, 0), R_wide_from_rectL(0, 1), R_wide_from_rectL(0, 2),
      R_wide_from_rectL(1, 0), R_wide_from_rectL(1, 1), R_wide_from_rectL(1, 2),
      R_wide_from_rectL(2, 0), R_wide_from_rectL(2, 1), R_wide_from_rectL(2, 2),
      t_wide_from_rectL[0], t_wide_from_rectL[1], t_wide_from_rectL[2],
  };
  env->SetDoubleArrayRegion(out, 0, 15, info);
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return nullptr;
  }
  return out;
}

extern "C" JNIEXPORT jdouble JNICALL
Java_com_rawmechatronics_easyscanner_CreStereoRunner_nativeUwFocalScale(JNIEnv*, jclass) {
  std::lock_guard<std::mutex> lck(g_cre_mtx);
  return (g_cre && g_cre->rectifyReady) ? g_cre->uwFocalScale : 1.0;
}

extern "C" JNIEXPORT jdouble JNICALL
Java_com_rawmechatronics_easyscanner_CreStereoRunner_nativeCurrentFRectPx(JNIEnv*, jclass) {
  std::lock_guard<std::mutex> lck(g_cre_mtx);
  return (g_cre && g_cre->rectifyReady) ? g_cre->fRectPx : 0.0;
}

// Shared post-rectification CREStereo pipeline (photometric balance -> tensor pack -> TFLite/QNN
// Invoke -> FP16 NaN fallback -> disparity-to-depth -> stats & RGB export). Caller holds g_cre_mtx
// and has already populated g_cre->rectLeftBgr and g_cre->rectRightBgr.
static jboolean runCreStereoOnRectifiedLocked(
    JNIEnv* env,
    double preRectMs,
    jfloatArray jOutDisp,
    jfloatArray jOutDepthM,
    jbyteArray jOutRectLeftRgb,
    jdoubleArray jOutStats) {
  auto tPack0 = std::chrono::steady_clock::now();

  // Photometric balance between Ultrawide (f/2.2) and Wide (f/1.8): match both rectified views
  // to the same target mean (lifting very dark frames modestly, capped at 4x to limit sensor noise).
  {
    double sumL = 0.0, sumR = 0.0;
    for (int i = 0; i < N_FULL * 3; i += 12) {
      sumL += g_cre->rectLeftBgr[i] + g_cre->rectLeftBgr[i + 1] + g_cre->rectLeftBgr[i + 2];
      sumR += g_cre->rectRightBgr[i] + g_cre->rectRightBgr[i + 1] + g_cre->rectRightBgr[i + 2];
    }
    const double samples = (double)(N_FULL / 4) * 3.0;
    const double mL = std::max(1.0, sumL / samples);
    const double mR = std::max(1.0, sumR / samples);
    const double target = std::clamp(std::max(mL, mR), 90.0, 140.0);
    const float gL = (float)std::clamp(target / mL, 0.5, 4.0);
    const float gR = (float)std::clamp(target / mR, 0.5, 4.0);
    if (std::fabs(gL - 1.0f) > 0.04f) {
      uint8_t* p = g_cre->rectLeftBgr.data();
      for (int i = 0; i < N_FULL * 3; ++i) {
        int v = (int)(p[i] * gL + 0.5f);
        p[i] = (uint8_t)(v > 255 ? 255 : v);
      }
    }
    if (std::fabs(gR - 1.0f) > 0.04f) {
      uint8_t* p = g_cre->rectRightBgr.data();
      for (int i = 0; i < N_FULL * 3; ++i) {
        int v = (int)(p[i] * gR + 0.5f);
        p[i] = (uint8_t)(v > 255 ? 255 : v);
      }
    }
  }

  downsample2x2PackBgr(g_cre->rectLeftBgr.data(), g_cre->isNchwHalf, g_cre->inLeftHalf);
  downsample2x2PackBgr(g_cre->rectRightBgr.data(), g_cre->isNchwHalf, g_cre->inRightHalf);
  if (!g_cre->halfResMode) {
    packBgrToTensor(g_cre->rectLeftBgr.data(), W_FULL, H_FULL, g_cre->isNchwFull, g_cre->inLeftFull);
    packBgrToTensor(g_cre->rectRightBgr.data(), W_FULL, H_FULL, g_cre->isNchwFull, g_cre->inRightFull);
    TfLiteTensorCopyFromBuffer(g_cre->leftFull, g_cre->inLeftFull.data(), g_cre->inLeftFull.size() * sizeof(float));
    TfLiteTensorCopyFromBuffer(g_cre->rightFull, g_cre->inRightFull.data(), g_cre->inRightFull.size() * sizeof(float));
  }
  TfLiteTensorCopyFromBuffer(g_cre->leftHalf, g_cre->inLeftHalf.data(), g_cre->inLeftHalf.size() * sizeof(float));
  TfLiteTensorCopyFromBuffer(g_cre->rightHalf, g_cre->inRightHalf.data(), g_cre->inRightHalf.size() * sizeof(float));

  auto t1 = std::chrono::steady_clock::now();
  const double rectMs = preRectMs + std::chrono::duration<double, std::milli>(t1 - tPack0).count();

  if (TfLiteInterpreterInvoke(g_cre->interp) != kTfLiteOk) {
    CLOGW("CREStereo Invoke failed");
    return JNI_FALSE;
  }

  auto t2 = std::chrono::steady_clock::now();
  double inferMs = std::chrono::duration<double, std::milli>(t2 - t1).count();

  readDisparityToFull(g_cre);

  // Diagnostic pass on raw disparity + rectified image brightness.
  float rawMin = 1e30f, rawMax = -1e30f;
  double rawSum = 0.0;
  int nanCnt = 0, satCnt = 0, negCnt = 0, posCnt = 0;
  for (int i = 0; i < N_FULL; ++i) {
    const float d = g_cre->dispOut[i];
    if (!std::isfinite(d)) {
      nanCnt++;
    } else if (std::fabs(d) > 1000.0f) {
      satCnt++;
      if (d < rawMin) rawMin = d;
      if (d > rawMax) rawMax = d;
    } else {
      if (d < rawMin) rawMin = d;
      if (d > rawMax) rawMax = d;
      rawSum += d;
      if (d > 0.35f) posCnt++;
      else if (d < -0.35f) negCnt++;
    }
  }
  double meanL = 0.0, meanR = 0.0;
  for (int i = 0; i < N_FULL * 3; i += 12) {
    meanL += g_cre->rectLeftBgr[i];
    meanR += g_cre->rectRightBgr[i];
  }
  meanL /= (double)(N_FULL / 4);
  meanR /= (double)(N_FULL / 4);

  g_cre->inferCount++;

  // Strict hardware-only execution: if QNN overflows to NaN or >1000 px, fail loudly instead of silently running CPU.
  if ((nanCnt + satCnt) > N_FULL / 2) {
    __android_log_print(
        ANDROID_LOG_ERROR, "CRESTEREO",
        "CREStereo %s produced %d NaN + %d overflow pixels — CPU fallback disabled!",
        g_cre->backendName.c_str(), nanCnt, satCnt);
    return JNI_FALSE;
  }

  // Handle inverted disparity sign gracefully while logging it loudly.
  const float dispSign = (negCnt > posCnt * 4 && negCnt > N_FULL / 20) ? -1.0f : 1.0f;
  if (dispSign < 0.0f && g_cre->inferCount <= 3) {
    CLOGW("CREStereo negative disparity sign detected (neg=%d pos=%d) — inverting sign", negCnt, posCnt);
  }

  const float fB = (float)(g_cre->fRectPx * g_cre->baselineM);
  std::fill(g_cre->depthOutTmp.begin(), g_cre->depthOutTmp.end(), 0.f);
  float* depthOut = g_cre->depthOutTmp.data();
  std::vector<float> validDepths;
  validDepths.reserve(N_FULL / 4);
  double dispSum = 0.0;
  int validCount = 0;

  for (int i = 0; i < N_FULL; ++i) {
    const float d = g_cre->dispOut[i] * dispSign;
    g_cre->dispOut[i] = d;  // Export sign-corrected disparity consistent with depthMeters (P2-37).
    if (std::isfinite(d) && d > 0.35f) {
      const float z = fB / d;
      if (z >= 0.08f && z <= 6.0f) {
        depthOut[i] = z;
        dispSum += d;
        validCount++;
        if ((i & 3) == 0) validDepths.push_back(z);
      }
    }
  }

  // Median depth in central 24x24 patch for stable crosshair readout.
  std::vector<float> centerVals;
  centerVals.reserve(24 * 24);
  for (int y = H_FULL / 2 - 12; y < H_FULL / 2 + 12; ++y) {
    for (int x = W_FULL / 2 - 12; x < W_FULL / 2 + 12; ++x) {
      const float z = depthOut[y * W_FULL + x];
      if (z > 0.f) centerVals.push_back(z);
    }
  }
  double centerM = 0.0;
  if (!centerVals.empty()) {
    std::nth_element(centerVals.begin(), centerVals.begin() + centerVals.size() / 2, centerVals.end());
    centerM = centerVals[centerVals.size() / 2];
  }

  double p10 = 0.0, med = 0.0, p90 = 0.0;
  if (!validDepths.empty()) {
    std::sort(validDepths.begin(), validDepths.end());
    p10 = validDepths[validDepths.size() / 10];
    med = validDepths[validDepths.size() / 2];
    p90 = validDepths[(validDepths.size() * 9) / 10];
  }
  const double validPct = 100.0 * (double)validCount / (double)N_FULL;
  const double meanDisp = validCount > 0 ? dispSum / (double)validCount : 0.0;

  if (g_cre->inferCount <= 5 || (g_cre->inferCount % 15) == 0 || (validCount == 0 && g_cre->inferCount <= 12)) {
    // Quick 2D center-patch NCC check (dx = u_left - u_right, dy = v_left - v_right) to verify stereo rectification alignment.
    int bestDx = 0, bestDy = 0;
    double bestR = -1.0;
    {
      constexpr int cx = W_FULL / 2, cy = H_FULL / 2, rad = 16;
      const uint8_t* lb = g_cre->rectLeftBgr.data();
      const uint8_t* rb = g_cre->rectRightBgr.data();
      double meanT = 0.0, varT = 0.0;
      int cnt = 0;
      for (int y = cy - rad; y <= cy + rad; y += 2) {
        for (int x = cx - rad; x <= cx + rad; x += 2) {
          meanT += lb[(y * W_FULL + x) * 3 + 1];
          cnt++;
        }
      }
      meanT /= std::max(1, cnt);
      for (int y = cy - rad; y <= cy + rad; y += 2) {
        for (int x = cx - rad; x <= cx + rad; x += 2) {
          double d = lb[(y * W_FULL + x) * 3 + 1] - meanT;
          varT += d * d;
        }
      }
      if (varT > 10.0) {
        for (int dy = -8; dy <= 8; dy += 2) {
          for (int dx = -16; dx <= 48; dx += 2) {
            double meanS = 0.0;
            for (int y = cy - rad; y <= cy + rad; y += 2) {
              int ry = y - dy;
              for (int x = cx - rad; x <= cx + rad; x += 2) {
                int rx = x - dx;
                meanS += rb[(ry * W_FULL + rx) * 3 + 1];
              }
            }
            meanS /= cnt;
            double num = 0.0, varS = 0.0;
            for (int y = cy - rad; y <= cy + rad; y += 2) {
              int ry = y - dy;
              for (int x = cx - rad; x <= cx + rad; x += 2) {
                int rx = x - dx;
                double a = lb[(y * W_FULL + x) * 3 + 1] - meanT;
                double b = rb[(ry * W_FULL + rx) * 3 + 1] - meanS;
                num += a * b;
                varS += b * b;
              }
            }
            double denom = std::sqrt(varT * varS);
            if (denom > 1e-6) {
              double r = num / denom;
              if (r > bestR) { bestR = r; bestDx = dx; bestDy = dy; }
            }
          }
        }
      }
    }
    const int finCnt = N_FULL - nanCnt - satCnt;
    CLOG("CREStereo #%d [%s] infer=%.1fms rect=%.1fms disp[min=%.2f max=%.2f mean=%.2f] ctr=%.1fcm med=%.1fcm valid=%.1f%% dy[med=%+.2f rms=%.2f sx=%+.2f sy=%+.2f rej=%.1f%% ema=%+.2f/%.2f] ncc[dx=%d dy=%d r=%.2f] meanL=%.0f meanR=%.0f",
         g_cre->inferCount, g_cre->backendName.c_str(), inferMs, rectMs,
         (N_FULL - nanCnt) > 0 ? rawMin : 0.f, (N_FULL - nanCnt) > 0 ? rawMax : 0.f, finCnt > 0 ? (rawSum / finCnt) : 0.0,
         centerM * 100.0, med * 100.0, validPct,
         g_cre->lastDyMed, g_cre->lastDyRms, g_cre->lastDySlopeX, g_cre->lastDySlopeY, g_cre->lastDyRejPct,
         g_cre->dyEmaMed, g_cre->dyEmaRms,
         bestDx, bestDy, bestR, meanL, meanR);
  }

  if (jOutDisp && env->GetArrayLength(jOutDisp) >= N_FULL) {
    env->SetFloatArrayRegion(jOutDisp, 0, N_FULL, g_cre->dispOut.data());
    if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }
  }
  if (jOutDepthM && env->GetArrayLength(jOutDepthM) >= N_FULL) {
    env->SetFloatArrayRegion(jOutDepthM, 0, N_FULL, g_cre->depthOutTmp.data());
    if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }
  }
  if (jOutRectLeftRgb && env->GetArrayLength(jOutRectLeftRgb) >= N_FULL * 3) {
    // Convert BGR -> RGB for Android Bitmap rendering.
    uint8_t* rgb = g_cre->outRgbTmp.data();
    const uint8_t* bgr = g_cre->rectLeftBgr.data();
    for (int i = 0; i < N_FULL; ++i) {
      rgb[i * 3 + 0] = bgr[i * 3 + 2];
      rgb[i * 3 + 1] = bgr[i * 3 + 1];
      rgb[i * 3 + 2] = bgr[i * 3 + 0];
    }
    env->SetByteArrayRegion(jOutRectLeftRgb, 0, N_FULL * 3, reinterpret_cast<const jbyte*>(rgb));
    if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }
  }
  if (jOutStats && env->GetArrayLength(jOutStats) >= 8) {
    double st[8] = {rectMs, inferMs, centerM, med, p10, p90, validPct, meanDisp};
    env->SetDoubleArrayRegion(jOutStats, 0, 8, st);
    if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }
  }
  return JNI_TRUE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_CreStereoRunner_nativeInfer(
    JNIEnv* env, jclass,
    jbyteArray jWideY, jbyteArray jWideU, jbyteArray jWideV, jint wideYStride, jint wideUvStride, jint wideUvPixStride,
    jbyteArray jUwY, jbyteArray jUwU, jbyteArray jUwV, jint uwYStride, jint uwUvStride, jint uwUvPixStride,
    jfloatArray jOutDisp, jfloatArray jOutDepthM, jbyteArray jOutRectLeftRgb, jdoubleArray jOutStats) {
  std::lock_guard<std::mutex> lck(g_cre_mtx);
  if (!g_cre || !g_cre->ready || !g_cre->rectifyReady) return JNI_FALSE;
  if (!jWideY || !jWideU || !jWideV || !jUwY || !jUwU || !jUwV) return JNI_FALSE;
  if (wideYStride <= 0 || wideUvStride <= 0 || wideUvPixStride <= 0 ||
      uwYStride <= 0 || uwUvStride <= 0 || uwUvPixStride <= 0) {
    return JNI_FALSE;
  }

  const int wyLen = env->GetArrayLength(jWideY);
  const int wuLen = env->GetArrayLength(jWideU);
  const int wvLen = env->GetArrayLength(jWideV);
  const int uyLen = env->GetArrayLength(jUwY);
  const int uuLen = env->GetArrayLength(jUwU);
  const int uvLen = env->GetArrayLength(jUwV);
  if (wyLen <= 0 || wuLen <= 0 || wvLen <= 0 || uyLen <= 0 || uuLen <= 0 || uvLen <= 0) {
    return JNI_FALSE;
  }

  auto t0 = std::chrono::steady_clock::now();

  // Copy planes into reusable native buffers via GetByteArrayRegion instead of pinning ~5 MB
  // of Java arrays across rectification and scale verification (P2-35).
  g_cre->tmpWideY.resize((size_t)wyLen);
  g_cre->tmpWideU.resize((size_t)wuLen);
  g_cre->tmpWideV.resize((size_t)wvLen);
  g_cre->tmpUwY.resize((size_t)uyLen);
  g_cre->tmpUwU.resize((size_t)uuLen);
  g_cre->tmpUwV.resize((size_t)uvLen);
  env->GetByteArrayRegion(jWideY, 0, wyLen, reinterpret_cast<jbyte*>(g_cre->tmpWideY.data()));
  env->GetByteArrayRegion(jWideU, 0, wuLen, reinterpret_cast<jbyte*>(g_cre->tmpWideU.data()));
  env->GetByteArrayRegion(jWideV, 0, wvLen, reinterpret_cast<jbyte*>(g_cre->tmpWideV.data()));
  env->GetByteArrayRegion(jUwY, 0, uyLen, reinterpret_cast<jbyte*>(g_cre->tmpUwY.data()));
  env->GetByteArrayRegion(jUwU, 0, uuLen, reinterpret_cast<jbyte*>(g_cre->tmpUwU.data()));
  env->GetByteArrayRegion(jUwV, 0, uvLen, reinterpret_cast<jbyte*>(g_cre->tmpUwV.data()));
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return JNI_FALSE;
  }

  const uint8_t* wy = g_cre->tmpWideY.data();
  const uint8_t* wu = g_cre->tmpWideU.data();
  const uint8_t* wv = g_cre->tmpWideV.data();
  const uint8_t* uy = g_cre->tmpUwY.data();
  const uint8_t* uu = g_cre->tmpUwU.data();
  const uint8_t* uv = g_cre->tmpUwV.data();

  auto samplePair = [&]() {
    if (g_cre->leftIsUw) {
      sampleRectifiedYuvToBgr(
          uy, uyLen, uwYStride,
          uu, uuLen,
          uv, uvLen,
          uwUvStride, uwUvPixStride, g_cre->uwW, g_cre->uwH,
          g_cre->mapLeftX, g_cre->mapLeftY, g_cre->rectLeftBgr.data());
      sampleRectifiedYuvToBgr(
          wy, wyLen, wideYStride,
          wu, wuLen,
          wv, wvLen,
          wideUvStride, wideUvPixStride, g_cre->wideW, g_cre->wideH,
          g_cre->mapRightX, g_cre->mapRightY, g_cre->rectRightBgr.data());
    } else {
      sampleRectifiedYuvToBgr(
          wy, wyLen, wideYStride,
          wu, wuLen,
          wv, wvLen,
          wideUvStride, wideUvPixStride, g_cre->wideW, g_cre->wideH,
          g_cre->mapLeftX, g_cre->mapLeftY, g_cre->rectLeftBgr.data());
      sampleRectifiedYuvToBgr(
          uy, uyLen, uwYStride,
          uu, uuLen,
          uv, uvLen,
          uwUvStride, uwUvPixStride, g_cre->uwW, g_cre->uwH,
          g_cre->mapRightX, g_cre->mapRightY, g_cre->rectRightBgr.data());
    }
  };

  samplePair();
  if (!g_cre->scaleVerified && verifyAndCalibrateUwScale(g_cre)) {
    samplePair();
  }

  const double preRectMs =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return runCreStereoOnRectifiedLocked(env, preRectMs, jOutDisp, jOutDepthM, jOutRectLeftRgb, jOutStats);
}

/**
 * Zero-copy ~0.15 ms 320x240 rectification staging on `es-proc` right before `img.close()`.
 *
 * Reads Wide YUV planes directly from Camera2 direct `ByteBuffer`s (`GetDirectBufferAddress` +
 * strict capacity bounds check) and UW YUV planes with zero 11.06 MB YUV buffer copies, writing
 * ONLY the 230 KB rectified `320x240` BGR pair (`stagedLeftBgr`, `stagedRightBgr`).
 * Uses `try_to_lock` on `g_cre_mtx` so `es-proc` never blocks if `easyscan-crestereo` is busy.
 */
extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_CreStereoRunner_nativeStageRectifiedDirect(
    JNIEnv* env, jclass,
    jobject jWideYBuf, jobject jWideUBuf, jobject jWideVBuf,
    jint wideYStride, jint wideUvStride, jint wideUvPixStride,
    jbyteArray jUwY, jbyteArray jUwU, jbyteArray jUwV,
    jint uwYStride, jint uwUvStride, jint uwUvPixStride) {
  std::unique_lock<std::mutex> lck(g_cre_mtx, std::try_to_lock);
  if (!lck.owns_lock()) return JNI_FALSE;
  if (!g_cre || !g_cre->ready || !g_cre->rectifyReady) return JNI_FALSE;
  if (!jWideYBuf || !jWideUBuf || !jWideVBuf || !jUwY || !jUwU || !jUwV) return JNI_FALSE;
  if (g_cre->wideW <= 0 || g_cre->wideH <= 0 || g_cre->uwW <= 0 || g_cre->uwH <= 0) return JNI_FALSE;
  if (wideYStride < g_cre->wideW || wideUvStride <= 0 || wideUvPixStride <= 0 ||
      uwYStride < g_cre->uwW || uwUvStride <= 0 || uwUvPixStride <= 0) {
    return JNI_FALSE;
  }

  const auto* wy = static_cast<const uint8_t*>(env->GetDirectBufferAddress(jWideYBuf));
  const auto* wu = static_cast<const uint8_t*>(env->GetDirectBufferAddress(jWideUBuf));
  const auto* wv = static_cast<const uint8_t*>(env->GetDirectBufferAddress(jWideVBuf));
  if (!wy || !wu || !wv) return JNI_FALSE;

  const jlong wyCap = env->GetDirectBufferCapacity(jWideYBuf);
  const jlong wuCap = env->GetDirectBufferCapacity(jWideUBuf);
  const jlong wvCap = env->GetDirectBufferCapacity(jWideVBuf);
  const jlong minWideY =
      static_cast<jlong>(g_cre->wideH - 1) * wideYStride + static_cast<jlong>(g_cre->wideW);
  const jlong minWideUv =
      static_cast<jlong>(std::max(0, (g_cre->wideH >> 1) - 1)) * wideUvStride +
      static_cast<jlong>(std::max(0, (g_cre->wideW >> 1) - 1)) * wideUvPixStride + 1;
  if (wyCap < minWideY || wuCap < minWideUv || wvCap < minWideUv) {
    return JNI_FALSE;
  }

  const int uyLen = env->GetArrayLength(jUwY);
  const int uuLen = env->GetArrayLength(jUwU);
  const int uvLen = env->GetArrayLength(jUwV);
  const jlong minUwY =
      static_cast<jlong>(g_cre->uwH - 1) * uwYStride + static_cast<jlong>(g_cre->uwW);
  const jlong minUwUv =
      static_cast<jlong>(std::max(0, (g_cre->uwH >> 1) - 1)) * uwUvStride +
      static_cast<jlong>(std::max(0, (g_cre->uwW >> 1) - 1)) * uwUvPixStride + 1;
  if (uyLen < minUwY || uuLen < minUwUv || uvLen < minUwUv) {
    return JNI_FALSE;
  }

  const int wyLen = static_cast<int>(std::min<jlong>(wyCap, INT_MAX));
  const int wuLen = static_cast<int>(std::min<jlong>(wuCap, INT_MAX));
  const int wvLen = static_cast<int>(std::min<jlong>(wvCap, INT_MAX));

  auto t0 = std::chrono::steady_clock::now();

  // 1. Sample Wide 320x240 directly from Camera2 HardwareBuffer / Gralloc memory (0 copies).
  uint8_t* wideDst = g_cre->leftIsUw ? g_cre->stagedRightBgr.data() : g_cre->stagedLeftBgr.data();
  const cv::Mat& wideMapX = g_cre->leftIsUw ? g_cre->mapRightX : g_cre->mapLeftX;
  const cv::Mat& wideMapY = g_cre->leftIsUw ? g_cre->mapRightY : g_cre->mapLeftY;
  sampleRectifiedYuvToBgr(
      wy, wyLen, wideYStride,
      wu, wuLen,
      wv, wvLen,
      wideUvStride, wideUvPixStride, g_cre->wideW, g_cre->wideH,
      wideMapX, wideMapY, wideDst);

  // 2. Sample UW 320x240 via non-pinning GetByteArrayRegion into thread-local buffers so ART's
  //    Concurrent Mark-Compact GC is never stalled by GetPrimitiveArrayCritical.
  uint8_t* uwDst = g_cre->leftIsUw ? g_cre->stagedLeftBgr.data() : g_cre->stagedRightBgr.data();
  const cv::Mat& uwMapX = g_cre->leftIsUw ? g_cre->mapLeftX : g_cre->mapRightX;
  const cv::Mat& uwMapY = g_cre->leftIsUw ? g_cre->mapLeftY : g_cre->mapRightY;
  if (uyLen <= 0 || uuLen <= 0 || uvLen <= 0) return JNI_FALSE;
  thread_local std::vector<uint8_t> uwYScratch, uwUScratch, uwVScratch;
  if (static_cast<int>(uwYScratch.size()) < uyLen) uwYScratch.resize(static_cast<size_t>(uyLen));
  if (static_cast<int>(uwUScratch.size()) < uuLen) uwUScratch.resize(static_cast<size_t>(uuLen));
  if (static_cast<int>(uwVScratch.size()) < uvLen) uwVScratch.resize(static_cast<size_t>(uvLen));
  env->GetByteArrayRegion(jUwY, 0, uyLen, reinterpret_cast<jbyte*>(uwYScratch.data()));
  env->GetByteArrayRegion(jUwU, 0, uuLen, reinterpret_cast<jbyte*>(uwUScratch.data()));
  env->GetByteArrayRegion(jUwV, 0, uvLen, reinterpret_cast<jbyte*>(uwVScratch.data()));
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return JNI_FALSE;
  }
  sampleRectifiedYuvToBgr(
      uwYScratch.data(), uyLen, uwYStride,
      uwUScratch.data(), uuLen,
      uwVScratch.data(), uvLen,
      uwUvStride, uwUvPixStride, g_cre->uwW, g_cre->uwH,
      uwMapX, uwMapY, uwDst);

  auto t1 = std::chrono::steady_clock::now();
  g_cre->stagedRectifyMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
  g_cre->hasStagedPair = true;
  return JNI_TRUE;
}

/**
 * Runs CREStereo TFLite/QNN inference + disparity-to-depth on `easyscan-crestereo` consuming
 * the `320x240` pair previously staged by `nativeStageRectifiedDirect` with zero YUV copies.
 */
extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_CreStereoRunner_nativeInferStaged(
    JNIEnv* env, jclass,
    jfloatArray jOutDisp, jfloatArray jOutDepthM,
    jbyteArray jOutRectLeftRgb, jdoubleArray jOutStats) {
  std::lock_guard<std::mutex> lck(g_cre_mtx);
  if (!g_cre || !g_cre->ready || !g_cre->rectifyReady || !g_cre->hasStagedPair) {
    return JNI_FALSE;
  }

  g_cre->rectLeftBgr.swap(g_cre->stagedLeftBgr);
  g_cre->rectRightBgr.swap(g_cre->stagedRightBgr);
  const double stagedRectMs = g_cre->stagedRectifyMs;
  g_cre->hasStagedPair = false;

  // One-shot uncalibrated UW HAL digital-crop scale verification runs on the background
  // easyscan-crestereo thread (never stalling 30/60 Hz es-proc). If maps were rebuilt (~1.54x),
  // skip publishing this pre-rebuild frame so the next staged frame uses the calibrated maps.
  if (!g_cre->scaleVerified && verifyAndCalibrateUwScale(g_cre)) {
    return JNI_FALSE;
  }

  return runCreStereoOnRectifiedLocked(
      env, stagedRectMs, jOutDisp, jOutDepthM, jOutRectLeftRgb, jOutStats);
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_CreStereoRunner_nativeRelease(JNIEnv*, jclass) {
  std::lock_guard<std::mutex> lck(g_cre_mtx);
  destroyEngineLocked();
}
