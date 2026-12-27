#include <jni.h>
#include <android/log.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include "raco_object_roi.h"

#include <atomic>
#include <mutex>
#include <random>
#include <sys/stat.h>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "tensorflow/lite/core/c/c_api.h"
#include "QnnTFLiteDelegate.h"

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "SPTFLITE", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "SPTFLITE", __VA_ARGS__)

namespace {
constexpr int W = 640;
constexpr int H = 480;
constexpr int WH = W * H;
constexpr int DW = 80;
constexpr int DH = 60;
constexpr int DESC_DIM = 64;
constexpr int DESC_SIZE = DH * DW * DESC_DIM;
constexpr int HM_SIZE = DH * DW;
// Unified single-pass RaCo + frozen 64-D XFeat descriptor grid constants
constexpr int RACO_SC_W = 320;
constexpr int RACO_SC_H = 240;
constexpr int RACO_SC_SIZE = RACO_SC_W * RACO_SC_H;
constexpr int RACO_AUX_W = 160;
constexpr int RACO_AUX_H = 120;
constexpr int RACO_AUX_CH = 4;
constexpr int RACO_AUX_SIZE = RACO_AUX_W * RACO_AUX_H * RACO_AUX_CH;
constexpr int RACO_BORDER = 2;
constexpr float RACO_SUBPIX_TEMP = 0.5f;
constexpr float RACO_COV_SCALE_X = 640.0f / 384.0f;
constexpr float RACO_COV_SCALE_Y = 480.0f / 288.0f;
static std::atomic<int> g_feat_cap{200};
static supervins::ObjectRoiSeqlock g_sp_user_roi;
constexpr float THRESH_PRIMARY = 0.05f;
constexpr float THRESH_TRACK_HYST = 0.030f;  // Schmitt-trigger lower bound for verified age>=2 IMU-predicted tracks
constexpr float THRESH_BOX_LOW_TEX = 0.020f; // Crisp secondary threshold inside active 3D Scan Box (avoids ISO speckles)
constexpr float THRESH_LOW_TEX = 0.008f;     // Emergency blank-wall fallback (<40 total peaks)
constexpr int NMS = 2;       // XFeat official kernel_size=5 (radius 2)
constexpr int BORDER = 4;    // margin from image edge

struct Kp {
  float x, y, s, rankS = 0.0f;
  uint8_t priorTier = 0;  // 0=fresh, 1=age1 primary prior, 2=age2..3 prior, 3=age>=4 prior
};

struct TrackPriorList640 {
  static constexpr int kMaxPriors = 200;
  int count = 0;
  float x[kMaxPriors];
  float y[kMaxPriors];
  float boost[kMaxPriors];
};
static std::mutex g_sp_track_priors_mtx;
static TrackPriorList640 g_sp_track_priors;

struct Engine {
  std::mutex mtx;
  TfLiteModel* model = nullptr;
  TfLiteInterpreter* interp = nullptr;
  TfLiteDelegate* qnn = nullptr;
  TfLiteTensor* in_img = nullptr;
  TfLiteTensor* out_scores = nullptr;   // [1, 480, 640] (legacy xfeat.tflite)
  TfLiteTensor* out_hm = nullptr;       // [1, 60, 80] (legacy xfeat.tflite)
  TfLiteTensor* out_desc = nullptr;     // [1, 60, 80, 64] NHWC
  // Unified single-pass RaCo + frozen XFeat descriptors (xfeat_raco.tflite)
  bool isUnifiedRaCo = false;
  TfLiteTensor* out_raco_score = nullptr;  // [1, 240, 320, 1]
  TfLiteTensor* out_raco_aux = nullptr;    // [1, 120, 160, 4] (rank_norm, L11_raw, L21, L22_raw)
  std::string backendName = "CPU";
  // Optional fast descriptor-only W8A16 model (xfeat_desc.tflite: 33 ops, no kp/hm heads).
  TfLiteModel* desc_model = nullptr;
  TfLiteInterpreter* desc_interp = nullptr;
  TfLiteDelegate* desc_qnn = nullptr;
  TfLiteTensor* desc_in_img = nullptr;
  const TfLiteTensor* desc_out = nullptr;
  bool desc_in_is_int16 = false;
  float desc_in_scale = 1.0f;
  int desc_in_zp = 0;
  std::string descBackendName = "OFF";
  std::vector<float> img_buf;
  std::vector<float> sc_buf;
  std::vector<float> hm_buf;
  std::vector<float> de_buf;
  std::vector<float> raco_sc_buf;
  std::vector<float> raco_aux_buf;
  // Cached previous frame keypoints + 64-D descriptors for SpTflite_run() self-test
  bool have_prev = false;
  double fx = 600, fy = 600, cx = 320, cy = 240;
  std::vector<Kp> prev_kp;
  std::vector<float> prev_desc;
  // Reusable per-frame output scratch for SpTflite_featuresCrop() (zero 60 Hz heap churn).
  std::vector<Kp> kps_scratch;
  std::vector<float> desc_scratch;
  std::vector<float> cov_scratch;
  std::vector<float> out_scratch;
};

std::string tensorName(const TfLiteTensor* t) {
  const char* n = TfLiteTensorName(t);
  return n ? std::string(n) : std::string();
}

// Exact FP64 InstanceNorm2d stats from pre-accumulated exact integer pixel sum & sum-of-squares.
inline void computeGrayNormFromSums(uint64_t sumU, uint64_t sumSqU, float& outMean, float& outInvStd) {
  constexpr double kInv255 = 1.0 / 255.0;
  constexpr double kInvN = 1.0 / (double)WH;
  const double mean = (double)sumU * (kInv255 * kInvN);
  const double meanSq = (double)sumSqU * (kInv255 * kInv255 * kInvN);
  const double var = std::max(0.0, meanSq - mean * mean);
  outMean = (float)mean;
  outInvStd = (float)(1.0 / std::sqrt(var + 1e-5));
}

// Exact FP64 InstanceNorm2d stats (NEON vectorized sum/sumSq on ARM64, histogram fallback elsewhere).
void computeGrayNormParams(const unsigned char* u, float& outMean, float& outInvStd) {
#if defined(__aarch64__)
  uint64_t totalSum = 0;
  uint64_t totalSumSq = 0;
  // Process in 256-pixel chunks (max sum = 256*255 = 65280 fits uint16x8_t cleanly).
  int i = 0;
  for (; i + 256 <= WH; i += 256) {
    uint16x8_t vSum = vdupq_n_u16(0);
    uint32x4_t vSq0 = vdupq_n_u32(0);
    uint32x4_t vSq1 = vdupq_n_u32(0);
    for (int k = 0; k < 256; k += 16) {
      const uint8x16_t p = vld1q_u8(u + i + k);
      vSum = vpadalq_u8(vSum, p);
      const uint16x8_t sqLo = vmull_u8(vget_low_u8(p), vget_low_u8(p));
      const uint16x8_t sqHi = vmull_high_u8(p, p);
      vSq0 = vpadalq_u16(vSq0, sqLo);
      vSq1 = vpadalq_u16(vSq1, sqHi);
    }
    totalSum += vaddlvq_u16(vSum);
    totalSumSq += vaddlvq_u32(vSq0) + vaddlvq_u32(vSq1);
  }
  for (; i < WH; ++i) {
    const uint32_t v = u[i];
    totalSum += v;
    totalSumSq += (uint64_t)v * v;
  }
  computeGrayNormFromSums(totalSum, totalSumSq, outMean, outInvStd);
#else
  uint32_t hist[256] = {0};
  for (int i = 0; i < WH; ++i) hist[u[i]]++;
  double sum = 0.0;
  double sumSq = 0.0;
  constexpr double kScale = 1.0 / 255.0;
  for (int v = 0; v < 256; ++v) {
    if (!hist[v]) continue;
    const double fv = v * kScale;
    const double cnt = (double)hist[v];
    sum += cnt * fv;
    sumSq += cnt * fv * fv;
  }
  const double mean = sum / (double)WH;
  const double var = std::max(0.0, sumSq / (double)WH - mean * mean);
  outMean = (float)mean;
  outInvStd = (float)(1.0 / std::sqrt(var + 1e-5));
#endif
}

// Vectorized InstanceNorm2d u8 -> f32 write: `out[i] = (u[i] / 255.0f - fMean) * invStd`.
inline void writeGrayNormFloat(const uint8_t* u, float fMean, float invStd, float* out) {
#if defined(__aarch64__)
  const float32x4_t vA = vdupq_n_f32((1.0f / 255.0f) * invStd);
  const float32x4_t vB = vdupq_n_f32(-fMean * invStd);
  int i = 0;
  for (; i + 16 <= WH; i += 16) {
    const uint8x16_t p = vld1q_u8(u + i);
    const uint16x8_t lo16 = vmovl_u8(vget_low_u8(p));
    const uint16x8_t hi16 = vmovl_high_u8(p);
    vst1q_f32(out + i + 0,  vfmaq_f32(vB, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), vA));
    vst1q_f32(out + i + 4,  vfmaq_f32(vB, vcvtq_f32_u32(vmovl_high_u16(lo16)), vA));
    vst1q_f32(out + i + 8,  vfmaq_f32(vB, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), vA));
    vst1q_f32(out + i + 12, vfmaq_f32(vB, vcvtq_f32_u32(vmovl_high_u16(hi16)), vA));
  }
  const float a = (1.0f / 255.0f) * invStd;
  const float b = -fMean * invStd;
  for (; i < WH; ++i) out[i] = (float)u[i] * a + b;
#else
  float lut[256];
  constexpr float kScale = 1.0f / 255.0f;
  for (int v = 0; v < 256; ++v) lut[v] = (v * kScale - fMean) * invStd;
  for (int i = 0; i < WH; ++i) out[i] = lut[u[i]];
#endif
}

// Convert 1-channel grayscale (W*H) or planar 3-channel RGB (3*W*H) to InstanceNorm2d-normalized float.
bool fillGrayInput(JNIEnv* env, jbyteArray grayJ, float* dstPtr, std::vector<float>& fallbackBuf) {
  jsize len = env->GetArrayLength(grayJ);
  if (len != WH && len != 3 * WH) return false;
  thread_local std::vector<uint8_t> grayScratch;
  if (static_cast<jsize>(grayScratch.size()) < len) grayScratch.resize(static_cast<size_t>(len));
  env->GetByteArrayRegion(grayJ, 0, len, reinterpret_cast<jbyte*>(grayScratch.data()));
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return false;
  }
  float* out = dstPtr ? dstPtr : fallbackBuf.data();
  const unsigned char* u = grayScratch.data();
  if (len == WH) {
    float fMean = 0.0f, invStd = 1.0f;
    computeGrayNormParams(u, fMean, invStd);
    float lut[256];
    constexpr float kScale = 1.0f / 255.0f;
    for (int v = 0; v < 256; ++v) lut[v] = (v * kScale - fMean) * invStd;
    for (int i = 0; i < WH; ++i) out[i] = lut[u[i]];
  } else {
    double sum = 0.0, sumSq = 0.0;
    constexpr float kScale = 1.0f / (3.0f * 255.0f);
    for (int i = 0; i < WH; i++) {
      const float v = static_cast<float>(u[i] + u[WH + i] + u[2 * WH + i]) * kScale;
      out[i] = v;
      sum += v;
      sumSq += (double)v * (double)v;
    }
    const double mean = sum / (double)WH;
    const double var = std::max(0.0, sumSq / (double)WH - mean * mean);
    const float fMean = (float)mean;
    const float invStd = (float)(1.0 / std::sqrt(var + 1e-5));
    for (int i = 0; i < WH; i++) out[i] = (out[i] - fMean) * invStd;
  }
  return true;
}

// Fused center-crop (`cropFrac` in [0.50..1.00]) + anti-aliased `INTER_AREA` box downsample to 640x480
// + 256-bin histogram InstanceNorm2d LUT directly into XFeat's input tensor (~0.14 ms on ARM64).
// Averages all 9 pixels per 3x3 block at 1920x1440 (3.0x shot-noise reduction at 1/500s ISO 1512;
// pixel-centered bilinear previously hit exact integer coords `3*dx + 1.0` with wx=0, wy=0,
// decimating 1-of-9 raw noisy pixels and aliasing high-ISO sensor grain into XFeat!).
struct AreaSpan {
  int start;
  int count;
  int w[8];
};

inline void buildAreaSpans(int dstN, int srcN, float roi0, float scale, AreaSpan* spans) {
  for (int d = 0; d < dstN; ++d) {
    const float a0 = std::clamp(roi0 + static_cast<float>(d) * scale, 0.0f, static_cast<float>(srcN));
    const float a1 = std::clamp(roi0 + static_cast<float>(d + 1) * scale, a0 + 1e-4f, static_cast<float>(srcN));
    const int i0 = std::clamp(static_cast<int>(std::floor(a0)), 0, srcN - 1);
    const int i1 = std::clamp(static_cast<int>(std::ceil(a1)) - 1, i0, std::min(srcN - 1, i0 + 7));
    const int cnt = i1 - i0 + 1;
    spans[d].start = i0;
    spans[d].count = cnt;
    float ov[8];
    float ovSum = 0.0f;
    for (int k = 0; k < cnt; ++k) {
      const float lo = std::max(a0, static_cast<float>(i0 + k));
      const float hi = std::min(a1, static_cast<float>(i0 + k + 1));
      ov[k] = std::max(0.0f, hi - lo);
      ovSum += ov[k];
    }
    if (ovSum <= 1e-6f) {
      spans[d].count = 1;
      spans[d].w[0] = 256;
      continue;
    }
    int wSum = 0;
    int bestK = 0;
    int bestW = -1;
    const float invSum = 256.0f / ovSum;
    for (int k = 0; k < cnt; ++k) {
      const int wk = static_cast<int>(std::lrintf(ov[k] * invSum));
      spans[d].w[k] = wk;
      wSum += wk;
      if (wk > bestW) {
        bestW = wk;
        bestK = k;
      }
    }
    spans[d].w[bestK] += (256 - wSum);
  }
}

bool fillGrayInputCrop(
    JNIEnv* env, jbyteArray graySrcJ, int srcStride, int srcW, int srcH, float cropFrac,
    float* dstPtr, std::vector<float>& fallbackBuf) {
  if (!graySrcJ || srcW < 32 || srcH < 32 || srcStride < srcW) return false;
  const int64_t reqLen = static_cast<int64_t>(srcH - 1) * static_cast<int64_t>(srcStride) + srcW;
  const jsize arrLen = env->GetArrayLength(graySrcJ);
  if (arrLen < reqLen) return false;

  thread_local std::vector<uint8_t> srcScratch;
  thread_local std::vector<uint8_t> crop640Scratch;
  if (crop640Scratch.size() != static_cast<size_t>(WH)) crop640Scratch.resize(static_cast<size_t>(WH));

  // Zero-copy direct access to Java `gray0Hi` (eliminates 2.76 MB memcpy = 165 MB/s at 60 Hz).
  // No JNI calls occur inside the critical section; released immediately on scope exit.
  void* critPtr = env->GetPrimitiveArrayCritical(graySrcJ, nullptr);
  const uint8_t* src = nullptr;
  if (critPtr != nullptr) {
    src = static_cast<const uint8_t*>(critPtr);
  } else {
    if (srcScratch.size() < static_cast<size_t>(reqLen)) srcScratch.resize(static_cast<size_t>(reqLen));
    env->GetByteArrayRegion(graySrcJ, 0, static_cast<jsize>(reqLen), reinterpret_cast<jbyte*>(srcScratch.data()));
    if (env->ExceptionCheck()) {
      env->ExceptionClear();
      return false;
    }
    src = srcScratch.data();
  }
  auto releaseCrit = [&]() {
    if (critPtr != nullptr) {
      env->ReleasePrimitiveArrayCritical(graySrcJ, critPtr, JNI_ABORT);
      critPtr = nullptr;
    }
  };

  float* out = dstPtr ? dstPtr : fallbackBuf.data();
  const float cf = std::isfinite(cropFrac) ? std::clamp(cropFrac, 0.50f, 1.0f) : 1.0f;
  bool haveFusedSums = false;
  uint64_t fusedSum = 0;
  uint64_t fusedSumSq = 0;

  if (cf >= 0.9999f && srcW == W && srcH == H) {
    if (srcStride == W) {
      float fMean = 0.0f, invStd = 1.0f;
      computeGrayNormParams(src, fMean, invStd);
      writeGrayNormFloat(src, fMean, invStd, out);
      releaseCrit();
      return true;
    }
    uint8_t* c640 = crop640Scratch.data();
    for (int y = 0; y < H; ++y) {
      std::memcpy(c640 + y * W, src + static_cast<size_t>(y) * srcStride, W);
    }
  } else if (cf >= 0.9999f && srcW == W * 3 && srcH == H * 3) {
    // Exact zero-phase 3x3 INTER_AREA box average for 1920x1440 -> 640x480 Live VIO.
    // ARM64 NEON `vld3q_u8` + `vqrdmulhq_n_s16(..., 3641)` is bit-for-bit identical to
    // `(sum * 7282 + 32768) >> 16` and fuses exact `sum`/`sumSq` in one pass (~0.18 ms).
    uint8_t* c640 = crop640Scratch.data();
    for (int dy = 0; dy < H; ++dy) {
      const uint8_t* r0 = src + static_cast<size_t>(dy * 3) * srcStride;
      const uint8_t* r1 = r0 + srcStride;
      const uint8_t* r2 = r1 + srcStride;
      uint8_t* dRow = c640 + dy * W;
      int dx = 0;
#if defined(__aarch64__)
      uint16x8_t rowSum = vdupq_n_u16(0);
      uint32x4_t rowSq0 = vdupq_n_u32(0);
      uint32x4_t rowSq1 = vdupq_n_u32(0);
      for (; dx + 16 <= W; dx += 16) {
        const uint8x16x3_t t0 = vld3q_u8(r0 + dx * 3);
        const uint8x16x3_t t1 = vld3q_u8(r1 + dx * 3);
        const uint8x16x3_t t2 = vld3q_u8(r2 + dx * 3);
        // Low 8 pixels: sum all 9 bytes in uint16x8_t (max = 9 * 255 = 2295).
        uint16x8_t sLo = vaddl_u8(vget_low_u8(t0.val[0]), vget_low_u8(t0.val[1]));
        sLo = vaddw_u8(sLo, vget_low_u8(t0.val[2]));
        sLo = vaddw_u8(sLo, vget_low_u8(t1.val[0]));
        sLo = vaddw_u8(sLo, vget_low_u8(t1.val[1]));
        sLo = vaddw_u8(sLo, vget_low_u8(t1.val[2]));
        sLo = vaddw_u8(sLo, vget_low_u8(t2.val[0]));
        sLo = vaddw_u8(sLo, vget_low_u8(t2.val[1]));
        sLo = vaddw_u8(sLo, vget_low_u8(t2.val[2]));
        // High 8 pixels:
        uint16x8_t sHi = vaddl_high_u8(t0.val[0], t0.val[1]);
        sHi = vaddw_high_u8(sHi, t0.val[2]);
        sHi = vaddw_high_u8(sHi, t1.val[0]);
        sHi = vaddw_high_u8(sHi, t1.val[1]);
        sHi = vaddw_high_u8(sHi, t1.val[2]);
        sHi = vaddw_high_u8(sHi, t2.val[0]);
        sHi = vaddw_high_u8(sHi, t2.val[1]);
        sHi = vaddw_high_u8(sHi, t2.val[2]);
        // Exact `(2 * s * 3641 + 32768) >> 16 == (s * 7282 + 32768) >> 16` for all s in [0..2295].
        const uint16x8_t qLo = vreinterpretq_u16_s16(vqrdmulhq_n_s16(vreinterpretq_s16_u16(sLo), 3641));
        const uint16x8_t qHi = vreinterpretq_u16_s16(vqrdmulhq_n_s16(vreinterpretq_s16_u16(sHi), 3641));
        const uint8x16_t packed = vcombine_u8(vmovn_u16(qLo), vmovn_u16(qHi));
        vst1q_u8(dRow + dx, packed);
        rowSum = vpadalq_u8(rowSum, packed);
        rowSq0 = vpadalq_u16(rowSq0, vmull_u8(vget_low_u8(packed), vget_low_u8(packed)));
        rowSq1 = vpadalq_u16(rowSq1, vmull_high_u8(packed, packed));
      }
      fusedSum += vaddlvq_u16(rowSum);
      fusedSumSq += vaddlvq_u32(rowSq0) + vaddlvq_u32(rowSq1);
      haveFusedSums = true;
#endif
      for (; dx < W; ++dx) {
        const int sx = dx * 3;
        const int sum =
            static_cast<int>(r0[sx]) + static_cast<int>(r0[sx + 1]) + static_cast<int>(r0[sx + 2]) +
            static_cast<int>(r1[sx]) + static_cast<int>(r1[sx + 1]) + static_cast<int>(r1[sx + 2]) +
            static_cast<int>(r2[sx]) + static_cast<int>(r2[sx + 1]) + static_cast<int>(r2[sx + 2]);
        const uint8_t v = static_cast<uint8_t>((sum * 7282 + 32768) >> 16);
        dRow[dx] = v;
        if (haveFusedSums) {
          fusedSum += v;
          fusedSumSq += (uint64_t)v * v;
        }
      }
    }
  } else if (cf >= 0.9999f && srcW == W * 2 && srcH == H * 2) {
    // Exact zero-phase 2x2 INTER_AREA box average for 1280x960 -> 640x480.
    uint8_t* c640 = crop640Scratch.data();
    for (int dy = 0; dy < H; ++dy) {
      const uint8_t* r0 = src + static_cast<size_t>(dy * 2) * srcStride;
      const uint8_t* r1 = r0 + srcStride;
      uint8_t* dRow = c640 + dy * W;
      int dx = 0;
#if defined(__aarch64__)
      uint16x8_t rowSum = vdupq_n_u16(0);
      uint32x4_t rowSq0 = vdupq_n_u32(0);
      uint32x4_t rowSq1 = vdupq_n_u32(0);
      for (; dx + 16 <= W; dx += 16) {
        const uint8x16x2_t t0 = vld2q_u8(r0 + dx * 2);
        const uint8x16x2_t t1 = vld2q_u8(r1 + dx * 2);
        uint16x8_t sLo = vaddl_u8(vget_low_u8(t0.val[0]), vget_low_u8(t0.val[1]));
        sLo = vaddw_u8(sLo, vget_low_u8(t1.val[0]));
        sLo = vaddw_u8(sLo, vget_low_u8(t1.val[1]));
        uint16x8_t sHi = vaddl_high_u8(t0.val[0], t0.val[1]);
        sHi = vaddw_high_u8(sHi, t1.val[0]);
        sHi = vaddw_high_u8(sHi, t1.val[1]);
        const uint8x16_t packed = vcombine_u8(vrshrn_n_u16(sLo, 2), vrshrn_n_u16(sHi, 2));
        vst1q_u8(dRow + dx, packed);
        rowSum = vpadalq_u8(rowSum, packed);
        rowSq0 = vpadalq_u16(rowSq0, vmull_u8(vget_low_u8(packed), vget_low_u8(packed)));
        rowSq1 = vpadalq_u16(rowSq1, vmull_high_u8(packed, packed));
      }
      fusedSum += vaddlvq_u16(rowSum);
      fusedSumSq += vaddlvq_u32(rowSq0) + vaddlvq_u32(rowSq1);
      haveFusedSums = true;
#endif
      for (; dx < W; ++dx) {
        const int sx = dx * 2;
        const int sum =
            static_cast<int>(r0[sx]) + static_cast<int>(r0[sx + 1]) +
            static_cast<int>(r1[sx]) + static_cast<int>(r1[sx + 1]);
        const uint8_t v = static_cast<uint8_t>((sum + 2) >> 2);
        dRow[dx] = v;
        if (haveFusedSums) {
          fusedSum += v;
          fusedSumSq += (uint64_t)v * v;
        }
      }
    }
  } else {
    const float roiW = static_cast<float>(srcW) * cf;
    const float roiH = static_cast<float>(srcH) * cf;
    const float roiX0 = 0.5f * (static_cast<float>(srcW) - roiW);
    const float roiY0 = 0.5f * (static_cast<float>(srcH) - roiH);
    const float fxScale = roiW / static_cast<float>(W);
    const float fyScale = roiH / static_cast<float>(H);
    uint8_t* c640 = crop640Scratch.data();

    if (fxScale >= 1.05f && fyScale >= 1.05f && fxScale <= 7.0f && fyScale <= 7.0f) {
      AreaSpan xSpans[W];
      AreaSpan ySpans[H];
      buildAreaSpans(W, srcW, roiX0, fxScale, xSpans);
      buildAreaSpans(H, srcH, roiY0, fyScale, ySpans);
      int rowAcc[W];
      for (int dy = 0; dy < H; ++dy) {
        const AreaSpan& ys = ySpans[dy];
        std::memset(rowAcc, 0, sizeof(rowAcc));
        for (int ky = 0; ky < ys.count; ++ky) {
          const int wy = ys.w[ky];
          const uint8_t* sRow = src + static_cast<size_t>(ys.start + ky) * srcStride;
          for (int dx = 0; dx < W; ++dx) {
            const AreaSpan& xs = xSpans[dx];
            const uint8_t* sp = sRow + xs.start;
            int hSum = 0;
            for (int kx = 0; kx < xs.count; ++kx) hSum += sp[kx] * xs.w[kx];
            rowAcc[dx] += hSum * wy;
          }
        }
        uint8_t* dRow = c640 + dy * W;
        for (int dx = 0; dx < W; ++dx) {
          dRow[dx] = static_cast<uint8_t>(std::clamp((rowAcc[dx] + 32768) >> 16, 0, 255));
        }
      }
    } else {
      int x0Tab[W], x1Tab[W], wxTab[W];
      for (int dx = 0; dx < W; ++dx) {
        const float sx = std::clamp(roiX0 + (static_cast<float>(dx) + 0.5f) * fxScale - 0.5f,
                                    0.0f, static_cast<float>(srcW - 1));
        const int ix = static_cast<int>(sx);
        x0Tab[dx] = ix;
        x1Tab[dx] = std::min(srcW - 1, ix + 1);
        wxTab[dx] = static_cast<int>((sx - static_cast<float>(ix)) * 256.0f + 0.5f);
      }
      for (int dy = 0; dy < H; ++dy) {
        const float sy = std::clamp(roiY0 + (static_cast<float>(dy) + 0.5f) * fyScale - 0.5f,
                                    0.0f, static_cast<float>(srcH - 1));
        const int iy = static_cast<int>(sy);
        const int iy1 = std::min(srcH - 1, iy + 1);
        const int wy = static_cast<int>((sy - static_cast<float>(iy)) * 256.0f + 0.5f);
        const int wy0 = 256 - wy;
        const uint8_t* r0 = src + static_cast<size_t>(iy) * srcStride;
        const uint8_t* r1 = src + static_cast<size_t>(iy1) * srcStride;
        uint8_t* dRow = c640 + dy * W;
        for (int dx = 0; dx < W; ++dx) {
          const int ix0 = x0Tab[dx], ix1 = x1Tab[dx];
          const int wx = wxTab[dx], wx0 = 256 - wx;
          const int top = r0[ix0] * wx0 + r0[ix1] * wx;
          const int bot = r1[ix0] * wx0 + r1[ix1] * wx;
          dRow[dx] = static_cast<uint8_t>((top * wy0 + bot * wy + 32768) >> 16);
        }
      }
    }
  }

  releaseCrit();

  const uint8_t* u = crop640Scratch.data();
  float fMean = 0.0f, invStd = 1.0f;
  if (haveFusedSums) {
    computeGrayNormFromSums(fusedSum, fusedSumSq, fMean, invStd);
  } else {
    computeGrayNormParams(u, fMean, invStd);
  }
  writeGrayNormFloat(u, fMean, invStd, out);
  return true;
}

// Direct quantized int16 InstanceNorm2d write into xfeat_desc.tflite input tensor via 256-entry LUT.
bool fillGrayInputInt16(JNIEnv* env, jbyteArray grayJ, int16_t* dst, float scale, int zp) {
  if (!dst || scale <= 0.0f) return false;
  jsize len = env->GetArrayLength(grayJ);
  if (len != WH) return false;
  thread_local std::vector<uint8_t> grayScratch16;
  if (static_cast<jsize>(grayScratch16.size()) < len) grayScratch16.resize(static_cast<size_t>(len));
  env->GetByteArrayRegion(grayJ, 0, len, reinterpret_cast<jbyte*>(grayScratch16.data()));
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return false;
  }
  const unsigned char* u = grayScratch16.data();
  float fMean = 0.0f, invStd = 1.0f;
  computeGrayNormParams(u, fMean, invStd);
  int16_t lut[256];
  const float invScale = 1.0f / scale;
  constexpr float kScale = 1.0f / 255.0f;
  for (int v = 0; v < 256; ++v) {
    const float norm = (v * kScale - fMean) * invStd;
    const int q = (int)std::lrintf(norm * invScale) + zp;
    lut[v] = (int16_t)(q < -32768 ? -32768 : (q > 32767 ? 32767 : q));
  }
  for (int i = 0; i < WH; ++i) dst[i] = lut[u[i]];
  return true;
}

// Exact FP32 L2-normalize of [60, 80, 64] raw XFeat descriptor grid (eps=1e-4 matching xfeat.tflite).
void l2NormalizeDescGrid(float* dst, const float* src) {
  constexpr int CELLS = DH * DW;
  constexpr float kEps = 1e-4f;
  for (int cell = 0; cell < CELLS; ++cell) {
    const float* s = src + (size_t)cell * DESC_DIM;
    float* d = dst + (size_t)cell * DESC_DIM;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int c = 0; c < DESC_DIM; c += 8) {
      float32x4_t v0 = vld1q_f32(s + c);
      float32x4_t v1 = vld1q_f32(s + c + 4);
      acc0 = vmlaq_f32(acc0, v0, v0);
      acc1 = vmlaq_f32(acc1, v1, v1);
    }
    const float sumSq = vaddvq_f32(vaddq_f32(acc0, acc1)) + kEps;
    const float32x4_t invN = vdupq_n_f32(1.0f / std::sqrt(sumSq));
    for (int c = 0; c < DESC_DIM; c += 8) {
      vst1q_f32(d + c, vmulq_f32(vld1q_f32(s + c), invN));
      vst1q_f32(d + c + 4, vmulq_f32(vld1q_f32(s + c + 4), invN));
    }
#else
    float sumSq = kEps;
    for (int c = 0; c < DESC_DIM; ++c) sumSq += s[c] * s[c];
    const float invN = 1.0f / std::sqrt(sumSq);
    for (int c = 0; c < DESC_DIM; ++c) d[c] = s[c] * invN;
#endif
  }
}

// Bilinear interpolation on [DH, DW] matching PyTorch InterpolateSparse2d('bilinear', align_corners=False).
inline float sampleHeatmapBilinear(const float* hm, float x, float y) {
  const float gx = 2.0f * x / (float)(W - 1) - 1.0f;
  const float gy = 2.0f * y / (float)(H - 1) - 1.0f;
  float fx = (gx + 1.0f) * 0.5f * DW - 0.5f;
  float fy = (gy + 1.0f) * 0.5f * DH - 0.5f;
  fx = std::min((float)(DW - 1), std::max(0.0f, fx));
  fy = std::min((float)(DH - 1), std::max(0.0f, fy));
  const int x0 = (int)std::floor(fx), y0 = (int)std::floor(fy);
  const int x1 = std::min(DW - 1, x0 + 1), y1 = std::min(DH - 1, y0 + 1);
  const float ax = fx - (float)x0, ay = fy - (float)y0;
  const float v00 = hm[y0 * DW + x0];
  const float v10 = hm[y0 * DW + x1];
  const float v01 = hm[y1 * DW + x0];
  const float v11 = hm[y1 * DW + x1];
  return (1.0f - ay) * ((1.0f - ax) * v00 + ax * v10) + ay * ((1.0f - ax) * v01 + ax * v11);
}

// Keys cubic kernel (a = -0.75) matching PyTorch F.grid_sample(..., mode='bicubic', align_corners=False).
inline float cubicWeight(float x) {
  constexpr float a = -0.75f;
  const float ax = std::fabs(x);
  if (ax <= 1.0f) return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
  if (ax < 2.0f) return ((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a;
  return 0.0f;
}

// Bicubic interpolation of NHWC [DH, DW, 64] dense descriptors + L2 normalization.
void sampleDescriptorBicubic(const float* descNhwc, float x, float y, float* out) {
  const float gx = 2.0f * x / (float)(W - 1) - 1.0f;
  const float gy = 2.0f * y / (float)(H - 1) - 1.0f;
  const float fx = (gx + 1.0f) * 0.5f * DW - 0.5f;
  const float fy = (gy + 1.0f) * 0.5f * DH - 0.5f;
  const int ix = (int)std::floor(fx);
  const int iy = (int)std::floor(fy);
  const float tx = fx - (float)ix;
  const float ty = fy - (float)iy;

  float wx[4], wy[4];
  for (int k = 0; k < 4; k++) {
    wx[k] = cubicWeight((float)(k - 1) - tx);
    wy[k] = cubicWeight((float)(k - 1) - ty);
  }

  float acc[DESC_DIM] = {0.f};
#if defined(__ARM_NEON) || defined(__aarch64__)
  float32x4_t vAcc[DESC_DIM / 4];
  for (int k = 0; k < DESC_DIM / 4; ++k) vAcc[k] = vdupq_n_f32(0.0f);
  for (int j = 0; j < 4; j++) {
    const int yy = iy + j - 1;
    if (yy < 0 || yy >= DH) continue;
    const float wj = wy[j];
    const float* rowPtr = descNhwc + (size_t)yy * DW * DESC_DIM;
    for (int i = 0; i < 4; i++) {
      const int xx = ix + i - 1;
      if (xx < 0 || xx >= DW) continue;
      const float w = wj * wx[i];
      const float* cell = rowPtr + (size_t)xx * DESC_DIM;
      for (int k = 0; k < DESC_DIM / 4; ++k) {
        vAcc[k] = vmlaq_n_f32(vAcc[k], vld1q_f32(cell + k * 4), w);
      }
    }
  }
  float32x4_t vNormSq = vdupq_n_f32(0.0f);
  for (int k = 0; k < DESC_DIM / 4; ++k) {
    vNormSq = vmlaq_f32(vNormSq, vAcc[k], vAcc[k]);
  }
  const float invNorm = 1.0f / (std::sqrt(vaddvq_f32(vNormSq)) + 1e-9f);
  const float32x4_t vInv = vdupq_n_f32(invNorm);
  for (int k = 0; k < DESC_DIM / 4; ++k) {
    vst1q_f32(out + k * 4, vmulq_f32(vAcc[k], vInv));
  }
#else
  for (int j = 0; j < 4; j++) {
    const int yy = iy + j - 1;
    if (yy < 0 || yy >= DH) continue;
    const float wj = wy[j];
    const float* rowPtr = descNhwc + (size_t)yy * DW * DESC_DIM;
    for (int i = 0; i < 4; i++) {
      const int xx = ix + i - 1;
      if (xx < 0 || xx >= DW) continue;
      const float w = wj * wx[i];
      const float* cell = rowPtr + (size_t)xx * DESC_DIM;
      for (int c = 0; c < DESC_DIM; c++) acc[c] += w * cell[c];
    }
  }
  double normSq = 0.0;
  for (int c = 0; c < DESC_DIM; c++) normSq += (double)acc[c] * (double)acc[c];
  const float invNorm = (float)(1.0 / (std::sqrt(normSq) + 1e-9));
  for (int c = 0; c < DESC_DIM; c++) out[c] = acc[c] * invNorm;
#endif
}

// Run XFeat NPU inference + 5x5 NMS + 3x3 sub-pixel peak fit + reliability ranking + bicubic 64-D descriptors.
// When `cropFrac < 1.0f` (e.g. 0.58 for 72° Wide-matched UW crop), crops the source image directly to
// the centered `cropFrac` FOV at full 640x480 NPU resolution and maps output keypoints back to exact
// canonical full-frame 640x480 coordinates. When uncropped (`cropFrac == 1.0f`) and `stereoRoiFrac < 0.99f`,
// applies a soft 65% stereo-overlap quota inside `stereoRoiFrac`.
bool runXFeat(
    Engine* e, int cap, std::vector<Kp>& kpsOut, std::vector<float>& descOut,
    double* inferMsOut, bool inAlreadyDirect = false, float cropFrac = 1.0f,
    float stereoRoiFrac = 1.0f) {
  auto t0 = std::chrono::steady_clock::now();
  if (!inAlreadyDirect) {
    if (TfLiteTensorCopyFromBuffer(e->in_img, e->img_buf.data(), (size_t)WH * sizeof(float)) != kTfLiteOk) return false;
  }
  if (TfLiteInterpreterInvoke(e->interp) != kTfLiteOk) return false;
  auto t1 = std::chrono::steady_clock::now();
  const double inferMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (inferMsOut) *inferMsOut = inferMs;

  // Always burst-copy QNN-HTP outputs into L2/L3-cached heap buffers before running 25-tap 5x5 NMS
  // and 16-tap bicubic interpolation (direct stencil reads on uncached ION RPC memory spike to 13.5 ms).
  if (TfLiteTensorCopyToBuffer(e->out_scores, e->sc_buf.data(), (size_t)WH * sizeof(float)) != kTfLiteOk) return false;
  if (TfLiteTensorCopyToBuffer(e->out_hm, e->hm_buf.data(), (size_t)HM_SIZE * sizeof(float)) != kTfLiteOk) return false;
  if (TfLiteTensorCopyToBuffer(e->out_desc, e->de_buf.data(), (size_t)DESC_SIZE * sizeof(float)) != kTfLiteOk) return false;
  const float* sc = e->sc_buf.data();
  const float* hm = e->hm_buf.data();
  const float* de = e->de_buf.data();

  const float cf = std::isfinite(cropFrac) ? std::clamp(cropFrac, 0.50f, 1.0f) : 1.0f;
  const bool isCropped = (cf < 0.9999f);
  const float offX640 = 0.5f * (1.0f - cf) * (float)W;
  const float offY640 = 0.5f * (1.0f - cf) * (float)H;
  auto toFullX = [&](float kx) -> float {
    return isCropped ? std::clamp(offX640 + cf * (kx + 0.5f) - 0.5f, 0.0f, (float)(W - 1)) : kx;
  };
  auto toFullY = [&](float ky) -> float {
    return isCropped ? std::clamp(offY640 + cf * (ky + 0.5f) - 0.5f, 0.0f, (float)(H - 1)) : ky;
  };

  // Snapshot IMU-predicted active track priors (`640x480` canonical coords) into an 8x8 px (`80x60`)
  // spatial hash so active Ceres/LighterGlue tracks get Schmitt-trigger hysteresis (`v > 0.030f` +
  // ranking boost) instead of flickering out on 1-frame high-ISO score dips. When cropped, transform
  // full-frame priors into exact crop-space 640x480 coordinates so hysteresis stays active.
  TrackPriorList640 priors{};
  {
    std::lock_guard<std::mutex> plk(g_sp_track_priors_mtx);
    priors = g_sp_track_priors;
  }
  if (isCropped && priors.count > 0) {
    const float invCf = 1.0f / cf;
    int dst = 0;
    for (int i = 0; i < priors.count; ++i) {
      const float pxCrop = (priors.x[i] + 0.5f - offX640) * invCf - 0.5f;
      const float pyCrop = (priors.y[i] + 0.5f - offY640) * invCf - 0.5f;
      if (pxCrop >= static_cast<float>(BORDER) && pxCrop < static_cast<float>(W - BORDER) &&
          pyCrop >= static_cast<float>(BORDER) && pyCrop < static_cast<float>(H - BORDER)) {
        priors.x[dst] = pxCrop;
        priors.y[dst] = pyCrop;
        priors.boost[dst] = priors.boost[i];
        ++dst;
      }
    }
    priors.count = dst;
  }
  int16_t priorHead[DH * DW];
  int16_t priorNext[TrackPriorList640::kMaxPriors];
  const bool havePriors = (priors.count > 0);
  if (havePriors) {
    std::fill(priorHead, priorHead + (DH * DW), static_cast<int16_t>(-1));
    for (int i = 0; i < priors.count; ++i) {
      const int cx = std::clamp(static_cast<int>(priors.x[i]) >> 3, 0, DW - 1);
      const int cy = std::clamp(static_cast<int>(priors.y[i]) >> 3, 0, DH - 1);
      const int cell = cy * DW + cx;
      priorNext[i] = priorHead[cell];
      priorHead[cell] = static_cast<int16_t>(i);
    }
  }
  // 1-to-1 winner-take-all prior matching within a 4.2 px full-frame radius (scaled by 1/cf in crop space):
  // at most ONE crisp NMS peak closest to each verified track prior gets a tie-breaker boost,
  // preventing sub-threshold ISO noise clusters while keeping `age4 >= 60` for fast Ceres solves.
  const float priorRad = isCropped ? (4.2f / cf) : 4.2f;
  const float priorRad2 = priorRad * priorRad;
  const float priorDistFullScale2 = cf * cf;
  const int priorCellSpan = isCropped ? std::max(1, static_cast<int>(std::ceil(priorRad / 8.0f))) : 1;
  int priorBoostedCnt = 0;
  int32_t priorBestIdx[TrackPriorList640::kMaxPriors];
  float priorBestScore[TrackPriorList640::kMaxPriors];
  if (havePriors) {
    std::fill(priorBestIdx, priorBestIdx + priors.count, -1);
    std::fill(priorBestScore, priorBestScore + priors.count, -1.0f);
  }

  struct RawNmsPeak {
    float x, y, v, rawScore;
  };
  std::vector<RawNmsPeak> nmsPeaks;
  nmsPeaks.reserve(1200);

  // Lossless 2-tier 5x5 NMS over cached `sc_buf`:
  //   - Pass 1 scans `v > fastFloor` (`0.030f` with track priors, `0.050f` without) using 4-wide NEON
  //     row-max skipping (`vmaxvq_f32`), covering 100% of primary & track-hysteresis keypoints.
  //   - Pass 2 (`THRESH_LOW_TEX < v <= fastFloor`) is evaluated lazily ONLY on the <1% of ultra-dark /
  //     blank frames where `primKps.size() < 40` or `inKps.size() < objQuota`.
  const float fastFloor = havePriors ? THRESH_TRACK_HYST : THRESH_PRIMARY;
  auto emitNmsPeakAt = [&](int x, int y, const float* row, const float* rowUp, const float* rowDn, float v) {
    if (row[x - 1] > v || row[x + 1] > v || rowUp[x] > v || rowDn[x] > v) return false;
    for (int dy = -NMS; dy <= NMS; dy++) {
      const float* r2 = sc + (y + dy) * W;
      for (int dx = -NMS; dx <= NMS; dx++) {
        if ((dx || dy) && r2[x + dx] > v) return false;
      }
    }
    const float sL = row[x - 1], sR = row[x + 1];
    const float sU = rowUp[x], sD = rowDn[x];
    const float denX = 2.0f * v - sL - sR;
    const float denY = 2.0f * v - sU - sD;
    const float dx = (denX > 1e-6f) ? std::clamp(0.5f * (sR - sL) / denX, -0.5f, 0.5f) : 0.0f;
    const float dy = (denY > 1e-6f) ? std::clamp(0.5f * (sD - sU) / denY, -0.5f, 0.5f) : 0.0f;
    const float sx = (float)x + dx;
    const float sy = (float)y + dy;
    const float rel = sampleHeatmapBilinear(hm, sx, sy);
    const float rawScore = v * rel;
    const int32_t peakIdx = static_cast<int32_t>(nmsPeaks.size());
    nmsPeaks.push_back(RawNmsPeak{sx, sy, v, rawScore});
    if (havePriors && v > THRESH_TRACK_HYST) {
      const int cx0 = std::max(0, (static_cast<int>(sx) >> 3) - priorCellSpan);
      const int cx1 = std::min(DW - 1, (static_cast<int>(sx) >> 3) + priorCellSpan);
      const int cy0 = std::max(0, (static_cast<int>(sy) >> 3) - priorCellSpan);
      const int cy1 = std::min(DH - 1, (static_cast<int>(sy) >> 3) + priorCellSpan);
      for (int cy = cy0; cy <= cy1; ++cy) {
        const int rowBase = cy * DW;
        for (int cx = cx0; cx <= cx1; ++cx) {
          for (int16_t pi = priorHead[rowBase + cx]; pi >= 0; pi = priorNext[pi]) {
            const float pdx = sx - priors.x[pi];
            const float pdy = sy - priors.y[pi];
            const float d2 = pdx * pdx + pdy * pdy;
            if (d2 <= priorRad2) {
              const float proxScore = rawScore * (1.0f - 0.02f * (d2 * priorDistFullScale2));
              if (proxScore > priorBestScore[pi]) {
                priorBestScore[pi] = proxScore;
                priorBestIdx[pi] = peakIdx;
              }
            }
          }
        }
      }
    }
    return true;
  };

  for (int y = BORDER; y < H - BORDER; y++) {
    const float* row = sc + y * W;
    const float* rowUp = row - W;
    const float* rowDn = row + W;
    int x = BORDER;
    while (x < W - BORDER) {
#if defined(__ARM_NEON) || defined(__aarch64__)
      if (x + 8 <= W - BORDER) {
        const float32x4_t mx8 = vmaxq_f32(vld1q_f32(row + x), vld1q_f32(row + x + 4));
        if (vmaxvq_f32(mx8) <= fastFloor) {
          x += 8;
          continue;
        }
      }
      if (x + 4 <= W - BORDER && vmaxvq_f32(vld1q_f32(row + x)) <= fastFloor) {
        x += 4;
        continue;
      }
#endif
      const float v = row[x];
      if (v > fastFloor) {
        emitNmsPeakAt(x, y, row, rowUp, rowDn, v);
      }
      ++x;
    }
  }

  std::vector<float> peakBoost(nmsPeaks.size(), 1.0f);
  std::vector<uint8_t> peakTier(nmsPeaks.size(), 0);
  if (havePriors) {
    for (int i = 0; i < priors.count; ++i) {
      const int32_t idx = priorBestIdx[i];
      if (idx >= 0 && static_cast<size_t>(idx) < peakBoost.size()) {
        if (priors.boost[i] > peakBoost[idx]) {
          if (peakBoost[idx] <= 1.0f) ++priorBoostedCnt;
          peakBoost[idx] = priors.boost[i];
          const uint8_t tier = (priors.boost[i] >= 1.40f) ? 3 : ((priors.boost[i] >= 1.20f) ? 2 : 1);
          if (tier > peakTier[idx]) peakTier[idx] = tier;
        }
      }
    }
  }

  std::vector<Kp> primKps;
  std::vector<Kp> boxLowTexCands;
  primKps.reserve(nmsPeaks.size());
  for (size_t idx = 0; idx < nmsPeaks.size(); ++idx) {
    const RawNmsPeak& p = nmsPeaks[idx];
    const float boost = peakBoost[idx];
    const uint8_t tier = peakTier[idx];
    const bool isVerifiedPrior = (tier >= 2 && p.v > THRESH_TRACK_HYST);
    const bool isAge1Prior = (tier == 1 && p.v > THRESH_PRIMARY);
    if (p.v > THRESH_PRIMARY || isVerifiedPrior) {
      const uint8_t effTier = isVerifiedPrior ? tier : (isAge1Prior ? 1 : 0);
      primKps.push_back(Kp{p.x, p.y, p.rawScore, p.rawScore * boost, effTier});
    } else if (p.v > THRESH_BOX_LOW_TEX) {
      boxLowTexCands.push_back(Kp{p.x, p.y, p.rawScore, p.rawScore, 0});
    }
  }

  // Fast bounding-box-clipped secondary NMS scan:
  //  - For active 3D Scan Box refill, only scans the ROI's crop-space bounding box down to
  //    THRESH_BOX_LOW_TEX (0.020) — ~5-10x faster than scanning all 307k pixels to 0.005 ISO noise!
  //  - Full-frame THRESH_LOW_TEX (0.008) only runs on the <1% emergency frames with < 40 peaks total.
  auto scanLowTexRegion = [&](int minX, int maxX, int minY, int maxY, float minV, float maxV, std::vector<Kp>& dst) {
    const int y0 = std::clamp(minY, BORDER, H - BORDER - 1);
    const int y1 = std::clamp(maxY, BORDER, H - BORDER);
    const int x0 = std::clamp(minX, BORDER, W - BORDER - 1);
    const int x1 = std::clamp(maxX, BORDER, W - BORDER);
    for (int y = y0; y < y1; y++) {
      const float* row = sc + y * W;
      const float* rowUp = row - W;
      const float* rowDn = row + W;
      int x = x0;
      while (x < x1) {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (x + 8 <= x1) {
          const float32x4_t mx8 = vmaxq_f32(vld1q_f32(row + x), vld1q_f32(row + x + 4));
          if (vmaxvq_f32(mx8) <= minV) {
            x += 8;
            continue;
          }
        }
        if (x + 4 <= x1 && vmaxvq_f32(vld1q_f32(row + x)) <= minV) {
          x += 4;
          continue;
        }
#endif
        const float v = row[x];
        if (v > minV && v <= maxV) {
          if (row[x - 1] <= v && row[x + 1] <= v && rowUp[x] <= v && rowDn[x] <= v) {
            bool mx = true;
            for (int dy = -NMS; dy <= NMS && mx; dy++) {
              const float* r2 = sc + (y + dy) * W;
              for (int dx = -NMS; dx <= NMS && mx; dx++) {
                if ((dx || dy) && r2[x + dx] > v) mx = false;
              }
            }
            if (mx) {
              const float sL = row[x - 1], sR = row[x + 1];
              const float sU = rowUp[x], sD = rowDn[x];
              const float denX = 2.0f * v - sL - sR;
              const float denY = 2.0f * v - sU - sD;
              const float dx = (denX > 1e-6f) ? std::clamp(0.5f * (sR - sL) / denX, -0.5f, 0.5f) : 0.0f;
              const float dy = (denY > 1e-6f) ? std::clamp(0.5f * (sD - sU) / denY, -0.5f, 0.5f) : 0.0f;
              const float sx = (float)x + dx;
              const float sy = (float)y + dy;
              const float rawScore = v * sampleHeatmapBilinear(hm, sx, sy);
              dst.push_back(Kp{sx, sy, rawScore, rawScore, 0});
            }
          }
        }
        ++x;
      }
    }
  };

  supervins::ObjectRoi2D roi = g_sp_user_roi.read();
  bool roiValid = roi.validForQuota((float)W, (float)H);
  const float sFrac = std::isfinite(stereoRoiFrac) ? std::clamp(stereoRoiFrac, 0.50f, 1.0f) : 1.0f;
  if (!roiValid && !isCropped && sFrac < 0.99f) {
    // Soft UW <-> Wide stereo-overlap ROI (65% inside Wide overlap for ~100+ instant stereo depths,
    // 35% across outer 120° UW periphery for wide-angle parallax and 350+ px loop-closure span).
    roi.active = true;
    roi.userExplicit = false;
    roi.is3DBox = false;
    roi.quota = 0.65f;
    roi.x0 = 0.5f * (1.0f - sFrac) * (float)W;
    roi.y0 = 0.5f * (1.0f - sFrac) * (float)H;
    roi.x1 = (float)W - roi.x0;
    roi.y1 = (float)H - roi.y0;
    roiValid = roi.validForQuota((float)W, (float)H);
  }
  const float roiQuota = std::clamp(roi.quota, 0.10f, 0.95f);

  // Rank comparator: prior-matched tracked peaks ALWAYS sort ahead of fresh detections (higher
  // track-age tier first, then higher XFeat score), eliminating Top-200 eviction of active tracks
  // while keeping 100% genuine neural XFeat NMS peaks (zero KLT!).
  auto priorAwareCmp = [](const Kp& a, const Kp& b) {
    if (a.priorTier != b.priorTier) return a.priorTier > b.priorTier;
    return a.rankS > b.rankS;
  };
  // Spatial minimum-distance deduplication in canonical 640x480 coordinates (matching RaCo &
  // SuperVinsFrontend): eliminates < 4.5-6 px duplicate clumps sitting in the same 8x8 XFeat
  // descriptor cell that previously stole ~60/200 slots and split LighterGlue Sinkhorn scores.
  // Because prior-matched tracks are added first in age-tier order, active tracks never flip
  // score order against nearby fresh corners!
  constexpr float kPriorMinDistFull2 = 3.5f * 3.5f;   // 3.5 px canonical (~6.0 px at crop=0.58)
  constexpr float kBoxMinDistFull2 = 4.5f * 4.5f;     // 4.5 px canonical (~7.8 px at crop=0.58, ~1 desc cell)
  constexpr float kFreshMinDistFull2 = 6.0f * 6.0f;   // 6.0 px canonical (~10.3 px at crop=0.58, >1 desc cell)

  std::vector<Kp> selected;
  selected.reserve((size_t)cap);
  std::vector<float> selFullX;
  std::vector<float> selFullY;
  selFullX.reserve((size_t)cap);
  selFullY.reserve((size_t)cap);
  int priorsKeptCnt = 0;

  auto tryAppendDedup = [&](const Kp& k, float minDistFull2) -> bool {
    if ((int)selected.size() >= cap) return false;
    const float fx = toFullX(k.x);
    const float fy = toFullY(k.y);
    for (size_t j = 0; j < selFullX.size(); ++j) {
      const float dx = fx - selFullX[j];
      const float dy = fy - selFullY[j];
      if (dx * dx + dy * dy < minDistFull2) return false;
    }
    selected.push_back(k);
    selFullX.push_back(fx);
    selFullY.push_back(fy);
    if (k.priorTier > 0) ++priorsKeptCnt;
    return true;
  };

  if (!roiValid) {
    if (primKps.size() < 40) {
      if (fastFloor > THRESH_LOW_TEX) {
        scanLowTexRegion(BORDER, W - BORDER, BORDER, H - BORDER, THRESH_LOW_TEX, fastFloor, boxLowTexCands);
      }
      primKps.insert(primKps.end(), boxLowTexCands.begin(), boxLowTexCands.end());
      boxLowTexCands.clear();
    }
    std::sort(primKps.begin(), primKps.end(), priorAwareCmp);
    for (const auto& k : primKps) {
      if ((int)selected.size() >= cap) break;
      const float d2 = (k.priorTier > 0) ? kPriorMinDistFull2 : kFreshMinDistFull2;
      tryAppendDedup(k, d2);
    }
    // If strict 6 px dedup left spare slots on a dense-clutter scene, top up with 4 px spacing.
    if ((int)selected.size() < cap) {
      for (const auto& k : primKps) {
        if ((int)selected.size() >= cap) break;
        if (k.priorTier > 0) continue;
        tryAppendDedup(k, kBoxMinDistFull2);
      }
    }
    kpsOut = std::move(selected);
  } else {
    const bool explicitGate = roi.is3DBox || roi.userExplicit;
    const int objQuota = std::max(1, std::min(cap, (int)std::ceil(cap * roiQuota)));
    const bool lowPrimary = (primKps.size() < 40);
    std::vector<Kp> inPrior, inFresh, outPrior, outFresh;
    inPrior.reserve(primKps.size() / 2);
    inFresh.reserve(primKps.size() / 2);
    outPrior.reserve(primKps.size() / 2);
    outFresh.reserve(primKps.size() / 2);
    for (const auto& k : primKps) {
      const bool inside = roi.contains(toFullX(k.x), toFullY(k.y));
      if (inside) {
        if (k.priorTier > 0) inPrior.push_back(k); else inFresh.push_back(k);
      } else {
        if (k.priorTier > 0) outPrior.push_back(k); else outFresh.push_back(k);
      }
    }
    primKps.clear();

    // Only pull bounded low-tex peaks inside the ROI bounding box when primary peaks inside ROI
    // cannot fill objQuota (or full-frame emergency when total primary < 40).
    if (lowPrimary) {
      if (fastFloor > THRESH_LOW_TEX) {
        scanLowTexRegion(BORDER, W - BORDER, BORDER, H - BORDER, THRESH_LOW_TEX, fastFloor, boxLowTexCands);
      }
      for (const auto& k : boxLowTexCands) {
        if (roi.contains(toFullX(k.x), toFullY(k.y))) inFresh.push_back(k);
        else outFresh.push_back(k);
      }
      boxLowTexCands.clear();
    } else if ((int)(inPrior.size() + inFresh.size()) < objQuota) {
      if (fastFloor > THRESH_BOX_LOW_TEX) {
        const float invCf = isCropped ? (1.0f / cf) : 1.0f;
        const int rx0 = isCropped ? static_cast<int>(std::floor((roi.x0 + 0.5f - offX640) * invCf)) : static_cast<int>(std::floor(roi.x0));
        const int rx1 = isCropped ? static_cast<int>(std::ceil((roi.x1 + 0.5f - offX640) * invCf)) : static_cast<int>(std::ceil(roi.x1));
        const int ry0 = isCropped ? static_cast<int>(std::floor((roi.y0 + 0.5f - offY640) * invCf)) : static_cast<int>(std::floor(roi.y0));
        const int ry1 = isCropped ? static_cast<int>(std::ceil((roi.y1 + 0.5f - offY640) * invCf)) : static_cast<int>(std::ceil(roi.y1));
        scanLowTexRegion(rx0, rx1, ry0, ry1, THRESH_BOX_LOW_TEX, fastFloor, boxLowTexCands);
      }
      for (const auto& k : boxLowTexCands) {
        if (roi.contains(toFullX(k.x), toFullY(k.y))) inFresh.push_back(k);
      }
      boxLowTexCands.clear();
    }

    std::sort(inPrior.begin(), inPrior.end(), priorAwareCmp);
    std::sort(inFresh.begin(), inFresh.end(), priorAwareCmp);
    std::sort(outPrior.begin(), outPrior.end(), priorAwareCmp);
    std::sort(outFresh.begin(), outFresh.end(), priorAwareCmp);

    const float inFreshDist2 = explicitGate ? kBoxMinDistFull2 : kFreshMinDistFull2;
    int objPicked = 0;

    // Pass 1A: Guaranteed reservation of continuing active tracks INSIDE the ROI.
    for (const auto& k : inPrior) {
      if (objPicked >= objQuota || (int)selected.size() >= cap) break;
      if (tryAppendDedup(k, kPriorMinDistFull2)) ++objPicked;
    }
    // Pass 1B: Fill remaining inside-ROI quota with deduped fresh primary corners.
    for (const auto& k : inFresh) {
      if (objPicked >= objQuota || (int)selected.size() >= cap) break;
      if (tryAppendDedup(k, inFreshDist2)) ++objPicked;
    }

    // Compute outside-ROI budget (mirrors raco_object_roi.h: keep >= 160 total VIO floor even on small boxes).
    int maxOut = std::max(0, cap - objPicked);
    if (explicitGate && objPicked >= 20) {
      const int byRatio = (int)std::ceil((double)objPicked * (1.0 - (double)roiQuota) / (double)roiQuota);
      const int floorOut = std::max(0, 160 - objPicked);
      maxOut = std::min(maxOut, std::max(byRatio, floorOut));
    }

    // Pass 2A: Guaranteed reservation of continuing active tracks OUTSIDE the ROI (keeps wide-FOV
    // rotational anchors & multi-frame Ceres constraints alive instead of churning every frame).
    int outPicked = 0;
    for (const auto& k : outPrior) {
      if (outPicked >= maxOut || (int)selected.size() >= cap) break;
      if (tryAppendDedup(k, kPriorMinDistFull2)) ++outPicked;
    }

    // Pass 2B: Spread remaining outside-ROI fresh corners across a 4x3 grid (just like RaCo)
    // so background points give full wide-FOV rotational leverage instead of clumping on one corner.
    if (outPicked < maxOut && !outFresh.empty() && (int)selected.size() < cap) {
      constexpr int kGridC = 4;
      constexpr int kGridR = 3;
      constexpr int kCells = kGridC * kGridR;
      std::vector<size_t> cellLists[kCells];
      for (size_t i = 0; i < outFresh.size(); ++i) {
        const float fx = toFullX(outFresh[i].x);
        const float fy = toFullY(outFresh[i].y);
        const int gx = std::clamp((int)(fx * (float)kGridC / (float)W), 0, kGridC - 1);
        const int gy = std::clamp((int)(fy * (float)kGridR / (float)H), 0, kGridR - 1);
        cellLists[gy * kGridC + gx].push_back(i);
      }
      size_t cursor[kCells] = {};
      bool progressed = true;
      while (outPicked < maxOut && (int)selected.size() < cap && progressed) {
        progressed = false;
        for (int c = 0; c < kCells && outPicked < maxOut && (int)selected.size() < cap; ++c) {
          while (cursor[c] < cellLists[c].size()) {
            const size_t idx = cellLists[c][cursor[c]++];
            if (tryAppendDedup(outFresh[idx], kFreshMinDistFull2)) {
              ++outPicked;
              progressed = true;
              break;
            }
          }
        }
      }
    }

    // Pass 3: If soft ROI (or sparse outside) left unused capacity up to cap, top up cleanly.
    if (!explicitGate && (int)selected.size() < cap) {
      for (const auto& k : inFresh) {
        if ((int)selected.size() >= cap) break;
        tryAppendDedup(k, kFreshMinDistFull2);
      }
      for (const auto& k : outFresh) {
        if ((int)selected.size() >= cap) break;
        tryAppendDedup(k, kBoxMinDistFull2);
      }
    }
    kpsOut = std::move(selected);
  }

  descOut.resize(kpsOut.size() * DESC_DIM);
  for (size_t i = 0; i < kpsOut.size(); i++) {
    sampleDescriptorBicubic(de, kpsOut[i].x, kpsOut[i].y, descOut.data() + i * DESC_DIM);
    if (isCropped) {
      kpsOut[i].x = toFullX(kpsOut[i].x);
      kpsOut[i].y = toFullY(kpsOut[i].y);
    }
  }
  auto t2 = std::chrono::steady_clock::now();
  static int s_log_cnt = 0;
  if (++s_log_cnt % 60 == 1) {
    const double postMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
    LOG("XFeat [%s crop=%.2f stRoi=%.2f priors=%d/%d/%d] infer=%.2fms post=%.2fms kp=%zu",
        e->backendName.c_str(), cf, sFrac, priorsKeptCnt, priorBoostedCnt, priors.count, inferMs, postMs, kpsOut.size());
  }
  return true;
}

inline float racoSoftplusStable(float x) {
  return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

inline float sampleRacoAuxBilinear(const float* aux, int ch, bool applySoftplus, float x640, float y640) {
  const float cx = std::clamp((x640 + 0.5f) * ((float)RACO_AUX_W / (float)W) - 0.5f, 0.0f, (float)(RACO_AUX_W - 1));
  const float cy = std::clamp((y640 + 0.5f) * ((float)RACO_AUX_H / (float)H) - 0.5f, 0.0f, (float)(RACO_AUX_H - 1));
  const int x0 = static_cast<int>(std::floor(cx));
  const int y0 = static_cast<int>(std::floor(cy));
  const int x1 = std::min(RACO_AUX_W - 1, x0 + 1);
  const int y1 = std::min(RACO_AUX_H - 1, y0 + 1);
  const float ax = cx - (float)x0;
  const float ay = cy - (float)y0;
  auto at = [&](int px, int py) -> float {
    const float v = aux[((size_t)py * RACO_AUX_W + px) * RACO_AUX_CH + ch];
    return applySoftplus ? racoSoftplusStable(v) : v;
  };
  const float v00 = at(x0, y0);
  const float v10 = at(x1, y0);
  const float v01 = at(x0, y1);
  const float v11 = at(x1, y1);
  return (1.0f - ay) * ((1.0f - ax) * v00 + ax * v10) + ay * ((1.0f - ax) * v01 + ax * v11);
}

// Single-pass Unified RaCo + frozen 64-D XFeat descriptors (xfeat_raco.tflite):
//   - Zero XFeat detector: 100% distilled RaCo dense 240x320 score peaks, learned 3D-stability rank,
//     and learned 2x2 anisotropic Cholesky covariance ellipses, paired with bit-exact 64-D LighterGlue
//     descriptors in ONE ~4.5 ms Hexagon HTP FP16 invoke + < 0.5 ms C++ postprocessing!
//   - Sub-pixel 3x3 softmax (T=0.5) and 2x2 softplus covariance run ONLY on the final <= cap keypoints.
bool runUnifiedRaCo(
    Engine* e, int cap,
    std::vector<Kp>& kpsOut, std::vector<float>& descOut, std::vector<float>& covOut,
    double* outInferMs = nullptr, bool directInputWritten = false,
    float cropFrac = 1.0f, float stereoRoiFrac = 1.0f) {
  auto t0 = std::chrono::steady_clock::now();
  if (!directInputWritten) {
    if (TfLiteTensorCopyFromBuffer(e->in_img, e->img_buf.data(), (size_t)WH * sizeof(float)) != kTfLiteOk) return false;
  }
  if (TfLiteInterpreterInvoke(e->interp) != kTfLiteOk) return false;
  auto t1 = std::chrono::steady_clock::now();
  const double inferMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (outInferMs) *outInferMs = inferMs;

  const float* sc = static_cast<const float*>(TfLiteTensorData(e->out_raco_score));
  if (!sc) {
    if (TfLiteTensorCopyToBuffer(e->out_raco_score, e->raco_sc_buf.data(), (size_t)RACO_SC_SIZE * sizeof(float)) != kTfLiteOk) return false;
    sc = e->raco_sc_buf.data();
  }
  const float* aux = static_cast<const float*>(TfLiteTensorData(e->out_raco_aux));
  if (!aux) {
    if (TfLiteTensorCopyToBuffer(e->out_raco_aux, e->raco_aux_buf.data(), (size_t)RACO_AUX_SIZE * sizeof(float)) != kTfLiteOk) return false;
    aux = e->raco_aux_buf.data();
  }
  const float* de = static_cast<const float*>(TfLiteTensorData(e->out_desc));
  if (!de) {
    if (TfLiteTensorCopyToBuffer(e->out_desc, e->de_buf.data(), (size_t)DESC_SIZE * sizeof(float)) != kTfLiteOk) return false;
    de = e->de_buf.data();
  }

  const float cf = std::isfinite(cropFrac) ? std::clamp(cropFrac, 0.50f, 1.0f) : 1.0f;
  const bool isCropped = (cf < 0.9999f);
  const float offX640 = 0.5f * (1.0f - cf) * (float)W;
  const float offY640 = 0.5f * (1.0f - cf) * (float)H;
  auto toFullX = [&](float cx) -> float {
    return isCropped ? std::clamp(offX640 + cf * (cx + 0.5f) - 0.5f, 0.0f, (float)(W - 1)) : cx;
  };
  auto toFullY = [&](float cy) -> float {
    return isCropped ? std::clamp(offY640 + cf * (cy + 0.5f) - 0.5f, 0.0f, (float)(H - 1)) : cy;
  };

  // Snapshot active IMU-predicted VIO track priors in crop-space 640x480 for zero-KLT track persistence.
  TrackPriorList640 priors;
  {
    std::lock_guard<std::mutex> plk(g_sp_track_priors_mtx);
    priors = g_sp_track_priors;
  }
  if (isCropped && priors.count > 0) {
    int w = 0;
    const float invCf = 1.0f / cf;
    for (int i = 0; i < priors.count; ++i) {
      const float cx = (priors.x[i] + 0.5f - offX640) * invCf - 0.5f;
      const float cy = (priors.y[i] + 0.5f - offY640) * invCf - 0.5f;
      if (cx >= 4.0f && cx < (float)(W - 4) && cy >= 4.0f && cy < (float)(H - 4)) {
        priors.x[w] = cx;
        priors.y[w] = cy;
        priors.boost[w] = priors.boost[i];
        ++w;
      }
    }
    priors.count = w;
  }
  const bool havePriors = (priors.count > 0);
  int16_t priorHead[DW * DH];
  int16_t priorNext[TrackPriorList640::kMaxPriors];
  int32_t priorBestIdx[TrackPriorList640::kMaxPriors];
  float priorBestScore[TrackPriorList640::kMaxPriors];
  const float priorRadCrop = isCropped ? std::min(16.0f, 3.5f / cf) : 3.5f;
  const float priorRad2 = priorRadCrop * priorRadCrop;
  const int priorCellSpan = std::max(1, static_cast<int>(std::ceil(priorRadCrop / 8.0f)));
  if (havePriors) {
    std::memset(priorHead, -1, sizeof(priorHead));
    for (int i = 0; i < priors.count; ++i) {
      const int gx = std::clamp(static_cast<int>(priors.x[i]) >> 3, 0, DW - 1);
      const int gy = std::clamp(static_cast<int>(priors.y[i]) >> 3, 0, DH - 1);
      const int cell = gy * DW + gx;
      priorNext[i] = priorHead[cell];
      priorHead[cell] = static_cast<int16_t>(i);
      priorBestIdx[i] = -1;
      priorBestScore[i] = -1e30f;
    }
  }

  // Pass 1: Fast unrolled 3x3 NMS with horizontal early-skip over 240x320 score map (zero exp/softplus!).
  // Empirically calibrated floor (kMinRawScore = 0.0f): flat/gradient frames peak at <= -0.22 while
  // real Fold5 scenes peak at +2.3..+5.5 (and eliminates negative-logit non-peaks from top-200).
  constexpr float kMinRawScore = 0.0f;
  struct RaCoPeak {
    int gx, gy;
    float x640, y640;
    float rawScore;
    float rank;
    uint8_t priorTier;
  };
  std::vector<RaCoPeak> peaks;
  peaks.reserve(2500);
  for (int y = RACO_BORDER; y < RACO_SC_H - RACO_BORDER; ++y) {
    const float* rPrev = sc + (size_t)(y - 1) * RACO_SC_W;
    const float* rCurr = rPrev + RACO_SC_W;
    const float* rNext = rCurr + RACO_SC_W;
    for (int x = RACO_BORDER; x < RACO_SC_W - RACO_BORDER; ++x) {
      const float v = rCurr[x];
      if (v < kMinRawScore) continue;
      const float rVal = rCurr[x + 1];
      if (v < rVal) continue;
      const float lVal = rCurr[x - 1];
      if (v >= lVal &&
          v >= rPrev[x - 1] && v >= rPrev[x] && v >= rPrev[x + 1] &&
          v >= rNext[x - 1] && v >= rNext[x] && v >= rNext[x + 1]) {
        if (v > lVal || v > rVal ||
            v > rPrev[x - 1] || v > rPrev[x] || v > rPrev[x + 1] ||
            v > rNext[x - 1] || v > rNext[x] || v > rNext[x + 1]) {
          const float x640 = ((float)x + 0.5f) * 2.0f - 0.5f;
          const float y640 = ((float)y + 0.5f) * 2.0f - 0.5f;
          peaks.push_back(RaCoPeak{x, y, x640, y640, v, 0.0f, 0});
        }
      }
      if (v > rVal) ++x;
    }
  }

  supervins::ObjectRoi2D roi = g_sp_user_roi.read();
  bool roiValid = roi.validForQuota((float)W, (float)H);
  const float sFrac = std::isfinite(stereoRoiFrac) ? std::clamp(stereoRoiFrac, 0.50f, 1.0f) : 1.0f;
  if (!roiValid && !isCropped && sFrac < 0.99f) {
    roi.active = true;
    roi.userExplicit = false;
    roi.is3DBox = false;
    roi.quota = 0.65f;
    roi.x0 = 0.5f * (1.0f - sFrac) * (float)W;
    roi.y0 = 0.5f * (1.0f - sFrac) * (float)H;
    roi.x1 = (float)W - roi.x0;
    roi.y1 = (float)H - roi.y0;
    roiValid = roi.validForQuota((float)W, (float)H);
  }
  const float roiQuota = std::clamp(roi.quota, 0.10f, 0.95f);

  // Cap raw peaks to 2048 (preserving ROI headroom when 3D Scan Box is active).
  constexpr int kCandCap = 2048;
  if ((int)peaks.size() > kCandCap) {
    if (roiValid) {
      std::vector<RaCoPeak> inside, outside;
      inside.reserve(peaks.size() / 2);
      outside.reserve(peaks.size());
      for (const auto& p : peaks) {
        if (roi.contains(toFullX(p.x640), toFullY(p.y640))) inside.push_back(p);
        else outside.push_back(p);
      }
      const int wantIn = std::min((int)inside.size(),
          std::max(1, (int)std::ceil(kCandCap * std::clamp(roiQuota, 0.35f, 0.95f))));
      if ((int)inside.size() > wantIn) {
        std::nth_element(inside.begin(), inside.begin() + wantIn, inside.end(),
                         [](const RaCoPeak& a, const RaCoPeak& b) { return a.rawScore > b.rawScore; });
        inside.resize((size_t)wantIn);
      }
      const int wantOut = std::min((int)outside.size(), std::max(0, kCandCap - (int)inside.size()));
      if ((int)outside.size() > wantOut) {
        std::nth_element(outside.begin(), outside.begin() + wantOut, outside.end(),
                         [](const RaCoPeak& a, const RaCoPeak& b) { return a.rawScore > b.rawScore; });
        outside.resize((size_t)wantOut);
      }
      peaks = std::move(inside);
      peaks.insert(peaks.end(), outside.begin(), outside.end());
    } else {
      std::nth_element(peaks.begin(), peaks.begin() + kCandCap, peaks.end(),
                       [](const RaCoPeak& a, const RaCoPeak& b) { return a.rawScore > b.rawScore; });
      peaks.resize(kCandCap);
    }
  }

  // Pass 2: Sample learned RaCo rank (ch 0), match active track priors by learned 3D stability rank
  // (+ mild score & distance tie-break), and gate out pure dark/blank-wall ISO noise peaks.
  // Empirically calibrated on Fold5: pure ISO noise has rank med ~0.42 while even 12%-darkened
  // real scenes have top-200 min rank >= 0.93 (normal scenes med 1.75-1.98).
  constexpr float kMinPriorRank = 0.30f;
  constexpr float kMinFreshRank = 0.52f;
  for (size_t idx = 0; idx < peaks.size(); ++idx) {
    auto& p = peaks[idx];
    p.rank = sampleRacoAuxBilinear(aux, 0, false, p.x640, p.y640);
    if (havePriors && p.rank >= kMinPriorRank) {
      const int cx0 = std::max(0, (static_cast<int>(p.x640) >> 3) - priorCellSpan);
      const int cx1 = std::min(DW - 1, (static_cast<int>(p.x640) >> 3) + priorCellSpan);
      const int cy0 = std::max(0, (static_cast<int>(p.y640) >> 3) - priorCellSpan);
      const int cy1 = std::min(DH - 1, (static_cast<int>(p.y640) >> 3) + priorCellSpan);
      for (int cy = cy0; cy <= cy1; ++cy) {
        const int rowBase = cy * DW;
        for (int cx = cx0; cx <= cx1; ++cx) {
          for (int16_t pi = priorHead[rowBase + cx]; pi >= 0; pi = priorNext[pi]) {
            const float pdx = p.x640 - priors.x[pi];
            const float pdy = p.y640 - priors.y[pi];
            const float d2 = pdx * pdx + pdy * pdy;
            if (d2 <= priorRad2) {
              const float proxScore = p.rank + 0.15f * p.rawScore - 0.10f * std::sqrt(d2);
              if (proxScore > priorBestScore[pi]) {
                priorBestScore[pi] = proxScore;
                priorBestIdx[pi] = static_cast<int32_t>(idx);
              }
            }
          }
        }
      }
    }
  }

  int priorBoostedCnt = 0;
  if (havePriors) {
    for (int i = 0; i < priors.count; ++i) {
      const int32_t idx = priorBestIdx[i];
      if (idx >= 0 && static_cast<size_t>(idx) < peaks.size()) {
        const uint8_t tier = (priors.boost[i] >= 1.40f) ? 3 : ((priors.boost[i] >= 1.20f) ? 2 : 1);
        if (peaks[idx].priorTier == 0) ++priorBoostedCnt;
        if (tier > peaks[idx].priorTier) peaks[idx].priorTier = tier;
      }
    }
  }

  // Drop low-repeatability sensor-noise peaks before top-200 selection so pitch-black/blank frames
  // never hallucinate 200 bogus tracks into LighterGlue/SuperVINS.
  peaks.erase(
      std::remove_if(peaks.begin(), peaks.end(), [&](const RaCoPeak& p) {
        return (p.priorTier > 0) ? (p.rank < kMinPriorRank) : (p.rank < kMinFreshRank);
      }),
      peaks.end());

  auto peakCmp = [](const RaCoPeak& a, const RaCoPeak& b) {
    if (a.priorTier != b.priorTier) return a.priorTier > b.priorTier;
    return a.rank > b.rank;
  };
  constexpr float kPriorMinDistFull2 = 3.5f * 3.5f;
  constexpr float kBoxMinDistFull2 = 4.5f * 4.5f;
  constexpr float kFreshMinDistFull2 = 6.0f * 6.0f;

  std::vector<RaCoPeak> selected;
  selected.reserve((size_t)cap);
  std::vector<float> selFullX, selFullY;
  selFullX.reserve((size_t)cap);
  selFullY.reserve((size_t)cap);
  int priorsKeptCnt = 0;

  auto tryAppend = [&](const RaCoPeak& p, float minDistFull2) -> bool {
    if ((int)selected.size() >= cap) return false;
    const float fx = toFullX(p.x640);
    const float fy = toFullY(p.y640);
    for (size_t j = 0; j < selFullX.size(); ++j) {
      const float dx = fx - selFullX[j];
      const float dy = fy - selFullY[j];
      if (dx * dx + dy * dy < minDistFull2) return false;
    }
    selected.push_back(p);
    selFullX.push_back(fx);
    selFullY.push_back(fy);
    if (p.priorTier > 0) ++priorsKeptCnt;
    return true;
  };

  if (!roiValid) {
    std::sort(peaks.begin(), peaks.end(), peakCmp);
    for (const auto& p : peaks) {
      if ((int)selected.size() >= cap) break;
      tryAppend(p, (p.priorTier > 0) ? kPriorMinDistFull2 : kFreshMinDistFull2);
    }
    if ((int)selected.size() < cap) {
      for (const auto& p : peaks) {
        if ((int)selected.size() >= cap) break;
        if (p.priorTier > 0) continue;
        tryAppend(p, kBoxMinDistFull2);
      }
    }
  } else {
    const bool explicitGate = roi.is3DBox || roi.userExplicit;
    const int objQuota = std::max(1, std::min(cap, (int)std::ceil(cap * roiQuota)));
    std::vector<RaCoPeak> inPrior, inFresh, outPrior, outFresh;
    inPrior.reserve(peaks.size() / 2);
    inFresh.reserve(peaks.size() / 2);
    outPrior.reserve(peaks.size() / 2);
    outFresh.reserve(peaks.size() / 2);
    for (const auto& p : peaks) {
      if (roi.contains(toFullX(p.x640), toFullY(p.y640))) {
        if (p.priorTier > 0) inPrior.push_back(p); else inFresh.push_back(p);
      } else {
        if (p.priorTier > 0) outPrior.push_back(p); else outFresh.push_back(p);
      }
    }
    std::sort(inPrior.begin(), inPrior.end(), peakCmp);
    std::sort(inFresh.begin(), inFresh.end(), peakCmp);
    std::sort(outPrior.begin(), outPrior.end(), peakCmp);
    std::sort(outFresh.begin(), outFresh.end(), peakCmp);

    const float inFreshDist2 = explicitGate ? kBoxMinDistFull2 : kFreshMinDistFull2;
    int objPicked = 0;
    for (const auto& p : inPrior) {
      if (objPicked >= objQuota || (int)selected.size() >= cap) break;
      if (tryAppend(p, kPriorMinDistFull2)) ++objPicked;
    }
    for (const auto& p : inFresh) {
      if (objPicked >= objQuota || (int)selected.size() >= cap) break;
      if (tryAppend(p, inFreshDist2)) ++objPicked;
    }

    int maxOut = std::max(0, cap - objPicked);
    if (explicitGate && objPicked >= 20) {
      const int byRatio = (int)std::ceil((double)objPicked * (1.0 - (double)roiQuota) / (double)roiQuota);
      const int floorOut = std::max(0, 160 - objPicked);
      maxOut = std::min(maxOut, std::max(byRatio, floorOut));
    }
    int outPicked = 0;
    for (const auto& p : outPrior) {
      if (outPicked >= maxOut || (int)selected.size() >= cap) break;
      if (tryAppend(p, kPriorMinDistFull2)) ++outPicked;
    }
    if (outPicked < maxOut && !outFresh.empty() && (int)selected.size() < cap) {
      constexpr int kGridC = 4, kGridR = 3, kCells = kGridC * kGridR;
      std::vector<size_t> cellLists[kCells];
      for (size_t i = 0; i < outFresh.size(); ++i) {
        const int gx = std::clamp((int)(toFullX(outFresh[i].x640) * (float)kGridC / (float)W), 0, kGridC - 1);
        const int gy = std::clamp((int)(toFullY(outFresh[i].y640) * (float)kGridR / (float)H), 0, kGridR - 1);
        cellLists[gy * kGridC + gx].push_back(i);
      }
      size_t cursor[kCells] = {};
      bool progressed = true;
      while (outPicked < maxOut && (int)selected.size() < cap && progressed) {
        progressed = false;
        for (int c = 0; c < kCells && outPicked < maxOut && (int)selected.size() < cap; ++c) {
          while (cursor[c] < cellLists[c].size()) {
            const size_t idx = cellLists[c][cursor[c]++];
            if (tryAppend(outFresh[idx], kFreshMinDistFull2)) {
              ++outPicked;
              progressed = true;
              break;
            }
          }
        }
      }
    }
    if (!explicitGate && (int)selected.size() < cap) {
      for (const auto& p : inFresh) {
        if ((int)selected.size() >= cap) break;
        tryAppend(p, kFreshMinDistFull2);
      }
      for (const auto& p : outFresh) {
        if ((int)selected.size() >= cap) break;
        tryAppend(p, kBoxMinDistFull2);
      }
    }
  }

  // Pass 3: ONLY on the final <= cap (200) selected keypoints, compute:
  //   (a) 3x3 temperature-sharpened softmax sub-pixel location (T=0.5)
  //   (b) learned RaCo 2x2 anisotropic Cholesky covariance (sxx, sxy, syy in full 640x480 px^2)
  //   (c) bit-exact frozen 64-D XFeat descriptor for LighterGlue
  constexpr float kInvTemp = 1.0f / RACO_SUBPIX_TEMP;
  const float covScaleX = RACO_COV_SCALE_X * cf;
  const float covScaleY = RACO_COV_SCALE_Y * cf;

  kpsOut.clear();
  kpsOut.reserve(selected.size());
  descOut.resize(selected.size() * DESC_DIM);
  covOut.resize(selected.size() * 3);

  for (size_t i = 0; i < selected.size(); ++i) {
    const auto& p = selected[i];
    const float maxL = p.rawScore;
    const float* rPrev = sc + (size_t)(p.gy - 1) * RACO_SC_W + p.gx;
    const float* rCurr = rPrev + RACO_SC_W;
    const float* rNext = rCurr + RACO_SC_W;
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
    const float subX = (float)p.gx + offX * invSum;
    const float subY = (float)p.gy + offY * invSum;
    const float sx = std::clamp((subX + 0.5f) * 2.0f - 0.5f, 0.0f, (float)(W - 1));
    const float sy = std::clamp((subY + 0.5f) * 2.0f - 0.5f, 0.0f, (float)(H - 1));

    const float L11 = sampleRacoAuxBilinear(aux, 1, true, sx, sy) * covScaleX;
    const float L21 = sampleRacoAuxBilinear(aux, 2, false, sx, sy) * covScaleX;
    const float L22 = sampleRacoAuxBilinear(aux, 3, true, sx, sy) * covScaleY;
    covOut[i * 3 + 0] = L11 * L11;
    covOut[i * 3 + 1] = L11 * L21;
    covOut[i * 3 + 2] = L21 * L21 + L22 * L22;

    sampleDescriptorBicubic(de, sx, sy, descOut.data() + i * DESC_DIM);
    const float fx = toFullX(sx);
    const float fy = toFullY(sy);
    kpsOut.push_back(Kp{fx, fy, p.rawScore, p.rank, p.priorTier});
  }

  auto t2 = std::chrono::steady_clock::now();
  static int s_u_log_cnt = 0;
  if (++s_u_log_cnt % 60 == 1) {
    const double postMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
    LOG("RaCo-Unified [%s crop=%.2f stRoi=%.2f priors=%d/%d/%d] infer=%.2fms post=%.2fms kp=%zu cov=%zu",
        e->backendName.c_str(), cf, sFrac, priorsKeptCnt, priorBoostedCnt, priors.count, inferMs, postMs, kpsOut.size(), selected.size());
  }
  return true;
}

// Classic Jacobi eigen decomposition of a symmetric n x n matrix (row-major).
void jacobi(int n, double* A, double* evals, double* evecs) {
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) evecs[i * n + j] = (i == j) ? 1.0 : 0.0;
  for (int sweep = 0; sweep < 60; sweep++) {
    double off = 0;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) off += A[i * n + j] * A[i * n + j];
    if (off < 1e-18) break;
    for (int p = 0; p < n; p++) for (int q = p + 1; q < n; q++) {
      double apq = A[p * n + q];
      if (fabs(apq) < 1e-15) continue;
      double app = A[p * n + p], aqq = A[q * n + q];
      double theta = 0.5 * (aqq - app) / apq;
      double t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(1 + theta * theta));
      double c = 1 / sqrt(1 + t * t), s = t * c;
      for (int k = 0; k < n; k++) {
        double akp = A[k * n + p], akq = A[k * n + q];
        A[k * n + p] = c * akp - s * akq; A[k * n + q] = s * akp + c * akq;
      }
      for (int k = 0; k < n; k++) {
        double apk = A[p * n + k], aqk = A[q * n + k];
        A[p * n + k] = c * apk - s * aqk; A[q * n + k] = s * apk + c * aqk;
      }
      for (int k = 0; k < n; k++) {
        double vkp = evecs[k * n + p], vkq = evecs[k * n + q];
        evecs[k * n + p] = c * vkp - s * vkq; evecs[k * n + q] = s * vkp + c * vkq;
      }
    }
  }
  for (int i = 0; i < n; i++) evals[i] = A[i * n + i];
}

void svd3(const double* M, double* U, double* s, double* V) {
  double A[9], ATA[9], ev[3], evec[9];
  for (int i = 0; i < 9; i++) A[i] = M[i];
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
    double sum = 0; for (int k = 0; k < 3; k++) sum += A[k * 3 + i] * A[k * 3 + j];
    ATA[i * 3 + j] = sum;
  }
  jacobi(3, ATA, ev, evec);
  int idx[3] = {0, 1, 2};
  for (int a = 0; a < 2; a++) for (int b = 0; b < 2 - a; b++)
    if (ev[idx[b]] < ev[idx[b + 1]]) { int t = idx[b]; idx[b] = idx[b + 1]; idx[b + 1] = t; }
  for (int c = 0; c < 3; c++) s[c] = sqrt(std::max(0.0, ev[idx[c]]));
  for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) V[r * 3 + c] = evec[r * 3 + idx[c]];
  for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {
    double sum = 0;
    for (int k = 0; k < 3; k++) sum += A[r * 3 + k] * V[k * 3 + c];
    U[r * 3 + c] = s[c] > 1e-12 ? sum / s[c] : 0.0;
  }
  if (s[2] < 1e-12) {
    U[0 * 3 + 2] = U[1 * 3 + 0] * U[2 * 3 + 1] - U[2 * 3 + 0] * U[1 * 3 + 1];
    U[1 * 3 + 2] = U[2 * 3 + 0] * U[0 * 3 + 1] - U[0 * 3 + 0] * U[2 * 3 + 1];
    U[2 * 3 + 2] = U[0 * 3 + 0] * U[1 * 3 + 1] - U[1 * 3 + 0] * U[0 * 3 + 1];
  }
}

bool essential8(const std::vector<double>& a, const std::vector<double>& b, double* E) {
  double AtA[81] = {0}, ev[9], evec[81];
  for (size_t i = 0; i < a.size(); i += 2) {
    double x1 = a[i], y1 = a[i + 1], x2 = b[i], y2 = b[i + 1];
    double row[9] = {x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1.0};
    for (int r = 0; r < 9; r++) for (int c = 0; c < 9; c++) AtA[r * 9 + c] += row[r] * row[c];
  }
  jacobi(9, AtA, ev, evec);
  int best = 0; for (int i = 1; i < 9; i++) if (ev[i] < ev[best]) best = i;
  for (int i = 0; i < 9; i++) E[i] = evec[i * 9 + best];
  return true;
}

bool decomposeE(const double* E, double* R1out, double* R2out, double* tout) {
  double U[9], s[3], V[9];
  svd3(E, U, s, V);
  double Wm[9] = {0, -1, 0, 1, 0, 0, 0, 0, 1};
  for (int c = 0; c < 3; c++) tout[c] = U[c * 3 + 2];
  double R1[9], R2[9];
  auto mul = [](const double* A, const double* B, double* C) {
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
      double sum = 0; for (int k = 0; k < 3; k++) sum += A[i * 3 + k] * B[k * 3 + j];
      C[i * 3 + j] = sum;
    }
  };
  double Vt[9]; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Vt[i * 3 + j] = V[j * 3 + i];
  double UW[9], UWT[9];
  mul(U, Wm, UW);
  double WT[9] = {0, 1, 0, -1, 0, 0, 0, 0, 1};
  mul(U, WT, UWT);
  mul(UW, Vt, R1);
  mul(UWT, Vt, R2);
  auto det3 = [](const double* M) {
    return M[0] * (M[4] * M[8] - M[5] * M[7]) - M[1] * (M[3] * M[8] - M[5] * M[6]) + M[2] * (M[3] * M[7] - M[4] * M[6]);
  };
  if (det3(R1) < 0) for (int i = 0; i < 9; i++) R1[i] = -R1[i];
  if (det3(R2) < 0) for (int i = 0; i < 9; i++) R2[i] = -R2[i];
  memcpy(R1out, R1, 9 * sizeof(double));
  memcpy(R2out, R2, 9 * sizeof(double));
  return true;
}

int frontCount(const double* R, const double* t, const std::vector<double>& a, const std::vector<double>& b,
               const std::vector<char>& mask) {
  int front = 0;
  double P2[12];
  for (int r = 0; r < 3; r++) {
    for (int c = 0; c < 3; c++) P2[r * 4 + c] = R[r * 3 + c];
    P2[r * 4 + 3] = t[r];
  }
  double P1[12] = {1,0,0,0, 0,1,0,0, 0,0,1,0};
  for (size_t i = 0; i < mask.size(); i++) {
    if (!mask[i]) continue;
    double u1 = a[i * 2], v1 = a[i * 2 + 1], u2 = b[i * 2], v2 = b[i * 2 + 1];
    double ATA[16] = {0};
    auto addRow = [&](const double* row) {
      for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) ATA[r * 4 + c] += row[r] * row[c];
    };
    double r1[4], r2[4], r3[4], r4[4];
    for (int k = 0; k < 4; k++) {
      r1[k] = u1 * P1[8 + k] - P1[0 + k];
      r2[k] = v1 * P1[8 + k] - P1[4 + k];
      r3[k] = u2 * P2[8 + k] - P2[0 + k];
      r4[k] = v2 * P2[8 + k] - P2[4 + k];
    }
    addRow(r1); addRow(r2); addRow(r3); addRow(r4);
    double ev[4], evec[16];
    jacobi(4, ATA, ev, evec);
    int best = 0; for (int k = 1; k < 4; k++) if (ev[k] < ev[best]) best = k;
    double X[4]; for (int k = 0; k < 4; k++) X[k] = evec[k * 4 + best];
    if (fabs(X[3]) < 1e-12) continue;
    double w = X[3];
    double z1 = X[2] / w;
    double z2 = (P2[8] * X[0] + P2[9] * X[1] + P2[10] * X[2] + P2[11] * X[3]) / w;
    if (z1 > 0 && z2 > 0) front++;
  }
  return front;
}

void choosePose(const double* E, const std::vector<double>& a, const std::vector<double>& b,
                const std::vector<char>& mask, double* R, double* t) {
  double R1[9], R2[9], tv[3];
  decomposeE(E, R1, R2, tv);
  int best = -1; double bestR[9], bestT[3];
  double cand[4][12];
  memcpy(cand[0], R1, 9 * sizeof(double));
  for (int i = 0; i < 3; i++) cand[0][9 + i] = tv[i];
  memcpy(cand[1], R1, 9 * sizeof(double));
  for (int i = 0; i < 3; i++) cand[1][9 + i] = -tv[i];
  memcpy(cand[2], R2, 9 * sizeof(double));
  for (int i = 0; i < 3; i++) cand[2][9 + i] = tv[i];
  memcpy(cand[3], R2, 9 * sizeof(double));
  for (int i = 0; i < 3; i++) cand[3][9 + i] = -tv[i];
  for (int c = 0; c < 4; c++) {
    int n = frontCount(cand[c], cand[c] + 9, a, b, mask);
    if (n > best) { best = n; memcpy(bestR, cand[c], 9 * sizeof(double)); memcpy(bestT, cand[c] + 9, 3 * sizeof(double)); }
  }
  if (best > 0) { memcpy(R, bestR, 9 * sizeof(double)); memcpy(t, bestT, 3 * sizeof(double)); }
}
}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_rawmechatronics_easyscanner_SpTflite_create(JNIEnv* env, jclass, jstring libDirJ, jstring modelPathJ, jdouble fxJ, jdouble fyJ, jdouble cxJ, jdouble cyJ) {
  const char* libDir = env->GetStringUTFChars(libDirJ, nullptr);
  const char* modelPath = env->GetStringUTFChars(modelPathJ, nullptr);
  auto t0 = std::chrono::steady_clock::now();
  auto* e = new Engine();
  e->fx = fxJ; e->fy = fyJ; e->cx = cxJ; e->cy = cyJ;
  e->img_buf.assign(WH, 0.f);
  e->sc_buf.assign(WH, 0.f);
  e->hm_buf.assign(HM_SIZE, 0.f);
  e->de_buf.assign(DESC_SIZE, 0.f);

  e->model = TfLiteModelCreateFromFile(modelPath);
  if (!e->model) {
    LOGW("XFeat model create failed: %s", modelPath);
    env->ReleaseStringUTFChars(libDirJ, libDir);
    env->ReleaseStringUTFChars(modelPathJ, modelPath);
    delete e;
    return -1;
  }

  std::string modelStr(modelPath);
  auto slash = modelStr.find_last_of('/');
  std::string cacheDir = (slash != std::string::npos ? modelStr.substr(0, slash) : ".") + "/qnn-cache";
  mkdir(cacheDir.c_str(), 0755);
  std::string baseName = (slash != std::string::npos ? modelStr.substr(slash + 1) : modelStr);
  std::string skelDir(libDir);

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
      e->backendName = label;
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      LOG("XFeat %s delegate ready in %.0f ms", label, ms);
      return true;
    }
    if (interp) TfLiteInterpreterDelete(interp);
    TfLiteQnnDelegateDelete(del);
    return false;
  };

  bool ok = false;
  // Tier 1a: QNN Hexagon HTP FP16 O3 + HMX + 8 MB VTCM + 4 HVX threads (Unsigned PD).
  {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kHtpBackend;
    std::string backendLib = skelDir + "/libQnnHtp.so";
    std::string token = "xfeat_" + baseName + "_v3_o3";
    qopt.library_path = backendLib.c_str();
    qopt.skel_library_dir = skelDir.c_str();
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
    qopt.graph_priority = kQnnPriorityHigh;
    qopt.log_level = kLogLevelWarn;
    ok = tryDelegate("QNN-HTP", qopt);
  }
  // Tier 1b: QNN Hexagon HTP FP16 O2 fallback (Unsigned PD).
  if (!ok) {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kHtpBackend;
    std::string backendLib = skelDir + "/libQnnHtp.so";
    std::string token = "xfeat_" + baseName + "_v3_o2";
    qopt.library_path = backendLib.c_str();
    qopt.skel_library_dir = skelDir.c_str();
    qopt.cache_dir = cacheDir.c_str();
    qopt.model_token = token.c_str();
    qopt.htp_options.performance_mode = kHtpBurst;
    qopt.htp_options.precision = kHtpFp16;
    qopt.htp_options.pd_session = kHtpUnsignedPd;
    qopt.htp_options.useConvHmx = true;
    qopt.htp_options.useFoldRelu = true;
    qopt.htp_options.vtcm_size = 8;
    qopt.htp_options.num_hvx_threads = 4;
    qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
    qopt.graph_priority = kQnnPriorityHigh;
    qopt.log_level = kLogLevelWarn;
    ok = tryDelegate("QNN-HTP", qopt);
  }
  // Tier 2: QNN Hexagon HTP FP16 (Signed PD fallback for OEM ROMs that restrict Unsigned PD).
  if (!ok) {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kHtpBackend;
    std::string backendLib = skelDir + "/libQnnHtp.so";
    std::string token = "xfeat_" + baseName + "_v3_signed";
    qopt.library_path = backendLib.c_str();
    qopt.skel_library_dir = skelDir.c_str();
    qopt.cache_dir = cacheDir.c_str();
    qopt.model_token = token.c_str();
    qopt.htp_options.performance_mode = kHtpBurst;
    qopt.htp_options.precision = kHtpFp16;
    qopt.htp_options.pd_session = kHtpSignedPd;
    qopt.htp_options.useConvHmx = true;
    qopt.htp_options.useFoldRelu = true;
    qopt.htp_options.vtcm_size = 8;
    qopt.htp_options.num_hvx_threads = 4;
    qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
    qopt.graph_priority = kQnnPriorityHigh;
    qopt.log_level = kLogLevelWarn;
    ok = tryDelegate("QNN-HTP-Signed", qopt);
  }
  // Tier 3: QNN Adreno GPU FP16 (SD 888 / 865 / 870 / 7xx / 6xx without FP16 HTP).
  if (!ok) {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kGpuBackend;
    std::string backendLib = skelDir + "/libQnnGpu.so";
    std::string gpuCache = cacheDir + "/gpu";
    mkdir(gpuCache.c_str(), 0755);
    qopt.library_path = backendLib.c_str();
    qopt.gpu_options.precision = kGpuFp16;
    qopt.gpu_options.performance_mode = kGpuHigh;
    qopt.gpu_options.kernel_repo_dir = gpuCache.c_str();
    qopt.log_level = kLogLevelWarn;
    ok = tryDelegate("QNN-GPU", qopt);
  }
  if (!ok) {
    __android_log_print(
        ANDROID_LOG_ERROR, "SPTFLITE",
        "XFeat QNN HTP/GPU delegate FAILED — CPU XNNPACK fallback disabled!");
    TfLiteModelDelete(e->model);
    env->ReleaseStringUTFChars(libDirJ, libDir);
    env->ReleaseStringUTFChars(modelPathJ, modelPath);
    delete e;
    return -3;
  }

  int nIn = TfLiteInterpreterGetInputTensorCount(e->interp);
  int nOut = TfLiteInterpreterGetOutputTensorCount(e->interp);
  if (nIn >= 1) {
    e->in_img = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(e->interp, 0));
  }
  for (int i = 0; i < nOut; i++) {
    auto* t = const_cast<TfLiteTensor*>(TfLiteInterpreterGetOutputTensor(e->interp, i));
    if (!t) continue;
    int nd = TfLiteTensorNumDims(t);
    LOG("XFeat output %d name=%s nd=%d bytes=%zu", i, tensorName(t).c_str(), nd, TfLiteTensorByteSize(t));
    if (nd == 3 && TfLiteTensorDim(t, 1) == H && TfLiteTensorDim(t, 2) == W) {
      e->out_scores = t;
    } else if (nd == 3 && TfLiteTensorDim(t, 1) == DH && TfLiteTensorDim(t, 2) == DW) {
      e->out_hm = t;
    } else if (nd == 4 && TfLiteTensorDim(t, 1) == DH && TfLiteTensorDim(t, 2) == DW && TfLiteTensorDim(t, 3) == DESC_DIM) {
      e->out_desc = t;
    } else if ((nd == 4 && TfLiteTensorDim(t, 1) == RACO_SC_H && TfLiteTensorDim(t, 2) == RACO_SC_W && TfLiteTensorDim(t, 3) == 1) ||
               (nd == 3 && TfLiteTensorDim(t, 1) == RACO_SC_H && TfLiteTensorDim(t, 2) == RACO_SC_W)) {
      e->out_raco_score = t;
    } else if (nd == 4 && TfLiteTensorDim(t, 1) == RACO_AUX_H && TfLiteTensorDim(t, 2) == RACO_AUX_W && TfLiteTensorDim(t, 3) == RACO_AUX_CH) {
      e->out_raco_aux = t;
    }
  }

  env->ReleaseStringUTFChars(libDirJ, libDir);
  env->ReleaseStringUTFChars(modelPathJ, modelPath);

  const bool legacyOk = (e->out_scores && e->out_hm && e->out_desc);
  const bool unifiedOk = (e->out_raco_score && e->out_raco_aux && e->out_desc);
  if (!e->in_img || (!legacyOk && !unifiedOk) ||
      TfLiteTensorByteSize(e->in_img) != (size_t)WH * sizeof(float)) {
    LOGW("XFeat/RaCo tensor contract mismatch: in=%p sc=%p hm=%p de=%p rSc=%p rAux=%p inBytes=%zu",
         e->in_img, e->out_scores, e->out_hm, e->out_desc, e->out_raco_score, e->out_raco_aux,
         e->in_img ? TfLiteTensorByteSize(e->in_img) : (size_t)0);
    TfLiteInterpreterDelete(e->interp);
    if (e->qnn) TfLiteQnnDelegateDelete(e->qnn);
    TfLiteModelDelete(e->model);
    delete e;
    return -4;
  }
  e->isUnifiedRaCo = unifiedOk;
  if (unifiedOk) {
    e->raco_sc_buf.resize(RACO_SC_SIZE);
    e->raco_aux_buf.resize(RACO_AUX_SIZE);
    LOG("RaCo-Unified ready (backend=%s, 640x480x1 -> raco_score+rank+cov2x2+desc64)", e->backendName.c_str());
  } else {
    LOG("XFeat ready (backend=%s, 640x480x1 -> scores+hm+desc64)", e->backendName.c_str());
  }
  return reinterpret_cast<jlong>(e);
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_SpTflite_run(JNIEnv* env, jclass, jlong handle, jbyteArray grayJ) {
  { intptr_t hi = reinterpret_cast<intptr_t>(handle); if (hi >= -4 && hi <= 0) return nullptr; }
  auto* e = reinterpret_cast<Engine*>(handle);
  if (!e) return nullptr;
  std::lock_guard<std::mutex> lock(e->mtx);
  if (!e->interp) return nullptr;
  float* directIn = static_cast<float*>(TfLiteTensorData(e->in_img));
  if (!fillGrayInput(env, grayJ, directIn, e->img_buf)) return nullptr;

  double inferMs = 0.0;
  std::vector<Kp> kpB;
  std::vector<float> dB;
  std::vector<float> cB;
  const int cap = g_feat_cap.load(std::memory_order_relaxed);
  const bool ok = e->isUnifiedRaCo
      ? runUnifiedRaCo(e, cap, kpB, dB, cB, &inferMs, directIn != nullptr, 1.0f)
      : runXFeat(e, cap, kpB, dB, &inferMs, directIn != nullptr, 1.0f);
  if (!ok) return nullptr;

  if (!e->have_prev) {
    e->prev_kp = kpB;
    e->prev_desc = dB;
    e->have_prev = true;
  }
  const auto& kpA = e->prev_kp;
  const auto& dA = e->prev_desc;

  auto m0 = std::chrono::steady_clock::now();
  struct Match { int a, b; float sim; };
  std::vector<Match> matches;
  std::vector<int> aBest(kpA.size(), -1);
  std::vector<float> aBestSim(kpA.size(), -2.f);
  for (size_t bi = 0; bi < kpB.size(); bi++) {
    float best = -2.f, second = -2.f; int bestA = -1;
    const float* bp = dB.data() + bi * DESC_DIM;
    for (size_t ai = 0; ai < kpA.size(); ai++) {
      float sim = 0.f;
      const float* ap = dA.data() + ai * DESC_DIM;
      for (int c = 0; c < DESC_DIM; c++) sim += bp[c] * ap[c];
      if (sim > best) { second = best; best = sim; bestA = (int)ai; }
      else if (sim > second) second = sim;
    }
    if (bestA >= 0 && best > 0.72f && (1.f - best) < 0.80f * (1.f - second)) {
      matches.push_back({bestA, (int)bi, best});
      if (best > aBestSim[bestA]) { aBestSim[bestA] = best; aBest[bestA] = (int)bi; }
    }
  }
  std::vector<Match> mutual;
  for (auto& m : matches) if (aBest[m.a] == m.b) mutual.push_back(m);
  std::sort(mutual.begin(), mutual.end(), [](const Match& x, const Match& y) { return x.sim > y.sim; });
  if ((int)mutual.size() > cap) mutual.resize(cap);

  std::vector<double> na, nb;
  for (auto& m : mutual) {
    na.push_back((kpA[m.a].x - e->cx) / e->fx); na.push_back((kpA[m.a].y - e->cy) / e->fy);
    nb.push_back((kpB[m.b].x - e->cx) / e->fx); nb.push_back((kpB[m.b].y - e->cy) / e->fy);
  }

  int inliers = 0; double rotDeg = 0; std::vector<char> bestMask(mutual.size(), 0);
  if (mutual.size() >= 8) {
    const double thresh = 0.01;
    std::mt19937 rng(12345);
    for (int iter = 0; iter < 300; iter++) {
      int idx[8];
      bool ok = true;
      for (int i = 0; i < 8; i++) {
        idx[i] = (int)(rng() % mutual.size());
        for (int j = 0; j < i; j++) if (idx[j] == idx[i]) { ok = false; break; }
        if (!ok) break;
      }
      if (!ok) continue;
      std::vector<double> sa, sb;
      for (int i = 0; i < 8; i++) {
        sa.push_back(na[idx[i] * 2]); sa.push_back(na[idx[i] * 2 + 1]);
        sb.push_back(nb[idx[i] * 2]); sb.push_back(nb[idx[i] * 2 + 1]);
      }
      double E[9];
      essential8(sa, sb, E);
      int cnt = 0; std::vector<char> mask(mutual.size(), 0);
      for (size_t i = 0; i < mutual.size(); i++) {
        double x1 = na[i * 2], y1 = na[i * 2 + 1], x2 = nb[i * 2], y2 = nb[i * 2 + 1];
        double Ex = E[0] * x1 + E[1] * y1 + E[2];
        double Ey = E[3] * x1 + E[4] * y1 + E[5];
        double Ez = E[6] * x1 + E[7] * y1 + E[8];
        double Etx = E[0] * x2 + E[3] * y2 + E[6];
        double Ety = E[1] * x2 + E[4] * y2 + E[7];
        double err = x2 * Ex + y2 * Ey + Ez;
        double den = Ex * Ex + Ey * Ey + Etx * Etx + Ety * Ety;
        if (den < 1e-18) continue;
        if ((err * err) / den < thresh * thresh) { cnt++; mask[i] = 1; }
      }
      if (cnt > inliers) { inliers = cnt; bestMask = mask; }
    }
    if (inliers >= 8) {
      std::vector<double> sa, sb;
      for (size_t i = 0; i < mutual.size(); i++) if (bestMask[i]) {
        sa.push_back(na[i * 2]); sa.push_back(na[i * 2 + 1]);
        sb.push_back(nb[i * 2]); sb.push_back(nb[i * 2 + 1]);
      }
      double E[9]; essential8(sa, sb, E);
      double R[9], t[3];
      std::vector<char> all(sa.size() / 2, 1);
      choosePose(E, sa, sb, all, R, t);
      double tr = R[0] + R[4] + R[8];
      rotDeg = std::acos(std::min(1.0, std::max(-1.0, (tr - 1) / 2))) * 180.0 / M_PI;
    }
  }
  auto m1 = std::chrono::steady_clock::now();
  double matchMs = std::chrono::duration<double, std::milli>(m1 - m0).count();

  int shownMatches = 0;
  for (size_t i = 0; i < mutual.size(); i++) if (bestMask[i]) shownMatches++;
  if (shownMatches > 200) shownMatches = 200;
  std::vector<float> out;
  out.reserve(7 + kpB.size() * 3 + shownMatches * 4);
  out.push_back((float)inferMs);
  out.push_back((float)matchMs);
  out.push_back((float)kpB.size());
  out.push_back((float)mutual.size());
  out.push_back((float)inliers);
  out.push_back((float)rotDeg);
  out.push_back((float)shownMatches);
  for (auto& k : kpB) { out.push_back(k.x); out.push_back(k.y); out.push_back(k.s); }
  int added = 0;
  for (size_t i = 0; i < mutual.size() && added < shownMatches; i++) {
    if (!bestMask[i]) continue;
    auto& m = mutual[i];
    out.push_back(kpB[m.b].x); out.push_back(kpB[m.b].y);
    out.push_back(kpA[m.a].x); out.push_back(kpA[m.a].y);
    added++;
  }

  e->prev_kp = std::move(kpB);
  e->prev_desc = std::move(dB);

  jfloatArray arr = env->NewFloatArray((jsize)out.size());
  if (!arr) return nullptr;
  env->SetFloatArrayRegion(arr, 0, (jsize)out.size(), out.data());
  return arr;
}

extern "C" void sp_set_user_track_roi(
    float x0, float y0, float x1, float y1, float quotaFrac, int active) {
  supervins::ObjectRoi2D r{};
  if (active && std::isfinite(x0) && std::isfinite(y0) && std::isfinite(x1) && std::isfinite(y1) &&
      x1 - x0 >= 12.0f && y1 - y0 >= 12.0f) {
    r.x0 = x0;
    r.y0 = y0;
    r.x1 = x1;
    r.y1 = y1;
    r.polyN = 0;
    r.polyArea = (x1 - x0) * (y1 - y0);
    r.quota = std::isfinite(quotaFrac) ? std::clamp(quotaFrac, 0.10f, 0.95f) : 0.70f;
    r.userExplicit = true;
    r.active = true;
  }
  g_sp_user_roi.write(r);
}

extern "C" void sp_set_user_track_roi_poly(
    const float* polyX, const float* polyY, int polyN, float quotaFrac, int active) {
  supervins::ObjectRoi2D r{};
  if (active && polyX && polyY && polyN >= 3) {
    const int n = std::min(polyN, supervins::ObjectRoi2D::kMaxPolyVerts);
    float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
    double area2 = 0.0;
    bool ok = true;
    for (int i = 0; i < n; ++i) {
      if (!std::isfinite(polyX[i]) || !std::isfinite(polyY[i])) { ok = false; break; }
      r.polyX[i] = polyX[i];
      r.polyY[i] = polyY[i];
      minX = std::min(minX, polyX[i]);
      minY = std::min(minY, polyY[i]);
      maxX = std::max(maxX, polyX[i]);
      maxY = std::max(maxY, polyY[i]);
      const int j = (i + 1 < n) ? (i + 1) : 0;
      area2 += (double)polyX[i] * (double)polyY[j] - (double)polyX[j] * (double)polyY[i];
    }
    if (ok && area2 < 0.0) {
      std::reverse(r.polyX, r.polyX + n);
      std::reverse(r.polyY, r.polyY + n);
      area2 = -area2;
    }
    if (ok && maxX - minX >= 12.0f && maxY - minY >= 12.0f && area2 >= 200.0) {
      r.x0 = minX;
      r.y0 = minY;
      r.x1 = maxX;
      r.y1 = maxY;
      r.polyN = n;
      r.polyArea = (float)(0.5 * area2);
      r.quota = std::isfinite(quotaFrac) ? std::clamp(quotaFrac, 0.10f, 0.95f) : 0.70f;
      r.userExplicit = true;
      r.is3DBox = true;
      r.active = true;
    }
  }
  g_sp_user_roi.write(r);
}

extern "C" void sp_set_track_priors_640(const float* xy, const float* boost, int count) {
  std::lock_guard<std::mutex> plk(g_sp_track_priors_mtx);
  g_sp_track_priors.count = 0;
  if (!xy || !boost || count <= 0) return;
  const int lim = std::min(count, TrackPriorList640::kMaxPriors);
  int w = 0;
  for (int i = 0; i < lim; ++i) {
    const float px = xy[2 * i];
    const float py = xy[2 * i + 1];
    const float b = boost[i];
    if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(b)) continue;
    if (px < 0.0f || px >= (float)W || py < 0.0f || py >= (float)H) continue;
    g_sp_track_priors.x[w] = px;
    g_sp_track_priors.y[w] = py;
    g_sp_track_priors.boost[w] = std::clamp(b, 1.0f, 3.0f);
    ++w;
  }
  g_sp_track_priors.count = w;
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_SpTflite_setFeatureCap(JNIEnv*, jclass, jint cap) {
  g_feat_cap.store(cap < 20 ? 20 : (cap > 2000 ? 2000 : cap), std::memory_order_relaxed);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_SpTflite_isUnifiedRaCo(JNIEnv*, jclass, jlong handle) {
  { intptr_t hi = reinterpret_cast<intptr_t>(handle); if (hi >= -4 && hi <= 0) return JNI_FALSE; }
  auto* e = reinterpret_cast<Engine*>(handle);
  return (e && e->isUnifiedRaCo) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_SpTflite_features(JNIEnv* env, jclass, jlong handle, jbyteArray grayJ) {
  { intptr_t hi = reinterpret_cast<intptr_t>(handle); if (hi >= -4 && hi <= 0) return nullptr; }
  auto* e = reinterpret_cast<Engine*>(handle);
  if (!e) return nullptr;
  std::lock_guard<std::mutex> lock(e->mtx);
  if (!e->interp) return nullptr;
  float* directIn = static_cast<float*>(TfLiteTensorData(e->in_img));
  if (!fillGrayInput(env, grayJ, directIn, e->img_buf)) return nullptr;

  std::vector<Kp> kps;
  std::vector<float> desc;
  std::vector<float> cov;
  const int cap = g_feat_cap.load(std::memory_order_relaxed);
  const bool ok = e->isUnifiedRaCo
      ? runUnifiedRaCo(e, cap, kps, desc, cov, nullptr, directIn != nullptr, 1.0f)
      : runXFeat(e, cap, kps, desc, nullptr, directIn != nullptr, 1.0f);
  if (!ok) return nullptr;

  std::vector<float> out;
  out.reserve(1 + kps.size() * 2 + desc.size() + cov.size());
  out.push_back((float)kps.size());
  for (const auto& k : kps) { out.push_back(k.x); out.push_back(k.y); }
  out.insert(out.end(), desc.begin(), desc.end());
  if (!cov.empty()) out.insert(out.end(), cov.begin(), cov.end());

  jfloatArray arr = env->NewFloatArray((jsize)out.size());
  if (!arr) return nullptr;
  env->SetFloatArrayRegion(arr, 0, (jsize)out.size(), out.data());
  return arr;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_SpTflite_featuresCrop(
    JNIEnv* env, jclass, jlong handle, jbyteArray graySrcJ,
    jint srcStride, jint srcW, jint srcH, jfloat cropFrac) {
  { intptr_t hi = reinterpret_cast<intptr_t>(handle); if (hi >= -4 && hi <= 0) return nullptr; }
  auto* e = reinterpret_cast<Engine*>(handle);
  if (!e || !graySrcJ) return nullptr;
  std::lock_guard<std::mutex> lock(e->mtx);
  if (!e->interp) return nullptr;
  float* directIn = static_cast<float*>(TfLiteTensorData(e->in_img));
  const float cf = std::isfinite(cropFrac) ? std::clamp(cropFrac, 0.50f, 1.0f) : 1.0f;
  if (!fillGrayInputCrop(env, graySrcJ, srcStride, srcW, srcH, cf, directIn, e->img_buf)) return nullptr;

  e->kps_scratch.clear();
  e->desc_scratch.clear();
  e->cov_scratch.clear();
  const int cap = g_feat_cap.load(std::memory_order_relaxed);
  const bool ok = e->isUnifiedRaCo
      ? runUnifiedRaCo(e, cap, e->kps_scratch, e->desc_scratch, e->cov_scratch, nullptr, directIn != nullptr, cf, 1.0f)
      : runXFeat(e, cap, e->kps_scratch, e->desc_scratch, nullptr, directIn != nullptr, cf, 1.0f);
  if (!ok) return nullptr;

  auto& out = e->out_scratch;
  out.clear();
  out.reserve(1 + e->kps_scratch.size() * 2 + e->desc_scratch.size() + e->cov_scratch.size());
  out.push_back((float)e->kps_scratch.size());
  for (const auto& k : e->kps_scratch) { out.push_back(k.x); out.push_back(k.y); }
  out.insert(out.end(), e->desc_scratch.begin(), e->desc_scratch.end());
  if (!e->cov_scratch.empty()) out.insert(out.end(), e->cov_scratch.begin(), e->cov_scratch.end());

  jfloatArray arr = env->NewFloatArray((jsize)out.size());
  if (!arr) return nullptr;
  env->SetFloatArrayRegion(arr, 0, (jsize)out.size(), out.data());
  return arr;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_SpTflite_detectCandidates(
    JNIEnv* env, jclass, jlong handle, jbyteArray grayJ, jint maxCap) {
  { intptr_t hi = reinterpret_cast<intptr_t>(handle); if (hi >= -4 && hi <= 0) return nullptr; }
  auto* e = reinterpret_cast<Engine*>(handle);
  if (!e || !grayJ) return nullptr;
  std::lock_guard<std::mutex> lock(e->mtx);
  if (!e->interp) return nullptr;
  float* directIn = static_cast<float*>(TfLiteTensorData(e->in_img));
  if (!fillGrayInput(env, grayJ, directIn, e->img_buf)) return nullptr;

  if (e->isUnifiedRaCo) {
    std::vector<Kp> kps;
    std::vector<float> desc, cov;
    const int cap = std::max(16, std::min(2000, (int)maxCap));
    if (!runUnifiedRaCo(e, cap, kps, desc, cov, nullptr, directIn != nullptr, 1.0f)) return nullptr;
    // Also populate de_buf so a subsequent sampleDescriptorsAt(null) can reuse it cleanly.
    if (const float* rawDe = static_cast<const float*>(TfLiteTensorData(e->out_desc))) {
      std::memcpy(e->de_buf.data(), rawDe, (size_t)DESC_SIZE * sizeof(float));
    }
    std::vector<float> out;
    out.reserve(1 + kps.size() * 2);
    out.push_back((float)kps.size());
    for (const auto& k : kps) { out.push_back(k.x); out.push_back(k.y); }
    jfloatArray arr = env->NewFloatArray((jsize)out.size());
    if (!arr) return nullptr;
    env->SetFloatArrayRegion(arr, 0, (jsize)out.size(), out.data());
    return arr;
  }
  if (!directIn) {
    if (TfLiteTensorCopyFromBuffer(e->in_img, e->img_buf.data(), (size_t)WH * sizeof(float)) != kTfLiteOk) return nullptr;
  }
  if (TfLiteInterpreterInvoke(e->interp) != kTfLiteOk) return nullptr;
  if (TfLiteTensorCopyToBuffer(e->out_scores, e->sc_buf.data(), (size_t)WH * sizeof(float)) != kTfLiteOk) return nullptr;
  if (TfLiteTensorCopyToBuffer(e->out_hm, e->hm_buf.data(), (size_t)HM_SIZE * sizeof(float)) != kTfLiteOk) return nullptr;
  if (TfLiteTensorCopyToBuffer(e->out_desc, e->de_buf.data(), (size_t)DESC_SIZE * sizeof(float)) != kTfLiteOk) return nullptr;

  const float* sc = e->sc_buf.data();
  const float* hm = e->hm_buf.data();
  const int cap = std::max(16, std::min(2000, (int)maxCap));
  std::vector<Kp> kps;
  kps.reserve(1500);
  for (int y = BORDER; y < H - BORDER; y++) {
    const float* row = sc + y * W;
    for (int x = BORDER; x < W - BORDER; x++) {
      const float v = row[x];
      if (v <= THRESH_LOW_TEX) continue;
      bool mx = true;
      for (int dy = -NMS; dy <= NMS && mx; dy++) {
        const float* r2 = sc + (y + dy) * W;
        for (int dx = -NMS; dx <= NMS && mx; dx++) {
          if ((dx || dy) && r2[x + dx] > v) mx = false;
        }
      }
      if (mx) {
        const float rel = sampleHeatmapBilinear(hm, (float)x, (float)y);
        kps.push_back({(float)x, (float)y, v * rel});
      }
    }
  }
  if ((int)kps.size() > cap) {
    std::partial_sort(kps.begin(), kps.begin() + cap, kps.end(),
                      [](const Kp& a, const Kp& b) { return a.s > b.s; });
    kps.resize(cap);
  } else {
    std::sort(kps.begin(), kps.end(),
              [](const Kp& a, const Kp& b) { return a.s > b.s; });
  }

  std::vector<float> out;
  out.reserve(1 + kps.size() * 2);
  out.push_back((float)kps.size());
  for (const auto& k : kps) { out.push_back(k.x); out.push_back(k.y); }

  jfloatArray arr = env->NewFloatArray((jsize)out.size());
  if (!arr) return nullptr;
  env->SetFloatArrayRegion(arr, 0, (jsize)out.size(), out.data());
  return arr;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_SpTflite_initDescOnly(
    JNIEnv* env, jclass, jlong handle, jstring libDirJ, jstring modelPathJ) {
  { intptr_t hi = reinterpret_cast<intptr_t>(handle); if (hi >= -4 && hi <= 0) return -1; }
  auto* e = reinterpret_cast<Engine*>(handle);
  if (!e || !modelPathJ) return -1;
  std::lock_guard<std::mutex> lock(e->mtx);
  if (e->desc_interp) return 0;

  const char* libDir = libDirJ ? env->GetStringUTFChars(libDirJ, nullptr) : nullptr;
  const char* modelPath = env->GetStringUTFChars(modelPathJ, nullptr);
  if (!modelPath) {
    if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
    return -1;
  }

  auto t0 = std::chrono::steady_clock::now();
  e->desc_model = TfLiteModelCreateFromFile(modelPath);
  if (!e->desc_model) {
    LOGW("XFeatDesc model load failed: %s", modelPath);
    if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
    env->ReleaseStringUTFChars(modelPathJ, modelPath);
    return -2;
  }

  std::string skelDir(libDir ? libDir : "");
  std::string modelStr(modelPath);
  auto slash = modelStr.find_last_of('/');
  std::string cacheDir = (slash != std::string::npos ? modelStr.substr(0, slash) : ".") + "/qnn-cache";
  mkdir(cacheDir.c_str(), 0755);

  if (libDir) env->ReleaseStringUTFChars(libDirJ, libDir);
  env->ReleaseStringUTFChars(modelPathJ, modelPath);

  auto bindAndCheck = [&](TfLiteInterpreter* interp) -> bool {
    if (!interp || TfLiteInterpreterGetInputTensorCount(interp) < 1 ||
        TfLiteInterpreterGetOutputTensorCount(interp) < 1) return false;
    TfLiteTensor* inT = TfLiteInterpreterGetInputTensor(interp, 0);
    const TfLiteTensor* outT = TfLiteInterpreterGetOutputTensor(interp, 0);
    if (!inT || !outT) return false;
    const TfLiteType inTy = TfLiteTensorType(inT);
    const bool isI16 = (inTy == kTfLiteInt16);
    const bool isF32 = (inTy == kTfLiteFloat32);
    if (!isI16 && !isF32) return false;
    if (TfLiteTensorByteSize(inT) != (size_t)WH * (isI16 ? sizeof(int16_t) : sizeof(float))) return false;
    if (TfLiteTensorByteSize(outT) != (size_t)DESC_SIZE * sizeof(float)) return false;

    // Sanity check with gradient input: must produce finite, non-constant descriptors.
    if (isI16) {
      auto* p = static_cast<int16_t*>(TfLiteTensorData(inT));
      if (!p) return false;
      for (int i = 0; i < WH; ++i) p[i] = (int16_t)((i % 256 - 128) * 64);
    } else {
      auto* p = static_cast<float*>(TfLiteTensorData(inT));
      if (!p) return false;
      for (int i = 0; i < WH; ++i) p[i] = ((i % 256) - 128.0f) / 64.0f;
    }
    if (TfLiteInterpreterInvoke(interp) != kTfLiteOk) return false;
    const auto* outPtr = static_cast<const float*>(TfLiteTensorData(outT));
    if (!outPtr) return false;
    double mn = 1e30, mx = -1e30;
    for (int i = 0; i < DESC_SIZE; i += 17) {
      const float v = outPtr[i];
      if (!std::isfinite(v)) return false;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    if ((mx - mn) <= 1e-3) return false;

    e->desc_in_img = inT;
    e->desc_out = outT;
    e->desc_in_is_int16 = isI16;
    if (isI16) {
      const TfLiteQuantizationParams qp = TfLiteTensorQuantizationParams(inT);
      e->desc_in_scale = (qp.scale > 0.0f) ? qp.scale : (1.0f / 4096.0f);
      e->desc_in_zp = qp.zero_point;
    } else {
      e->desc_in_scale = 1.0f;
      e->desc_in_zp = 0;
    }
    return true;
  };

  auto tryDescDelegate = [&](const char* label, TfLiteQnnDelegateOptions& qopt) -> bool {
    TfLiteDelegate* del = TfLiteQnnDelegateCreate(&qopt);
    if (!del) return false;
    auto* opts = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetNumThreads(opts, 4);
    TfLiteInterpreterOptionsAddDelegate(opts, del);
    TfLiteInterpreter* interp = TfLiteInterpreterCreate(e->desc_model, opts);
    TfLiteInterpreterOptionsDelete(opts);
    if (interp && TfLiteInterpreterAllocateTensors(interp) == kTfLiteOk && bindAndCheck(interp)) {
      e->desc_qnn = del;
      e->desc_interp = interp;
      e->descBackendName = label;
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      LOG("XFeatDesc %s ready in %.0f ms (in=%s scale=%.6f zp=%d)",
          label, ms, e->desc_in_is_int16 ? "int16" : "fp32", e->desc_in_scale, e->desc_in_zp);
      return true;
    }
    if (interp) TfLiteInterpreterDelete(interp);
    TfLiteQnnDelegateDelete(del);
    return false;
  };

  bool ok = false;
  if (!skelDir.empty()) {
    std::string backendLib = skelDir + "/libQnnHtp.so";
    // Tier 1a: QNN HTP W8A16 O3 + HMX + 8 MB VTCM + 4 HVX threads
    {
      auto qopt = TfLiteQnnDelegateOptionsDefault();
      qopt.backend_type = kHtpBackend;
      std::string token = "xfeat_desc_w8a16_v1_o3";
      qopt.library_path = backendLib.c_str();
      qopt.skel_library_dir = skelDir.c_str();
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
      qopt.graph_priority = kQnnPriorityHigh;
      qopt.log_level = kLogLevelWarn;
      ok = tryDescDelegate("QNN-HTP-W8A16", qopt);
    }
    // Tier 1b: QNN HTP W8A16 O2 fallback
    if (!ok) {
      auto qopt = TfLiteQnnDelegateOptionsDefault();
      qopt.backend_type = kHtpBackend;
      std::string token = "xfeat_desc_w8a16_v1_o2";
      qopt.library_path = backendLib.c_str();
      qopt.skel_library_dir = skelDir.c_str();
      qopt.cache_dir = cacheDir.c_str();
      qopt.model_token = token.c_str();
      qopt.htp_options.performance_mode = kHtpBurst;
      qopt.htp_options.precision = kHtpQuantized;
      qopt.htp_options.pd_session = kHtpUnsignedPd;
      qopt.htp_options.useConvHmx = true;
      qopt.htp_options.useFoldRelu = true;
      qopt.htp_options.vtcm_size = 8;
      qopt.htp_options.num_hvx_threads = 4;
      qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
      qopt.graph_priority = kQnnPriorityHigh;
      qopt.log_level = kLogLevelWarn;
      ok = tryDescDelegate("QNN-HTP-W8A16-O2", qopt);
    }
    // Tier 2: Signed PD fallback
    if (!ok) {
      auto qopt = TfLiteQnnDelegateOptionsDefault();
      qopt.backend_type = kHtpBackend;
      std::string token = "xfeat_desc_w8a16_v1_signed";
      qopt.library_path = backendLib.c_str();
      qopt.skel_library_dir = skelDir.c_str();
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
      qopt.graph_priority = kQnnPriorityHigh;
      qopt.log_level = kLogLevelWarn;
      ok = tryDescDelegate("QNN-HTP-W8A16-Signed", qopt);
    }
  }
  if (!ok) {
    // Only use descriptor-only model when accelerated on HTP; otherwise full xfeat.tflite handles GPU/CPU.
    TfLiteModelDelete(e->desc_model);
    e->desc_model = nullptr;
    e->desc_in_img = nullptr;
    e->desc_out = nullptr;
    LOGW("XFeatDesc HTP unavailable; keeping full xfeat.tflite for descriptors");
    return -3;
  }
  return 0;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_SpTflite_sampleDescriptorsAt(
    JNIEnv* env, jclass, jlong handle, jbyteArray grayJ, jfloatArray kpsXYJ, jint count) {
  { intptr_t hi = reinterpret_cast<intptr_t>(handle); if (hi >= -4 && hi <= 0) return nullptr; }
  auto* e = reinterpret_cast<Engine*>(handle);
  if (!e || !kpsXYJ || count <= 0) return nullptr;
  std::lock_guard<std::mutex> lock(e->mtx);
  if (!e->interp) return nullptr;
  const jsize kpLen = env->GetArrayLength(kpsXYJ);
  const int n = std::min((int)count, (int)(kpLen / 2));
  if (n <= 0) return nullptr;

  if (grayJ != nullptr) {
    if (e->desc_interp && e->desc_in_img && e->desc_out) {
      auto t0 = std::chrono::steady_clock::now();
      if (e->desc_in_is_int16) {
        auto* inPtr = static_cast<int16_t*>(TfLiteTensorData(e->desc_in_img));
        if (!inPtr || !fillGrayInputInt16(env, grayJ, inPtr, e->desc_in_scale, e->desc_in_zp)) return nullptr;
      } else {
        float* directDescIn = static_cast<float*>(TfLiteTensorData(e->desc_in_img));
        if (!fillGrayInput(env, grayJ, directDescIn, e->img_buf)) return nullptr;
        if (!directDescIn) {
          if (TfLiteTensorCopyFromBuffer(e->desc_in_img, e->img_buf.data(), (size_t)WH * sizeof(float)) != kTfLiteOk) return nullptr;
        }
      }
      auto t1 = std::chrono::steady_clock::now();
      if (TfLiteInterpreterInvoke(e->desc_interp) != kTfLiteOk) return nullptr;
      auto t2 = std::chrono::steady_clock::now();
      const auto* rawOut = static_cast<const float*>(TfLiteTensorData(e->desc_out));
      if (!rawOut) return nullptr;
      l2NormalizeDescGrid(e->de_buf.data(), rawOut);
      auto t3 = std::chrono::steady_clock::now();
      static int s_desc_log = 0;
      if (++s_desc_log % 30 == 1) {
        LOG("XFeatDesc [%s] prep=%.2fms infer=%.2fms l2=%.2fms",
            e->descBackendName.c_str(),
            std::chrono::duration<double, std::milli>(t1 - t0).count(),
            std::chrono::duration<double, std::milli>(t2 - t1).count(),
            std::chrono::duration<double, std::milli>(t3 - t2).count());
      }
    } else {
      float* directIn = static_cast<float*>(TfLiteTensorData(e->in_img));
      if (!fillGrayInput(env, grayJ, directIn, e->img_buf)) return nullptr;
      if (!directIn) {
        if (TfLiteTensorCopyFromBuffer(e->in_img, e->img_buf.data(), (size_t)WH * sizeof(float)) != kTfLiteOk) return nullptr;
      }
      if (TfLiteInterpreterInvoke(e->interp) != kTfLiteOk) return nullptr;
      if (TfLiteTensorCopyToBuffer(e->out_desc, e->de_buf.data(), (size_t)DESC_SIZE * sizeof(float)) != kTfLiteOk) return nullptr;
    }
  }

  std::vector<float> kps((size_t)n * 2);
  env->GetFloatArrayRegion(kpsXYJ, 0, (jsize)(n * 2), kps.data());

  std::vector<float> descOut((size_t)n * DESC_DIM);
  for (int i = 0; i < n; ++i) {
    sampleDescriptorBicubic(e->de_buf.data(), kps[2 * i], kps[2 * i + 1], descOut.data() + (size_t)i * DESC_DIM);
  }

  jfloatArray arr = env->NewFloatArray((jsize)descOut.size());
  if (!arr) return nullptr;
  env->SetFloatArrayRegion(arr, 0, (jsize)descOut.size(), descOut.data());
  return arr;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_SpTflite_backendName(JNIEnv* env, jclass, jlong handle) {
  { intptr_t hi = reinterpret_cast<intptr_t>(handle); if (hi >= -4 && hi <= 0) return env->NewStringUTF("OFF"); }
  auto* e = reinterpret_cast<Engine*>(handle);
  return env->NewStringUTF(e ? e->backendName.c_str() : "OFF");
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_SpTflite_close(JNIEnv*, jclass, jlong handle) {
  { intptr_t hi = reinterpret_cast<intptr_t>(handle); if (hi >= -4 && hi <= 0) return; }
  auto* e = reinterpret_cast<Engine*>(handle);
  if (!e) return;
  {
    std::lock_guard<std::mutex> lock(e->mtx);
    if (e->desc_interp) TfLiteInterpreterDelete(e->desc_interp);
    if (e->desc_qnn) TfLiteQnnDelegateDelete(e->desc_qnn);
    if (e->desc_model) TfLiteModelDelete(e->desc_model);
    if (e->interp) TfLiteInterpreterDelete(e->interp);
    if (e->qnn) TfLiteQnnDelegateDelete(e->qnn);
    if (e->model) TfLiteModelDelete(e->model);
    e->desc_interp = nullptr;
    e->interp = nullptr;
  }
  delete e;
}
