#include "offline_raco_aliked_lg.h"

#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)

#include <android/log.h>
#include <sys/stat.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "QnnTFLiteDelegate.h"
#include "raco_aliked_lg_wpos.h"
#include "tensorflow/lite/core/c/c_api.h"

#define OFFLINE_LOG(...) __android_log_print(ANDROID_LOG_INFO, "OfflineFP16", __VA_ARGS__)
#define OFFLINE_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "OfflineFP16", __VA_ARGS__)

namespace supervins {

namespace {

using Clock = std::chrono::steady_clock;

inline double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline bool fileExists(const std::string& p) {
  if (p.empty()) return false;
  struct stat st {};
  return stat(p.c_str(), &st) == 0 && st.st_size > 1024;
}

inline std::string parentDir(const std::string& p) {
  auto pos = p.find_last_of('/');
  return (pos != std::string::npos) ? p.substr(0, pos) : std::string(".");
}

/// Crisp area-averaged (exact integer box, fractional INTER_AREA box for >1.5x downscale,
/// or pixel-centered bilinear) resample to arbitrary `(dstW, dstH)` RGB-replicated float32 [0, 1]
/// NHWC buffer AND/OR uint8 gray buffer.
void resampleLuma(
    const uint8_t* src,
    int srcW,
    int srcH,
    int dstW,
    int dstH,
    float* dstRgbF32,       // optional: dstW*dstH*3 float32 in [0, 1]
    uint8_t* dstGrayU8) {   // optional: dstW*dstH uint8
  constexpr float kInv255 = 1.0f / 255.0f;

  if (srcW == dstW && srcH == dstH) {
    if (dstGrayU8) std::memcpy(dstGrayU8, src, (size_t)dstW * dstH);
    if (dstRgbF32) {
      for (int i = 0; i < dstW * dstH; ++i) {
        const float v = src[i] * kInv255;
        dstRgbF32[i * 3 + 0] = v;
        dstRgbF32[i * 3 + 1] = v;
        dstRgbF32[i * 3 + 2] = v;
      }
    }
    return;
  }

  // Exact integer box filter fast path (e.g. 1920x1440 -> 640x480 is 3x3; 1280x960 -> 640x480 is 2x2).
  if ((srcW % dstW) == 0 && (srcH % dstH) == 0 && (srcW / dstW) == (srcH / dstH)) {
    const int f = srcW / dstW;
    const float invArea = 1.0f / float(f * f);
    const float invArea255 = invArea * kInv255;
    for (int y = 0; y < dstH; ++y) {
      const int sy0 = y * f;
      for (int x = 0; x < dstW; ++x) {
        const int sx0 = x * f;
        int sum = 0;
        for (int dy = 0; dy < f; ++dy) {
          const uint8_t* row = src + (size_t)(sy0 + dy) * srcW + sx0;
          for (int dx = 0; dx < f; ++dx) sum += row[dx];
        }
        const int outIdx = y * dstW + x;
        if (dstGrayU8) {
          int v = (int)std::lrintf(sum * invArea);
          dstGrayU8[outIdx] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
        }
        if (dstRgbF32) {
          const float vf = sum * invArea255;
          dstRgbF32[outIdx * 3 + 0] = vf;
          dstRgbF32[outIdx * 3 + 1] = vf;
          dstRgbF32[outIdx * 3 + 2] = vf;
        }
      }
    }
    return;
  }

  // Exact fractional INTER_AREA box filter when downscaling by >= 1.5x (e.g. 1920x1440 -> 896x672)
  // so high-frequency texture never aliases while preserving exact pixel-center alignment.
  if (srcW * 2 >= dstW * 3 && srcH * 2 >= dstH * 3) {
    const float scaleX = float(srcW) / float(dstW);
    const float scaleY = float(srcH) / float(dstH);
    const float invArea = 1.0f / (scaleX * scaleY);
    for (int y = 0; y < dstH; ++y) {
      const float yLo = float(y) * scaleY;
      const float yHi = float(y + 1) * scaleY;
      const int iy0 = std::max(0, (int)std::floor(yLo));
      const int iy1 = std::min(srcH - 1, (int)std::ceil(yHi) - 1);
      for (int x = 0; x < dstW; ++x) {
        const float xLo = float(x) * scaleX;
        const float xHi = float(x + 1) * scaleX;
        const int ix0 = std::max(0, (int)std::floor(xLo));
        const int ix1 = std::min(srcW - 1, (int)std::ceil(xHi) - 1);
        float sum = 0.0f;
        for (int sy = iy0; sy <= iy1; ++sy) {
          const float wy = std::min(float(sy + 1), yHi) - std::max(float(sy), yLo);
          const uint8_t* row = src + (size_t)sy * srcW;
          float rowSum = 0.0f;
          for (int sx = ix0; sx <= ix1; ++sx) {
            const float wx = std::min(float(sx + 1), xHi) - std::max(float(sx), xLo);
            rowSum += wx * float(row[sx]);
          }
          sum += wy * rowSum;
        }
        const float val = sum * invArea;
        const int outIdx = y * dstW + x;
        if (dstGrayU8) {
          int v = (int)std::lrintf(val);
          dstGrayU8[outIdx] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
        }
        if (dstRgbF32) {
          const float vf = val * kInv255;
          dstRgbF32[outIdx * 3 + 0] = vf;
          dstRgbF32[outIdx * 3 + 1] = vf;
          dstRgbF32[outIdx * 3 + 2] = vf;
        }
      }
    }
    return;
  }

  // Pixel-centered bilinear resample (handles 960x720 -> 896x672 and 960x720 -> 640x480 cleanly).
  const float scaleX = float(srcW) / float(dstW);
  const float scaleY = float(srcH) / float(dstH);
  for (int y = 0; y < dstH; ++y) {
    const float sy = std::clamp((y + 0.5f) * scaleY - 0.5f, 0.0f, float(srcH - 1));
    const int y0 = (int)std::floor(sy);
    const int y1 = std::min(srcH - 1, y0 + 1);
    const float ty = sy - float(y0);
    const uint8_t* r0 = src + (size_t)y0 * srcW;
    const uint8_t* r1 = src + (size_t)y1 * srcW;
    for (int x = 0; x < dstW; ++x) {
      const float sx = std::clamp((x + 0.5f) * scaleX - 0.5f, 0.0f, float(srcW - 1));
      const int x0 = (int)std::floor(sx);
      const int x1 = std::min(srcW - 1, x0 + 1);
      const float tx = sx - float(x0);
      const float top = (1.0f - tx) * r0[x0] + tx * r0[x1];
      const float bot = (1.0f - tx) * r1[x0] + tx * r1[x1];
      const float val = (1.0f - ty) * top + ty * bot;
      const int outIdx = y * dstW + x;
      if (dstGrayU8) {
        int v = (int)std::lrintf(val);
        dstGrayU8[outIdx] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
      }
      if (dstRgbF32) {
        const float vf = val * kInv255;
        dstRgbF32[outIdx * 3 + 0] = vf;
        dstRgbF32[outIdx * 3 + 1] = vf;
        dstRgbF32[outIdx * 3 + 2] = vf;
      }
    }
  }
}

struct TflSlot {
  TfLiteModel* model = nullptr;
  TfLiteDelegate* qnn = nullptr;
  TfLiteInterpreter* interp = nullptr;
  std::string backend = "OFF";
  bool ready = false;

  void destroyInterp() {
    if (interp) { TfLiteInterpreterDelete(interp); interp = nullptr; }
    if (qnn) { TfLiteQnnDelegateDelete(qnn); qnn = nullptr; }
    ready = false;
    backend = "OFF";
  }

  void destroyAll() {
    destroyInterp();
    if (model) { TfLiteModelDelete(model); model = nullptr; }
  }
};

// Keys cubic kernel (a = -0.75) matching sp_tflite.cpp & PyTorch bicubic align_corners=False.
inline float cubicWeight(float x) {
  constexpr float a = -0.75f;
  const float ax = std::fabs(x);
  if (ax <= 1.0f) return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
  if (ax < 2.0f) return ((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a;
  return 0.0f;
}

void l2NormalizeXFeatGrid(float* dst, const float* src) {
  constexpr int kCells = 60 * 80;
  constexpr int kDim = 64;
  constexpr float kEps = 1e-4f;
  for (int cell = 0; cell < kCells; ++cell) {
    const float* s = src + (size_t)cell * kDim;
    float* d = dst + (size_t)cell * kDim;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int c = 0; c < kDim; c += 8) {
      float32x4_t v0 = vld1q_f32(s + c);
      float32x4_t v1 = vld1q_f32(s + c + 4);
      acc0 = vmlaq_f32(acc0, v0, v0);
      acc1 = vmlaq_f32(acc1, v1, v1);
    }
    const float sumSq = vaddvq_f32(vaddq_f32(acc0, acc1)) + kEps;
    const float32x4_t invN = vdupq_n_f32(1.0f / std::sqrt(sumSq));
    for (int c = 0; c < kDim; c += 8) {
      vst1q_f32(d + c, vmulq_f32(vld1q_f32(s + c), invN));
      vst1q_f32(d + c + 4, vmulq_f32(vld1q_f32(s + c + 4), invN));
    }
#else
    float sumSq = kEps;
    for (int c = 0; c < kDim; ++c) sumSq += s[c] * s[c];
    const float invN = 1.0f / std::sqrt(sumSq);
    for (int c = 0; c < kDim; ++c) d[c] = s[c] * invN;
#endif
  }
}

void sampleXFeatBicubic64(const float* descNhwc, float x, float y, float* out) {
  constexpr int kW = 640, kH = 480, kDW = 80, kDH = 60, kDim = 64;
  // Exact align_corners=False pixel-center mapping matching RaCo/ALIKED kp640 coordinates.
  const float fx = (x + 0.5f) * (float(kDW) / float(kW)) - 0.5f;
  const float fy = (y + 0.5f) * (float(kDH) / float(kH)) - 0.5f;
  const int ix = (int)std::floor(fx);
  const int iy = (int)std::floor(fy);
  const float tx = fx - float(ix);
  const float ty = fy - float(iy);

  float wx[4], wy[4];
  for (int k = 0; k < 4; ++k) {
    wx[k] = cubicWeight(float(k - 1) - tx);
    wy[k] = cubicWeight(float(k - 1) - ty);
  }

  float acc[kDim] = {};
  for (int j = 0; j < 4; ++j) {
    const int yy = iy + j - 1;
    if (yy < 0 || yy >= kDH) continue;
    const float wj = wy[j];
    const float* rowPtr = descNhwc + (size_t)yy * kDW * kDim;
    for (int i = 0; i < 4; ++i) {
      const int xx = ix + i - 1;
      if (xx < 0 || xx >= kDW) continue;
      const float w = wj * wx[i];
      const float* cell = rowPtr + (size_t)xx * kDim;
      for (int c = 0; c < kDim; ++c) acc[c] += cell[c] * w;
    }
  }
  double n2 = 0.0;
  for (int c = 0; c < kDim; ++c) n2 += double(acc[c]) * double(acc[c]);
  const float invN = float(1.0 / (std::sqrt(n2) + 1e-9));
  for (int c = 0; c < kDim; ++c) out[c] = acc[c] * invN;
}

}  // namespace

struct OfflineRacoAlikedLg::Impl {
  std::mutex mtx;
  std::string libDir;
  std::string racoPath;
  std::string alikedPath;
  std::string lgPath;
  std::string xfeatDescPath;

  TflSlot raco;
  TflSlot aliked;
  TflSlot lg;
  TflSlot xfeat;
  bool loadedModeKnown = false;
  bool loadedPreferGpuFp32 = true;

  // Dynamic extraction resolution read from loaded RaCo/ALIKED model tensors (e.g. 896x672).
  int ext_w = kImgW;
  int ext_h = kImgH;

  // Bound tensor pointers
  TfLiteTensor* raco_in = nullptr;
  const TfLiteTensor* raco_out = nullptr;

  TfLiteTensor* ak_in_img = nullptr;
  TfLiteTensor* ak_in_kpts = nullptr;
  const TfLiteTensor* ak_out_desc = nullptr;
  int ak_max_kp = 1536;

  TfLiteTensor* lg_in_desc = nullptr;
  TfLiteTensor* lg_in_rope = nullptr;
  TfLiteTensor* lg_in_mask = nullptr;
  const TfLiteTensor* lg_out_sim = nullptr;
  const TfLiteTensor* lg_out_z01 = nullptr;
  int lg_max_kp = 1024;

  TfLiteTensor* xf_in = nullptr;
  const TfLiteTensor* xf_out = nullptr;
  bool xf_in_int16 = false;
  float xf_in_scale = 1.0f;
  int xf_in_zp = 0;

  // Reusable heap staging buffers (zero per-call allocations!)
  std::vector<float> img_rgb_buf;
  std::vector<float> raco_out_buf;
  std::vector<float> ak_kp_pad_buf;
  std::vector<float> ak_desc_buf;
  std::vector<float> lg_desc01_buf;
  std::vector<float> lg_rope01_buf;
  std::vector<float> lg_mask01_buf;
  std::vector<float> lg_sim_buf;
  std::vector<float> lg_z01_buf;
  std::vector<uint8_t> xf_gray640_buf;
  std::vector<float> xf_in_f32_buf;
  std::vector<float> xf_grid_buf;

  bool bindRaCo(TfLiteInterpreter* itp) {
    if (!itp || TfLiteInterpreterGetInputTensorCount(itp) < 1 ||
        TfLiteInterpreterGetOutputTensorCount(itp) < 1) return false;
    auto* inT = TfLiteInterpreterGetInputTensor(itp, 0);
    const auto* outT = TfLiteInterpreterGetOutputTensor(itp, 0);
    if (!inT || !outT) return false;
    if (TfLiteTensorType(inT) != kTfLiteFloat32 || TfLiteTensorType(outT) != kTfLiteFloat32) return false;
    if (TfLiteTensorNumDims(inT) != 4 || TfLiteTensorNumDims(outT) != 4) return false;
    const int h = TfLiteTensorDim(inT, 1);
    const int w = TfLiteTensorDim(inT, 2);
    if (TfLiteTensorDim(inT, 0) != 1 || TfLiteTensorDim(inT, 3) != 3) return false;
    if (w < 320 || w > 1920 || h < 240 || h > 1440 || (w % 32) != 0 || (h % 32) != 0) return false;
    if (TfLiteTensorDim(outT, 0) != 1 || TfLiteTensorDim(outT, 1) != h ||
        TfLiteTensorDim(outT, 2) != w || TfLiteTensorDim(outT, 3) != 4) return false;
    if (TfLiteTensorByteSize(inT) != (size_t)h * w * 3 * sizeof(float)) return false;
    if (TfLiteTensorByteSize(outT) != (size_t)h * w * 4 * sizeof(float)) return false;
    ext_w = w;
    ext_h = h;
    raco_in = inT;
    raco_out = outT;
    return true;
  }

  bool bindAliked(TfLiteInterpreter* itp) {
    if (!itp || TfLiteInterpreterGetInputTensorCount(itp) < 2 ||
        TfLiteInterpreterGetOutputTensorCount(itp) < 1) return false;
    TfLiteTensor* imgT = nullptr;
    TfLiteTensor* kpT = nullptr;
    int maxKp = 0;
    for (int i = 0; i < TfLiteInterpreterGetInputTensorCount(itp); ++i) {
      auto* t = TfLiteInterpreterGetInputTensor(itp, i);
      if (!t || TfLiteTensorType(t) != kTfLiteFloat32) continue;
      const int nd = TfLiteTensorNumDims(t);
      if (nd == 4 && TfLiteTensorDim(t, 1) == ext_h && TfLiteTensorDim(t, 2) == ext_w && TfLiteTensorDim(t, 3) == 3) {
        imgT = t;
      } else if (nd == 3 && TfLiteTensorDim(t, 2) == 2) {
        kpT = t;
        maxKp = TfLiteTensorDim(t, 1);
      }
    }
    const auto* outT = TfLiteInterpreterGetOutputTensor(itp, 0);
    if (!imgT || !kpT || !outT || maxKp < 256 || maxKp > 4096) return false;
    if (TfLiteTensorByteSize(outT) != (size_t)maxKp * kAlikedDescDim * sizeof(float)) return false;
    ak_in_img = imgT;
    ak_in_kpts = kpT;
    ak_out_desc = outT;
    ak_max_kp = maxKp;
    return true;
  }

  bool bindLg(TfLiteInterpreter* itp) {
    if (!itp || TfLiteInterpreterGetInputTensorCount(itp) < 3 ||
        TfLiteInterpreterGetOutputTensorCount(itp) < 2) return false;
    TfLiteTensor *dT = nullptr, *rT = nullptr, *mT = nullptr;
    int maxKp = 0;
    for (int i = 0; i < TfLiteInterpreterGetInputTensorCount(itp); ++i) {
      auto* t = TfLiteInterpreterGetInputTensor(itp, i);
      if (!t || TfLiteTensorType(t) != kTfLiteFloat32 || TfLiteTensorNumDims(t) != 4) continue;
      const int d1 = TfLiteTensorDim(t, 1);
      const int d2 = TfLiteTensorDim(t, 2);
      const int d3 = TfLiteTensorDim(t, 3);
      if (d1 == 2 && d3 == kAlikedDescDim) {
        dT = t;
        maxKp = d2;
      } else if (d1 == 4 && d3 == 64) {
        rT = t;
      } else if (d1 == 2 && d2 == 1) {
        mT = t;
      }
    }
    const TfLiteTensor *sT = nullptr, *zT = nullptr;
    for (int i = 0; i < TfLiteInterpreterGetOutputTensorCount(itp); ++i) {
      const auto* t = TfLiteInterpreterGetOutputTensor(itp, i);
      if (!t || TfLiteTensorType(t) != kTfLiteFloat32 || TfLiteTensorNumDims(t) != 3) continue;
      const int d1 = TfLiteTensorDim(t, 1);
      const int d2 = TfLiteTensorDim(t, 2);
      if (d1 == maxKp && d2 == maxKp) sT = t;
      else if (d1 == 2 && d2 == maxKp) zT = t;
    }
    if (!dT || !rT || !mT || !sT || !zT || maxKp < 256 || maxKp > 4096) return false;
    if (TfLiteTensorDim(rT, 2) != maxKp || TfLiteTensorDim(mT, 3) != maxKp) return false;
    lg_in_desc = dT;
    lg_in_rope = rT;
    lg_in_mask = mT;
    lg_out_sim = sT;
    lg_out_z01 = zT;
    lg_max_kp = maxKp;
    return true;
  }

  static void fillTestCheckerImage(std::vector<float>& buf, int w, int h) {
    buf.resize((size_t)h * w * 3);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const float u = float(x) / float(w - 1);
        const float v = float(y) / float(h - 1);
        const float c1 = (((x / 16) + (y / 16)) & 1) ? 0.85f : 0.15f;
        const float c2 = (((x / 7) ^ (y / 9)) & 1) ? 0.12f : -0.12f;
        const float g = std::clamp(0.55f * c1 + 0.30f * (0.5f * u + 0.5f * v) + c2, 0.0f, 1.0f);
        const size_t idx = ((size_t)y * w + x) * 3;
        buf[idx + 0] = g;
        buf[idx + 1] = g;
        buf[idx + 2] = g;
      }
    }
  }

  bool sanityRaCo() {
    fillTestCheckerImage(img_rgb_buf, ext_w, ext_h);
    raco_out_buf.resize((size_t)ext_h * ext_w * 4);
    if (TfLiteTensorCopyFromBuffer(raco_in, img_rgb_buf.data(), img_rgb_buf.size() * sizeof(float)) != kTfLiteOk) return false;
    if (TfLiteInterpreterInvoke(raco.interp) != kTfLiteOk) return false;
    if (TfLiteTensorCopyToBuffer(raco_out, raco_out_buf.data(), raco_out_buf.size() * sizeof(float)) != kTfLiteOk) return false;
    double mn = 1e30, mx = -1e30;
    for (size_t i = 0; i < (size_t)ext_h * ext_w; i += 19) {
      const float* p = raco_out_buf.data() + i * 4;
      for (int c = 0; c < 4; ++c) if (!std::isfinite(p[c])) return false;
      if (p[0] < mn) mn = p[0];
      if (p[0] > mx) mx = p[0];
    }
    return (mx - mn) > 1e-2;
  }

  bool sanityAliked() {
    fillTestCheckerImage(img_rgb_buf, ext_w, ext_h);
    ak_kp_pad_buf.assign((size_t)ak_max_kp * 2, 0.0f);
    for (int i = 0; i < ak_max_kp; ++i) {
      ak_kp_pad_buf[i * 2 + 0] = 20.0f + float((i * 37) % (ext_w - 40));
      ak_kp_pad_buf[i * 2 + 1] = 20.0f + float((i * 29) % (ext_h - 40));
    }
    ak_desc_buf.resize((size_t)ak_max_kp * kAlikedDescDim);
    if (TfLiteTensorCopyFromBuffer(ak_in_img, img_rgb_buf.data(), img_rgb_buf.size() * sizeof(float)) != kTfLiteOk) return false;
    if (TfLiteTensorCopyFromBuffer(ak_in_kpts, ak_kp_pad_buf.data(), ak_kp_pad_buf.size() * sizeof(float)) != kTfLiteOk) return false;
    if (TfLiteInterpreterInvoke(aliked.interp) != kTfLiteOk) return false;
    if (TfLiteTensorCopyToBuffer(ak_out_desc, ak_desc_buf.data(), ak_desc_buf.size() * sizeof(float)) != kTfLiteOk) return false;
    // Check unit-norm and non-degenerate descriptors across distinct sample points
    double n0 = 0.0, dot01 = 0.0;
    for (int c = 0; c < kAlikedDescDim; ++c) {
      const float a = ak_desc_buf[c];
      const float b = ak_desc_buf[kAlikedDescDim + c];
      if (!std::isfinite(a) || !std::isfinite(b)) return false;
      n0 += double(a) * double(a);
      dot01 += double(a) * double(b);
    }
    return std::fabs(n0 - 1.0) < 0.05 && dot01 < 0.999;
  }

  bool sanityLg() {
    const int K = lg_max_kp;
    lg_desc01_buf.assign((size_t)2 * K * kAlikedDescDim, 0.0f);
    lg_rope01_buf.assign((size_t)4 * K * 64, 0.0f);
    lg_mask01_buf.assign((size_t)2 * K, -1000.0f);
    for (int i = 0; i < 64; ++i) {
      lg_mask01_buf[i] = 0.0f;
      lg_mask01_buf[K + i] = 0.0f;
      const float inv = 1.0f / std::sqrt(128.0f);
      for (int c = 0; c < kAlikedDescDim; ++c) {
        const float v = (((i * 7 + c * 3) & 3) - 1.5f) * inv;
        lg_desc01_buf[(size_t)i * kAlikedDescDim + c] = v;
        lg_desc01_buf[(size_t)(K + i) * kAlikedDescDim + c] = v;
      }
      for (int c = 0; c < 64; ++c) {
        lg_rope01_buf[(size_t)i * 64 + c] = 1.0f;
        lg_rope01_buf[(size_t)(2 * K + i) * 64 + c] = 1.0f;
      }
    }
    lg_sim_buf.resize((size_t)K * K);
    lg_z01_buf.resize((size_t)2 * K);
    if (TfLiteTensorCopyFromBuffer(lg_in_desc, lg_desc01_buf.data(), lg_desc01_buf.size() * sizeof(float)) != kTfLiteOk) return false;
    if (TfLiteTensorCopyFromBuffer(lg_in_rope, lg_rope01_buf.data(), lg_rope01_buf.size() * sizeof(float)) != kTfLiteOk) return false;
    if (TfLiteTensorCopyFromBuffer(lg_in_mask, lg_mask01_buf.data(), lg_mask01_buf.size() * sizeof(float)) != kTfLiteOk) return false;
    if (TfLiteInterpreterInvoke(lg.interp) != kTfLiteOk) return false;
    if (TfLiteTensorCopyToBuffer(lg_out_sim, lg_sim_buf.data(), lg_sim_buf.size() * sizeof(float)) != kTfLiteOk) return false;
    if (TfLiteTensorCopyToBuffer(lg_out_z01, lg_z01_buf.data(), lg_z01_buf.size() * sizeof(float)) != kTfLiteOk) return false;
    // Identical inputs must have higher diagonal similarity than off-diagonal!
    double diagSum = 0.0, offSum = 0.0;
    for (int i = 0; i < 32; ++i) {
      const float d = lg_sim_buf[(size_t)i * K + i];
      const float o = lg_sim_buf[(size_t)i * K + ((i + 1) % 32)];
      if (!std::isfinite(d) || !std::isfinite(o) || !std::isfinite(lg_z01_buf[i])) return false;
      diagSum += d;
      offSum += o;
    }
    return diagSum > offSum + 1.0;
  }

  enum class SlotPrecision {
    kGpuFp32First,      // Full FP32 on Adreno GPU (RaCo keypoints & ALIKED descriptors) -> HTP-FP16 -> GPU-FP16 -> CPU
    kHtpFp16ThenGpuFp32,// Mixed FP32/FP16: Hexagon NPU FP16 (LightGlue+, 4.7x faster, 100% match parity) -> GPU-FP32 -> CPU
    kGpuFp16First,      // Fast FP16 mode (Pre-Scan BA, untouched) -> HTP-FP16 -> CPU
  };

  template <typename BindFn, typename SanityFn>
  bool initSlotCascade(
      TflSlot& slot,
      const std::string& modelPath,
      const char* tag,
      const char* cacheToken,
      SlotPrecision precision,
      BindFn&& bindFn,
      SanityFn&& sanityFn) {
    slot.destroyAll();
    if (!fileExists(modelPath)) {
      OFFLINE_LOGW("%s model missing: %s", tag, modelPath.c_str());
      return false;
    }
    slot.model = TfLiteModelCreateFromFile(modelPath.c_str());
    if (!slot.model) {
      OFFLINE_LOGW("%s TfLiteModelCreateFromFile failed: %s", tag, modelPath.c_str());
      return false;
    }

    const std::string baseDir = parentDir(modelPath);
    const std::string gpuFp32CacheDir = baseDir + "/qnn-gpu-fp32-cache";
    const std::string gpuFp16CacheDir = baseDir + "/qnn-gpu-cache";
    const std::string htpCacheDir = baseDir + "/qnn-cache";
    mkdir(gpuFp32CacheDir.c_str(), 0755);
    mkdir(gpuFp16CacheDir.c_str(), 0755);
    mkdir(htpCacheDir.c_str(), 0755);

    auto tryQnn = [&](const char* label, TfLiteQnnDelegateOptions& qopt) -> bool {
      auto t0 = Clock::now();
      TfLiteDelegate* del = TfLiteQnnDelegateCreate(&qopt);
      if (!del) return false;
      auto* opts = TfLiteInterpreterOptionsCreate();
      TfLiteInterpreterOptionsSetNumThreads(opts, 4);
      TfLiteInterpreterOptionsAddDelegate(opts, del);
      TfLiteInterpreter* itp = TfLiteInterpreterCreate(slot.model, opts);
      TfLiteInterpreterOptionsDelete(opts);
      if (itp && TfLiteInterpreterAllocateTensors(itp) == kTfLiteOk) {
        slot.qnn = del;
        slot.interp = itp;
        slot.backend = label;
        if (bindFn(itp) && sanityFn()) {
          slot.ready = true;
          OFFLINE_LOG("%s ready on %s in %.0f ms", tag, label, msSince(t0));
          return true;
        }
        OFFLINE_LOGW("%s %s failed bind/sanity check", tag, label);
        slot.destroyInterp();
        return false;
      }
      if (itp) TfLiteInterpreterDelete(itp);
      TfLiteQnnDelegateDelete(del);
      return false;
    };

    auto tryGpuFp32 = [&]() -> bool {
      if (libDir.empty()) return false;
      const std::string gpuLib = libDir + "/libQnnGpu.so";
      auto qopt = TfLiteQnnDelegateOptionsDefault();
      qopt.backend_type = kGpuBackend;
      qopt.library_path = gpuLib.c_str();
      qopt.gpu_options.precision = kGpuFp32;
      qopt.gpu_options.performance_mode = kGpuHigh;
      qopt.gpu_options.kernel_repo_dir = gpuFp32CacheDir.c_str();
      qopt.log_level = kLogLevelWarn;
      return tryQnn("QNN-GPU-FP32", qopt);
    };

    auto tryGpuFp16 = [&]() -> bool {
      if (libDir.empty()) return false;
      const std::string gpuLib = libDir + "/libQnnGpu.so";
      auto qopt = TfLiteQnnDelegateOptionsDefault();
      qopt.backend_type = kGpuBackend;
      qopt.library_path = gpuLib.c_str();
      qopt.gpu_options.precision = kGpuFp16;
      qopt.gpu_options.performance_mode = kGpuHigh;
      qopt.gpu_options.kernel_repo_dir = gpuFp16CacheDir.c_str();
      qopt.log_level = kLogLevelWarn;
      return tryQnn("QNN-GPU-FP16", qopt);
    };

    auto tryHtpFp16 = [&]() -> bool {
      if (libDir.empty()) return false;
      const std::string htpLib = libDir + "/libQnnHtp.so";
      auto runHtpPd = [&](const char* label, TfLiteQnnDelegateHtpPdSession pd, const char* pdSuffix) -> bool {
        const std::string tok = std::string(cacheToken) + "_htp_fp16_" + pdSuffix;
        auto qopt = TfLiteQnnDelegateOptionsDefault();
        qopt.backend_type = kHtpBackend;
        qopt.library_path = htpLib.c_str();
        qopt.skel_library_dir = libDir.c_str();
        qopt.cache_dir = htpCacheDir.c_str();
        qopt.model_token = tok.c_str();
        qopt.htp_options.performance_mode = kHtpBurst;
        qopt.htp_options.precision = kHtpFp16;
        qopt.htp_options.pd_session = pd;
        qopt.htp_options.useConvHmx = true;
        qopt.htp_options.useFoldRelu = true;
        qopt.htp_options.vtcm_size = 8;
        qopt.htp_options.num_hvx_threads = 4;
        qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
        qopt.graph_priority = kQnnPriorityHigh;
        qopt.log_level = kLogLevelWarn;
        return tryQnn(label, qopt);
      };
      if (runHtpPd("QNN-HTP-FP16", kHtpUnsignedPd, "u")) return true;
      return runHtpPd("QNN-HTP-FP16-Signed", kHtpSignedPd, "s");
    };

    bool ok = false;
    switch (precision) {
      case SlotPrecision::kGpuFp32First:
        // Post-Scan Global BA extractors (RaCo, ALIKED): full FP32 on Adreno GPU first.
        ok = tryGpuFp32();
        if (!ok) ok = tryHtpFp16();
        if (!ok) ok = tryGpuFp16();
        break;
      case SlotPrecision::kHtpFp16ThenGpuFp32:
        // Post-Scan Global BA matcher (LightGlue+): Hexagon NPU FP16 first (181 ms vs 845 ms GPU-FP32,
        // 720/720 exact match parity vs CPU-FP32), falling back directly to GPU-FP32 / CPU-FP32
        // (skipping GPU-FP16/GPU-HYBRID which add noise on Adreno).
        ok = tryHtpFp16();
        if (!ok) ok = tryGpuFp32();
        break;
      case SlotPrecision::kGpuFp16First:
        ok = tryGpuFp16();
        if (!ok) ok = tryHtpFp16();
        break;
    }

    if (!ok) {
      auto t0 = Clock::now();
      auto* opts = TfLiteInterpreterOptionsCreate();
      TfLiteInterpreterOptionsSetNumThreads(opts, 4);
      TfLiteInterpreter* itp = TfLiteInterpreterCreate(slot.model, opts);
      TfLiteInterpreterOptionsDelete(opts);
      if (itp && TfLiteInterpreterAllocateTensors(itp) == kTfLiteOk) {
        slot.interp = itp;
        slot.backend = "CPU-XNNPACK-FP32";
        if (bindFn(itp) && sanityFn()) {
          slot.ready = true;
          OFFLINE_LOG("%s ready on CPU-XNNPACK-FP32 in %.0f ms", tag, msSince(t0));
          return true;
        }
        slot.destroyInterp();
      } else if (itp) {
        TfLiteInterpreterDelete(itp);
      }
    }
    if (!ok) {
      slot.destroyAll();
    }
    return slot.ready;
  }

  bool ensureXFeatLoadedLocked() {
    if (xfeat.ready) return true;
    if (!fileExists(xfeatDescPath)) return false;
    xfeat.destroyAll();
    xfeat.model = TfLiteModelCreateFromFile(xfeatDescPath.c_str());
    if (!xfeat.model) return false;
    auto* opts = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetNumThreads(opts, 4);
    xfeat.interp = TfLiteInterpreterCreate(xfeat.model, opts);
    TfLiteInterpreterOptionsDelete(opts);
    if (!xfeat.interp || TfLiteInterpreterAllocateTensors(xfeat.interp) != kTfLiteOk) {
      xfeat.destroyAll();
      return false;
    }
    if (TfLiteInterpreterGetInputTensorCount(xfeat.interp) < 1 ||
        TfLiteInterpreterGetOutputTensorCount(xfeat.interp) < 1) {
      xfeat.destroyAll();
      return false;
    }
    xf_in = TfLiteInterpreterGetInputTensor(xfeat.interp, 0);
    xf_out = TfLiteInterpreterGetOutputTensor(xfeat.interp, 0);
    if (!xf_in || !xf_out) {
      xfeat.destroyAll();
      return false;
    }
    const TfLiteType inTy = TfLiteTensorType(xf_in);
    const bool isI16 = (inTy == kTfLiteInt16);
    const bool isF32 = (inTy == kTfLiteFloat32);
    if (!isI16 && !isF32) {
      xfeat.destroyAll();
      return false;
    }
    constexpr size_t kWh = (size_t)kImgW * kImgH;
    constexpr size_t kDescGrid = 60u * 80u * 64u;
    if (TfLiteTensorByteSize(xf_in) != kWh * (isI16 ? sizeof(int16_t) : sizeof(float)) ||
        TfLiteTensorByteSize(xf_out) != kDescGrid * sizeof(float)) {
      xfeat.destroyAll();
      return false;
    }
    xf_in_int16 = isI16;
    if (isI16) {
      const TfLiteQuantizationParams qp = TfLiteTensorQuantizationParams(xf_in);
      xf_in_scale = (qp.scale > 0.0f) ? qp.scale : (1.0f / 4096.0f);
      xf_in_zp = qp.zero_point;
    } else {
      xf_in_scale = 1.0f;
      xf_in_zp = 0;
    }
    xf_gray640_buf.resize(kWh);
    xf_in_f32_buf.resize(kWh);
    xf_grid_buf.resize(kDescGrid);
    xfeat.backend = "CPU-XNNPACK";
    xfeat.ready = true;
    OFFLINE_LOG("Offline private XFeatDesc64 stamper ready (CPU-XNNPACK, in=%s)",
                isI16 ? "int16" : "fp32");
    return true;
  }

  bool ensureLoadedLocked(bool preferGpuFp32) {
    if (raco.ready && aliked.ready && lg.ready && loadedModeKnown && loadedPreferGpuFp32 == preferGpuFp32) {
      return true;
    }
    if (!fileExists(racoPath) || !fileExists(alikedPath) || !fileExists(lgPath)) {
      return false;
    }
    if (loadedModeKnown && loadedPreferGpuFp32 != preferGpuFp32) {
      OFFLINE_LOG("Switching offline BA delegate preference: %s -> %s",
                  loadedPreferGpuFp32 ? "FP32+HTP-FP16(mixed)" : "QNN-GPU-FP16",
                  preferGpuFp32 ? "FP32+HTP-FP16(mixed)" : "QNN-GPU-FP16");
      raco.destroyAll();
      aliked.destroyAll();
      lg.destroyAll();
      raco_in = nullptr; raco_out = nullptr;
      ak_in_img = nullptr; ak_in_kpts = nullptr; ak_out_desc = nullptr;
      lg_in_desc = nullptr; lg_in_rope = nullptr; lg_in_mask = nullptr;
      lg_out_sim = nullptr; lg_out_z01 = nullptr;
      loadedModeKnown = false;
    }
    // Post-Scan Global BA (`preferGpuFp32=true`) uses verified mixed FP32 + NPU-FP16 precision:
    //  - RaCo & ALIKED on Adreno `QNN-GPU-FP32` (score_mae=4.0e-6, ALIKED cos_min=0.999999 vs CPU-FP32)
    //  - LightGlue+ on Hexagon `QNN-HTP-FP16` (181 ms vs 845 ms GPU-FP32 = 4.7x faster, 720/720
    //    exact match parity vs CPU-FP32, with QNN-GPU-FP32 -> CPU-FP32 fallback).
    const SlotPrecision extPrec = preferGpuFp32 ? SlotPrecision::kGpuFp32First : SlotPrecision::kGpuFp16First;
    const SlotPrecision lgPrec = preferGpuFp32 ? SlotPrecision::kHtpFp16ThenGpuFp32 : SlotPrecision::kGpuFp16First;
    const bool okR = raco.ready || initSlotCascade(
        raco, racoPath, "RaCo-Offline", "offline_raco_896_fp16_v2", extPrec,
        [this](TfLiteInterpreter* itp) { return bindRaCo(itp); },
        [this]() { return sanityRaCo(); });
    if (!okR) return false;

    const bool okA = aliked.ready || initSlotCascade(
        aliked, alikedPath, "ALIKED-Offline", "offline_aliked_896_fp16_v3", extPrec,
        [this](TfLiteInterpreter* itp) { return bindAliked(itp); },
        [this]() { return sanityAliked(); });
    if (!okA) {
      raco.destroyAll();
      raco_in = nullptr; raco_out = nullptr;
      return false;
    }

    const bool okL = lg.ready || initSlotCascade(
        lg, lgPath, "LightGlue+-Offline", "offline_lgplus_fp16_v1", lgPrec,
        [this](TfLiteInterpreter* itp) { return bindLg(itp); },
        [this]() { return sanityLg(); });
    if (okR && okA && okL) {
      loadedModeKnown = true;
      loadedPreferGpuFp32 = preferGpuFp32;
      return true;
    }
    raco.destroyAll();
    aliked.destroyAll();
    lg.destroyAll();
    raco_in = nullptr; raco_out = nullptr;
    ak_in_img = nullptr; ak_in_kpts = nullptr; ak_out_desc = nullptr;
    lg_in_desc = nullptr; lg_in_rope = nullptr; lg_in_mask = nullptr;
    lg_out_sim = nullptr; lg_out_z01 = nullptr;
    return false;
  }
};

OfflineRacoAlikedLg::OfflineRacoAlikedLg() : impl_(new Impl()) {}
OfflineRacoAlikedLg::~OfflineRacoAlikedLg() {
  release();
  delete impl_;
  impl_ = nullptr;
}

OfflineRacoAlikedLg& OfflineRacoAlikedLg::instance() {
  static OfflineRacoAlikedLg inst;
  return inst;
}

void OfflineRacoAlikedLg::configure(
    const std::string& libDir,
    const std::string& racoModelPath,
    const std::string& alikedModelPath,
    const std::string& lgModelPath,
    const std::string& xfeatDescModelPath) {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  impl_->libDir = libDir;
  impl_->racoPath = racoModelPath;
  impl_->alikedPath = alikedModelPath;
  impl_->lgPath = lgModelPath;
  impl_->xfeatDescPath = xfeatDescModelPath;
  OFFLINE_LOG("Configured offline FP16 models: raco=%d aliked=%d lg+=%d xfeat=%d",
              int(fileExists(racoModelPath)),
              int(fileExists(alikedModelPath)),
              int(fileExists(lgModelPath)),
              int(fileExists(xfeatDescModelPath)));
}

bool OfflineRacoAlikedLg::isConfigured() const {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  return fileExists(impl_->racoPath) &&
         fileExists(impl_->alikedPath) &&
         fileExists(impl_->lgPath);
}

bool OfflineRacoAlikedLg::ensureLoaded(bool preferGpuFp32) {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  return impl_->ensureLoadedLocked(preferGpuFp32);
}

int OfflineRacoAlikedLg::extractWidth() const {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  return impl_->ext_w;
}

int OfflineRacoAlikedLg::extractHeight() const {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  return impl_->ext_h;
}

void OfflineRacoAlikedLg::release() {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  impl_->raco.destroyAll();
  impl_->aliked.destroyAll();
  impl_->lg.destroyAll();
  impl_->xfeat.destroyAll();
  impl_->loadedModeKnown = false;
  impl_->loadedPreferGpuFp32 = true;
  impl_->ext_w = kImgW;
  impl_->ext_h = kImgH;
  impl_->raco_in = nullptr; impl_->raco_out = nullptr;
  impl_->ak_in_img = nullptr; impl_->ak_in_kpts = nullptr; impl_->ak_out_desc = nullptr;
  impl_->lg_in_desc = nullptr; impl_->lg_in_rope = nullptr; impl_->lg_in_mask = nullptr;
  impl_->lg_out_sim = nullptr; impl_->lg_out_z01 = nullptr;
  impl_->xf_in = nullptr; impl_->xf_out = nullptr;
}

bool OfflineRacoAlikedLg::extractKeyframe(
    const uint8_t* luma,
    int srcW,
    int srcH,
    int maxKp,
    std::vector<float>& outKp640,
    std::vector<float>& outCov3,
    std::vector<float>& outDesc128,
    int& outN) {
  outN = 0;
  outKp640.clear();
  outCov3.clear();
  outDesc128.clear();
  if (!luma || srcW < 64 || srcH < 64 || maxKp <= 0) return false;

  std::lock_guard<std::mutex> lk(impl_->mtx);
  if (!impl_->ensureLoadedLocked(impl_->loadedPreferGpuFp32)) return false;

  const int extW = impl_->ext_w;
  const int extH = impl_->ext_h;
  const int cap = std::min(maxKp, impl_->ak_max_kp);
  impl_->img_rgb_buf.resize((size_t)extH * extW * 3);
  resampleLuma(luma, srcW, srcH, extW, extH, impl_->img_rgb_buf.data(), nullptr);

  // 1. High-res (896x672 or 640x480) RaCo (score + full-res 2x2 Cholesky covariance)
  impl_->raco_out_buf.resize((size_t)extH * extW * 4);
  if (TfLiteTensorCopyFromBuffer(
          impl_->raco_in, impl_->img_rgb_buf.data(),
          impl_->img_rgb_buf.size() * sizeof(float)) != kTfLiteOk) return false;
  if (TfLiteInterpreterInvoke(impl_->raco.interp) != kTfLiteOk) return false;
  if (TfLiteTensorCopyToBuffer(
          impl_->raco_out, impl_->raco_out_buf.data(),
          impl_->raco_out_buf.size() * sizeof(float)) != kTfLiteOk) return false;

  // 3x3 NMS peak detection matching cvg/RaCo exactly
  const float* out = impl_->raco_out_buf.data();
  std::vector<std::pair<float, int>> peaks;
  peaks.reserve(12288);
  constexpr int kBorder = 4;
  for (int y = kBorder; y < extH - kBorder; ++y) {
    const float* rM = out + (size_t)(y - 1) * extW * 4;
    const float* r0 = out + (size_t)y * extW * 4;
    const float* rP = out + (size_t)(y + 1) * extW * 4;
    for (int x = kBorder; x < extW - kBorder; ++x) {
      const float s = r0[x * 4];
      if (!std::isfinite(s)) continue;
      if (s >= rM[(x - 1) * 4] && s >= rM[x * 4] && s >= rM[(x + 1) * 4] &&
          s >= r0[(x - 1) * 4] && s >= r0[(x + 1) * 4] &&
          s >= rP[(x - 1) * 4] && s >= rP[x * 4] && s >= rP[(x + 1) * 4]) {
        peaks.emplace_back(s, y * extW + x);
      }
    }
  }
  if (peaks.empty()) return false;

  if ((int)peaks.size() > cap) {
    std::nth_element(
        peaks.begin(), peaks.begin() + cap, peaks.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });
    peaks.resize((size_t)cap);
  }
  // Sort strictly descending by RaCo score so indices [0..lg_max_kp-1] are the top keypoints for LightGlue+!
  std::sort(peaks.begin(), peaks.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });

  const int N = (int)peaks.size();
  outKp640.resize((size_t)N * 2);
  outCov3.resize((size_t)N * 3);
  impl_->ak_kp_pad_buf.assign((size_t)impl_->ak_max_kp * 2, 0.0f);

  const float sx640 = float(kImgW) / float(extW);
  const float sy640 = float(kImgH) / float(extH);

  for (int i = 0; i < N; ++i) {
    const int y = peaks[i].second / extW;
    const int x = peaks[i].second % extW;
    float p[9];
    float mx = -1e30f;
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        const float v = out[((size_t)(y + dy) * extW + (x + dx)) * 4];
        p[(dy + 1) * 3 + (dx + 1)] = v;
        if (v > mx) mx = v;
      }
    }
    double wsum = 0.0, dxs = 0.0, dys = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        const double w = std::exp(double(p[(dy + 1) * 3 + (dx + 1)] - mx) / 0.5);
        wsum += w;
        dxs += w * dx;
        dys += w * dy;
      }
    }
    const float fx = std::clamp(float(x) + float(dxs / std::max(wsum, 1e-12)), 1.0f, float(extW - 2));
    const float fy = std::clamp(float(y) + float(dys / std::max(wsum, 1e-12)), 1.0f, float(extH - 2));
    // Match cvg/RaCo -> ALIKED.describe exact +0.5 coordinate convention in native extW x extH grid!
    impl_->ak_kp_pad_buf[i * 2 + 0] = fx + 0.5f;
    impl_->ak_kp_pad_buf[i * 2 + 1] = fy + 0.5f;

    // Map pixel-centered coordinates cleanly into canonical 640x480 space (exact RoPE & camera parity).
    outKp640[i * 2 + 0] = (fx + 0.5f) * sx640 - 0.5f;
    outKp640[i * 2 + 1] = (fy + 0.5f) * sy640 - 0.5f;

    // Bilinear sample full-res Cholesky [L11, L21, L22] -> Sigma = L * L^T, scaled to 640x480 px^2.
    const int x0 = std::max(0, std::min(extW - 2, (int)std::floor(fx)));
    const int y0 = std::max(0, std::min(extH - 2, (int)std::floor(fy)));
    const float tx = std::clamp(fx - float(x0), 0.0f, 1.0f);
    const float ty = std::clamp(fy - float(y0), 0.0f, 1.0f);
    const float* c00 = out + ((size_t)y0 * extW + x0) * 4 + 1;
    const float* c01 = out + ((size_t)y0 * extW + x0 + 1) * 4 + 1;
    const float* c10 = out + ((size_t)(y0 + 1) * extW + x0) * 4 + 1;
    const float* c11 = out + ((size_t)(y0 + 1) * extW + x0 + 1) * 4 + 1;
    float l[3];
    for (int c = 0; c < 3; ++c) {
      l[c] = (1.0f - ty) * ((1.0f - tx) * c00[c] + tx * c01[c]) +
             ty * ((1.0f - tx) * c10[c] + tx * c11[c]);
    }
    const float sxx = std::max(0.05f, l[0] * l[0]);
    const float sxy = l[0] * l[1];
    const float syy = std::max(0.05f, l[1] * l[1] + l[2] * l[2]);
    outCov3[i * 3 + 0] = std::max(0.025f, sxx * sx640 * sx640);
    outCov3[i * 3 + 1] = sxy * sx640 * sy640;
    outCov3[i * 3 + 2] = std::max(0.025f, syy * sy640 * sy640);
  }

  // 2. Full ALIKED-n16 128-D descriptors at high-res RaCo keypoints
  impl_->ak_desc_buf.resize((size_t)impl_->ak_max_kp * kAlikedDescDim);
  if (TfLiteTensorCopyFromBuffer(
          impl_->ak_in_img, impl_->img_rgb_buf.data(),
          impl_->img_rgb_buf.size() * sizeof(float)) != kTfLiteOk) return false;
  if (TfLiteTensorCopyFromBuffer(
          impl_->ak_in_kpts, impl_->ak_kp_pad_buf.data(),
          impl_->ak_kp_pad_buf.size() * sizeof(float)) != kTfLiteOk) return false;
  if (TfLiteInterpreterInvoke(impl_->aliked.interp) != kTfLiteOk) return false;
  if (TfLiteTensorCopyToBuffer(
          impl_->ak_out_desc, impl_->ak_desc_buf.data(),
          impl_->ak_desc_buf.size() * sizeof(float)) != kTfLiteOk) return false;

  outDesc128.resize((size_t)N * kAlikedDescDim);
  std::memcpy(outDesc128.data(), impl_->ak_desc_buf.data(), (size_t)N * kAlikedDescDim * sizeof(float));
  outN = N;
  return true;
}

int OfflineRacoAlikedLg::matchLightGluePlus(
    const float* kp0_640,
    const float* desc0_128,
    int n0,
    const float* kp1_640,
    const float* desc1_128,
    int n1,
    int* outPairs,
    int maxPairs,
    float scoreThresh,
    int imgW,
    int imgH) {
  if (!kp0_640 || !desc0_128 || !kp1_640 || !desc1_128 || !outPairs ||
      n0 <= 0 || n1 <= 0 || maxPairs <= 0) {
    return 0;
  }

  std::lock_guard<std::mutex> lk(impl_->mtx);
  if (!impl_->ensureLoadedLocked(impl_->loadedPreferGpuFp32)) return 0;

  const int K = impl_->lg_max_kp;
  const int m0 = std::min(n0, K);
  const int m1 = std::min(n1, K);

  impl_->lg_desc01_buf.assign((size_t)2 * K * kAlikedDescDim, 0.0f);
  impl_->lg_rope01_buf.assign((size_t)4 * K * 64, 0.0f);
  impl_->lg_mask01_buf.assign((size_t)2 * K, -1000.0f);

  std::memcpy(impl_->lg_desc01_buf.data(), desc0_128, (size_t)m0 * kAlikedDescDim * sizeof(float));
  std::memcpy(impl_->lg_desc01_buf.data() + (size_t)K * kAlikedDescDim, desc1_128, (size_t)m1 * kAlikedDescDim * sizeof(float));

  const int effW = (imgW >= 64) ? imgW : kImgW;
  const int effH = (imgH >= 64) ? imgH : kImgH;
  const float halfW = float(effW) * 0.5f;
  const float halfH = float(effH) * 0.5f;
  const float invScale = 1.0f / (float(effW > effH ? effW : effH) * 0.5f);

  auto fillRope = [&](int slot, const float* kp, int m) {
    float* cOut = impl_->lg_rope01_buf.data() + (size_t)(slot * 2 + 0) * K * 64;
    float* sOut = impl_->lg_rope01_buf.data() + (size_t)(slot * 2 + 1) * K * 64;
    float* mOut = impl_->lg_mask01_buf.data() + (size_t)slot * K;
    for (int i = 0; i < m; ++i) {
      mOut[i] = 0.0f;
      // Exact match to RaCo (+0.5) + LightGlue normalize_keypoints
      const float nx = (kp[i * 2 + 0] + 0.5f - halfW) * invScale;
      const float ny = (kp[i * 2 + 1] + 0.5f - halfH) * invScale;
      float* ci = cOut + (size_t)i * 64;
      float* si = sOut + (size_t)i * 64;
      for (int r = 0; r < kOfflineLgPosHalf; ++r) {
        const float a = nx * kOfflineLgWPos[r][0] + ny * kOfflineLgWPos[r][1];
        const float cv = std::cos(a);
        const float sv = std::sin(a);
        ci[r * 2 + 0] = cv;
        ci[r * 2 + 1] = cv;
        si[r * 2 + 0] = sv;
        si[r * 2 + 1] = sv;
      }
    }
  };
  fillRope(0, kp0_640, m0);
  fillRope(1, kp1_640, m1);

  if (TfLiteTensorCopyFromBuffer(
          impl_->lg_in_desc, impl_->lg_desc01_buf.data(),
          impl_->lg_desc01_buf.size() * sizeof(float)) != kTfLiteOk) return 0;
  if (TfLiteTensorCopyFromBuffer(
          impl_->lg_in_rope, impl_->lg_rope01_buf.data(),
          impl_->lg_rope01_buf.size() * sizeof(float)) != kTfLiteOk) return 0;
  if (TfLiteTensorCopyFromBuffer(
          impl_->lg_in_mask, impl_->lg_mask01_buf.data(),
          impl_->lg_mask01_buf.size() * sizeof(float)) != kTfLiteOk) return 0;

  if (TfLiteInterpreterInvoke(impl_->lg.interp) != kTfLiteOk) return 0;

  impl_->lg_sim_buf.resize((size_t)K * K);
  impl_->lg_z01_buf.resize((size_t)2 * K);
  if (TfLiteTensorCopyToBuffer(
          impl_->lg_out_sim, impl_->lg_sim_buf.data(),
          impl_->lg_sim_buf.size() * sizeof(float)) != kTfLiteOk) return 0;
  if (TfLiteTensorCopyToBuffer(
          impl_->lg_out_z01, impl_->lg_z01_buf.data(),
          impl_->lg_z01_buf.size() * sizeof(float)) != kTfLiteOk) return 0;

  // Exact FP32 sigmoid_log_double_softmax + mutual-NN filter over unpadded [m0, m1] block!
  const float* sim = impl_->lg_sim_buf.data();
  const float* z0 = impl_->lg_z01_buf.data();
  const float* z1 = impl_->lg_z01_buf.data() + K;

  std::vector<float> rowLse((size_t)m0, 0.0f);
  std::vector<float> colLse((size_t)m1, 0.0f);
  std::vector<float> lsig0((size_t)m0, 0.0f);
  std::vector<float> lsig1((size_t)m1, 0.0f);

  auto logSigmoid = [](float x) -> float {
    if (x >= 0.0f) return -std::log1p(std::exp(-x));
    return x - std::log1p(std::exp(x));
  };

  for (int i = 0; i < m0; ++i) {
    lsig0[i] = logSigmoid(z0[i]);
    const float* row = sim + (size_t)i * K;
    float mx = -1e30f;
    for (int j = 0; j < m1; ++j) if (row[j] > mx) mx = row[j];
    double s = 0.0;
    for (int j = 0; j < m1; ++j) s += std::exp(double(row[j] - mx));
    rowLse[i] = mx + float(std::log(std::max(s, 1e-30)));
  }

  for (int j = 0; j < m1; ++j) {
    lsig1[j] = logSigmoid(z1[j]);
    float mx = -1e30f;
    for (int i = 0; i < m0; ++i) {
      const float v = sim[(size_t)i * K + j];
      if (v > mx) mx = v;
    }
    double s = 0.0;
    for (int i = 0; i < m0; ++i) {
      s += std::exp(double(sim[(size_t)i * K + j] - mx));
    }
    colLse[j] = mx + float(std::log(std::max(s, 1e-30)));
  }

  std::vector<int> best01((size_t)m0, -1);
  std::vector<float> max01((size_t)m0, -1e30f);
  std::vector<int> best10((size_t)m1, -1);
  std::vector<float> max10((size_t)m1, -1e30f);

  for (int i = 0; i < m0; ++i) {
    const float* row = sim + (size_t)i * K;
    const float baseI = lsig0[i] - rowLse[i];
    int bi = -1;
    float bv = -1e30f;
    for (int j = 0; j < m1; ++j) {
      const float lp = 2.0f * row[j] + baseI + lsig1[j] - colLse[j];
      if (lp > bv) { bv = lp; bi = j; }
      if (lp > max10[j]) { max10[j] = lp; best10[j] = i; }
    }
    best01[i] = bi;
    max01[i] = bv;
  }

  struct ScoredPair {
    float sc;
    int i, j;
  };
  std::vector<ScoredPair> accepted;
  accepted.reserve((size_t)std::min(m0, m1));
  const float logTh = std::log(std::max(scoreThresh, 1e-6f));
  for (int i = 0; i < m0; ++i) {
    const int j = best01[i];
    if (j >= 0 && best10[j] == i && max01[i] > logTh) {
      accepted.push_back({max01[i], i, j});
    }
  }
  if ((int)accepted.size() > maxPairs) {
    std::nth_element(
        accepted.begin(), accepted.begin() + maxPairs, accepted.end(),
        [](const ScoredPair& a, const ScoredPair& b) { return a.sc > b.sc; });
    accepted.resize((size_t)maxPairs);
  }
  std::sort(accepted.begin(), accepted.end(),
            [](const ScoredPair& a, const ScoredPair& b) { return a.sc > b.sc; });

  const int cnt = (int)accepted.size();
  for (int k = 0; k < cnt; ++k) {
    outPairs[k * 2 + 0] = accepted[k].i;
    outPairs[k * 2 + 1] = accepted[k].j;
  }
  return cnt;
}

bool OfflineRacoAlikedLg::sampleXFeatDesc64(
    const uint8_t* luma,
    int srcW,
    int srcH,
    const float* kpsXY640,
    int n,
    std::vector<float>& outDesc64) {
  outDesc64.clear();
  if (!luma || srcW < 64 || srcH < 64 || !kpsXY640 || n <= 0) return false;

  std::lock_guard<std::mutex> lk(impl_->mtx);
  if (!impl_->ensureXFeatLoadedLocked()) return false;

  constexpr int kWh = kImgW * kImgH;
  resampleLuma(luma, srcW, srcH, kImgW, kImgH, nullptr, impl_->xf_gray640_buf.data());
  const uint8_t* u = impl_->xf_gray640_buf.data();

  // Exact InstanceNorm2d matching sp_tflite.cpp
  uint64_t sum = 0, sumSq = 0;
  for (int i = 0; i < kWh; ++i) {
    const uint64_t v = u[i];
    sum += v;
    sumSq += v * v;
  }
  const double mean = double(sum) / (double(kWh) * 255.0);
  const double var = std::max(0.0, double(sumSq) / (double(kWh) * 255.0 * 255.0) - mean * mean);
  const float fMean = float(mean);
  const float invStd = float(1.0 / std::sqrt(var + 1e-5));
  constexpr float kInv255 = 1.0f / 255.0f;

  if (impl_->xf_in_int16) {
    auto* dst16 = static_cast<int16_t*>(TfLiteTensorData(impl_->xf_in));
    if (!dst16) return false;
    int16_t lut[256];
    const float invSc = 1.0f / impl_->xf_in_scale;
    for (int v = 0; v < 256; ++v) {
      const float norm = (v * kInv255 - fMean) * invStd;
      const int q = (int)std::lrintf(norm * invSc) + impl_->xf_in_zp;
      lut[v] = (int16_t)(q < -32768 ? -32768 : (q > 32767 ? 32767 : q));
    }
    for (int i = 0; i < kWh; ++i) dst16[i] = lut[u[i]];
  } else {
    float lut[256];
    for (int v = 0; v < 256; ++v) lut[v] = (v * kInv255 - fMean) * invStd;
    for (int i = 0; i < kWh; ++i) impl_->xf_in_f32_buf[i] = lut[u[i]];
    if (TfLiteTensorCopyFromBuffer(
            impl_->xf_in, impl_->xf_in_f32_buf.data(),
            (size_t)kWh * sizeof(float)) != kTfLiteOk) return false;
  }

  if (TfLiteInterpreterInvoke(impl_->xfeat.interp) != kTfLiteOk) return false;
  const auto* rawOut = static_cast<const float*>(TfLiteTensorData(impl_->xf_out));
  if (!rawOut) return false;
  l2NormalizeXFeatGrid(impl_->xf_grid_buf.data(), rawOut);

  outDesc64.resize((size_t)n * kXFeatDescDim);
  for (int i = 0; i < n; ++i) {
    sampleXFeatBicubic64(
        impl_->xf_grid_buf.data(),
        kpsXY640[i * 2 + 0],
        kpsXY640[i * 2 + 1],
        outDesc64.data() + (size_t)i * kXFeatDescDim);
  }
  return true;
}

std::string OfflineRacoAlikedLg::backendSummary() const {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  return std::to_string(impl_->ext_w) + "x" + std::to_string(impl_->ext_h) +
         "|RaCo:" + impl_->raco.backend +
         "|ALIKED:" + impl_->aliked.backend +
         "|LG+:" + impl_->lg.backend;
}

std::string OfflineRacoAlikedLg::runSelfTestBenchmark() {
  constexpr int kBenchW = 960;
  constexpr int kBenchH = 720;
  std::vector<uint8_t> img0((size_t)kBenchH * kBenchW), img1((size_t)kBenchH * kBenchW);
  for (int y = 0; y < kBenchH; ++y) {
    for (int x = 0; x < kBenchW; ++x) {
      auto sampleTex = [](int px, int py) -> uint8_t {
        const float a = (((px / 22) + (py / 22)) & 1) ? 210.0f : 45.0f;
        const float b = (((px / 9) ^ (py / 13)) & 1) ? 35.0f : -35.0f;
        const float c = 25.0f * std::sin(px * 0.14f) * std::cos(py * 0.11f);
        return (uint8_t)std::clamp(int(std::lrintf(a + b + c)), 0, 255);
      };
      img0[(size_t)y * kBenchW + x] = sampleTex(x, y);
      // Shifted by (12, 7) px at 960x720 to simulate realistic viewpoint overlap
      img1[(size_t)y * kBenchW + x] = sampleTex(x + 12, y + 7);
    }
  }
  auto tLoad0 = Clock::now();
  if (!ensureLoaded(/*preferGpuFp32=*/true)) return "OFFLINE_FP32_LOAD_FAILED";
  const double loadMs = msSince(tLoad0);

  std::vector<float> kp0, cov0, d0, kp1, cov1, d1;
  int n0 = 0, n1 = 0;
  // Warmup
  extractKeyframe(img0.data(), kBenchW, kBenchH, 1536, kp0, cov0, d0, n0);
  auto tExt0 = Clock::now();
  extractKeyframe(img0.data(), kBenchW, kBenchH, 1536, kp0, cov0, d0, n0);
  extractKeyframe(img1.data(), kBenchW, kBenchH, 1536, kp1, cov1, d1, n1);
  const double extPerKfMs = msSince(tExt0) * 0.5;

  std::vector<int> pairs(2048);
  // Warmup
  int nm = matchLightGluePlus(kp0.data(), d0.data(), n0, kp1.data(), d1.data(), n1, pairs.data(), 1024);
  auto tLg0 = Clock::now();
  nm = matchLightGluePlus(kp0.data(), d0.data(), n0, kp1.data(), d1.data(), n1, pairs.data(), 1024);
  const double lgMs = msSince(tLg0);

  const std::string summary = backendSummary();
  release();

  char buf[512];
  std::snprintf(
      buf, sizeof(buf),
      "OfflineBA BENCH [%s]: load=%.0fms extract(1536kp)=%.1fms/KF lg+(1024kp)=%.1fms/pair kps=(%d,%d) matches=%d",
      summary.c_str(), loadMs, extPerKfMs, lgMs, n0, n1, nm);
  OFFLINE_LOG("%s", buf);
  return std::string(buf);
}

}  // namespace supervins

#endif
