#include <jni.h>

#include "vk_compute_hub.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

// Native C++ Module 1 (linked into libsupervins_jni.so):
//  A.1) End-to-End UW Reflection Gate (Phase-1 + Phase-2 DP + Auto-Ly DiodeOffsetEstimator +
//       DiodeRayV3 single-diode occlusion + in-place FrameResult layer compaction) &
//       standalone nativeDiodeRayFilterInPlace on DirectByteBuffers.
//  A.2) Native SE(3) World Laser Projection + Depth Clip + Handle-based C++ LiveLaserDriftMonitor.
//  A.3) Native 2D HUD OverlayView Batch 3D-to-Screen Projection (+ VioMemoryOverlay 4-tier bucketer).
//
// All internal helpers live inside an anonymous namespace so zero non-JNI external symbols
// can ever collide with stereo_laser_jni.cpp or other translation units in libsupervins_jni.so.

namespace {

// ---------------- FrameResult header & layer constants (mirroring FrameResult.kt) ----------------
constexpr int H_LASER_STATE = 17;
constexpr int H_LASER_POINTS = 18;
constexpr int H_FX = 40;
constexpr int H_FY = 41;
constexpr int H_CX = 42;
constexpr int H_CY = 43;
constexpr int H_LEN = 56;

constexpr int LAYER_LASER_RAW = 9;
constexpr int LAYER_LASER_IN = 10;
constexpr int LAYER_LASER_OUT = 11;
constexpr int LAYER_LASER_FIT = 12;
constexpr int LAYER_LASER_CAM = 13;

// ---------------- Laser color modes & UW gate constants ----------------
constexpr int MODE_RED = 0;
constexpr int MODE_GREEN = 1;
constexpr int MODE_AUTO = 2;

constexpr uint8_t GATE_UNCONFIRMED = 0;
constexpr uint8_t GATE_CONFIRMED = 1;
constexpr uint8_t GATE_OUT_OF_FOV = 2;

constexpr int MIN_GATE_PASS_POINTS = 8;
constexpr int MIN_UW_GATE_SCORE = 14;
constexpr int MIN_UW_GATE_CONTRAST = 8;
constexpr int MAX_GATE_PEAKS = 4;
constexpr int MAX_GATE_PROF_LEN = 81;

// Bypass reason codes for nativeUwPlaneGatePhase2AndPrune (outCounts[10]):
constexpr int UW_BYPASS_NONE = 0;
constexpr int UW_BYPASS_FEW_RAW = 1;     // "few_raw"
constexpr int UW_BYPASS_BAD_MODEL = 2;   // "bad_model"
constexpr int UW_BYPASS_STALE_UW = 3;    // "stale_uw"
constexpr int UW_BYPASS_FEW_INFOV = 4;   // "few_infov"
constexpr int UW_BYPASS_NO_UW_BIAS = 5;  // "no_uw_bias"
constexpr int UW_BYPASS_LOW_OK = 6;      // "low_ok_<confirmed>/<inFov>"
constexpr int UW_BYPASS_FEW_KEPT = 7;    // "few_kept"

// Bypass reason codes for nativeDiodeRayFilterInPlace (outCounts[4]):
constexpr int DR_BYPASS_NONE = 0;
constexpr int DR_BYPASS_FEW_RAW = 1;      // "few_raw"
constexpr int DR_BYPASS_NO_OFFSET = 2;    // "no_offset"
constexpr int DR_BYPASS_BAD_PLANE = 3;    // "bad_plane"
constexpr int DR_BYPASS_BAD_CAM = 4;      // "bad_cam"
constexpr int DR_BYPASS_NO_SEGS = 5;      // "no_segs"
constexpr int DR_BYPASS_FEW_KEPT = 6;     // "few_kept"
constexpr int DR_BYPASS_UW_MISMATCH = 7;  // "diode_uw_mismatch_<dropped>/<total>"

// ---------------- DiodeRayV3 & DiodeOffsetEstimator constants ----------------
constexpr double DIODE_BIN_RAD = 0.0022;
constexpr int DIODE_MIN_KEEP_POINTS = 8;
constexpr double CROSS_SEG_COLLISION_MM = 12.0;
constexpr double WITHIN_SEG_SHADOW_MM = 14.0;
constexpr double HYSTERESIS_SHADOW_MM = 2.5;
constexpr int HYSTERESIS_MIN_SEED = 10;

// Since atan2(vLong, vZ) is in [-pi, +pi], floor(atan2 / 0.0022) is strictly in [-1429, +1429].
// Direct 4096-slot array with +2048 bias gives O(1) zero-collision, zero-allocation bin lookups.
constexpr int RAY_BIN_CAP = 4096;
constexpr int RAY_BIN_BIAS = 2048;

constexpr int EST_NUM_CANDIDATES = 21;
constexpr double EST_COLLISION_MM = 12.0;
constexpr double EST_MIN_STEP_SPAN_MM = 45.0;
constexpr int EST_MIN_FRAME_PTS = 50;
constexpr int EST_MIN_FRAMES_TO_LOCK = 15;
constexpr int EST_FULL_FRAMES_TO_LOCK = 25;
constexpr int EST_MAX_ACCUM_FRAMES = 60;
constexpr int EST_MISMATCH_UNLOCK_STRIKES = 8;

inline int kotlinRoundToInt(double x) {
  if (!std::isfinite(x)) return 0;
  return static_cast<int>(std::floor(x + 0.5));
}

inline int clampInt(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

struct CamModel {
  int w = 0, h = 0;
  double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
  double k1 = 0.0, k2 = 0.0, p1 = 0.0, p2 = 0.0, k3 = 0.0;
  bool hasDist = false;

  void load11(const double *a) {
    w = static_cast<int>(a[0]);
    h = static_cast<int>(a[1]);
    fx = a[2];
    fy = a[3];
    cx = a[4];
    cy = a[5];
    k1 = a[6];
    k2 = a[7];
    p1 = a[8];
    p2 = a[9];
    k3 = a[10];
    hasDist = (std::fabs(k1) >= 1e-8 || std::fabs(k2) >= 1e-8 ||
               std::fabs(p1) >= 1e-8 || std::fabs(p2) >= 1e-8 ||
               std::fabs(k3) >= 1e-8);
  }
};

struct UwFrameView {
  const uint8_t *y = nullptr;
  const uint8_t *u = nullptr;
  const uint8_t *v = nullptr;
  int yLen = 0;
  int uLen = 0;
  int vLen = 0;
  int w = 0;
  int h = 0;
  int yStride = 0;
  int uvStride = 0;
  int uvPixStride = 0;
};

struct WideYuvDirectView {
  const uint8_t *y = nullptr;
  const uint8_t *u = nullptr;
  const uint8_t *v = nullptr;
  int yLimit = 0;
  int uLimit = 0;
  int vLimit = 0;
  int w = 0;
  int h = 0;
  int yStride = 0;
  int uvStride = 0;
  int uvPixStride = 0;
  int yRowBase = 0;
  int uvRowBase = 0;
  bool valid = false;
};

// Exact 2D Newton-Raphson Brown-Conrady undistortion matching StereoLaserTriangulator.undistortPixel.
inline void undistortPixel(double u, double v, const CamModel &cam, double &ox, double &oy) {
  const double xd = (u - cam.cx) / cam.fx;
  const double yd = (v - cam.cy) / cam.fy;
  if (!cam.hasDist) {
    ox = xd;
    oy = yd;
    return;
  }
  double x = xd;
  double y = yd;
  for (int iter = 0; iter < 10; ++iter) {
    const double r2 = x * x + y * y;
    if (!std::isfinite(r2) || r2 > 16.0) break;
    const double radial = 1.0 + r2 * (cam.k1 + r2 * (cam.k2 + r2 * cam.k3));
    const double fxv = x * radial + 2.0 * cam.p1 * x * y + cam.p2 * (r2 + 2.0 * x * x);
    const double fyv = y * radial + cam.p1 * (r2 + 2.0 * y * y) + 2.0 * cam.p2 * x * y;
    const double ex = fxv - xd;
    const double ey = fyv - yd;
    if (std::fabs(ex) + std::fabs(ey) < 1e-11) break;

    const double dradDr2 = cam.k1 + r2 * (2.0 * cam.k2 + 3.0 * cam.k3 * r2);
    const double j00 = radial + 2.0 * x * x * dradDr2 + 2.0 * cam.p1 * y + 6.0 * cam.p2 * x;
    const double j01 = 2.0 * x * y * dradDr2 + 2.0 * cam.p1 * x + 2.0 * cam.p2 * y;
    const double j11 = radial + 2.0 * y * y * dradDr2 + 6.0 * cam.p1 * y + 2.0 * cam.p2 * x;
    const double det = j00 * j11 - j01 * j01;
    if (!std::isfinite(det) || std::fabs(det) < 1e-9) {
      if (std::fabs(radial) < 1e-6) break;
      const double dx = 2.0 * cam.p1 * x * y + cam.p2 * (r2 + 2.0 * x * x);
      const double dy = cam.p1 * (r2 + 2.0 * y * y) + 2.0 * cam.p2 * x * y;
      x = (xd - dx) / radial;
      y = (yd - dy) / radial;
    } else {
      const double invDet = 1.0 / det;
      const double stepX = std::clamp((j11 * ex - j01 * ey) * invDet, -0.5, 0.5);
      const double stepY = std::clamp((-j01 * ex + j00 * ey) * invDet, -0.5, 0.5);
      x -= stepX;
      y -= stepY;
      if (std::fabs(stepX) + std::fabs(stepY) < 1e-11) break;
    }
  }
  ox = x;
  oy = y;
}

inline bool projectWideRayPointToUw(
    double dxW, double dyW, double zM,
    const double *tUwW, const CamModel &uwCam,
    double &outU, double &outV) {
  const double px = dxW * zM;
  const double py = dyW * zM;
  const double pz = zM;
  const double ux = tUwW[0] * px + tUwW[1] * py + tUwW[2] * pz + tUwW[3];
  const double uy = tUwW[4] * px + tUwW[5] * py + tUwW[6] * pz + tUwW[7];
  const double uz = tUwW[8] * px + tUwW[9] * py + tUwW[10] * pz + tUwW[11];
  if (!std::isfinite(uz) || uz <= 0.02) return false;
  const double x = ux / uz;
  const double y = uy / uz;
  const double r2 = x * x + y * y;
  if (r2 > 9.0) return false;
  double xd = x, yd = y;
  if (uwCam.hasDist) {
    const double radial = 1.0 + r2 * (uwCam.k1 + r2 * (uwCam.k2 + r2 * uwCam.k3));
    xd = x * radial + 2.0 * uwCam.p1 * x * y + uwCam.p2 * (r2 + 2.0 * x * x);
    yd = y * radial + uwCam.p1 * (r2 + 2.0 * y * y) + 2.0 * uwCam.p2 * x * y;
  }
  const double u = uwCam.fx * xd + uwCam.cx;
  const double v = uwCam.fy * yd + uwCam.cy;
  if (!std::isfinite(u) || !std::isfinite(v)) return false;
  outU = u;
  outV = v;
  return true;
}

inline void rodrigues3(double rx, double ry, double rz, double *out9) {
  const double theta = std::sqrt(rx * rx + ry * ry + rz * rz);
  if (theta < 1e-9) {
    out9[0] = 1.0; out9[1] = -rz; out9[2] = ry;
    out9[3] = rz;  out9[4] = 1.0; out9[5] = -rx;
    out9[6] = -ry; out9[7] = rx;  out9[8] = 1.0;
    return;
  }
  const double kx = rx / theta, ky = ry / theta, kz = rz / theta;
  const double c = std::cos(theta), s = std::sin(theta), c1 = 1.0 - c;
  out9[0] = c + kx * kx * c1;      out9[1] = kx * ky * c1 - kz * s; out9[2] = kx * kz * c1 + ky * s;
  out9[3] = ky * kx * c1 + kz * s; out9[4] = c + ky * ky * c1;      out9[5] = ky * kz * c1 - kx * s;
  out9[6] = kz * kx * c1 - ky * s; out9[7] = kz * ky * c1 + kx * s; out9[8] = c + kz * kz * c1;
}

// Matches StereoLaserTriangulator.compensateSyncTransformInPlace (|dtSec| >= 1e-5 && <= 0.05).
inline void compensateSyncTransformSe3(
    const double *tUwW, double dtSec,
    const double *omegaW, const double *velW,
    bool hasTwist,
    double *out16) {
  if (!hasTwist || !std::isfinite(dtSec) || std::fabs(dtSec) < 1e-5 || std::fabs(dtSec) > 0.05) {
    std::copy(tUwW, tUwW + 16, out16);
    return;
  }
  double drT[9];
  rodrigues3(-omegaW[0] * dtSec, -omegaW[1] * dtSec, -omegaW[2] * dtSec, drT);
  double rEff[9];
  for (int r = 0; r < 3; ++r) {
    const double a0 = tUwW[r * 4 + 0];
    const double a1 = tUwW[r * 4 + 1];
    const double a2 = tUwW[r * 4 + 2];
    for (int c = 0; c < 3; ++c) {
      rEff[r * 3 + c] = a0 * drT[0 * 3 + c] + a1 * drT[1 * 3 + c] + a2 * drT[2 * 3 + c];
    }
  }
  const double sx = velW[0] * dtSec;
  const double sy = velW[1] * dtSec;
  const double sz = velW[2] * dtSec;
  out16[0] = rEff[0]; out16[1] = rEff[1]; out16[2] = rEff[2];
  out16[3] = tUwW[3] - (rEff[0] * sx + rEff[1] * sy + rEff[2] * sz);
  out16[4] = rEff[3]; out16[5] = rEff[4]; out16[6] = rEff[5];
  out16[7] = tUwW[7] - (rEff[3] * sx + rEff[4] * sy + rEff[5] * sz);
  out16[8] = rEff[6]; out16[9] = rEff[7]; out16[10] = rEff[8];
  out16[11] = tUwW[11] - (rEff[6] * sx + rEff[7] * sy + rEff[8] * sz);
  out16[12] = 0.0; out16[13] = 0.0; out16[14] = 0.0; out16[15] = 1.0;
}

struct FastLaserSample {
  int score;
  int chroma;
  int yv;
};

// Bit-for-bit identical to StereoLaserTriangulator.sampleUwPlaneLaser.
inline FastLaserSample sampleUwPlaneLaserFast(const UwFrameView &uw, int xi, int yi, int mode) {
  if (xi < 0 || xi >= uw.w || yi < 0 || yi >= uw.h) return {0, 0, 0};
  const int yIdx = yi * uw.yStride + xi;
  if (yIdx < 0 || yIdx >= uw.yLen) return {0, 0, 0};
  const int uvIdx = (yi >> 1) * uw.uvStride + (xi >> 1) * uw.uvPixStride;
  if (uvIdx < 0 || uvIdx >= uw.uLen || uvIdx >= uw.vLen) return {0, 0, 0};

  const int yv = uw.y[yIdx];
  const int cb = static_cast<int>(uw.u[uvIdx]) - 128;
  const int cr = static_cast<int>(uw.v[uvIdx]) - 128;
  int r = yv + ((359 * cr + 128) >> 8);
  int g = yv - ((88 * cb + 183 * cr + 128) >> 8);
  int b = yv + ((454 * cb + 128) >> 8);
  if (r < 0) r = 0;
  if (g < 0) g = 0;
  if (b < 0) b = 0;

  const int mx = (r >= g) ? ((r >= b) ? r : b) : ((g >= b) ? g : b);
  const int mn = (r <= g) ? ((r <= b) ? r : b) : ((g <= b) ? g : b);
  const int c = mx - mn;
  const int sat = (mx <= 165) ? 44 : ((mx >= 240) ? 22 : (44 - (22 * (mx - 165)) / 75));

  int chromaScore = 0;
  if (c > 0 && 510 * c >= (2 * sat - 1) * mx) {
    const bool greenOk = (g == mx) || (b == mx && (
        (g >= 200 && b >= 230 && g > r + 40 && 60 * (r - g) < -42 * c) ||
        60 * (r - g) < -48 * c));
    const bool redOk = (r == mx) && (
        (g >= b && 60 * (g - b) < 18 * c) ||
        (g < b && (r >= 165 || 10 * (r - b) >= 3 * c)));
    if (mode == MODE_GREEN) {
      if (greenOk) chromaScore = c;
    } else if (mode == MODE_AUTO) {
      if (greenOk || redOk) chromaScore = c;
    } else {
      if (redOk) chromaScore = c;
    }
  }

  int whiteCoreBoost = 0;
  if (yv >= 215) {
    int bias = 0;
    bool satCore = false;
    if (mode == MODE_GREEN) {
      const int rb = r > b ? r : b;
      bias = g > rb ? (g - rb) : 0;
      satCore = (yv >= 236 && g >= 235 && g + 4 >= r && g + 4 >= b);
    } else if (mode == MODE_AUTO) {
      const int gb = g > b ? g : b;
      const int rb = r > b ? r : b;
      const int b1 = r > gb ? (r - gb) : 0;
      const int b2 = g > rb ? (g - rb) : 0;
      bias = b1 > b2 ? b1 : b2;
      satCore = (yv >= 236 && ((r >= 235 && r + 4 >= g && r + 4 >= b) ||
                               (g >= 235 && g + 4 >= r && g + 4 >= b)));
    } else {
      const int gb = g > b ? g : b;
      bias = r > gb ? (r - gb) : 0;
      satCore = (yv >= 236 && r >= 235 && r + 4 >= g && r + 4 >= b);
    }
    if (satCore) {
      whiteCoreBoost = 215 + (yv - 215);
    } else if (bias >= 8) {
      whiteCoreBoost = std::max(0, yv - 160);
    }
  }
  const int sc = chromaScore > whiteCoreBoost ? chromaScore : whiteCoreBoost;
  return {sc > 255 ? 255 : sc, chromaScore > 255 ? 255 : chromaScore, yv};
}

// Matches DiodeRayReflectionFilter.sampleWideRgb on direct YUV_420_888 ByteBuffers.
inline uint32_t sampleWideRgbDirect(const WideYuvDirectView &p, int xi, int yi) {
  if (!p.valid || p.w <= 0 || p.h <= 0) return 0u;
  const int x = clampInt(xi, 0, p.w - 1);
  const int y = clampInt(yi, 0, p.h - 1);
  const int yRel = y - p.yRowBase;
  const int uvRel = (y >> 1) - p.uvRowBase;
  if (yRel < 0 || uvRel < 0) return 0u;
  const int yIdx = yRel * p.yStride + x;
  const int uvIdx = uvRel * p.uvStride + (x >> 1) * p.uvPixStride;
  if (yIdx < 0 || yIdx >= p.yLimit || uvIdx < 0 || uvIdx >= p.uLimit || uvIdx >= p.vLimit) {
    return 0u;
  }
  const int yv = p.y[yIdx];
  const int cb = static_cast<int>(p.u[uvIdx]) - 128;
  const int cr = static_cast<int>(p.v[uvIdx]) - 128;
  const int r = clampInt(yv + ((359 * cr + 128) >> 8), 0, 255);
  const int g = clampInt(yv - ((88 * cb + 183 * cr + 128) >> 8), 0, 255);
  const int b = clampInt(yv + ((454 * cb + 128) >> 8), 0, 255);
  return (static_cast<uint32_t>(yv) << 24) |
         (static_cast<uint32_t>(r) << 16) |
         (static_cast<uint32_t>(g) << 8) |
         static_cast<uint32_t>(b);
}

inline WideYuvDirectView extractWideDirectView(
    JNIEnv *env,
    jobject yBufJ, jobject uBufJ, jobject vBufJ,
    jint yLimit, jint uvLimit,
    int w, int h,
    jint yStride, jint uvStride, jint uvPixStride) {
  WideYuvDirectView view;
  if (!yBufJ || !uBufJ || !vBufJ || w <= 0 || h <= 0 ||
      yStride <= 0 || uvStride <= 0 || uvPixStride <= 0) {
    return view;
  }
  const auto *yPtr = static_cast<const uint8_t *>(env->GetDirectBufferAddress(yBufJ));
  const auto *uPtr = static_cast<const uint8_t *>(env->GetDirectBufferAddress(uBufJ));
  const auto *vPtr = static_cast<const uint8_t *>(env->GetDirectBufferAddress(vBufJ));
  if (!yPtr || !uPtr || !vPtr) return view;
  const jlong yCap = env->GetDirectBufferCapacity(yBufJ);
  const jlong uCap = env->GetDirectBufferCapacity(uBufJ);
  const jlong vCap = env->GetDirectBufferCapacity(vBufJ);
  if (yCap <= 0 || uCap <= 0 || vCap <= 0) return view;
  const int effY = (yLimit > 0)
      ? static_cast<int>(std::min<jlong>(yCap, yLimit))
      : static_cast<int>(std::min<jlong>(yCap, INT_MAX));
  const int effU = (uvLimit > 0)
      ? static_cast<int>(std::min<jlong>(uCap, uvLimit))
      : static_cast<int>(std::min<jlong>(uCap, INT_MAX));
  const int effV = (uvLimit > 0)
      ? static_cast<int>(std::min<jlong>(vCap, uvLimit))
      : static_cast<int>(std::min<jlong>(vCap, INT_MAX));
  if (effY <= 0 || effU <= 0 || effV <= 0) return view;
  view.y = yPtr;
  view.u = uPtr;
  view.v = vPtr;
  view.yLimit = effY;
  view.uLimit = effU;
  view.vLimit = effV;
  view.w = w;
  view.h = h;
  view.yStride = static_cast<int>(yStride);
  view.uvStride = static_cast<int>(uvStride);
  view.uvPixStride = static_cast<int>(uvPixStride);
  view.valid = true;
  return view;
}

// Stage only the active `[minY - pad .. maxY + pad]` Wide YUV horizontal band from Camera2's
// uncached/WC `gralloc` `DirectByteBuffer` into L1/L2-cached thread-local memory via burst `memcpy`.
inline WideYuvDirectView stageWideDirectViewBandCached(
    WideYuvDirectView view, const float *data, int rawOffset, int rawCount) {
  if (!view.valid || !data || rawOffset < 0 || rawCount <= 0) return view;
  float minY = std::numeric_limits<float>::infinity();
  float maxY = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < rawCount; ++i) {
    const float py = data[rawOffset + i * 2 + 1];
    if (std::isfinite(py)) {
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }
  }
  if (!std::isfinite(minY) || !std::isfinite(maxY)) return view;
  constexpr int kPad = 24;
  const int yRowLo = std::clamp(static_cast<int>(std::floor(minY)) - kPad, 0, view.h - 1);
  const int yRowHi = std::clamp(static_cast<int>(std::ceil(maxY)) + kPad, yRowLo, view.h - 1);

  // Zero-copy fast path: borrow the HOST_CACHED Wide YUV band already staged on this exact frame
  // by GPU `LaserStripeFilter` (eliminating the second ~3 MB uncached Camera2 gralloc memcpy).
  supervins::VkComputeHub::CachedWideYuvBand cachedBand;
  if (supervins::VkComputeHub::instance().tryBorrowCachedWideYuvBand(
          view.y, view.w, view.h, view.yStride, view.uvStride, view.uvPixStride,
          yRowLo, yRowHi, cachedBand)) {
    view.y = cachedBand.y;
    view.u = cachedBand.u;
    view.v = cachedBand.v;
    view.yLimit = cachedBand.yBandLen;
    view.uLimit = cachedBand.uvBandLen;
    view.vLimit = cachedBand.uvBandLen;
    view.yRowBase = cachedBand.yRowBase;
    view.uvRowBase = cachedBand.uvRowBase;
    return view;
  }

  thread_local std::vector<uint8_t> tlWideY, tlWideU, tlWideV;
  if (static_cast<int>(tlWideY.size()) < view.yLimit) tlWideY.resize(static_cast<size_t>(view.yLimit));
  if (static_cast<int>(tlWideU.size()) < view.uLimit) tlWideU.resize(static_cast<size_t>(view.uLimit));
  if (static_cast<int>(tlWideV.size()) < view.vLimit) tlWideV.resize(static_cast<size_t>(view.vLimit));
  const int yOff = std::clamp(yRowLo * view.yStride, 0, view.yLimit);
  const int yEnd = std::clamp(yRowHi * view.yStride + view.w, yOff, view.yLimit);
  if (yEnd > yOff) {
    std::memcpy(tlWideY.data() + yOff, view.y + yOff, static_cast<size_t>(yEnd - yOff));
  }
  const int uvH = std::max(1, view.h >> 1);
  const int uvW = std::max(1, view.w >> 1);
  const int uvRowLo = std::clamp((yRowLo >> 1) - 1, 0, uvH - 1);
  const int uvRowHi = std::clamp((yRowHi >> 1) + 1, uvRowLo, uvH - 1);
  const int uvEndByte = uvRowHi * view.uvStride + (uvW - 1) * view.uvPixStride + 1;
  const int uOff = std::clamp(uvRowLo * view.uvStride, 0, view.uLimit);
  const int uEnd = std::clamp(uvEndByte, uOff, view.uLimit);
  if (uEnd > uOff) {
    std::memcpy(tlWideU.data() + uOff, view.u + uOff, static_cast<size_t>(uEnd - uOff));
  }
  const int vOff = std::clamp(uvRowLo * view.uvStride, 0, view.vLimit);
  const int vEnd = std::clamp(uvEndByte, vOff, view.vLimit);
  if (vEnd > vOff) {
    std::memcpy(tlWideV.data() + vOff, view.v + vOff, static_cast<size_t>(vEnd - vOff));
  }
  view.y = tlWideY.data();
  view.u = tlWideU.data();
  view.v = tlWideV.data();
  return view;
}

struct SheetBasis {
  double p0x = 0.0, p0y = 0.0, p0z = 0.0;
  double eLongX = 0.0, eLongY = 0.0, eLongZ = 0.0;
  double eZx = 0.0, eZy = 0.0, eZz = 0.0;
  double nx = 0.0, ny = 0.0, nz = 0.0, dMm = 0.0;

  void diodeOrigin(double offsetMm, double &lx, double &ly, double &lz) const {
    lx = p0x + eLongX * offsetMm;
    ly = p0y + eLongY * offsetMm;
    lz = p0z + eLongZ * offsetMm;
  }

  static bool fromPlane(double planeNx, double planeNy, double planeNz, double planeDMm, SheetBasis &out) {
    const double len = std::sqrt(planeNx * planeNx + planeNy * planeNy + planeNz * planeNz);
    if (!std::isfinite(len) || len < 1e-6 || !std::isfinite(planeDMm)) return false;
    double nx = planeNx / len;
    double ny = planeNy / len;
    double nz = planeNz / len;
    double d = planeDMm / len;
    if (d < 0.0) {
      nx = -nx; ny = -ny; nz = -nz; d = -d;
    }
    if (d < 15.0) return false;

    double ezx = -nx * nz;
    double ezy = -ny * nz;
    double ezz = 1.0 - nz * nz;
    const double ezLen = std::sqrt(ezx * ezx + ezy * ezy + ezz * ezz);
    if (!std::isfinite(ezLen) || ezLen < 1e-4) return false;
    ezx /= ezLen; ezy /= ezLen; ezz /= ezLen;

    double elx = ny * ezz - nz * ezy;
    double ely = nz * ezx - nx * ezz;
    double elz = nx * ezy - ny * ezx;
    const double elLen = std::sqrt(elx * elx + ely * ely + elz * elz);
    if (!std::isfinite(elLen) || elLen < 1e-4) return false;
    elx /= elLen; ely /= elLen; elz /= elLen;
    const bool vertical = std::fabs(nx) >= std::fabs(ny);
    if ((vertical && ely < 0.0) || (!vertical && elx < 0.0)) {
      elx = -elx; ely = -ely; elz = -elz;
    }
    out = SheetBasis{
        nx * d, ny * d, nz * d,
        elx, ely, elz,
        ezx, ezy, ezz,
        nx, ny, nz, d};
    return true;
  }
};

inline void splitSegments(
    const float *data, int offset, int count, float maxGapPx,
    std::vector<int> &outSegs) {
  outSegs.clear();
  const float g2 = maxGapPx * maxGapPx;
  int s0 = 0;
  while (s0 < count) {
    int s1 = s0 + 1;
    while (s1 < count) {
      const float dx = data[offset + s1 * 2] - data[offset + (s1 - 1) * 2];
      const float dy = data[offset + s1 * 2 + 1] - data[offset + (s1 - 1) * 2 + 1];
      if (!std::isfinite(dx) || !std::isfinite(dy) || dx * dx + dy * dy > g2) break;
      s1++;
    }
    outSegs.push_back(s0);
    outSegs.push_back(s1);
    s0 = s1;
  }
}

struct DiodeEstimatorState {
  int64_t collidedPts[EST_NUM_CANDIDATES] = {};
  int64_t evaluatedPts[EST_NUM_CANDIDATES] = {};
  double lockedOffsetMm = std::numeric_limits<double>::quiet_NaN();
  double bestCollisionRate = std::numeric_limits<double>::quiet_NaN();
  int framesObserved = 0;
  int frameCounter = 0;
  int mismatchStrikes = 0;
  bool dirty = false;

  void load(const int64_t *bins42, const double *st6) {
    std::memcpy(collidedPts, bins42, EST_NUM_CANDIDATES * sizeof(int64_t));
    std::memcpy(evaluatedPts, bins42 + EST_NUM_CANDIDATES, EST_NUM_CANDIDATES * sizeof(int64_t));
    lockedOffsetMm = st6[0];
    bestCollisionRate = st6[1];
    framesObserved = std::isfinite(st6[2]) ? static_cast<int>(st6[2]) : 0;
    frameCounter = std::isfinite(st6[3]) ? static_cast<int>(st6[3]) : 0;
    mismatchStrikes = std::isfinite(st6[4]) ? static_cast<int>(st6[4]) : 0;
    dirty = std::isfinite(st6[5]) && st6[5] > 0.5;
  }

  void store(int64_t *bins42, double *st6) const {
    std::memcpy(bins42, collidedPts, EST_NUM_CANDIDATES * sizeof(int64_t));
    std::memcpy(bins42 + EST_NUM_CANDIDATES, evaluatedPts, EST_NUM_CANDIDATES * sizeof(int64_t));
    st6[0] = lockedOffsetMm;
    st6[1] = bestCollisionRate;
    st6[2] = static_cast<double>(framesObserved);
    st6[3] = static_cast<double>(frameCounter);
    st6[4] = static_cast<double>(mismatchStrikes);
    st6[5] = dirty ? 1.0 : 0.0;
  }

  void resetAll() {
    std::fill(collidedPts, collidedPts + EST_NUM_CANDIDATES, 0);
    std::fill(evaluatedPts, evaluatedPts + EST_NUM_CANDIDATES, 0);
    lockedOffsetMm = std::numeric_limits<double>::quiet_NaN();
    bestCollisionRate = std::numeric_limits<double>::quiet_NaN();
    framesObserved = 0;
    frameCounter = 0;
    mismatchStrikes = 0;
    dirty = false;
  }

  void reportUwMismatch() {
    if (!std::isfinite(lockedOffsetMm)) return;
    mismatchStrikes++;
    if (mismatchStrikes >= EST_MISMATCH_UNLOCK_STRIKES) {
      resetAll();
    }
  }

  void reportUwConsistent() {
    if (mismatchStrikes > 0) mismatchStrikes--;
  }
};

// Reusable O(1) generation-stamped 4096-bin direct table for diode fan ray bins.
struct DirectRayBinTable {
  uint32_t epoch[RAY_BIN_CAP] = {};
  double minR[RAY_BIN_CAP] = {};
  int seg[RAY_BIN_CAP] = {};
  int idx[RAY_BIN_CAP] = {};
  uint32_t gen = 1;

  void nextGen() {
    if (++gen == 0u) {
      std::memset(epoch, 0, sizeof(epoch));
      gen = 1u;
    }
  }
};

// Exact C++ port of DiodeOffsetEstimator.feedFrame (zero allocations via thread_local scratch).
inline double diodeEstimatorFeedFrame(
    DiodeEstimatorState &est,
    const float *data, int rawOffset, int rawCount,
    const CamModel &wideCam,
    double planeNx, double planeNy, double planeNz, double planeDMm,
    const uint8_t *validMask) {
  if (est.framesObserved >= EST_MAX_ACCUM_FRAMES && std::isfinite(est.lockedOffsetMm)) {
    return est.lockedOffsetMm;
  }
  if (rawCount < EST_MIN_FRAME_PTS) return est.lockedOffsetMm;
  est.frameCounter++;
  if (est.framesObserved >= EST_MIN_FRAMES_TO_LOCK && (est.frameCounter % 3) != 0) {
    return est.lockedOffsetMm;
  }

  SheetBasis basis;
  if (!SheetBasis::fromPlane(planeNx, planeNy, planeNz, planeDMm, basis)) {
    return est.lockedOffsetMm;
  }
  if (wideCam.fx <= 10.0 || wideCam.fy <= 10.0) return est.lockedOffsetMm;

  const double wideScale = std::clamp(
      static_cast<double>(std::max(wideCam.w, wideCam.h)) / 960.0, 0.6, 2.5);

  thread_local std::vector<int> segs, ptSeg, segArr, origIdx, cBins;
  thread_local std::vector<double> pxArr, pyArr, pzArr, zSorted, cRs;
  thread_local DirectRayBinTable binTbl;

  splitSegments(data, rawOffset, rawCount, static_cast<float>(14.0 * wideScale), segs);
  ptSeg.assign(static_cast<size_t>(rawCount), 0);
  const int nSeg = static_cast<int>(segs.size() / 2);
  for (int si = 0; si < nSeg; ++si) {
    for (int k = segs[si * 2]; k < segs[si * 2 + 1]; ++k) {
      ptSeg[k] = si;
    }
  }

  pxArr.resize(static_cast<size_t>(rawCount));
  pyArr.resize(static_cast<size_t>(rawCount));
  pzArr.resize(static_cast<size_t>(rawCount));
  segArr.resize(static_cast<size_t>(rawCount));
  origIdx.resize(static_cast<size_t>(rawCount));
  zSorted.resize(static_cast<size_t>(rawCount));

  int validN = 0;
  for (int i = 0; i < rawCount; ++i) {
    if (validMask && !validMask[i]) continue;
    const double uW = static_cast<double>(data[rawOffset + i * 2]);
    const double vW = static_cast<double>(data[rawOffset + i * 2 + 1]);
    if (!std::isfinite(uW) || !std::isfinite(vW)) continue;
    double dxW = 0.0, dyW = 0.0;
    undistortPixel(uW, vW, wideCam, dxW, dyW);
    const double denom = basis.nx * dxW + basis.ny * dyW + basis.nz;
    if (!std::isfinite(denom) || std::fabs(denom) <= 0.025) continue;
    const double z = basis.dMm / denom;
    if (!std::isfinite(z) || z < 60.0 || z > 1400.0) continue;
    pxArr[validN] = dxW * z;
    pyArr[validN] = dyW * z;
    pzArr[validN] = z;
    segArr[validN] = ptSeg[i];
    origIdx[validN] = i;
    zSorted[validN] = z;
    validN++;
  }
  if (validN < EST_MIN_FRAME_PTS) return est.lockedOffsetMm;

  std::sort(zSorted.begin(), zSorted.begin() + validN);
  const double zSpan = zSorted[(validN * 9) / 10] - zSorted[validN / 10];
  if (zSpan < EST_MIN_STEP_SPAN_MM) return est.lockedOffsetMm;

  const int stride = std::max(1, validN / 160);
  const size_t maxSub = static_cast<size_t>((validN + stride - 1) / stride);
  cBins.resize(maxSub);
  cRs.resize(maxSub);

  for (int ci = 0; ci < EST_NUM_CANDIDATES; ++ci) {
    const double candMm = -150.0 + ci * 15.0;
    double lx = 0.0, ly = 0.0, lz = 0.0;
    basis.diodeOrigin(candMm, lx, ly, lz);
    binTbl.nextGen();
    const uint32_t g = binTbl.gen;

    int m = 0;
    for (int k = 0; k < validN; k += stride) {
      const double vx = pxArr[k] - lx;
      const double vy = pyArr[k] - ly;
      const double vz = pzArr[k] - lz;
      const double vLong = vx * basis.eLongX + vy * basis.eLongY + vz * basis.eLongZ;
      const double vZ = vx * basis.eZx + vy * basis.eZy + vz * basis.eZz;
      const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
      const int bn = static_cast<int>(std::floor(std::atan2(vLong, vZ) / DIODE_BIN_RAD));
      const int slot = bn + RAY_BIN_BIAS;
      cBins[m] = slot;
      cRs[m] = r;
      if (static_cast<unsigned>(slot) < static_cast<unsigned>(RAY_BIN_CAP)) {
        if (binTbl.epoch[slot] != g || r < binTbl.minR[slot]) {
          binTbl.epoch[slot] = g;
          binTbl.minR[slot] = r;
          binTbl.seg[slot] = segArr[k];
          binTbl.idx[slot] = origIdx[k];
        }
      }
      m++;
    }

    int64_t col = 0;
    for (int j = 0; j < m; ++j) {
      const int slot = cBins[j];
      if (static_cast<unsigned>(slot) >= static_cast<unsigned>(RAY_BIN_CAP) ||
          binTbl.epoch[slot] != g) {
        continue;
      }
      if (cRs[j] >= binTbl.minR[slot] + EST_COLLISION_MM) {
        const int idxJ = origIdx[j * stride];
        const int segJ = segArr[j * stride];
        if (segJ != binTbl.seg[slot] || std::abs(idxJ - binTbl.idx[slot]) >= 12) {
          col++;
        }
      }
    }
    est.collidedPts[ci] += col;
    est.evaluatedPts[ci] += static_cast<int64_t>(m);
  }

  est.framesObserved++;
  if (est.framesObserved >= EST_MIN_FRAMES_TO_LOCK) {
    double rates[EST_NUM_CANDIDATES];
    int bestIdx = -1;
    double bestRate = std::numeric_limits<double>::infinity();
    double worstRate = 0.0;
    for (int ci = 0; ci < EST_NUM_CANDIDATES; ++ci) {
      rates[ci] = std::numeric_limits<double>::infinity();
      const int64_t ev = est.evaluatedPts[ci];
      if (ev <= 0) continue;
      const double rate = static_cast<double>(est.collidedPts[ci]) / static_cast<double>(ev);
      rates[ci] = rate;
      if (rate < bestRate) {
        bestRate = rate;
        bestIdx = ci;
      }
      if (rate > worstRate) worstRate = rate;
    }
    const double minContrast = (est.framesObserved >= EST_FULL_FRAMES_TO_LOCK) ? 0.012 : 0.025;
    if (bestIdx >= 0 && std::isfinite(bestRate) && bestRate <= 0.075 &&
        (worstRate - bestRate) >= minContrast) {
      const double plateauTol = bestRate + 0.0015;
      int pLo = bestIdx;
      int pHi = bestIdx;
      while (pLo > 0 && rates[pLo - 1] <= plateauTol) pLo--;
      while (pHi + 1 < EST_NUM_CANDIDATES && rates[pHi + 1] <= plateauTol) pHi++;
      const double loMm = -150.0 + pLo * 15.0;
      const double hiMm = -150.0 + pHi * 15.0;
      const double newOff = 0.5 * (loMm + hiMm);
      est.bestCollisionRate = bestRate;
      if (!std::isfinite(est.lockedOffsetMm) || std::fabs(newOff - est.lockedOffsetMm) >= 1.0) {
        est.lockedOffsetMm = newOff;
        est.dirty = true;
      }
    }
  }
  return est.lockedOffsetMm;
}

struct DiodeRayMaskResult {
  bool applied = false;
  bool uwMismatch = false;
  int keptCount = 0;
  int droppedCount = 0;
  int bypassCode = DR_BYPASS_NONE;
};

// Exact C++ port of DiodeRayReflectionFilter.computeKeepMask.
inline DiodeRayMaskResult computeDiodeRayKeepMask(
    const float *data, int rawOffset, int rawCount,
    const CamModel &wideCam,
    double planeNx, double planeNy, double planeNz, double planeDMm,
    double diodeOffsetMm,
    int mode,
    const WideYuvDirectView &wideYuv,
    const double *uwErrNorm,
    const uint8_t *uwKeep,
    std::vector<uint8_t> &outKeep) {
  outKeep.assign(static_cast<size_t>(rawCount), 1u);
  DiodeRayMaskResult res;
  res.keptCount = rawCount;
  if (rawCount < DIODE_MIN_KEEP_POINTS || !std::isfinite(diodeOffsetMm)) {
    res.bypassCode = DR_BYPASS_NO_OFFSET;
    return res;
  }
  SheetBasis basis;
  if (!SheetBasis::fromPlane(planeNx, planeNy, planeNz, planeDMm, basis)) {
    res.bypassCode = DR_BYPASS_BAD_PLANE;
    return res;
  }
  if (wideCam.fx <= 10.0 || wideCam.fy <= 10.0) {
    res.bypassCode = DR_BYPASS_BAD_CAM;
    return res;
  }

  const double wideScale = std::clamp(
      static_cast<double>(std::max(wideCam.w, wideCam.h)) / 960.0, 0.6, 2.5);

  thread_local std::vector<int> segs, ptSlot, order;
  thread_local std::vector<double> ptR, ptBright, segScore, segMedUw, tmpBuf;
  thread_local std::vector<uint8_t> collided, pass2Drop;
  thread_local DirectRayBinTable claimTbl, minTbl;

  splitSegments(data, rawOffset, rawCount, static_cast<float>(14.0 * wideScale), segs);
  const int nSeg = static_cast<int>(segs.size() / 2);
  if (nSeg == 0) {
    res.bypassCode = DR_BYPASS_NO_SEGS;
    return res;
  }

  double lx = 0.0, ly = 0.0, lz = 0.0;
  basis.diodeOrigin(diodeOffsetMm, lx, ly, lz);

  ptR.assign(static_cast<size_t>(rawCount), std::numeric_limits<double>::quiet_NaN());
  ptSlot.assign(static_cast<size_t>(rawCount), -1);
  ptBright.resize(static_cast<size_t>(rawCount));

  for (int i = 0; i < rawCount; ++i) {
    const double uW = static_cast<double>(data[rawOffset + i * 2]);
    const double vW = static_cast<double>(data[rawOffset + i * 2 + 1]);
    if (!std::isfinite(uW) || !std::isfinite(vW)) {
      ptBright[i] = 0.0;
      continue;
    }
    double dxW = 0.0, dyW = 0.0;
    undistortPixel(uW, vW, wideCam, dxW, dyW);
    const double denom = basis.nx * dxW + basis.ny * dyW + basis.nz;
    if (std::isfinite(denom) && std::fabs(denom) > 0.025) {
      const double z = basis.dMm / denom;
      if (z >= 50.0 && z <= 1600.0) {
        const double px = dxW * z - lx;
        const double py = dyW * z - ly;
        const double pz = z - lz;
        const double vLong = px * basis.eLongX + py * basis.eLongY + pz * basis.eLongZ;
        const double vZ = px * basis.eZx + py * basis.eZy + pz * basis.eZz;
        ptR[i] = std::sqrt(px * px + py * py + pz * pz);
        const int bn = static_cast<int>(std::floor(std::atan2(vLong, vZ) / DIODE_BIN_RAD));
        const int slot = bn + RAY_BIN_BIAS;
        if (static_cast<unsigned>(slot) < static_cast<unsigned>(RAY_BIN_CAP)) {
          ptSlot[i] = slot;
        }
      }
    }
    if (wideYuv.valid) {
      const uint32_t rgb = sampleWideRgbDirect(wideYuv, kotlinRoundToInt(uW), kotlinRoundToInt(vW));
      const int yv = static_cast<int>((rgb >> 24) & 0xffu);
      const int r = static_cast<int>((rgb >> 16) & 0xffu);
      const int g = static_cast<int>((rgb >> 8) & 0xffu);
      const int b = static_cast<int>(rgb & 0xffu);
      int dom = 0;
      if (mode == MODE_GREEN) {
        dom = std::max(0, g - std::max(r, b));
      } else if (mode == MODE_RED) {
        dom = std::max(0, r - std::max(g, b));
      } else {
        dom = std::max(0, std::max(g - std::max(r, b), r - std::max(g, b)));
      }
      ptBright[i] = static_cast<double>(dom) + 0.35 * static_cast<double>(yv);
    } else {
      ptBright[i] = 120.0;
    }
  }

  segScore.resize(static_cast<size_t>(nSeg));
  segMedUw.assign(static_cast<size_t>(nSeg), std::numeric_limits<double>::quiet_NaN());
  tmpBuf.resize(static_cast<size_t>(rawCount));
  for (int si = 0; si < nSeg; ++si) {
    const int a = segs[si * 2];
    const int b = segs[si * 2 + 1];
    const int len = b - a;
    for (int k = 0; k < len; ++k) tmpBuf[k] = ptBright[a + k];
    std::sort(tmpBuf.begin(), tmpBuf.begin() + len);
    const double mbr = tmpBuf[len / 2];

    double uwBonus = 0.0;
    if (uwErrNorm) {
      int uwN = 0;
      for (int k = a; k < b; ++k) {
        const double e = uwErrNorm[k];
        if (std::isfinite(e)) tmpBuf[uwN++] = e;
      }
      if (uwN >= 4) {
        std::sort(tmpBuf.begin(), tmpBuf.begin() + uwN);
        const double mu = tmpBuf[uwN / 2];
        segMedUw[si] = mu;
        if (mu <= 1.1) uwBonus = 220.0;
        else if (mu <= 1.7) uwBonus = 50.0;
        else uwBonus = -300.0 * std::min(mu - 1.4, 5.0);
      }
    }
    segScore[si] = uwBonus + std::pow(static_cast<double>(len), 0.85) * (0.5 + mbr / 180.0);
  }

  order.resize(static_cast<size_t>(nSeg));
  for (int i = 0; i < nSeg; ++i) order[i] = i;
  for (int i = 1; i < nSeg; ++i) {
    const int cur = order[i];
    const double curSc = segScore[cur];
    int j = i - 1;
    while (j >= 0 && segScore[order[j]] < curSc) {
      order[j + 1] = order[j];
      j--;
    }
    order[j + 1] = cur;
  }

  // Pass 1: Cross-segment single-ray occlusion.
  claimTbl.nextGen();
  const uint32_t gClaim = claimTbl.gen;
  collided.assign(static_cast<size_t>(rawCount), 0u);
  for (int oi = 0; oi < nSeg; ++oi) {
    const int si = order[oi];
    const int a = segs[si * 2];
    const int b = segs[si * 2 + 1];
    const int segLen = b - a;
    int colCnt = 0;
    for (int k = a; k < b; ++k) {
      collided[k] = 0u;
      const int slot = ptSlot[k];
      if (slot < 0) continue;
      if (claimTbl.epoch[slot] == gClaim) {
        const int wSi = claimTbl.seg[slot];
        if (wSi != si) {
          const double wR = claimTbl.minR[slot];
          if (std::fabs(ptR[k] - wR) >= CROSS_SEG_COLLISION_MM) {
            const bool uwBetter = std::isfinite(segMedUw[si]) && std::isfinite(segMedUw[wSi]) &&
                (segMedUw[si] + 0.5 < segMedUw[wSi]);
            if (!uwBetter) {
              collided[k] = 1u;
              colCnt++;
            }
          }
        }
      }
    }
    if (colCnt * 100 >= segLen * 45) {
      for (int k = a; k < b; ++k) outKeep[k] = 0u;
    } else {
      for (int k = a; k < b; ++k) {
        if (collided[k]) {
          outKeep[k] = 0u;
        } else if (ptSlot[k] >= 0 && (!uwKeep || uwKeep[k])) {
          const int slot = ptSlot[k];
          if (claimTbl.epoch[slot] != gClaim || ptR[k] < claimTbl.minR[slot]) {
            claimTbl.epoch[slot] = gClaim;
            claimTbl.seg[slot] = si;
            claimTbl.minR[slot] = ptR[k];
          }
        }
      }
    }
  }

  // Pass 2: Within-segment strict physical shadow.
  minTbl.nextGen();
  const uint32_t gMin = minTbl.gen;
  for (int k = 0; k < rawCount; ++k) {
    if (!outKeep[k] || ptSlot[k] < 0) continue;
    if (uwKeep && !uwKeep[k]) continue;
    if (uwErrNorm && std::isfinite(uwErrNorm[k]) && uwErrNorm[k] > 1.5) continue;
    const int slot = ptSlot[k];
    if (minTbl.epoch[slot] != gMin || ptR[k] < minTbl.minR[slot]) {
      minTbl.epoch[slot] = gMin;
      minTbl.minR[slot] = ptR[k];
      minTbl.idx[slot] = k;
    }
  }

  const double minDist2Pass2 = (6.0 * wideScale) * (6.0 * wideScale);
  const double minDist2Hyst = (3.0 * wideScale) * (3.0 * wideScale);
  pass2Drop.assign(static_cast<size_t>(rawCount), 0u);
  for (int k = 0; k < rawCount; ++k) {
    if (!outKeep[k] || ptSlot[k] < 0) continue;
    const int slot = ptSlot[k];
    if (minTbl.epoch[slot] != gMin) continue;
    const double rMin = minTbl.minR[slot];
    const int j = minTbl.idx[slot];
    if (std::abs(k - j) >= 12 && ptR[k] >= rMin + WITHIN_SEG_SHADOW_MM) {
      const double dx = static_cast<double>(data[rawOffset + k * 2] - data[rawOffset + j * 2]);
      const double dy = static_cast<double>(data[rawOffset + k * 2 + 1] - data[rawOffset + j * 2 + 1]);
      if (dx * dx + dy * dy >= minDist2Pass2) {
        outKeep[k] = 0u;
        pass2Drop[k] = 1u;
      }
    }
  }

  // Pass 2b: Crease hysteresis walk-back from strong shadow-zone mirror tails.
  for (int si = 0; si < nSeg; ++si) {
    const int a = segs[si * 2];
    const int b = segs[si * 2 + 1];
    int k = a;
    while (k < b) {
      if (!pass2Drop[k]) {
        k++;
        continue;
      }
      const int j0 = k;
      while (k < b && pass2Drop[k]) k++;
      const int j1 = k;
      if (j1 - j0 >= HYSTERESIS_MIN_SEED) {
        int p = j0;
        while (p > a) {
          p--;
          if (!outKeep[p] || ptSlot[p] < 0) break;
          const int slot = ptSlot[p];
          if (minTbl.epoch[slot] != gMin) break;
          const double rMin = minTbl.minR[slot];
          const int j = minTbl.idx[slot];
          if (std::abs(p - j) >= 4 && ptR[p] >= rMin + HYSTERESIS_SHADOW_MM) {
            const double dx = static_cast<double>(data[rawOffset + p * 2] - data[rawOffset + j * 2]);
            const double dy = static_cast<double>(data[rawOffset + p * 2 + 1] - data[rawOffset + j * 2 + 1]);
            if (dx * dx + dy * dy >= minDist2Hyst) {
              outKeep[p] = 0u;
              continue;
            }
          }
          break;
        }
        int q = j1;
        while (q < b) {
          if (!outKeep[q] || ptSlot[q] < 0) break;
          const int slot = ptSlot[q];
          if (minTbl.epoch[slot] != gMin) break;
          const double rMin = minTbl.minR[slot];
          const int j = minTbl.idx[slot];
          if (std::abs(q - j) >= 4 && ptR[q] >= rMin + HYSTERESIS_SHADOW_MM) {
            const double dx = static_cast<double>(data[rawOffset + q * 2] - data[rawOffset + j * 2]);
            const double dy = static_cast<double>(data[rawOffset + q * 2 + 1] - data[rawOffset + j * 2 + 1]);
            if (dx * dx + dy * dy >= minDist2Hyst) {
              outKeep[q] = 0u;
              q++;
              continue;
            }
          }
          break;
        }
      }
    }
  }

  // Self-protection fuse against shifted laser slider / wrong diodeOffsetMm.
  if (uwErrNorm && uwKeep) {
    int strongUwTotal = 0;
    int strongUwDropped = 0;
    for (int k = 0; k < rawCount; ++k) {
      if (uwKeep[k] && std::isfinite(uwErrNorm[k]) && uwErrNorm[k] <= 0.85) {
        strongUwTotal++;
        if (!outKeep[k]) strongUwDropped++;
      }
    }
    if (strongUwTotal >= 50 && strongUwDropped >= 40 && strongUwDropped * 100 > strongUwTotal * 48) {
      std::fill(outKeep.begin(), outKeep.end(), 1u);
      res.applied = false;
      res.uwMismatch = true;
      res.keptCount = rawCount;
      res.droppedCount = 0;
      res.bypassCode = DR_BYPASS_UW_MISMATCH;
      return res;
    }
  }

  int keptCount = 0;
  for (int i = 0; i < rawCount; ++i) {
    if (outKeep[i]) keptCount++;
  }
  if (keptCount < DIODE_MIN_KEEP_POINTS) {
    std::fill(outKeep.begin(), outKeep.end(), 1u);
    res.applied = false;
    res.keptCount = rawCount;
    res.droppedCount = 0;
    res.bypassCode = DR_BYPASS_FEW_KEPT;
    return res;
  }

  res.applied = true;
  res.keptCount = keptCount;
  res.droppedCount = rawCount - keptCount;
  res.bypassCode = DR_BYPASS_NONE;
  return res;
}

inline bool isNearKeptPoint(
    const float *kx, const float *ky, int kCount,
    float x, float y, float dist2) {
  if (!std::isfinite(x) || !std::isfinite(y)) return false;
  for (int j = 0; j < kCount; ++j) {
    const float dx = x - kx[j];
    const float dy = y - ky[j];
    if (dx * dx + dy * dy <= dist2) return true;
  }
  return false;
}

// Exact in-place FrameResult.data layer compactor matching LaserStripeFilter.compactLaserLayers.
inline int compactLaserLayersInBuffer(
    std::vector<float> &data,
    int curLength,
    int rawOffset,
    int rawCount,
    const uint8_t *keep,
    int keptRawCount,
    const double *dist5) {
  thread_local std::vector<float> keptX, keptY, inBuf, outBuf;
  keptX.resize(static_cast<size_t>(keptRawCount));
  keptY.resize(static_cast<size_t>(keptRawCount));
  int kw = 0;
  for (int i = 0; i < rawCount; ++i) {
    if (keep[i] && kw < keptRawCount) {
      keptX[kw] = data[rawOffset + i * 2];
      keptY[kw] = data[rawOffset + i * 2 + 1];
      kw++;
    }
  }
  keptRawCount = kw;

  const float fx = (curLength >= H_LEN) ? data[H_FX] : 0.0f;
  const float fy = (curLength >= H_LEN) ? data[H_FY] : 0.0f;
  const float cx = (curLength >= H_LEN) ? data[H_CX] : 0.0f;
  const float cy = (curLength >= H_LEN) ? data[H_CY] : 0.0f;
  const bool hasK = (fx > 10.0f && fy > 10.0f);
  const bool stripFit = (keptRawCount < rawCount);

  inBuf.clear();
  outBuf.clear();
  int inCount = 0;
  int outCount = 0;

  int read = H_LEN;
  int write = H_LEN;
  while (read + 3 <= curLength) {
    const int kind = static_cast<int>(data[read]);
    const int stride = static_cast<int>(data[read + 1]);
    const int count = static_cast<int>(data[read + 2]);
    if (stride < 0 || count < 0 || read + 3 + stride * count > curLength) break;
    const int total = 3 + stride * count;
    const int srcBase = read + 3;

    if (kind == LAYER_LASER_RAW) {
      // Emitted below strictly before any LASER_IN / LASER_OUT layer.
    } else if (kind == LAYER_LASER_IN) {
      if (stride == 2 && count > 0 && keptRawCount > 0) {
        for (int i = 0; i < count; ++i) {
          const float px = data[srcBase + i * 2];
          const float py = data[srcBase + i * 2 + 1];
          if (isNearKeptPoint(keptX.data(), keptY.data(), keptRawCount, px, py, 4.0f)) {
            inBuf.push_back(px);
            inBuf.push_back(py);
            inCount++;
          }
        }
      }
    } else if (kind == LAYER_LASER_OUT) {
      if (stride == 2 && count > 0 && keptRawCount > 0) {
        for (int i = 0; i < count; ++i) {
          const float px = data[srcBase + i * 2];
          const float py = data[srcBase + i * 2 + 1];
          if (isNearKeptPoint(keptX.data(), keptY.data(), keptRawCount, px, py, 4.0f)) {
            outBuf.push_back(px);
            outBuf.push_back(py);
            outCount++;
          }
        }
      }
    } else if (kind == LAYER_LASER_FIT) {
      if (!stripFit) {
        if (write != read) {
          std::memmove(data.data() + write, data.data() + read, static_cast<size_t>(total) * sizeof(float));
        }
        write += total;
      }
    } else if (kind == LAYER_LASER_CAM && stride == 3 && count > 0) {
      const int headerWrite = write;
      data[write++] = static_cast<float>(kind);
      data[write++] = static_cast<float>(stride);
      write++;
      int kept = 0;
      if (count == rawCount) {
        for (int i = 0; i < count; ++i) {
          if (!keep[i]) continue;
          const int off = srcBase + i * 3;
          const float x = data[off];
          const float y = data[off + 1];
          const float z = data[off + 2];
          data[write++] = x;
          data[write++] = y;
          data[write++] = z;
          kept++;
        }
      } else if (hasK) {
        const double k1 = dist5 ? dist5[0] : 0.0;
        const double k2 = dist5 ? dist5[1] : 0.0;
        const double p1 = dist5 ? dist5[2] : 0.0;
        const double p2 = dist5 ? dist5[3] : 0.0;
        const double k3 = dist5 ? dist5[4] : 0.0;
        const bool hasDist = (std::fabs(k1) >= 1e-8 || std::fabs(k2) >= 1e-8 ||
                              std::fabs(p1) >= 1e-8 || std::fabs(p2) >= 1e-8 ||
                              std::fabs(k3) >= 1e-8);
        for (int i = 0; i < count; ++i) {
          const int off = srcBase + i * 3;
          const float x = data[off];
          const float y = data[off + 1];
          const float lz = data[off + 2];
          if (lz <= 1.0f) continue;
          const double xn = static_cast<double>(x) / static_cast<double>(lz);
          const double yn = static_cast<double>(y) / static_cast<double>(lz);
          double xd = xn, yd = yn;
          if (hasDist) {
            const double r2 = xn * xn + yn * yn;
            const double radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
            xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
            yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
          }
          const float px = static_cast<float>(static_cast<double>(fx) * xd + static_cast<double>(cx));
          const float py = static_cast<float>(static_cast<double>(fy) * yd + static_cast<double>(cy));
          if (isNearKeptPoint(keptX.data(), keptY.data(), keptRawCount, px, py, 16.0f)) {
            data[write++] = x;
            data[write++] = y;
            data[write++] = lz;
            kept++;
          }
        }
      } else {
        for (int i = 0; i < count; ++i) {
          const int off = srcBase + i * 3;
          const float x = data[off];
          const float y = data[off + 1];
          const float z = data[off + 2];
          data[write++] = x;
          data[write++] = y;
          data[write++] = z;
          kept++;
        }
      }
      if (kept == 0) {
        write = headerWrite;
      } else {
        data[headerWrite + 2] = static_cast<float>(kept);
      }
    } else {
      if (write != read) {
        std::memmove(data.data() + write, data.data() + read, static_cast<size_t>(total) * sizeof(float));
      }
      write += total;
    }
    read += total;
  }

  const int rawLayerFloats = (keptRawCount > 0) ? (3 + keptRawCount * 2) : 0;
  const int inLayerFloats = (inCount > 0) ? (3 + inCount * 2) : 0;
  const int outLayerFloats = (outCount > 0) ? (3 + outCount * 2) : 0;
  const int needed = write + rawLayerFloats + inLayerFloats + outLayerFloats;
  if (static_cast<size_t>(needed) > data.size()) {
    data.resize(static_cast<size_t>(needed));
  }

  if (keptRawCount > 0) {
    data[write++] = static_cast<float>(LAYER_LASER_RAW);
    data[write++] = 2.0f;
    data[write++] = static_cast<float>(keptRawCount);
    for (int i = 0; i < keptRawCount; ++i) {
      data[write++] = keptX[i];
      data[write++] = keptY[i];
    }
  }
  if (inCount > 0) {
    data[write++] = static_cast<float>(LAYER_LASER_IN);
    data[write++] = 2.0f;
    data[write++] = static_cast<float>(inCount);
    std::memcpy(data.data() + write, inBuf.data(), static_cast<size_t>(inCount) * 2u * sizeof(float));
    write += inCount * 2;
  }
  if (outCount > 0) {
    data[write++] = static_cast<float>(LAYER_LASER_OUT);
    data[write++] = 2.0f;
    data[write++] = static_cast<float>(outCount);
    std::memcpy(data.data() + write, outBuf.data(), static_cast<size_t>(outCount) * 2u * sizeof(float));
    write += outCount * 2;
  }
  if (data.size() >= static_cast<size_t>(H_LEN)) {
    data[H_LASER_POINTS] = static_cast<float>(keptRawCount);
  }
  return write;
}

// Fast open-addressed 64-bit integer cell hash map (for UW 1-to-1 cross-segment cell uniqueness).
class FlatCellOwnerMap {
 public:
  void resetForCount(int maxEntries) {
    int needCap = 64;
    while (needCap < maxEntries * 4) needCap <<= 1;
    if (static_cast<int>(epoch_.size()) < needCap) {
      epoch_.assign(static_cast<size_t>(needCap), 0u);
      keys_.resize(static_cast<size_t>(needCap));
      vals_.resize(static_cast<size_t>(needCap));
      mask_ = static_cast<uint32_t>(needCap - 1);
      gen_ = 1u;
    } else {
      if (++gen_ == 0u) {
        std::fill(epoch_.begin(), epoch_.end(), 0u);
        gen_ = 1u;
      }
    }
  }

  int find(uint64_t key) const {
    uint32_t slot = hash64(key) & mask_;
    while (epoch_[slot] == gen_) {
      if (keys_[slot] == key) return vals_[slot];
      slot = (slot + 1u) & mask_;
    }
    return -1;
  }

  void put(uint64_t key, int val) {
    uint32_t slot = hash64(key) & mask_;
    while (epoch_[slot] == gen_) {
      if (keys_[slot] == key) {
        vals_[slot] = val;
        return;
      }
      slot = (slot + 1u) & mask_;
    }
    epoch_[slot] = gen_;
    keys_[slot] = key;
    vals_[slot] = val;
  }

 private:
  static uint32_t hash64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return static_cast<uint32_t>(k);
  }

  std::vector<uint32_t> epoch_;
  std::vector<uint64_t> keys_;
  std::vector<int> vals_;
  uint32_t mask_ = 0u;
  uint32_t gen_ = 1u;
};

// In-place depth clip for FrameResult.data matching FrameProcessor.clipLaserCamByDepth +
// StereoLaserTriangulator.replaceLaserCamInResult.
inline int clipLaserCamByDepthInBuffer(
    std::vector<float> &data,
    int curLength,
    float minMm,
    float maxMm) {
  int camOff = -1;
  int camCount = 0;
  int i = H_LEN;
  while (i + 3 <= curLength) {
    const int kind = static_cast<int>(data[i]);
    const int stride = static_cast<int>(data[i + 1]);
    const int count = static_cast<int>(data[i + 2]);
    if (stride < 0 || count < 0 || i + 3 + stride * count > curLength) break;
    if (kind == LAYER_LASER_CAM && stride == 3 && count > 0 && camOff < 0) {
      camOff = i + 3;
      camCount = count;
    }
    i += 3 + stride * count;
  }
  if (camOff < 0 || camCount <= 0) return curLength;

  thread_local std::vector<float> keptPts;
  keptPts.resize(static_cast<size_t>(camCount) * 3u);
  int kept = 0;
  for (int k = 0; k < camCount; ++k) {
    const int b = camOff + k * 3;
    const float x = data[b];
    const float y = data[b + 1];
    const float z = data[b + 2];
    if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && z >= minMm && z <= maxMm) {
      keptPts[kept * 3] = x;
      keptPts[kept * 3 + 1] = y;
      keptPts[kept * 3 + 2] = z;
      kept++;
    }
  }
  if (kept >= camCount) return curLength;

  // Strip existing LASER_CAM layer(s) and append compacted LASER_CAM if kept > 0.
  int read = H_LEN;
  int write = H_LEN;
  while (read + 3 <= curLength) {
    const int kind = static_cast<int>(data[read]);
    const int stride = static_cast<int>(data[read + 1]);
    const int cnt = static_cast<int>(data[read + 2]);
    if (stride < 0 || cnt < 0 || read + 3 + stride * cnt > curLength) break;
    const int total = 3 + stride * cnt;
    if (kind != LAYER_LASER_CAM) {
      if (write != read) {
        std::memmove(data.data() + write, data.data() + read, static_cast<size_t>(total) * sizeof(float));
      }
      write += total;
    }
    read += total;
  }

  if (kept > 0) {
    const int needed = write + 3 + kept * 3;
    if (static_cast<size_t>(needed) > data.size()) {
      data.resize(static_cast<size_t>(needed));
    }
    data[write++] = static_cast<float>(LAYER_LASER_CAM);
    data[write++] = 3.0f;
    data[write++] = static_cast<float>(kept);
    std::memcpy(data.data() + write, keptPts.data(), static_cast<size_t>(kept) * 3u * sizeof(float));
    write += kept * 3;
    if (data.size() >= static_cast<size_t>(H_LEN)) {
      data[H_LASER_STATE] = 2.0f;
      data[H_LASER_POINTS] = static_cast<float>(kept);
    }
  } else {
    if (data.size() >= static_cast<size_t>(H_LEN)) {
      data[H_LASER_POINTS] = 0.0f;
    }
  }
  return write;
}

// ============================================================================================
// A.2) Native Handle-Based LiveLaserDriftMonitor (exact 1:1 port of LiveLaserDriftMonitor.kt)
// ============================================================================================
class NativeDriftMonitor {
 public:
  static constexpr float VOXEL_SIZE_M = 0.004f;
  static constexpr float INV_VOXEL_SIZE_M = 1.0f / VOXEL_SIZE_M;
  static constexpr int MAX_VOXELS = 8192;
  static constexpr int HASH_CAP = 16384;
  static constexpr uint32_t HASH_MASK = HASH_CAP - 1;
  static constexpr int COORD_BIAS = 1 << 20;
  static constexpr int64_t COORD_MASK = 0x1FFFFFLL;

  static constexpr int MIN_POINTS_PER_FRAME = 6;
  static constexpr int MAX_QUERY_POINTS_PER_FRAME = 48;
  static constexpr int MAX_SAMPLES_PER_FRAME = 6;
  static constexpr int MAX_VOXEL_MEAN_COUNT = 8;
  static constexpr float MIN_DEPTH_MM = 60.0f;
  static constexpr float MAX_DEPTH_MM = 1500.0f;
  static constexpr double BOX_PAD_M = 0.05;
  static constexpr float MAX_CENTROID_RADIUS_SQ_M = 1.0f * 1.0f;
  static constexpr int CENTROID_INIT_FRAMES = 10;

  static constexpr float MIN_TANGENT_SPAN_SQ_M = 0.0015f * 0.0015f;
  static constexpr float MAX_TANGENT_SPAN_SQ_M = 0.035f * 0.035f;
  static constexpr float MIN_NORMAL_NEIGHBOR_DIST_SQ_M = 0.002f * 0.002f;
  static constexpr float MAX_NORMAL_NEIGHBOR_DIST_SQ_M = 0.014f * 0.014f;
  static constexpr float MAX_CROSS_MATCH_DIST_SQ_M = 0.012f * 0.012f;
  static constexpr float MAX_TANGENTIAL_OFFSET_SQ_M = 0.008f * 0.008f;
  static constexpr float MIN_SIN_CROSS_SQ = 0.35f * 0.35f;

  static constexpr float CROSS_PASS_MAX_DOT = 0.85f;
  static constexpr float SAME_PASS_MIN_DOT = 0.90f;
  static constexpr int64_t CROSS_PASS_MIN_DT_NS = 500000000LL;

  static constexpr int WINDOW_SIZE = 256;
  static constexpr int MIN_CROSS_PASS_SAMPLES = 25;
  static constexpr int MIN_CROSS_PASS_FRAMES = 5;
  static constexpr double CROSS_PASS_WARN_MM = 2.0;
  static constexpr double CROSS_PASS_CLEAR_MM = 1.6;

  static constexpr int MIN_STEREO_COMPARED_POINTS = 8;
  static constexpr double MAX_STEREO_MAD_MM = 10.0;
  static constexpr double STEREO_WARN_DELTA_MM = 3.0;
  static constexpr double STEREO_CLEAR_DELTA_MM = 2.4;
  static constexpr int STEREO_WARN_CONSECUTIVE = 4;
  static constexpr int STEREO_CLEAR_CONSECUTIVE = 2;
  static constexpr int STEREO_SMOOTH_WINDOW = 4;

  void reset() {
    std::lock_guard<std::mutex> lk(mtx_);
    if (epoch_ == INT_MAX) {
      std::memset(hashEpoch_, 0, sizeof(hashEpoch_));
      epoch_ = 1;
    } else {
      epoch_++;
    }
    voxelCount_ = 0;
    hasCentroid_ = false;
    centroidFrames_ = 0;
    centroidX_ = 0.0f; centroidY_ = 0.0f; centroidZ_ = 0.0f;
    ringWriteIdx_ = 0;
    ringCount_ = 0;
    crossPassFrames_ = 0;
    crossPassMedianMm_ = std::numeric_limits<double>::quiet_NaN();
    crossPassWarn_ = false;
    stereoRingIdx_ = 0;
    stereoRingCount_ = 0;
    stereoWarnStreak_ = 0;
    stereoOkStreak_ = 0;
    stereoLastDeltaMm_ = std::numeric_limits<double>::quiet_NaN();
    stereoDisplayMm_ = std::numeric_limits<double>::quiet_NaN();
    stereoWarn_ = false;
  }

  void feedPointsCamMm(
      const float *camPtsMm,
      int offset,
      int pointCount,
      const double *r9,
      const double *t3,
      int64_t timestampNs,
      const double *scanBox7) {
    if (pointCount < MIN_POINTS_PER_FRAME || offset < 0) return;
    const double r0 = r9[0], r1 = r9[1], r2 = r9[2];
    const double r3 = r9[3], r4 = r9[4], r5 = r9[5];
    const double r6 = r9[6], r7 = r9[7], r8 = r9[8];
    const double tx = t3[0], ty = t3[1], tz = t3[2];
    const double cx = -(r0 * tx + r3 * ty + r6 * tz);
    const double cy = -(r1 * tx + r4 * ty + r7 * tz);
    const double cz = -(r2 * tx + r5 * ty + r8 * tz);
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(cz)) return;

    const bool useBox = (scanBox7 != nullptr);
    const double boxWx = useBox ? scanBox7[0] : 0.0;
    const double boxWy = useBox ? scanBox7[1] : 0.0;
    const double boxWz = useBox ? scanBox7[2] : 0.0;
    const double boxHx = (useBox ? scanBox7[3] : 0.0) + BOX_PAD_M;
    const double boxHy = (useBox ? scanBox7[4] : 0.0) + BOX_PAD_M;
    const double boxHz = (useBox ? scanBox7[5] : 0.0) + BOX_PAD_M;
    const double boxYaw = useBox ? scanBox7[6] : 0.0;
    const double boxCos = (useBox && boxYaw != 0.0) ? std::cos(boxYaw) : 1.0;
    const double boxSin = (useBox && boxYaw != 0.0) ? std::sin(boxYaw) : 0.0;

    std::lock_guard<std::mutex> lk(mtx_);

    const int stride = std::max(1, (pointCount + MAX_QUERY_POINTS_PER_FRAME - 1) / MAX_QUERY_POINTS_PER_FRAME);
    int m = 0;
    double sumX = 0.0, sumY = 0.0, sumZ = 0.0;
    for (int pi = 0; pi < pointCount && m < MAX_QUERY_POINTS_PER_FRAME; pi += stride) {
      const int base = offset + pi * 3;
      const float lxMm = camPtsMm[base];
      const float lyMm = camPtsMm[base + 1];
      const float lzMm = camPtsMm[base + 2];
      if (!std::isfinite(lxMm) || !std::isfinite(lyMm) || !std::isfinite(lzMm) ||
          lzMm < MIN_DEPTH_MM || lzMm > MAX_DEPTH_MM) {
        continue;
      }
      const double dcx = static_cast<double>(lxMm) * 0.001 - tx;
      const double dcy = static_cast<double>(lyMm) * 0.001 - ty;
      const double dcz = static_cast<double>(lzMm) * 0.001 - tz;
      const double wx = r0 * dcx + r3 * dcy + r6 * dcz;
      const double wy = r1 * dcx + r4 * dcy + r7 * dcz;
      const double wz = r2 * dcx + r5 * dcy + r8 * dcz;
      if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz)) continue;

      if (useBox) {
        const double bdz = wz - boxWz;
        if (std::fabs(bdz) > boxHz) continue;
        const double bdx = wx - boxWx;
        const double bdy = wy - boxWy;
        if (boxYaw == 0.0) {
          if (std::fabs(bdx) > boxHx || std::fabs(bdy) > boxHy) continue;
        } else {
          const double lx = boxCos * bdx + boxSin * bdy;
          const double ly = -boxSin * bdx + boxCos * bdy;
          if (std::fabs(lx) > boxHx || std::fabs(ly) > boxHy) continue;
        }
      } else if (hasCentroid_) {
        const float cdx = static_cast<float>(wx) - centroidX_;
        const float cdy = static_cast<float>(wy) - centroidY_;
        const float cdz = static_cast<float>(wz) - centroidZ_;
        if (cdx * cdx + cdy * cdy + cdz * cdz > MAX_CENTROID_RADIUS_SQ_M) continue;
      }

      const double rvx = wx - cx;
      const double rvy = wy - cy;
      const double rvz = wz - cz;
      const double rLen = std::sqrt(rvx * rvx + rvy * rvy + rvz * rvz);
      if (rLen < 0.05) continue;
      const double invR = 1.0 / rLen;

      frameWx_[m] = static_cast<float>(wx);
      frameWy_[m] = static_cast<float>(wy);
      frameWz_[m] = static_cast<float>(wz);
      frameDx_[m] = static_cast<float>(rvx * invR);
      frameDy_[m] = static_cast<float>(rvy * invR);
      frameDz_[m] = static_cast<float>(rvz * invR);
      sumX += wx; sumY += wy; sumZ += wz;
      m++;
    }
    if (m < 3) return;

    if (!useBox && centroidFrames_ < CENTROID_INIT_FRAMES) {
      const float mx = static_cast<float>(sumX / m);
      const float my = static_cast<float>(sumY / m);
      const float mz = static_cast<float>(sumZ / m);
      if (!hasCentroid_) {
        centroidX_ = mx; centroidY_ = my; centroidZ_ = mz;
        hasCentroid_ = true;
      } else {
        const float w = 1.0f / static_cast<float>(centroidFrames_ + 1);
        centroidX_ += (mx - centroidX_) * w;
        centroidY_ += (my - centroidY_) * w;
        centroidZ_ += (mz - centroidZ_) * w;
      }
      centroidFrames_++;
    }

    for (int k = 0; k < m; ++k) {
      bool ok = false;
      float ttx = 0.0f, tty = 0.0f, ttz = 0.0f;
      if (k > 0 && k + 1 < m) {
        const float dx = frameWx_[k + 1] - frameWx_[k - 1];
        const float dy = frameWy_[k + 1] - frameWy_[k - 1];
        const float dz = frameWz_[k + 1] - frameWz_[k - 1];
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= MIN_TANGENT_SPAN_SQ_M && d2 <= MAX_TANGENT_SPAN_SQ_M) {
          const float inv = 1.0f / std::sqrt(d2);
          ttx = dx * inv; tty = dy * inv; ttz = dz * inv;
          ok = true;
        }
      }
      if (!ok && k + 1 < m) {
        const float dx = frameWx_[k + 1] - frameWx_[k];
        const float dy = frameWy_[k + 1] - frameWy_[k];
        const float dz = frameWz_[k + 1] - frameWz_[k];
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= MIN_TANGENT_SPAN_SQ_M && d2 <= MAX_TANGENT_SPAN_SQ_M) {
          const float inv = 1.0f / std::sqrt(d2);
          ttx = dx * inv; tty = dy * inv; ttz = dz * inv;
          ok = true;
        }
      }
      if (!ok && k > 0) {
        const float dx = frameWx_[k] - frameWx_[k - 1];
        const float dy = frameWy_[k] - frameWy_[k - 1];
        const float dz = frameWz_[k] - frameWz_[k - 1];
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= MIN_TANGENT_SPAN_SQ_M && d2 <= MAX_TANGENT_SPAN_SQ_M) {
          const float inv = 1.0f / std::sqrt(d2);
          ttx = dx * inv; tty = dy * inv; ttz = dz * inv;
          ok = true;
        }
      }
      frameHasTan_[k] = ok ? 1u : 0u;
      frameTx_[k] = ttx; frameTy_[k] = tty; frameTz_[k] = ttz;
    }

    static constexpr int CARDINAL2_DX[6] = {-2, 2, 0, 0, 0, 0};
    static constexpr int CARDINAL2_DY[6] = {0, 0, -2, 2, 0, 0};
    static constexpr int CARDINAL2_DZ[6] = {0, 0, 0, 0, -2, 2};

    int frameResCount = 0;
    for (int k = 0; k < m; ++k) {
      const float px = frameWx_[k], py = frameWy_[k], pz = frameWz_[k];
      const float d2x = frameDx_[k], d2y = frameDy_[k], d2z = frameDz_[k];
      const bool hasT2 = (frameHasTan_[k] != 0u);
      const float t2x = frameTx_[k], t2y = frameTy_[k], t2z = frameTz_[k];

      const int vx0 = static_cast<int>(std::floor(px * INV_VOXEL_SIZE_M));
      const int vy0 = static_cast<int>(std::floor(py * INV_VOXEL_SIZE_M));
      const int vz0 = static_cast<int>(std::floor(pz * INV_VOXEL_SIZE_M));

      int bestCrossIdx = -1;
      float bestCrossD2 = MAX_CROSS_MATCH_DIST_SQ_M;
      int bestSame2Idx = -1;
      float bestSame2D2 = MAX_NORMAL_NEIGHBOR_DIST_SQ_M;

      for (int dz = -1; dz <= 1; ++dz) {
        const int vz = vz0 + dz;
        for (int dy = -1; dy <= 1; ++dy) {
          const int vy = vy0 + dy;
          for (int dx = -1; dx <= 1; ++dx) {
            const int idx = findVoxelLocked(vx0 + dx, vy, vz);
            if (idx < 0) continue;
            const float dot = voxDirX_[idx] * d2x + voxDirY_[idx] * d2y + voxDirZ_[idx] * d2z;
            const int64_t dtNs = timestampNs - voxTsNs_[idx];
            if (dot < CROSS_PASS_MAX_DOT && dtNs >= CROSS_PASS_MIN_DT_NS) {
              const float ex = px - voxX_[idx];
              const float ey = py - voxY_[idx];
              const float ez = pz - voxZ_[idx];
              const float d2 = ex * ex + ey * ey + ez * ez;
              if (d2 < bestCrossD2) {
                bestCrossD2 = d2;
                bestCrossIdx = idx;
              }
            } else if (hasT2 && dot >= SAME_PASS_MIN_DOT) {
              const float ex = voxX_[idx] - px;
              const float ey = voxY_[idx] - py;
              const float ez = voxZ_[idx] - pz;
              const float d2 = ex * ex + ey * ey + ez * ez;
              if (d2 > MIN_NORMAL_NEIGHBOR_DIST_SQ_M && d2 < bestSame2D2) {
                const float cpx = t2y * ez - t2z * ey;
                const float cpy = t2z * ex - t2x * ez;
                const float cpz = t2x * ey - t2y * ex;
                const float cp2 = cpx * cpx + cpy * cpy + cpz * cpz;
                if (cp2 >= MIN_SIN_CROSS_SQ * d2) {
                  bestSame2D2 = d2;
                  bestSame2Idx = idx;
                }
              }
            }
          }
        }
      }

      for (int c = 0; c < 6; ++c) {
        const int idx = findVoxelLocked(
            vx0 + CARDINAL2_DX[c], vy0 + CARDINAL2_DY[c], vz0 + CARDINAL2_DZ[c]);
        if (idx < 0) continue;
        const float dot = voxDirX_[idx] * d2x + voxDirY_[idx] * d2y + voxDirZ_[idx] * d2z;
        const int64_t dtNs = timestampNs - voxTsNs_[idx];
        if (dot < CROSS_PASS_MAX_DOT && dtNs >= CROSS_PASS_MIN_DT_NS) {
          const float ex = px - voxX_[idx];
          const float ey = py - voxY_[idx];
          const float ez = pz - voxZ_[idx];
          const float d2 = ex * ex + ey * ey + ez * ez;
          if (d2 < bestCrossD2) {
            bestCrossD2 = d2;
            bestCrossIdx = idx;
          }
        }
      }

      if (bestCrossIdx >= 0) {
        const float t1x = voxTanX_[bestCrossIdx];
        const float t1y = voxTanY_[bestCrossIdx];
        const float t1z = voxTanZ_[bestCrossIdx];
        const bool hasT1 = (t1x * t1x + t1y * t1y + t1z * t1z) > 0.5f;

        bool hasNormal = false;
        float nx = 0.0f, ny = 0.0f, nz = 0.0f;

        if (hasT1 && hasT2) {
          const float cpx = t1y * t2z - t1z * t2y;
          const float cpy = t1z * t2x - t1x * t2z;
          const float cpz = t1x * t2y - t1y * t2x;
          const float cp2 = cpx * cpx + cpy * cpy + cpz * cpz;
          if (cp2 >= MIN_SIN_CROSS_SQ) {
            const float inv = 1.0f / std::sqrt(cp2);
            nx = cpx * inv; ny = cpy * inv; nz = cpz * inv;
            hasNormal = true;
          }
        }

        if (!hasNormal && hasT1) {
          const float bX = voxX_[bestCrossIdx], bY = voxY_[bestCrossIdx], bZ = voxZ_[bestCrossIdx];
          const float bDx = voxDirX_[bestCrossIdx], bDy = voxDirY_[bestCrossIdx], bDz = voxDirZ_[bestCrossIdx];
          const int bvx0 = static_cast<int>(std::floor(bX * INV_VOXEL_SIZE_M));
          const int bvy0 = static_cast<int>(std::floor(bY * INV_VOXEL_SIZE_M));
          const int bvz0 = static_cast<int>(std::floor(bZ * INV_VOXEL_SIZE_M));
          float bestJ2D2 = MAX_NORMAL_NEIGHBOR_DIST_SQ_M;
          for (int ndz = -1; ndz <= 1; ++ndz) {
            const int nvz = bvz0 + ndz;
            for (int ndy = -1; ndy <= 1; ++ndy) {
              const int nvy = bvy0 + ndy;
              for (int ndx = -1; ndx <= 1; ++ndx) {
                if (ndx == 0 && ndy == 0 && ndz == 0) continue;
                const int j2 = findVoxelLocked(bvx0 + ndx, nvy, nvz);
                if (j2 < 0 || j2 == bestCrossIdx) continue;
                const float dot12 = voxDirX_[j2] * bDx + voxDirY_[j2] * bDy + voxDirZ_[j2] * bDz;
                if (dot12 < SAME_PASS_MIN_DOT) continue;
                const float sx = voxX_[j2] - bX;
                const float sy = voxY_[j2] - bY;
                const float sz = voxZ_[j2] - bZ;
                const float s2 = sx * sx + sy * sy + sz * sz;
                if (s2 > MIN_NORMAL_NEIGHBOR_DIST_SQ_M && s2 < bestJ2D2) {
                  const float cpx = t1y * sz - t1z * sy;
                  const float cpy = t1z * sx - t1x * sz;
                  const float cpz = t1x * sy - t1y * sx;
                  const float cp2 = cpx * cpx + cpy * cpy + cpz * cpz;
                  if (cp2 >= MIN_SIN_CROSS_SQ * s2) {
                    const float inv = 1.0f / std::sqrt(cp2);
                    nx = cpx * inv; ny = cpy * inv; nz = cpz * inv;
                    bestJ2D2 = s2;
                    hasNormal = true;
                  }
                }
              }
            }
          }
        }

        if (!hasNormal && hasT2 && bestSame2Idx >= 0) {
          const float sx = voxX_[bestSame2Idx] - px;
          const float sy = voxY_[bestSame2Idx] - py;
          const float sz = voxZ_[bestSame2Idx] - pz;
          const float cpx = t2y * sz - t2z * sy;
          const float cpy = t2z * sx - t2x * sz;
          const float cpz = t2x * sy - t2y * sx;
          const float cp2 = cpx * cpx + cpy * cpy + cpz * cpz;
          if (cp2 > 1e-10f) {
            const float inv = 1.0f / std::sqrt(cp2);
            nx = cpx * inv; ny = cpy * inv; nz = cpz * inv;
            hasNormal = true;
          }
        }

        if (hasNormal) {
          const float ex = px - voxX_[bestCrossIdx];
          const float ey = py - voxY_[bestCrossIdx];
          const float ez = pz - voxZ_[bestCrossIdx];
          const float dNormM = std::fabs(ex * nx + ey * ny + ez * nz);
          const float dTangSqM = std::max(0.0f, bestCrossD2 - dNormM * dNormM);
          if (dTangSqM <= MAX_TANGENTIAL_OFFSET_SQ_M) {
            frameResMm_[frameResCount++] = dNormM * 1000.0f;
          }
        }
      }
    }

    for (int k = 0; k < m; ++k) {
      const float px = frameWx_[k], py = frameWy_[k], pz = frameWz_[k];
      const int vx = static_cast<int>(std::floor(px * INV_VOXEL_SIZE_M));
      const int vy = static_cast<int>(std::floor(py * INV_VOXEL_SIZE_M));
      const int vz = static_cast<int>(std::floor(pz * INV_VOXEL_SIZE_M));
      const bool hasT = (frameHasTan_[k] != 0u);
      upsertVoxelLocked(
          vx, vy, vz,
          px, py, pz,
          frameDx_[k], frameDy_[k], frameDz_[k],
          hasT ? frameTx_[k] : 0.0f,
          hasT ? frameTy_[k] : 0.0f,
          hasT ? frameTz_[k] : 0.0f,
          timestampNs);
    }

    if (frameResCount > 0) {
      const int take = std::min(frameResCount, MAX_SAMPLES_PER_FRAME);
      for (int q = 0; q < take; ++q) {
        const float sample = frameResMm_[(q * frameResCount) / take];
        crossPassRing_[ringWriteIdx_] = sample;
        ringWriteIdx_ = (ringWriteIdx_ + 1) % WINDOW_SIZE;
        if (ringCount_ < WINDOW_SIZE) ringCount_++;
      }
      crossPassFrames_++;
      recomputeCrossPassLocked();
    }
  }

  void feedStereoPlaneDelta(double deltaMedianMm, double deltaMadMm, int comparedCount) {
    if (comparedCount < MIN_STEREO_COMPARED_POINTS || !std::isfinite(deltaMedianMm)) return;
    if (std::isfinite(deltaMadMm) && deltaMadMm > MAX_STEREO_MAD_MM) return;

    std::lock_guard<std::mutex> lk(mtx_);
    stereoLastDeltaMm_ = deltaMedianMm;
    const double absDelta = std::fabs(deltaMedianMm);
    stereoAbsRing_[stereoRingIdx_] = absDelta;
    stereoRingIdx_ = (stereoRingIdx_ + 1) % STEREO_SMOOTH_WINDOW;
    if (stereoRingCount_ < STEREO_SMOOTH_WINDOW) stereoRingCount_++;
    double sum = 0.0;
    for (int i = 0; i < stereoRingCount_; ++i) sum += stereoAbsRing_[i];
    stereoDisplayMm_ = sum / stereoRingCount_;

    if (absDelta > STEREO_WARN_DELTA_MM) {
      stereoWarnStreak_++;
      stereoOkStreak_ = 0;
      if (stereoWarnStreak_ >= STEREO_WARN_CONSECUTIVE) {
        stereoWarn_ = true;
      }
    } else if (absDelta <= STEREO_CLEAR_DELTA_MM) {
      stereoWarnStreak_ = 0;
      stereoOkStreak_++;
      if (stereoOkStreak_ >= STEREO_CLEAR_CONSECUTIVE) {
        stereoWarn_ = false;
      }
    } else {
      stereoWarnStreak_ = 0;
    }
  }

  // Writes [status(0=OK,1=WARN), driftMm, crossPassMedianMm, crossPassSamples,
  //         stereoDeltaMm, stereoConsecutiveHits, source(0=NONE,1=CROSS,2=STEREO,3=BOTH), voxelCount].
  void writeMetrics(double *out8) const {
    std::lock_guard<std::mutex> lk(mtx_);
    int src = 0;
    if (crossPassWarn_ && stereoWarn_) src = 3;
    else if (crossPassWarn_) src = 1;
    else if (stereoWarn_) src = 2;

    const int status = (src != 0) ? 1 : 0;
    double driftMm = 0.0;
    if (src == 3) {
      driftMm = std::max(
          std::isfinite(crossPassMedianMm_) ? crossPassMedianMm_ : 0.0,
          std::isfinite(stereoDisplayMm_) ? stereoDisplayMm_ : 0.0);
    } else if (src == 1) {
      driftMm = std::isfinite(crossPassMedianMm_) ? crossPassMedianMm_ : 0.0;
    } else if (src == 2) {
      driftMm = std::isfinite(stereoDisplayMm_) ? stereoDisplayMm_ : 0.0;
    } else {
      if (ringCount_ > 0 && std::isfinite(crossPassMedianMm_)) driftMm = crossPassMedianMm_;
      else if (std::isfinite(stereoDisplayMm_)) driftMm = stereoDisplayMm_;
    }

    out8[0] = static_cast<double>(status);
    out8[1] = driftMm;
    out8[2] = crossPassMedianMm_;
    out8[3] = static_cast<double>(ringCount_);
    out8[4] = stereoLastDeltaMm_;
    out8[5] = static_cast<double>(stereoWarnStreak_);
    out8[6] = static_cast<double>(src);
    out8[7] = static_cast<double>(voxelCount_);
  }

 private:
  static int64_t packKey(int vx, int vy, int vz) {
    const int64_t x = static_cast<int64_t>(vx + COORD_BIAS) & COORD_MASK;
    const int64_t y = static_cast<int64_t>(vy + COORD_BIAS) & COORD_MASK;
    const int64_t z = static_cast<int64_t>(vz + COORD_BIAS) & COORD_MASK;
    return x | (y << 21) | (z << 42);
  }

  static uint32_t hashCoord(int vx, int vy, int vz) {
    const uint32_t h = (static_cast<uint32_t>(vx) * 73856093u) ^
                       (static_cast<uint32_t>(vy) * 19349663u) ^
                       (static_cast<uint32_t>(vz) * 83492791u);
    return h & HASH_MASK;
  }

  int findVoxelLocked(int vx, int vy, int vz) const {
    const int64_t key = packKey(vx, vy, vz);
    uint32_t slot = hashCoord(vx, vy, vz);
    const int ep = epoch_;
    while (hashEpoch_[slot] == ep) {
      if (hashKey_[slot] == key) return hashVal_[slot];
      slot = (slot + 1u) & HASH_MASK;
    }
    return -1;
  }

  void upsertVoxelLocked(
      int vx, int vy, int vz,
      float px, float py, float pz,
      float dx, float dy, float dz,
      float tx, float ty, float tz,
      int64_t timestampNs) {
    const int64_t key = packKey(vx, vy, vz);
    uint32_t slot = hashCoord(vx, vy, vz);
    const int ep = epoch_;
    while (hashEpoch_[slot] == ep) {
      if (hashKey_[slot] == key) {
        const int idx = hashVal_[slot];
        const float dot = voxDirX_[idx] * dx + voxDirY_[idx] * dy + voxDirZ_[idx] * dz;
        const int c = static_cast<int>(voxCount_[idx]);
        if (dot >= CROSS_PASS_MAX_DOT && c < MAX_VOXEL_MEAN_COUNT &&
            (timestampNs - voxTsNs_[idx]) < CROSS_PASS_MIN_DT_NS) {
          const int nc = c + 1;
          const float inv = 1.0f / static_cast<float>(nc);
          voxX_[idx] += (px - voxX_[idx]) * inv;
          voxY_[idx] += (py - voxY_[idx]) * inv;
          voxZ_[idx] += (pz - voxZ_[idx]) * inv;
          voxCount_[idx] = static_cast<int16_t>(nc);
          if ((voxTanX_[idx] * voxTanX_[idx] + voxTanY_[idx] * voxTanY_[idx] + voxTanZ_[idx] * voxTanZ_[idx]) < 0.5f &&
              (tx * tx + ty * ty + tz * tz) > 0.5f) {
            voxTanX_[idx] = tx; voxTanY_[idx] = ty; voxTanZ_[idx] = tz;
          }
        }
        return;
      }
      slot = (slot + 1u) & HASH_MASK;
    }
    if (voxelCount_ >= MAX_VOXELS) return;
    const int idx = voxelCount_++;
    hashEpoch_[slot] = ep;
    hashKey_[slot] = key;
    hashVal_[slot] = idx;
    voxX_[idx] = px; voxY_[idx] = py; voxZ_[idx] = pz;
    voxDirX_[idx] = dx; voxDirY_[idx] = dy; voxDirZ_[idx] = dz;
    voxTanX_[idx] = tx; voxTanY_[idx] = ty; voxTanZ_[idx] = tz;
    voxTsNs_[idx] = timestampNs;
    voxCount_[idx] = 1;
  }

  void recomputeCrossPassLocked() {
    const int n = ringCount_;
    if (n <= 0) {
      crossPassMedianMm_ = std::numeric_limits<double>::quiet_NaN();
      crossPassWarn_ = false;
      return;
    }
    std::memcpy(sortScratch_, crossPassRing_, static_cast<size_t>(n) * sizeof(float));
    std::sort(sortScratch_, sortScratch_ + n);
    const double med = ((n & 1) == 1)
        ? static_cast<double>(sortScratch_[n / 2])
        : 0.5 * (static_cast<double>(sortScratch_[n / 2 - 1]) + static_cast<double>(sortScratch_[n / 2]));
    crossPassMedianMm_ = med;
    if (n >= MIN_CROSS_PASS_SAMPLES && crossPassFrames_ >= MIN_CROSS_PASS_FRAMES) {
      if (!crossPassWarn_ && med > CROSS_PASS_WARN_MM) {
        crossPassWarn_ = true;
      } else if (crossPassWarn_ && med <= CROSS_PASS_CLEAR_MM) {
        crossPassWarn_ = false;
      }
    }
  }

  mutable std::mutex mtx_;
  int hashEpoch_[HASH_CAP] = {};
  int64_t hashKey_[HASH_CAP] = {};
  int hashVal_[HASH_CAP] = {};
  int epoch_ = 1;

  float voxX_[MAX_VOXELS] = {};
  float voxY_[MAX_VOXELS] = {};
  float voxZ_[MAX_VOXELS] = {};
  float voxDirX_[MAX_VOXELS] = {};
  float voxDirY_[MAX_VOXELS] = {};
  float voxDirZ_[MAX_VOXELS] = {};
  float voxTanX_[MAX_VOXELS] = {};
  float voxTanY_[MAX_VOXELS] = {};
  float voxTanZ_[MAX_VOXELS] = {};
  int64_t voxTsNs_[MAX_VOXELS] = {};
  int16_t voxCount_[MAX_VOXELS] = {};
  int voxelCount_ = 0;

  bool hasCentroid_ = false;
  int centroidFrames_ = 0;
  float centroidX_ = 0.0f, centroidY_ = 0.0f, centroidZ_ = 0.0f;

  float frameWx_[MAX_QUERY_POINTS_PER_FRAME] = {};
  float frameWy_[MAX_QUERY_POINTS_PER_FRAME] = {};
  float frameWz_[MAX_QUERY_POINTS_PER_FRAME] = {};
  float frameDx_[MAX_QUERY_POINTS_PER_FRAME] = {};
  float frameDy_[MAX_QUERY_POINTS_PER_FRAME] = {};
  float frameDz_[MAX_QUERY_POINTS_PER_FRAME] = {};
  float frameTx_[MAX_QUERY_POINTS_PER_FRAME] = {};
  float frameTy_[MAX_QUERY_POINTS_PER_FRAME] = {};
  float frameTz_[MAX_QUERY_POINTS_PER_FRAME] = {};
  uint8_t frameHasTan_[MAX_QUERY_POINTS_PER_FRAME] = {};
  float frameResMm_[MAX_QUERY_POINTS_PER_FRAME] = {};

  float crossPassRing_[WINDOW_SIZE] = {};
  float sortScratch_[WINDOW_SIZE] = {};
  int ringWriteIdx_ = 0;
  int ringCount_ = 0;
  int crossPassFrames_ = 0;
  double crossPassMedianMm_ = std::numeric_limits<double>::quiet_NaN();
  bool crossPassWarn_ = false;

  double stereoAbsRing_[STEREO_SMOOTH_WINDOW] = {};
  int stereoRingIdx_ = 0;
  int stereoRingCount_ = 0;
  int stereoWarnStreak_ = 0;
  int stereoOkStreak_ = 0;
  double stereoLastDeltaMm_ = std::numeric_limits<double>::quiet_NaN();
  double stereoDisplayMm_ = std::numeric_limits<double>::quiet_NaN();
  bool stereoWarn_ = false;
};

// Maps analysis pixel (u, v) through OverlayView.onDraw's sensor rotation + view scale/offset matrix.
inline void mapFramePixelToScreen(
    float u, float v,
    float fw, float fh,
    int rotNorm,
    float cosR, float sinR,
    float viewScale, float viewOffsetX, float viewOffsetY,
    float &outSx, float &outSy) {
  float rx, ry;
  switch (rotNorm) {
    case 0:
      rx = u;
      ry = v;
      break;
    case 90:
      rx = fh - v;
      ry = u;
      break;
    case 180:
      rx = fw - u;
      ry = fh - v;
      break;
    case 270:
      rx = v;
      ry = fw - u;
      break;
    default:
      rx = u * cosR - v * sinR;
      ry = u * sinR + v * cosR;
      break;
  }
  outSx = rx * viewScale + viewOffsetX;
  outSy = ry * viewScale + viewOffsetY;
}

}  // namespace

// ============================================================================================
// JNI Exports (Java_com_rawmechatronics_easyscanner_NativeLib_...)
// ============================================================================================

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeUwPlaneGatePhase2AndPrune(
    JNIEnv *env, jclass,
    jfloatArray frameDataJ, jint frameLength,
    jdoubleArray wideCam11J,
    jbyteArray uwYJ, jbyteArray uwUJ, jbyteArray uwVJ,
    jint uwW, jint uwH, jint uwYStride, jint uwUvStride, jint uwUvPixStride,
    jdoubleArray uwCam11J,
    jdoubleArray tUwFromWide16J,
    jdouble planeNx, jdouble planeNy, jdouble planeNz, jdouble planeDMm,
    jint mode,
    jdouble dtSec,
    jdoubleArray omegaWide3J,
    jdoubleArray velWide3J,
    jdouble wideSkewSec, jdouble uwSkewSec,
    jdoubleArray compactDist5J,
    jobject wideYBufJ, jobject wideUBufJ, jobject wideVBufJ,
    jint wideYLimit, jint wideUvLimit,
    jint wideYStride, jint wideUvStride, jint wideUvPixStride,
    jdouble diodeOffsetMm,
    jlongArray estBins42J,
    jdoubleArray estState6J,
    jintArray outCounts11J,
    jdoubleArray outStatsJ) {
  if (!frameDataJ || !outCounts11J || !outStatsJ || frameLength < H_LEN) {
    return JNI_FALSE;
  }
  const jsize dataCap = env->GetArrayLength(frameDataJ);
  if (frameLength > dataCap || env->GetArrayLength(outCounts11J) < 11 ||
      env->GetArrayLength(outStatsJ) < 1) {
    return JNI_FALSE;
  }

  thread_local std::vector<float> data;
  data.resize(static_cast<size_t>(frameLength));
  env->GetFloatArrayRegion(frameDataJ, 0, frameLength, data.data());
  if (env->ExceptionCheck()) return JNI_FALSE;

  auto writeBypass = [&](int bypassCode, int rawCount, int confCnt, int inFov, int outFov, double sBias) -> jboolean {
    jint counts[11] = {
        0,
        static_cast<jint>(rawCount),
        0,
        static_cast<jint>(rawCount),
        static_cast<jint>(confCnt),
        static_cast<jint>(inFov),
        static_cast<jint>(outFov),
        0,
        0,
        frameLength,
        static_cast<jint>(bypassCode),
    };
    const double sOut = std::isfinite(sBias) ? sBias : 0.0;
    env->SetIntArrayRegion(outCounts11J, 0, 11, counts);
    env->SetDoubleArrayRegion(outStatsJ, 0, 1, &sOut);
    return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
  };

  // 1. Discover LASER_RAW layer in FrameResult.data.
  int rawOffset = -1;
  int rawCount = 0;
  {
    int pos = H_LEN;
    while (pos + 3 <= frameLength) {
      const int kind = static_cast<int>(data[pos]);
      const int stride = static_cast<int>(data[pos + 1]);
      const int count = static_cast<int>(data[pos + 2]);
      if (stride < 0 || count < 0 || pos + 3 + stride * count > frameLength) break;
      if (kind == LAYER_LASER_RAW && stride == 2 && count > 0) {
        rawOffset = pos + 3;
        rawCount = count;
      }
      pos += 3 + stride * count;
    }
  }
  if (rawOffset < 0 || rawCount < MIN_GATE_PASS_POINTS) {
    return writeBypass(UW_BYPASS_FEW_RAW, rawCount, 0, 0, 0, 0.0);
  }

  if (!wideCam11J || !uwCam11J || !tUwFromWide16J || !uwYJ || !uwUJ || !uwVJ ||
      env->GetArrayLength(wideCam11J) < 11 ||
      env->GetArrayLength(uwCam11J) < 11 ||
      env->GetArrayLength(tUwFromWide16J) < 16) {
    return writeBypass(UW_BYPASS_BAD_MODEL, rawCount, 0, 0, 0, 0.0);
  }

  double wCamArr[11], uCamArr[11], tUwWIn[16];
  env->GetDoubleArrayRegion(wideCam11J, 0, 11, wCamArr);
  env->GetDoubleArrayRegion(uwCam11J, 0, 11, uCamArr);
  env->GetDoubleArrayRegion(tUwFromWide16J, 0, 16, tUwWIn);
  if (env->ExceptionCheck()) return JNI_FALSE;

  CamModel wideCam, uwCam;
  wideCam.load11(wCamArr);
  uwCam.load11(uCamArr);

  if (wideCam.fx <= 10.0 || wideCam.fy <= 10.0 || uwCam.fx <= 10.0 || uwCam.fy <= 10.0 ||
      uwW < 32 || uwH < 32 || uwYStride <= 0 || uwUvStride <= 0 || uwUvPixStride <= 0 ||
      !std::isfinite(planeDMm) || std::fabs(planeDMm) < 15.0 ||
      !std::isfinite(planeNx) || !std::isfinite(planeNy) || !std::isfinite(planeNz)) {
    return writeBypass(UW_BYPASS_BAD_MODEL, rawCount, 0, 0, 0, 0.0);
  }
  if (!std::isfinite(dtSec) || std::fabs(dtSec) > 0.05) {
    return writeBypass(UW_BYPASS_STALE_UW, rawCount, 0, 0, 0, 0.0);
  }

  double omegaW[3] = {0.0, 0.0, 0.0};
  double velW[3] = {0.0, 0.0, 0.0};
  bool hasTwist = false;
  if (omegaWide3J && velWide3J &&
      env->GetArrayLength(omegaWide3J) >= 3 && env->GetArrayLength(velWide3J) >= 3) {
    env->GetDoubleArrayRegion(omegaWide3J, 0, 3, omegaW);
    env->GetDoubleArrayRegion(velWide3J, 0, 3, velW);
    if (env->ExceptionCheck()) return JNI_FALSE;
    hasTwist = std::isfinite(omegaW[0]) && std::isfinite(omegaW[1]) && std::isfinite(omegaW[2]) &&
               std::isfinite(velW[0]) && std::isfinite(velW[1]) && std::isfinite(velW[2]);
  }

  double tUwWEff[16];
  compensateSyncTransformSe3(tUwWIn, dtSec, omegaW, velW, hasTwist, tUwWEff);

  const bool hasDiffRs = hasTwist &&
      std::isfinite(wideSkewSec) && std::isfinite(uwSkewSec) &&
      (std::fabs(wideSkewSec) >= 1e-4 || std::fabs(uwSkewSec) >= 1e-4) &&
      std::fabs(wideSkewSec) <= 0.05 && std::fabs(uwSkewSec) <= 0.05 &&
      (omegaW[0] * omegaW[0] + omegaW[1] * omegaW[1] + omegaW[2] * omegaW[2] > 1e-8 ||
       velW[0] * velW[0] + velW[1] * velW[1] + velW[2] * velW[2] > 1e-8) &&
      wideCam.h > 1 && uwH > 1;

  const jsize yLen = env->GetArrayLength(uwYJ);
  const jsize uLen = env->GetArrayLength(uwUJ);
  const jsize vLen = env->GetArrayLength(uwVJ);
  if (yLen <= 0 || uLen <= 0 || vLen <= 0) {
    return writeBypass(UW_BYPASS_BAD_MODEL, rawCount, 0, 0, 0, 0.0);
  }

  const double uwScale = std::clamp(static_cast<double>(uwW) / 960.0, 1.0, 2.0);
  const double wideScale = std::clamp(
      static_cast<double>(std::max(wideCam.w, wideCam.h)) / 960.0, 0.6, 2.5);
  const double fovMargin = 4.0 * uwScale;
  const int searchHalf = clampInt(kotlinRoundToInt(18.0 * uwScale), 16, 40);
  const int profLen = 2 * searchHalf + 1;
  const int sh1 = std::max(5, kotlinRoundToInt(6.0 * uwScale));
  const int sh2 = std::max(8, kotlinRoundToInt(10.0 * uwScale));
  const double sh1D = static_cast<double>(sh1);
  const double sh2D = static_cast<double>(sh2);
  const int smR = (uwScale >= 1.5) ? 2 : 1;
  const double mergeSep = 2.5 * uwScale;
  const double earlyExitCap = 15.0 * uwScale;
  const int stepChk = std::max(2, kotlinRoundToInt(2.0 * uwScale));
  const double ptTolPx = 1.5 + 0.9 * (uwScale - 1.0);
  const int perpOrder[5] = {
      0,
      (uwScale >= 1.5) ? -2 : -1,
      (uwScale >= 1.5) ? 2 : 1,
      (uwScale >= 1.5) ? -4 : -2,
      (uwScale >= 1.5) ? 4 : 2,
  };
  const int tangentStep = clampInt(kotlinRoundToInt(3.0 * wideScale), 2, 6);
  const double minTanLen = 2.0 * wideScale;
  const double maxTanLen = 40.0 * wideScale;

  // Precompute per-ray projection & exact UW horizontal row band [minUwRow..maxUwRow]
  // so we copy only the active UW band (~0.6 MB) and never undistort/project twice.
  thread_local std::vector<double> rayDxW, rayDyW, rayZM, rayUMid, rayVMid;
  thread_local std::vector<uint8_t> rayState; // 0 = inFov invalid ray, 1 = outOfFov, 2 = inFov valid
  rayDxW.resize(static_cast<size_t>(rawCount));
  rayDyW.resize(static_cast<size_t>(rawCount));
  rayZM.resize(static_cast<size_t>(rawCount));
  rayUMid.resize(static_cast<size_t>(rawCount));
  rayVMid.resize(static_cast<size_t>(rawCount));
  rayState.assign(static_cast<size_t>(rawCount), 0u);

  const int rowPad = searchHalf + sh2 + 12;
  int minUwRow = static_cast<int>(uwH);
  int maxUwRow = -1;
  int inFovCount = 0;
  int outOfFovCount = 0;
  double tRowScratch[16];

  for (int i = 0; i < rawCount; ++i) {
    const double uW = static_cast<double>(data[rawOffset + i * 2]);
    const double vW = static_cast<double>(data[rawOffset + i * 2 + 1]);
    if (!std::isfinite(uW) || !std::isfinite(vW)) {
      inFovCount++;
      continue;
    }
    double dxW = 0.0, dyW = 0.0;
    undistortPixel(uW, vW, wideCam, dxW, dyW);
    const double denom = planeNx * dxW + planeNy * dyW + planeNz;
    if (!std::isfinite(denom) || std::fabs(denom) <= 0.025) {
      inFovCount++;
      continue;
    }
    const double zMm = planeDMm / denom;
    if (!std::isfinite(zMm) || zMm < 50.0 || zMm > 1600.0) {
      inFovCount++;
      continue;
    }
    const double zM = zMm * 0.001;
    double uMid = 0.0, vMid = 0.0;
    if (!projectWideRayPointToUw(dxW, dyW, zM, tUwWEff, uwCam, uMid, vMid)) {
      rayState[i] = 1u;
      outOfFovCount++;
      continue;
    }
    if (hasDiffRs) {
      const double vUw0 = std::clamp(vMid, 0.0, static_cast<double>(uwH - 1));
      const double dtRow = (vUw0 / static_cast<double>(uwH) - 0.5) * uwSkewSec -
                           (vW / static_cast<double>(wideCam.h) - 0.5) * wideSkewSec;
      if (std::fabs(dtRow) > 1e-5) {
        compensateSyncTransformSe3(tUwWEff, dtRow, omegaW, velW, true, tRowScratch);
        if (!projectWideRayPointToUw(dxW, dyW, zM, tRowScratch, uwCam, uMid, vMid)) {
          rayState[i] = 1u;
          outOfFovCount++;
          continue;
        }
      }
    }
    if (uMid < fovMargin || uMid >= static_cast<double>(uwW) - 1.0 - fovMargin ||
        vMid < fovMargin || vMid >= static_cast<double>(uwH) - 1.0 - fovMargin) {
      rayState[i] = 1u;
      outOfFovCount++;
      continue;
    }

    rayState[i] = 2u;
    rayDxW[i] = dxW;
    rayDyW[i] = dyW;
    rayZM[i] = zM;
    rayUMid[i] = uMid;
    rayVMid[i] = vMid;
    inFovCount++;

    const int rLo = std::max(0, static_cast<int>(std::floor(vMid)) - rowPad);
    const int rHi = std::min(static_cast<int>(uwH) - 1, static_cast<int>(std::ceil(vMid)) + rowPad);
    if (rLo < minUwRow) minUwRow = rLo;
    if (rHi > maxUwRow) maxUwRow = rHi;
  }

  if (inFovCount < MIN_GATE_PASS_POINTS) {
    return writeBypass(UW_BYPASS_FEW_INFOV, rawCount, 0, inFovCount, outOfFovCount, 0.0);
  }
  if (minUwRow > maxUwRow) {
    return writeBypass(UW_BYPASS_NO_UW_BIAS, rawCount, 0, inFovCount, outOfFovCount, 0.0);
  }

  // ---------------- Phase 1: Epipolar 1D Ridge Profile & Prominence Peak Scan ----------------
  const size_t peakSlots = static_cast<size_t>(rawCount) * MAX_GATE_PEAKS;
  thread_local std::vector<int> pkCount, pkSc;
  thread_local std::vector<double> pkS, pkU, pkV;
  thread_local std::vector<uint8_t> pkPar;

  pkCount.assign(static_cast<size_t>(rawCount), 0);
  pkS.resize(peakSlots);
  pkU.resize(peakSlots);
  pkV.resize(peakSlots);
  pkSc.resize(peakSlots);
  pkPar.assign(peakSlots, 0u);

  const jsize yOff = std::clamp<jsize>(static_cast<jsize>(minUwRow) * uwYStride, 0, yLen);
  const jsize yEnd = std::clamp<jsize>(static_cast<jsize>(maxUwRow) * uwYStride + uwW, yOff, yLen);
  const int uvRowLo = std::max(0, (minUwRow >> 1) - 1);
  const int uvRowHi = std::min(std::max(0, (static_cast<int>(uwH) >> 1) - 1), (maxUwRow >> 1) + 1);
  const int cw = std::max(1, static_cast<int>(uwW) >> 1);
  const jsize uvEndByte = static_cast<jsize>(uvRowHi) * uwUvStride +
                          static_cast<jsize>(cw - 1) * uwUvPixStride + 1;
  const jsize uOff = std::clamp<jsize>(static_cast<jsize>(uvRowLo) * uwUvStride, 0, uLen);
  const jsize uEnd = std::clamp<jsize>(uvEndByte, uOff, uLen);
  const jsize vOff = std::clamp<jsize>(static_cast<jsize>(uvRowLo) * uwUvStride, 0, vLen);
  const jsize vEnd = std::clamp<jsize>(uvEndByte, vOff, vLen);

  // Build compact GPU ray descriptors (FP64 epipolar tangent + rolling-shutter projection).
  thread_local std::vector<supervins::VkComputeHub::UwRayJob> gpuJobs;
  thread_local std::vector<supervins::VkComputeHub::UwRayResult> gpuRes;
  gpuJobs.resize(static_cast<size_t>(rawCount));
  for (int i = 0; i < rawCount; ++i) {
    if (rayState[i] != 2u) {
      gpuJobs[i] = {};
      continue;
    }
    const double dxW = rayDxW[i];
    const double dyW = rayDyW[i];
    const double zM = rayZM[i];
    const double uMid = rayUMid[i];
    const double vMid = rayVMid[i];

    const double *tUse = tUwWEff;
    if (hasDiffRs) {
      const double vW = static_cast<double>(data[rawOffset + i * 2 + 1]);
      double u0 = 0.0, v0 = 0.0;
      projectWideRayPointToUw(dxW, dyW, zM, tUwWEff, uwCam, u0, v0);
      const double vUw0 = std::clamp(v0, 0.0, static_cast<double>(uwH - 1));
      const double dtRow = (vUw0 / static_cast<double>(uwH) - 0.5) * uwSkewSec -
                           (vW / static_cast<double>(wideCam.h) - 0.5) * wideSkewSec;
      if (std::fabs(dtRow) > 1e-5) {
        compensateSyncTransformSe3(tUwWEff, dtRow, omegaW, velW, true, tRowScratch);
        tUse = tRowScratch;
      }
    }

    const double zNear = std::max(0.05, zM - 0.020);
    const double zFar = zM + 0.020;
    double nearU = 0.0, nearV = 0.0, farU = 0.0, farV = 0.0;
    double tx = 1.0, ty = 0.0;
    if (projectWideRayPointToUw(dxW, dyW, zNear, tUse, uwCam, nearU, nearV) &&
        projectWideRayPointToUw(dxW, dyW, zFar, tUse, uwCam, farU, farV)) {
      const double du = farU - nearU;
      const double dv = farV - nearV;
      const double segLen = std::sqrt(du * du + dv * dv);
      if (std::isfinite(segLen) && segLen > 1e-4) {
        tx = du / segLen;
        ty = dv / segLen;
      }
    }

    bool wideParallelToEpi = false;
    const int i0 = std::max(0, i - tangentStep);
    const int i1 = std::min(rawCount - 1, i + tangentStep);
    if (i1 > i0) {
      const double wx = static_cast<double>(data[rawOffset + i1 * 2] - data[rawOffset + i0 * 2]);
      const double wy = static_cast<double>(data[rawOffset + i1 * 2 + 1] - data[rawOffset + i0 * 2 + 1]);
      const double wl = std::sqrt(wx * wx + wy * wy);
      if (wl >= minTanLen && wl <= maxTanLen && std::fabs(wx * tx + wy * ty) >= 0.85 * wl) {
        wideParallelToEpi = true;
      }
    }

    supervins::VkComputeHub::UwRayJob job;
    job.uMid = static_cast<float>(uMid);
    job.vMid = static_cast<float>(vMid);
    job.tx = static_cast<float>(tx);
    job.ty = static_cast<float>(ty);
    job.flags = 1u | (wideParallelToEpi ? 2u : 0u);
    gpuJobs[i] = job;
  }

  bool usedGpuPhase1 = false;
  if (yEnd > yOff && uEnd > uOff && vEnd > vOff) {
    supervins::VkComputeHub::UwPlaneGateConfig gCfg;
    gCfg.uwW = static_cast<int>(uwW);
    gCfg.uwH = static_cast<int>(uwH);
    gCfg.yRowBase = minUwRow;
    gCfg.uwYStride = static_cast<int>(uwYStride);
    gCfg.uwYLen = static_cast<int>(yEnd - yOff);
    gCfg.uvRowBase = uvRowLo;
    gCfg.uwUvStride = static_cast<int>(uwUvStride);
    gCfg.uwUvPixStride = static_cast<int>(uwUvPixStride);
    gCfg.uwULen = static_cast<int>(uEnd - uOff);
    gCfg.uwVLen = static_cast<int>(vEnd - vOff);
    gCfg.mode = static_cast<int>(mode);
    gCfg.searchHalf = searchHalf;
    gCfg.sh1 = sh1;
    gCfg.sh2 = sh2;
    gCfg.smR = smR;
    gCfg.stepChk = stepChk;
    gCfg.perpStep1 = (uwScale >= 1.5) ? 2 : 1;
    gCfg.mergeSep = static_cast<float>(mergeSep);
    gCfg.earlyExitCap = static_cast<float>(earlyExitCap);
    gCfg.uwScale = static_cast<float>(uwScale);

    auto fillUw = [&](uint8_t* dstY, uint8_t* dstU, uint8_t* dstV) -> bool {
      env->GetByteArrayRegion(uwYJ, yOff, yEnd - yOff, reinterpret_cast<jbyte *>(dstY));
      env->GetByteArrayRegion(uwUJ, uOff, uEnd - uOff, reinterpret_cast<jbyte *>(dstU));
      env->GetByteArrayRegion(uwVJ, vOff, vEnd - vOff, reinterpret_cast<jbyte *>(dstV));
      return !env->ExceptionCheck();
    };
    usedGpuPhase1 = supervins::VkComputeHub::instance().runUwPlaneGatePhase1(
        gCfg, fillUw, gpuJobs, gpuRes);
    if (env->ExceptionCheck()) return JNI_FALSE;
    if (usedGpuPhase1 && static_cast<int>(gpuRes.size()) == rawCount) {
      for (int i = 0; i < rawCount; ++i) {
        const auto& r = gpuRes[i];
        const int cnt = clampInt(r.pkCount, 0, MAX_GATE_PEAKS);
        pkCount[i] = cnt;
        const int base = i * MAX_GATE_PEAKS;
        for (int k = 0; k < cnt; ++k) {
          pkS[base + k] = static_cast<double>(r.pkS[k]);
          pkU[base + k] = static_cast<double>(r.pkU[k]);
          pkV[base + k] = static_cast<double>(r.pkV[k]);
          pkSc[base + k] = r.pkSc[k];
          pkPar[base + k] = ((r.pkParMask >> k) & 1u) ? 1u : 0u;
        }
      }
    } else {
      usedGpuPhase1 = false;
    }
  }

  if (!usedGpuPhase1) {
    thread_local std::vector<uint8_t> uwYBuf, uwUBuf, uwVBuf;
    if (static_cast<jsize>(uwYBuf.size()) != yLen) uwYBuf.resize(static_cast<size_t>(yLen));
    if (static_cast<jsize>(uwUBuf.size()) != uLen) uwUBuf.resize(static_cast<size_t>(uLen));
    if (static_cast<jsize>(uwVBuf.size()) != vLen) uwVBuf.resize(static_cast<size_t>(vLen));
    if (yEnd > yOff) {
      env->GetByteArrayRegion(uwYJ, yOff, yEnd - yOff, reinterpret_cast<jbyte *>(uwYBuf.data() + yOff));
    }
    if (uEnd > uOff) {
      env->GetByteArrayRegion(uwUJ, uOff, uEnd - uOff, reinterpret_cast<jbyte *>(uwUBuf.data() + uOff));
    }
    if (vEnd > vOff) {
      env->GetByteArrayRegion(uwVJ, vOff, vEnd - vOff, reinterpret_cast<jbyte *>(uwVBuf.data() + vOff));
    }
    if (env->ExceptionCheck()) return JNI_FALSE;

    const UwFrameView uw{
        uwYBuf.data(), uwUBuf.data(), uwVBuf.data(),
        static_cast<int>(yLen), static_cast<int>(uLen), static_cast<int>(vLen),
        static_cast<int>(uwW), static_cast<int>(uwH),
        static_cast<int>(uwYStride), static_cast<int>(uwUvStride), static_cast<int>(uwUvPixStride),
    };

    int scs[MAX_GATE_PROF_LEN];
    int chs[MAX_GATE_PROF_LEN];
    int yvs[MAX_GATE_PROF_LEN];
    double en[MAX_GATE_PROF_LEN];
    double enSm[MAX_GATE_PROF_LEN];
    int bandPkK[MAX_GATE_PROF_LEN];
    double bandPkE[MAX_GATE_PROF_LEN];
    double candS[8], candU[8], candV[8];
    int candSc[8];
    bool candPar[8];

    for (int i = 0; i < rawCount; ++i) {
      if ((gpuJobs[i].flags & 1u) == 0u) continue;
      const double uMid = static_cast<double>(gpuJobs[i].uMid);
      const double vMid = static_cast<double>(gpuJobs[i].vMid);
      const double tx = static_cast<double>(gpuJobs[i].tx);
      const double ty = static_cast<double>(gpuJobs[i].ty);
      const double px = -ty;
      const double py = tx;
      const bool wideParallelToEpi = (gpuJobs[i].flags & 2u) != 0u;

      const double invSmWsum = 1.0 / static_cast<double>((smR + 1) * (smR + 1));
      int foundN = 0;
      for (int pIdx = 0; pIdx < 5; ++pIdx) {
        const int po = perpOrder[pIdx];
        const double bu = uMid + px * po;
        const double bv = vMid + py * po;
        int maxSc = 0;
        for (int k = 0; k < profLen; ++k) {
          const int s = k - searchHalf;
          const FastLaserSample smp = sampleUwPlaneLaserFast(
              uw, static_cast<int>(bu + tx * s + 0.5), static_cast<int>(bv + ty * s + 0.5), mode);
          scs[k] = smp.score;
          chs[k] = smp.chroma;
          yvs[k] = smp.yv;
          if (smp.score > maxSc) maxSc = smp.score;
        }
        if (maxSc < MIN_UW_GATE_SCORE) continue;

        for (int k = 0; k < profLen; ++k) {
          if (scs[k] < MIN_UW_GATE_SCORE) {
            en[k] = 0.0;
          } else {
            const int yL = std::min(yvs[std::max(0, k - sh1)], yvs[std::max(0, k - sh2)]);
            const int yR = std::min(yvs[std::min(profLen - 1, k + sh1)], yvs[std::min(profLen - 1, k + sh2)]);
            const int yExc = std::max(0, yvs[k] - std::max(yL, yR));
            en[k] = static_cast<double>(scs[k]) + 4.0 * static_cast<double>(yExc);
          }
        }
        for (int k = 0; k < profLen; ++k) {
          if (scs[k] < MIN_UW_GATE_SCORE) {
            enSm[k] = 0.0;
            continue;
          }
          double sum = 0.0;
          for (int d = -smR; d <= smR; ++d) {
            const int j = clampInt(k + d, 0, profLen - 1);
            const double w = static_cast<double>(smR + 1 - std::abs(d));
            sum += w * en[j];
          }
          enSm[k] = sum * invSmWsum;
        }

        int b0 = 0;
        while (b0 < profLen) {
          if (scs[b0] < MIN_UW_GATE_SCORE) {
            b0++;
            continue;
          }
          int b1 = b0;
          while (b1 + 1 < profLen &&
                 (scs[b1 + 1] >= MIN_UW_GATE_SCORE ||
                  (b1 + 2 < profLen && scs[b1 + 2] >= MIN_UW_GATE_SCORE))) {
            b1++;
          }
          int bpN = 0;
          for (int k = b0; k <= b1; ++k) {
            const double ek = enSm[k];
            if (ek <= 0.0) continue;
            const double el = (k > b0) ? enSm[k - 1] : 0.0;
            const double er = (k < b1) ? enSm[k + 1] : 0.0;
            if (ek >= el && ek >= er && (ek > el || ek > er || k == b0)) {
              if (bpN > 0) {
                const int prevK = bandPkK[bpN - 1];
                const double prevE = bandPkE[bpN - 1];
                double minVal = std::numeric_limits<double>::infinity();
                for (int j = prevK; j <= k; ++j) {
                  if (enSm[j] < minVal) minVal = enSm[j];
                }
                if (minVal > 0.65 * std::min(prevE, ek)) {
                  if (ek > prevE) {
                    bandPkK[bpN - 1] = k;
                    bandPkE[bpN - 1] = ek;
                  }
                  continue;
                }
              }
              bandPkK[bpN] = k;
              bandPkE[bpN] = ek;
              bpN++;
            }
          }
          if (bpN == 0) {
            int bestK = b0;
            for (int k = b0; k <= b1; ++k) {
              if (enSm[k] > enSm[bestK]) bestK = k;
            }
            bandPkK[0] = bestK;
            bandPkE[0] = enSm[bestK];
            bpN = 1;
          }

          for (int pi = 0; pi < bpN; ++pi) {
            const int pkK = bandPkK[pi];
            const double pkE = bandPkE[pi];
            int leftBound = b0;
            if (pi > 0) {
              int vk = bandPkK[pi - 1];
              for (int j = vk; j <= pkK; ++j) {
                if (enSm[j] < enSm[vk]) vk = j;
              }
              leftBound = vk;
            }
            int rightBound = b1;
            if (pi + 1 < bpN) {
              int vk = pkK;
              for (int j = pkK; j <= bandPkK[pi + 1]; ++j) {
                if (enSm[j] < enSm[vk]) vk = j;
              }
              rightBound = vk;
            }

            const int shL = std::min(scs[std::max(0, pkK - sh1)], scs[std::max(0, pkK - sh2)]);
            const int shR = std::min(scs[std::min(profLen - 1, pkK + sh1)], scs[std::min(profLen - 1, pkK + sh2)]);
            const int shMax = std::max(shL, shR);
            const int chL = std::min(chs[std::max(0, pkK - sh1)], chs[std::max(0, pkK - sh2)]);
            const int chR = std::min(chs[std::min(profLen - 1, pkK + sh1)], chs[std::min(profLen - 1, pkK + sh2)]);
            const int chMax = std::max(chL, chR);
            const int yL = std::min(yvs[std::max(0, pkK - sh1)], yvs[std::max(0, pkK - sh2)]);
            const int yR = std::min(yvs[std::min(profLen - 1, pkK + sh1)], yvs[std::min(profLen - 1, pkK + sh2)]);
            const int ySh = std::max(yL, yR);

            int peakSc = 0, peakCh = 0, peakY = 0;
            for (int j = leftBound; j <= rightBound; ++j) {
              if (scs[j] > peakSc) peakSc = scs[j];
              if (chs[j] > peakCh) peakCh = chs[j];
              if (yvs[j] > peakY) peakY = yvs[j];
            }

            bool contrastOk =
                (peakCh >= MIN_UW_GATE_SCORE && peakCh - chMax >= MIN_UW_GATE_CONTRAST &&
                 chMax <= static_cast<int>(static_cast<float>(peakCh) * 0.80f)) ||
                (peakSc - shMax >= MIN_UW_GATE_CONTRAST &&
                 shMax <= static_cast<int>(static_cast<float>(peakSc) * 0.80f)) ||
                (peakY >= 185 && peakY - ySh >= 24);
            if (contrastOk && peakCh < 18) {
              if (peakY - ySh < 28) {
                contrastOk = false;
              } else {
                bool hasHalo = false;
                const int hLo = std::max(0, leftBound - sh1);
                const int hHi = std::min(profLen - 1, rightBound + sh1);
                for (int j = hLo; j <= hHi; ++j) {
                  if (chs[j] >= 18) {
                    hasHalo = true;
                    break;
                  }
                }
                if (!hasHalo) contrastOk = false;
              }
            }

            if (contrastOk) {
              const double ped = 0.40 * pkE;
              double wsum = 0.0, msum = 0.0;
              for (int j = leftBound; j <= rightBound; ++j) {
                const double wv = enSm[j] - ped;
                if (wv > 0.0) {
                  wsum += wv;
                  msum += wv * static_cast<double>(j - searchHalf);
                }
              }
              const double sSub = (wsum > 0.0) ? (msum / wsum) : static_cast<double>(pkK - searchHalf);
              const int cSc = peakSc - std::abs(po) * 2;
              bool merged = false;
              for (int fi = 0; fi < foundN; ++fi) {
                if (std::fabs(candS[fi] - sSub) < mergeSep) {
                  if (cSc > candSc[fi]) {
                    candS[fi] = sSub;
                    candSc[fi] = cSc;
                    candU[fi] = bu + tx * sSub;
                    candV[fi] = bv + ty * sSub;
                    candPar[fi] = false;
                  }
                  merged = true;
                  break;
                }
              }
              if (!merged && foundN < 8) {
                candS[foundN] = sSub;
                candSc[foundN] = cSc;
                candU[foundN] = bu + tx * sSub;
                candV[foundN] = bv + ty * sSub;
                candPar[foundN] = false;
                foundN++;
              }
            }
          }
          b0 = b1 + 1;
        }

        bool hasNearPeak = false;
        for (int fi = 0; fi < foundN; ++fi) {
          if (std::fabs(candS[fi]) < 2.2 * uwScale) {
            hasNearPeak = true;
            break;
          }
        }
        if (wideParallelToEpi && !hasNearPeak) {
          const int k0 = searchHalf;
          if (scs[k0] >= MIN_UW_GATE_SCORE && scs[k0 - stepChk] >= 12 && scs[k0 + stepChk] >= 12) {
            const int v0 = scs[k0];
            const int ch0 = chs[k0];
            const FastLaserSample sL1 = sampleUwPlaneLaserFast(
                uw, static_cast<int>(bu - px * sh1D + 0.5), static_cast<int>(bv - py * sh1D + 0.5), mode);
            const FastLaserSample sL2 = sampleUwPlaneLaserFast(
                uw, static_cast<int>(bu - px * sh2D + 0.5), static_cast<int>(bv - py * sh2D + 0.5), mode);
            const FastLaserSample sR1 = sampleUwPlaneLaserFast(
                uw, static_cast<int>(bu + px * sh1D + 0.5), static_cast<int>(bv + py * sh1D + 0.5), mode);
            const FastLaserSample sR2 = sampleUwPlaneLaserFast(
                uw, static_cast<int>(bu + px * sh2D + 0.5), static_cast<int>(bv + py * sh2D + 0.5), mode);
            const int psh = std::max(std::min(sL1.score, sL2.score), std::min(sR1.score, sR2.score));
            const int pch = std::max(std::min(sL1.chroma, sL2.chroma), std::min(sR1.chroma, sR2.chroma));
            if ((ch0 >= MIN_UW_GATE_SCORE && ch0 - pch >= MIN_UW_GATE_CONTRAST &&
                 pch <= static_cast<int>(static_cast<float>(ch0) * 0.80f)) ||
                (v0 - psh >= MIN_UW_GATE_CONTRAST &&
                 psh <= static_cast<int>(static_cast<float>(v0) * 0.80f))) {
              if (foundN < 8) {
                candS[foundN] = 0.0;
                candSc[foundN] = v0 - std::abs(po) * 2;
                candU[foundN] = bu;
                candV[foundN] = bv;
                candPar[foundN] = true;
                foundN++;
              }
            }
          }
        }

        bool hasClose = false;
        for (int fi = 0; fi < foundN; ++fi) {
          if (std::fabs(candS[fi]) <= earlyExitCap) {
            hasClose = true;
            break;
          }
        }
        if (hasClose) break;
      }

      for (int a = 1; a < foundN; ++a) {
        const double ts = candS[a], tu = candU[a], tv = candV[a];
        const int tsc = candSc[a];
        const bool tp = candPar[a];
        int b = a - 1;
        while (b >= 0 && std::fabs(candS[b]) > std::fabs(ts)) {
          candS[b + 1] = candS[b];
          candU[b + 1] = candU[b];
          candV[b + 1] = candV[b];
          candSc[b + 1] = candSc[b];
          candPar[b + 1] = candPar[b];
          b--;
        }
        candS[b + 1] = ts;
        candU[b + 1] = tu;
        candV[b + 1] = tv;
        candSc[b + 1] = tsc;
        candPar[b + 1] = tp;
      }

      const int storeN = std::min(foundN, MAX_GATE_PEAKS);
      pkCount[i] = storeN;
      const int base = i * MAX_GATE_PEAKS;
      for (int k = 0; k < storeN; ++k) {
        pkS[base + k] = candS[k];
        pkU[base + k] = candU[k];
        pkV[base + k] = candV[k];
        pkSc[base + k] = candSc[k];
        pkPar[base + k] = candPar[k] ? 1u : 0u;
      }
    }
  }

  // ---------------- Phase 2: Bias Estimation, Continuity DP & Multi-Return Gating ----------------
  const double biasCap = 5.5 * uwScale;
  const double tightCap = 1.8 * uwScale;
  thread_local std::vector<double> nearBuf, nearInvZBuf;
  nearBuf.resize(static_cast<size_t>(rawCount));
  nearInvZBuf.resize(static_cast<size_t>(rawCount));
  int nearN = 0;
  for (int i = 0; i < rawCount; ++i) {
    if (rayState[i] == 2u && pkCount[i] > 0 && !pkPar[i * MAX_GATE_PEAKS]) {
      const double s0 = pkS[i * MAX_GATE_PEAKS];
      if (std::fabs(s0) <= biasCap) {
        nearBuf[nearN] = s0;
        nearInvZBuf[nearN] = 1.0 / std::max(0.05, rayZM[i]);
        nearN++;
      }
    }
  }
  if (nearN < 8) {
    nearN = 0;
    for (int i = 0; i < rawCount; ++i) {
      if (rayState[i] == 2u && pkCount[i] > 0) {
        const double s0 = pkS[i * MAX_GATE_PEAKS];
        if (std::fabs(s0) <= biasCap) {
          nearBuf[nearN] = s0;
          nearInvZBuf[nearN] = 1.0 / std::max(0.05, rayZM[i]);
          nearN++;
        }
      }
    }
  }

  auto expectedBiasAtRay = [&](double baseBias, double invZRef, int idx) -> double {
    if (!std::isfinite(baseBias)) return baseBias;
    if (invZRef <= 0.1 || rayState[idx] != 2u) {
      return baseBias;
    }
    const double invZ = 1.0 / std::max(0.05, rayZM[idx]);
    const double scale = std::clamp(invZ / invZRef, 0.55, 1.85);
    return baseBias * scale;
  };

  double sBias = std::numeric_limits<double>::quiet_NaN();
  double invZRef = 0.0;
  int tier1Conf = 0;
  if (nearN >= 8) {
    thread_local std::vector<double> sortScratch, invZTight;
    sortScratch.assign(nearBuf.begin(), nearBuf.begin() + nearN);
    std::sort(sortScratch.begin(), sortScratch.end());
    const double m0 = sortScratch[nearN / 2];
    int tightN = 0;
    invZTight.resize(static_cast<size_t>(nearN));
    for (int k = 0; k < nearN; ++k) {
      if (std::fabs(nearBuf[k] - m0) <= tightCap) {
        sortScratch[tightN] = nearBuf[k];
        invZTight[tightN] = nearInvZBuf[k];
        tightN++;
      }
    }
    if (tightN >= 6) {
      std::sort(sortScratch.begin(), sortScratch.begin() + tightN);
      std::sort(invZTight.begin(), invZTight.begin() + tightN);
      sBias = sortScratch[tightN / 2];
      invZRef = invZTight[tightN / 2];
    } else {
      sBias = m0;
      std::sort(nearInvZBuf.begin(), nearInvZBuf.begin() + nearN);
      invZRef = nearInvZBuf[nearN / 2];
    }
    for (int i = 0; i < rawCount; ++i) {
      if (rayState[i] == 1u) continue;
      const int cnt = pkCount[i];
      if (cnt <= 0) continue;
      const double sExp = expectedBiasAtRay(sBias, invZRef, i);
      const int base = i * MAX_GATE_PEAKS;
      int bestK = 0;
      double bestD = std::fabs(pkS[base] - sExp);
      for (int k = 1; k < cnt; ++k) {
        const double d = std::fabs(pkS[base + k] - sExp);
        if (d < bestD) {
          bestD = d;
          bestK = k;
        }
      }
      if (pkPar[base + bestK] || bestD <= ptTolPx) tier1Conf++;
    }
  }

  if (!std::isfinite(sBias) || tier1Conf * 4 < inFovCount) {
    const double mountShiftCap = 15.0 * uwScale;
    const int minClusterPts = std::max(24, (inFovCount * 45 + 99) / 100);
    if (inFovCount >= minClusterPts) {
      thread_local std::vector<std::pair<double, int>> allPeaks;
      thread_local std::vector<int> ptFreq;
      thread_local std::vector<double> clusterInvZ;
      allPeaks.clear();
      for (int i = 0; i < rawCount; ++i) {
        if (rayState[i] == 1u) continue;
        const int cnt = pkCount[i];
        const int base = i * MAX_GATE_PEAKS;
        for (int k = 0; k < cnt; ++k) {
          if (!pkPar[base + k]) {
            const double sv = pkS[base + k];
            if (std::fabs(sv) <= mountShiftCap) {
              allPeaks.emplace_back(sv, i);
            }
          }
        }
      }
      const int allN = static_cast<int>(allPeaks.size());
      if (allN >= minClusterPts) {
        std::stable_sort(allPeaks.begin(), allPeaks.end(),
                         [](const std::pair<double, int> &a, const std::pair<double, int> &b) {
                           return a.first < b.first;
                         });
        ptFreq.assign(static_cast<size_t>(rawCount), 0);
        const double winWidth = 2.0 * tightCap;
        int uniquePts = 0;
        int l = 0;
        int bestUnique = 0;
        int bestL = 0;
        int bestR = -1;
        for (int r = 0; r < allN; ++r) {
          const int pr = allPeaks[r].second;
          if (ptFreq[pr]++ == 0) uniquePts++;
          while (l < r && allPeaks[r].first - allPeaks[l].first > winWidth) {
            const int pl = allPeaks[l++].second;
            if (--ptFreq[pl] == 0) uniquePts--;
          }
          if (uniquePts > bestUnique) {
            bestUnique = uniquePts;
            bestL = l;
            bestR = r;
          }
        }
        if (bestUnique >= minClusterPts && bestR >= bestL) {
          sBias = allPeaks[(bestL + bestR) >> 1].first;
          clusterInvZ.clear();
          for (int k = bestL; k <= bestR; ++k) {
            const int idx = allPeaks[k].second;
            if (rayState[idx] == 2u) {
              clusterInvZ.push_back(1.0 / std::max(0.05, rayZM[idx]));
            }
          }
          if (!clusterInvZ.empty()) {
            std::sort(clusterInvZ.begin(), clusterInvZ.end());
            invZRef = clusterInvZ[clusterInvZ.size() / 2];
          }
        }
      }
    }
  }
  if (!std::isfinite(sBias)) {
    return writeBypass(UW_BYPASS_NO_UW_BIAS, rawCount, 0, inFovCount, outOfFovCount, 0.0);
  }

  // Select closest peak to 1/Z-scaled expected bias sExp(i) for every point.
  thread_local std::vector<uint8_t> status, isParLedge, uwKeep;
  thread_local std::vector<double> chosenS, chosenU, chosenV, uwErrNorm;
  thread_local std::vector<int> chosenSc;

  status.assign(static_cast<size_t>(rawCount), GATE_UNCONFIRMED);
  isParLedge.assign(static_cast<size_t>(rawCount), 0u);
  chosenS.assign(static_cast<size_t>(rawCount), std::numeric_limits<double>::quiet_NaN());
  chosenU.assign(static_cast<size_t>(rawCount), 0.0);
  chosenV.assign(static_cast<size_t>(rawCount), 0.0);
  chosenSc.assign(static_cast<size_t>(rawCount), 0);
  uwErrNorm.assign(static_cast<size_t>(rawCount), std::numeric_limits<double>::quiet_NaN());
  int confirmedCount = 0;

  for (int i = 0; i < rawCount; ++i) {
    if (rayState[i] == 1u) {
      status[i] = GATE_OUT_OF_FOV;
      continue;
    }
    const int cnt = pkCount[i];
    if (cnt == 0) {
      uwErrNorm[i] = 8.0;
      continue;
    }
    const double sExp = expectedBiasAtRay(sBias, invZRef, i);
    const int base = i * MAX_GATE_PEAKS;
    int bestK = 0;
    double bestD = std::fabs(pkS[base] - sExp);
    for (int k = 1; k < cnt; ++k) {
      const double d = std::fabs(pkS[base + k] - sExp);
      if (d < bestD) {
        bestD = d;
        bestK = k;
      }
    }
    const int bIdx = base + bestK;
    chosenU[i] = pkU[bIdx];
    chosenV[i] = pkV[bIdx];
    chosenSc[i] = pkSc[bIdx];
    if (pkPar[bIdx]) {
      isParLedge[i] = 1u;
      chosenS[i] = 0.0;
      uwErrNorm[i] = 0.0;
      status[i] = GATE_CONFIRMED;
      confirmedCount++;
    } else {
      const double resid = pkS[bIdx] - sExp;
      chosenS[i] = resid;
      uwErrNorm[i] = std::fabs(resid) / uwScale;
      if (std::fabs(resid) <= ptTolPx) {
        status[i] = GATE_CONFIRMED;
        confirmedCount++;
      }
    }
  }

  // Frame-level safety fuse (< 20% confirmed on covered UW).
  if (confirmedCount < MIN_GATE_PASS_POINTS || (inFovCount >= 40 && confirmedCount * 5 < inFovCount)) {
    return writeBypass(UW_BYPASS_LOW_OK, rawCount, confirmedCount, inFovCount, outOfFovCount, sBias);
  }

  // Bridge-gate parallel-to-epipolar runs.
  const double parGap2 = (16.0 * wideScale) * (16.0 * wideScale);
  const double anchorR2 = (14.0 * wideScale) * (14.0 * wideScale);
  {
    int pi = 0;
    while (pi < rawCount) {
      if (!isParLedge[pi]) {
        pi++;
        continue;
      }
      const int r0 = pi;
      while (pi < rawCount && isParLedge[pi]) {
        if (pi > r0) {
          const double dx = static_cast<double>(data[rawOffset + pi * 2] - data[rawOffset + (pi - 1) * 2]);
          const double dy = static_cast<double>(data[rawOffset + pi * 2 + 1] - data[rawOffset + (pi - 1) * 2 + 1]);
          if (dx * dx + dy * dy > parGap2) break;
        }
        pi++;
      }
      const int r1 = pi;
      if (r1 - r0 >= 4) {
        const double sx = static_cast<double>(data[rawOffset + r0 * 2]);
        const double sy = static_cast<double>(data[rawOffset + r0 * 2 + 1]);
        const double ex = static_cast<double>(data[rawOffset + (r1 - 1) * 2]);
        const double ey = static_cast<double>(data[rawOffset + (r1 - 1) * 2 + 1]);
        bool connStart = false;
        bool connEnd = false;
        for (int k = 0; k < rawCount; ++k) {
          if (isParLedge[k] || status[k] != GATE_CONFIRMED) continue;
          const double kx = static_cast<double>(data[rawOffset + k * 2]);
          const double ky = static_cast<double>(data[rawOffset + k * 2 + 1]);
          if (!connStart) {
            const double d2 = (kx - sx) * (kx - sx) + (ky - sy) * (ky - sy);
            if (d2 <= anchorR2) connStart = true;
          }
          if (!connEnd) {
            const double d2 = (kx - ex) * (kx - ex) + (ky - ey) * (ky - ey);
            if (d2 <= anchorR2) connEnd = true;
          }
          if (connStart && connEnd) break;
        }
        if (!(connStart && connEnd)) {
          for (int k = r0; k < r1; ++k) {
            if (status[k] == GATE_CONFIRMED) confirmedCount--;
            status[k] = GATE_UNCONFIRMED;
            uwErrNorm[k] = 4.0;
          }
        }
      }
    }
  }

  // Split into contiguous Wide segments (maxGap = 16.0 * wideScale).
  thread_local std::vector<int> segs, ptSeg, ordList;
  splitSegments(data.data(), rawOffset, rawCount, static_cast<float>(16.0 * wideScale), segs);
  const int nSeg = static_cast<int>(segs.size() / 2);
  ptSeg.assign(static_cast<size_t>(rawCount), 0);
  for (int si = 0; si < nSeg; ++si) {
    for (int k = segs[si * 2]; k < segs[si * 2 + 1]; ++k) ptSeg[k] = si;
  }

  // Coherent closer-foreground object protection under combined unlocked-Z baseline + yaw plane residuals:
  // a real closer 3D object segment (invZ_seg >= 1.08 * invZ_ref) can carry an extra flat yaw offset
  // beyond pure 1/Z baseline scaling while remaining tightly coherent across UW.
  if (nSeg > 1 && invZRef > 0.1) {
    const double maxYawExtraPx = std::min(3.5 * uwScale, 0.75 * std::fabs(sBias) + 1.5 * uwScale);
    thread_local std::vector<double> segResids, segInvZs;
    for (int si = 0; si < nSeg; ++si) {
      const int rStart = segs[si * 2];
      const int rEnd = segs[si * 2 + 1];
      if (rEnd - rStart < 10) continue;
      int segInFov = 0;
      segResids.clear();
      segInvZs.clear();
      for (int k = rStart; k < rEnd; ++k) {
        if (rayState[k] == 1u) continue;
        segInFov++;
        if (rayState[k] == 2u) {
          segInvZs.push_back(1.0 / std::max(0.05, rayZM[k]));
        }
        if (!isParLedge[k] && pkCount[k] > 0 && std::isfinite(chosenS[k])) {
          segResids.push_back(chosenS[k]);
        }
      }
      const int validN = static_cast<int>(segResids.size());
      if (segInFov < 10 || validN * 4 < segInFov * 3 || segInvZs.empty()) continue;
      std::sort(segInvZs.begin(), segInvZs.end());
      const double invZSeg = segInvZs[segInvZs.size() / 2];
      if (invZSeg < invZRef * 1.08) continue;
      std::sort(segResids.begin(), segResids.end());
      const double medResid = segResids[validN / 2];
      if ((std::fabs(sBias) > 0.6 * uwScale && medResid * sBias < 0.0) ||
          std::fabs(medResid) > maxYawExtraPx) {
        continue;
      }
      int coherentN = 0;
      for (double rv : segResids) {
        if (std::fabs(rv - medResid) <= ptTolPx) coherentN++;
      }
      if (coherentN * 5 < validN * 4) continue;
      for (int k = rStart; k < rEnd; ++k) {
        if (rayState[k] == 1u || isParLedge[k] || pkCount[k] <= 0 || !std::isfinite(chosenS[k])) continue;
        const double adj = chosenS[k] - medResid;
        chosenS[k] = adj;
        uwErrNorm[k] = std::fabs(adj) / uwScale;
        if (std::fabs(adj) <= ptTolPx && status[k] != GATE_CONFIRMED) {
          status[k] = GATE_CONFIRMED;
          confirmedCount++;
        }
      }
    }
  }

  // Cross-segment-only 1-to-1 UW cell uniqueness (flat open-addressed C++ hash table, 0 boxing).
  if (nSeg > 1) {
    ordList.clear();
    for (int i = 0; i < rawCount; ++i) {
      if (status[i] == GATE_CONFIRMED) ordList.push_back(i);
    }
    std::stable_sort(ordList.begin(), ordList.end(), [&](int a, int b) {
      const double aa = std::fabs(chosenS[a]);
      const double ab = std::fabs(chosenS[b]);
      if (aa < ab) return true;
      if (aa > ab) return false;
      return chosenSc[a] > chosenSc[b];
    });

    thread_local FlatCellOwnerMap cellOwner;
    cellOwner.resetForCount(static_cast<int>(ordList.size()));
    const double minWideSep2 = (8.0 * wideScale) * (8.0 * wideScale);
    const double stealMargin = 0.30 * uwScale;
    for (int i : ordList) {
      const int cu = kotlinRoundToInt(chosenU[i] / uwScale);
      const int cv = kotlinRoundToInt(chosenV[i] / uwScale);
      bool stolen = false;
      for (int dv = -1; dv <= 1 && !stolen; ++dv) {
        for (int du = -1; du <= 1; ++du) {
          const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(cu + du)) << 32) |
                               static_cast<uint64_t>(static_cast<uint32_t>(cv + dv));
          const int owner = cellOwner.find(key);
          if (owner < 0) continue;
          if (ptSeg[i] != ptSeg[owner]) {
            const double dx = static_cast<double>(data[rawOffset + i * 2] - data[rawOffset + owner * 2]);
            const double dy = static_cast<double>(data[rawOffset + i * 2 + 1] - data[rawOffset + owner * 2 + 1]);
            if (dx * dx + dy * dy >= minWideSep2 &&
                std::fabs(chosenS[i]) > std::fabs(chosenS[owner]) + stealMargin) {
              stolen = true;
              break;
            }
          }
        }
      }
      if (stolen) {
        status[i] = GATE_UNCONFIRMED;
        confirmedCount--;
      } else {
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(cu)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(cv));
        cellOwner.put(key, i);
      }
    }
  }

  // Segment-aware continuity & baseline-occlusion protection.
  const int maxBridgePts = clampInt(kotlinRoundToInt(12.0 * wideScale), 8, 24);
  const int maxEndBlurPts = clampInt(kotlinRoundToInt(4.0 * wideScale), 3, 6);
  uwKeep.assign(static_cast<size_t>(rawCount), 0u);

  for (int si = 0; si < nSeg; ++si) {
    const int rStart = segs[si * 2];
    const int rEnd = segs[si * 2 + 1];
    int runInFov = 0;
    int runConf = 0;
    for (int k = rStart; k < rEnd; ++k) {
      if (status[k] != GATE_OUT_OF_FOV) {
        runInFov++;
        if (status[k] == GATE_CONFIRMED) runConf++;
      }
    }
    if (runInFov < 6 || runConf * 4 >= runInFov) {
      for (int k = rStart; k < rEnd; ++k) {
        if (status[k] != GATE_UNCONFIRMED) uwKeep[k] = 1u;
      }
      int k = rStart;
      while (k < rEnd) {
        if (status[k] != GATE_UNCONFIRMED) {
          k++;
          continue;
        }
        const int gStart = k;
        while (k < rEnd && status[k] == GATE_UNCONFIRMED) k++;
        const int gLen = k - gStart;
        const bool hasLeftOk = (gStart > rStart);
        const bool hasRightOk = (k < rEnd);
        if (hasLeftOk && hasRightOk) {
          if (gLen <= maxBridgePts) {
            for (int j = gStart; j < k; ++j) uwKeep[j] = 1u;
          }
        } else if (hasLeftOk || hasRightOk) {
          if (gLen <= maxEndBlurPts) {
            for (int j = gStart; j < k; ++j) uwKeep[j] = 1u;
          }
        }
      }
    }
  }

  // Hysteresis walk-back from strong UW-rejected off-plane tails + detached steep off-plane ramp drop.
  thread_local std::vector<double> rampBuf, rampAbs;
  rampBuf.resize(static_cast<size_t>(rawCount));
  rampAbs.resize(static_cast<size_t>(rawCount));
  for (int si = 0; si < nSeg; ++si) {
    const int a = segs[si * 2];
    const int b = segs[si * 2 + 1];
    int k = a;
    while (k < b) {
      if (uwKeep[k]) {
        k++;
        continue;
      }
      const int j0 = k;
      while (k < b && !uwKeep[k]) k++;
      const int j1 = k;
      if (j1 - j0 >= 10) {
        int posC = 0, negC = 0;
        for (int j = j0; j < j1; ++j) {
          const double sv = chosenS[j];
          if (std::isfinite(sv)) {
            if (sv > 0.0) posC++;
            else if (sv < 0.0) negC++;
          }
        }
        double sgn = 0.0;
        if (posC * 3 >= (posC + negC) * 2 && posC >= 6) sgn = 1.0;
        else if (negC * 3 >= (posC + negC) * 2 && negC >= 6) sgn = -1.0;
        if (sgn != 0.0) {
          const double weakTol = ptTolPx * 0.35;
          int p = j0;
          while (p > a) {
            p--;
            if (!uwKeep[p]) break;
            const double sv = chosenS[p];
            if (std::isfinite(sv) && sv * sgn >= weakTol) uwKeep[p] = 0u;
            else break;
          }
          int q = j1;
          while (q < b) {
            if (!uwKeep[q]) break;
            const double sv = chosenS[q];
            if (std::isfinite(sv) && sv * sgn >= weakTol) {
              uwKeep[q] = 0u;
              q++;
            } else {
              break;
            }
          }
        }
      }
    }

    const int segLen = b - a;
    if (segLen >= 12) {
      int unconfCnt = 0;
      for (int j = a; j < b; ++j) {
        if (status[j] == GATE_UNCONFIRMED) unconfCnt++;
      }
      if (unconfCnt * 100 >= segLen * 38) {
        int vn = 0;
        for (int j = a; j < b; ++j) {
          const double sv = chosenS[j];
          if (rayState[j] != 1u && std::isfinite(sv)) {
            rampBuf[vn] = sv;
            rampAbs[vn] = std::fabs(sv);
            vn++;
          }
        }
        if (vn >= 10) {
          std::sort(rampBuf.begin(), rampBuf.begin() + vn);
          const double med = rampBuf[vn / 2];
          int sameSign = 0;
          for (int j = 0; j < vn; ++j) {
            if (rampBuf[j] * med > 0.0) sameSign++;
          }
          std::sort(rampAbs.begin(), rampAbs.begin() + vn);
          if (rampAbs[(vn * 4) / 5] >= ptTolPx * 1.4 && sameSign * 100 >= vn * 75) {
            for (int j = a; j < b; ++j) uwKeep[j] = 0u;
          }
        }
      }
    }
  }

  int uwKeptCount = 0;
  for (int i = 0; i < rawCount; ++i) {
    if (uwKeep[i]) uwKeptCount++;
  }
  if (uwKeptCount < MIN_GATE_PASS_POINTS) {
    return writeBypass(UW_BYPASS_FEW_KEPT, rawCount, confirmedCount, inFovCount, outOfFovCount, sBias);
  }

  // Feed passive Auto-Ly DiodeOffsetEstimator using ONLY UW-confirmed points.
  const bool hasEstimator = (estBins42J != nullptr && estState6J != nullptr &&
                             env->GetArrayLength(estBins42J) >= 42 &&
                             env->GetArrayLength(estState6J) >= 6);
  DiodeEstimatorState est;
  int64_t estBinsRaw[42];
  double estStateRaw[6];
  if (hasEstimator) {
    static_assert(sizeof(jlong) == sizeof(int64_t), "jlong must match int64_t");
    env->GetLongArrayRegion(estBins42J, 0, 42, reinterpret_cast<jlong *>(estBinsRaw));
    env->GetDoubleArrayRegion(estState6J, 0, 6, estStateRaw);
    if (env->ExceptionCheck()) return JNI_FALSE;
    est.load(estBinsRaw, estStateRaw);
    diodeEstimatorFeedFrame(
        est, data.data(), rawOffset, rawCount, wideCam,
        planeNx, planeNy, planeNz, planeDMm, uwKeep.data());
  }

  // Optional fused DiodeRayV3 pass (catches degenerate perpendicular mirrors with zero UW disparity).
  const double effDiodeOffset = std::isfinite(diodeOffsetMm)
      ? static_cast<double>(diodeOffsetMm)
      : (hasEstimator ? est.lockedOffsetMm : std::numeric_limits<double>::quiet_NaN());

  thread_local std::vector<uint8_t> drKeep, mergedKeep;
  const uint8_t *finalKeepPtr = uwKeep.data();
  int finalKeptCount = uwKeptCount;
  int diodeDropped = 0;
  bool diodeMismatch = false;

  if (std::isfinite(effDiodeOffset)) {
    const WideYuvDirectView wideYuv = stageWideDirectViewBandCached(
        extractWideDirectView(
            env, wideYBufJ, wideUBufJ, wideVBufJ,
            wideYLimit, wideUvLimit, wideCam.w, wideCam.h,
            wideYStride, wideUvStride, wideUvPixStride),
        data.data(), rawOffset, rawCount);
    const DiodeRayMaskResult dr = computeDiodeRayKeepMask(
        data.data(), rawOffset, rawCount, wideCam,
        planeNx, planeNy, planeNz, planeDMm,
        effDiodeOffset, mode, wideYuv,
        uwErrNorm.data(), uwKeep.data(), drKeep);
    if (dr.uwMismatch) {
      diodeMismatch = true;
      if (hasEstimator) est.reportUwMismatch();
    } else if (dr.applied) {
      if (hasEstimator) est.reportUwConsistent();
      mergedKeep.resize(static_cast<size_t>(rawCount));
      int mergedKept = 0;
      for (int i = 0; i < rawCount; ++i) {
        const uint8_t ok = (uwKeep[i] && drKeep[i]) ? 1u : 0u;
        mergedKeep[i] = ok;
        if (ok) mergedKept++;
      }
      if (mergedKept >= MIN_GATE_PASS_POINTS) {
        diodeDropped = uwKeptCount - mergedKept;
        finalKeepPtr = mergedKeep.data();
        finalKeptCount = mergedKept;
      }
    }
  }

  if (hasEstimator) {
    est.store(estBinsRaw, estStateRaw);
    env->SetLongArrayRegion(estBins42J, 0, 42, reinterpret_cast<const jlong *>(estBinsRaw));
    env->SetDoubleArrayRegion(estState6J, 0, 6, estStateRaw);
    if (env->ExceptionCheck()) return JNI_FALSE;
  }

  double compactDist[5] = {};
  const double *compactDistPtr = nullptr;
  if (compactDist5J && env->GetArrayLength(compactDist5J) >= 4) {
    const jsize dLen = std::min<jsize>(5, env->GetArrayLength(compactDist5J));
    env->GetDoubleArrayRegion(compactDist5J, 0, dLen, compactDist);
    if (env->ExceptionCheck()) return JNI_FALSE;
    compactDistPtr = compactDist;
  }

  int newLength = frameLength;
  const int totalDropped = rawCount - finalKeptCount;
  if (totalDropped > 0) {
    newLength = compactLaserLayersInBuffer(
        data, frameLength, rawOffset, rawCount, finalKeepPtr, finalKeptCount, compactDistPtr);
    if (newLength <= dataCap) {
      env->SetFloatArrayRegion(frameDataJ, 0, newLength, data.data());
      if (env->ExceptionCheck()) return JNI_FALSE;
    } else {
      return JNI_FALSE;
    }
  }

  jint outCounts[11] = {
      1,
      static_cast<jint>(finalKeptCount),
      static_cast<jint>(totalDropped),
      static_cast<jint>(rawCount),
      static_cast<jint>(confirmedCount),
      static_cast<jint>(inFovCount),
      static_cast<jint>(outOfFovCount),
      static_cast<jint>(diodeDropped),
      diodeMismatch ? 1 : 0,
      static_cast<jint>(newLength),
      UW_BYPASS_NONE,
  };
  env->SetIntArrayRegion(outCounts11J, 0, 11, outCounts);
  env->SetDoubleArrayRegion(outStatsJ, 0, 1, &sBias);
  return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeDiodeRayFilterInPlace(
    JNIEnv *env, jclass,
    jfloatArray frameDataJ, jint frameLength,
    jdoubleArray wideCam11J,
    jdouble planeNx, jdouble planeNy, jdouble planeNz, jdouble planeDMm,
    jdouble diodeOffsetMm,
    jint mode,
    jobject wideYBufJ, jobject wideUBufJ, jobject wideVBufJ,
    jint wideYLimit, jint wideUvLimit,
    jint wideYStride, jint wideUvStride, jint wideUvPixStride,
    jdoubleArray compactDist5J,
    jlongArray estBins42J,
    jdoubleArray estState6J,
    jbyteArray outKeepMaskJ,
    jintArray outCounts5J) {
  if (!frameDataJ || !wideCam11J || !outCounts5J || frameLength < H_LEN) {
    return JNI_FALSE;
  }
  const jsize dataCap = env->GetArrayLength(frameDataJ);
  if (frameLength > dataCap || env->GetArrayLength(wideCam11J) < 11 ||
      env->GetArrayLength(outCounts5J) < 5) {
    return JNI_FALSE;
  }

  thread_local std::vector<float> data;
  data.resize(static_cast<size_t>(frameLength));
  env->GetFloatArrayRegion(frameDataJ, 0, frameLength, data.data());
  if (env->ExceptionCheck()) return JNI_FALSE;

  int rawOffset = -1;
  int rawCount = 0;
  {
    int pos = H_LEN;
    while (pos + 3 <= frameLength) {
      const int kind = static_cast<int>(data[pos]);
      const int stride = static_cast<int>(data[pos + 1]);
      const int count = static_cast<int>(data[pos + 2]);
      if (stride < 0 || count < 0 || pos + 3 + stride * count > frameLength) break;
      if (kind == LAYER_LASER_RAW && stride == 2 && count > 0) {
        rawOffset = pos + 3;
        rawCount = count;
      }
      pos += 3 + stride * count;
    }
  }

  auto writeResult = [&](bool applied, int kept, int dropped, int newLen, int bypassCode) -> jboolean {
    jint counts[5] = {
        applied ? 1 : 0,
        static_cast<jint>(kept),
        static_cast<jint>(dropped),
        static_cast<jint>(newLen),
        static_cast<jint>(bypassCode),
    };
    env->SetIntArrayRegion(outCounts5J, 0, 5, counts);
    return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
  };

  if (rawOffset < 0 || rawCount < DIODE_MIN_KEEP_POINTS) {
    return writeResult(false, rawCount, 0, frameLength, DR_BYPASS_FEW_RAW);
  }

  double wCamArr[11];
  env->GetDoubleArrayRegion(wideCam11J, 0, 11, wCamArr);
  if (env->ExceptionCheck()) return JNI_FALSE;
  CamModel wideCam;
  wideCam.load11(wCamArr);

  // Optional fused DiodeOffsetEstimator feed (single-camera mode).
  double effOffset = diodeOffsetMm;
  if (estBins42J && estState6J &&
      env->GetArrayLength(estBins42J) >= 42 && env->GetArrayLength(estState6J) >= 6) {
    int64_t estBinsRaw[42];
    double estStateRaw[6];
    env->GetLongArrayRegion(estBins42J, 0, 42, reinterpret_cast<jlong *>(estBinsRaw));
    env->GetDoubleArrayRegion(estState6J, 0, 6, estStateRaw);
    if (env->ExceptionCheck()) return JNI_FALSE;
    DiodeEstimatorState est;
    est.load(estBinsRaw, estStateRaw);
    diodeEstimatorFeedFrame(
        est, data.data(), rawOffset, rawCount, wideCam,
        planeNx, planeNy, planeNz, planeDMm, /*validMask=*/nullptr);
    est.store(estBinsRaw, estStateRaw);
    env->SetLongArrayRegion(estBins42J, 0, 42, reinterpret_cast<const jlong *>(estBinsRaw));
    env->SetDoubleArrayRegion(estState6J, 0, 6, estStateRaw);
    if (env->ExceptionCheck()) return JNI_FALSE;
    if (!std::isfinite(effOffset)) effOffset = est.lockedOffsetMm;
  }

  const WideYuvDirectView wideYuv = stageWideDirectViewBandCached(
      extractWideDirectView(
          env, wideYBufJ, wideUBufJ, wideVBufJ,
          wideYLimit, wideUvLimit, wideCam.w, wideCam.h,
          wideYStride, wideUvStride, wideUvPixStride),
      data.data(), rawOffset, rawCount);

  thread_local std::vector<uint8_t> keepMask;
  const DiodeRayMaskResult dr = computeDiodeRayKeepMask(
      data.data(), rawOffset, rawCount, wideCam,
      planeNx, planeNy, planeNz, planeDMm,
      effOffset, mode, wideYuv,
      /*uwErrNorm=*/nullptr, /*uwKeep=*/nullptr, keepMask);

  if (outKeepMaskJ && env->GetArrayLength(outKeepMaskJ) >= rawCount) {
    env->SetByteArrayRegion(
        outKeepMaskJ, 0, rawCount, reinterpret_cast<const jbyte *>(keepMask.data()));
    if (env->ExceptionCheck()) return JNI_FALSE;
  }

  int newLength = frameLength;
  if (dr.applied && dr.droppedCount > 0) {
    double compactDist[5] = {};
    const double *compactDistPtr = nullptr;
    if (compactDist5J && env->GetArrayLength(compactDist5J) >= 4) {
      const jsize dLen = std::min<jsize>(5, env->GetArrayLength(compactDist5J));
      env->GetDoubleArrayRegion(compactDist5J, 0, dLen, compactDist);
      if (env->ExceptionCheck()) return JNI_FALSE;
      compactDistPtr = compactDist;
    }
    newLength = compactLaserLayersInBuffer(
        data, frameLength, rawOffset, rawCount, keepMask.data(), dr.keptCount, compactDistPtr);
    if (newLength <= dataCap) {
      env->SetFloatArrayRegion(frameDataJ, 0, newLength, data.data());
      if (env->ExceptionCheck()) return JNI_FALSE;
    } else {
      return JNI_FALSE;
    }
  }

  return writeResult(dr.applied, dr.keptCount, dr.droppedCount, newLength, dr.bypassCode);
}

// ---------------- A.2) Native LiveLaserDriftMonitor & World Laser Projection ----------------

extern "C" JNIEXPORT jlong JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeDriftMonitorCreate(JNIEnv *, jclass) {
  auto *mon = new NativeDriftMonitor();
  return reinterpret_cast<jlong>(mon);
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeDriftMonitorReset(
    JNIEnv *, jclass, jlong handle) {
  if (handle == 0) return;
  reinterpret_cast<NativeDriftMonitor *>(handle)->reset();
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeDriftMonitorDestroy(
    JNIEnv *, jclass, jlong handle) {
  if (handle == 0) return;
  delete reinterpret_cast<NativeDriftMonitor *>(handle);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeDriftMonitorGetSnapshot(
    JNIEnv *env, jclass, jlong handle, jdoubleArray outMetrics8J) {
  if (handle == 0 || !outMetrics8J || env->GetArrayLength(outMetrics8J) < 8) {
    return JNI_FALSE;
  }
  double m[8];
  reinterpret_cast<NativeDriftMonitor *>(handle)->writeMetrics(m);
  env->SetDoubleArrayRegion(outMetrics8J, 0, 8, m);
  return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeDriftMonitorFeedStereoDelta(
    JNIEnv *env, jclass,
    jlong handle,
    jdouble deltaMedianMm,
    jdouble deltaMadMm,
    jint comparedCount,
    jdoubleArray outMetrics8J) {
  if (handle == 0) return JNI_FALSE;
  auto *mon = reinterpret_cast<NativeDriftMonitor *>(handle);
  mon->feedStereoPlaneDelta(deltaMedianMm, deltaMadMm, comparedCount);
  if (outMetrics8J && env->GetArrayLength(outMetrics8J) >= 8) {
    double m[8];
    mon->writeMetrics(m);
    env->SetDoubleArrayRegion(outMetrics8J, 0, 8, m);
    if (env->ExceptionCheck()) return JNI_FALSE;
  }
  return JNI_TRUE;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeClipLaserCamByDepth(
    JNIEnv *env, jclass,
    jfloatArray frameDataJ,
    jint frameLength,
    jfloat minMm,
    jfloat maxMm) {
  if (!frameDataJ || frameLength < H_LEN) return frameLength;
  const jsize dataCap = env->GetArrayLength(frameDataJ);
  if (frameLength > dataCap) return frameLength;

  thread_local std::vector<float> data;
  data.resize(static_cast<size_t>(frameLength));
  env->GetFloatArrayRegion(frameDataJ, 0, frameLength, data.data());
  if (env->ExceptionCheck()) return frameLength;

  const int newLen = clipLaserCamByDepthInBuffer(data, frameLength, minMm, maxMm);
  if (newLen != frameLength && newLen <= dataCap) {
    env->SetFloatArrayRegion(frameDataJ, 0, newLen, data.data());
    if (env->ExceptionCheck()) return frameLength;
  }
  return newLen;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeProjectLaserWorldAndFeedDrift(
    JNIEnv *env, jclass,
    jlong handle,
    jfloatArray frameDataJ,
    jint frameLength,
    jint camOffset,
    jint camCount,
    jfloat clipMinMm,
    jfloat clipMaxMm,
    jdoubleArray poseR9J,
    jdoubleArray poseT3J,
    jlong timestampNs,
    jdoubleArray scanBox7J,
    jboolean feedDrift,
    jfloatArray outWorldMetersJ,
    jdoubleArray outMetrics9J) {
  if (!frameDataJ) return 0;
  const jsize dataCap = env->GetArrayLength(frameDataJ);

  double r9[9] = {};
  double t3[3] = {};
  bool hasPose = false;
  if (poseR9J && poseT3J &&
      env->GetArrayLength(poseR9J) >= 9 && env->GetArrayLength(poseT3J) >= 3) {
    env->GetDoubleArrayRegion(poseR9J, 0, 9, r9);
    env->GetDoubleArrayRegion(poseT3J, 0, 3, t3);
    if (env->ExceptionCheck()) return 0;
    hasPose = true;
  }

  double box7[7] = {};
  const double *boxPtr = nullptr;
  if (scanBox7J && env->GetArrayLength(scanBox7J) >= 7) {
    env->GetDoubleArrayRegion(scanBox7J, 0, 7, box7);
    if (env->ExceptionCheck()) return 0;
    boxPtr = box7;
  }

  thread_local std::vector<float> buf, worldPts;
  int effLength = frameLength;
  int effCamOff = camOffset;
  int effCamCnt = camCount;

  if (camOffset >= 0) {
    // Direct raw camera-frame point array mode: frameDataJ[camOffset .. camOffset + camCount*3).
    if (camCount <= 0 || camOffset + camCount * 3 > dataCap) return 0;
    buf.resize(static_cast<size_t>(camCount) * 3u);
    env->GetFloatArrayRegion(frameDataJ, camOffset, camCount * 3, buf.data());
    if (env->ExceptionCheck()) return 0;
    effCamOff = 0;
    effCamCnt = camCount;
  } else {
    // FrameResult.data mode: optionally clip LASER_CAM in-place, then locate LASER_CAM.
    if (frameLength < H_LEN || frameLength > dataCap) return 0;
    buf.resize(static_cast<size_t>(frameLength));
    env->GetFloatArrayRegion(frameDataJ, 0, frameLength, buf.data());
    if (env->ExceptionCheck()) return 0;

    if (std::isfinite(clipMinMm) && std::isfinite(clipMaxMm) &&
        clipMinMm > 0.0f && clipMaxMm > clipMinMm) {
      const int clippedLen = clipLaserCamByDepthInBuffer(buf, frameLength, clipMinMm, clipMaxMm);
      if (clippedLen != frameLength && clippedLen <= dataCap) {
        env->SetFloatArrayRegion(frameDataJ, 0, clippedLen, buf.data());
        if (env->ExceptionCheck()) return 0;
        effLength = clippedLen;
      }
    }

    effCamOff = -1;
    effCamCnt = 0;
    int pos = H_LEN;
    while (pos + 3 <= effLength) {
      const int kind = static_cast<int>(buf[pos]);
      const int stride = static_cast<int>(buf[pos + 1]);
      const int count = static_cast<int>(buf[pos + 2]);
      if (stride < 0 || count < 0 || pos + 3 + stride * count > effLength) break;
      if (kind == LAYER_LASER_CAM && stride == 3 && count > 0 && effCamOff < 0) {
        effCamOff = pos + 3;
        effCamCnt = count;
      }
      pos += 3 + stride * count;
    }
  }

  auto *mon = (handle != 0) ? reinterpret_cast<NativeDriftMonitor *>(handle) : nullptr;
  if (feedDrift == JNI_TRUE && mon && hasPose && effCamOff >= 0 &&
      effCamCnt >= NativeDriftMonitor::MIN_POINTS_PER_FRAME) {
    mon->feedPointsCamMm(buf.data(), effCamOff, effCamCnt, r9, t3, timestampNs, boxPtr);
  }

  if (outMetrics9J) {
    const jsize mLen = env->GetArrayLength(outMetrics9J);
    double m9[9] = {
        0.0, 0.0,
        std::numeric_limits<double>::quiet_NaN(), 0.0,
        std::numeric_limits<double>::quiet_NaN(), 0.0,
        0.0, 0.0,
        static_cast<double>(effLength),
    };
    if (mon) {
      mon->writeMetrics(m9);
    }
    if (mLen >= 9) {
      env->SetDoubleArrayRegion(outMetrics9J, 0, 9, m9);
    } else if (mLen >= 8) {
      env->SetDoubleArrayRegion(outMetrics9J, 0, 8, m9);
    }
    if (env->ExceptionCheck()) return 0;
  }

  if (!outWorldMetersJ) {
    return (effCamOff >= 0) ? effCamCnt : 0;
  }
  if (!hasPose || effCamOff < 0 || effCamCnt <= 0) {
    return 0;
  }

  const jsize outCapFloats = env->GetArrayLength(outWorldMetersJ);
  const int maxOutPts = static_cast<int>(outCapFloats / 3);
  if (maxOutPts <= 0) return 0;

  worldPts.resize(static_cast<size_t>(std::min(effCamCnt, maxOutPts)) * 3u);
  const double r0 = r9[0], r1 = r9[1], r2 = r9[2];
  const double r3 = r9[3], r4 = r9[4], r5 = r9[5];
  const double r6 = r9[6], r7 = r9[7], r8 = r9[8];
  const double tx = t3[0], ty = t3[1], tz = t3[2];

  int wPts = 0;
  for (int i = 0; i < effCamCnt && wPts < maxOutPts; ++i) {
    const double lx = static_cast<double>(buf[effCamOff + i * 3]) * 0.001;
    const double ly = static_cast<double>(buf[effCamOff + i * 3 + 1]) * 0.001;
    const double lz = static_cast<double>(buf[effCamOff + i * 3 + 2]) * 0.001;
    if (!std::isfinite(lx) || !std::isfinite(ly) || !std::isfinite(lz) || lz <= 0.04 || lz > 4.0) {
      continue;
    }
    const double dcx = lx - tx;
    const double dcy = ly - ty;
    const double dcz = lz - tz;
    const float wx = static_cast<float>(r0 * dcx + r3 * dcy + r6 * dcz);
    const float wy = static_cast<float>(r1 * dcx + r4 * dcy + r7 * dcz);
    const float wz = static_cast<float>(r2 * dcx + r5 * dcy + r8 * dcz);
    if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz)) continue;
    worldPts[wPts * 3] = wx;
    worldPts[wPts * 3 + 1] = wy;
    worldPts[wPts * 3 + 2] = wz;
    wPts++;
  }

  if (wPts > 0) {
    env->SetFloatArrayRegion(outWorldMetersJ, 0, wPts * 3, worldPts.data());
    if (env->ExceptionCheck()) return 0;
  }
  return wPts;
}

// ---------------- A.3) Native 2D HUD OverlayView Batch 3D-to-Screen Projection ----------------

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeProjectWorldPointsToScreen(
    JNIEnv *env, jclass,
    jfloatArray worldPtsJ,
    jint inOffset,
    jint pointCount,
    jint inStride,
    jdoubleArray poseR9J,
    jdoubleArray poseT3J,
    jdouble fx, jdouble fy, jdouble cx, jdouble cy,
    jdoubleArray dist5J,
    jint frameW, jint frameH,
    jfloat minZ, jfloat maxZ,
    jint sensorRotDeg,
    jfloat viewScale,
    jfloat viewOffsetX,
    jfloat viewOffsetY,
    jboolean clipToFrame,
    jint outStride,
    jboolean compactValid,
    jfloatArray outScreenJ) {
  if (!worldPtsJ || !outScreenJ || pointCount <= 0 || inOffset < 0 ||
      inStride < 3 || (outStride != 2 && outStride != 3)) {
    return 0;
  }
  if (!std::isfinite(fx) || !std::isfinite(fy) || fx <= 1.0 || fy <= 1.0 ||
      !std::isfinite(cx) || !std::isfinite(cy)) {
    return 0;
  }

  const jsize inLen = env->GetArrayLength(worldPtsJ);
  const jlong reqIn = static_cast<jlong>(inOffset) + static_cast<jlong>(pointCount) * inStride;
  if (reqIn > inLen) return 0;

  const jsize outCap = env->GetArrayLength(outScreenJ);
  if (compactValid == JNI_FALSE && static_cast<jlong>(pointCount) * outStride > outCap) {
    return 0;
  }
  const int maxOutPts = static_cast<int>(outCap / outStride);
  if (maxOutPts <= 0) return 0;

  double r9[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  double t3[3] = {0.0, 0.0, 0.0};
  bool usePose = false;
  if (poseR9J && poseT3J &&
      env->GetArrayLength(poseR9J) >= 9 && env->GetArrayLength(poseT3J) >= 3) {
    env->GetDoubleArrayRegion(poseR9J, 0, 9, r9);
    env->GetDoubleArrayRegion(poseT3J, 0, 3, t3);
    if (env->ExceptionCheck()) return 0;
    usePose = true;
  }

  double dist[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  bool hasDist = false;
  if (dist5J && env->GetArrayLength(dist5J) >= 4) {
    const jsize dLen = std::min<jsize>(5, env->GetArrayLength(dist5J));
    env->GetDoubleArrayRegion(dist5J, 0, dLen, dist);
    if (env->ExceptionCheck()) return 0;
    hasDist = (dist[0] != 0.0 || dist[1] != 0.0 || dist[2] != 0.0 || dist[3] != 0.0 || dist[4] != 0.0);
  }

  const int copyFloats = pointCount * inStride;
  thread_local std::vector<float> inBuf, outBuf;
  inBuf.resize(static_cast<size_t>(copyFloats));
  env->GetFloatArrayRegion(worldPtsJ, inOffset, copyFloats, inBuf.data());
  if (env->ExceptionCheck()) return 0;

  const int outAllocPts = (compactValid == JNI_TRUE) ? std::min(pointCount, maxOutPts) : pointCount;
  outBuf.resize(static_cast<size_t>(outAllocPts) * static_cast<size_t>(outStride));

  const double r00 = r9[0], r01 = r9[1], r02 = r9[2];
  const double r10 = r9[3], r11 = r9[4], r12 = r9[5];
  const double r20 = r9[6], r21 = r9[7], r22 = r9[8];
  const double tx = t3[0], ty = t3[1], tz = t3[2];
  const double k1 = dist[0], k2 = dist[1], p1 = dist[2], p2 = dist[3], k3 = dist[4];

  const int rotNorm = ((sensorRotDeg % 360) + 360) % 360;
  const double radRot = static_cast<double>(rotNorm) * (3.14159265358979323846 / 180.0);
  const float cosR = static_cast<float>(std::cos(radRot));
  const float sinR = static_cast<float>(std::sin(radRot));
  const float fw = static_cast<float>(frameW);
  const float fh = static_cast<float>(frameH);
  const float wMax = fw - 1.0f;
  const float hMax = fh - 1.0f;
  const bool doClip = (clipToFrame == JNI_TRUE) && frameW > 0 && frameH > 0;
  const bool doCompact = (compactValid == JNI_TRUE);
  const double effMinZ = std::isfinite(minZ) ? static_cast<double>(minZ) : 0.04;
  const double effMaxZ = (std::isfinite(maxZ) && maxZ > minZ) ? static_cast<double>(maxZ) : 1e9;
  const float nanF = std::numeric_limits<float>::quiet_NaN();

  int validCount = 0;
  for (int i = 0; i < pointCount; ++i) {
    const int base = i * inStride;
    const double wx = static_cast<double>(inBuf[base]);
    const double wy = static_cast<double>(inBuf[base + 1]);
    const double wz = static_cast<double>(inBuf[base + 2]);

    double xc, yc, zc;
    if (usePose) {
      zc = r20 * wx + r21 * wy + r22 * wz + tz;
      if (!std::isfinite(zc) || zc <= effMinZ || zc > effMaxZ) {
        if (!doCompact) {
          outBuf[i * outStride] = nanF;
          outBuf[i * outStride + 1] = nanF;
          if (outStride == 3) outBuf[i * 3 + 2] = -1.0f;
        }
        continue;
      }
      xc = r00 * wx + r01 * wy + r02 * wz + tx;
      yc = r10 * wx + r11 * wy + r12 * wz + ty;
    } else {
      xc = wx;
      yc = wy;
      zc = wz;
      if (!std::isfinite(zc) || zc <= effMinZ || zc > effMaxZ) {
        if (!doCompact) {
          outBuf[i * outStride] = nanF;
          outBuf[i * outStride + 1] = nanF;
          if (outStride == 3) outBuf[i * 3 + 2] = -1.0f;
        }
        continue;
      }
    }

    if (!std::isfinite(xc) || !std::isfinite(yc)) {
      if (!doCompact) {
        outBuf[i * outStride] = nanF;
        outBuf[i * outStride + 1] = nanF;
        if (outStride == 3) outBuf[i * 3 + 2] = -1.0f;
      }
      continue;
    }

    const double invZ = 1.0 / zc;
    const double xn = xc * invZ;
    const double yn = yc * invZ;
    const double r2 = xn * xn + yn * yn;
    const double maxR2 = doClip ? 3.5 : 16.0;
    if (!std::isfinite(r2) || r2 > maxR2) {
      if (!doCompact) {
        outBuf[i * outStride] = nanF;
        outBuf[i * outStride + 1] = nanF;
        if (outStride == 3) outBuf[i * 3 + 2] = -1.0f;
      }
      continue;
    }

    double xd = xn;
    double yd = yn;
    if (hasDist) {
      if (doClip) {
        const double radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
        xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
        yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
      } else {
        // Off-screen wireframe corner safety clamp matching TargetTracker3D.projectCamPointInto.
        const double r2c = std::min(r2, 2.5);
        const double r4c = r2c * r2c;
        const double radial = std::clamp(1.0 + k1 * r2c + k2 * r4c + k3 * r4c * r2c, 0.6, 1.4);
        xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2c + 2.0 * xn * xn);
        yd = yn * radial + p1 * (r2c + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
      }
    }

    const float u = static_cast<float>(fx * xd + cx);
    const float v = static_cast<float>(fy * yd + cy);
    if (!std::isfinite(u) || !std::isfinite(v) ||
        (doClip && (u < 0.0f || u > wMax || v < 0.0f || v > hMax))) {
      if (!doCompact) {
        outBuf[i * outStride] = nanF;
        outBuf[i * outStride + 1] = nanF;
        if (outStride == 3) outBuf[i * 3 + 2] = -1.0f;
      }
      continue;
    }

    float sx = 0.0f, sy = 0.0f;
    mapFramePixelToScreen(u, v, fw, fh, rotNorm, cosR, sinR,
                          viewScale, viewOffsetX, viewOffsetY, sx, sy);

    if (doCompact) {
      if (validCount < maxOutPts) {
        outBuf[validCount * outStride] = sx;
        outBuf[validCount * outStride + 1] = sy;
        if (outStride == 3) outBuf[validCount * 3 + 2] = static_cast<float>(zc);
        validCount++;
      }
    } else {
      outBuf[i * outStride] = sx;
      outBuf[i * outStride + 1] = sy;
      if (outStride == 3) outBuf[i * 3 + 2] = static_cast<float>(zc);
      validCount++;
    }
  }

  const int writeFloats = doCompact ? (validCount * outStride) : (pointCount * outStride);
  if (writeFloats > 0) {
    env->SetFloatArrayRegion(outScreenJ, 0, writeFloats, outBuf.data());
    if (env->ExceptionCheck()) return 0;
  }
  return validCount;
}

// Companion 60 Hz 4-tier batch projector for VioMemoryOverlay -> OverlayView.drawVioMemoryPoints
// (supports either sensor-pixel output when rot=0,scale=1,ox=0,oy=0 OR direct screen-space output).
extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeProjectVioMemoryBuckets(
    JNIEnv *env, jclass,
    jfloatArray worldXyzwJ,
    jint count,
    jdoubleArray poseR9J,
    jdoubleArray poseT3J,
    jdouble fx, jdouble fy, jdouble cx, jdouble cy,
    jdoubleArray dist5J,
    jint frameW, jint frameH,
    jboolean roiActive,
    jint sensorRotDeg,
    jfloat viewScale,
    jfloat viewOffsetX,
    jfloat viewOffsetY,
    jfloatArray outMemBgPxJ,
    jfloatArray outMemObjPxJ,
    jfloatArray outActivePxJ,
    jfloatArray outRelockPxJ,
    jintArray outCounts5J) {
  if (!worldXyzwJ || !poseR9J || !poseT3J || !outMemBgPxJ || !outMemObjPxJ ||
      !outActivePxJ || !outRelockPxJ || !outCounts5J ||
      env->GetArrayLength(outCounts5J) < 5) {
    return JNI_FALSE;
  }
  if (count <= 0 || frameW <= 0 || frameH <= 0 || fx <= 1.0 || fy <= 1.0 ||
      env->GetArrayLength(poseR9J) < 9 || env->GetArrayLength(poseT3J) < 3) {
    jint zeros[5] = {0, 0, 0, 0, 0};
    env->SetIntArrayRegion(outCounts5J, 0, 5, zeros);
    return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
  }

  const int n = std::min<int>(count, env->GetArrayLength(worldXyzwJ) / 4);
  if (n <= 0) {
    jint zeros[5] = {0, 0, 0, 0, 0};
    env->SetIntArrayRegion(outCounts5J, 0, 5, zeros);
    return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
  }

  double r9[9], t3[3], dist[5] = {};
  env->GetDoubleArrayRegion(poseR9J, 0, 9, r9);
  env->GetDoubleArrayRegion(poseT3J, 0, 3, t3);
  bool hasDist = false;
  if (dist5J && env->GetArrayLength(dist5J) >= 4) {
    const jsize dLen = std::min<jsize>(5, env->GetArrayLength(dist5J));
    env->GetDoubleArrayRegion(dist5J, 0, dLen, dist);
    hasDist = (dist[0] != 0.0 || dist[1] != 0.0 || dist[2] != 0.0 || dist[3] != 0.0);
  }
  if (env->ExceptionCheck()) return JNI_FALSE;

  thread_local std::vector<float> xyzw, bgBuf, objBuf, actBuf, relBuf;
  thread_local std::vector<uint32_t> occObj, occBg;
  thread_local uint32_t occGen = 1u;

  xyzw.resize(static_cast<size_t>(n) * 4u);
  env->GetFloatArrayRegion(worldXyzwJ, 0, n * 4, xyzw.data());
  if (env->ExceptionCheck()) return JNI_FALSE;

  const int capBg = env->GetArrayLength(outMemBgPxJ) / 2;
  const int capObj = env->GetArrayLength(outMemObjPxJ) / 2;
  const int capAct = env->GetArrayLength(outActivePxJ) / 2;
  const int capRel = env->GetArrayLength(outRelockPxJ) / 2;
  bgBuf.resize(static_cast<size_t>(std::max(1, std::min(n, capBg))) * 2u);
  objBuf.resize(static_cast<size_t>(std::max(1, std::min(n, capObj))) * 2u);
  actBuf.resize(static_cast<size_t>(std::max(1, std::min(n, capAct))) * 2u);
  relBuf.resize(static_cast<size_t>(std::max(1, std::min(n, capRel))) * 2u);

  constexpr int OCC_W = 240;
  constexpr int OCC_H = 180;
  constexpr int OCC_LEN = OCC_W * OCC_H;
  const bool useThin = (n > 400);
  uint32_t gen = 0u;
  float cellScaleX = 0.0f, cellScaleY = 0.0f;
  if (useThin) {
    if (occObj.size() != OCC_LEN) {
      occObj.assign(OCC_LEN, 0u);
      occBg.assign(OCC_LEN, 0u);
    }
    if (++occGen == 0u) {
      std::fill(occObj.begin(), occObj.end(), 0u);
      std::fill(occBg.begin(), occBg.end(), 0u);
      occGen = 1u;
    }
    gen = occGen;
    cellScaleX = static_cast<float>(OCC_W) / static_cast<float>(frameW);
    cellScaleY = static_cast<float>(OCC_H) / static_cast<float>(frameH);
  }

  const float r00 = static_cast<float>(r9[0]), r01 = static_cast<float>(r9[1]), r02 = static_cast<float>(r9[2]);
  const float r10 = static_cast<float>(r9[3]), r11 = static_cast<float>(r9[4]), r12 = static_cast<float>(r9[5]);
  const float r20 = static_cast<float>(r9[6]), r21 = static_cast<float>(r9[7]), r22 = static_cast<float>(r9[8]);
  const float tx = static_cast<float>(t3[0]), ty = static_cast<float>(t3[1]), tz = static_cast<float>(t3[2]);
  const float fxf = static_cast<float>(fx), fyf = static_cast<float>(fy);
  const float cxf = static_cast<float>(cx), cyf = static_cast<float>(cy);
  const float fw = static_cast<float>(frameW), fh = static_cast<float>(frameH);
  const float wMax = fw - 1.0f, hMax = fh - 1.0f;
  const float k1 = static_cast<float>(dist[0]), k2 = static_cast<float>(dist[1]);
  const float p1 = static_cast<float>(dist[2]), p2 = static_cast<float>(dist[3]);
  const float k3 = static_cast<float>(dist[4]);

  const int rotNorm = ((sensorRotDeg % 360) + 360) % 360;
  const double radRot = static_cast<double>(rotNorm) * (3.14159265358979323846 / 180.0);
  const float cosR = static_cast<float>(std::cos(radRot));
  const float sinR = static_cast<float>(std::sin(radRot));
  const bool roiOn = (roiActive == JNI_TRUE);

  int bgN = 0, objN = 0, actN = 0, relN = 0, roiTot = 0;
  for (int i = 0; i < n; ++i) {
    const int base = i * 4;
    const float wx = xyzw[base];
    const float wy = xyzw[base + 1];
    const float wz = xyzw[base + 2];
    const int flags = static_cast<int>(xyzw[base + 3]);
    const bool inRoi = (flags & 2) != 0;
    if (inRoi) roiTot++;

    const float zc = r20 * wx + r21 * wy + r22 * wz + tz;
    if (zc < 0.06f || zc > 3.50f) continue;
    const float xc = r00 * wx + r01 * wy + r02 * wz + tx;
    const float yc = r10 * wx + r11 * wy + r12 * wz + ty;
    const float invZ = 1.0f / zc;
    const float xn = xc * invZ;
    const float yn = yc * invZ;
    const float r2 = xn * xn + yn * yn;
    if (r2 > 3.5f) continue;

    float xd = xn, yd = yn;
    if (hasDist) {
      const float r4 = r2 * r2;
      const float rad = 1.0f + r2 * (k1 + r2 * k2 + r4 * k3);
      xd = xn * rad + 2.0f * p1 * xn * yn + p2 * (r2 + 2.0f * xn * xn);
      yd = yn * rad + p1 * (r2 + 2.0f * yn * yn) + 2.0f * p2 * xn * yn;
    }
    const float uf = fxf * xd + cxf;
    const float vf = fyf * yd + cyf;
    if (uf < 0.0f || uf > wMax || vf < 0.0f || vf > hMax) continue;

    float sx = 0.0f, sy = 0.0f;
    mapFramePixelToScreen(uf, vf, fw, fh, rotNorm, cosR, sinR,
                          viewScale, viewOffsetX, viewOffsetY, sx, sy);

    const bool relocked = (flags & 4) != 0;
    const bool frozen = (flags & 1) != 0;
    if (relocked) {
      if (relN < capRel) {
        relBuf[relN * 2] = sx;
        relBuf[relN * 2 + 1] = sy;
        relN++;
      }
    } else if (!frozen) {
      if (actN < capAct) {
        actBuf[actN * 2] = sx;
        actBuf[actN * 2 + 1] = sy;
        actN++;
      }
    } else if (!roiOn || inRoi) {
      if (objN < capObj) {
        if (useThin) {
          const int gx = clampInt(static_cast<int>(uf * cellScaleX), 0, OCC_W - 1);
          const int gy = clampInt(static_cast<int>(vf * cellScaleY), 0, OCC_H - 1);
          const int cell = gy * OCC_W + gx;
          if (occObj[cell] == gen) continue;
          occObj[cell] = gen;
        }
        objBuf[objN * 2] = sx;
        objBuf[objN * 2 + 1] = sy;
        objN++;
      }
    } else {
      if (bgN < capBg) {
        if (useThin) {
          const int gx = clampInt(static_cast<int>(uf * cellScaleX), 0, OCC_W - 1);
          const int gy = clampInt(static_cast<int>(vf * cellScaleY), 0, OCC_H - 1);
          const int cell = gy * OCC_W + gx;
          if (occBg[cell] == gen) continue;
          occBg[cell] = gen;
        }
        bgBuf[bgN * 2] = sx;
        bgBuf[bgN * 2 + 1] = sy;
        bgN++;
      }
    }
  }

  if (bgN > 0) env->SetFloatArrayRegion(outMemBgPxJ, 0, bgN * 2, bgBuf.data());
  if (objN > 0) env->SetFloatArrayRegion(outMemObjPxJ, 0, objN * 2, objBuf.data());
  if (actN > 0) env->SetFloatArrayRegion(outActivePxJ, 0, actN * 2, actBuf.data());
  if (relN > 0) env->SetFloatArrayRegion(outRelockPxJ, 0, relN * 2, relBuf.data());
  jint counts[5] = {bgN, objN, actN, relN, roiTot};
  env->SetIntArrayRegion(outCounts5J, 0, 5, counts);
  return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
}
