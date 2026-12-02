#include <jni.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int MODE_RED = 0;
constexpr int MODE_GREEN = 1;
constexpr int MODE_AUTO = 2;

constexpr double MAX_RAY_MISS_M = 0.004;
constexpr int MIN_UW_PEAK_SCORE = 28;
constexpr int MIN_UW_CONTRAST = 16;
constexpr float MAX_SHOULDER_RATIO = 0.78f;

struct CamModel {
  int w = 0, h = 0;
  double fx = 0, fy = 0, cx = 0, cy = 0;
  double k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0;
  bool hasDist = false;

  void load(const double *a) {
    w = (int)a[0];
    h = (int)a[1];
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
               std::fabs(p1) >= 1e-8 || std::fabs(p2) >= 1e-8 || std::fabs(k3) >= 1e-8);
  }
};

struct UwFrameView {
  const uint8_t *y;
  const uint8_t *u;
  const uint8_t *v;
  int yLen;
  int uLen;
  int vLen;
  int w;
  int h;
  int yStride;
  int uvStride;
  int uvPixStride;
};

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
  for (int iter = 0; iter < 5; ++iter) {
    const double r2 = x * x + y * y;
    const double radial = 1.0 + r2 * (cam.k1 + r2 * (cam.k2 + r2 * cam.k3));
    if (std::fabs(radial) < 1e-6) break;
    const double dx = 2.0 * cam.p1 * x * y + cam.p2 * (r2 + 2.0 * x * x);
    const double dy = cam.p1 * (r2 + 2.0 * y * y) + 2.0 * cam.p2 * x * y;
    x = (xd - dx) / radial;
    y = (yd - dy) / radial;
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

inline double evalLaserScoreYuv(double yv, double uVal, double vVal, int mode) {
  const double cb = uVal - 128.0;
  const double cr = vVal - 128.0;
  const double r = std::max(0.0, yv + 1.402 * cr);
  const double g = std::max(0.0, yv - 0.344136 * cb - 0.714136 * cr);
  const double b = std::max(0.0, yv + 1.772 * cb);
  const double mx = std::max(r, std::max(g, b));
  const double mn = std::min(r, std::min(g, b));
  const double c = mx - mn;

  double chromaScore = 0.0;
  if (mode == MODE_GREEN) {
    if (g == mx && c > 0.0 && 510.0 * c >= 100.0 * mx) chromaScore = c;
  } else if (mode == MODE_AUTO) {
    if ((r == mx || g == mx) && c > 0.0 && 510.0 * c >= 100.0 * mx) chromaScore = c;
  } else {
    if (r == mx && c > 0.0 && 510.0 * c >= 100.0 * mx && (g < b || 60.0 * (g - b) < 35.0 * c)) {
      chromaScore = c;
    }
  }
  double whiteCoreBoost = 0.0;
  if (yv >= 215.0) {
    double bias = 0.0;
    if (mode == MODE_GREEN) {
      bias = std::max(0.0, g - std::max(r, b));
    } else if (mode == MODE_AUTO) {
      bias = std::max(0.0, std::max(r - std::min(g, b), g - std::min(r, b)));
    } else {
      bias = std::max(0.0, r - std::min(g, b));
    }
    if (bias >= 8.0 || yv >= 242.0) whiteCoreBoost = std::max(0.0, yv - 160.0);
  }
  return std::max(chromaScore, whiteCoreBoost);
}

// Pure-integer fixed-point BT.601 laser score for the coarse epipolar scan (~5x faster than double+lround).
inline int sampleLaserScoreFast(const UwFrameView &uw, double fx, double fy, int mode) {
  const int xi = (int)(fx + 0.5);
  const int yi = (int)(fy + 0.5);
  if (xi < 0 || xi >= uw.w || yi < 0 || yi >= uw.h) return 0;
  const int yIdx = yi * uw.yStride + xi;
  if (yIdx >= uw.yLen) return 0;
  const int uvIdx = (yi >> 1) * uw.uvStride + (xi >> 1) * uw.uvPixStride;
  if (uvIdx >= uw.uLen || uvIdx >= uw.vLen) return 0;

  const int yv = uw.y[yIdx];
  const int cb = (int)uw.u[uvIdx] - 128;
  const int cr = (int)uw.v[uvIdx] - 128;
  int r = yv + ((359 * cr + 128) >> 8);
  int g = yv - ((88 * cb + 183 * cr + 128) >> 8);
  int b = yv + ((454 * cb + 128) >> 8);
  if (r < 0) r = 0;
  if (g < 0) g = 0;
  if (b < 0) b = 0;

  const int mx = (r >= g) ? ((r >= b) ? r : b) : ((g >= b) ? g : b);
  const int mn = (r <= g) ? ((r <= b) ? r : b) : ((g <= b) ? g : b);
  const int c = mx - mn;

  int chromaScore = 0;
  if (c > 0 && 510 * c >= 100 * mx) {
    if (mode == MODE_GREEN) {
      if (g == mx) chromaScore = c;
    } else if (mode == MODE_AUTO) {
      if (r == mx || g == mx) chromaScore = c;
    } else {
      if (r == mx && (g < b || 60 * (g - b) < 35 * c)) chromaScore = c;
    }
  }
  int whiteCoreBoost = 0;
  if (yv >= 215) {
    int bias = 0;
    if (mode == MODE_GREEN) {
      const int rb = r > b ? r : b;
      bias = g > rb ? (g - rb) : 0;
    } else if (mode == MODE_AUTO) {
      const int gb = g < b ? g : b;
      const int rb = r < b ? r : b;
      const int b1 = r > gb ? (r - gb) : 0;
      const int b2 = g > rb ? (g - rb) : 0;
      bias = b1 > b2 ? b1 : b2;
    } else {
      const int gb = g < b ? g : b;
      bias = r > gb ? (r - gb) : 0;
    }
    if (bias >= 8 || yv >= 242) whiteCoreBoost = yv - 160;
  }
  const int sc = chromaScore > whiteCoreBoost ? chromaScore : whiteCoreBoost;
  return sc > 255 ? 255 : sc;
}

// Exact bilinear luma Y sample for <0.05 px sub-pixel peak refinement.
inline double sampleLumaBilinear(const UwFrameView &uw, double fx, double fy) {
  if (fx < 0.0 || fx >= uw.w - 1.0 || fy < 0.0 || fy >= uw.h - 1.0) return 0.0;
  const int x0 = std::clamp((int)fx, 0, uw.w - 2);
  const int y0 = std::clamp((int)fy, 0, uw.h - 2);
  const double wx = std::clamp(fx - x0, 0.0, 1.0);
  const double wy = std::clamp(fy - y0, 0.0, 1.0);
  const int row0 = y0 * uw.yStride;
  const int row1 = row0 + uw.yStride;
  if (row1 + x0 + 1 >= uw.yLen) return 0.0;
  const double y00 = uw.y[row0 + x0];
  const double y10 = uw.y[row0 + x0 + 1];
  const double y01 = uw.y[row1 + x0];
  const double y11 = uw.y[row1 + x0 + 1];
  return (y00 * (1.0 - wx) + y10 * wx) * (1.0 - wy) +
         (y01 * (1.0 - wx) + y11 * wx) * wy;
}

// Exact bilinear YUV 4:2:0 floating-point laser score for sub-pixel refinement.
inline double sampleLaserScoreFloat(const UwFrameView &uw, double fx, double fy, int mode) {
  const int x0 = std::clamp((int)fx, 0, uw.w - 2);
  const int y0 = std::clamp((int)fy, 0, uw.h - 2);
  const double wx = std::clamp(fx - x0, 0.0, 1.0);
  const double wy = std::clamp(fy - y0, 0.0, 1.0);
  const int row0 = y0 * uw.yStride;
  const int row1 = row0 + uw.yStride;
  if (row1 + x0 + 1 >= uw.yLen) return 0.0;
  const double yv = ((double)uw.y[row0 + x0] * (1.0 - wx) + (double)uw.y[row0 + x0 + 1] * wx) * (1.0 - wy) +
                    ((double)uw.y[row1 + x0] * (1.0 - wx) + (double)uw.y[row1 + x0 + 1] * wx) * wy;

  const int uvW = uw.w >> 1;
  const int uvH = uw.h >> 1;
  const double cxf = std::clamp((fx - 0.5) * 0.5, 0.0, (double)(uvW - 1));
  const double cyf = std::clamp((fy - 0.5) * 0.5, 0.0, (double)(uvH - 1));
  const int cx0 = std::clamp((int)cxf, 0, std::max(0, uvW - 2));
  const int cy0 = std::clamp((int)cyf, 0, std::max(0, uvH - 2));
  const int cx1 = std::min(cx0 + 1, uvW - 1);
  const int cy1 = std::min(cy0 + 1, uvH - 1);
  const double wcx = std::clamp(cxf - cx0, 0.0, 1.0);
  const double wcy = std::clamp(cyf - cy0, 0.0, 1.0);

  const int i00 = cy0 * uw.uvStride + cx0 * uw.uvPixStride;
  const int i10 = cy0 * uw.uvStride + cx1 * uw.uvPixStride;
  const int i01 = cy1 * uw.uvStride + cx0 * uw.uvPixStride;
  const int i11 = cy1 * uw.uvStride + cx1 * uw.uvPixStride;
  if (i11 >= uw.uLen || i11 >= uw.vLen) return 0.0;

  const double uVal = ((double)uw.u[i00] * (1.0 - wcx) + (double)uw.u[i10] * wcx) * (1.0 - wcy) +
                      ((double)uw.u[i01] * (1.0 - wcx) + (double)uw.u[i11] * wcx) * wcy;
  const double vVal = ((double)uw.v[i00] * (1.0 - wcx) + (double)uw.v[i10] * wcx) * (1.0 - wcy) +
                      ((double)uw.v[i01] * (1.0 - wcx) + (double)uw.v[i11] * wcx) * wcy;
  return evalLaserScoreYuv(yv, uVal, vVal, mode);
}

inline double triangulateTwoRays(
    double d1x, double d1y, double d1z,
    double c2x, double c2y, double c2z,
    double d2x, double d2y, double d2z,
    double &ox, double &oy, double &oz) {
  const double a = d1x * d1x + d1y * d1y + d1z * d1z;
  const double b = d1x * d2x + d1y * d2y + d1z * d2z;
  const double c = d2x * d2x + d2y * d2y + d2z * d2z;
  const double d = d1x * c2x + d1y * c2y + d1z * c2z;
  const double e = d2x * c2x + d2y * c2y + d2z * c2z;
  const double denom = a * c - b * b;
  if (!std::isfinite(denom) || std::fabs(denom) < 1e-12) return NAN;
  const double s = (c * d - b * e) / denom;
  const double t = (b * d - a * e) / denom;
  if (!std::isfinite(s) || !std::isfinite(t) || s <= 0.0 || t <= 0.0) return NAN;
  const double p1x = s * d1x, p1y = s * d1y, p1z = s * d1z;
  const double p2x = c2x + t * d2x, p2y = c2y + t * d2y, p2z = c2z + t * d2z;
  ox = 0.5 * (p1x + p2x);
  oy = 0.5 * (p1y + p2y);
  oz = 0.5 * (p1z + p2z);
  const double ex = p1x - p2x, ey = p1y - p2y, ez = p1z - p2z;
  return std::sqrt(ex * ex + ey * ey + ez * ez);
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeStereoLaserTriangulate(
    JNIEnv *env, jclass,
    jfloatArray widePxJ, jint wideOffset, jint wideCount,
    jdoubleArray wideCam11J,
    jbyteArray uwYJ, jbyteArray uwUJ, jbyteArray uwVJ,
    jint uwW, jint uwH, jint uwYStride, jint uwUvStride, jint uwUvPixStride,
    jdoubleArray uwCam11J,
    jdoubleArray tUwFromWide16J,
    jdoubleArray tWideFromUw16J,
    jint mode,
    jdouble zMinM, jdouble zMaxM,
    jfloatArray outPtsMmJ,
    jintArray outWideIdxJ) {
  if (!widePxJ || !wideCam11J || !uwYJ || !uwUJ || !uwVJ || !uwCam11J ||
      !tUwFromWide16J || !tWideFromUw16J || !outPtsMmJ || wideCount <= 0) {
    return 0;
  }
  const jsize widePxLen = env->GetArrayLength(widePxJ);
  if (wideOffset < 0 || wideOffset + wideCount * 2 > widePxLen) return 0;
  if (env->GetArrayLength(wideCam11J) < 11 || env->GetArrayLength(uwCam11J) < 11) return 0;
  if (env->GetArrayLength(tUwFromWide16J) < 16 || env->GetArrayLength(tWideFromUw16J) < 16) return 0;
  if (env->GetArrayLength(outPtsMmJ) < wideCount * 3) return 0;
  const bool wantIdx = (outWideIdxJ != nullptr && env->GetArrayLength(outWideIdxJ) >= wideCount);

  double wCamArr[11], uCamArr[11], tUwW[16], tWU[16];
  env->GetDoubleArrayRegion(wideCam11J, 0, 11, wCamArr);
  env->GetDoubleArrayRegion(uwCam11J, 0, 11, uCamArr);
  env->GetDoubleArrayRegion(tUwFromWide16J, 0, 16, tUwW);
  env->GetDoubleArrayRegion(tWideFromUw16J, 0, 16, tWU);
  if (env->ExceptionCheck()) return 0;

  CamModel wideCam, uwCam;
  wideCam.load(wCamArr);
  uwCam.load(uCamArr);
  if (wideCam.fx <= 10.0 || uwCam.fx <= 10.0 || uwW < 4 || uwH < 4) return 0;

  std::vector<float> widePx((size_t)wideCount * 2);
  env->GetFloatArrayRegion(widePxJ, wideOffset, wideCount * 2, widePx.data());
  if (env->ExceptionCheck()) return 0;

  const jsize yLen = env->GetArrayLength(uwYJ);
  const jsize uLen = env->GetArrayLength(uwUJ);
  const jsize vLen = env->GetArrayLength(uwVJ);
  if (yLen <= 0 || uLen <= 0 || vLen <= 0) return 0;

  // Copy into thread-local reusable native buffers via GetByteArrayRegion instead of
  // GetByteArrayElements so ART's Concurrent Mark-Compact GC is never pinned or stalled.
  thread_local std::vector<uint8_t> yBuf, uBuf, vBuf;
  if ((jsize)yBuf.size() != yLen) yBuf.resize((size_t)yLen);
  if ((jsize)uBuf.size() != uLen) uBuf.resize((size_t)uLen);
  if ((jsize)vBuf.size() != vLen) vBuf.resize((size_t)vLen);
  env->GetByteArrayRegion(uwYJ, 0, yLen, reinterpret_cast<jbyte *>(yBuf.data()));
  env->GetByteArrayRegion(uwUJ, 0, uLen, reinterpret_cast<jbyte *>(uBuf.data()));
  env->GetByteArrayRegion(uwVJ, 0, vLen, reinterpret_cast<jbyte *>(vBuf.data()));
  if (env->ExceptionCheck()) return 0;

  UwFrameView uw{
      yBuf.data(),
      uBuf.data(),
      vBuf.data(),
      (int)yLen, (int)uLen, (int)vLen,
      uwW, uwH, uwYStride, uwUvStride, uwUvPixStride,
  };

  std::vector<float> outPts((size_t)wideCount * 3);
  std::vector<jint> outIdx((size_t)wideCount);

  const double cUwX = tWU[3];
  const double cUwY = tWU[7];
  const double cUwZ = tWU[11];

  int outN = 0;
  int scores[184];

  for (int i = 0; i < wideCount; ++i) {
    const double uW = (double)widePx[i * 2];
    const double vW = (double)widePx[i * 2 + 1];
    if (!std::isfinite(uW) || !std::isfinite(vW)) continue;

    double dxW = 0.0, dyW = 0.0;
    undistortPixel(uW, vW, wideCam, dxW, dyW);

    double nearU = 0.0, nearV = 0.0, farU = 0.0, farV = 0.0;
    if (!projectWideRayPointToUw(dxW, dyW, zMinM, tUwW, uwCam, nearU, nearV)) continue;
    if (!projectWideRayPointToUw(dxW, dyW, zMaxM, tUwW, uwCam, farU, farV)) continue;

    const double segDx = farU - nearU;
    const double segDy = farV - nearV;
    const double segLen = std::sqrt(segDx * segDx + segDy * segDy);
    if (!std::isfinite(segLen) || segLen < 1.5 || segLen > 240.0) continue;

    const double ux = segDx / segLen;
    const double uy = segDy / segLen;
    const double px = -uy;
    const double py = ux;

    const int steps = std::clamp((int)std::lround(segLen), 4, 180);
    const double invSteps = 1.0 / (double)steps;

    int bestScore = 0;
    int bestStep = -1;
    int bestPerp = 0;

    for (int s = 0; s <= steps; ++s) {
      const double frac = s * invSteps;
      const double bx = nearU + segDx * frac;
      const double by = nearV + segDy * frac;
      int localBest = 0;
      int localP = 0;
      for (int po = -1; po <= 1; ++po) {
        const double fx = bx + px * po;
        const double fy = by + py * po;
        if (fx < 1.0 || fx >= uwW - 2.0 || fy < 1.0 || fy >= uwH - 2.0) continue;
        const int sc = sampleLaserScoreFast(uw, fx, fy, mode);
        if (sc > localBest) {
          localBest = sc;
          localP = po;
        }
      }
      scores[s] = localBest;
      if (localBest > bestScore) {
        bestScore = localBest;
        bestStep = s;
        bestPerp = localP;
      }
    }

    if (bestStep < 0 || bestScore < MIN_UW_PEAK_SCORE) continue;

    const int shOff = std::max(4, std::min(10, steps / 3));
    int leftSh = 0;
    if (bestStep - shOff >= 0) {
      leftSh = scores[bestStep - shOff];
    } else {
      const double lx = nearU + segDx * (bestStep * invSteps) - ux * shOff;
      const double ly = nearV + segDy * (bestStep * invSteps) - uy * shOff;
      if (lx >= 1.0 && lx < uwW - 2.0 && ly >= 1.0 && ly < uwH - 2.0) {
        leftSh = sampleLaserScoreFast(uw, lx, ly, mode);
      }
    }
    int rightSh = 0;
    if (bestStep + shOff <= steps) {
      rightSh = scores[bestStep + shOff];
    } else {
      const double rx = nearU + segDx * (bestStep * invSteps) + ux * shOff;
      const double ry = nearV + segDy * (bestStep * invSteps) + uy * shOff;
      if (rx >= 1.0 && rx < uwW - 2.0 && ry >= 1.0 && ry < uwH - 2.0) {
        rightSh = sampleLaserScoreFast(uw, rx, ry, mode);
      }
    }
    const int maxSh = std::max(leftSh, rightSh);
    if (bestScore - maxSh < MIN_UW_CONTRAST || maxSh > (int)((float)bestScore * MAX_SHOULDER_RATIO)) {
      continue;
    }

    const double centerStep = (double)bestStep;
    const double peakFx = nearU + segDx * (centerStep * invSteps) + px * bestPerp;
    const double peakFy = nearV + segDy * (centerStep * invSteps) + py * bestPerp;
    const double peakY = sampleLumaBilinear(uw, peakFx, peakFy);
    const double leftY = sampleLumaBilinear(uw, peakFx - ux * shOff, peakFy - uy * shOff);
    const double rightY = sampleLumaBilinear(uw, peakFx + ux * shOff, peakFy + uy * shOff);
    const double shoulderY = std::max(leftY, rightY);
    // Keep real laser cores consistently on full-res luma Y (12+ luma rise) so pixels do not
    // toggle between 1x1 Y and 2x2 subsampled chroma across the stripe (+14 mm phase jumps).
    const bool useFullResLuma = (peakY - shoulderY) >= 12.0;

    const double floorVal = useFullResLuma
        ? (shoulderY + (peakY - shoulderY) * 0.25)
        : std::max((double)maxSh, (double)bestScore * 0.35);

    double wSum = 0.0;
    double sSum = 0.0;
    for (int q = -8; q <= 8; ++q) {
      const double st = centerStep + q * 0.25;
      if (st < 0.0 || st > (double)steps) continue;
      const double frac = st * invSteps;
      const double fx = nearU + segDx * frac + px * bestPerp;
      const double fy = nearV + segDy * frac + py * bestPerp;
      if (fx < 1.0 || fx >= uwW - 2.0 || fy < 1.0 || fy >= uwH - 2.0) continue;
      const double sc = useFullResLuma
          ? sampleLumaBilinear(uw, fx, fy)
          : sampleLaserScoreFloat(uw, fx, fy, mode);
      const double w = sc > floorVal ? (sc - floorVal) : 0.0;
      wSum += w;
      sSum += w * st;
    }
    if (wSum <= 1e-6) continue;
    const double subStep = sSum / wSum;
    const double uUw = nearU + segDx * (subStep * invSteps) + px * bestPerp;
    const double vUw = nearV + segDy * (subStep * invSteps) + py * bestPerp;

    double nxUw = 0.0, nyUw = 0.0;
    undistortPixel(uUw, vUw, uwCam, nxUw, nyUw);
    const double rUwX = tWU[0] * nxUw + tWU[1] * nyUw + tWU[2];
    const double rUwY = tWU[4] * nxUw + tWU[5] * nyUw + tWU[6];
    const double rUwZ = tWU[8] * nxUw + tWU[9] * nyUw + tWU[10];

    double tx = 0.0, ty = 0.0, tz = 0.0;
    const double missM = triangulateTwoRays(dxW, dyW, 1.0, cUwX, cUwY, cUwZ, rUwX, rUwY, rUwZ, tx, ty, tz);
    if (!std::isfinite(missM) || missM > MAX_RAY_MISS_M) continue;
    if (!std::isfinite(tz) || tz < zMinM || tz > zMaxM) continue;

    outPts[outN * 3] = (float)(tx * 1000.0);
    outPts[outN * 3 + 1] = (float)(ty * 1000.0);
    outPts[outN * 3 + 2] = (float)(tz * 1000.0);
    outIdx[outN] = i;
    outN++;
  }

  // 5-point ray-preserving 1D depth median filter along contiguous Wide stripe pixels:
  // kills isolated 1-2 px Ultrawide disparity spikes (+-14 mm) while preserving sharp step edges.
  if (outN >= 5) {
    std::vector<float> medZ((size_t)outN);
    for (int k = 0; k < outN; ++k) {
      const int ik = outIdx[k];
      const float uk = widePx[ik * 2];
      const float vk = widePx[ik * 2 + 1];
      float win[5];
      int wn = 0;
      for (int d = -2; d <= 2; ++d) {
        const int j = k + d;
        if (j < 0 || j >= outN) continue;
        const int ij = outIdx[j];
        const float du = widePx[ij * 2] - uk;
        const float dv = widePx[ij * 2 + 1] - vk;
        if (du * du + dv * dv <= 100.0f) {  // within 10 px along contiguous stripe
          win[wn++] = outPts[j * 3 + 2];
        }
      }
      if (wn >= 3) {
        std::sort(win, win + wn);
        medZ[k] = win[wn / 2];
      } else {
        medZ[k] = outPts[k * 3 + 2];
      }
    }
    for (int k = 0; k < outN; ++k) {
      const float oldZ = outPts[k * 3 + 2];
      const float newZ = medZ[k];
      if (oldZ > 1.0f && std::fabs(newZ - oldZ) > 0.1f) {
        const float scale = newZ / oldZ;
        outPts[k * 3] *= scale;
        outPts[k * 3 + 1] *= scale;
        outPts[k * 3 + 2] = newZ;
      }
    }
  }

  if (outN > 0) {
    env->SetFloatArrayRegion(outPtsMmJ, 0, outN * 3, outPts.data());
    if (wantIdx) {
      env->SetIntArrayRegion(outWideIdxJ, 0, outN, outIdx.data());
    }
  }
  return outN;
}
