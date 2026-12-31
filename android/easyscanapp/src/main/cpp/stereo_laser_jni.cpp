#ifndef STEREO_LASER_HOST_TEST
#include <android/log.h>
#include <dlfcn.h>
#include <jni.h>
#include "vk_compute_hub.h"
#endif

#include "rust_wide_yuv_cache.h"
#include "high_res_laser_pool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace stereo_laser {

constexpr int MODE_RED = 0;
constexpr int MODE_GREEN = 1;
constexpr int MODE_AUTO = 2;

constexpr double MAX_RAY_MISS_M = 0.004;
constexpr int MIN_UW_PEAK_SCORE = 28;
constexpr int MIN_UW_CONTRAST = 16;
constexpr float MAX_SHOULDER_RATIO = 0.78f;
constexpr int EPIPOLAR_POLYLINE_SEGS = 8;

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

// Exact 2D Newton-Raphson Brown-Conrady undistortion (converges to <1e-11 even on strong UW barrel distortion).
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

    const double drad_dr2 = cam.k1 + r2 * (2.0 * cam.k2 + 3.0 * cam.k3 * r2);
    const double j00 = radial + 2.0 * x * x * drad_dr2 + 2.0 * cam.p1 * y + 6.0 * cam.p2 * x;
    const double j01 = 2.0 * x * y * drad_dr2 + 2.0 * cam.p1 * x + 2.0 * cam.p2 * y;
    const double j11 = radial + 2.0 * y * y * drad_dr2 + 6.0 * cam.p1 * y + 2.0 * cam.p2 * x;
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

/// Projects Wide ray `(dxW, dyW, 1)` across `Z in [zMinM, zMaxM]` sampled uniformly in inverse
/// depth `1/Z` through full Brown-Conrady `(k1, k2, p1, p2, k3)` distortion onto UW pixels.
/// Returns the number of valid knots (`>= 2` on success, `0` on failure).
inline int buildCurvedEpipolarPolyline(
    double dxW, double dyW, double zMinM, double zMaxM,
    const double *tUwW, const CamModel &uwCam,
    int knotSegs,
    double *outKnotU, double *outKnotV, double *outCumLen) {
  if (knotSegs < 1 || !std::isfinite(zMinM) || !std::isfinite(zMaxM) ||
      zMinM <= 1e-3 || zMaxM <= zMinM) {
    return 0;
  }
  const double invZNear = 1.0 / zMinM;
  const double invZFar = 1.0 / zMaxM;
  const double invZStep = (invZFar - invZNear) / static_cast<double>(knotSegs);
  int count = 0;
  for (int k = 0; k <= knotSegs; ++k) {
    const double invZ = invZNear + k * invZStep;
    if (invZ <= 1e-6) continue;
    const double zM = 1.0 / invZ;
    double u = 0.0, v = 0.0;
    if (!projectWideRayPointToUw(dxW, dyW, zM, tUwW, uwCam, u, v)) {
      if (count >= 2) break;
      count = 0;
      continue;
    }
    if (count == 0) {
      outKnotU[0] = u;
      outKnotV[0] = v;
      outCumLen[0] = 0.0;
      count = 1;
    } else {
      const double du = u - outKnotU[count - 1];
      const double dv = v - outKnotV[count - 1];
      const double dl = std::sqrt(du * du + dv * dv);
      if (!std::isfinite(dl)) return 0;
      outKnotU[count] = u;
      outKnotV[count] = v;
      outCumLen[count] = outCumLen[count - 1] + dl;
      count++;
    }
  }
  return (count >= 2) ? count : 0;
}

/// Evaluates position `(outU, outV)` and local unit tangent `(outTx, outTy)` at arc length `sArc`
/// along a curved epipolar polyline (smoothly extrapolating endpoint tangents outside `[0, totalLen]`).
inline void evalPolylineAtArc(
    double sArc,
    const double *knotU, const double *knotV, const double *cumLen, int nKnots,
    double &outU, double &outV, double &outTx, double &outTy,
    int *segHint = nullptr) {
  const int lastSeg = nKnots - 2;
  int seg = 0;
  if (sArc <= 0.0) {
    seg = 0;
  } else if (sArc >= cumLen[nKnots - 1]) {
    seg = lastSeg;
  } else if (segHint && *segHint >= 0 && *segHint <= lastSeg && cumLen[*segHint] <= sArc) {
    seg = *segHint;
    while (seg < lastSeg && cumLen[seg + 1] < sArc) ++seg;
    *segHint = seg;
  } else {
    int lo = 0, hi = lastSeg;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (cumLen[mid + 1] < sArc) lo = mid + 1;
      else hi = mid;
    }
    seg = lo;
    if (segHint) *segHint = seg;
  }

  double du = knotU[seg + 1] - knotU[seg];
  double dv = knotV[seg + 1] - knotV[seg];
  double segLen = cumLen[seg + 1] - cumLen[seg];
  if (segLen < 1e-9) {
    // Degenerate zero-length knot span: borrow tangent from nearest non-degenerate segment.
    for (int s = seg + 1; s <= lastSeg && segLen < 1e-9; ++s) {
      du = knotU[s + 1] - knotU[s];
      dv = knotV[s + 1] - knotV[s];
      segLen = cumLen[s + 1] - cumLen[s];
    }
    for (int s = seg - 1; s >= 0 && segLen < 1e-9; --s) {
      du = knotU[s + 1] - knotU[s];
      dv = knotV[s + 1] - knotV[s];
      segLen = cumLen[s + 1] - cumLen[s];
    }
  }
  const double invL = (segLen > 1e-9) ? (1.0 / segLen) : 0.0;
  outTx = du * invL;
  outTy = dv * invL;
  const double localDist = sArc - cumLen[seg];
  outU = knotU[seg] + outTx * localDist;
  outV = knotV[seg] + outTy * localDist;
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
    if (c > 0.0 && 510.0 * c >= 100.0 * mx &&
        (g == mx || (b == mx && 60.0 * (r - g) < -48.0 * c))) chromaScore = c;
  } else if (mode == MODE_AUTO) {
    if (c > 0.0 && 510.0 * c >= 100.0 * mx) {
      if (g == mx || (b == mx && 60.0 * (r - g) < -48.0 * c)) {
        chromaScore = c;
      } else if (r == mx && ((g >= b && 60.0 * (g - b) < 18.0 * c) ||
                             (g < b && (r >= 165.0 || 10.0 * (r - b) >= 3.0 * c)))) {
        chromaScore = c;
      }
    }
  } else {
    if (r == mx && c > 0.0 && 510.0 * c >= 100.0 * mx &&
        ((g >= b && 60.0 * (g - b) < 18.0 * c) ||
         (g < b && (r >= 165.0 || 10.0 * (r - b) >= 3.0 * c)))) {
      chromaScore = c;
    }
  }
  double whiteCoreBoost = 0.0;
  if (yv >= 215.0) {
    double bias = 0.0;
    bool satCore = false;
    if (mode == MODE_GREEN) {
      bias = std::max(0.0, g - std::max(r, b));
      satCore = (yv >= 242.0 && g >= 240.0 && g + 4.0 >= r && g + 4.0 >= b);
    } else if (mode == MODE_AUTO) {
      bias = std::max(0.0, std::max(r - std::max(g, b), g - std::max(r, b)));
      satCore = (yv >= 242.0 && ((r >= 240.0 && r + 4.0 >= g && r + 4.0 >= b) ||
                                 (g >= 240.0 && g + 4.0 >= r && g + 4.0 >= b)));
    } else {
      bias = std::max(0.0, r - std::max(g, b));
      satCore = (yv >= 242.0 && r >= 240.0 && r + 4.0 >= g && r + 4.0 >= b);
    }
    if (bias >= 8.0 || satCore) {
      whiteCoreBoost = std::max(0.0, yv - 160.0);
    }
  }
  return std::max(chromaScore, whiteCoreBoost);
}

struct FastLaserSample {
  int score;
  int chroma;
  int yv;
};

// Pure-integer fixed-point BT.601 laser score for the coarse epipolar scan (~5x faster than double+lround).
inline FastLaserSample sampleLaserFastFull(const UwFrameView &uw, double fx, double fy, int mode) {
  const int xi = (int)(fx + 0.5);
  const int yi = (int)(fy + 0.5);
  if (xi < 0 || xi >= uw.w || yi < 0 || yi >= uw.h) return {0, 0, 0};
  const int yIdx = yi * uw.yStride + xi;
  if (yIdx < 0 || yIdx >= uw.yLen) return {0, 0, 0};
  const int uvIdx = (yi >> 1) * uw.uvStride + (xi >> 1) * uw.uvPixStride;
  if (uvIdx < 0 || uvIdx >= uw.uLen || uvIdx >= uw.vLen) return {0, 0, 0};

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
      if (g == mx || (b == mx && 60 * (r - g) < -48 * c)) chromaScore = c;
    } else if (mode == MODE_AUTO) {
      if (g == mx || (b == mx && 60 * (r - g) < -48 * c)) {
        chromaScore = c;
      } else if (r == mx && ((g >= b && 60 * (g - b) < 18 * c) ||
                             (g < b && (r >= 165 || 10 * (r - b) >= 3 * c)))) {
        chromaScore = c;
      }
    } else {
      if (r == mx && ((g >= b && 60 * (g - b) < 18 * c) ||
                      (g < b && (r >= 165 || 10 * (r - b) >= 3 * c)))) {
        chromaScore = c;
      }
    }
  }
  int whiteCoreBoost = 0;
  if (yv >= 215) {
    int bias = 0;
    bool satCore = false;
    if (mode == MODE_GREEN) {
      const int rb = r > b ? r : b;
      bias = g > rb ? (g - rb) : 0;
      satCore = (yv >= 242 && g >= 240 && g + 4 >= r && g + 4 >= b);
    } else if (mode == MODE_AUTO) {
      const int gb = g > b ? g : b;
      const int rb = r > b ? r : b;
      const int b1 = r > gb ? (r - gb) : 0;
      const int b2 = g > rb ? (g - rb) : 0;
      bias = b1 > b2 ? b1 : b2;
      satCore = (yv >= 242 && ((r >= 240 && r + 4 >= g && r + 4 >= b) ||
                               (g >= 240 && g + 4 >= r && g + 4 >= b)));
    } else {
      const int gb = g > b ? g : b;
      bias = r > gb ? (r - gb) : 0;
      satCore = (yv >= 242 && r >= 240 && r + 4 >= g && r + 4 >= b);
    }
    if (bias >= 8 || satCore) {
      whiteCoreBoost = yv - 160;
    }
  }
  const int sc = chromaScore > whiteCoreBoost ? chromaScore : whiteCoreBoost;
  return {sc > 255 ? 255 : sc, chromaScore > 255 ? 255 : chromaScore, yv};
}

inline int sampleLaserScoreFast(const UwFrameView &uw, double fx, double fy, int mode) {
  return sampleLaserFastFull(uw, fx, fy, mode).score;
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

inline void compensateSyncTransformSe3(
    const double *tUwW, double dtSec,
    const double *omegaW, const double *velW,
    double *out16) {
  if (!std::isfinite(dtSec) || std::fabs(dtSec) < 1e-6 || std::fabs(dtSec) > 0.05) {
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

inline void invertSe3(const double *m, double *inv) {
  inv[0] = m[0]; inv[1] = m[4]; inv[2]  = m[8];
  inv[4] = m[1]; inv[5] = m[5]; inv[6]  = m[9];
  inv[8] = m[2]; inv[9] = m[6]; inv[10] = m[10];
  const double tx = m[3], ty = m[7], tz = m[11];
  inv[3]  = -(inv[0] * tx + inv[1] * ty + inv[2]  * tz);
  inv[7]  = -(inv[4] * tx + inv[5] * ty + inv[6]  * tz);
  inv[11] = -(inv[8] * tx + inv[9] * ty + inv[10] * tz);
  inv[12] = 0.0; inv[13] = 0.0; inv[14] = 0.0; inv[15] = 1.0;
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

struct EpipolarScratch {
  std::vector<int> scores;
  std::vector<int> perps;
  std::vector<int> chromas;
  std::vector<int> lumas;
  std::vector<int> lumaPerps;
  std::vector<uint8_t> bracketedCore;
  std::vector<double> stepU;
  std::vector<double> stepV;
  std::vector<double> stepPx;
  std::vector<double> stepPy;

  void ensure(size_t n) {
    if (scores.size() < n) {
      scores.resize(n);
      perps.resize(n);
      chromas.resize(n);
      lumas.resize(n);
      lumaPerps.resize(n);
      bracketedCore.resize(n);
      stepU.resize(n);
      stepV.resize(n);
      stepPx.resize(n);
      stepPy.resize(n);
    }
  }
};

/// Searches along the TRUE curved distorted epipolar polyline across UW barrel distortion at
/// full native resolution `uw.w x uw.h` (including 1920x1440), refining the peak sub-pixel along
/// the exact curve tangent.
inline bool locateUwLaserPeak(
    double dxW, double dyW, double zMinM, double zMaxM,
    const double *tUwW, const CamModel &uwCam,
    const UwFrameView &uw, int mode,
    double &outUUw, double &outVUw) {
  double knotU[EPIPOLAR_POLYLINE_SEGS + 1];
  double knotV[EPIPOLAR_POLYLINE_SEGS + 1];
  double cumLen[EPIPOLAR_POLYLINE_SEGS + 1];
  const int nKnots = buildCurvedEpipolarPolyline(
      dxW, dyW, zMinM, zMaxM, tUwW, uwCam, EPIPOLAR_POLYLINE_SEGS, knotU, knotV, cumLen);
  if (nKnots < 2) return false;

  const double totalLen = cumLen[nKnots - 1];
  const int maxCurveLen = std::clamp(uw.w / 2, 640, 960);
  if (!std::isfinite(totalLen) || totalLen < 0.5 || totalLen > static_cast<double>(maxCurveLen)) {
    return false;
  }

  const int steps = std::clamp(static_cast<int>(std::lround(totalLen)), 4, maxCurveLen);
  const double stepLen = totalLen / static_cast<double>(steps);
  const bool unitSteps = (totalLen >= 3.5);
  const double uwScale = std::max(1.0, static_cast<double>(uw.w) / 960.0);

  thread_local EpipolarScratch scratch;
  scratch.ensure(static_cast<size_t>(steps) + 2u);
  int *scores = scratch.scores.data();
  int *perps = scratch.perps.data();
  int *chromas = scratch.chromas.data();
  int *lumas = scratch.lumas.data();
  int *lumaPerps = scratch.lumaPerps.data();
  uint8_t *bracketedCore = scratch.bracketedCore.data();
  double *stepU = scratch.stepU.data();
  double *stepV = scratch.stepV.data();
  double *stepPx = scratch.stepPx.data();
  double *stepPy = scratch.stepPy.data();

  int segHint = 0;
  for (int s = 0; s <= steps; ++s) {
    const double arc = static_cast<double>(s) * stepLen;
    double bx = 0.0, by = 0.0, tx = 0.0, ty = 0.0;
    evalPolylineAtArc(arc, knotU, knotV, cumLen, nKnots, bx, by, tx, ty, &segHint);
    const double px = -ty;
    const double py = tx;
    stepU[s] = bx;
    stepV[s] = by;
    stepPx[s] = px;
    stepPy[s] = py;

    int localBest = 0;
    int localP = 0;
    int localChroma = 0;
    int localY = 0;
    int localYP = 0;
    for (int po = -1; po <= 1; ++po) {
      const double fx = bx + px * po;
      const double fy = by + py * po;
      if (fx < 1.0 || fx >= uw.w - 2.0 || fy < 1.0 || fy >= uw.h - 2.0) continue;
      const FastLaserSample smp = sampleLaserFastFull(uw, fx, fy, mode);
      if (smp.score > localBest) {
        localBest = smp.score;
        localP = po;
      }
      if (smp.chroma > localChroma) localChroma = smp.chroma;
      if (smp.yv > localY) {
        localY = smp.yv;
        localYP = po;
      }
    }
    scores[s] = localBest;
    perps[s] = localP;
    chromas[s] = localChroma;
    lumas[s] = localY;
    lumaPerps[s] = localYP;
    bracketedCore[s] = 0u;
  }

  // Chroma-bracketed white-hot laser core boost following the curved epipolar polyline
  // (scales span proportionally at 1920x1440 UW so close-range saturated beams center accurately).
  const int maxCoreSpan = std::clamp(static_cast<int>(std::lround(18.0 * uwScale)), 18, 36);
  const int minBridge = std::max(4, static_cast<int>(std::lround(4.0 * uwScale)));
  for (int s = 0; s <= steps; ++s) {
    if (lumas[s] < 215) continue;
    const double sArc = static_cast<double>(s) * stepLen;
    const int lp = lumaPerps[s];
    int dLeft = 0;
    for (int d = 1; d <= maxCoreSpan; ++d) {
      if (unitSteps && s - d >= 0) {
        if (chromas[s - d] >= MIN_UW_PEAK_SCORE) { dLeft = d; break; }
        if (d > minBridge && lumas[s - d] < 175) break;
      } else {
        double lx = 0.0, ly = 0.0, ltx = 0.0, lty = 0.0;
        evalPolylineAtArc(sArc - static_cast<double>(d), knotU, knotV, cumLen, nKnots, lx, ly, ltx, lty);
        lx += -lty * lp;
        ly += ltx * lp;
        if (lx < 1.0 || lx >= uw.w - 2.0 || ly < 1.0 || ly >= uw.h - 2.0) break;
        const FastLaserSample ls = sampleLaserFastFull(uw, lx, ly, mode);
        if (ls.chroma >= MIN_UW_PEAK_SCORE) { dLeft = d; break; }
        if (d > minBridge && ls.yv < 175) break;
      }
    }
    if (dLeft == 0) continue;
    bool hasRightChroma = false;
    const int maxRight = std::max(minBridge, maxCoreSpan + 1 - dLeft);
    for (int d = 1; d <= maxRight; ++d) {
      if (unitSteps && s + d <= steps) {
        if (chromas[s + d] >= MIN_UW_PEAK_SCORE) { hasRightChroma = true; break; }
        if (d > minBridge && lumas[s + d] < 175) break;
      } else {
        double rx = 0.0, ry = 0.0, rtx = 0.0, rty = 0.0;
        evalPolylineAtArc(sArc + static_cast<double>(d), knotU, knotV, cumLen, nKnots, rx, ry, rtx, rty);
        rx += -rty * lp;
        ry += rtx * lp;
        if (rx < 1.0 || rx >= uw.w - 2.0 || ry < 1.0 || ry >= uw.h - 2.0) break;
        const FastLaserSample rs = sampleLaserFastFull(uw, rx, ry, mode);
        if (rs.chroma >= MIN_UW_PEAK_SCORE) { hasRightChroma = true; break; }
        if (d > minBridge && rs.yv < 175) break;
      }
    }
    if (!hasRightChroma) continue;
    const int coreScore = 255 + (lumas[s] - 215);
    if (coreScore > scores[s]) {
      scores[s] = coreScore;
      perps[s] = lp;
    }
    bracketedCore[s] = 1u;
  }

  int bestScore = 0;
  int bestStep = -1;
  for (int s = 0; s <= steps; ++s) {
    if (scores[s] > bestScore) {
      bestScore = scores[s];
      bestStep = s;
    }
  }
  if (bestStep < 0 || bestScore < MIN_UW_PEAK_SCORE) return false;

  // Center on flat-top plateau midpoint (critical for saturated white cores).
  const bool isBracketedWhiteCore = (bracketedCore[bestStep] != 0u);
  int pLo = bestStep, pHi = bestStep;
  while (pLo > 0 && scores[pLo - 1] >= bestScore - 2) --pLo;
  while (pHi < steps && scores[pHi + 1] >= bestScore - 2) ++pHi;
  const double centerStep = 0.5 * static_cast<double>(pLo + pHi);
  const int bestPerp = perps[(pLo + pHi) / 2];

  int coreLo = pLo, coreHi = pHi;
  if (isBracketedWhiteCore) {
    while (coreLo > 0 && bracketedCore[coreLo - 1] != 0u) --coreLo;
    while (coreHi < steps && bracketedCore[coreHi + 1] != 0u) ++coreHi;
  }

  const int coreHalf = (coreHi - coreLo + 1) / 2;
  const int shOff = isBracketedWhiteCore
      ? std::max(4, std::min(static_cast<int>(std::lround(36.0 * uwScale)),
                             std::max(steps / 3, coreHalf + static_cast<int>(std::lround(12.0 * uwScale)))))
      : std::max(4, std::min(static_cast<int>(std::lround(12.0 * uwScale)),
                             std::max(steps / 3, coreHalf + static_cast<int>(std::lround(4.0 * uwScale)))));
  const int outerDelta = std::max(10, static_cast<int>(std::lround(10.0 * uwScale)));
  const double centerArc = centerStep * stepLen;
  const int centerIdx = std::clamp(static_cast<int>(std::lround(centerStep)), 0, steps);

  auto evalWithPerpAtArc = [&](double arc, double &ox, double &oy) {
    double cu = 0.0, cv = 0.0, ctx = 0.0, cty = 0.0;
    evalPolylineAtArc(arc, knotU, knotV, cumLen, nKnots, cu, cv, ctx, cty);
    ox = cu - cty * bestPerp;
    oy = cv + ctx * bestPerp;
  };

  auto sampleShoulderAt = [&](int dir, int off) -> int {
    const int idx = centerIdx + dir * off;
    if (unitSteps && idx >= 0 && idx <= steps) {
      return scores[idx];
    }
    double sx = 0.0, sy = 0.0;
    evalWithPerpAtArc(centerArc + static_cast<double>(dir * off), sx, sy);
    if (sx >= 1.0 && sx < uw.w - 2.0 && sy >= 1.0 && sy < uw.h - 2.0) {
      return sampleLaserScoreFast(uw, sx, sy, mode);
    }
    return 0;
  };
  int leftSh = sampleShoulderAt(-1, shOff);
  int rightSh = sampleShoulderAt(+1, shOff);
  if (isBracketedWhiteCore) {
    const int outerOff = shOff + outerDelta;
    leftSh = std::min(leftSh, sampleShoulderAt(-1, outerOff));
    rightSh = std::min(rightSh, sampleShoulderAt(+1, outerOff));
  }
  const int maxSh = std::max(leftSh, rightSh);
  if (bestScore - maxSh < MIN_UW_CONTRAST || maxSh > (int)((float)bestScore * MAX_SHOULDER_RATIO)) {
    return false;
  }

  auto sampleLumaAtOffset = [&](double arcOff) -> double {
    double lx = 0.0, ly = 0.0;
    evalWithPerpAtArc(centerArc + arcOff, lx, ly);
    return sampleLumaBilinear(uw, lx, ly);
  };
  const double peakY = sampleLumaAtOffset(0.0);
  const double shArcOff = static_cast<double>(shOff) * (unitSteps ? stepLen : 1.0);
  const double outerArcOff = static_cast<double>(shOff + outerDelta) * (unitSteps ? stepLen : 1.0);
  const double leftY = isBracketedWhiteCore
      ? std::min(sampleLumaAtOffset(-shArcOff), sampleLumaAtOffset(-outerArcOff))
      : sampleLumaAtOffset(-shArcOff);
  const double rightY = isBracketedWhiteCore
      ? std::min(sampleLumaAtOffset(+shArcOff), sampleLumaAtOffset(+outerArcOff))
      : sampleLumaAtOffset(+shArcOff);
  const double shoulderY = std::max(leftY, rightY);
  const double lumaRise = peakY - shoulderY;
  // Keep real laser cores consistently on full-res luma Y so pixels do not toggle between
  // 1x1 Y and 2x2 subsampled chroma across the stripe.
  const bool useFullResLuma = (lumaRise >= 12.0) || (isBracketedWhiteCore && lumaRise >= 4.0);

  double subStep = centerStep;
  if (isBracketedWhiteCore && !useFullResLuma) {
    subStep = 0.5 * static_cast<double>(coreLo + coreHi);
  } else {
    const double floorVal = useFullResLuma
        ? (shoulderY + lumaRise * (isBracketedWhiteCore ? 0.55 : 0.25))
        : std::max((double)maxSh, (double)bestScore * 0.35);
    const double halfWinSteps = isBracketedWhiteCore
        ? std::clamp(0.5 * static_cast<double>(coreHi - coreLo) + 4.0 * uwScale,
                     3.0, 18.0 * uwScale)
        : std::clamp(2.0 * uwScale, 2.0, 5.0);
    const int qMax = std::clamp(static_cast<int>(std::lround(halfWinSteps * 4.0)), 8, 144);

    double wSum = 0.0;
    double sSum = 0.0;
    auto accumAtQ = [&](int q) -> bool {
      const double st = centerStep + q * 0.25;
      if (st < 0.0 || st > static_cast<double>(steps)) return false;
      double fx = 0.0, fy = 0.0;
      evalWithPerpAtArc(st * stepLen, fx, fy);
      if (fx < 1.0 || fx >= uw.w - 2.0 || fy < 1.0 || fy >= uw.h - 2.0) return false;
      const double sc = useFullResLuma
          ? sampleLumaBilinear(uw, fx, fy)
          : sampleLaserScoreFloat(uw, fx, fy, mode);
      const double w = sc - floorVal;
      if (w <= 0.0) return false;
      wSum += w;
      sSum += w * st;
      return true;
    };
    accumAtQ(0);
    for (int q = -1; q >= -qMax; --q) {
      if (!accumAtQ(q) && wSum > 0.0) break;
    }
    for (int q = 1; q <= qMax; ++q) {
      if (!accumAtQ(q) && wSum > 0.0) break;
    }
    if (wSum <= 1e-6) return false;
    subStep = sSum / wSum;
  }

  evalWithPerpAtArc(subStep * stepLen, outUUw, outVUw);
  return std::isfinite(outUUw) && std::isfinite(outVUw);
}

struct TriangulateContext {
  const float *widePx = nullptr;
  int wideCount = 0;
  CamModel wideCam;
  CamModel uwCam;
  UwFrameView uw{};
  double tUwW[16] = {};
  double tWU[16] = {};
  int mode = MODE_RED;
  double zMinM = 0.10;
  double zMaxM = 1.50;
  bool hasDiffRs = false;
  double wideSkewSec = 0.0;
  double uwSkewSec = 0.0;
  double omegaW[3] = {0.0, 0.0, 0.0};
  double velW[3] = {0.0, 0.0, 0.0};
  uint8_t *rawValid = nullptr;
  float *rawPtsMm = nullptr;
};

inline void processRayRange(const TriangulateContext &ctx, int beginIdx, int endIdx) {
  for (int i = beginIdx; i < endIdx; ++i) {
    ctx.rawValid[i] = 0u;
    const double uW = static_cast<double>(ctx.widePx[i * 2]);
    const double vW = static_cast<double>(ctx.widePx[i * 2 + 1]);
    if (!std::isfinite(uW) || !std::isfinite(vW)) continue;

    double dxW = 0.0, dyW = 0.0;
    undistortPixel(uW, vW, ctx.wideCam, dxW, dyW);

    const double *tWUPtr = ctx.tWU;
    double tUwWRow[16], tWURow[16];
    double uUw = 0.0, vUw = 0.0;

    if (ctx.hasDiffRs) {
      double nearU0 = 0.0, nearV0 = 0.0, farU0 = 0.0, farV0 = 0.0;
      const double zMidM = 2.0 / (1.0 / ctx.zMinM + 1.0 / ctx.zMaxM);
      double vUwInit = 0.5 * static_cast<double>(ctx.uw.h - 1);
      if (projectWideRayPointToUw(dxW, dyW, ctx.zMinM, ctx.tUwW, ctx.uwCam, nearU0, nearV0) &&
          projectWideRayPointToUw(dxW, dyW, ctx.zMaxM, ctx.tUwW, ctx.uwCam, farU0, farV0)) {
        vUwInit = std::clamp(0.5 * (nearV0 + farV0), 0.0, static_cast<double>(ctx.uw.h - 1));
      } else if (projectWideRayPointToUw(dxW, dyW, zMidM, ctx.tUwW, ctx.uwCam, nearU0, nearV0)) {
        vUwInit = std::clamp(nearV0, 0.0, static_cast<double>(ctx.uw.h - 1));
      } else {
        continue;
      }
      const double dtRow0 = (vUwInit / static_cast<double>(ctx.uw.h) - 0.5) * ctx.uwSkewSec -
                            (vW / static_cast<double>(ctx.wideCam.h) - 0.5) * ctx.wideSkewSec;
      compensateSyncTransformSe3(ctx.tUwW, dtRow0, ctx.omegaW, ctx.velW, tUwWRow);
      if (!locateUwLaserPeak(dxW, dyW, ctx.zMinM, ctx.zMaxM, tUwWRow, ctx.uwCam, ctx.uw, ctx.mode, uUw, vUw)) {
        continue;
      }
      double dtRow = (std::clamp(vUw, 0.0, static_cast<double>(ctx.uw.h - 1)) / static_cast<double>(ctx.uw.h) - 0.5) * ctx.uwSkewSec -
                     (vW / static_cast<double>(ctx.wideCam.h) - 0.5) * ctx.wideSkewSec;
      if (std::fabs(dtRow - dtRow0) > 1e-4) {
        compensateSyncTransformSe3(ctx.tUwW, dtRow, ctx.omegaW, ctx.velW, tUwWRow);
        double uRef = uUw, vRef = vUw;
        if (locateUwLaserPeak(dxW, dyW, ctx.zMinM, ctx.zMaxM, tUwWRow, ctx.uwCam, ctx.uw, ctx.mode, uRef, vRef)) {
          uUw = uRef;
          vUw = vRef;
          dtRow = (std::clamp(vUw, 0.0, static_cast<double>(ctx.uw.h - 1)) / static_cast<double>(ctx.uw.h) - 0.5) * ctx.uwSkewSec -
                  (vW / static_cast<double>(ctx.wideCam.h) - 0.5) * ctx.wideSkewSec;
          compensateSyncTransformSe3(ctx.tUwW, dtRow, ctx.omegaW, ctx.velW, tUwWRow);
        }
      } else if (std::fabs(dtRow - dtRow0) > 1e-6) {
        compensateSyncTransformSe3(ctx.tUwW, dtRow, ctx.omegaW, ctx.velW, tUwWRow);
      }
      invertSe3(tUwWRow, tWURow);
      tWUPtr = tWURow;
    } else {
      if (!locateUwLaserPeak(dxW, dyW, ctx.zMinM, ctx.zMaxM, ctx.tUwW, ctx.uwCam, ctx.uw, ctx.mode, uUw, vUw)) {
        continue;
      }
    }

    double nxUw = 0.0, nyUw = 0.0;
    undistortPixel(uUw, vUw, ctx.uwCam, nxUw, nyUw);
    const double cUwX = tWUPtr[3];
    const double cUwY = tWUPtr[7];
    const double cUwZ = tWUPtr[11];
    const double rUwX = tWUPtr[0] * nxUw + tWUPtr[1] * nyUw + tWUPtr[2];
    const double rUwY = tWUPtr[4] * nxUw + tWUPtr[5] * nyUw + tWUPtr[6];
    const double rUwZ = tWUPtr[8] * nxUw + tWUPtr[9] * nyUw + tWUPtr[10];

    double tx = 0.0, ty = 0.0, tz = 0.0;
    const double missM = triangulateTwoRays(dxW, dyW, 1.0, cUwX, cUwY, cUwZ, rUwX, rUwY, rUwZ, tx, ty, tz);
    if (!std::isfinite(missM) || missM > MAX_RAY_MISS_M) continue;
    if (!std::isfinite(tz) || tz < ctx.zMinM || tz > ctx.zMaxM) continue;

    ctx.rawPtsMm[i * 3 + 0] = static_cast<float>(tx * 1000.0);
    ctx.rawPtsMm[i * 3 + 1] = static_cast<float>(ty * 1000.0);
    ctx.rawPtsMm[i * 3 + 2] = static_cast<float>(tz * 1000.0);
    ctx.rawValid[i] = 1u;
  }
}

/// Core triangulation + 5-point contiguous-stripe depth median filter (shared by JNI and host tests).
inline int triangulateBatch(
    TriangulateContext &ctx,
    bool allowParallel,
    std::vector<float> &outPts,
    std::vector<int32_t> &outIdx) {
  if (ctx.wideCount <= 0) return 0;
  std::vector<uint8_t> rawValid(static_cast<size_t>(ctx.wideCount), 0u);
  std::vector<float> rawPts(static_cast<size_t>(ctx.wideCount) * 3u, 0.0f);
  ctx.rawValid = rawValid.data();
  ctx.rawPtsMm = rawPts.data();

  (void)allowParallel;
  processRayRange(ctx, 0, ctx.wideCount);

  outPts.resize(static_cast<size_t>(ctx.wideCount) * 3u);
  outIdx.resize(static_cast<size_t>(ctx.wideCount));
  int outN = 0;
  for (int i = 0; i < ctx.wideCount; ++i) {
    if (!rawValid[static_cast<size_t>(i)]) continue;
    outPts[static_cast<size_t>(outN) * 3u + 0u] = rawPts[static_cast<size_t>(i) * 3u + 0u];
    outPts[static_cast<size_t>(outN) * 3u + 1u] = rawPts[static_cast<size_t>(i) * 3u + 1u];
    outPts[static_cast<size_t>(outN) * 3u + 2u] = rawPts[static_cast<size_t>(i) * 3u + 2u];
    outIdx[static_cast<size_t>(outN)] = i;
    ++outN;
  }

  // 5-point ray-preserving 1D depth median filter along contiguous Wide stripe pixels:
  // kills isolated 1-2 px Ultrawide disparity spikes while preserving sharp step edges.
  if (outN >= 5) {
    std::vector<float> medZ(static_cast<size_t>(outN));
    for (int k = 0; k < outN; ++k) {
      const int ik = outIdx[static_cast<size_t>(k)];
      const float uk = ctx.widePx[ik * 2];
      const float vk = ctx.widePx[ik * 2 + 1];
      float win[5];
      int wn = 0;
      for (int d = -2; d <= 2; ++d) {
        const int j = k + d;
        if (j < 0 || j >= outN) continue;
        const int ij = outIdx[static_cast<size_t>(j)];
        const float du = ctx.widePx[ij * 2] - uk;
        const float dv = ctx.widePx[ij * 2 + 1] - vk;
        if (du * du + dv * dv <= 100.0f) {  // within 10 px along contiguous stripe
          win[wn++] = outPts[static_cast<size_t>(j) * 3u + 2u];
        }
      }
      if (wn >= 3) {
        std::sort(win, win + wn);
        medZ[static_cast<size_t>(k)] = win[wn / 2];
      } else {
        medZ[static_cast<size_t>(k)] = outPts[static_cast<size_t>(k) * 3u + 2u];
      }
    }
    for (int k = 0; k < outN; ++k) {
      const float oldZ = outPts[static_cast<size_t>(k) * 3u + 2u];
      const float newZ = medZ[static_cast<size_t>(k)];
      if (oldZ > 1.0f && std::fabs(newZ - oldZ) > 0.1f) {
        const float scale = newZ / oldZ;
        outPts[static_cast<size_t>(k) * 3u + 0u] *= scale;
        outPts[static_cast<size_t>(k) * 3u + 1u] *= scale;
        outPts[static_cast<size_t>(k) * 3u + 2u] = newZ;
      }
    }
  }
  return outN;
}

}  // namespace stereo_laser

#ifndef STEREO_LASER_HOST_TEST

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
  if (uwYStride <= 0 || uwUvStride <= 0 || uwUvPixStride <= 0 ||
      !std::isfinite(zMinM) || !std::isfinite(zMaxM) || zMinM <= 0.01 || zMaxM <= zMinM) {
    return 0;
  }
  const jsize widePxLen = env->GetArrayLength(widePxJ);
  if (wideOffset < 0 || wideOffset + wideCount * 2 > widePxLen) return 0;
  const jsize wideCamLen = env->GetArrayLength(wideCam11J);
  if (wideCamLen < 11 || env->GetArrayLength(uwCam11J) < 11) return 0;
  if (env->GetArrayLength(tUwFromWide16J) < 16 || env->GetArrayLength(tWideFromUw16J) < 16) return 0;
  if (env->GetArrayLength(outPtsMmJ) < wideCount * 3) return 0;
  const bool wantIdx = (outWideIdxJ != nullptr && env->GetArrayLength(outWideIdxJ) >= wideCount);

  double wCamArr[19] = {0.0};
  double uCamArr[11];
  stereo_laser::TriangulateContext ctx;
  const jsize wideCopyLen = wideCamLen >= 19 ? 19 : 11;
  env->GetDoubleArrayRegion(wideCam11J, 0, wideCopyLen, wCamArr);
  env->GetDoubleArrayRegion(uwCam11J, 0, 11, uCamArr);
  env->GetDoubleArrayRegion(tUwFromWide16J, 0, 16, ctx.tUwW);
  env->GetDoubleArrayRegion(tWideFromUw16J, 0, 16, ctx.tWU);
  if (env->ExceptionCheck()) return 0;

  ctx.wideCam.load(wCamArr);
  ctx.uwCam.load(uCamArr);
  if (ctx.wideCam.fx <= 10.0 || ctx.uwCam.fx <= 10.0 || uwW < 4 || uwH < 4) return 0;

  // Optional differential Wide<->UW rolling-shutter parameters packed in wideCam11[11..18]:
  // [wideSkewSec, uwSkewSec, wx, wy, wz, vx, vy, vz].
  if (wideCopyLen >= 19) {
    ctx.wideSkewSec = wCamArr[11];
    ctx.uwSkewSec = wCamArr[12];
    ctx.omegaW[0] = wCamArr[13]; ctx.omegaW[1] = wCamArr[14]; ctx.omegaW[2] = wCamArr[15];
    ctx.velW[0] = wCamArr[16]; ctx.velW[1] = wCamArr[17]; ctx.velW[2] = wCamArr[18];
    const bool allFin = std::isfinite(ctx.wideSkewSec) && std::isfinite(ctx.uwSkewSec) &&
        std::isfinite(ctx.omegaW[0]) && std::isfinite(ctx.omegaW[1]) && std::isfinite(ctx.omegaW[2]) &&
        std::isfinite(ctx.velW[0]) && std::isfinite(ctx.velW[1]) && std::isfinite(ctx.velW[2]);
    const bool skewOk = (std::fabs(ctx.wideSkewSec) >= 1e-4 || std::fabs(ctx.uwSkewSec) >= 1e-4) &&
        std::fabs(ctx.wideSkewSec) <= 0.05 && std::fabs(ctx.uwSkewSec) <= 0.05;
    const bool twistNonZero =
        (ctx.omegaW[0] * ctx.omegaW[0] + ctx.omegaW[1] * ctx.omegaW[1] + ctx.omegaW[2] * ctx.omegaW[2] > 1e-8) ||
        (ctx.velW[0] * ctx.velW[0] + ctx.velW[1] * ctx.velW[1] + ctx.velW[2] * ctx.velW[2] > 1e-8);
    ctx.hasDiffRs = allFin && skewOk && twistNonZero && ctx.wideCam.h > 1 && uwH > 1;
  }

  std::vector<float> widePx(static_cast<size_t>(wideCount) * 2u);
  env->GetFloatArrayRegion(widePxJ, wideOffset, wideCount * 2, widePx.data());
  if (env->ExceptionCheck()) return 0;

  const jsize yLen = env->GetArrayLength(uwYJ);
  const jsize uLen = env->GetArrayLength(uwUJ);
  const jsize vLen = env->GetArrayLength(uwVJ);
  if (yLen <= 0 || uLen <= 0 || vLen <= 0) return 0;

  // Copy into thread-local reusable native buffers via GetByteArrayRegion instead of
  // GetByteArrayElements so ART's Concurrent Mark-Compact GC is never pinned or stalled.
  thread_local std::vector<uint8_t> yBuf, uBuf, vBuf;
  if (static_cast<jsize>(yBuf.size()) != yLen) yBuf.resize(static_cast<size_t>(yLen));
  if (static_cast<jsize>(uBuf.size()) != uLen) uBuf.resize(static_cast<size_t>(uLen));
  if (static_cast<jsize>(vBuf.size()) != vLen) vBuf.resize(static_cast<size_t>(vLen));
  env->GetByteArrayRegion(uwYJ, 0, yLen, reinterpret_cast<jbyte *>(yBuf.data()));
  env->GetByteArrayRegion(uwUJ, 0, uLen, reinterpret_cast<jbyte *>(uBuf.data()));
  env->GetByteArrayRegion(uwVJ, 0, vLen, reinterpret_cast<jbyte *>(vBuf.data()));
  if (env->ExceptionCheck()) return 0;

  ctx.widePx = widePx.data();
  ctx.wideCount = static_cast<int>(wideCount);
  ctx.uw = stereo_laser::UwFrameView{
      yBuf.data(),
      uBuf.data(),
      vBuf.data(),
      static_cast<int>(yLen), static_cast<int>(uLen), static_cast<int>(vLen),
      static_cast<int>(uwW), static_cast<int>(uwH),
      static_cast<int>(uwYStride), static_cast<int>(uwUvStride), static_cast<int>(uwUvPixStride),
  };
  ctx.mode = static_cast<int>(mode);
  ctx.zMinM = static_cast<double>(zMinM);
  ctx.zMaxM = static_cast<double>(zMaxM);

  std::vector<float> outPts;
  std::vector<int32_t> outIdx;
  const int outN = stereo_laser::triangulateBatch(ctx, /*allowParallel=*/true, outPts, outIdx);

  if (outN > 0) {
    env->SetFloatArrayRegion(outPtsMmJ, 0, outN * 3, outPts.data());
    if (wantIdx) {
      static_assert(sizeof(jint) == sizeof(int32_t), "jint must match int32_t");
      env->SetIntArrayRegion(outWideIdxJ, 0, outN, reinterpret_cast<const jint *>(outIdx.data()));
    }
  }
  return outN;
}

#endif  // STEREO_LASER_HOST_TEST

namespace laser_ridge_filter {

constexpr int MODE_RED = 0;
constexpr int MODE_GREEN = 1;
constexpr int MODE_AUTO = 2;

constexpr int RIDGE_PASS = 0;
constexpr int FAIL_EDGE = 1;
constexpr int FAIL_SAT_HALO = 2;
constexpr int FAIL_CORE = 3;
constexpr int FAIL_PEAK = 4;
constexpr int FAIL_SUB_INK = 5;
constexpr int FAIL_SHOULDER = 6;

constexpr int MIN_CORE_SAT = 52;
constexpr int MIN_HALO_SAT = 44;
constexpr int MIN_CORE_RESPONSE = 32;
constexpr int MIN_DOM_CHANNEL = 95;
constexpr int MIN_CHROMA_CONTRAST = 24;
constexpr int MIN_DOM_CONTRAST = 22;
constexpr float MAX_SHOULDER_RATIO = 0.60f;
constexpr uint8_t MIN_QUALITY_Q8 = 25u;

struct QualityYuvView {
  const uint8_t *y;
  const uint8_t *u;
  const uint8_t *v;
  int yLimit;
  int uLimit;
  int vLimit;
  int yRowBase;
  int uvRowBase;
  int width;
  int height;
  int yStride;
  int uvStride;
  int uvPixelStride;
};

struct RidgeYuvHybridView {
  const uint8_t *srcY = nullptr;
  const uint8_t *srcU = nullptr;
  const uint8_t *srcV = nullptr;
  const uint8_t *uvBasePtr = nullptr;
  const uint8_t *cachedY = nullptr;
  int yCacheOff = 0;
  int yCacheEnd = 0;
  const uint8_t *cachedUv = nullptr;
  int uvCacheOff = 0;
  int uvCacheEnd = 0;
  int width = 0;
  int height = 0;
  int yRowBase = 0;
  int yOff = 0;
  int yStride = 0;
  int yBandLen = 0;
  int uvRowBase = 0;
  int uvOff = 0;
  int uvStride = 0;
  int uvPixStride = 0;
  int uvBandLen = 0;
  int uvInterleaved = 0;  // 0=planar, 1=NV12, 2=NV21
  int coreOff = 1;
  int midDist = 2;
  int shDist = 4;
  int shOuter = 7;
  int mode = MODE_RED;
};

inline int kRoundToInt(float v) {
  return static_cast<int>(std::floor(v + 0.5f));
}

inline int clampInt(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline float clampFloat(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline int effSatFloor(int mx, int baseSat) {
  if (baseSat <= 22 || mx <= 165) return baseSat;
  if (mx >= 240) return 22;
  return baseSat - ((baseSat - 22) * (mx - 165)) / 75;
}

inline int redResponse(int r, int g, int b) {
  const int mx = std::max(r, std::max(g, b));
  const int mn = std::min(r, std::min(g, b));
  const int c = mx - mn;
  const int sat = effSatFloor(mx, MIN_CORE_SAT);
  if (c == 0 || 510 * c < (2 * sat - 1) * mx) return 0;
  bool ok = false;
  if (r == mx) {
    if (g >= b) {
      ok = (60 * (g - b) < 18 * c);
    } else {
      ok = (r >= 165 || 10 * (r - b) >= 3 * c);
    }
  }
  return ok ? c : 0;
}

inline int greenResponse(int r, int g, int b) {
  const int mx = std::max(r, std::max(g, b));
  const int mn = std::min(r, std::min(g, b));
  const int c = mx - mn;
  const int sat = effSatFloor(mx, MIN_CORE_SAT);
  if (c == 0 || 510 * c < (2 * sat - 1) * mx) return 0;
  bool ok = false;
  if (r != mx) {
    if (g == mx) {
      ok = (60 * (b - r) >= -41 * c);
    } else if (g >= 200 && b >= 230 && g > r + 40) {
      ok = (60 * (r - g) < -42 * c);
    } else {
      ok = (60 * (r - g) < -48 * c);
    }
  }
  return ok ? c : 0;
}

inline int greenHaloResponse(int r, int g, int b) {
  const int mx = std::max(r, std::max(g, b));
  const int mn = std::min(r, std::min(g, b));
  const int c = mx - mn;
  const int sat = effSatFloor(mx, MIN_HALO_SAT);
  if (c == 0 || 510 * c < (2 * sat - 1) * mx) return 0;
  bool ok = false;
  if (r != mx) {
    if (g == mx) {
      ok = (g >= 230) ? (60 * (b - r) >= -50 * c) : (60 * (b - r) >= -41 * c);
    } else if (g >= 200 && b >= 230 && g > r + 40) {
      ok = (60 * (r - g) < -42 * c);
    } else {
      ok = (60 * (r - g) < -48 * c);
    }
  }
  return ok ? c : 0;
}

inline int pixelResponseMode(int r, int g, int b, int mode) {
  if (mode == MODE_GREEN) return greenResponse(r, g, b);
  if (mode == MODE_AUTO) return std::max(redResponse(r, g, b), greenResponse(r, g, b));
  return redResponse(r, g, b);
}

inline int loadHybridY(const RidgeYuvHybridView &pc, int yIdx) {
  const int yFull = pc.yOff + yIdx;
  if (pc.cachedY && yFull >= pc.yCacheOff && yFull < pc.yCacheEnd) {
    return static_cast<int>(pc.cachedY[yFull - pc.yCacheOff]);
  }
  return static_cast<int>(pc.srcY[yFull]);
}

inline int loadHybridU(const RidgeYuvHybridView &pc, int idx) {
  if (pc.uvInterleaved == 2) {
    const int uvFull = pc.uvOff + idx + 1;
    if (pc.cachedUv && uvFull >= pc.uvCacheOff && uvFull < pc.uvCacheEnd) {
      return static_cast<int>(pc.cachedUv[uvFull - pc.uvCacheOff]);
    }
    return static_cast<int>(pc.srcU[pc.uvOff + idx]);
  }
  const int uvFull = pc.uvOff + idx;
  if (pc.uvInterleaved == 1 && pc.cachedUv && uvFull >= pc.uvCacheOff && uvFull < pc.uvCacheEnd) {
    return static_cast<int>(pc.cachedUv[uvFull - pc.uvCacheOff]);
  }
  return static_cast<int>(pc.srcU[uvFull]);
}

inline int loadHybridV(const RidgeYuvHybridView &pc, int idx) {
  if (pc.uvInterleaved == 1) {
    const int uvFull = pc.uvOff + idx + 1;
    if (pc.cachedUv && uvFull >= pc.uvCacheOff && uvFull < pc.uvCacheEnd) {
      return static_cast<int>(pc.cachedUv[uvFull - pc.uvCacheOff]);
    }
    return static_cast<int>(pc.srcV[pc.uvOff + idx]);
  }
  if (pc.uvInterleaved == 2) {
    const int uvFull = pc.uvOff + idx;
    if (pc.cachedUv && uvFull >= pc.uvCacheOff && uvFull < pc.uvCacheEnd) {
      return static_cast<int>(pc.cachedUv[uvFull - pc.uvCacheOff]);
    }
    return static_cast<int>(pc.srcV[uvFull]);
  }
  return static_cast<int>(pc.srcV[pc.uvOff + idx]);
}

// Bit-for-bit faithful port of `sampleRgbBilinear` in `shaders/laser_ridge_filter.comp`.
inline uint32_t sampleRgbBilinearHybrid(const RidgeYuvHybridView &pc, int x, int y) {
  const int yIdx = (y - pc.yRowBase) * pc.yStride + x;
  const int cw = std::max(1, pc.width >> 1);
  const int ch = std::max(1, pc.height >> 1);
  const int cx = std::min(x >> 1, cw - 1);
  const int cy = std::min(y >> 1, ch - 1);
  const int cyRel = cy - pc.uvRowBase;
  const int i00 = cyRel * pc.uvStride + cx * pc.uvPixStride;
  const int uvMaxIdx = (pc.uvInterleaved != 0) ? (pc.uvBandLen - 1) : pc.uvBandLen;
  if (yIdx < 0 || yIdx >= pc.yBandLen || cyRel < 0 || i00 < 0 || i00 >= uvMaxIdx) {
    return 0u;
  }
  const int nx = ((x & 1) == 0) ? std::max(0, cx - 1) : std::min(cw - 1, cx + 1);
  const int ny = ((y & 1) == 0) ? std::max(0, cy - 1) : std::min(ch - 1, cy + 1);
  const int nyRel = ny - pc.uvRowBase;

  const int u00 = loadHybridU(pc, i00);
  const int v00 = loadHybridV(pc, i00);
  const int i10 = cyRel * pc.uvStride + nx * pc.uvPixStride;
  const int u10 = (i10 >= 0 && i10 < uvMaxIdx) ? loadHybridU(pc, i10) : u00;
  const int v10 = (i10 >= 0 && i10 < uvMaxIdx) ? loadHybridV(pc, i10) : v00;
  const int i01 = nyRel * pc.uvStride + cx * pc.uvPixStride;
  const int u01 = (nyRel >= 0 && i01 >= 0 && i01 < uvMaxIdx) ? loadHybridU(pc, i01) : u00;
  const int v01 = (nyRel >= 0 && i01 >= 0 && i01 < uvMaxIdx) ? loadHybridV(pc, i01) : v00;
  const int i11 = nyRel * pc.uvStride + nx * pc.uvPixStride;
  const int u11 = (nyRel >= 0 && i11 >= 0 && i11 < uvMaxIdx) ? loadHybridU(pc, i11) : u01;
  const int v11 = (nyRel >= 0 && i11 >= 0 && i11 < uvMaxIdx) ? loadHybridV(pc, i11) : v01;

  const int u16 = 9 * u00 + 3 * u10 + 3 * u01 + u11;
  const int v16 = 9 * v00 + 3 * v10 + 3 * v01 + v11;
  const int cb16 = u16 - 2048;
  const int cr16 = v16 - 2048;
  const int yv = loadHybridY(pc, yIdx);
  const int r = clampInt(yv + ((359 * cr16 + 2048) >> 12), 0, 255);
  const int g = clampInt(yv - ((88 * cb16 + 183 * cr16 + 2048) >> 12), 0, 255);
  const int b = clampInt(yv + ((454 * cb16 + 2048) >> 12), 0, 255);
  return (static_cast<uint32_t>(yv) << 24u) |
         (static_cast<uint32_t>(r) << 16u) |
         (static_cast<uint32_t>(g) << 8u) |
         static_cast<uint32_t>(b);
}

// Bit-for-bit faithful C++ port of `classifyPoint` in `shaders/laser_ridge_filter.comp` for
// high-resolution (> 2048) zero-copy classification directly from Rust's HOST_CACHED staging YUV.
inline int8_t classifyRidgePointBitExact(
    const RidgeYuvHybridView &pc, float px, float py, float nx, float ny) {
  if (!std::isfinite(px) || !std::isfinite(py)) {
    return static_cast<int8_t>(-1);
  }
  const int lx1 = kRoundToInt(px - nx * static_cast<float>(pc.shDist));
  const int ly1 = kRoundToInt(py - ny * static_cast<float>(pc.shDist));
  const int rx1 = kRoundToInt(px + nx * static_cast<float>(pc.shDist));
  const int ry1 = kRoundToInt(py + ny * static_cast<float>(pc.shDist));
  if (lx1 < 0 || lx1 >= pc.width || ly1 < 0 || ly1 >= pc.height ||
      rx1 < 0 || rx1 >= pc.width || ry1 < 0 || ry1 >= pc.height) {
    return static_cast<int8_t>(FAIL_EDGE);
  }

  const uint32_t c0 = sampleRgbBilinearHybrid(
      pc, clampInt(kRoundToInt(px), 0, pc.width - 1),
      clampInt(kRoundToInt(py), 0, pc.height - 1));
  const int c0R = static_cast<int>((c0 >> 16u) & 0xFFu);
  const int c0G = static_cast<int>((c0 >> 8u) & 0xFFu);
  const int c0B = static_cast<int>(c0 & 0xFFu);
  const int c0Resp = pixelResponseMode(c0R, c0G, c0B, pc.mode);

  int peakResp = 0;
  int peakDom = 0;
  int peakLuma = 0;
  int coreR = c0R;
  int coreG = c0G;
  int coreB = c0B;
  bool isGreenCore = (pc.mode == MODE_GREEN);

  for (int k = -1; k <= 1; ++k) {
    const int sx = clampInt(kRoundToInt(px + nx * static_cast<float>(k * pc.coreOff)), 0, pc.width - 1);
    const int sy = clampInt(kRoundToInt(py + ny * static_cast<float>(k * pc.coreOff)), 0, pc.height - 1);
    const uint32_t rgb = sampleRgbBilinearHybrid(pc, sx, sy);
    const int r = static_cast<int>((rgb >> 16u) & 0xFFu);
    const int g = static_cast<int>((rgb >> 8u) & 0xFFu);
    const int b = static_cast<int>(rgb & 0xFFu);
    const int yv = static_cast<int>((rgb >> 24u) & 0xFFu);
    int resp;
    int dom;
    bool greenHere;
    if (pc.mode == MODE_GREEN) {
      resp = greenResponse(r, g, b); dom = g; greenHere = true;
    } else if (pc.mode == MODE_AUTO) {
      const int rr = redResponse(r, g, b);
      const int gg = greenResponse(r, g, b);
      if (rr >= gg) { resp = rr; dom = r; greenHere = false; }
      else { resp = gg; dom = g; greenHere = true; }
    } else {
      resp = redResponse(r, g, b); dom = r; greenHere = false;
    }
    if (resp > peakResp) {
      peakResp = resp;
      coreR = r; coreG = g; coreB = b;
      isGreenCore = greenHere;
    }
    if (dom > peakDom) peakDom = dom;
    if (yv > peakLuma) peakLuma = yv;
  }

  const bool tightCoreOk = (peakResp >= ((peakDom >= 220) ? 24 : MIN_CORE_RESPONSE));
  int whiteHalfL = 0, whiteHalfR = 0;
  int clipHalfL = 0, clipHalfR = 0;
  bool leftDropped = false, rightDropped = false;
  bool satHaloBothSides = false, satHaloAny = false;
  const bool enterBloomWalk = (peakLuma >= 215 && peakDom >= 235) ||
      ((pc.mode == MODE_GREEN || isGreenCore) && peakDom >= 245);

  if (enterBloomWalk) {
    const int maxSatHalf = std::max(pc.shDist, pc.coreOff * 12);
    const int haloProbeSpan = std::max(pc.coreOff * 4, 8);
    const int haloThresh = (peakDom >= 220) ? 24 : MIN_CORE_RESPONSE;
    int leftHaloResp = 0, rightHaloResp = 0;

    for (int side = 0; side < 2; ++side) {
      const float dir = (side == 0) ? -1.0f : 1.0f;
      int haloResp = 0;
      int whiteHalf = 0;
      int clipHalf = 0;
      bool dropped = false;
      int d = 1;
      while (d <= maxSatHalf) {
        const int sx = clampInt(kRoundToInt(px + dir * nx * static_cast<float>(d)), 0, pc.width - 1);
        const int sy = clampInt(kRoundToInt(py + dir * ny * static_cast<float>(d)), 0, pc.height - 1);
        const uint32_t rgb = sampleRgbBilinearHybrid(pc, sx, sy);
        const int r = static_cast<int>((rgb >> 16u) & 0xFFu);
        const int g = static_cast<int>((rgb >> 8u) & 0xFFu);
        const int b = static_cast<int>(rgb & 0xFFu);
        const int yv = static_cast<int>((rgb >> 24u) & 0xFFu);
        int resp;
        int dom;
        bool greenHere;
        if (pc.mode == MODE_GREEN) {
          resp = greenHaloResponse(r, g, b); dom = g; greenHere = true;
        } else if (pc.mode == MODE_AUTO) {
          const int rr = redResponse(r, g, b);
          const int gg = greenHaloResponse(r, g, b);
          if (rr >= gg) { resp = rr; dom = r; greenHere = false; }
          else { resp = gg; dom = g; greenHere = true; }
        } else {
          resp = redResponse(r, g, b); dom = r; greenHere = false;
        }
        if (resp > haloResp) haloResp = resp;
        if (resp > peakResp) {
          peakResp = resp;
          coreR = r; coreG = g; coreB = b;
          isGreenCore = greenHere;
        }
        if (dom > peakDom) peakDom = dom;
        const bool isWhiteSat = yv >= 210 && dom >= 235 && resp < haloThresh;
        const bool isClippedDom = dom >= 240 && (yv >= 210 || resp >= haloThresh);
        if (isWhiteSat || isClippedDom) {
          if (isWhiteSat) whiteHalf = d;
          clipHalf = d;
          d++;
        } else {
          dropped = true;
          const int endD = std::min(maxSatHalf + haloProbeSpan, d + haloProbeSpan);
          for (int hd = d; hd <= endD; ++hd) {
            const int hx = clampInt(kRoundToInt(px + dir * nx * static_cast<float>(hd)), 0, pc.width - 1);
            const int hy = clampInt(kRoundToInt(py + dir * ny * static_cast<float>(hd)), 0, pc.height - 1);
            const uint32_t hrgb = sampleRgbBilinearHybrid(pc, hx, hy);
            const int hr = static_cast<int>((hrgb >> 16u) & 0xFFu);
            const int hg = static_cast<int>((hrgb >> 8u) & 0xFFu);
            const int hb = static_cast<int>(hrgb & 0xFFu);
            int hresp;
            int hdom;
            bool hGreen;
            if (pc.mode == MODE_GREEN) {
              hresp = greenHaloResponse(hr, hg, hb); hdom = hg; hGreen = true;
            } else if (pc.mode == MODE_AUTO) {
              const int rr = redResponse(hr, hg, hb);
              const int gg = greenHaloResponse(hr, hg, hb);
              if (rr >= gg) { hresp = rr; hdom = hr; hGreen = false; }
              else { hresp = gg; hdom = hg; hGreen = true; }
            } else {
              hresp = redResponse(hr, hg, hb); hdom = hr; hGreen = false;
            }
            if (hresp > haloResp) haloResp = hresp;
            if (hresp > peakResp) {
              peakResp = hresp;
              coreR = hr; coreG = hg; coreB = hb;
              isGreenCore = hGreen;
            }
            if (hdom > peakDom) peakDom = hdom;
            if (haloResp >= haloThresh && hd > d + pc.coreOff) break;
          }
          break;
        }
      }
      if (side == 0) {
        leftHaloResp = haloResp; whiteHalfL = whiteHalf; clipHalfL = clipHalf; leftDropped = dropped;
      } else {
        rightHaloResp = haloResp; whiteHalfR = whiteHalf; clipHalfR = clipHalf; rightDropped = dropped;
      }
    }

    satHaloBothSides = leftHaloResp >= haloThresh && rightHaloResp >= haloThresh;
    satHaloAny = satHaloBothSides ||
        (tightCoreOk && (leftHaloResp >= haloThresh || rightHaloResp >= haloThresh));
    if (!tightCoreOk && (whiteHalfL > pc.coreOff * 2 || whiteHalfR > pc.coreOff * 2) && !satHaloBothSides) {
      return static_cast<int8_t>(FAIL_SAT_HALO);
    }
  }
  if (peakResp < 24 || peakDom < 54) return static_cast<int8_t>(FAIL_CORE);

  if (peakDom < 220) {
    const uint32_t ml = sampleRgbBilinearHybrid(
        pc, clampInt(kRoundToInt(px - nx * static_cast<float>(pc.midDist)), 0, pc.width - 1),
        clampInt(kRoundToInt(py - ny * static_cast<float>(pc.midDist)), 0, pc.height - 1));
    const uint32_t mr = sampleRgbBilinearHybrid(
        pc, clampInt(kRoundToInt(px + nx * static_cast<float>(pc.midDist)), 0, pc.width - 1),
        clampInt(kRoundToInt(py + ny * static_cast<float>(pc.midDist)), 0, pc.height - 1));
    const int mlR = static_cast<int>((ml >> 16u) & 0xFFu);
    const int mlG = static_cast<int>((ml >> 8u) & 0xFFu);
    const int mlB = static_cast<int>(ml & 0xFFu);
    const int mrR = static_cast<int>((mr >> 16u) & 0xFFu);
    const int mrG = static_cast<int>((mr >> 8u) & 0xFFu);
    const int mrB = static_cast<int>(mr & 0xFFu);
    const int respMl = isGreenCore ? greenResponse(mlR, mlG, mlB) : redResponse(mlR, mlG, mlB);
    const int respMr = isGreenCore ? greenResponse(mrR, mrG, mrB) : redResponse(mrR, mrG, mrB);
    const int minMidResp = std::min(respMl, respMr);
    const int dom0 = isGreenCore ? c0G : c0R;
    const int avgMidDom = isGreenCore ? ((mlG + mrG) / 2) : ((mlR + mrR) / 2);
    if (minMidResp * 100 >= std::max(1, c0Resp) * 65 && dom0 <= avgMidDom + 12) {
      return static_cast<int8_t>(FAIL_PEAK);
    }
  }

  const int bloomPadL = (satHaloAny && leftDropped && clipHalfL > pc.coreOff)
      ? (clipHalfL + pc.coreOff * (isGreenCore ? 8 : 4)) : 0;
  const int bloomPadR = (satHaloAny && rightDropped && clipHalfR > pc.coreOff)
      ? (clipHalfR + pc.coreOff * (isGreenCore ? 8 : 4)) : 0;
  const int effShOuterL = pc.shOuter + bloomPadL;
  const int effShOuterR = pc.shOuter + bloomPadR;
  const int lx2 = clampInt(kRoundToInt(px - nx * static_cast<float>(effShOuterL)), 0, pc.width - 1);
  const int ly2 = clampInt(kRoundToInt(py - ny * static_cast<float>(effShOuterL)), 0, pc.height - 1);
  const int rx2 = clampInt(kRoundToInt(px + nx * static_cast<float>(effShOuterR)), 0, pc.width - 1);
  const int ry2 = clampInt(kRoundToInt(py + ny * static_cast<float>(effShOuterR)), 0, pc.height - 1);

  const uint32_t l1 = sampleRgbBilinearHybrid(pc, lx1, ly1);
  const uint32_t l2 = sampleRgbBilinearHybrid(pc, lx2, ly2);
  const uint32_t r1 = sampleRgbBilinearHybrid(pc, rx1, ry1);
  const uint32_t r2 = sampleRgbBilinearHybrid(pc, rx2, ry2);

  const int l1R = static_cast<int>((l1 >> 16u) & 0xFFu), l1G = static_cast<int>((l1 >> 8u) & 0xFFu),
            l1B = static_cast<int>(l1 & 0xFFu), l1Y = static_cast<int>((l1 >> 24u) & 0xFFu);
  const int l2R = static_cast<int>((l2 >> 16u) & 0xFFu), l2G = static_cast<int>((l2 >> 8u) & 0xFFu),
            l2B = static_cast<int>(l2 & 0xFFu), l2Y = static_cast<int>((l2 >> 24u) & 0xFFu);
  const int r1R = static_cast<int>((r1 >> 16u) & 0xFFu), r1G = static_cast<int>((r1 >> 8u) & 0xFFu),
            r1B = static_cast<int>(r1 & 0xFFu), r1Y = static_cast<int>((r1 >> 24u) & 0xFFu);
  const int r2R = static_cast<int>((r2 >> 16u) & 0xFFu), r2G = static_cast<int>((r2 >> 8u) & 0xFFu),
            r2B = static_cast<int>(r2 & 0xFFu), r2Y = static_cast<int>((r2 >> 24u) & 0xFFu);

  if (!isGreenCore && peakLuma < 215) {
    const int lb = std::max(l1B, l2B), lr = std::min(l1R, l2R);
    const int rb = std::max(r1B, r2B), rr = std::min(r1R, r2R);
    if (lb > lr + 12 && rb > rr + 12 && coreB + 12 < std::min(lb, rb)) {
      return static_cast<int8_t>(FAIL_SUB_INK);
    }
  }

  const int respL1 = isGreenCore ? greenResponse(l1R, l1G, l1B) : redResponse(l1R, l1G, l1B);
  const int respL2 = isGreenCore ? greenResponse(l2R, l2G, l2B) : redResponse(l2R, l2G, l2B);
  const int respR1 = isGreenCore ? greenResponse(r1R, r1G, r1B) : redResponse(r1R, r1G, r1B);
  const int respR2 = isGreenCore ? greenResponse(r2R, r2G, r2B) : redResponse(r2R, r2G, r2B);
  const int maxShoulderResp = std::max(std::min(respL1, respL2), std::min(respR1, respR2));

  const int leftDom = isGreenCore ? std::min(l1G, l2G) : std::min(l1R, l2R);
  const int rightDom = isGreenCore ? std::min(r1G, r2G) : std::min(r1R, r2R);
  const int maxShoulderDom = std::max(leftDom, rightDom);
  const int dDom = peakDom - maxShoulderDom;

  const int leftLuma = (bloomPadL > 0) ? std::min(l1Y, l2Y) : ((l1Y + l2Y) / 2);
  const int rightLuma = (bloomPadR > 0) ? std::min(r1Y, r2Y) : ((r1Y + r2Y) / 2);
  const int maxShoulderLuma = std::max(leftLuma, rightLuma);

  if (peakLuma < 215 && peakDom < 205) {
    const int minShY = std::min(std::min(l1Y, l2Y), std::min(r1Y, r2Y));
    if (isGreenCore && dDom < 90) {
      const int minShR = std::min(std::min(l1R, l2R), std::min(r1R, r2R));
      if (peakLuma + 6 < minShY || coreR + 8 < minShR) return static_cast<int8_t>(FAIL_SUB_INK);
    } else if (!isGreenCore && dDom < 60) {
      const int minShG = std::min(std::min(l1G, l2G), std::min(r1G, r2G));
      const int minShB = std::min(std::min(l1B, l2B), std::min(r1B, r2B));
      if (peakLuma + 6 < minShY || (coreG + 14 < minShG && coreB + 14 < minShB)) {
        return static_cast<int8_t>(FAIL_SUB_INK);
      }
    }
  }

  if (peakDom < MIN_DOM_CHANNEL) {
    const bool darkOk = maxShoulderDom <= 42 &&
        maxShoulderResp <= 10 &&
        dDom >= 28 &&
        peakDom * 10 >= maxShoulderDom * 18 &&
        peakLuma >= maxShoulderLuma + 10 &&
        peakResp >= 28;
    if (!darkOk) return static_cast<int8_t>(FAIL_CORE);
  }
  if (peakResp < MIN_CORE_RESPONSE) {
    const bool brightOk = peakDom >= 220 && dDom >= 22 && maxShoulderResp <= 10 && peakLuma >= maxShoulderLuma + 8;
    const bool darkOk = maxShoulderDom <= 42 && maxShoulderResp <= 10 && dDom >= 28 && peakResp >= 28;
    if (!brightOk && !darkOk) return static_cast<int8_t>(FAIL_CORE);
  }

  const int maxShOrth = isGreenCore
      ? std::max(std::min(l1R, l2R), std::min(r1R, r2R))
      : std::max(std::min(l1G, l2G), std::min(r1G, r2G));
  const int coreOrth = isGreenCore ? coreR : coreG;
  const int dOrth = std::max(0, coreOrth - maxShOrth);
  const bool cyanBrightOk = isGreenCore && peakDom >= 205 && coreB >= 215 && coreB > coreR + 55 &&
      static_cast<float>(dOrth) <= 0.72f * static_cast<float>(std::max(1, dDom));
  const bool spectralOk = peakLuma >= 215 || (isGreenCore && peakDom >= 245) || cyanBrightOk ||
      static_cast<float>(dOrth) <= 0.32f * static_cast<float>(std::max(1, dDom));

  const bool domProminent = spectralOk && (dDom >= MIN_DOM_CONTRAST ||
      (peakDom >= 245 && maxShoulderDom <= 232));
  const int minChromaContrast = (peakDom >= 220) ? 18 : MIN_CHROMA_CONTRAST;
  if (domProminent &&
      peakResp - maxShoulderResp >= minChromaContrast &&
      maxShoulderResp <= static_cast<int>(static_cast<float>(peakResp) * MAX_SHOULDER_RATIO)) {
    return static_cast<int8_t>(RIDGE_PASS);
  }

  if (spectralOk && dDom >= 36 && (peakLuma - maxShoulderLuma) >= 22 &&
      peakResp - maxShoulderResp >= 16) {
    return static_cast<int8_t>(RIDGE_PASS);
  }

  return static_cast<int8_t>(
      (peakLuma >= 215 && (peakLuma - maxShoulderLuma) >= 48 &&
       peakResp >= ((peakDom >= 220) ? 24 : MIN_CORE_RESPONSE))
          ? RIDGE_PASS
          : FAIL_SHOULDER);
}

// Single-tap BT.601 YUV_420_888 RGB read matching `LaserStripeFilter.sampleRgbFast` bit-for-bit,
// supporting both zero-copy HOST_CACHED band views (yRowBase/uvRowBase > 0) and direct full planes.
inline uint32_t sampleRgbFastView(const QualityYuvView &p, int x, int y) {
  const int yRel = y - p.yRowBase;
  const int uvRel = (y >> 1) - p.uvRowBase;
  if (yRel < 0 || uvRel < 0) return 0u;
  const int yIdx = yRel * p.yStride + x;
  const int uvIdx = uvRel * p.uvStride + (x >> 1) * p.uvPixelStride;
  if (yIdx < 0 || yIdx >= p.yLimit || uvIdx < 0 || uvIdx >= p.uLimit || uvIdx >= p.vLimit) {
    return 0u;
  }
  const int yv = static_cast<int>(p.y[yIdx]);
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

}  // namespace laser_ridge_filter

#ifndef STEREO_LASER_HOST_TEST

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeClassifyLaserRidgePoints(
    JNIEnv *env, jclass /*clazz*/,
    jobject yBufJ, jobject uBufJ, jobject vBufJ,
    jint yLimit, jint uvLimit,
    jint width, jint height, jint yStride, jint uvStride, jint uvPixelStride,
    jfloatArray coordsJ, jint offset, jint count,
    jint mode, jbyteArray outCodesJ) {
  if (!yBufJ || !uBufJ || !vBufJ || !coordsJ || !outCodesJ ||
      count <= 0 || offset < 0 || width < 16 || height < 16 ||
      yStride < width || uvStride <= 0 || uvPixelStride <= 0) {
    return JNI_FALSE;
  }
  const auto *yPtr = static_cast<const uint8_t *>(env->GetDirectBufferAddress(yBufJ));
  const auto *uPtr = static_cast<const uint8_t *>(env->GetDirectBufferAddress(uBufJ));
  const auto *vPtr = static_cast<const uint8_t *>(env->GetDirectBufferAddress(vBufJ));
  if (!yPtr || !uPtr || !vPtr) {
    return JNI_FALSE;
  }
  const jlong yCap = env->GetDirectBufferCapacity(yBufJ);
  const jlong uCap = env->GetDirectBufferCapacity(uBufJ);
  const jlong vCap = env->GetDirectBufferCapacity(vBufJ);
  const int effYLim = static_cast<int>(std::min<jlong>(yCap, std::max<jint>(0, yLimit)));
  const int effUvLim = static_cast<int>(std::min<jlong>(std::min(uCap, vCap), std::max<jint>(0, uvLimit)));
  if (effYLim <= 0 || effUvLim <= 0) {
    return JNI_FALSE;
  }
  const jsize coordsLen = env->GetArrayLength(coordsJ);
  const jsize codesLen = env->GetArrayLength(outCodesJ);
  if (offset + count * 2 > coordsLen || count > codesLen) {
    return JNI_FALSE;
  }

  thread_local std::vector<float> coords;
  thread_local std::vector<int8_t> codes;
  coords.resize(static_cast<size_t>(count) * 2u);
  codes.resize(static_cast<size_t>(count));
  env->GetFloatArrayRegion(coordsJ, offset, count * 2, coords.data());
  if (env->ExceptionCheck()) return JNI_FALSE;

  const float scale = std::max(0.6f, static_cast<float>(std::max(width, height)) / 960.0f);
  const int coreOff = std::max(1, laser_ridge_filter::kRoundToInt(1.5f * scale));
  const int midDist = std::max(2, laser_ridge_filter::kRoundToInt(2.5f * scale));
  const int shDist = std::max(4, laser_ridge_filter::kRoundToInt(6.5f * scale));
  const int shOuter = shDist + std::max(3, laser_ridge_filter::kRoundToInt(4.5f * scale));

  float minX = std::numeric_limits<float>::infinity();
  float maxX = -std::numeric_limits<float>::infinity();
  float minY = std::numeric_limits<float>::infinity();
  float maxY = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < count; ++i) {
    const float px = coords[i * 2];
    const float py = coords[i * 2 + 1];
    if (!std::isfinite(px) || !std::isfinite(py)) continue;
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
  }
  if (!std::isfinite(minY) || !std::isfinite(maxY)) {
    std::fill(codes.begin(), codes.end(), static_cast<int8_t>(-1));
    env->SetByteArrayRegion(outCodesJ, 0, count, reinterpret_cast<const jbyte *>(codes.data()));
    return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
  }

  const float globalNx = ((maxX - minX) >= (maxY - minY)) ? 0.0f : 1.0f;
  const float globalNy = ((maxX - minX) >= (maxY - minY)) ? 1.0f : 0.0f;

  // Compute per-point unit normals once (shared between GPU Vulkan compute and CPU fallback).
  thread_local std::vector<supervins::VkComputeHub::LaserRidgePointIn> ptsIn;
  ptsIn.resize(static_cast<size_t>(count));
  const float maxTangentStep2 = (16.0f * scale) * (16.0f * scale);
  for (int i = 0; i < count; ++i) {
    const float px = coords[i * 2];
    const float py = coords[i * 2 + 1];
    if (!std::isfinite(px) || !std::isfinite(py)) {
      ptsIn[i] = {px, py, globalNx, globalNy};
      continue;
    }
    int i0 = i;
    for (int k = 1; k <= 3 && i - k >= 0; ++k) {
      const float dx = coords[(i - k) * 2] - coords[(i - k + 1) * 2];
      const float dy = coords[(i - k) * 2 + 1] - coords[(i - k + 1) * 2 + 1];
      if (!std::isfinite(dx) || !std::isfinite(dy) || dx * dx + dy * dy > maxTangentStep2) break;
      i0 = i - k;
    }
    int i1 = i;
    for (int k = 1; k <= 3 && i + k < count; ++k) {
      const float dx = coords[(i + k) * 2] - coords[(i + k - 1) * 2];
      const float dy = coords[(i + k) * 2 + 1] - coords[(i + k - 1) * 2 + 1];
      if (!std::isfinite(dx) || !std::isfinite(dy) || dx * dx + dy * dy > maxTangentStep2) break;
      i1 = i + k;
    }
    const float tx = coords[i1 * 2] - coords[i0 * 2];
    const float ty = coords[i1 * 2 + 1] - coords[i0 * 2 + 1];
    const float tlen = static_cast<float>(std::hypot(static_cast<double>(tx), static_cast<double>(ty)));
    float nx, ny;
    if (tlen > 2.0f) {
      nx = -ty / tlen;
      ny = tx / tlen;
    } else {
      nx = globalNx;
      ny = globalNy;
    }
    ptsIn[i] = {px, py, nx, ny};
  }

  // Pad enough rows to cover both extreme green bloom walks and DiodeRayV3's 24 px margin
  // so DiodeRayV3 can zero-copy borrow the staged HOST_CACHED Wide band from VkComputeHub.
  const int pad = std::max(shOuter + coreOff * 16 + 8, 48);
  const int yRowLo = std::clamp(static_cast<int>(std::floor(minY)) - pad, 0, static_cast<int>(height) - 1);
  const int yRowHi = std::clamp(static_cast<int>(std::ceil(maxY)) + pad, yRowLo, static_cast<int>(height) - 1);
  const int yOff = std::clamp(yRowLo * static_cast<int>(yStride), 0, effYLim);
  const int yEnd = std::clamp(yRowHi * static_cast<int>(yStride) + static_cast<int>(width), yOff, effYLim);
  const int yBandLen = std::max(0, yEnd - yOff);

  // Detect semi-planar Camera2 NV12 (`vPtr == uPtr + 1`) / NV21 (`uPtr == vPtr + 1`) so we copy
  // the 1.38 MB uncached gralloc UV plane ONCE instead of twice (-83 MB/s uncached reads!).
  int uvInterleaved = 0;
  const uint8_t* uvBasePtr = uPtr;
  int effUvBaseLim = effUvLim;
  if (uvPixelStride == 2) {
    if (vPtr == uPtr + 1 && uCap >= effUvLim + 1) {
      uvInterleaved = 1;  // NV12: [U, V, ...]
      uvBasePtr = uPtr;
      effUvBaseLim = static_cast<int>(std::min<jlong>(uCap, static_cast<jlong>(effUvLim) + 1));
    } else if (uPtr == vPtr + 1 && vCap >= effUvLim + 1) {
      uvInterleaved = 2;  // NV21: [V, U, ...]
      uvBasePtr = vPtr;
      effUvBaseLim = static_cast<int>(std::min<jlong>(vCap, static_cast<jlong>(effUvLim) + 1));
    }
  }

  const int uvH = std::max(1, static_cast<int>(height) / 2);
  const int uvW = std::max(1, static_cast<int>(width) / 2);
  const int uvRowLo = std::clamp((yRowLo >> 1) - 1, 0, uvH - 1);
  const int uvRowHi = std::clamp((yRowHi >> 1) + 1, uvRowLo, uvH - 1);
  const int uvOff = std::clamp(uvRowLo * static_cast<int>(uvStride), 0, effUvBaseLim);
  const int uvTail = (uvInterleaved != 0) ? 2 : 1;
  const int uvEnd = std::clamp(
      uvRowHi * static_cast<int>(uvStride) + (uvW - 1) * static_cast<int>(uvPixelStride) + uvTail,
      uvOff, effUvBaseLim);
  const int uvBandLen = std::max(0, uvEnd - uvOff);

  // High-resolution (> 2048, e.g. 4000x3000) zero-copy fast path: borrow Rust GpuLaserPass1's
  // already-staged HOST_CACHED Wide YUV buffers directly with ZERO 18 MB copy, ZERO cache flush,
  // and ZERO 2nd Vulkan submit/fence round-trip, running bit-exact `classifyRidgePointBitExact`
  // across the non-PRIME BIG worker pool.
  // Lower resolutions (<= 2048, e.g. 1920x1440) stay 100% on the untouched Vulkan ridge path.
  if (std::max(static_cast<int>(width), static_cast<int>(height)) > rust_wide_yuv_cache::kHighResMinDim &&
      yBandLen > 0) {
    // Note: Android Camera2 YUV_420_888 NV21/NV12 gives BOTH uCap and vCap == (h/2-1)*stride + w - 1
    // (1 byte short of the paired interleaved tail, because the trailing chroma byte sits at the
    // end of the +1-shifted sibling plane). Use `detectUvInterleaved` directly so we don't fail
    // the legacy `vCap >= effUvLim + 1` check; `loadHybridU`/`loadHybridV` fall back through
    // `srcU`/`srcV` individually on cache misses so every byte access stays strictly in-bounds.
    const int hiUvInterleaved = rust_wide_yuv_cache::detectUvInterleaved(
        uPtr, vPtr, static_cast<int>(uvPixelStride));
    if (hiUvInterleaved != 0) {
      // Preferred on > 2048: VRAM-fused GPU ridge directly on Rust GpuLaserPass1's already-uploaded
      // VRAM y_buf/uv_buf (proven ~1.5-2.0 ms faster than 3T CPU random-strided 12 MP cache misses
      // on Fold 5, and frees BIG CPU cores for 48-50 Hz VIO; 0-ULP bit-exact).
      static_assert(sizeof(supervins::VkComputeHub::LaserRidgePointIn) == 16,
                    "LaserRidgePointIn must match vec4(px,py,nx,ny)");
      codes.resize(static_cast<size_t>(count));
      if (rust_wide_yuv_cache::tryGpuClassifyRidgeHi(
              yPtr,
              static_cast<int>(width), static_cast<int>(height),
              static_cast<int>(yStride), static_cast<int>(uvStride), hiUvInterleaved,
              yRowLo, yRowHi, uvRowLo, uvRowHi,
              coreOff, midDist, shDist, shOuter, static_cast<int>(mode),
              reinterpret_cast<const float*>(ptsIn.data()), static_cast<int>(count),
              codes.data())) {
        env->SetByteArrayRegion(outCodesJ, 0, count, reinterpret_cast<const jbyte *>(codes.data()));
        return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
      }

      // Fallback on > 2048: zero-copy 3T BIG CPU ridge borrowing Rust's HOST_CACHED Wide YUV buffer.
      const uint8_t* hiUvBasePtr = (hiUvInterleaved == 1) ? uPtr : vPtr;
      const int hiEffUvBaseLim = static_cast<int>(
          std::min<jlong>(std::max<jlong>(uCap, vCap) + 1, static_cast<jlong>(effUvLim) + 1));
      const int hiUvOff = std::clamp(uvRowLo * static_cast<int>(uvStride), 0, hiEffUvBaseLim);
      const int hiUvEnd = std::clamp(
          uvRowHi * static_cast<int>(uvStride) + (uvW - 1) * static_cast<int>(uvPixelStride) + 2,
          hiUvOff, hiEffUvBaseLim);
      const int hiUvBandLen = std::max(0, hiUvEnd - hiUvOff);
      rust_wide_yuv_cache::BorrowedWideYuv borrowed;
      if (hiUvBandLen > 0 &&
          rust_wide_yuv_cache::tryBorrow(
              yPtr, static_cast<int>(width), static_cast<int>(height),
              static_cast<int>(yStride), static_cast<int>(uvStride), hiUvInterleaved,
              borrowed)) {
        laser_ridge_filter::RidgeYuvHybridView view;
        view.srcY = yPtr;
        view.srcU = uPtr;
        view.srcV = vPtr;
        view.uvBasePtr = hiUvBasePtr;
        view.cachedY = borrowed.y;
        view.yCacheOff = borrowed.yCacheOff;
        view.yCacheEnd = borrowed.yCacheOff + borrowed.yValidBytes;
        view.cachedUv = borrowed.uv;
        view.uvCacheOff = borrowed.uvCacheOff;
        view.uvCacheEnd = borrowed.uvCacheOff + borrowed.uvValidBytes;
        view.width = static_cast<int>(width);
        view.height = static_cast<int>(height);
        view.yRowBase = yRowLo;
        view.yOff = yOff;
        view.yStride = static_cast<int>(yStride);
        view.yBandLen = yBandLen;
        view.uvRowBase = uvRowLo;
        view.uvOff = hiUvOff;
        view.uvStride = static_cast<int>(uvStride);
        view.uvPixStride = static_cast<int>(uvPixelStride);
        view.uvBandLen = hiUvBandLen;
        view.uvInterleaved = hiUvInterleaved;
        view.coreOff = coreOff;
        view.midDist = midDist;
        view.shDist = shDist;
        view.shOuter = shOuter;
        view.mode = static_cast<int>(mode);

        const auto *ptsPtr = ptsIn.data();
        int8_t *codesPtr = codes.data();
        high_res_laser_pool::parallelFor(
            static_cast<size_t>(count), 192u,
            [&view, ptsPtr, codesPtr](size_t begin, size_t end) {
              for (size_t i = begin; i < end; ++i) {
                const auto &pt = ptsPtr[i];
                codesPtr[i] = laser_ridge_filter::classifyRidgePointBitExact(
                    view, pt.px, pt.py, pt.nx, pt.ny);
              }
            });

        static std::atomic<uint32_t> sZeroCopyHits{0};
        const uint32_t zhits = sZeroCopyHits.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (zhits == 1u || (zhits % 240u) == 0u) {
          __android_log_print(
              ANDROID_LOG_INFO, "StereoLaserJni",
              "High-res zero-copy ridge hit #%u (%dx%d pts=%d uvInt=%d rustY=%d..%d)",
              zhits, static_cast<int>(width), static_cast<int>(height), static_cast<int>(count),
              hiUvInterleaved, borrowed.yRowBase, borrowed.yRowHi);
        }

        env->SetByteArrayRegion(outCodesJ, 0, count, reinterpret_cast<const jbyte *>(codes.data()));
        return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
      }
    }
  }

  bool usedGpu = false;
  if (yBandLen > 0 && uvBandLen > 0) {
    supervins::VkComputeHub::LaserRidgeConfig rCfg;
    rCfg.width = static_cast<int>(width);
    rCfg.height = static_cast<int>(height);
    rCfg.yRowBase = yRowLo;
    rCfg.yRowHi = yRowHi;
    rCfg.yStride = static_cast<int>(yStride);
    rCfg.yBandLen = yBandLen;
    rCfg.uvRowBase = uvRowLo;
    rCfg.uvRowHi = uvRowHi;
    rCfg.uvStride = static_cast<int>(uvStride);
    rCfg.uvPixStride = static_cast<int>(uvPixelStride);
    rCfg.uvBandLen = uvBandLen;
    rCfg.coreOff = coreOff;
    rCfg.midDist = midDist;
    rCfg.shDist = shDist;
    rCfg.shOuter = shOuter;
    rCfg.mode = static_cast<int>(mode);
    rCfg.uvInterleaved = uvInterleaved;

    auto fillWide = [&](uint8_t* dstY, uint8_t* dstU, uint8_t* dstV) -> bool {
      using CopyCachedWideYuvFn = int32_t (*)(
          const uint8_t* src_y_ptr,
          int32_t width, int32_t height,
          int32_t dst_y_off, int32_t dst_y_stride, uint8_t* dst_y, int32_t dst_y_len,
          int32_t dst_uv_off, int32_t dst_uv_stride, int32_t dst_uv_interleaved,
          uint8_t* dst_uv, int32_t dst_uv_len,
          int32_t* out_y_start, int32_t* out_y_end,
          int32_t* out_uv_start, int32_t* out_uv_end);
      static std::atomic<int> sCachedFnState{0};
      static CopyCachedWideYuvFn sCachedFn = nullptr;
      if (sCachedFnState.load(std::memory_order_acquire) == 0) {
        void* sym = dlsym(RTLD_DEFAULT, "easyscan_copy_cached_wide_yuv");
        sCachedFn = reinterpret_cast<CopyCachedWideYuvFn>(sym);
        sCachedFnState.store(sym ? 1 : 2, std::memory_order_release);
      }

      int32_t yDoneStart = 0, yDoneEnd = 0, uvDoneStart = 0, uvDoneEnd = 0;
      bool usedSharedCache = false;
      if (uvInterleaved != 0 && sCachedFn != nullptr) {
        const int32_t rc = sCachedFn(
            yPtr,
            static_cast<int32_t>(width), static_cast<int32_t>(height),
            static_cast<int32_t>(yOff), static_cast<int32_t>(yStride),
            dstY, static_cast<int32_t>(yBandLen),
            static_cast<int32_t>(uvOff), static_cast<int32_t>(uvStride),
            static_cast<int32_t>(uvInterleaved),
            dstU, static_cast<int32_t>(uvBandLen),
            &yDoneStart, &yDoneEnd, &uvDoneStart, &uvDoneEnd);
        usedSharedCache = (rc == 1);
      }

      if (usedSharedCache) {
        if (yDoneStart > 0) {
          std::memcpy(dstY, yPtr + yOff, static_cast<size_t>(yDoneStart));
        }
        if (yDoneEnd < yBandLen) {
          std::memcpy(dstY + yDoneEnd, yPtr + yOff + yDoneEnd,
                      static_cast<size_t>(yBandLen - yDoneEnd));
        }
        if (uvDoneStart > 0) {
          std::memcpy(dstU, uvBasePtr + uvOff, static_cast<size_t>(uvDoneStart));
        }
        if (uvDoneEnd < uvBandLen) {
          std::memcpy(dstU + uvDoneEnd, uvBasePtr + uvOff + uvDoneEnd,
                      static_cast<size_t>(uvBandLen - uvDoneEnd));
        }
        static std::atomic<uint32_t> sHitLog{0};
        const uint32_t hits = sHitLog.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (hits == 1u || (hits % 240u) == 0u) {
          const int yCovPct = (yBandLen > 0) ? ((yDoneEnd - yDoneStart) * 100 / yBandLen) : 0;
          const int uvCovPct = (uvBandLen > 0) ? ((uvDoneEnd - uvDoneStart) * 100 / uvBandLen) : 0;
          __android_log_print(
              ANDROID_LOG_INFO, "StereoLaserJni",
              "Wide YUV shared-cache hit #%u (Y=%d%% UV=%d%% cached from GpuLaserPass1 0xf)",
              hits, yCovPct, uvCovPct);
        }
      } else {
        std::memcpy(dstY, yPtr + yOff, static_cast<size_t>(yBandLen));
        if (uvInterleaved != 0) {
          std::memcpy(dstU, uvBasePtr + uvOff, static_cast<size_t>(uvBandLen));
        } else {
          std::memcpy(dstU, uPtr + uvOff, static_cast<size_t>(uvBandLen));
          std::memcpy(dstV, vPtr + uvOff, static_cast<size_t>(uvBandLen));
        }
      }
      return true;
    };
    usedGpu = supervins::VkComputeHub::instance().classifyLaserRidgePoints(
        rCfg, yPtr, fillWide, ptsIn, codes);
  }

  if (!usedGpu) {
    __android_log_print(
        ANDROID_LOG_ERROR, "StereoLaserJni",
        "GpuLaserRidge FAILED (count=%d band=%d..%d mode=%d) — CPU fallback disabled!",
        static_cast<int>(count), yRowLo, yRowHi, static_cast<int>(mode));
    return JNI_FALSE;
  }

  env->SetByteArrayRegion(outCodesJ, 0, count, reinterpret_cast<const jbyte *>(codes.data()));
  return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
}

// High-resolution (> 2048) fused C++ ridge classifier helper called directly by
// `nativeFilterLaserRidgeAndCompactHi` in `native_live_pipeline_jni.cpp` (same shared library)
// so post-ridge bridging, contiguous-run filtering, spatial band, and O(N) layer compaction
// run in a single JNI call with zero intermediate ByteArray/BooleanArray allocations.
bool classifyLaserRidgePointsHighRes(
    const uint8_t* yPtr, const uint8_t* uPtr, const uint8_t* vPtr,
    int effYLim, int effUvLim, jlong uCap, jlong vCap,
    int width, int height, int yStride, int uvStride, int uvPixelStride,
    const float* coords, int count, int mode,
    std::vector<int8_t>& outCodes) {
  if (!yPtr || !uPtr || !vPtr || !coords || count <= 0 ||
      width < 16 || height < 16 || effYLim <= 0 || effUvLim <= 0 ||
      std::max(width, height) <= rust_wide_yuv_cache::kHighResMinDim) {
    return false;
  }
  const int hiUvInterleaved = rust_wide_yuv_cache::detectUvInterleaved(uPtr, vPtr, uvPixelStride);
  if (hiUvInterleaved == 0) return false;

  const float scale = std::max(0.6f, static_cast<float>(std::max(width, height)) / 960.0f);
  const int coreOff = std::max(1, laser_ridge_filter::kRoundToInt(1.5f * scale));
  const int midDist = std::max(2, laser_ridge_filter::kRoundToInt(2.5f * scale));
  const int shDist = std::max(4, laser_ridge_filter::kRoundToInt(6.5f * scale));
  const int shOuter = shDist + std::max(3, laser_ridge_filter::kRoundToInt(4.5f * scale));

  float minX = std::numeric_limits<float>::infinity();
  float maxX = -std::numeric_limits<float>::infinity();
  float minY = std::numeric_limits<float>::infinity();
  float maxY = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < count; ++i) {
    const float px = coords[i * 2];
    const float py = coords[i * 2 + 1];
    if (!std::isfinite(px) || !std::isfinite(py)) continue;
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
  }
  outCodes.resize(static_cast<size_t>(count));
  if (!std::isfinite(minY) || !std::isfinite(maxY)) {
    std::fill(outCodes.begin(), outCodes.end(), static_cast<int8_t>(-1));
    return true;
  }

  const float globalNx = ((maxX - minX) >= (maxY - minY)) ? 0.0f : 1.0f;
  const float globalNy = ((maxX - minX) >= (maxY - minY)) ? 1.0f : 0.0f;

  thread_local std::vector<supervins::VkComputeHub::LaserRidgePointIn> ptsIn;
  ptsIn.resize(static_cast<size_t>(count));
  const float maxTangentStep2 = (16.0f * scale) * (16.0f * scale);
  for (int i = 0; i < count; ++i) {
    const float px = coords[i * 2];
    const float py = coords[i * 2 + 1];
    if (!std::isfinite(px) || !std::isfinite(py)) {
      ptsIn[i] = {px, py, globalNx, globalNy};
      continue;
    }
    int i0 = i;
    for (int k = 1; k <= 3 && i - k >= 0; ++k) {
      const float dx = coords[(i - k) * 2] - coords[(i - k + 1) * 2];
      const float dy = coords[(i - k) * 2 + 1] - coords[(i - k + 1) * 2 + 1];
      if (!std::isfinite(dx) || !std::isfinite(dy) || dx * dx + dy * dy > maxTangentStep2) break;
      i0 = i - k;
    }
    int i1 = i;
    for (int k = 1; k <= 3 && i + k < count; ++k) {
      const float dx = coords[(i + k) * 2] - coords[(i + k - 1) * 2];
      const float dy = coords[(i + k) * 2 + 1] - coords[(i + k - 1) * 2 + 1];
      if (!std::isfinite(dx) || !std::isfinite(dy) || dx * dx + dy * dy > maxTangentStep2) break;
      i1 = i + k;
    }
    const float tx = coords[i1 * 2] - coords[i0 * 2];
    const float ty = coords[i1 * 2 + 1] - coords[i0 * 2 + 1];
    const float tlen = static_cast<float>(std::hypot(static_cast<double>(tx), static_cast<double>(ty)));
    float nx, ny;
    if (tlen > 2.0f) {
      nx = -ty / tlen;
      ny = tx / tlen;
    } else {
      nx = globalNx;
      ny = globalNy;
    }
    ptsIn[i] = {px, py, nx, ny};
  }

  const int pad = std::max(shOuter + coreOff * 16 + 8, 48);
  const int yRowLo = std::clamp(static_cast<int>(std::floor(minY)) - pad, 0, height - 1);
  const int yRowHi = std::clamp(static_cast<int>(std::ceil(maxY)) + pad, yRowLo, height - 1);
  const int yOff = std::clamp(yRowLo * yStride, 0, effYLim);
  const int yEnd = std::clamp(yRowHi * yStride + width, yOff, effYLim);
  const int yBandLen = std::max(0, yEnd - yOff);
  if (yBandLen <= 0) return false;

  const int uvH = std::max(1, height / 2);
  const int uvW = std::max(1, width / 2);
  const int uvRowLo = std::clamp((yRowLo >> 1) - 1, 0, uvH - 1);
  const int uvRowHi = std::clamp((yRowHi >> 1) + 1, uvRowLo, uvH - 1);

  // Preferred on > 2048: VRAM-fused GPU ridge directly on Rust GpuLaserPass1's VRAM y_buf/uv_buf
  // (proven ~1.5-2.0 ms faster than 3T CPU random-strided 12 MP cache misses on Fold 5, and frees
  // BIG CPU cores for 48-50 Hz VIO; 0-ULP bit-exact).
  if (rust_wide_yuv_cache::tryGpuClassifyRidgeHi(
          yPtr, width, height, yStride, uvStride, hiUvInterleaved,
          yRowLo, yRowHi, uvRowLo, uvRowHi,
          coreOff, midDist, shDist, shOuter, mode,
          reinterpret_cast<const float*>(ptsIn.data()), count,
          outCodes.data())) {
    return true;
  }

  // Fallback on > 2048: 3T BIG zero-copy CPU ridge borrowing Rust's HOST_CACHED Wide YUV buffer.
  const uint8_t* hiUvBasePtr = (hiUvInterleaved == 1) ? uPtr : vPtr;
  const int hiEffUvBaseLim = static_cast<int>(
      std::min<jlong>(std::max<jlong>(uCap, vCap) + 1, static_cast<jlong>(effUvLim) + 1));
  const int hiUvOff = std::clamp(uvRowLo * uvStride, 0, hiEffUvBaseLim);
  const int hiUvEnd = std::clamp(
      uvRowHi * uvStride + (uvW - 1) * uvPixelStride + 2, hiUvOff, hiEffUvBaseLim);
  const int hiUvBandLen = std::max(0, hiUvEnd - hiUvOff);
  rust_wide_yuv_cache::BorrowedWideYuv borrowed;
  if (hiUvBandLen > 0 &&
      rust_wide_yuv_cache::tryBorrow(
          yPtr, width, height, yStride, uvStride, hiUvInterleaved, borrowed)) {
    laser_ridge_filter::RidgeYuvHybridView view;
    view.srcY = yPtr;
    view.srcU = uPtr;
    view.srcV = vPtr;
    view.uvBasePtr = hiUvBasePtr;
    view.cachedY = borrowed.y;
    view.yCacheOff = borrowed.yCacheOff;
    view.yCacheEnd = borrowed.yCacheOff + borrowed.yValidBytes;
    view.cachedUv = borrowed.uv;
    view.uvCacheOff = borrowed.uvCacheOff;
    view.uvCacheEnd = borrowed.uvCacheOff + borrowed.uvValidBytes;
    view.width = width;
    view.height = height;
    view.yRowBase = yRowLo;
    view.yOff = yOff;
    view.yStride = yStride;
    view.yBandLen = yBandLen;
    view.uvRowBase = uvRowLo;
    view.uvOff = hiUvOff;
    view.uvStride = uvStride;
    view.uvPixStride = uvPixelStride;
    view.uvBandLen = hiUvBandLen;
    view.uvInterleaved = hiUvInterleaved;
    view.coreOff = coreOff;
    view.midDist = midDist;
    view.shDist = shDist;
    view.shOuter = shOuter;
    view.mode = mode;

    const auto* ptsPtr = ptsIn.data();
    int8_t* codesPtr = outCodes.data();
    high_res_laser_pool::parallelFor(
        static_cast<size_t>(count), 192u,
        [&view, ptsPtr, codesPtr](size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            const auto& pt = ptsPtr[i];
            codesPtr[i] = laser_ridge_filter::classifyRidgePointBitExact(
                view, pt.px, pt.py, pt.nx, pt.ny);
          }
        });
    return true;
  }
  return false;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeComputeLaserQualityQ8(
    JNIEnv *env, jclass /*clazz*/,
    jobject yBufJ, jobject uBufJ, jobject vBufJ,
    jint yLimit, jint uLimit, jint vLimit,
    jint width, jint height, jint yStride, jint uvStride, jint uvPixelStride,
    jfloatArray coordsJ, jint offset, jint count,
    jint mode, jfloat uwFactor, jbyteArray outQ8J) {
  if (!yBufJ || !uBufJ || !vBufJ || !coordsJ || !outQ8J ||
      count <= 0 || offset < 0 || width < 16 || height < 16 ||
      yStride < width || uvStride <= 0 || uvPixelStride <= 0) {
    return JNI_FALSE;
  }
  const auto *yPtr = static_cast<const uint8_t *>(env->GetDirectBufferAddress(yBufJ));
  const auto *uPtr = static_cast<const uint8_t *>(env->GetDirectBufferAddress(uBufJ));
  const auto *vPtr = static_cast<const uint8_t *>(env->GetDirectBufferAddress(vBufJ));
  if (!yPtr || !uPtr || !vPtr) {
    return JNI_FALSE;
  }
  const jlong yCap = env->GetDirectBufferCapacity(yBufJ);
  const jlong uCap = env->GetDirectBufferCapacity(uBufJ);
  const jlong vCap = env->GetDirectBufferCapacity(vBufJ);
  const int effYLim = static_cast<int>(std::min<jlong>(yCap, std::max<jint>(0, yLimit)));
  const int effULim = static_cast<int>(std::min<jlong>(uCap, std::max<jint>(0, uLimit)));
  const int effVLim = static_cast<int>(std::min<jlong>(vCap, std::max<jint>(0, vLimit)));
  if (effYLim <= 0 || effULim <= 0 || effVLim <= 0) {
    return JNI_FALSE;
  }
  const jsize coordsLen = env->GetArrayLength(coordsJ);
  const jsize outLen = env->GetArrayLength(outQ8J);
  if (offset + count * 2 > coordsLen || count > outLen) {
    return JNI_FALSE;
  }

  thread_local std::vector<float> coords;
  thread_local std::vector<uint8_t> q8Out;
  coords.resize(static_cast<size_t>(count) * 2u);
  q8Out.resize(static_cast<size_t>(count));
  env->GetFloatArrayRegion(coordsJ, offset, count * 2, coords.data());
  if (env->ExceptionCheck()) return JNI_FALSE;

  const int w = static_cast<int>(width);
  const int h = static_cast<int>(height);
  const int wMax = w - 1;
  const int hMax = h - 1;
  const float scale = std::max(0.6f, static_cast<float>(std::max(w, h)) / 960.0f);
  const int midDist = std::max(2, laser_ridge_filter::kRoundToInt(2.5f * scale));
  const int shDist = std::max(4, laser_ridge_filter::kRoundToInt(6.5f * scale));
  const float maxSegGap2 = (16.0f * scale) * (16.0f * scale);
  const float uwF = std::isfinite(uwFactor) ? uwFactor : 1.0f;

  float minX = std::numeric_limits<float>::infinity();
  float maxX = -std::numeric_limits<float>::infinity();
  float minY = std::numeric_limits<float>::infinity();
  float maxY = -std::numeric_limits<float>::infinity();
  float minInY = std::numeric_limits<float>::infinity();
  float maxInY = -std::numeric_limits<float>::infinity();
  bool hasInBounds = false;
  for (int i = 0; i < count; ++i) {
    const float px = coords[static_cast<size_t>(i) * 2u];
    const float py = coords[static_cast<size_t>(i) * 2u + 1u];
    if (!std::isfinite(px) || !std::isfinite(py)) continue;
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
    if (px >= 0.0f && px < static_cast<float>(w) && py >= 0.0f && py < static_cast<float>(h)) {
      if (py < minInY) minInY = py;
      if (py > maxInY) maxInY = py;
      hasInBounds = true;
    }
  }
  const float globalNx = ((maxX - minX) >= (maxY - minY)) ? 0.0f : 1.0f;
  const float globalNy = ((maxX - minX) >= (maxY - minY)) ? 1.0f : 0.0f;

  // Zero-copy fast path: borrow the HOST_CACHED Wide YUV band already staged on this exact frame
  // by GPU `LaserStripeFilter`, eliminating 15k-22k random uncached Camera2 gralloc loads/frame.
  laser_ridge_filter::QualityYuvView yuv{
      yPtr, uPtr, vPtr,
      effYLim, effULim, effVLim,
      0, 0,
      w, h,
      static_cast<int>(yStride),
      static_cast<int>(uvStride),
      static_cast<int>(uvPixelStride),
  };
  if (hasInBounds) {
    const int needPad = shDist + 2;
    const int needYRowLo = laser_ridge_filter::clampInt(
        static_cast<int>(std::floor(minInY)) - needPad, 0, hMax);
    const int needYRowHi = laser_ridge_filter::clampInt(
        static_cast<int>(std::ceil(maxInY)) + needPad, needYRowLo, hMax);
    bool borrowedRust = false;
    if (std::max(w, h) > rust_wide_yuv_cache::kHighResMinDim) {
      const int uvInt = rust_wide_yuv_cache::detectUvInterleaved(
          uPtr, vPtr, static_cast<int>(uvPixelStride));
      rust_wide_yuv_cache::BorrowedWideYuv rb;
      if (uvInt != 0 &&
          rust_wide_yuv_cache::tryBorrow(
              yPtr, w, h, static_cast<int>(yStride), static_cast<int>(uvStride), uvInt, rb)) {
        const int needUvLo = needYRowLo >> 1;
        const int needUvHi = needYRowHi >> 1;
        if (needYRowLo >= rb.yRowBase && needYRowHi <= rb.yRowHi &&
            needUvLo >= rb.uvRowBase && needUvHi <= rb.uvRowHi &&
            rb.uvValidBytes > 1) {
          yuv.y = rb.y;
          yuv.u = (uvInt == 1) ? rb.uv : (rb.uv + 1);
          yuv.v = (uvInt == 1) ? (rb.uv + 1) : rb.uv;
          yuv.yLimit = rb.yValidBytes;
          yuv.uLimit = rb.uvValidBytes - 1;
          yuv.vLimit = rb.uvValidBytes - 1;
          yuv.yRowBase = rb.yRowBase;
          yuv.uvRowBase = rb.uvRowBase;
          borrowedRust = true;
        }
      }
    }
    if (!borrowedRust) {
      supervins::VkComputeHub::CachedWideYuvBand cachedBand;
      if (supervins::VkComputeHub::instance().tryBorrowCachedWideYuvBand(
              yPtr, w, h, static_cast<int>(yStride), static_cast<int>(uvStride),
              static_cast<int>(uvPixelStride), needYRowLo, needYRowHi, cachedBand)) {
        yuv.y = cachedBand.y;
        yuv.u = cachedBand.u;
        yuv.v = cachedBand.v;
        yuv.yLimit = cachedBand.yBandLen;
        yuv.uLimit = cachedBand.uvBandLen;
        yuv.vLimit = cachedBand.uvBandLen;
        yuv.yRowBase = cachedBand.yRowBase;
        yuv.uvRowBase = cachedBand.uvRowBase;
      }
    }
  }

  for (int i = 0; i < count; ++i) {
    const float px = coords[static_cast<size_t>(i) * 2u];
    const float py = coords[static_cast<size_t>(i) * 2u + 1u];
    if (!std::isfinite(px) || !std::isfinite(py) ||
        px < 0.0f || px >= static_cast<float>(w) ||
        py < 0.0f || py >= static_cast<float>(h)) {
      q8Out[static_cast<size_t>(i)] = laser_ridge_filter::MIN_QUALITY_Q8;
      continue;
    }

    int i0 = i;
    for (int k = 1; k <= 2; ++k) {
      const int prev = i - k;
      if (prev < 0) break;
      const float dx = coords[static_cast<size_t>(prev) * 2u] - coords[static_cast<size_t>(prev + 1) * 2u];
      const float dy = coords[static_cast<size_t>(prev) * 2u + 1u] - coords[static_cast<size_t>(prev + 1) * 2u + 1u];
      if (!std::isfinite(dx) || !std::isfinite(dy) || dx * dx + dy * dy > maxSegGap2) break;
      i0 = prev;
    }
    int i1 = i;
    for (int k = 1; k <= 2; ++k) {
      const int next = i + k;
      if (next >= count) break;
      const float dx = coords[static_cast<size_t>(next) * 2u] - coords[static_cast<size_t>(next - 1) * 2u];
      const float dy = coords[static_cast<size_t>(next) * 2u + 1u] - coords[static_cast<size_t>(next - 1) * 2u + 1u];
      if (!std::isfinite(dx) || !std::isfinite(dy) || dx * dx + dy * dy > maxSegGap2) break;
      i1 = next;
    }
    const float tx = coords[static_cast<size_t>(i1) * 2u] - coords[static_cast<size_t>(i0) * 2u];
    const float ty = coords[static_cast<size_t>(i1) * 2u + 1u] - coords[static_cast<size_t>(i0) * 2u + 1u];
    const float tlen2 = tx * tx + ty * ty;
    float nx, ny;
    if (tlen2 > 4.0f) {
      const float invLen = 1.0f / std::sqrt(tlen2);
      nx = -ty * invLen;
      ny = tx * invLen;
    } else {
      nx = globalNx;
      ny = globalNy;
    }

    const uint32_t c0 = laser_ridge_filter::sampleRgbFastView(
        yuv,
        laser_ridge_filter::clampInt(laser_ridge_filter::kRoundToInt(px), 0, wMax),
        laser_ridge_filter::clampInt(laser_ridge_filter::kRoundToInt(py), 0, hMax));
    const uint32_t ml = laser_ridge_filter::sampleRgbFastView(
        yuv,
        laser_ridge_filter::clampInt(laser_ridge_filter::kRoundToInt(px - nx * static_cast<float>(midDist)), 0, wMax),
        laser_ridge_filter::clampInt(laser_ridge_filter::kRoundToInt(py - ny * static_cast<float>(midDist)), 0, hMax));
    const uint32_t mr = laser_ridge_filter::sampleRgbFastView(
        yuv,
        laser_ridge_filter::clampInt(laser_ridge_filter::kRoundToInt(px + nx * static_cast<float>(midDist)), 0, wMax),
        laser_ridge_filter::clampInt(laser_ridge_filter::kRoundToInt(py + ny * static_cast<float>(midDist)), 0, hMax));
    const uint32_t sl = laser_ridge_filter::sampleRgbFastView(
        yuv,
        laser_ridge_filter::clampInt(laser_ridge_filter::kRoundToInt(px - nx * static_cast<float>(shDist)), 0, wMax),
        laser_ridge_filter::clampInt(laser_ridge_filter::kRoundToInt(py - ny * static_cast<float>(shDist)), 0, hMax));
    const uint32_t sr = laser_ridge_filter::sampleRgbFastView(
        yuv,
        laser_ridge_filter::clampInt(laser_ridge_filter::kRoundToInt(px + nx * static_cast<float>(shDist)), 0, wMax),
        laser_ridge_filter::clampInt(laser_ridge_filter::kRoundToInt(py + ny * static_cast<float>(shDist)), 0, hMax));

    const int y0 = static_cast<int>((c0 >> 24) & 0xffu);
    const int r0 = static_cast<int>((c0 >> 16) & 0xffu);
    const int g0 = static_cast<int>((c0 >> 8) & 0xffu);
    const int b0 = static_cast<int>(c0 & 0xffu);
    const int yMl = static_cast<int>((ml >> 24) & 0xffu);
    const int rMl = static_cast<int>((ml >> 16) & 0xffu);
    const int gMl = static_cast<int>((ml >> 8) & 0xffu);
    const int bMl = static_cast<int>(ml & 0xffu);
    const int yMr = static_cast<int>((mr >> 24) & 0xffu);
    const int rMr = static_cast<int>((mr >> 16) & 0xffu);
    const int gMr = static_cast<int>((mr >> 8) & 0xffu);
    const int bMr = static_cast<int>(mr & 0xffu);
    const int ySl = static_cast<int>((sl >> 24) & 0xffu);
    const int rSl = static_cast<int>((sl >> 16) & 0xffu);
    const int gSl = static_cast<int>((sl >> 8) & 0xffu);
    const int bSl = static_cast<int>(sl & 0xffu);
    const int ySr = static_cast<int>((sr >> 24) & 0xffu);
    const int rSr = static_cast<int>((sr >> 16) & 0xffu);
    const int gSr = static_cast<int>((sr >> 8) & 0xffu);
    const int bSr = static_cast<int>(sr & 0xffu);

    bool isGreen;
    if (mode == laser_ridge_filter::MODE_GREEN) {
      isGreen = true;
    } else if (mode == laser_ridge_filter::MODE_RED) {
      isGreen = false;
    } else {
      const int gScore = laser_ridge_filter::greenResponse(r0, g0, b0) + std::max(0, g0 - r0);
      const int rScore = laser_ridge_filter::redResponse(r0, g0, b0) + std::max(0, r0 - g0);
      isGreen = (gScore > rScore);
    }

    const int resp0 = isGreen ? laser_ridge_filter::greenResponse(r0, g0, b0) : laser_ridge_filter::redResponse(r0, g0, b0);
    const int respMl = isGreen ? laser_ridge_filter::greenResponse(rMl, gMl, bMl) : laser_ridge_filter::redResponse(rMl, gMl, bMl);
    const int respMr = isGreen ? laser_ridge_filter::greenResponse(rMr, gMr, bMr) : laser_ridge_filter::redResponse(rMr, gMr, bMr);
    const int respSl = isGreen ? laser_ridge_filter::greenResponse(rSl, gSl, bSl) : laser_ridge_filter::redResponse(rSl, gSl, bSl);
    const int respSr = isGreen ? laser_ridge_filter::greenResponse(rSr, gSr, bSr) : laser_ridge_filter::redResponse(rSr, gSr, bSr);

    const int dom0 = isGreen ? g0 : r0;
    const int domMl = isGreen ? gMl : rMl;
    const int domMr = isGreen ? gMr : rMr;
    const int domSl = isGreen ? gSl : rSl;
    const int domSr = isGreen ? gSr : rSr;

    const int maxShResp = std::max(respSl, respSr);
    const int maxShDom = std::max(domSl, domSr);
    const int maxShY = std::max(ySl, ySr);
    const int peakResp = (y0 >= 215) ? std::max(resp0, std::max(respMl, respMr)) : resp0;
    const float dResp = static_cast<float>(std::max(0, peakResp - maxShResp));
    const float dDom = static_cast<float>(std::max(0, dom0 - maxShDom));
    const float dY = static_cast<float>(std::max(0, y0 - maxShY));
    const float prom = std::max(dResp, std::max(dDom, (y0 >= 215) ? dY : (dY * 0.65f)));
    const float contrastRatio = prom / (prom + static_cast<float>(maxShResp) + 1.0f);
    const float snrNorm = laser_ridge_filter::clampFloat(
        (prom / 110.0f) * (0.45f + 0.55f * contrastRatio), 0.15f, 1.0f);

    const float bgDom = static_cast<float>(domSl + domSr) * 0.5f;
    const float bgY = static_cast<float>(ySl + ySr) * 0.5f;
    const float sig0 = std::max(
        static_cast<float>(resp0),
        std::max(std::max(0.0f, static_cast<float>(dom0) - bgDom),
                 (y0 >= 210) ? std::max(0.0f, static_cast<float>(y0) - bgY) : 0.0f));
    const float sigMl = std::max(
        static_cast<float>(respMl),
        std::max(std::max(0.0f, static_cast<float>(domMl) - bgDom),
                 (yMl >= 210) ? std::max(0.0f, static_cast<float>(yMl) - bgY) : 0.0f));
    const float sigMr = std::max(
        static_cast<float>(respMr),
        std::max(std::max(0.0f, static_cast<float>(domMr) - bgDom),
                 (yMr >= 210) ? std::max(0.0f, static_cast<float>(yMr) - bgY) : 0.0f));
    const float midRatio = (sig0 > 1.0f) ? (((sigMl + sigMr) * 0.5f) / sig0) : 1.0f;
    const float excessWidth = laser_ridge_filter::clampFloat(midRatio - 0.45f, 0.0f, 0.75f);
    float widthFactor = laser_ridge_filter::clampFloat(1.0f - excessWidth * 0.70f, 0.35f, 1.0f);
    if (y0 >= 238 && yMl >= 225 && yMr >= 225) {
      widthFactor *= 0.75f;
    }

    const float bgMaxY = std::max(32.0f, static_cast<float>(std::max(ySl, ySr)));
    const float bgStep = std::fabs(static_cast<float>(ySl - ySr)) / bgMaxY;
    const float coreLiftY = std::max(32.0f, static_cast<float>(y0) - bgY);
    const float lumaAsym = std::fabs(static_cast<float>(yMl - yMr)) / coreLiftY;
    const float edgePenalty = laser_ridge_filter::clampFloat(
        1.0f -
            0.65f * std::max(0.0f, bgStep - 0.25f) / 0.55f -
            0.45f * std::max(0.0f, lumaAsym - 0.30f) / 0.55f,
        0.20f, 1.0f);

    const float q = laser_ridge_filter::clampFloat(
        snrNorm * widthFactor * edgePenalty * uwF, 0.10f, 1.0f);
    q8Out[static_cast<size_t>(i)] = static_cast<uint8_t>(
        laser_ridge_filter::clampInt(static_cast<int>(q * 255.0f), 1, 255));
  }

  env->SetByteArrayRegion(outQ8J, 0, count, reinterpret_cast<const jbyte *>(q8Out.data()));
  return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
}

#endif  // STEREO_LASER_HOST_TEST
