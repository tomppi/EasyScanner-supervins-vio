#ifndef STEREO_LASER_HOST_TEST
#include <android/log.h>
#include <dlfcn.h>
#include <jni.h>
#include "vk_compute_hub.h"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#include "cpu_topology.h"

namespace stereo_laser {

constexpr int MODE_RED = 0;
constexpr int MODE_GREEN = 1;
constexpr int MODE_AUTO = 2;

constexpr double MAX_RAY_MISS_M = 0.004;
constexpr int MIN_UW_PEAK_SCORE = 28;
constexpr int MIN_UW_CONTRAST = 16;
constexpr float MAX_SHOULDER_RATIO = 0.78f;
constexpr int EPIPOLAR_POLYLINE_SEGS = 8;
constexpr int PARALLEL_MIN_RAYS = 64;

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

/// Persistent 2-worker + calling-thread (3-thread) pool for parallel stereo laser ops.
/// Zero per-frame std::thread allocations; bit-for-bit identical deterministic output order.
/// Uses an active-participant barrier so calling thread (es-proc) never stalls waiting for
/// asleep/preempted helper threads that did not join before all chunks were consumed.
class StereoLaserPool {
 public:
  using RangeFn = void (*)(const void *, int, int);

  static StereoLaserPool &instance() {
    static StereoLaserPool pool;
    return pool;
  }

  void runRange(const void *ctx, int count, RangeFn fn) {
    if (count < PARALLEL_MIN_RAYS || workers_.empty()) {
      fn(ctx, 0, count);
      return;
    }
    std::lock_guard<std::mutex> call_lk(call_mtx_);
    {
      std::lock_guard<std::mutex> lk(mtx_);
      active_ctx_ = ctx;
      active_count_ = count;
      active_fn_ = fn;
      next_idx_.store(0, std::memory_order_relaxed);
      active_participants_.store(1, std::memory_order_release);
      ++epoch_;
    }
    cv_.notify_all();

    // Calling thread (BIG_LASER) processes full 24-ray chunks immediately while awake LITTLE
    // workers steal 6-ray micro-chunks (<30 us each); close the non-blocking join gate as soon as
    // chunks run out so any sleeping/busy LITTLE worker adds 0 ns stall to es-proc.
    runSlices(ctx, fn, count, kCallerChunkRays);

    {
      std::lock_guard<std::mutex> lk(mtx_);
      active_ctx_ = nullptr;
      active_count_ = 0;
      active_fn_ = nullptr;
    }
    if (active_participants_.fetch_sub(1, std::memory_order_acq_rel) > 1) {
      std::unique_lock<std::mutex> dlk(done_mtx_);
      done_cv_.wait(dlk, [this] {
        return active_participants_.load(std::memory_order_acquire) == 0;
      });
    }
  }

  void run(const TriangulateContext &ctx) {
    runRange(&ctx, ctx.wideCount, &triangulateThunk);
  }

 private:
  static constexpr int kCallerChunkRays = 24;
  static constexpr int kWorkerChunkRays = 6;

  static void triangulateThunk(const void *p, int beginIdx, int endIdx) {
    processRayRange(*static_cast<const TriangulateContext *>(p), beginIdx, endIdx);
  }

  StereoLaserPool() {
    // Keep PRIME (cpu7) parked idle for thermal headroom and execute lightweight CPU Phase-2
    // stereo laser math inline on es-proc (BIG_LASER) with zero extra worker wakeups.
    // (Phase-1 epipolar scan runs on Adreno 740 Vulkan compute.)
  }

  ~StereoLaserPool() {
    {
      std::lock_guard<std::mutex> lk(mtx_);
      stop_ = true;
      ++epoch_;
    }
    cv_.notify_all();
    for (auto &t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  void runSlices(const void *ctx, RangeFn fn, int n, int chunkRays) {
    if (!ctx || !fn || n <= 0) return;
    const int step = std::max(1, chunkRays);
    for (;;) {
      const int start = next_idx_.fetch_add(step, std::memory_order_relaxed);
      if (start >= n) break;
      const int end = std::min(n, start + step);
      fn(ctx, start, end);
    }
  }

  void workerLoop(int idx) {
    char tag[24];
    std::snprintf(tag, sizeof(tag), "st-laser-%d", idx);
    // Pin stereo laser helpers exclusively to PRIME (multi-PRIME SoCs only; 0 workers on 1-core PRIME).
    supervins::pinCurrentThreadToCluster(supervins::CpuCluster::BIG_LASER, tag, -5);
    uint64_t seenEpoch = 0;
    for (;;) {
      const void *wCtx = nullptr;
      RangeFn wFn = nullptr;
      int wCount = 0;
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [this, seenEpoch] { return stop_ || epoch_ != seenEpoch; });
        if (stop_) break;
        seenEpoch = epoch_;
        if (active_ctx_ != nullptr &&
            next_idx_.load(std::memory_order_relaxed) < active_count_) {
          wCtx = active_ctx_;
          wFn = active_fn_;
          wCount = active_count_;
          active_participants_.fetch_add(1, std::memory_order_acq_rel);
        }
      }
      if (wCtx != nullptr) {
        runSlices(wCtx, wFn, wCount, kWorkerChunkRays);
        if (active_participants_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> dlk(done_mtx_);
          done_cv_.notify_one();
        }
      }
    }
  }

  std::mutex call_mtx_;
  std::mutex mtx_;
  std::condition_variable cv_;
  std::mutex done_mtx_;
  std::condition_variable done_cv_;
  uint64_t epoch_ = 0;
  bool stop_ = false;
  const void *active_ctx_ = nullptr;
  int active_count_ = 0;
  RangeFn active_fn_ = nullptr;
  std::atomic<int> next_idx_{0};
  std::atomic<int> active_participants_{0};
  std::vector<std::thread> workers_;
};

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

  if (allowParallel && ctx.wideCount >= PARALLEL_MIN_RAYS) {
    StereoLaserPool::instance().run(ctx);
  } else {
    processRayRange(ctx, 0, ctx.wideCount);
  }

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

constexpr int MIN_UW_GATE_SCORE = 14;
constexpr int MIN_UW_GATE_CONTRAST = 8;
constexpr int MAX_GATE_PEAKS = 4;
constexpr int MAX_GATE_PROF_LEN = 81;

// Exact integer BT.601 UW laser sample for the live plane reflection gate (`UWv4`),
// bit-for-bit identical to `StereoLaserTriangulator.sampleUwPlaneLaser`.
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

struct UwPlaneGateContext {
  const float *widePx = nullptr;
  int rawCount = 0;
  CamModel wideCam;
  CamModel uwCam;
  UwFrameView uw{};
  double tUwW[16] = {};
  double planeNx = 1.0, planeNy = 0.0, planeNz = 0.0, planeDMm = 40.0;
  int mode = MODE_RED;
  bool hasDiffRs = false;
  double wideSkewSec = 0.0;
  double uwSkewSec = 0.0;
  double omegaW[3] = {0.0, 0.0, 0.0};
  double velW[3] = {0.0, 0.0, 0.0};

  // Output arrays: outPkCount[i] = -1 for outOfFov, else 0..4.
  int8_t *outPkCount = nullptr;
  double *outPkS = nullptr;
  double *outPkU = nullptr;
  double *outPkV = nullptr;
  int32_t *outPkSc = nullptr;
  int8_t *outPkPar = nullptr;
};

inline void processUwPlaneGateRange(const UwPlaneGateContext &ctx, int beginIdx, int endIdx) {
  const double uwScale = std::clamp(static_cast<double>(ctx.uw.w) / 960.0, 1.0, 2.0);
  const double wideScale = std::clamp(
      static_cast<double>(std::max(ctx.wideCam.w, ctx.wideCam.h)) / 960.0, 0.6, 2.5);
  const double fovMargin = 4.0 * uwScale;
  const int searchHalf = std::clamp(static_cast<int>(std::floor(18.0 * uwScale + 0.5)), 16, 40);
  const int profLen = 2 * searchHalf + 1;
  const int sh1 = std::max(5, static_cast<int>(std::floor(6.0 * uwScale + 0.5)));
  const int sh2 = std::max(8, static_cast<int>(std::floor(10.0 * uwScale + 0.5)));
  const double sh1D = static_cast<double>(sh1);
  const double sh2D = static_cast<double>(sh2);
  const int smR = (uwScale >= 1.5) ? 2 : 1;
  const double mergeSep = 2.5 * uwScale;
  const double earlyExitCap = 11.0 * uwScale;
  const int stepChk = std::max(2, static_cast<int>(std::floor(2.0 * uwScale + 0.5)));
  const int perpOrder[5] = {
      0,
      (uwScale >= 1.5) ? -2 : -1,
      (uwScale >= 1.5) ? 2 : 1,
      (uwScale >= 1.5) ? -4 : -2,
      (uwScale >= 1.5) ? 4 : 2,
  };
  const int tangentStep = std::clamp(static_cast<int>(std::floor(3.0 * wideScale + 0.5)), 2, 6);
  const double minTanLen = 2.0 * wideScale;
  const double maxTanLen = 40.0 * wideScale;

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
  double tRow[16];

  for (int i = beginIdx; i < endIdx; ++i) {
    ctx.outPkCount[i] = 0;
    const double uW = static_cast<double>(ctx.widePx[i * 2]);
    const double vW = static_cast<double>(ctx.widePx[i * 2 + 1]);
    if (!std::isfinite(uW) || !std::isfinite(vW)) {
      continue;
    }
    double dxW = 0.0, dyW = 0.0;
    undistortPixel(uW, vW, ctx.wideCam, dxW, dyW);
    const double denom = ctx.planeNx * dxW + ctx.planeNy * dyW + ctx.planeNz;
    if (!std::isfinite(denom) || std::fabs(denom) <= 0.025) {
      continue;
    }
    const double zMm = ctx.planeDMm / denom;
    if (!std::isfinite(zMm) || zMm < 50.0 || zMm > 1600.0) {
      continue;
    }
    const double zM = zMm * 0.001;

    const double *tUse = ctx.tUwW;
    double uMid = 0.0, vMid = 0.0;
    if (!projectWideRayPointToUw(dxW, dyW, zM, tUse, ctx.uwCam, uMid, vMid)) {
      ctx.outPkCount[i] = -1;
      continue;
    }
    if (ctx.hasDiffRs) {
      const double vUw0 = std::clamp(vMid, 0.0, static_cast<double>(ctx.uw.h - 1));
      const double dtRow = (vUw0 / static_cast<double>(ctx.uw.h) - 0.5) * ctx.uwSkewSec -
                           (vW / static_cast<double>(ctx.wideCam.h) - 0.5) * ctx.wideSkewSec;
      if (std::fabs(dtRow) > 1e-5) {
        compensateSyncTransformSe3(ctx.tUwW, dtRow, ctx.omegaW, ctx.velW, tRow);
        tUse = tRow;
        if (!projectWideRayPointToUw(dxW, dyW, zM, tUse, ctx.uwCam, uMid, vMid)) {
          ctx.outPkCount[i] = -1;
          continue;
        }
      }
    }

    if (uMid < fovMargin || uMid >= static_cast<double>(ctx.uw.w) - 1.0 - fovMargin ||
        vMid < fovMargin || vMid >= static_cast<double>(ctx.uw.h) - 1.0 - fovMargin) {
      ctx.outPkCount[i] = -1;
      continue;
    }

    const double zNear = std::max(0.05, zM - 0.020);
    const double zFar = zM + 0.020;
    double nearU = 0.0, nearV = 0.0, farU = 0.0, farV = 0.0;
    double tx = 1.0, ty = 0.0;
    if (projectWideRayPointToUw(dxW, dyW, zNear, tUse, ctx.uwCam, nearU, nearV) &&
        projectWideRayPointToUw(dxW, dyW, zFar, tUse, ctx.uwCam, farU, farV)) {
      const double du = farU - nearU;
      const double dv = farV - nearV;
      const double segLen = std::sqrt(du * du + dv * dv);
      if (std::isfinite(segLen) && segLen > 1e-4) {
        tx = du / segLen;
        ty = dv / segLen;
      }
    }
    const double px = -ty;
    const double py = tx;

    bool wideParallelToEpi = false;
    const int i0 = std::max(0, i - tangentStep);
    const int i1 = std::min(ctx.rawCount - 1, i + tangentStep);
    if (i1 > i0) {
      const double wx = static_cast<double>(ctx.widePx[i1 * 2] - ctx.widePx[i0 * 2]);
      const double wy = static_cast<double>(ctx.widePx[i1 * 2 + 1] - ctx.widePx[i0 * 2 + 1]);
      const double wl = std::sqrt(wx * wx + wy * wy);
      if (wl >= minTanLen && wl <= maxTanLen && std::fabs(wx * tx + wy * ty) >= 0.85 * wl) {
        wideParallelToEpi = true;
      }
    }

    int foundN = 0;
    for (int pIdx = 0; pIdx < 5; ++pIdx) {
      const int po = perpOrder[pIdx];
      const double bu = uMid + px * po;
      const double bv = vMid + py * po;
      for (int k = 0; k < profLen; ++k) {
        const int s = k - searchHalf;
        const FastLaserSample smp = sampleUwPlaneLaserFast(
            ctx.uw, static_cast<int>(bu + tx * s + 0.5), static_cast<int>(bv + ty * s + 0.5), ctx.mode);
        scs[k] = smp.score;
        chs[k] = smp.chroma;
        yvs[k] = smp.yv;
      }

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
        double wsum = 0.0;
        for (int d = -smR; d <= smR; ++d) {
          const int j = std::clamp(k + d, 0, profLen - 1);
          const double w = static_cast<double>(smR + 1 - std::abs(d));
          sum += w * en[j];
          wsum += w;
        }
        enSm[k] = sum / wsum;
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
              ctx.uw, static_cast<int>(bu - px * sh1D + 0.5), static_cast<int>(bv - py * sh1D + 0.5), ctx.mode);
          const FastLaserSample sL2 = sampleUwPlaneLaserFast(
              ctx.uw, static_cast<int>(bu - px * sh2D + 0.5), static_cast<int>(bv - py * sh2D + 0.5), ctx.mode);
          const FastLaserSample sR1 = sampleUwPlaneLaserFast(
              ctx.uw, static_cast<int>(bu + px * sh1D + 0.5), static_cast<int>(bv + py * sh1D + 0.5), ctx.mode);
          const FastLaserSample sR2 = sampleUwPlaneLaserFast(
              ctx.uw, static_cast<int>(bu + px * sh2D + 0.5), static_cast<int>(bv + py * sh2D + 0.5), ctx.mode);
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
    ctx.outPkCount[i] = static_cast<int8_t>(storeN);
    const int base = i * MAX_GATE_PEAKS;
    for (int k = 0; k < storeN; ++k) {
      ctx.outPkS[base + k] = candS[k];
      ctx.outPkU[base + k] = candU[k];
      ctx.outPkV[base + k] = candV[k];
      ctx.outPkSc[base + k] = candSc[k];
      ctx.outPkPar[base + k] = candPar[k] ? 1 : 0;
    }
  }
}

inline void uwPlaneGateThunk(const void *p, int beginIdx, int endIdx) {
  processUwPlaneGateRange(*static_cast<const UwPlaneGateContext *>(p), beginIdx, endIdx);
}

inline void scanUwPlaneGateBatch(const UwPlaneGateContext &ctx, bool allowParallel) {
  if (ctx.rawCount <= 0) return;
  if (allowParallel && ctx.rawCount >= PARALLEL_MIN_RAYS) {
    StereoLaserPool::instance().runRange(&ctx, ctx.rawCount, &uwPlaneGateThunk);
  } else {
    processUwPlaneGateRange(ctx, 0, ctx.rawCount);
  }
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

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeUwPlaneGateScan(
    JNIEnv *env, jclass,
    jfloatArray widePxJ, jint wideOffset, jint rawCount,
    jdoubleArray wideCam19J,
    jbyteArray uwYJ, jbyteArray uwUJ, jbyteArray uwVJ,
    jint uwW, jint uwH, jint uwYStride, jint uwUvStride, jint uwUvPixStride,
    jdoubleArray uwCam11J,
    jdoubleArray tUwFromWide16J,
    jdouble planeNx, jdouble planeNy, jdouble planeNz, jdouble planeDMm,
    jint mode,
    jbyteArray outPkCountByteJ,
    jdoubleArray outPkSJ,
    jdoubleArray outPkUJ,
    jdoubleArray outPkVJ,
    jintArray outPkScJ,
    jbyteArray outPkParByteJ) {
  if (!widePxJ || !wideCam19J || !uwYJ || !uwUJ || !uwVJ || !uwCam11J || !tUwFromWide16J ||
      !outPkCountByteJ || !outPkSJ || !outPkUJ || !outPkVJ || !outPkScJ || !outPkParByteJ ||
      rawCount <= 0 || uwW < 32 || uwH < 32 || uwYStride <= 0 || uwUvStride <= 0 || uwUvPixStride <= 0) {
    return JNI_FALSE;
  }
  if (!std::isfinite(planeNx) || !std::isfinite(planeNy) || !std::isfinite(planeNz) ||
      !std::isfinite(planeDMm) || std::fabs(planeDMm) < 15.0) {
    return JNI_FALSE;
  }
  const jsize widePxLen = env->GetArrayLength(widePxJ);
  if (wideOffset < 0 || wideOffset + rawCount * 2 > widePxLen) return JNI_FALSE;
  const jsize wideCamLen = env->GetArrayLength(wideCam19J);
  if (wideCamLen < 11 || env->GetArrayLength(uwCam11J) < 11 || env->GetArrayLength(tUwFromWide16J) < 16) {
    return JNI_FALSE;
  }
  const jsize needSlots = rawCount * stereo_laser::MAX_GATE_PEAKS;
  if (env->GetArrayLength(outPkCountByteJ) < rawCount ||
      env->GetArrayLength(outPkSJ) < needSlots ||
      env->GetArrayLength(outPkUJ) < needSlots ||
      env->GetArrayLength(outPkVJ) < needSlots ||
      env->GetArrayLength(outPkScJ) < needSlots ||
      env->GetArrayLength(outPkParByteJ) < needSlots) {
    return JNI_FALSE;
  }

  double wCamArr[19] = {0.0};
  double uCamArr[11];
  stereo_laser::UwPlaneGateContext ctx;
  const jsize wideCopyLen = wideCamLen >= 19 ? 19 : 11;
  env->GetDoubleArrayRegion(wideCam19J, 0, wideCopyLen, wCamArr);
  env->GetDoubleArrayRegion(uwCam11J, 0, 11, uCamArr);
  env->GetDoubleArrayRegion(tUwFromWide16J, 0, 16, ctx.tUwW);
  if (env->ExceptionCheck()) return JNI_FALSE;

  ctx.wideCam.load(wCamArr);
  ctx.uwCam.load(uCamArr);
  if (ctx.wideCam.fx <= 10.0 || ctx.wideCam.fy <= 10.0 || ctx.uwCam.fx <= 10.0 || ctx.uwCam.fy <= 10.0) {
    return JNI_FALSE;
  }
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

  const jsize yLen = env->GetArrayLength(uwYJ);
  const jsize uLen = env->GetArrayLength(uwUJ);
  const jsize vLen = env->GetArrayLength(uwVJ);
  if (yLen <= 0 || uLen <= 0 || vLen <= 0) return JNI_FALSE;

  thread_local std::vector<float> widePx;
  thread_local std::vector<uint8_t> yBuf, uBuf, vBuf;
  thread_local std::vector<int8_t> outCnt, outPar;
  thread_local std::vector<double> outS, outU, outV;
  thread_local std::vector<int32_t> outSc;

  widePx.resize(static_cast<size_t>(rawCount) * 2u);
  env->GetFloatArrayRegion(widePxJ, wideOffset, rawCount * 2, widePx.data());
  if (env->ExceptionCheck()) return JNI_FALSE;

  // Compute exact UW row ROI [minUwRow..maxUwRow] touched by projected Wide laser rays so we copy
  // only the active horizontal band (~0.6-1.2 MB in portrait) instead of all 5.53 MB of 1920x1440 YUV.
  const double uwScalePre = std::clamp(static_cast<double>(uwW) / 960.0, 1.0, 2.0);
  const double fovMarginPre = 4.0 * uwScalePre;
  const int searchHalfPre = std::clamp(static_cast<int>(std::floor(18.0 * uwScalePre + 0.5)), 16, 40);
  const int sh2Pre = std::max(8, static_cast<int>(std::floor(10.0 * uwScalePre + 0.5)));
  const int rowPad = searchHalfPre + sh2Pre + 12;
  int minUwRow = static_cast<int>(uwH);
  int maxUwRow = -1;
  double tRowPre[16];
  for (int i = 0; i < static_cast<int>(rawCount); ++i) {
    const double uW = static_cast<double>(widePx[i * 2]);
    const double vW = static_cast<double>(widePx[i * 2 + 1]);
    if (!std::isfinite(uW) || !std::isfinite(vW)) continue;
    double dxW = 0.0, dyW = 0.0;
    stereo_laser::undistortPixel(uW, vW, ctx.wideCam, dxW, dyW);
    const double denom = static_cast<double>(planeNx) * dxW +
                         static_cast<double>(planeNy) * dyW +
                         static_cast<double>(planeNz);
    if (!std::isfinite(denom) || std::fabs(denom) <= 0.025) continue;
    const double zMm = static_cast<double>(planeDMm) / denom;
    if (!std::isfinite(zMm) || zMm < 50.0 || zMm > 1600.0) continue;
    const double zM = zMm * 0.001;
    double uMid = 0.0, vMid = 0.0;
    if (!stereo_laser::projectWideRayPointToUw(dxW, dyW, zM, ctx.tUwW, ctx.uwCam, uMid, vMid)) continue;
    if (ctx.hasDiffRs) {
      const double vUw0 = std::clamp(vMid, 0.0, static_cast<double>(uwH - 1));
      const double dtRow = (vUw0 / static_cast<double>(uwH) - 0.5) * ctx.uwSkewSec -
                           (vW / static_cast<double>(ctx.wideCam.h) - 0.5) * ctx.wideSkewSec;
      if (std::fabs(dtRow) > 1e-5) {
        stereo_laser::compensateSyncTransformSe3(ctx.tUwW, dtRow, ctx.omegaW, ctx.velW, tRowPre);
        if (!stereo_laser::projectWideRayPointToUw(dxW, dyW, zM, tRowPre, ctx.uwCam, uMid, vMid)) continue;
      }
    }
    if (uMid < fovMarginPre || uMid >= static_cast<double>(uwW) - 1.0 - fovMarginPre ||
        vMid < fovMarginPre || vMid >= static_cast<double>(uwH) - 1.0 - fovMarginPre) {
      continue;
    }
    const int rLo = std::max(0, static_cast<int>(std::floor(vMid)) - rowPad);
    const int rHi = std::min(static_cast<int>(uwH) - 1, static_cast<int>(std::ceil(vMid)) + rowPad);
    if (rLo < minUwRow) minUwRow = rLo;
    if (rHi > maxUwRow) maxUwRow = rHi;
  }

  if (static_cast<jsize>(yBuf.size()) != yLen) yBuf.resize(static_cast<size_t>(yLen));
  if (static_cast<jsize>(uBuf.size()) != uLen) uBuf.resize(static_cast<size_t>(uLen));
  if (static_cast<jsize>(vBuf.size()) != vLen) vBuf.resize(static_cast<size_t>(vLen));
  if (minUwRow <= maxUwRow) {
    const jsize yOff = std::clamp<jsize>(static_cast<jsize>(minUwRow) * uwYStride, 0, yLen);
    const jsize yEnd = std::clamp<jsize>(
        static_cast<jsize>(maxUwRow) * uwYStride + uwW, yOff, yLen);
    if (yEnd > yOff) {
      env->GetByteArrayRegion(uwYJ, yOff, yEnd - yOff, reinterpret_cast<jbyte *>(yBuf.data() + yOff));
    }
    const int uvRowLo = std::max(0, (minUwRow >> 1) - 1);
    const int uvRowHi = std::min(std::max(0, (static_cast<int>(uwH) >> 1) - 1), (maxUwRow >> 1) + 1);
    const int cw = std::max(1, static_cast<int>(uwW) >> 1);
    const jsize uvEndByte = static_cast<jsize>(uvRowHi) * uwUvStride +
                            static_cast<jsize>(cw - 1) * uwUvPixStride + 1;
    const jsize uOff = std::clamp<jsize>(static_cast<jsize>(uvRowLo) * uwUvStride, 0, uLen);
    const jsize uEnd = std::clamp<jsize>(uvEndByte, uOff, uLen);
    if (uEnd > uOff) {
      env->GetByteArrayRegion(uwUJ, uOff, uEnd - uOff, reinterpret_cast<jbyte *>(uBuf.data() + uOff));
    }
    const jsize vOff = std::clamp<jsize>(static_cast<jsize>(uvRowLo) * uwUvStride, 0, vLen);
    const jsize vEnd = std::clamp<jsize>(uvEndByte, vOff, vLen);
    if (vEnd > vOff) {
      env->GetByteArrayRegion(uwVJ, vOff, vEnd - vOff, reinterpret_cast<jbyte *>(vBuf.data() + vOff));
    }
    if (env->ExceptionCheck()) return JNI_FALSE;
  }

  const size_t slots = static_cast<size_t>(needSlots);
  outCnt.resize(static_cast<size_t>(rawCount));
  outS.resize(slots);
  outU.resize(slots);
  outV.resize(slots);
  outSc.resize(slots);
  outPar.resize(slots);

  ctx.widePx = widePx.data();
  ctx.rawCount = static_cast<int>(rawCount);
  ctx.uw = stereo_laser::UwFrameView{
      yBuf.data(), uBuf.data(), vBuf.data(),
      static_cast<int>(yLen), static_cast<int>(uLen), static_cast<int>(vLen),
      static_cast<int>(uwW), static_cast<int>(uwH),
      static_cast<int>(uwYStride), static_cast<int>(uwUvStride), static_cast<int>(uwUvPixStride),
  };
  ctx.planeNx = static_cast<double>(planeNx);
  ctx.planeNy = static_cast<double>(planeNy);
  ctx.planeNz = static_cast<double>(planeNz);
  ctx.planeDMm = static_cast<double>(planeDMm);
  ctx.mode = static_cast<int>(mode);
  ctx.outPkCount = outCnt.data();
  ctx.outPkS = outS.data();
  ctx.outPkU = outU.data();
  ctx.outPkV = outV.data();
  ctx.outPkSc = outSc.data();
  ctx.outPkPar = outPar.data();

  stereo_laser::scanUwPlaneGateBatch(ctx, /*allowParallel=*/true);

  static_assert(sizeof(jint) == sizeof(int32_t), "jint must match int32_t");
  env->SetByteArrayRegion(outPkCountByteJ, 0, rawCount, reinterpret_cast<const jbyte *>(outCnt.data()));
  env->SetDoubleArrayRegion(outPkSJ, 0, needSlots, outS.data());
  env->SetDoubleArrayRegion(outPkUJ, 0, needSlots, outU.data());
  env->SetDoubleArrayRegion(outPkVJ, 0, needSlots, outV.data());
  env->SetIntArrayRegion(outPkScJ, 0, needSlots, reinterpret_cast<const jint *>(outSc.data()));
  env->SetByteArrayRegion(outPkParByteJ, 0, needSlots, reinterpret_cast<const jbyte *>(outPar.data()));
  return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
}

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

struct YuvDirectView {
  const uint8_t *y;
  const uint8_t *u;
  const uint8_t *v;
  int yLimit;
  int uvLimit;
  int width;
  int height;
  int yStride;
  int uvStride;
  int uvPixelStride;
};

inline int kRoundToInt(float v) {
  return static_cast<int>(std::floor(v + 0.5f));
}

inline int clampInt(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline uint32_t sampleRgbBilinear(const YuvDirectView &p, int x, int y) {
  const int yIdx = y * p.yStride + x;
  const int cw = std::max(1, p.width >> 1);
  const int ch = std::max(1, p.height >> 1);
  const int cx = std::min(x >> 1, cw - 1);
  const int cy = std::min(y >> 1, ch - 1);
  const int i00 = cy * p.uvStride + cx * p.uvPixelStride;
  if (yIdx < 0 || yIdx >= p.yLimit || i00 < 0 || i00 >= p.uvLimit) {
    return 0u;
  }
  const int nx = ((x & 1) == 0) ? std::max(0, cx - 1) : std::min(cw - 1, cx + 1);
  const int ny = ((y & 1) == 0) ? std::max(0, cy - 1) : std::min(ch - 1, cy + 1);

  const int u00 = p.u[i00];
  const int v00 = p.v[i00];
  const int i10 = cy * p.uvStride + nx * p.uvPixelStride;
  const int u10 = (i10 >= 0 && i10 < p.uvLimit) ? static_cast<int>(p.u[i10]) : u00;
  const int v10 = (i10 >= 0 && i10 < p.uvLimit) ? static_cast<int>(p.v[i10]) : v00;
  const int i01 = ny * p.uvStride + cx * p.uvPixelStride;
  const int u01 = (i01 >= 0 && i01 < p.uvLimit) ? static_cast<int>(p.u[i01]) : u00;
  const int v01 = (i01 >= 0 && i01 < p.uvLimit) ? static_cast<int>(p.v[i01]) : v00;
  const int i11 = ny * p.uvStride + nx * p.uvPixelStride;
  const int u11 = (i11 >= 0 && i11 < p.uvLimit) ? static_cast<int>(p.u[i11]) : u01;
  const int v11 = (i11 >= 0 && i11 < p.uvLimit) ? static_cast<int>(p.v[i11]) : v01;

  const int u16 = 9 * u00 + 3 * u10 + 3 * u01 + u11;
  const int v16 = 9 * v00 + 3 * v10 + 3 * v01 + v11;
  const int cb16 = u16 - 2048;
  const int cr16 = v16 - 2048;
  const int yv = p.y[yIdx];
  const int r = clampInt(yv + ((359 * cr16 + 2048) >> 12), 0, 255);
  const int g = clampInt(yv - ((88 * cb16 + 183 * cr16 + 2048) >> 12), 0, 255);
  const int b = clampInt(yv + ((454 * cb16 + 2048) >> 12), 0, 255);
  return (static_cast<uint32_t>(yv) << 24) |
         (static_cast<uint32_t>(r) << 16) |
         (static_cast<uint32_t>(g) << 8) |
         static_cast<uint32_t>(b);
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
  const bool ok = (r == mx) && ((g >= b) ? (60 * (g - b) < 18 * c) : (r >= 165 || 10 * (r - b) >= 3 * c));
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

inline int pixelResponse(int r, int g, int b, int mode) {
  if (mode == MODE_GREEN) return greenResponse(r, g, b);
  if (mode == MODE_AUTO) return std::max(redResponse(r, g, b), greenResponse(r, g, b));
  return redResponse(r, g, b);
}

inline int classifyRidgePoint(
    const YuvDirectView &p,
    float px, float py, float nx, float ny,
    int coreOff, int midDist, int shDist, int shOuter, int mode) {
  const int lx1 = kRoundToInt(px - nx * shDist);
  const int ly1 = kRoundToInt(py - ny * shDist);
  const int rx1 = kRoundToInt(px + nx * shDist);
  const int ry1 = kRoundToInt(py + ny * shDist);
  if (lx1 < 0 || lx1 >= p.width || ly1 < 0 || ly1 >= p.height ||
      rx1 < 0 || rx1 >= p.width || ry1 < 0 || ry1 >= p.height) {
    return FAIL_EDGE;
  }

  const uint32_t c0 = sampleRgbBilinear(p, clampInt(kRoundToInt(px), 0, p.width - 1),
                                        clampInt(kRoundToInt(py), 0, p.height - 1));
  const int c0R = static_cast<int>((c0 >> 16) & 0xffu);
  const int c0G = static_cast<int>((c0 >> 8) & 0xffu);
  const int c0B = static_cast<int>(c0 & 0xffu);
  const int c0Resp = pixelResponse(c0R, c0G, c0B, mode);

  int peakResp = 0;
  int peakDom = 0;
  int peakLuma = 0;
  int coreR = c0R, coreG = c0G, coreB = c0B;
  bool isGreenCore = (mode == MODE_GREEN);
  for (int k = -1; k <= 1; ++k) {
    const int sx = clampInt(kRoundToInt(px + nx * (k * coreOff)), 0, p.width - 1);
    const int sy = clampInt(kRoundToInt(py + ny * (k * coreOff)), 0, p.height - 1);
    const uint32_t rgb = sampleRgbBilinear(p, sx, sy);
    const int r = static_cast<int>((rgb >> 16) & 0xffu);
    const int g = static_cast<int>((rgb >> 8) & 0xffu);
    const int b = static_cast<int>(rgb & 0xffu);
    const int yv = static_cast<int>((rgb >> 24) & 0xffu);
    int resp, dom;
    bool greenHere;
    if (mode == MODE_GREEN) {
      resp = greenResponse(r, g, b); dom = g; greenHere = true;
    } else if (mode == MODE_AUTO) {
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
      ((mode == MODE_GREEN || isGreenCore) && peakDom >= 245);
  if (enterBloomWalk) {
    const int maxSatHalf = std::max(shDist, coreOff * 12);
    const int haloProbeSpan = std::max(coreOff * 4, 8);
    const int haloThresh = (peakDom >= 220) ? 24 : MIN_CORE_RESPONSE;
    int leftHaloResp = 0, rightHaloResp = 0;

    auto walkSide = [&](float dir, int &haloResp, int &whiteHalf, int &clipHalf, bool &dropped) {
      int d = 1;
      while (d <= maxSatHalf) {
        const int sx = clampInt(kRoundToInt(px + dir * nx * d), 0, p.width - 1);
        const int sy = clampInt(kRoundToInt(py + dir * ny * d), 0, p.height - 1);
        const uint32_t rgb = sampleRgbBilinear(p, sx, sy);
        const int r = static_cast<int>((rgb >> 16) & 0xffu);
        const int g = static_cast<int>((rgb >> 8) & 0xffu);
        const int b = static_cast<int>(rgb & 0xffu);
        const int yv = static_cast<int>((rgb >> 24) & 0xffu);
        int resp, dom;
        bool greenHere;
        if (mode == MODE_GREEN) {
          resp = greenHaloResponse(r, g, b); dom = g; greenHere = true;
        } else if (mode == MODE_AUTO) {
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
            const int hx = clampInt(kRoundToInt(px + dir * nx * hd), 0, p.width - 1);
            const int hy = clampInt(kRoundToInt(py + dir * ny * hd), 0, p.height - 1);
            const uint32_t hrgb = sampleRgbBilinear(p, hx, hy);
            const int hr = static_cast<int>((hrgb >> 16) & 0xffu);
            const int hg = static_cast<int>((hrgb >> 8) & 0xffu);
            const int hb = static_cast<int>(hrgb & 0xffu);
            int hresp, hdom;
            bool hGreen;
            if (mode == MODE_GREEN) {
              hresp = greenHaloResponse(hr, hg, hb); hdom = hg; hGreen = true;
            } else if (mode == MODE_AUTO) {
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
            if (haloResp >= haloThresh && hd > d + coreOff) break;
          }
          break;
        }
      }
    };
    walkSide(-1.0f, leftHaloResp, whiteHalfL, clipHalfL, leftDropped);
    walkSide(+1.0f, rightHaloResp, whiteHalfR, clipHalfR, rightDropped);

    satHaloBothSides = leftHaloResp >= haloThresh && rightHaloResp >= haloThresh;
    satHaloAny = satHaloBothSides ||
        (tightCoreOk && (leftHaloResp >= haloThresh || rightHaloResp >= haloThresh));
    if (!tightCoreOk && (whiteHalfL > coreOff * 2 || whiteHalfR > coreOff * 2) && !satHaloBothSides) {
      return FAIL_SAT_HALO;
    }
  }
  if (peakResp < 24 || peakDom < 54) return FAIL_CORE;

  if (peakDom < 220) {
    const uint32_t ml = sampleRgbBilinear(
        p, clampInt(kRoundToInt(px - nx * midDist), 0, p.width - 1),
        clampInt(kRoundToInt(py - ny * midDist), 0, p.height - 1));
    const uint32_t mr = sampleRgbBilinear(
        p, clampInt(kRoundToInt(px + nx * midDist), 0, p.width - 1),
        clampInt(kRoundToInt(py + ny * midDist), 0, p.height - 1));
    const int mlR = static_cast<int>((ml >> 16) & 0xffu);
    const int mlG = static_cast<int>((ml >> 8) & 0xffu);
    const int mlB = static_cast<int>(ml & 0xffu);
    const int mrR = static_cast<int>((mr >> 16) & 0xffu);
    const int mrG = static_cast<int>((mr >> 8) & 0xffu);
    const int mrB = static_cast<int>(mr & 0xffu);
    const int respMl = isGreenCore ? greenResponse(mlR, mlG, mlB) : redResponse(mlR, mlG, mlB);
    const int respMr = isGreenCore ? greenResponse(mrR, mrG, mrB) : redResponse(mrR, mrG, mrB);
    const int minMidResp = std::min(respMl, respMr);
    const int dom0 = isGreenCore ? c0G : c0R;
    const int avgMidDom = isGreenCore ? ((mlG + mrG) / 2) : ((mlR + mrR) / 2);
    if (minMidResp * 100 >= std::max(1, c0Resp) * 65 && dom0 <= avgMidDom + 12) {
      return FAIL_PEAK;
    }
  }

  const int bloomPadL = (satHaloAny && leftDropped && clipHalfL > coreOff)
      ? (clipHalfL + coreOff * (isGreenCore ? 8 : 4)) : 0;
  const int bloomPadR = (satHaloAny && rightDropped && clipHalfR > coreOff)
      ? (clipHalfR + coreOff * (isGreenCore ? 8 : 4)) : 0;
  const int effShOuterL = shOuter + bloomPadL;
  const int effShOuterR = shOuter + bloomPadR;
  const int lx2 = clampInt(kRoundToInt(px - nx * effShOuterL), 0, p.width - 1);
  const int ly2 = clampInt(kRoundToInt(py - ny * effShOuterL), 0, p.height - 1);
  const int rx2 = clampInt(kRoundToInt(px + nx * effShOuterR), 0, p.width - 1);
  const int ry2 = clampInt(kRoundToInt(py + ny * effShOuterR), 0, p.height - 1);

  const uint32_t l1 = sampleRgbBilinear(p, lx1, ly1);
  const uint32_t l2 = sampleRgbBilinear(p, lx2, ly2);
  const uint32_t r1 = sampleRgbBilinear(p, rx1, ry1);
  const uint32_t r2 = sampleRgbBilinear(p, rx2, ry2);

  const int l1R = static_cast<int>((l1 >> 16) & 0xffu), l1G = static_cast<int>((l1 >> 8) & 0xffu),
            l1B = static_cast<int>(l1 & 0xffu), l1Y = static_cast<int>((l1 >> 24) & 0xffu);
  const int l2R = static_cast<int>((l2 >> 16) & 0xffu), l2G = static_cast<int>((l2 >> 8) & 0xffu),
            l2B = static_cast<int>(l2 & 0xffu), l2Y = static_cast<int>((l2 >> 24) & 0xffu);
  const int r1R = static_cast<int>((r1 >> 16) & 0xffu), r1G = static_cast<int>((r1 >> 8) & 0xffu),
            r1B = static_cast<int>(r1 & 0xffu), r1Y = static_cast<int>((r1 >> 24) & 0xffu);
  const int r2R = static_cast<int>((r2 >> 16) & 0xffu), r2G = static_cast<int>((r2 >> 8) & 0xffu),
            r2B = static_cast<int>(r2 & 0xffu), r2Y = static_cast<int>((r2 >> 24) & 0xffu);

  if (!isGreenCore && peakLuma < 215) {
    const int lb = std::max(l1B, l2B), lr = std::min(l1R, l2R);
    const int rb = std::max(r1B, r2B), rr = std::min(r1R, r2R);
    if (lb > lr + 12 && rb > rr + 12 && coreB + 12 < std::min(lb, rb)) {
      return FAIL_SUB_INK;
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
      if (peakLuma + 6 < minShY || coreR + 8 < minShR) return FAIL_SUB_INK;
    } else if (!isGreenCore && dDom < 60) {
      const int minShG = std::min(std::min(l1G, l2G), std::min(r1G, r2G));
      const int minShB = std::min(std::min(l1B, l2B), std::min(r1B, r2B));
      if (peakLuma + 6 < minShY || (coreG + 14 < minShG && coreB + 14 < minShB)) return FAIL_SUB_INK;
    }
  }

  if (peakDom < MIN_DOM_CHANNEL) {
    const bool darkOk = maxShoulderDom <= 42 &&
        maxShoulderResp <= 10 &&
        dDom >= 28 &&
        peakDom * 10 >= maxShoulderDom * 18 &&
        peakLuma >= maxShoulderLuma + 10 &&
        peakResp >= 28;
    if (!darkOk) return FAIL_CORE;
  }
  if (peakResp < MIN_CORE_RESPONSE) {
    const bool brightOk = peakDom >= 220 && dDom >= 22 && maxShoulderResp <= 10 && peakLuma >= maxShoulderLuma + 8;
    const bool darkOk = maxShoulderDom <= 42 && maxShoulderResp <= 10 && dDom >= 28 && peakResp >= 28;
    if (!brightOk && !darkOk) return FAIL_CORE;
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
      maxShoulderResp <= static_cast<int>(peakResp * MAX_SHOULDER_RATIO)) {
    return RIDGE_PASS;
  }

  if (spectralOk && dDom >= 36 && (peakLuma - maxShoulderLuma) >= 22 && peakResp - maxShoulderResp >= 16) {
    return RIDGE_PASS;
  }

  return (peakLuma >= 215 && (peakLuma - maxShoulderLuma) >= 48 &&
          peakResp >= ((peakDom >= 220) ? 24 : MIN_CORE_RESPONSE))
      ? RIDGE_PASS
      : FAIL_SHOULDER;
}

}  // namespace laser_ridge_filter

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

#endif  // STEREO_LASER_HOST_TEST
