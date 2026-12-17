#ifndef STEREO_LASER_HOST_TEST
#include <jni.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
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

/// Persistent 3-worker + calling-thread (4 BIG-core) pool for parallel stereo laser triangulation.
/// Zero per-frame std::thread allocations; bit-for-bit identical deterministic output order.
class StereoLaserPool {
 public:
  static StereoLaserPool &instance() {
    static StereoLaserPool pool;
    return pool;
  }

  void run(const TriangulateContext &ctx) {
    if (ctx.wideCount < PARALLEL_MIN_RAYS || workers_.empty()) {
      processRayRange(ctx, 0, ctx.wideCount);
      return;
    }
    std::lock_guard<std::mutex> call_lk(call_mtx_);
    active_ctx_ = &ctx;
    next_idx_.store(0, std::memory_order_relaxed);
    remaining_workers_.store(static_cast<int>(workers_.size()), std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mtx_);
      ++epoch_;
    }
    cv_.notify_all();

    // Calling thread participates alongside the 3 BIG-core worker threads (4 threads total).
    runSlices();

    if (remaining_workers_.load(std::memory_order_acquire) > 0) {
      std::unique_lock<std::mutex> dlk(done_mtx_);
      done_cv_.wait(dlk, [this] {
        return remaining_workers_.load(std::memory_order_acquire) == 0;
      });
    }
    active_ctx_ = nullptr;
  }

 private:
  static constexpr int kChunkRays = 16;

  StereoLaserPool() {
    const unsigned hw = std::thread::hardware_concurrency();
    const int nWorkers = (hw >= 4u) ? 3 : ((hw >= 2u) ? static_cast<int>(hw - 1u) : 0);
    workers_.reserve(static_cast<size_t>(nWorkers));
    for (int i = 0; i < nWorkers; ++i) {
      workers_.emplace_back([this, i] { workerLoop(i); });
    }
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

  void runSlices() {
    const TriangulateContext *ctx = active_ctx_;
    if (!ctx) return;
    const int n = ctx->wideCount;
    for (;;) {
      const int start = next_idx_.fetch_add(kChunkRays, std::memory_order_relaxed);
      if (start >= n) break;
      const int end = std::min(n, start + kChunkRays);
      processRayRange(*ctx, start, end);
    }
  }

  void workerLoop(int idx) {
    char tag[24];
    std::snprintf(tag, sizeof(tag), "st-laser-%d", idx);
    // Pin the 3 dynamic work-stealing helpers 1:1 onto LITTLE cores (e.g. Fold5 cpu0..2) so
    // stereo laser triangulation never crowds BIG {3..6}; fast caller (es-proc) steals larger
    // shares via atomic kChunkRays=16 while LITTLE workers clear the tail cleanly.
    supervins::pinCurrentThreadToCluster(supervins::CpuCluster::LITTLE, tag, -4);
    uint64_t seenEpoch = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [this, seenEpoch] { return stop_ || epoch_ != seenEpoch; });
        if (stop_) break;
        seenEpoch = epoch_;
      }
      runSlices();
      if (remaining_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> dlk(done_mtx_);
        done_cv_.notify_one();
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
  const TriangulateContext *active_ctx_ = nullptr;
  std::atomic<int> next_idx_{0};
  std::atomic<int> remaining_workers_{0};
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

  const laser_ridge_filter::YuvDirectView view{
      yPtr, uPtr, vPtr, effYLim, effUvLim,
      static_cast<int>(width), static_cast<int>(height),
      static_cast<int>(yStride), static_cast<int>(uvStride), static_cast<int>(uvPixelStride),
  };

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
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
  }
  const float globalNx = ((maxX - minX) >= (maxY - minY)) ? 0.0f : 1.0f;
  const float globalNy = ((maxX - minX) >= (maxY - minY)) ? 1.0f : 0.0f;

  const float maxTangentStep2 = (16.0f * scale) * (16.0f * scale);
  for (int i = 0; i < count; ++i) {
    const float px = coords[i * 2];
    const float py = coords[i * 2 + 1];
    if (!std::isfinite(px) || !std::isfinite(py)) {
      codes[i] = -1;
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
    codes[i] = static_cast<int8_t>(laser_ridge_filter::classifyRidgePoint(
        view, px, py, nx, ny, coreOff, midDist, shDist, shOuter, static_cast<int>(mode)));
  }

  env->SetByteArrayRegion(outCodesJ, 0, count, reinterpret_cast<const jbyte *>(codes.data()));
  return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
}

#endif  // STEREO_LASER_HOST_TEST
