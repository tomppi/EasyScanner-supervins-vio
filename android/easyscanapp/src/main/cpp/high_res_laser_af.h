#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace high_res_laser_af {

constexpr int MODE_NONE = 0;
constexpr int MODE_OBJECT_BREAK = 1;
constexpr int MODE_FLAT_LINE = 2;

constexpr int TAG_EMPTY = 0;
constexpr int TAG_BOX_TBL = 1;
constexpr int TAG_BOX_FLAT = 2;
constexpr int TAG_PLANE = 3;
constexpr int TAG_STUB = 4;
constexpr int TAG_FALLBACK = 5;
constexpr int TAG_FLAT = 6;
constexpr int TAG_BREAK = 7;
constexpr int TAG_FG_CORE = 8;
constexpr int TAG_CONCAVE = 9;
constexpr int TAG_TBL = 10;

constexpr double FOREGROUND_HEIGHT_MIN_M = 0.0045;
constexpr double TABLE_FG_HEIGHT_MIN_M = 0.0050;
constexpr double TABLE_FG_PEAK_EXTRA_M = 0.0010;
constexpr double REANCHOR_WIDE_BAND_M = 0.025;
constexpr double REANCHOR_BAND_M = 0.012;
constexpr int REANCHOR_MIN_PTS = 25;
constexpr double TABLE_TILT_MAX_SLOPE = 0.08;
constexpr double BOX_AF_PAD_XY_M = 0.005;
constexpr double BOX_AF_PAD_Z_M = 0.010;
constexpr double FG_CLUSTER_EDGE_MAX = 0.78;
constexpr double FG_CLUSTER_GAP_MM = 25.0;
constexpr double CONCAVE_BRACKET_PAD_MM = 12.0;
constexpr double CONCAVE_MAX_DEPTH_MM = 120.0;

constexpr int RANSAC_ITERS = 64;
constexpr double MIN_PAIR_SPAN_MM = 20.0;
constexpr int MIN_PROTRUDING_PTS = 4;
constexpr double LINE_RUN_GAP_S_MM = 45.0;
constexpr double LINE_RUN_GAP_Z_MM = 45.0;
constexpr double LINE_SPAN_PAD_MM = 20.0;
constexpr double CLUSTER_GAP_S_MM = 28.0;
constexpr double CLUSTER_GAP_Z_MM = 30.0;
constexpr double MAX_CLUSTER_EDGE_FRAC = 0.72;
constexpr double MAX_SHORT_STUB_EDGE_FRAC = 0.75;
constexpr double MIDDLE_GRAVITY_K = 2.4;
constexpr double NEAR_ADVANTAGE_K = 0.85;
constexpr double CONTINUITY_BONUS = 1.35;
constexpr double CONTINUITY_TOL_D = 0.75;

struct DetectInput {
  const float* laserCamMm = nullptr;
  int pointCount = 0;
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  int frameW = 0;
  int frameH = 0;
  float maxDiopters = 10.0f;
  float maxDepthM = 1.50f;
  double preferredDiopters = std::numeric_limits<double>::quiet_NaN();
  bool hasWorldPose = false;
  double wpR[9] = {};
  double wpT[3] = {};
  bool hasScanBox = false;
  double boxWx = 0.0, boxWy = 0.0, boxWz = 0.0;
  double boxHalfX = 0.0, boxHalfY = 0.0, boxHalfZ = 0.0;
  double boxYawRad = 0.0;
  bool hasPreScanTable = false;
  double tblNx = 0.0, tblNy = 0.0, tblNz = 0.0, tblD = 0.0;
  bool hasOnlinePlane = false;
  double plNx = 0.0, plNy = 0.0, plNz = 0.0, plD = 0.0;
  bool allowFlatFallbackWhenBoxEmpty = false;
};

struct SpotResult {
  float diopters = 0.0f;
  float distanceM = 0.0f;
  int pointCount = 0;
  float readU = 0.0f;
  float readV = 0.0f;
  int mode = MODE_NONE;
  float spanU0 = std::numeric_limits<float>::quiet_NaN();
  float spanV0 = std::numeric_limits<float>::quiet_NaN();
  float spanU1 = std::numeric_limits<float>::quiet_NaN();
  float spanV1 = std::numeric_limits<float>::quiet_NaN();
  float maxProtrusionMm = 0.0f;
  double worldX = std::numeric_limits<double>::quiet_NaN();
  double worldY = std::numeric_limits<double>::quiet_NaN();
  double worldZ = std::numeric_limits<double>::quiet_NaN();
  int sourceTagId = TAG_EMPTY;
};

struct Scratch {
  std::vector<double> xs, ys, zs, edgeFracs, scratch, hRaw;
  std::vector<double> wxs, wys, wzs;
  std::vector<float> us, vs;
  std::vector<int> idxA, idxB, runStarts, runEnds;
  std::vector<double> runMedZ, runMeanEf;
  std::vector<int> protIdx, concaveIdx, behindIdx;
  std::vector<double> protByPt, concaveByPt;
  std::vector<int> cStarts, cEnds;
  std::vector<double> cMeanEf, cMedZ, cMaxProt;
  std::vector<int> order;

  void ensure(int minCap, bool needWorld) {
    if (static_cast<int>(xs.size()) < minCap) {
      const size_t cap = static_cast<size_t>(std::max(minCap, 2048));
      xs.resize(cap);
      ys.resize(cap);
      zs.resize(cap);
      us.resize(cap);
      vs.resize(cap);
      edgeFracs.resize(cap);
      scratch.resize(cap);
      hRaw.resize(cap);
      idxA.resize(cap);
      idxB.resize(cap);
      runStarts.resize(cap);
      runEnds.resize(cap);
      runMedZ.resize(cap);
      runMeanEf.resize(cap);
      protIdx.resize(cap);
      protByPt.resize(cap);
      concaveIdx.resize(cap);
      concaveByPt.resize(cap);
      behindIdx.resize(cap);
      cStarts.resize(cap);
      cEnds.resize(cap);
      cMeanEf.resize(cap);
      cMedZ.resize(cap);
      cMaxProt.resize(cap);
      order.resize(cap);
    }
    if (needWorld && static_cast<int>(wxs.size()) < minCap) {
      const size_t cap = static_cast<size_t>(std::max(minCap, 2048));
      wxs.resize(cap);
      wys.resize(cap);
      wzs.resize(cap);
    }
  }
};

// Exact mirror of Kotlin `LaserAfSpotTracker.sortIndicesBy` so even tied keys order identically.
inline void sortIndicesBy(int* order, int start, int endExclusive, const double* keys) {
  if (endExclusive - start <= 1) return;
  int stackLo[64];
  int stackHi[64];
  int top = 0;
  stackLo[0] = start;
  stackHi[0] = endExclusive - 1;
  while (top >= 0) {
    const int lo = stackLo[top];
    const int hi = stackHi[top];
    top--;
    if (hi - lo <= 16) {
      for (int i = lo + 1; i <= hi; ++i) {
        const int keyIdx = order[i];
        const double keyVal = keys[keyIdx];
        int j = i - 1;
        while (j >= lo && keys[order[j]] > keyVal) {
          order[j + 1] = order[j];
          j--;
        }
        order[j + 1] = keyIdx;
      }
      continue;
    }
    const int mid = static_cast<int>(static_cast<uint32_t>(lo + hi) >> 1u);
    const double pivot = keys[order[mid]];
    int i = lo;
    int j = hi;
    while (i <= j) {
      while (keys[order[i]] < pivot) i++;
      while (keys[order[j]] > pivot) j--;
      if (i <= j) {
        const int tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
        i++;
        j--;
      }
    }
    const int leftSize = j - lo;
    const int rightSize = hi - i;
    if (leftSize > rightSize) {
      if (lo < j) { top++; stackLo[top] = lo; stackHi[top] = j; }
      if (i < hi) { top++; stackLo[top] = i; stackHi[top] = hi; }
    } else {
      if (i < hi) { top++; stackLo[top] = i; stackHi[top] = hi; }
      if (lo < j) { top++; stackLo[top] = lo; stackHi[top] = j; }
    }
  }
}

inline double kthOfKeys(
    const int* indices, int start, int endExclusive, const double* keys, double* scratch, int kPos) {
  const int len = endExclusive - start;
  for (int i = 0; i < len; ++i) {
    scratch[i] = keys[indices[start + i]];
  }
  std::nth_element(scratch, scratch + kPos, scratch + len);
  return scratch[kPos];
}

inline double medianOfKeys(
    const int* indices, int start, int endExclusive, const double* keys, double* scratch) {
  return kthOfKeys(indices, start, endExclusive, keys, scratch, (endExclusive - start) / 2);
}

inline bool buildMiddleWeightedReading(
    const int* indices,
    int count,
    const double* ss,
    const double* zs,
    const float* us,
    const float* vs,
    const double* edgeFracs,
    Scratch& sb,
    int mode,
    float maxDiopters,
    float maxProtrusionMm,
    const double* wxs,
    const double* wys,
    const double* wzs,
    int sourceTagId,
    SpotResult& out) {
  if (count < 3) return false;
  double* scratch = sb.scratch.data();
  int* order = sb.order.data();
  std::copy(indices, indices + count, order);
  sortIndicesBy(order, 0, count, edgeFracs);
  const int pickCount = std::min(count, std::max(3, std::min(16, count / 3)));
  float sumU = 0.0f;
  float sumV = 0.0f;
  for (int k = 0; k < pickCount; ++k) {
    const int idx = order[k];
    scratch[k] = zs[idx];
    sumU += us[idx];
    sumV += vs[idx];
  }
  std::nth_element(scratch, scratch + (pickCount / 2), scratch + pickCount);
  const double zMedMm = scratch[pickCount / 2];

  double minS = std::numeric_limits<double>::infinity();
  double maxS = -std::numeric_limits<double>::infinity();
  float u0 = std::numeric_limits<float>::quiet_NaN();
  float v0 = std::numeric_limits<float>::quiet_NaN();
  float u1 = std::numeric_limits<float>::quiet_NaN();
  float v1 = std::numeric_limits<float>::quiet_NaN();
  for (int k = 0; k < count; ++k) {
    const int idx = indices[k];
    const double sv = ss[idx];
    if (sv < minS) { minS = sv; u0 = us[idx]; v0 = vs[idx]; }
    if (sv > maxS) { maxS = sv; u1 = us[idx]; v1 = vs[idx]; }
  }

  const double nanD = std::numeric_limits<double>::quiet_NaN();
  const double medWx = wxs ? medianOfKeys(indices, 0, count, wxs, scratch) : nanD;
  const double medWy = wys ? medianOfKeys(indices, 0, count, wys, scratch) : nanD;
  const double medWz = wzs ? medianOfKeys(indices, 0, count, wzs, scratch) : nanD;

  const float zM = static_cast<float>(zMedMm * 0.001);
  const float diopters = std::clamp(1.0f / std::max(zM, 0.08f), 0.15f, maxDiopters);
  out.diopters = diopters;
  out.distanceM = zM;
  out.pointCount = count;
  out.readU = sumU / static_cast<float>(pickCount);
  out.readV = sumV / static_cast<float>(pickCount);
  out.mode = mode;
  out.spanU0 = u0;
  out.spanV0 = v0;
  out.spanU1 = u1;
  out.spanV1 = v1;
  out.maxProtrusionMm = maxProtrusionMm;
  out.worldX = medWx;
  out.worldY = medWy;
  out.worldZ = medWz;
  out.sourceTagId = sourceTagId;
  return true;
}

inline bool selectBestForegroundCluster(
    int* candIdx,
    int candN,
    int minClusterSize,
    const double* ss,
    const double* zs,
    const float* us,
    const float* vs,
    const double* edgeFracs,
    const double* wxs,
    const double* wys,
    const double* wzs,
    Scratch& sb,
    double preferredDiopters,
    double nearK,
    double continuityTolD,
    double continuityBonus,
    double zPercentile,
    float maxDiopters,
    int sourceTagId,
    SpotResult& out) {
  if (candN < minClusterSize) return false;
  double* scratch = sb.scratch.data();
  sortIndicesBy(candIdx, 0, candN, ss);
  int* cStarts = sb.cStarts.data();
  int* cEnds = sb.cEnds.data();
  double* cMeanEf = sb.cMeanEf.data();
  double* cMedZ = sb.cMedZ.data();
  int validClusters = 0;
  double maxClusterD = 0.0;

  int cStart = 0;
  for (int i = 1; i <= candN; ++i) {
    bool split = (i == candN);
    if (!split) {
      const int prev = candIdx[i - 1];
      const int curr = candIdx[i];
      split = (std::fabs(ss[curr] - ss[prev]) > FG_CLUSTER_GAP_MM ||
               std::fabs(zs[curr] - zs[prev]) > FG_CLUSTER_GAP_MM);
    }
    if (split) {
      const int cSize = i - cStart;
      if (cSize >= minClusterSize) {
        double efSum = 0.0;
        for (int j = cStart; j < i; ++j) efSum += edgeFracs[candIdx[j]];
        const double medZ = medianOfKeys(candIdx, cStart, i, zs, scratch);
        const double cD = 1000.0 / std::max(80.0, medZ);
        cStarts[validClusters] = cStart;
        cEnds[validClusters] = i;
        cMeanEf[validClusters] = efSum / static_cast<double>(cSize);
        cMedZ[validClusters] = medZ;
        if (cD > maxClusterD) maxClusterD = cD;
        validClusters++;
      }
      cStart = i;
    }
  }
  if (validClusters == 0) return false;

  int bestC = -1;
  double bestScore = -1.0;
  for (int c = 0; c < validClusters; ++c) {
    const double ef = cMeanEf[c];
    const int cSize = cEnds[c] - cStarts[c];
    const double cD = 1000.0 / std::max(80.0, cMedZ[c]);
    double sc = std::exp(-1.2 * ef * ef) * std::exp(-nearK * std::max(0.0, maxClusterD - cD));
    sc *= (0.60 + 0.40 * std::min(1.0, static_cast<double>(cSize) / 20.0));
    if (std::isfinite(preferredDiopters) && preferredDiopters > 0.15 &&
        std::fabs(cD - preferredDiopters) <= continuityTolD) {
      sc *= continuityBonus;
    }
    if (sc > bestScore) {
      bestScore = sc;
      bestC = c;
    }
  }
  if (bestC < 0) return false;

  const int bStart = cStarts[bestC];
  const int bLen = cEnds[bestC] - bStart;
  const int* winIdx = candIdx + bStart;
  const int pIdx = std::clamp(static_cast<int>(static_cast<double>(bLen - 1) * zPercentile), 0, bLen - 1);
  const double zFrontMm = kthOfKeys(winIdx, 0, bLen, zs, scratch, pIdx);

  int* order = sb.order.data();
  std::copy(winIdx, winIdx + bLen, order);
  sortIndicesBy(order, 0, bLen, edgeFracs);
  const int pickCount = std::min(bLen, std::max(3, std::min(16, bLen / 3)));
  float sumU = 0.0f;
  float sumV = 0.0f;
  for (int k = 0; k < pickCount; ++k) {
    sumU += us[order[k]];
    sumV += vs[order[k]];
  }
  double minS = std::numeric_limits<double>::infinity();
  double maxS = -std::numeric_limits<double>::infinity();
  float u0 = std::numeric_limits<float>::quiet_NaN();
  float v0 = std::numeric_limits<float>::quiet_NaN();
  float u1 = std::numeric_limits<float>::quiet_NaN();
  float v1 = std::numeric_limits<float>::quiet_NaN();
  for (int k = 0; k < bLen; ++k) {
    const int idx = winIdx[k];
    const double sv = ss[idx];
    if (sv < minS) { minS = sv; u0 = us[idx]; v0 = vs[idx]; }
    if (sv > maxS) { maxS = sv; u1 = us[idx]; v1 = vs[idx]; }
  }
  const double medWx = medianOfKeys(winIdx, 0, bLen, wxs, scratch);
  const double medWy = medianOfKeys(winIdx, 0, bLen, wys, scratch);
  const double medWz = medianOfKeys(winIdx, 0, bLen, wzs, scratch);

  const float zM = static_cast<float>(zFrontMm * 0.001);
  const float diopters = std::clamp(1.0f / std::max(zM, 0.08f), 0.15f, maxDiopters);
  out.diopters = diopters;
  out.distanceM = zM;
  out.pointCount = bLen;
  out.readU = sumU / static_cast<float>(pickCount);
  out.readV = sumV / static_cast<float>(pickCount);
  out.mode = MODE_OBJECT_BREAK;
  out.spanU0 = u0;
  out.spanV0 = v0;
  out.spanU1 = u1;
  out.spanV1 = v1;
  out.maxProtrusionMm = 0.0f;
  out.worldX = medWx;
  out.worldY = medWy;
  out.worldZ = medWz;
  out.sourceTagId = sourceTagId;
  return true;
}

// Bit-exact native C++ port of `LaserAfSpotTracker.detectObjectBreak` for high-res (> 2048) frames.
inline bool detectObjectBreakBitExact(const DetectInput& in, Scratch& sb, SpotResult& out) {
  if (!in.laserCamMm || in.pointCount < 4) return false;
  if (!std::isfinite(in.fx) || !std::isfinite(in.fy) || in.fx <= 10.0 || in.fy <= 10.0) return false;
  if (in.frameW <= 0 || in.frameH <= 0) return false;

  sb.ensure(in.pointCount, in.hasWorldPose);
  const double maxZMm = static_cast<double>(std::clamp(in.maxDepthM, 0.25f, 2.50f)) * 1000.0;
  double* xs = sb.xs.data();
  double* ys = sb.ys.data();
  double* zs = sb.zs.data();
  float* us = sb.us.data();
  float* vs = sb.vs.data();
  double* wxs = in.hasWorldPose ? sb.wxs.data() : nullptr;
  double* wys = in.hasWorldPose ? sb.wys.data() : nullptr;
  double* wzs = in.hasWorldPose ? sb.wzs.data() : nullptr;

  int n = 0;
  double minX = std::numeric_limits<double>::infinity();
  double maxX = -std::numeric_limits<double>::infinity();
  double minY = std::numeric_limits<double>::infinity();
  double maxY = -std::numeric_limits<double>::infinity();
  const float* cam = in.laserCamMm;
  for (int i = 0; i < in.pointCount; ++i) {
    const double x = static_cast<double>(cam[i * 3]);
    const double y = static_cast<double>(cam[i * 3 + 1]);
    const double z = static_cast<double>(cam[i * 3 + 2]);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    if (z < 80.0 || z > maxZMm) continue;
    const float u = static_cast<float>(in.fx * (x / z) + in.cx);
    const float v = static_cast<float>(in.fy * (y / z) + in.cy);
    if (!std::isfinite(u) || !std::isfinite(v)) continue;
    xs[n] = x;
    ys[n] = y;
    zs[n] = z;
    us[n] = u;
    vs[n] = v;
    if (in.hasWorldPose) {
      const double dx = x * 0.001 - in.wpT[0];
      const double dy = y * 0.001 - in.wpT[1];
      const double dz = z * 0.001 - in.wpT[2];
      wxs[n] = in.wpR[0] * dx + in.wpR[3] * dy + in.wpR[6] * dz;
      wys[n] = in.wpR[1] * dx + in.wpR[4] * dy + in.wpR[7] * dz;
      wzs[n] = in.wpR[2] * dx + in.wpR[5] * dy + in.wpR[8] * dz;
    }
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    n++;
  }
  if (n < 4) return false;

  const bool verticalStripe = (maxY - minY) >= (maxX - minX);
  const double* ss = verticalStripe ? ys : xs;
  const double sSpan = verticalStripe ? (maxY - minY) : (maxX - minX);

  const double axisCenter = verticalStripe ? (in.frameH * 0.5) : (in.frameW * 0.5);
  const double invHalfAxis = 1.0 / std::max(1.0, axisCenter);
  double* edgeFracs = sb.edgeFracs.data();
  double sumAllEdgeFrac = 0.0;
  for (int i = 0; i < n; ++i) {
    const double coord = verticalStripe ? static_cast<double>(vs[i]) : static_cast<double>(us[i]);
    const double ef = std::fabs(coord - axisCenter) * invHalfAxis;
    edgeFracs[i] = ef;
    sumAllEdgeFrac += ef;
  }
  const double meanAllEdgeFrac = sumAllEdgeFrac / static_cast<double>(n);
  double* scratch = sb.scratch.data();

  // ── Path A: Pre-Scan Table Lock (with or without 3D Scan Box) ──
  // Fits a robust 1D linear height baseline `h_bg(s) = m_h * (s - s0) + b_h` to the
  // pre-scanned table stripe so BOTH vertical VIO Z-drift (±25 mm) AND roll/pitch tilt
  // drift (up to ±4.5 deg across a wide desk) cancel to ~1 mm, preventing bare desk sweeps
  // from ever hijacking focus away from the object!
  if (in.hasWorldPose && in.hasPreScanTable) {
    double* hRaw = sb.hRaw.data();
    int wideN = 0;
    for (int k = 0; k < n; ++k) {
      const double h = in.tblNx * wxs[k] + in.tblNy * wys[k] + in.tblNz * wzs[k] + in.tblD;
      hRaw[k] = h;
      if (std::fabs(h) <= REANCHOR_WIDE_BAND_M) {
        scratch[wideN++] = h;
      }
    }
    double h0 = 0.0;
    if (wideN >= REANCHOR_MIN_PTS) {
      const int idx30 = ((wideN - 1) * 30) / 100;
      std::nth_element(scratch, scratch + idx30, scratch + wideN);
      h0 = scratch[idx30];
    }

    int* tblIdx = sb.protIdx.data();
    double* tblW = sb.protByPt.data();
    int tblN = 0;
    double sumSm = 0.0;
    for (int k = 0; k < n; ++k) {
      if (std::fabs(hRaw[k] - h0) <= REANCHOR_BAND_M) {
        tblIdx[tblN] = k;
        tblW[tblN] = 1.0;
        sumSm += ss[k] * 0.001;
        tblN++;
      }
    }
    double s0 = 0.0;
    double mH = 0.0;
    double bH = h0;
    double tblMad = 0.0005;
    if (tblN >= REANCHOR_MIN_PTS) {
      s0 = sumSm / static_cast<double>(tblN);
      for (int iter = 0; iter < 3; ++iter) {
        double sw = 0.0, su = 0.0, sh = 0.0, suu = 0.0, suh = 0.0;
        for (int i = 0; i < tblN; ++i) {
          const int k = tblIdx[i];
          const double u = ss[k] * 0.001 - s0;
          const double h = hRaw[k];
          const double w = tblW[i];
          sw += w;
          su += w * u;
          sh += w * h;
          suu += w * u * u;
          suh += w * u * h;
        }
        const double det = sw * suu - su * su;
        if (det > 1e-10 && sw > 1e-9) {
          mH = std::clamp((sw * suh - su * sh) / det, -TABLE_TILT_MAX_SLOPE, TABLE_TILT_MAX_SLOPE);
          bH = (sh - mH * su) / sw;
        } else if (sw > 1e-9) {
          mH = 0.0;
          bH = sh / sw;
        }
        for (int i = 0; i < tblN; ++i) {
          const int k = tblIdx[i];
          const double u = ss[k] * 0.001 - s0;
          scratch[i] = std::fabs(hRaw[k] - (mH * u + bH));
        }
        const int mid = tblN / 2;
        std::nth_element(scratch, scratch + mid, scratch + tblN);
        const double mad = std::max(0.0005, scratch[mid]);
        tblMad = mad;
        if (iter < 2) {
          for (int i = 0; i < tblN; ++i) {
            const int k = tblIdx[i];
            const double u = ss[k] * 0.001 - s0;
            const double res = hRaw[k] - (mH * u + bH);
            tblW[i] = (res > 2.5 * mad) ? 0.05 : (1.0 / std::max(mad, std::fabs(res)));
          }
        }
      }
    }
    const double fgThreshM = std::max(TABLE_FG_HEIGHT_MIN_M, std::min(0.012, 4.5 * tblMad));
    const double fgPeakMinM = fgThreshM + TABLE_FG_PEAK_EXTRA_M;

    const double cYaw = (in.hasScanBox && in.boxYawRad != 0.0) ? std::cos(in.boxYawRad) : 1.0;
    const double sYaw = (in.hasScanBox && in.boxYawRad != 0.0) ? std::sin(in.boxYawRad) : 0.0;
    const double hxLim = in.hasScanBox ? (in.boxHalfX + BOX_AF_PAD_XY_M) : 0.0;
    const double hyLim = in.hasScanBox ? (in.boxHalfY + BOX_AF_PAD_XY_M) : 0.0;
    const double hzLim = in.hasScanBox ? (in.boxHalfZ + BOX_AF_PAD_Z_M) : 0.0;
    int* fgIdx = sb.idxA.data();
    int fgN = 0;
    double maxFgHAdj = 0.0;
    int* inBoxIdx = in.allowFlatFallbackWhenBoxEmpty ? sb.idxB.data() : nullptr;
    int inBoxN = 0;
    for (int k = 0; k < n; ++k) {
      if (edgeFracs[k] > FG_CLUSTER_EDGE_MAX) continue;
      if (in.hasScanBox) {
        const double dz = wzs[k] - in.boxWz;
        if (std::fabs(dz) > hzLim) continue;
        const double dx = wxs[k] - in.boxWx;
        const double dy = wys[k] - in.boxWy;
        const double lx = cYaw * dx + sYaw * dy;
        const double ly = -sYaw * dx + cYaw * dy;
        if (std::fabs(lx) > hxLim || std::fabs(ly) > hyLim) continue;
      }
      if (inBoxIdx != nullptr) inBoxIdx[inBoxN++] = k;
      const double hAdj = hRaw[k] - (mH * (ss[k] * 0.001 - s0) + bH);
      if (hAdj >= fgThreshM) {
        fgIdx[fgN++] = k;
        if (hAdj > maxFgHAdj) maxFgHAdj = hAdj;
      }
    }
    if (fgN >= 6 && maxFgHAdj >= fgPeakMinM) {
      if (selectBestForegroundCluster(
              fgIdx, fgN, 6, ss, zs, us, vs, edgeFracs, wxs, wys, wzs, sb,
              in.preferredDiopters, 1.0, 0.75, 1.45, 0.40, in.maxDiopters,
              in.hasScanBox ? TAG_BOX_TBL : TAG_TBL, out)) {
        return true;
      }
    }
    if (in.allowFlatFallbackWhenBoxEmpty && inBoxIdx != nullptr && inBoxN >= 6) {
      return buildMiddleWeightedReading(
          inBoxIdx, inBoxN, ss, zs, us, vs, edgeFracs, sb,
          MODE_FLAT_LINE, in.maxDiopters, 0.0f, wxs, wys, wzs, TAG_BOX_FLAT, out);
    }
    return false;
  }

  // ── Path B: Immovable / Box-Free Mode with Learned Online Background Plane ──
  if (in.hasWorldPose && !in.hasScanBox && in.hasOnlinePlane) {
    double* hRaw = sb.hRaw.data();
    int plCandN = 0;
    for (int k = 0; k < n; ++k) {
      const double h = in.plNx * wxs[k] + in.plNy * wys[k] + in.plNz * wzs[k] + in.plD;
      hRaw[k] = h;
      if (std::fabs(h) <= REANCHOR_BAND_M) {
        scratch[plCandN++] = h;
      }
    }
    double hOff = 0.0;
    if (plCandN >= REANCHOR_MIN_PTS) {
      std::nth_element(scratch, scratch + (plCandN / 2), scratch + plCandN);
      hOff = scratch[plCandN / 2];
    }

    int* offIdx = sb.idxA.data();
    int offN = 0;
    for (int k = 0; k < n; ++k) {
      if (edgeFracs[k] <= FG_CLUSTER_EDGE_MAX &&
          std::fabs(hRaw[k] - hOff) >= FOREGROUND_HEIGHT_MIN_M) {
        offIdx[offN++] = k;
      }
    }
    if (offN >= 6) {
      if (selectBestForegroundCluster(
              offIdx, offN, 5, ss, zs, us, vs, edgeFracs, wxs, wys, wzs, sb,
              in.preferredDiopters, 1.1, 0.85, 1.35, 0.35, in.maxDiopters, TAG_PLANE, out)) {
        return true;
      }
    }
  }

  // ── Path C: Narrow stub or 2D RANSAC straight-line break detector ──
  if (sSpan < MIN_PAIR_SPAN_MM || n < 8) {
    int* allIdx = sb.idxA.data();
    for (int k = 0; k < n; ++k) allIdx[k] = k;
    const int stubMode = (meanAllEdgeFrac > MAX_SHORT_STUB_EDGE_FRAC)
                             ? MODE_FLAT_LINE
                             : MODE_OBJECT_BREAK;
    return buildMiddleWeightedReading(
        allIdx, n, ss, zs, us, vs, edgeFracs, sb,
        stubMode, in.maxDiopters, 0.0f, wxs, wys, wzs, TAG_STUB, out);
  }

  // 1. Deterministic RANSAC for the dominant straight line z_bg(s) = m*s + b.
  int bestCount = 0;
  double bestM = 0.0;
  double bestB = 0.0;
  uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(static_cast<int64_t>(n)) << 16u);
  auto nextInt = [&](int bound) -> int {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<int>((rng >> 17u) % static_cast<uint64_t>(bound));
  };
  for (int iter = 0; iter < RANSAC_ITERS; ++iter) {
    const int i0 = nextInt(n);
    const int i1 = nextInt(n);
    if (i0 == i1) continue;
    const double ds = ss[i1] - ss[i0];
    if (std::fabs(ds) < MIN_PAIR_SPAN_MM) continue;
    const double m = (zs[i1] - zs[i0]) / ds;
    if (!std::isfinite(m) || std::fabs(m) > 6.0) continue;
    const double b = zs[i0] - m * ss[i0];
    int cnt = 0;
    for (int k = 0; k < n; ++k) {
      const double zPred = m * ss[k] + b;
      const double tol = std::max(5.5, zPred * 0.014);
      if (std::fabs(zs[k] - zPred) <= tol) cnt++;
    }
    if (cnt > bestCount) {
      bestCount = cnt;
      bestM = m;
      bestB = b;
    }
  }

  if (bestCount < 4) {
    int* allIdx = sb.idxA.data();
    for (int k = 0; k < n; ++k) allIdx[k] = k;
    const int fbMode = (meanAllEdgeFrac > MAX_SHORT_STUB_EDGE_FRAC)
                           ? MODE_FLAT_LINE
                           : MODE_OBJECT_BREAK;
    return buildMiddleWeightedReading(
        allIdx, n, ss, zs, us, vs, edgeFracs, sb,
        fbMode, in.maxDiopters, 0.0f, wxs, wys, wzs, TAG_FALLBACK, out);
  }

  // Refine (m, b) with least-squares on the best RANSAC line inliers.
  double sumS = 0.0, sumZ = 0.0, sumSS = 0.0, sumSZ = 0.0;
  int inlCount = 0;
  for (int k = 0; k < n; ++k) {
    const double zPred = bestM * ss[k] + bestB;
    const double tol = std::max(6.0, zPred * 0.015);
    if (std::fabs(zs[k] - zPred) <= tol) {
      sumS += ss[k];
      sumZ += zs[k];
      sumSS += ss[k] * ss[k];
      sumSZ += ss[k] * zs[k];
      inlCount++;
    }
  }
  double lineM = bestM;
  double lineB = bestB;
  if (inlCount >= 4) {
    const double denom = static_cast<double>(inlCount) * sumSS - sumS * sumS;
    if (std::fabs(denom) > 1e-6) {
      const double rm = (static_cast<double>(inlCount) * sumSZ - sumS * sumZ) / denom;
      const double rb = (sumZ - rm * sumS) / static_cast<double>(inlCount);
      if (std::isfinite(rm) && std::isfinite(rb) && std::fabs(rm) <= 6.0) {
        lineM = rm;
        lineB = rb;
      }
    }
  }

  // 2. Contiguous line-core extraction.
  int* rawInlIdx = sb.idxA.data();
  int rawInlN = 0;
  for (int k = 0; k < n; ++k) {
    const double zPred = lineM * ss[k] + lineB;
    if (std::fabs(zs[k] - zPred) <= std::max(6.5, zPred * 0.016)) {
      rawInlIdx[rawInlN++] = k;
    }
  }
  if (rawInlN < 4) {
    int* allIdx = sb.idxA.data();
    for (int k = 0; k < n; ++k) allIdx[k] = k;
    return buildMiddleWeightedReading(
        allIdx, n, ss, zs, us, vs, edgeFracs, sb,
        MODE_FLAT_LINE, in.maxDiopters, 0.0f, wxs, wys, wzs, TAG_FLAT, out);
  }

  sortIndicesBy(rawInlIdx, 0, rawInlN, ss);

  int* runStarts = sb.runStarts.data();
  int* runEnds = sb.runEnds.data();
  double* runMedZ = sb.runMedZ.data();
  double* runMeanEf = sb.runMeanEf.data();
  int runCount = 0;
  int rStart = 0;
  for (int i = 1; i <= rawInlN; ++i) {
    bool split = (i == rawInlN);
    if (!split) {
      const int prev = rawInlIdx[i - 1];
      const int curr = rawInlIdx[i];
      split = (std::fabs(ss[curr] - ss[prev]) > LINE_RUN_GAP_S_MM ||
               std::fabs(zs[curr] - zs[prev]) > LINE_RUN_GAP_Z_MM);
    }
    if (split) {
      runStarts[runCount] = rStart;
      runEnds[runCount] = i;
      runMedZ[runCount] = medianOfKeys(rawInlIdx, rStart, i, zs, scratch);
      double efSum = 0.0;
      for (int j = rStart; j < i; ++j) efSum += edgeFracs[rawInlIdx[j]];
      runMeanEf[runCount] = efSum / static_cast<double>(i - rStart);
      runCount++;
      rStart = i;
    }
  }

  int mainRun = 0;
  int mainRunLen = runEnds[0] - runStarts[0];
  for (int r = 1; r < runCount; ++r) {
    const int len = runEnds[r] - runStarts[r];
    if (len > mainRunLen || (len == mainRunLen && runMeanEf[r] < runMeanEf[mainRun])) {
      mainRun = r;
      mainRunLen = len;
    }
  }
  const double mainMedZ = runMedZ[mainRun];
  const double mainSMin = ss[rawInlIdx[runStarts[mainRun]]];
  const double mainSMax = ss[rawInlIdx[runEnds[mainRun] - 1]];

  int* coreInlIdx = sb.idxB.data();
  int coreInlN = 0;
  for (int r = 0; r < runCount; ++r) {
    const int len = runEnds[r] - runStarts[r];
    const double dzMed = std::fabs(runMedZ[r] - mainMedZ);
    const double rSMin = ss[rawInlIdx[runStarts[r]]];
    const double rSMax = ss[rawInlIdx[runEnds[r] - 1]];
    const double gapS = std::max(0.0, std::max(rSMin - mainSMax, mainSMin - rSMax));
    const bool keepRun =
        (r == mainRun) ||
        (len >= 8 && (dzMed <= 120.0 || (std::fabs(lineM) < 0.30 && dzMed <= 160.0))) ||
        (len >= 20 && runMeanEf[r] < 0.85 && gapS <= 110.0 && dzMed <= 170.0);
    if (keepRun) {
      for (int j = runStarts[r]; j < runEnds[r]; ++j) {
        coreInlIdx[coreInlN++] = rawInlIdx[j];
      }
    }
  }

  if (coreInlN < rawInlN && coreInlN >= 4) {
    double cSumS = 0.0, cSumZ = 0.0, cSumSS = 0.0, cSumSZ = 0.0;
    for (int i = 0; i < coreInlN; ++i) {
      const int idx = coreInlIdx[i];
      const double sv = ss[idx];
      const double zv = zs[idx];
      cSumS += sv;
      cSumZ += zv;
      cSumSS += sv * sv;
      cSumSZ += sv * zv;
    }
    const double denom = static_cast<double>(coreInlN) * cSumSS - cSumS * cSumS;
    if (std::fabs(denom) > 1e-6) {
      const double rm = (static_cast<double>(coreInlN) * cSumSZ - cSumS * cSumZ) / denom;
      const double rb = (cSumZ - rm * cSumS) / static_cast<double>(coreInlN);
      if (std::isfinite(rm) && std::isfinite(rb) && std::fabs(rm) <= 6.0) {
        lineM = rm;
        lineB = rb;
      }
    }
  }

  double lineSMin = std::numeric_limits<double>::infinity();
  double lineSMax = -std::numeric_limits<double>::infinity();
  double lineZMin = std::numeric_limits<double>::infinity();
  double lineZMax = -std::numeric_limits<double>::infinity();
  double coreEfSum = 0.0;
  for (int i = 0; i < coreInlN; ++i) {
    const int idx = coreInlIdx[i];
    const double sv = ss[idx];
    const double zv = zs[idx];
    if (sv < lineSMin) lineSMin = sv;
    if (sv > lineSMax) lineSMax = sv;
    if (zv < lineZMin) lineZMin = zv;
    if (zv > lineZMax) lineZMax = zv;
    coreEfSum += edgeFracs[idx];
    scratch[i] = std::fabs(zv - (lineM * sv + lineB));
  }
  const double coreMeanEdgeFrac = coreEfSum / static_cast<double>(coreInlN);
  std::nth_element(scratch, scratch + (coreInlN / 2), scratch + coreInlN);
  const double lineMadMm = scratch[coreInlN / 2];

  // 3. Clamped protrusion + bracketed concave recess vs depth order.
  int* protIdx = sb.protIdx.data();
  double* protByPt = sb.protByPt.data();
  int protN = 0;
  int* concaveIdx = sb.concaveIdx.data();
  double* concaveByPt = sb.concaveByPt.data();
  int concaveN = 0;
  int* behindIdx = sb.behindIdx.data();
  int behindCount = 0;
  const bool canBracketConcave = (lineSMax - lineSMin) > CONCAVE_BRACKET_PAD_MM * 2.5;
  for (int k = 0; k < n; ++k) {
    const double sv = ss[k];
    const double zv = zs[k];
    const double zBg = lineM * sv + lineB;
    const double pth = std::max(3.8, std::min(9.5, std::max(lineMadMm * 3.0, zBg * 0.012)));
    const bool inSpan = (sv >= (lineSMin - LINE_SPAN_PAD_MM) && sv <= (lineSMax + LINE_SPAN_PAD_MM));
    if (inSpan) {
      const double prot = zBg - zv;
      if (prot >= pth && zv <= lineZMax - 3.5) {
        protIdx[protN++] = k;
        protByPt[k] = prot;
      } else if (-prot >= pth) {
        const double recess = -prot;
        const bool strictlyBracketed = canBracketConcave &&
                                       sv >= (lineSMin + CONCAVE_BRACKET_PAD_MM) &&
                                       sv <= (lineSMax - CONCAVE_BRACKET_PAD_MM);
        if (strictlyBracketed && recess <= CONCAVE_MAX_DEPTH_MM &&
            edgeFracs[k] <= MAX_CLUSTER_EDGE_FRAC) {
          concaveIdx[concaveN++] = k;
          concaveByPt[k] = recess;
        } else if (recess >= std::max(18.0, zBg * 0.04)) {
          behindIdx[behindCount++] = k;
        }
      }
    } else {
      const double outPth = std::max(3.8, std::min(9.5, std::max(lineMadMm * 3.0, lineZMin * 0.012)));
      if (zv <= lineZMin - outPth) {
        protIdx[protN++] = k;
        protByPt[k] = lineZMin - zv;
      } else if (zv >= lineZMax + std::max(18.0, lineZMax * 0.04)) {
        behindIdx[behindCount++] = k;
      }
    }
  }

  // 4. Case A: Contiguous protruding clusters.
  if (protN >= MIN_PROTRUDING_PTS) {
    sortIndicesBy(protIdx, 0, protN, ss);
    int* cStarts = sb.cStarts.data();
    int* cEnds = sb.cEnds.data();
    double* cMeanEf = sb.cMeanEf.data();
    double* cMedZ = sb.cMedZ.data();
    double* cMaxProt = sb.cMaxProt.data();
    int validClusters = 0;
    double maxValidClusterD = 0.0;

    int cStart = 0;
    for (int i = 1; i <= protN; ++i) {
      bool split = (i == protN);
      if (!split) {
        const int prev = protIdx[i - 1];
        const int curr = protIdx[i];
        split = (std::fabs(ss[curr] - ss[prev]) > CLUSTER_GAP_S_MM ||
                 std::fabs(zs[curr] - zs[prev]) > CLUSTER_GAP_Z_MM);
      }
      if (split) {
        const int cSize = i - cStart;
        if (cSize >= MIN_PROTRUDING_PTS) {
          double efSum = 0.0;
          double maxP = 0.0;
          for (int j = cStart; j < i; ++j) {
            const int idx = protIdx[j];
            efSum += edgeFracs[idx];
            if (protByPt[idx] > maxP) maxP = protByPt[idx];
          }
          const double meanEf = efSum / static_cast<double>(cSize);
          if (meanEf <= MAX_CLUSTER_EDGE_FRAC) {
            const double medZ = medianOfKeys(protIdx, cStart, i, zs, scratch);
            const double cD = 1000.0 / std::max(80.0, medZ);
            cStarts[validClusters] = cStart;
            cEnds[validClusters] = i;
            cMeanEf[validClusters] = meanEf;
            cMedZ[validClusters] = medZ;
            cMaxProt[validClusters] = maxP;
            if (cD > maxValidClusterD) maxValidClusterD = cD;
            validClusters++;
          }
        }
        cStart = i;
      }
    }

    if (validClusters > 0) {
      int bestC = -1;
      double bestScore = -1.0;
      for (int c = 0; c < validClusters; ++c) {
        const double ef = cMeanEf[c];
        const int cSize = cEnds[c] - cStarts[c];
        const double cD = 1000.0 / std::max(80.0, cMedZ[c]);
        const double centerWeight = std::exp(-MIDDLE_GRAVITY_K * ef * ef);
        const double nearWeight = std::exp(-NEAR_ADVANTAGE_K * std::max(0.0, maxValidClusterD - cD));
        const double protWeight = 0.45 + 0.55 * std::min(1.0, cMaxProt[c] / 50.0);
        const double sizeWeight = 0.70 + 0.30 * std::min(1.0, static_cast<double>(cSize) / 25.0);
        const double continuityWeight =
            (std::isfinite(in.preferredDiopters) && in.preferredDiopters > 0.15 &&
             std::fabs(cD - in.preferredDiopters) <= CONTINUITY_TOL_D)
                ? CONTINUITY_BONUS
                : 1.0;
        const double score = centerWeight * nearWeight * protWeight * sizeWeight * continuityWeight;
        if (score > bestScore) {
          bestScore = score;
          bestC = c;
        }
      }
      if (bestC >= 0) {
        const int bStart = cStarts[bestC];
        const int bLen = cEnds[bestC] - bStart;
        if (buildMiddleWeightedReading(
                protIdx + bStart, bLen, ss, zs, us, vs, edgeFracs, sb,
                MODE_OBJECT_BREAK, in.maxDiopters, static_cast<float>(cMaxProt[bestC]),
                wxs, wys, wzs, TAG_BREAK, out)) {
          return true;
        }
      }
    }
  }

  // 5. Case B: Foreground core line in front of receding wall.
  if (behindCount >= 6 && coreInlN >= 4) {
    if (coreMeanEdgeFrac <= MAX_CLUSTER_EDGE_FRAC) {
      return buildMiddleWeightedReading(
          coreInlIdx, coreInlN, ss, zs, us, vs, edgeFracs, sb,
          MODE_OBJECT_BREAK, in.maxDiopters, 0.0f, wxs, wys, wzs, TAG_FG_CORE, out);
    }
    return buildMiddleWeightedReading(
        behindIdx, behindCount, ss, zs, us, vs, edgeFracs, sb,
        MODE_FLAT_LINE, in.maxDiopters, 0.0f, wxs, wys, wzs, TAG_FLAT, out);
  }

  // 5b. Case B2: Bracketed concave recess/groove.
  if (concaveN >= 5) {
    sortIndicesBy(concaveIdx, 0, concaveN, ss);
    int bestStart = -1;
    int bestEnd = -1;
    double bestRecess = 0.0;
    double bestSc = -1.0;
    int cStart = 0;
    for (int i = 1; i <= concaveN; ++i) {
      bool split = (i == concaveN);
      if (!split) {
        const int prev = concaveIdx[i - 1];
        const int curr = concaveIdx[i];
        split = (std::fabs(ss[curr] - ss[prev]) > CLUSTER_GAP_S_MM ||
                 std::fabs(zs[curr] - zs[prev]) > CLUSTER_GAP_Z_MM);
      }
      if (split) {
        const int cSize = i - cStart;
        if (cSize >= 5) {
          double efSum = 0.0;
          double maxR = 0.0;
          for (int j = cStart; j < i; ++j) {
            const int idx = concaveIdx[j];
            efSum += edgeFracs[idx];
            if (concaveByPt[idx] > maxR) maxR = concaveByPt[idx];
          }
          const double meanEf = efSum / static_cast<double>(cSize);
          if (meanEf <= MAX_CLUSTER_EDGE_FRAC) {
            const double sc = std::exp(-MIDDLE_GRAVITY_K * meanEf * meanEf) *
                              (0.5 + 0.5 * std::min(1.0, maxR / 30.0)) *
                              (0.7 + 0.3 * std::min(1.0, static_cast<double>(cSize) / 20.0));
            if (sc > bestSc) {
              bestSc = sc;
              bestStart = cStart;
              bestEnd = i;
              bestRecess = maxR;
            }
          }
        }
        cStart = i;
      }
    }
    if (bestStart >= 0) {
      const int bLen = bestEnd - bestStart;
      if (buildMiddleWeightedReading(
              concaveIdx + bestStart, bLen, ss, zs, us, vs, edgeFracs, sb,
              MODE_OBJECT_BREAK, in.maxDiopters, static_cast<float>(bestRecess),
              wxs, wys, wzs, TAG_CONCAVE, out)) {
        return true;
      }
    }
  }

  // 6. Case C: Pure clean flat straight line.
  const int* flatIdx = nullptr;
  int flatCount = 0;
  if (coreInlN >= 4 && coreMeanEdgeFrac <= MAX_CLUSTER_EDGE_FRAC) {
    flatIdx = coreInlIdx;
    flatCount = coreInlN;
  } else {
    int* interior = sb.idxA.data();
    int interiorN = 0;
    for (int k = 0; k < n; ++k) {
      if (edgeFracs[k] <= MAX_CLUSTER_EDGE_FRAC) interior[interiorN++] = k;
    }
    if (interiorN >= 4) {
      flatIdx = interior;
      flatCount = interiorN;
    } else {
      for (int k = 0; k < n; ++k) interior[k] = k;
      flatIdx = interior;
      flatCount = n;
    }
  }
  return buildMiddleWeightedReading(
      flatIdx, flatCount, ss, zs, us, vs, edgeFracs, sb,
      MODE_FLAT_LINE, in.maxDiopters, 0.0f, wxs, wys, wzs, TAG_FLAT, out);
}

}  // namespace high_res_laser_af
