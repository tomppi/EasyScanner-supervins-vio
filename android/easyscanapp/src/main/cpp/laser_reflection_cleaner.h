#pragma once

// Portable C++17 multi-view 3D ray-space laser reflection & outlier cleaner.
// Shared 1:1 between Android (`native_laser_exporter.cpp`) and PC CUDA Worker (`pc_worker_core.cpp`).
//
// Zero JNI / zero OpenCV dependencies. Uses a flat open-addressed 64-bit hash table (~50x less RAM
// than dense 3D voxel grids) to perform:
//   1. Dual-ray exit-then-reenter opaque occlusion test (Camera -> P and LaserEmitter -> P)
//   2. Ghost-dominated voxel purge
//   3. Multi-view free-space carving (up to 100k confirmed unblocked solid-surface rays)
//   4. Isolated single-sweep speck removal
// Protected by a conservative safety fuse (`kept >= 50%` and `kept >= 200`).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#if defined(__ANDROID__) && !defined(GLOBAL_RACO_BA_HOST_TEST) && !defined(LASER_CLEAN_HOST_TEST)
#include "cpu_topology.h"
#endif

namespace supervins {
namespace laser_clean {

constexpr int kMinCleanPoints = 200;
constexpr int kMinSweepBuckets = 3;
#if defined(__ANDROID__) && !defined(GLOBAL_RACO_BA_HOST_TEST) && !defined(LASER_CLEAN_HOST_TEST)
constexpr int64_t kMaxGridCells = 8000000LL;
#else
constexpr int64_t kMaxGridCells = 64000000LL;
#endif
constexpr uint64_t kEmptyVoxelKey = ~0ULL;
constexpr uint8_t kCleanFlagSolid = 1u;
constexpr uint8_t kCleanFlagClosed = 2u;

inline uint64_t hashMix64(uint64_t k) {
  k ^= k >> 30;
  k *= 0xbf58476d1ce4e5b9ULL;
  k ^= k >> 27;
  k *= 0x94d049bb133111ebULL;
  k ^= k >> 31;
  return k;
}

inline uint64_t packVoxelKey21(int32_t kx, int32_t ky, int32_t kz) {
  return ((static_cast<uint64_t>(static_cast<uint32_t>(kx)) & 0x1FFFFFULL) << 42) |
         ((static_cast<uint64_t>(static_cast<uint32_t>(ky)) & 0x1FFFFFULL) << 21) |
         (static_cast<uint64_t>(static_cast<uint32_t>(kz)) & 0x1FFFFFULL);
}

inline bool smallestEigenvector3x3(
    double a00, double a01, double a02,
    double a11, double a12, double a22,
    double& outNx, double& outNy, double& outNz) {
  double a[3][3] = {
      {a00, a01, a02},
      {a01, a11, a12},
      {a02, a12, a22},
  };
  double v[3][3] = {
      {1.0, 0.0, 0.0},
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0},
  };
  for (int iter = 0; iter < 24; ++iter) {
    int p = 0, q = 1;
    double maxOff = std::fabs(a[0][1]);
    if (std::fabs(a[0][2]) > maxOff) { maxOff = std::fabs(a[0][2]); p = 0; q = 2; }
    if (std::fabs(a[1][2]) > maxOff) { maxOff = std::fabs(a[1][2]); p = 1; q = 2; }
    if (maxOff < 1e-12) break;

    const double diff = a[q][q] - a[p][p];
    double t = 0.0;
    if (std::fabs(a[p][q]) >= 1e-30) {
      const double phi = diff / (2.0 * a[p][q]);
      t = (phi >= 0.0)
          ? (1.0 / (phi + std::sqrt(1.0 + phi * phi)))
          : (-1.0 / (-phi + std::sqrt(1.0 + phi * phi)));
    }
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;
    const double app = a[p][p];
    const double aqq = a[q][q];
    const double apq = a[p][q];
    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = 0.0;
    a[q][p] = 0.0;
    for (int r = 0; r < 3; ++r) {
      if (r != p && r != q) {
        const double arp = a[r][p];
        const double arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
      }
      const double vrp = v[r][p];
      const double vrq = v[r][q];
      v[r][p] = c * vrp - s * vrq;
      v[r][q] = s * vrp + c * vrq;
    }
  }
  int minIdx = 0;
  if (a[1][1] < a[minIdx][minIdx]) minIdx = 1;
  if (a[2][2] < a[minIdx][minIdx]) minIdx = 2;
  const double nx = v[0][minIdx];
  const double ny = v[1][minIdx];
  const double nz = v[2][minIdx];
  const double norm = std::sqrt(nx * nx + ny * ny + nz * nz);
  if (!std::isfinite(norm) || norm < 1e-12) return false;
  outNx = nx / norm;
  outNy = ny / norm;
  outNz = nz / norm;
  return true;
}

struct CleanVoxelSlot {
  uint64_t key = kEmptyVoxelKey;
  int32_t ptCnt = 0;
  int32_t lastBucket = 0;
  int32_t killedB = 0;
  int32_t ptCntB = 0;
  uint16_t sweepCnt = 0;
  uint16_t sweepCntB = 0;
  uint16_t carveCnt = 0;
  uint8_t flags = 0;
  uint8_t pad = 0;
};

class FlatCleanVoxelMap {
public:
  void init(size_t expectedEntries) {
    size_t cap = 1024;
    const size_t minCap = std::max<size_t>(1024, expectedEntries * 2);
    while (cap < minCap) cap <<= 1;
    slots_.assign(cap, CleanVoxelSlot{});
    mask_ = cap - 1;
    size_ = 0;
  }

  size_t capacity() const { return slots_.size(); }
  CleanVoxelSlot* data() { return slots_.data(); }
  const CleanVoxelSlot* data() const { return slots_.data(); }

  int32_t findOrInsert(uint64_t key) {
    if ((size_ + 1) * 10 >= slots_.size() * 7) {
      rehash(slots_.size() * 2);
    }
    size_t idx = static_cast<size_t>(hashMix64(key)) & mask_;
    while (true) {
      CleanVoxelSlot& s = slots_[idx];
      if (s.key == key) return static_cast<int32_t>(idx);
      if (s.key == kEmptyVoxelKey) {
        s.key = key;
        size_++;
        return static_cast<int32_t>(idx);
      }
      idx = (idx + 1) & mask_;
    }
  }

  int32_t findSlot(uint64_t key) const {
    size_t idx = static_cast<size_t>(hashMix64(key)) & mask_;
    while (true) {
      const CleanVoxelSlot& s = slots_[idx];
      if (s.key == key) return static_cast<int32_t>(idx);
      if (s.key == kEmptyVoxelKey) return -1;
      idx = (idx + 1) & mask_;
    }
  }

private:
  void rehash(size_t newCap) {
    std::vector<CleanVoxelSlot> old = std::move(slots_);
    slots_.assign(newCap, CleanVoxelSlot{});
    mask_ = newCap - 1;
    for (const auto& s : old) {
      if (s.key == kEmptyVoxelKey) continue;
      size_t idx = static_cast<size_t>(hashMix64(s.key)) & mask_;
      while (slots_[idx].key != kEmptyVoxelKey) {
        idx = (idx + 1) & mask_;
      }
      slots_[idx] = s;
    }
  }

  std::vector<CleanVoxelSlot> slots_;
  size_t mask_ = 0;
  size_t size_ = 0;
};

inline bool inferLaserEmitterCamMeters(
    const float* pointsCamM,
    const int* offsets,
    const int* counts,
    int totalFrames,
    float outEmitter3[3]) {
  if (!pointsCamM || !offsets || !counts || totalFrames <= 0) return false;
  std::vector<double> sample;
  sample.reserve(1500);
  const int frameStep = std::max(1, totalFrames / 60);
  for (int fi = 0; fi < totalFrames && sample.size() < 1500; fi += frameStep) {
    const int off = offsets[fi];
    const int nPts = counts[fi];
    if (off < 0 || nPts < 8) continue;
    const int pStep = std::max(1, nPts / 12);
    for (int pi = 0; pi < nPts && sample.size() < 1500; pi += pStep) {
      const size_t b = static_cast<size_t>(off) + static_cast<size_t>(pi) * 3;
      const double x = static_cast<double>(pointsCamM[b]);
      const double y = static_cast<double>(pointsCamM[b + 1]);
      const double z = static_cast<double>(pointsCamM[b + 2]);
      if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && z >= 0.06 && z <= 1.8) {
        sample.push_back(x);
        sample.push_back(y);
        sample.push_back(z);
      }
    }
  }
  const size_t m = sample.size() / 3;
  if (m < 30) return false;

  double mx = 0.0, my = 0.0, mz = 0.0;
  for (size_t i = 0; i < m; ++i) {
    mx += sample[i * 3];
    my += sample[i * 3 + 1];
    mz += sample[i * 3 + 2];
  }
  mx /= static_cast<double>(m);
  my /= static_cast<double>(m);
  mz /= static_cast<double>(m);

  double c00 = 0.0, c01 = 0.0, c02 = 0.0, c11 = 0.0, c12 = 0.0, c22 = 0.0;
  for (size_t i = 0; i < m; ++i) {
    const double dx = sample[i * 3] - mx;
    const double dy = sample[i * 3 + 1] - my;
    const double dz = sample[i * 3 + 2] - mz;
    c00 += dx * dx; c01 += dx * dy; c02 += dx * dz;
    c11 += dy * dy; c12 += dy * dz; c22 += dz * dz;
  }

  double nx = 0.0, ny = 0.0, nz = 0.0;
  if (!smallestEigenvector3x3(c00, c01, c02, c11, c12, c22, nx, ny, nz)) return false;
  double d = nx * mx + ny * my + nz * mz;
  if (d < 0.0) {
    nx = -nx; ny = -ny; nz = -nz; d = -d;
  }
  if (!std::isfinite(d) || d < 0.015 || d > 0.35) return false;

  double sqSum = 0.0;
  for (size_t i = 0; i < m; ++i) {
    const double res = nx * sample[i * 3] + ny * sample[i * 3 + 1] + nz * sample[i * 3 + 2] - d;
    sqSum += res * res;
  }
  const double rmsM = std::sqrt(sqSum / static_cast<double>(m));
  if (!std::isfinite(rmsM) || rmsM > 0.004) return false;

  outEmitter3[0] = static_cast<float>(nx * d);
  outEmitter3[1] = static_cast<float>(ny * d);
  outEmitter3[2] = static_cast<float>(nz * d);
  return true;
}

struct CleanReflectionsStats {
  bool applied = false;
  int keptCount = 0;
  int droppedCount = 0;
  int totalCount = 0;
  int behindOpaqueCount = 0;
  int ghostVoxelCount = 0;
  int carvedAirCount = 0;
  int isolatedSpeckCount = 0;
  bool roiFocusApplied = false;
  float effectiveVoxelMm = 0.0f;
  double elapsedMs = 0.0;
  std::string bypassReason;
};

inline CleanReflectionsStats cleanLaserReflections(
    float* worldXyzM,
    float* worldCamM,
    const int* frameIds,
    int count,
    const float* worldEmitterM,
    float voxelMm = 2.5f,
    int sweepBucketFrames = 10,
    int maxThreads = 0,
    const float* roiAabb6M = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  CleanReflectionsStats st;
  st.totalCount = count;
  st.keptCount = count;
  if (count < kMinCleanPoints || !worldXyzM || !worldCamM || !frameIds) {
    st.bypassReason = "too_few_pts";
    return st;
  }
  const bool hasEmitter = (worldEmitterM != nullptr);

  const int bucketDiv = std::max(1, sweepBucketFrames);
  int distinctBuckets = 0;
  int prevBucket = std::numeric_limits<int>::min();
  for (int i = 0; i < count; ++i) {
    const int b = frameIds[i] / bucketDiv;
    if (b != prevBucket) {
      distinctBuckets++;
      prevBucket = b;
    }
  }
  if (distinctBuckets < kMinSweepBuckets) {
    st.bypassReason = "few_sweeps_" + std::to_string(distinctBuckets);
    return st;
  }

  // Robust [0.2%, 99.8%] bounding box (sampled <= 65,536 pts).
  const int stride = std::max(1, count / 65536);
  const int sCap = (count + stride - 1) / stride;
  std::vector<float> sx(static_cast<size_t>(sCap));
  std::vector<float> sy(static_cast<size_t>(sCap));
  std::vector<float> sz(static_cast<size_t>(sCap));
  int sn = 0;
  for (int idx = 0; idx < count && sn < sCap; idx += stride) {
    const size_t o = static_cast<size_t>(idx) * 3;
    const float x = worldXyzM[o], y = worldXyzM[o + 1], z = worldXyzM[o + 2];
    if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
      sx[sn] = x; sy[sn] = y; sz[sn] = z;
      sn++;
    }
  }
  if (sn < 64) {
    st.bypassReason = "bad_bounds";
    return st;
  }
  std::sort(sx.begin(), sx.begin() + sn);
  std::sort(sy.begin(), sy.begin() + sn);
  std::sort(sz.begin(), sz.begin() + sn);
  const int loI = std::clamp(static_cast<int>(sn * 0.002f), 0, sn - 1);
  const int hiI = std::clamp(static_cast<int>(sn * 0.998f), loI, sn - 1);
  constexpr float kPadM = 0.010f;
  float minX = sx[loI] - kPadM, maxX = sx[hiI] + kPadM;
  float minY = sy[loI] - kPadM, maxY = sy[hiI] + kPadM;
  float minZ = sz[loI] - kPadM, maxZ = sz[hiI] + kPadM;

  const bool isFineVox = (voxelMm > 0.0f && voxelMm < 1.30f);

  // Optional locked 3D Scan Box ROI focus: clamps the voxel hash grid tightly onto the scanned
  // object (+40 mm pad on standard res; +15 mm on 12 MP fine voxel since scan_box already adds +35 mm).
  bool roiActive = false;
  if (roiAabb6M != nullptr &&
      std::isfinite(roiAabb6M[0]) && std::isfinite(roiAabb6M[1]) && std::isfinite(roiAabb6M[2]) &&
      std::isfinite(roiAabb6M[3]) && std::isfinite(roiAabb6M[4]) && std::isfinite(roiAabb6M[5]) &&
      roiAabb6M[3] > roiAabb6M[0] + 0.010f &&
      roiAabb6M[4] > roiAabb6M[1] + 0.010f &&
      roiAabb6M[5] > roiAabb6M[2] + 0.010f) {
    const float kRoiPadM = isFineVox ? 0.015f : 0.040f;
    const float rMinX = roiAabb6M[0] - kRoiPadM, rMaxX = roiAabb6M[3] + kRoiPadM;
    const float rMinY = roiAabb6M[1] - kRoiPadM, rMaxY = roiAabb6M[4] + kRoiPadM;
    const float rMinZ = roiAabb6M[2] - kRoiPadM, rMaxZ = roiAabb6M[5] + kRoiPadM;
    int insideCount = 0;
    for (int i = 0; i < count; ++i) {
      const size_t o = static_cast<size_t>(i) * 3;
      const float x = worldXyzM[o], y = worldXyzM[o + 1], z = worldXyzM[o + 2];
      if (x >= rMinX && x <= rMaxX && y >= rMinY && y <= rMaxY && z >= rMinZ && z <= rMaxZ) {
        insideCount++;
      }
    }
    const int minInside = std::min(2000, std::max(kMinCleanPoints, count / 5));
    if (insideCount >= minInside && insideCount >= static_cast<int>(count * 0.15f)) {
      const float cMinX = std::max(minX, rMinX), cMaxX = std::min(maxX, rMaxX);
      const float cMinY = std::max(minY, rMinY), cMaxY = std::min(maxY, rMaxY);
      const float cMinZ = std::max(minZ, rMinZ), cMaxZ = std::min(maxZ, rMaxZ);
      if (cMaxX - cMinX >= 0.015f && cMaxY - cMinY >= 0.015f && cMaxZ - cMinZ >= 0.015f) {
        minX = cMinX; maxX = cMaxX;
        minY = cMinY; maxY = cMaxY;
        minZ = cMinZ; maxZ = cMaxZ;
        roiActive = true;
      }
    }
  }
  const float spanX = maxX - minX, spanY = maxY - minY, spanZ = maxZ - minZ;
  if (!std::isfinite(spanX) || !std::isfinite(spanY) || !std::isfinite(spanZ) ||
      std::max({spanX, spanY, spanZ}) < 0.015f) {
    st.bypassReason = "tiny_span";
    return st;
  }

  float voxM = std::clamp(voxelMm * 0.001f, 0.0006f, 0.010f);
  int gx = static_cast<int>(std::ceil(spanX / voxM)) + 2;
  int gy = static_cast<int>(std::ceil(spanY / voxM)) + 2;
  int gz = static_cast<int>(std::ceil(spanZ / voxM)) + 2;
  while (static_cast<int64_t>(gx) * static_cast<int64_t>(gy) * static_cast<int64_t>(gz) > kMaxGridCells) {
    voxM *= 1.25f;
    gx = static_cast<int>(std::ceil(spanX / voxM)) + 2;
    gy = static_cast<int>(std::ceil(spanY / voxM)) + 2;
    gz = static_cast<int>(std::ceil(spanZ / voxM)) + 2;
  }
  const float invVox = 1.0f / voxM;
  st.roiFocusApplied = roiActive;
  st.effectiveVoxelMm = voxM * 1000.0f;

  // Pass 1: Bin occupied voxels into flat open-addressed C++ hash table.
  FlatCleanVoxelMap grid;
  grid.init(static_cast<size_t>(std::min(count, 262144)));
  std::vector<uint64_t> ptKeys(static_cast<size_t>(count), kEmptyVoxelKey);
  int inGridCount = 0;

  for (int i = 0; i < count; ++i) {
    const size_t o = static_cast<size_t>(i) * 3;
    const int ix = static_cast<int>(std::floor((worldXyzM[o] - minX) * invVox));
    const int iy = static_cast<int>(std::floor((worldXyzM[o + 1] - minY) * invVox));
    const int iz = static_cast<int>(std::floor((worldXyzM[o + 2] - minZ) * invVox));
    if (ix < 0 || ix >= gx || iy < 0 || iy >= gy || iz < 0 || iz >= gz) {
      continue;
    }
    inGridCount++;
    const uint64_t key = packVoxelKey21(ix, iy, iz);
    ptKeys[i] = key;
    const int32_t slotIdx = grid.findOrInsert(key);
    CleanVoxelSlot& s = grid.data()[slotIdx];
    s.ptCnt++;
    const int b = (frameIds[i] / bucketDiv) + 1;
    if (s.lastBucket != b) {
      s.lastBucket = b;
      if (s.sweepCnt < 32767u) s.sweepCnt++;
    }
  }

  // Solid opaque surface mask + O(solidCells) 6-neighbor 1-voxel hole bridge.
  std::vector<int32_t> solidCoords;
  solidCoords.reserve(16384 * 3);
  int solidCells = 0;
  for (size_t si = 0; si < grid.capacity(); ++si) {
    CleanVoxelSlot& s = grid.data()[si];
    if (s.key == kEmptyVoxelKey) continue;
    s.lastBucket = 0;
    const bool isSolidCell = isFineVox
        ? ((s.sweepCnt >= 4 && s.ptCnt >= 12) || (s.sweepCnt >= 2 && s.ptCnt >= 48))
        : ((s.sweepCnt >= 4 && s.ptCnt >= 12) || s.ptCnt >= 28);
    if (isSolidCell) {
      s.flags |= (kCleanFlagSolid | kCleanFlagClosed);
      solidCells++;
      const int32_t ix = static_cast<int32_t>((s.key >> 42) & 0x1FFFFFULL);
      const int32_t iy = static_cast<int32_t>((s.key >> 21) & 0x1FFFFFULL);
      const int32_t iz = static_cast<int32_t>(s.key & 0x1FFFFFULL);
      solidCoords.push_back(ix);
      solidCoords.push_back(iy);
      solidCoords.push_back(iz);
    }
  }
  if (solidCells < 20) {
    st.elapsedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.bypassReason = "few_solid_" + std::to_string(solidCells);
    return st;
  }

  const size_t nSolid = solidCoords.size() / 3;
  auto isSolidAt = [&](int32_t x, int32_t y, int32_t z) -> bool {
    const int32_t sl = grid.findSlot(packVoxelKey21(x, y, z));
    return sl >= 0 && (grid.data()[sl].flags & kCleanFlagSolid) != 0;
  };
  std::vector<uint64_t> bridgedKeys;
  bridgedKeys.reserve(nSolid);
  for (size_t k = 0; k < nSolid; ++k) {
    const int32_t ix = solidCoords[k * 3];
    const int32_t iy = solidCoords[k * 3 + 1];
    const int32_t iz = solidCoords[k * 3 + 2];
    if (iy >= 1 && iy < gy - 1 && iz >= 1 && iz < gz - 1 && ix + 2 < gx && isSolidAt(ix + 2, iy, iz)) {
      if (!isFineVox ||
          (int(isSolidAt(ix + 1, iy - 1, iz)) + int(isSolidAt(ix + 1, iy + 1, iz)) +
           int(isSolidAt(ix + 1, iy, iz - 1)) + int(isSolidAt(ix + 1, iy, iz + 1))) >= 2) {
        bridgedKeys.push_back(packVoxelKey21(ix + 1, iy, iz));
      }
    }
    if (ix >= 1 && ix < gx - 1 && iz >= 1 && iz < gz - 1 && iy + 2 < gy && isSolidAt(ix, iy + 2, iz)) {
      if (!isFineVox ||
          (int(isSolidAt(ix - 1, iy + 1, iz)) + int(isSolidAt(ix + 1, iy + 1, iz)) +
           int(isSolidAt(ix, iy + 1, iz - 1)) + int(isSolidAt(ix, iy + 1, iz + 1))) >= 2) {
        bridgedKeys.push_back(packVoxelKey21(ix, iy + 1, iz));
      }
    }
    if (ix >= 1 && ix < gx - 1 && iy >= 1 && iy < gy - 1 && iz + 2 < gz && isSolidAt(ix, iy, iz + 2)) {
      if (!isFineVox ||
          (int(isSolidAt(ix - 1, iy, iz + 1)) + int(isSolidAt(ix + 1, iy, iz + 1)) +
           int(isSolidAt(ix, iy - 1, iz + 1)) + int(isSolidAt(ix, iy + 1, iz + 1))) >= 2) {
        bridgedKeys.push_back(packVoxelKey21(ix, iy, iz + 1));
      }
    }
  }
  for (uint64_t bk : bridgedKeys) {
    const int32_t sl = grid.findOrInsert(bk);
    grid.data()[sl].flags |= kCleanFlagClosed;
  }

  std::vector<int32_t> ptSlots(static_cast<size_t>(count), -1);
  for (int i = 0; i < count; ++i) {
    if (ptKeys[i] != kEmptyVoxelKey) {
      ptSlots[i] = grid.findSlot(ptKeys[i]);
    }
  }
  std::vector<uint64_t>().swap(ptKeys);

  // Pass 2: Parallel dual-ray exit-then-reenter opaque occlusion check.
  const float stepM = std::max(isFineVox ? 0.00045f : 0.0014f, voxM * 0.64f);
  const float startM = std::max(isFineVox ? 0.0010f : 0.0020f, voxM * (isFineVox ? 1.15f : 0.80f));
  constexpr float kMaxMarchM = 0.140f;
  constexpr float kEndMarginM = 0.020f;

  auto isRayBlocked = [&](float px, float py, float pz, float ox, float oy, float oz) -> bool {
    const float vx = ox - px, vy = oy - py, vz = oz - pz;
    const float dist = std::sqrt(vx * vx + vy * vy + vz * vz);
    const float limit = std::min(kMaxMarchM, dist - kEndMarginM);
    if (!std::isfinite(dist) || limit <= startM) return false;
    const float invD = 1.0f / dist;
    const float dx = vx * invD, dy = vy * invD, dz = vz * invD;
    int airRun = 0;
    bool leftAir = false;
    for (float d = startM; d < limit; d += stepM) {
      const int qx = static_cast<int>(std::floor((px + dx * d - minX) * invVox));
      const int qy = static_cast<int>(std::floor((py + dy * d - minY) * invVox));
      const int qz = static_cast<int>(std::floor((pz + dz * d - minZ) * invVox));
      int32_t sl = -1;
      if (qx >= 0 && qx < gx && qy >= 0 && qy < gy && qz >= 0 && qz < gz) {
        sl = grid.findSlot(packVoxelKey21(qx, qy, qz));
      }
      const bool isSol = (sl >= 0) && ((grid.data()[sl].flags & kCleanFlagClosed) != 0);
      const bool isEmptyAir = !isSol && (sl < 0 || grid.data()[sl].ptCnt == 0);
      if (isEmptyAir) {
        airRun++;
        if (airRun >= 2) leftAir = true;
      } else if (isSol) {
        if (leftAir) return true;
        airRun = 0;
      }
    }
    return false;
  };

  std::vector<uint8_t> isBehind(static_cast<size_t>(count), 0);
  const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
#if defined(__ANDROID__) && !defined(GLOBAL_RACO_BA_HOST_TEST) && !defined(LASER_CLEAN_HOST_TEST)
  const int capThreads = (maxThreads > 0) ? std::clamp(maxThreads, 1, 6) : std::clamp(hw, 2, 4);
#else
  const int capThreads = (maxThreads > 0) ? std::clamp(maxThreads, 1, 16) : std::clamp(hw, 2, 8);
#endif
  const int nWorkers = (count >= 16384) ? capThreads : 1;

  if (nWorkers <= 1) {
    for (int i = 0; i < count; ++i) {
      if (ptSlots[i] < 0) continue;
      const size_t o = static_cast<size_t>(i) * 3;
      const float px = worldXyzM[o], py = worldXyzM[o + 1], pz = worldXyzM[o + 2];
      bool blocked = isRayBlocked(px, py, pz, worldCamM[o], worldCamM[o + 1], worldCamM[o + 2]);
      if (!blocked && hasEmitter) {
        blocked = isRayBlocked(px, py, pz, worldEmitterM[o], worldEmitterM[o + 1], worldEmitterM[o + 2]);
      }
      if (blocked) isBehind[i] = 1;
    }
  } else {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nWorkers));
    const int chunk = (count + nWorkers - 1) / nWorkers;
    for (int t = 0; t < nWorkers; ++t) {
      const int i0 = t * chunk;
      const int i1 = std::min(count, i0 + chunk);
      if (i0 >= i1) break;
      workers.emplace_back([&, i0, i1]() {
#if defined(__ANDROID__) && !defined(GLOBAL_RACO_BA_HOST_TEST) && !defined(LASER_CLEAN_HOST_TEST)
        supervins::pinCurrentThreadToCluster(supervins::CpuCluster::FAST_ALL, "laser-clean", 0);
#endif
        for (int i = i0; i < i1; ++i) {
          if (ptSlots[i] < 0) continue;
          const size_t o = static_cast<size_t>(i) * 3;
          const float px = worldXyzM[o], py = worldXyzM[o + 1], pz = worldXyzM[o + 2];
          bool blocked = isRayBlocked(px, py, pz, worldCamM[o], worldCamM[o + 1], worldCamM[o + 2]);
          if (!blocked && hasEmitter) {
            blocked = isRayBlocked(px, py, pz, worldEmitterM[o], worldEmitterM[o + 1], worldEmitterM[o + 2]);
          }
          if (blocked) isBehind[i] = 1;
        }
      });
    }
    for (auto& w : workers) w.join();
  }

  // Deterministic chronological Pass-2 sweep accumulation.
  int solidSurvivingCount = 0;
  for (int i = 0; i < count; ++i) {
    const int32_t sl = ptSlots[i];
    if (sl < 0) continue;
    CleanVoxelSlot& s = grid.data()[sl];
    if (isBehind[i]) {
      s.killedB++;
    } else {
      s.ptCntB++;
      const int b = (frameIds[i] / bucketDiv) + 1;
      if (s.lastBucket != b) {
        s.lastBucket = b;
        if (s.sweepCntB < 32767u) s.sweepCntB++;
      }
      if ((s.flags & kCleanFlagSolid) != 0) solidSurvivingCount++;
    }
  }

  // Pass 3: Free-space carving from up to 100k confirmed unblocked solid-surface rays.
  const float carveStepM = voxM;
  const float carveStartM = std::max(isFineVox ? 0.0030f : 0.0075f, voxM * 3.0f);
  constexpr float kCarveMaxM = 0.160f;
  if (solidSurvivingCount >= 50) {
    const int rayStride = std::max(1, solidSurvivingCount / 100000);
    int seenSolid = 0;
    for (int i = 0; i < count; ++i) {
      const int32_t sl = ptSlots[i];
      if (sl < 0 || isBehind[i] || (grid.data()[sl].flags & kCleanFlagSolid) == 0) continue;
      if ((seenSolid++ % rayStride) != 0) continue;
      const size_t o = static_cast<size_t>(i) * 3;
      const float px = worldXyzM[o], py = worldXyzM[o + 1], pz = worldXyzM[o + 2];
      const float vx = worldCamM[o] - px, vy = worldCamM[o + 1] - py, vz = worldCamM[o + 2] - pz;
      const float dist = std::sqrt(vx * vx + vy * vy + vz * vz);
      const float limit = std::min(kCarveMaxM, dist - kEndMarginM);
      if (!std::isfinite(dist) || limit <= carveStartM) continue;
      const float invD = 1.0f / dist;
      const float dx = vx * invD, dy = vy * invD, dz = vz * invD;
      uint64_t prevKey = kEmptyVoxelKey;
      for (float d = carveStartM; d < limit; d += carveStepM) {
        const int qx = static_cast<int>(std::floor((px + dx * d - minX) * invVox));
        const int qy = static_cast<int>(std::floor((py + dy * d - minY) * invVox));
        const int qz = static_cast<int>(std::floor((pz + dz * d - minZ) * invVox));
        if (qx >= 0 && qx < gx && qy >= 0 && qy < gy && qz >= 0 && qz < gz) {
          const uint64_t cKey = packVoxelKey21(qx, qy, qz);
          if (cKey != prevKey) {
            prevKey = cKey;
            const int32_t cSl = grid.findSlot(cKey);
            if (cSl >= 0) {
              CleanVoxelSlot& cs = grid.data()[cSl];
              if (cs.carveCnt < 32767u) cs.carveCnt++;
            }
          }
        }
      }
    }
  }

  // Pass 4: Classify & safety-fuse check before compacting in place.
  std::vector<uint8_t> keep(static_cast<size_t>(count), 0);
  int keptCount = 0;
  int nBehind = 0, nGhost = 0, nCarved = 0, nSpeck = 0;
  for (int i = 0; i < count; ++i) {
    const int32_t sl = ptSlots[i];
    if (sl < 0) continue;
    const CleanVoxelSlot& s = grid.data()[sl];
    const int totC = std::max(1, s.ptCnt);
    const float ghostRatio = static_cast<float>(s.killedB) / static_cast<float>(totC);
    const int swB = static_cast<int>(s.sweepCntB);
    const int cntB = s.ptCntB;
    const int crv = static_cast<int>(s.carveCnt);

    if (isBehind[i] && (ghostRatio >= 0.25f || swB <= 2)) {
      nBehind++;
    } else if (ghostRatio >= 0.60f && swB <= 3) {
      nGhost++;
    } else if (crv >= 5 && crv >= swB * 2 && cntB < 20) {
      nCarved++;
    } else if (isFineVox ? (cntB <= 2 && swB <= 1) : (cntB < 5 && swB <= 1)) {
      bool touchesSolid = false;
      if (isFineVox) {
        const int32_t sx = static_cast<int32_t>((s.key >> 42) & 0x1FFFFFULL);
        const int32_t sy = static_cast<int32_t>((s.key >> 21) & 0x1FFFFFULL);
        const int32_t sz = static_cast<int32_t>(s.key & 0x1FFFFFULL);
        touchesSolid =
            (sx > 0 && isSolidAt(sx - 1, sy, sz)) || (sx + 1 < gx && isSolidAt(sx + 1, sy, sz)) ||
            (sy > 0 && isSolidAt(sx, sy - 1, sz)) || (sy + 1 < gy && isSolidAt(sx, sy + 1, sz)) ||
            (sz > 0 && isSolidAt(sx, sy, sz - 1)) || (sz + 1 < gz && isSolidAt(sx, sy, sz + 1));
      }
      if (touchesSolid) {
        keep[i] = 1;
        keptCount++;
      } else {
        nSpeck++;
      }
    } else {
      keep[i] = 1;
      keptCount++;
    }
  }

  st.behindOpaqueCount = nBehind;
  st.ghostVoxelCount = nGhost;
  st.carvedAirCount = nCarved;
  st.isolatedSpeckCount = nSpeck;
  st.elapsedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  // Safety fuse protects the scanned surface from excessive deletion; when ROI focus is active,
  // outside-ROI background clutter was intentionally excluded so evaluate the 50% guard on in-ROI points.
  const int fuseRefCount = roiActive ? inGridCount : count;
  if (keptCount < fuseRefCount / 2 || keptCount < kMinCleanPoints) {
    st.applied = false;
    st.keptCount = count;
    st.droppedCount = 0;
    st.bypassReason = "safety_fuse_" + std::to_string(keptCount) + "/" + std::to_string(fuseRefCount);
    return st;
  }

  int w = 0;
  for (int i = 0; i < count; ++i) {
    if (!keep[i]) continue;
    if (w != i) {
      const size_t src = static_cast<size_t>(i) * 3;
      const size_t dst = static_cast<size_t>(w) * 3;
      worldXyzM[dst] = worldXyzM[src];
      worldXyzM[dst + 1] = worldXyzM[src + 1];
      worldXyzM[dst + 2] = worldXyzM[src + 2];
      worldCamM[dst] = worldCamM[src];
      worldCamM[dst + 1] = worldCamM[src + 1];
      worldCamM[dst + 2] = worldCamM[src + 2];
    }
    w++;
  }
  st.applied = true;
  st.keptCount = keptCount;
  st.droppedCount = count - keptCount;
  return st;
}

}  // namespace laser_clean
}  // namespace supervins
