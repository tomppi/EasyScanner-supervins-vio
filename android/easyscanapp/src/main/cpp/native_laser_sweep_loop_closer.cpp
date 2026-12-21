#ifndef LASER_SWEEP_LOOP_CLOSER_HOST_TEST
#include <jni.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

namespace laser_sweep_loop_closer {

// ---------------------------------------------------------------------------
// Constants & Configurations (exact 1:1 port of LaserSweepLoopCloser.kt,
// LaserIcp.kt, and PatchPoseGraph.kt)
// ---------------------------------------------------------------------------

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr uint64_t kEmptyKey = ~uint64_t(0);  // Bit 63 == 1; packIntKey uses bits 0..62.

constexpr int MIN_TOTAL_FRAMES = 24;
constexpr int MIN_CHUNKS = 5;
constexpr int MAX_CHUNKS = 36;
constexpr int MIN_CHUNK_GAP = 3;
constexpr double CHUNK_ROT_DEG = 20.0;
constexpr double CHUNK_TRANS_M = 0.060;
constexpr double CHUNK_MAX_ROT_DEG = 32.0;
constexpr double CHUNK_MAX_TRANS_M = 0.140;
constexpr int CHUNK_MIN_RAW_PTS = 300;
constexpr double VOXEL_SIZE_M = 0.003;
constexpr int MAX_TARGET_POINTS = 1400;
constexpr int MAX_SOURCE_POINTS = 550;
constexpr int MIN_CHUNK_VOXELS = 50;
constexpr int NORMAL_MIN_NEIGHBORS = 6;
constexpr double MIN_VIEW_DOT = 0.65;
constexpr double AABB_PAD_M = 0.085;
constexpr int MAX_ICP_CANDIDATES = 36;
constexpr double MIN_NORMAL_COMPAT_DOT = 0.35;
constexpr double MIN_NORMAL_COMPAT_FRAC = 0.68;
constexpr double MIN_NORMAL_DIVERSITY_RATIO = 0.018;
constexpr double SURFACE_CELL_SIZE_M = 0.030;
constexpr double EVAL_RADIUS_M = 0.085;
constexpr double MAX_ODOM_STEP_SHIFT_M = 0.035;
constexpr double MAX_ODOM_STEP_SHIFT_DEG = 4.5;

struct IcpConfig {
  double maxCorrDistM = 0.025;
  double huberDeltaM = 0.005;
  int maxIterations = 15;
  int minInliers = 25;
  double minOverlapFraction = 0.20;
  double maxMedianResidualMm = 6.0;
  double maxCorrectionTranslationM = 0.08;
  double maxCorrectionRotationDeg = 12.0;
  double pointToPointWeight = 0.08;
  double priorWeightTrans = 0.0;
  double priorWeightRot = 0.0;
};

constexpr IcpConfig makeLoopIcpConfig() {
  IcpConfig c;
  c.maxCorrDistM = 0.020;
  c.huberDeltaM = 0.003;
  c.maxIterations = 16;
  c.minInliers = 50;
  c.minOverlapFraction = 0.22;
  c.maxMedianResidualMm = 5.0;
  c.maxCorrectionTranslationM = 0.095;
  c.maxCorrectionRotationDeg = 9.5;
  c.pointToPointWeight = 0.008;
  c.priorWeightTrans = 1.0;
  c.priorWeightRot = 0.05;
  return c;
}

constexpr IcpConfig makeLocalStripIcpConfig() {
  IcpConfig c;
  c.maxCorrDistM = 0.016;
  c.huberDeltaM = 0.0025;
  c.maxIterations = 12;
  c.minInliers = 28;
  c.minOverlapFraction = 0.25;
  c.maxMedianResidualMm = 4.5;
  c.maxCorrectionTranslationM = 0.028;
  c.maxCorrectionRotationDeg = 2.0;
  c.pointToPointWeight = 0.0;
  c.priorWeightTrans = 8.0;
  c.priorWeightRot = 200.0;
  return c;
}

constexpr IcpConfig makeJumpStripIcpConfig() {
  IcpConfig c = makeLocalStripIcpConfig();
  c.maxCorrectionTranslationM = 0.040;
  c.maxCorrectionRotationDeg = 2.5;
  c.priorWeightTrans = 2.0;
  c.priorWeightRot = 200.0;
  return c;
}

constexpr IcpConfig LOOP_ICP_CONFIG = makeLoopIcpConfig();
constexpr IcpConfig LOCAL_STRIP_ICP_CONFIG = makeLocalStripIcpConfig();
constexpr IcpConfig JUMP_STRIP_ICP_CONFIG = makeJumpStripIcpConfig();

// ---------------------------------------------------------------------------
// RigidPose (world -> camera: x_cam = R * x_world + t) & SE(3) / SO(3) Algebra
// ---------------------------------------------------------------------------

struct RigidPose {
  double r[9];
  double t[3];
};

inline RigidPose identityPose() {
  return RigidPose{
      {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
      {0.0, 0.0, 0.0},
  };
}

inline bool isPoseFinite(const RigidPose &p) {
  for (int i = 0; i < 9; ++i) {
    if (!std::isfinite(p.r[i])) return false;
  }
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(p.t[i])) return false;
  }
  return true;
}

inline void cameraToWorld(
    const RigidPose &p,
    double xc, double yc, double zc,
    double &wx, double &wy, double &wz) {
  const double dx = xc - p.t[0];
  const double dy = yc - p.t[1];
  const double dz = zc - p.t[2];
  wx = p.r[0] * dx + p.r[3] * dy + p.r[6] * dz;
  wy = p.r[1] * dx + p.r[4] * dy + p.r[7] * dz;
  wz = p.r[2] * dx + p.r[5] * dy + p.r[8] * dz;
}

inline void cameraCentre(const RigidPose &p, double &cx, double &cy, double &cz) {
  cameraToWorld(p, 0.0, 0.0, 0.0, cx, cy, cz);
}

inline void viewDirOf(const RigidPose &p, double out[3]) {
  const double len = std::max(1e-9, std::sqrt(p.r[6] * p.r[6] + p.r[7] * p.r[7] + p.r[8] * p.r[8]));
  out[0] = p.r[6] / len;
  out[1] = p.r[7] / len;
  out[2] = p.r[8] / len;
}

inline void mul3(const double a[9], const double b[9], double o[9]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    }
  }
}

inline void transpose3(const double a[9], double o[9]) {
  o[0] = a[0]; o[1] = a[3]; o[2] = a[6];
  o[3] = a[1]; o[4] = a[4]; o[5] = a[7];
  o[6] = a[2]; o[7] = a[5]; o[8] = a[8];
}

inline RigidPose compose(const RigidPose &b, const RigidPose &a) {
  RigidPose out;
  mul3(b.r, a.r, out.r);
  out.t[0] = b.r[0] * a.t[0] + b.r[1] * a.t[1] + b.r[2] * a.t[2] + b.t[0];
  out.t[1] = b.r[3] * a.t[0] + b.r[4] * a.t[1] + b.r[5] * a.t[2] + b.t[1];
  out.t[2] = b.r[6] * a.t[0] + b.r[7] * a.t[1] + b.r[8] * a.t[2] + b.t[2];
  return out;
}

inline RigidPose invert(const RigidPose &p) {
  RigidPose out;
  transpose3(p.r, out.r);
  out.t[0] = -(out.r[0] * p.t[0] + out.r[1] * p.t[1] + out.r[2] * p.t[2]);
  out.t[1] = -(out.r[3] * p.t[0] + out.r[4] * p.t[1] + out.r[5] * p.t[2]);
  out.t[2] = -(out.r[6] * p.t[0] + out.r[7] * p.t[1] + out.r[8] * p.t[2]);
  return out;
}

inline RigidPose applyWorldCorrection(const RigidPose &pose, const double dR[9], const double dt[3]) {
  RigidPose out;
  double dRT[9];
  transpose3(dR, dRT);
  mul3(pose.r, dRT, out.r);
  out.t[0] = pose.t[0] - (out.r[0] * dt[0] + out.r[1] * dt[1] + out.r[2] * dt[2]);
  out.t[1] = pose.t[1] - (out.r[3] * dt[0] + out.r[4] * dt[1] + out.r[5] * dt[2]);
  out.t[2] = pose.t[2] - (out.r[6] * dt[0] + out.r[7] * dt[1] + out.r[8] * dt[2]);
  return out;
}

inline double rotationDeltaDeg(const RigidPose &a, const RigidPose &b) {
  double tr = 0.0;
  for (int i = 0; i < 9; ++i) tr += a.r[i] * b.r[i];
  const double c = std::clamp((tr - 1.0) * 0.5, -1.0, 1.0);
  return std::acos(c) * kRadToDeg;
}

inline double translationDeltaM(const RigidPose &a, const RigidPose &b) {
  double ca0, ca1, ca2, cb0, cb1, cb2;
  cameraCentre(a, ca0, ca1, ca2);
  cameraCentre(b, cb0, cb1, cb2);
  const double dx = ca0 - cb0;
  const double dy = ca1 - cb1;
  const double dz = ca2 - cb2;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

inline void expSO3(double x, double y, double z, double out[9]) {
  const double th = std::sqrt(x * x + y * y + z * z);
  if (th < 1e-12) {
    out[0] = 1.0; out[1] = 0.0; out[2] = 0.0;
    out[3] = 0.0; out[4] = 1.0; out[5] = 0.0;
    out[6] = 0.0; out[7] = 0.0; out[8] = 1.0;
    return;
  }
  const double nx = x / th;
  const double ny = y / th;
  const double nz = z / th;
  const double c = std::cos(th);
  const double s = std::sin(th);
  const double t = 1.0 - c;
  out[0] = c + nx * nx * t;      out[1] = nx * ny * t - nz * s; out[2] = nx * nz * t + ny * s;
  out[3] = ny * nx * t + nz * s; out[4] = c + ny * ny * t;      out[5] = ny * nz * t - nx * s;
  out[6] = nz * nx * t - ny * s; out[7] = nz * ny * t + nx * s; out[8] = c + nz * nz * t;
}

inline void rodriguesIcp(double wx, double wy, double wz, double out[9]) {
  const double theta = std::sqrt(wx * wx + wy * wy + wz * wz);
  if (theta < 1e-10) {
    out[0] = 1.0; out[1] = -wz; out[2] = wy;
    out[3] = wz;  out[4] = 1.0; out[5] = -wx;
    out[6] = -wy; out[7] = wx;  out[8] = 1.0;
    return;
  }
  const double kx = wx / theta;
  const double ky = wy / theta;
  const double kz = wz / theta;
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  const double v = 1.0 - c;
  out[0] = c + kx * kx * v;      out[1] = kx * ky * v - kz * s; out[2] = kx * kz * v + ky * s;
  out[3] = ky * kx * v + kz * s; out[4] = c + ky * ky * v;      out[5] = ky * kz * v - kx * s;
  out[6] = kz * kx * v - ky * s; out[7] = kz * ky * v + kx * s; out[8] = c + kz * kz * v;
}

// Numerically stable SO(3) logarithm using skew-vector atan2(s, c) + (R + I)/2 axis extraction near pi.
inline void logSO3(const double m[9], double out[3]) {
  const double vx = 0.5 * (m[7] - m[5]);
  const double vy = 0.5 * (m[2] - m[6]);
  const double vz = 0.5 * (m[3] - m[1]);
  const double s = std::sqrt(vx * vx + vy * vy + vz * vz);
  const double c = 0.5 * (m[0] + m[4] + m[8] - 1.0);
  if (s < 1e-7) {
    if (c >= 0.0) {
      const double scale = 1.0 + (s * s) / 6.0;
      out[0] = vx * scale;
      out[1] = vy * scale;
      out[2] = vz * scale;
      return;
    }
    const double th = std::atan2(s, c);
    const double d0 = std::max(0.0, 0.5 * (m[0] + 1.0));
    const double d1 = std::max(0.0, 0.5 * (m[4] + 1.0));
    const double d2 = std::max(0.0, 0.5 * (m[8] + 1.0));
    double ux, uy, uz;
    if (d0 >= d1 && d0 >= d2) {
      ux = std::sqrt(d0);
      if (ux > 1e-12) {
        uy = (m[1] + m[3]) / (4.0 * ux);
        uz = (m[2] + m[6]) / (4.0 * ux);
      } else {
        ux = 1.0; uy = 0.0; uz = 0.0;
      }
    } else if (d1 >= d2) {
      uy = std::sqrt(d1);
      if (uy > 1e-12) {
        ux = (m[1] + m[3]) / (4.0 * uy);
        uz = (m[5] + m[7]) / (4.0 * uy);
      } else {
        ux = 0.0; uy = 1.0; uz = 0.0;
      }
    } else {
      uz = std::sqrt(d2);
      if (uz > 1e-12) {
        ux = (m[2] + m[6]) / (4.0 * uz);
        uy = (m[5] + m[7]) / (4.0 * uz);
      } else {
        ux = 0.0; uy = 0.0; uz = 1.0;
      }
    }
    const double ul = std::sqrt(ux * ux + uy * uy + uz * uz);
    if (ul > 1e-12) {
      ux /= ul; uy /= ul; uz /= ul;
    } else {
      ux = 1.0; uy = 0.0; uz = 0.0;
    }
    if (ux * vx + uy * vy + uz * vz < 0.0) {
      ux = -ux; uy = -uy; uz = -uz;
    }
    out[0] = ux * th;
    out[1] = uy * th;
    out[2] = uz * th;
    return;
  }
  const double th = std::atan2(s, c);
  const double scale = th / s;
  out[0] = vx * scale;
  out[1] = vy * scale;
  out[2] = vz * scale;
}

inline RigidPose interpSe3(const RigidPose &a, const RigidPose &b, double alpha) {
  double aRT[9], relR[9], w[3], stepR[9];
  transpose3(a.r, aRT);
  mul3(aRT, b.r, relR);
  logSO3(relR, w);
  expSO3(w[0] * alpha, w[1] * alpha, w[2] * alpha, stepR);
  RigidPose out;
  mul3(a.r, stepR, out.r);
  out.t[0] = a.t[0] + (b.t[0] - a.t[0]) * alpha;
  out.t[1] = a.t[1] + (b.t[1] - a.t[1]) * alpha;
  out.t[2] = a.t[2] + (b.t[2] - a.t[2]) * alpha;
  return out;
}

// Exact cyclic Jacobi eigendecomposition for a 3x3 symmetric matrix; eigenvectors stored as columns.
inline void jacobiEigen3x3(
    double a00, double a01, double a02,
    double a11, double a12, double a22,
    double outVals[3], double outVecs[9]) {
  double m[9] = {
      a00, a01, a02,
      a01, a11, a12,
      a02, a12, a22,
  };
  outVecs[0] = 1.0; outVecs[1] = 0.0; outVecs[2] = 0.0;
  outVecs[3] = 0.0; outVecs[4] = 1.0; outVecs[5] = 0.0;
  outVecs[6] = 0.0; outVecs[7] = 0.0; outVecs[8] = 1.0;

  constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
  for (int sweep = 0; sweep < 8; ++sweep) {
    double off = 0.0;
    for (int pr = 0; pr < 3; ++pr) {
      const int p = pairs[pr][0];
      const int q = pairs[pr][1];
      const double mpq = m[p * 3 + q];
      off += std::fabs(mpq);
      if (std::fabs(mpq) < 1e-15) continue;
      const double tau = (m[q * 3 + q] - m[p * 3 + p]) / (2.0 * mpq);
      const double t = (tau >= 0.0)
          ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
          : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
      const double c = 1.0 / std::sqrt(1.0 + t * t);
      const double s = t * c;
      const double mpp = m[p * 3 + p];
      const double mqq = m[q * 3 + q];
      m[p * 3 + p] = mpp - t * mpq;
      m[q * 3 + q] = mqq + t * mpq;
      m[p * 3 + q] = 0.0;
      m[q * 3 + p] = 0.0;
      const int r = 3 - p - q;
      const double mrp = m[r * 3 + p];
      const double mrq = m[r * 3 + q];
      m[r * 3 + p] = c * mrp - s * mrq;
      m[p * 3 + r] = m[r * 3 + p];
      m[r * 3 + q] = s * mrp + c * mrq;
      m[q * 3 + r] = m[r * 3 + q];
      for (int row = 0; row < 3; ++row) {
        const double vp = outVecs[row * 3 + p];
        const double vq = outVecs[row * 3 + q];
        outVecs[row * 3 + p] = c * vp - s * vq;
        outVecs[row * 3 + q] = s * vp + c * vq;
      }
    }
    if (off < 1e-13) break;
  }
  outVals[0] = m[0];
  outVals[1] = m[4];
  outVals[2] = m[8];
}

// Note: Kotlin's `s[((s.size - 1) * 0.5).roundToInt()]` equals `s[s.size / 2]` for every size >= 1.
// `std::nth_element` finds that exact element in O(N) time without a full O(N log N) sort.
inline double medianInPlace(std::vector<double> &values) {
  if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
  const size_t mid = values.size() / 2u;
  std::nth_element(values.begin(), values.begin() + static_cast<ptrdiff_t>(mid), values.end());
  return values[mid];
}

// ---------------------------------------------------------------------------
// Open-Addressed Power-of-2 Flat Spatial Hash Tables (SplitMix64, Zero Alloc
// per Lookup, Cache-Line Friendly)
// ---------------------------------------------------------------------------

inline int32_t floorToInt(double v) {
  return static_cast<int32_t>(std::floor(v));
}

inline uint64_t packIntKey(int32_t ix, int32_t iy, int32_t iz) {
  return (static_cast<uint64_t>(static_cast<int64_t>(ix)) & 0x1fffffULL) |
         ((static_cast<uint64_t>(static_cast<int64_t>(iy)) & 0x1fffffULL) << 21) |
         ((static_cast<uint64_t>(static_cast<int64_t>(iz)) & 0x1fffffULL) << 42);
}

inline uint64_t packVoxel(double x, double y, double z, double cellSize) {
  return packIntKey(floorToInt(x / cellSize), floorToInt(y / cellSize), floorToInt(z / cellSize));
}

inline uint64_t hashVoxelKey(uint64_t k) {
  k ^= k >> 30;
  k *= 0xbf58476d1ce4e5b9ULL;
  k ^= k >> 27;
  k *= 0x94d049bb133111ebULL;
  k ^= k >> 31;
  return k;
}

inline size_t nextPow2(size_t n) {
  size_t p = 16u;
  while (p < n) p <<= 1;
  return p;
}

// Open-addressed flat voxel centroid accumulator (maintains deterministic insertion order).
class FlatVoxelAccumulator {
 public:
  struct Entry {
    uint64_t key;
    double sx, sy, sz;
    int32_t count;
  };

  void reset(size_t expectedUnique) {
    const size_t wantCap = nextPow2(std::max<size_t>(16u, expectedUnique * 2u));
    if (slots_.size() < wantCap) {
      slots_.assign(wantCap, Slot{kEmptyKey, -1});
    } else {
      std::fill(slots_.begin(), slots_.end(), Slot{kEmptyKey, -1});
    }
    entries_.clear();
    if (entries_.capacity() < expectedUnique) {
      entries_.reserve(expectedUnique);
    }
  }

  void add(uint64_t key, double x, double y, double z) {
    if (slots_.empty()) reset(64u);
    if ((entries_.size() + 1u) * 2u > slots_.size()) {
      rehash(slots_.size() * 2u);
    }
    const size_t mask = slots_.size() - 1u;
    size_t pos = static_cast<size_t>(hashVoxelKey(key)) & mask;
    while (true) {
      Slot &sl = slots_[pos];
      if (sl.key == kEmptyKey) {
        const int32_t idx = static_cast<int32_t>(entries_.size());
        sl.key = key;
        sl.idx = idx;
        entries_.push_back(Entry{key, x, y, z, 1});
        return;
      }
      if (sl.key == key) {
        Entry &e = entries_[static_cast<size_t>(sl.idx)];
        e.sx += x;
        e.sy += y;
        e.sz += z;
        e.count += 1;
        return;
      }
      pos = (pos + 1u) & mask;
    }
  }

  size_t size() const { return entries_.size(); }

  void extractCentroids(std::vector<float> &outPts) const {
    outPts.resize(entries_.size() * 3u);
    for (size_t i = 0; i < entries_.size(); ++i) {
      const Entry &e = entries_[i];
      const double inv = 1.0 / static_cast<double>(e.count);
      outPts[i * 3u] = static_cast<float>(e.sx * inv);
      outPts[i * 3u + 1u] = static_cast<float>(e.sy * inv);
      outPts[i * 3u + 2u] = static_cast<float>(e.sz * inv);
    }
  }

 private:
  struct Slot {
    uint64_t key;
    int32_t idx;
  };

  void rehash(size_t newCap) {
    slots_.assign(newCap, Slot{kEmptyKey, -1});
    const size_t mask = newCap - 1u;
    for (size_t i = 0; i < entries_.size(); ++i) {
      const uint64_t key = entries_[i].key;
      size_t pos = static_cast<size_t>(hashVoxelKey(key)) & mask;
      while (slots_[pos].key != kEmptyKey) {
        pos = (pos + 1u) & mask;
      }
      slots_[pos] = Slot{key, static_cast<int32_t>(i)};
    }
  }

  std::vector<Slot> slots_;
  std::vector<Entry> entries_;
};

// Open-addressed flat voxel accumulator that also averages per-point observing camera centers.
class FlatSubmapVoxelAccumulator {
 public:
  struct Entry {
    uint64_t key;
    double sx, sy, sz;
    double cx, cy, cz;
    int32_t count;
  };

  void reset(size_t expectedUnique) {
    const size_t wantCap = nextPow2(std::max<size_t>(16u, expectedUnique * 2u));
    if (slots_.size() < wantCap) {
      slots_.assign(wantCap, Slot{kEmptyKey, -1});
    } else {
      std::fill(slots_.begin(), slots_.end(), Slot{kEmptyKey, -1});
    }
    entries_.clear();
    if (entries_.capacity() < expectedUnique) {
      entries_.reserve(expectedUnique);
    }
  }

  void add(uint64_t key, double x, double y, double z, double camX, double camY, double camZ) {
    if (slots_.empty()) reset(256u);
    if ((entries_.size() + 1u) * 2u > slots_.size()) {
      rehash(slots_.size() * 2u);
    }
    const size_t mask = slots_.size() - 1u;
    size_t pos = static_cast<size_t>(hashVoxelKey(key)) & mask;
    while (true) {
      Slot &sl = slots_[pos];
      if (sl.key == kEmptyKey) {
        const int32_t idx = static_cast<int32_t>(entries_.size());
        sl.key = key;
        sl.idx = idx;
        entries_.push_back(Entry{key, x, y, z, camX, camY, camZ, 1});
        return;
      }
      if (sl.key == key) {
        Entry &e = entries_[static_cast<size_t>(sl.idx)];
        e.sx += x;
        e.sy += y;
        e.sz += z;
        e.cx += camX;
        e.cy += camY;
        e.cz += camZ;
        e.count += 1;
        return;
      }
      pos = (pos + 1u) & mask;
    }
  }

  size_t size() const { return entries_.size(); }

  void extractCentroidsAndCams(std::vector<float> &outPts, std::vector<float> &outCams) const {
    const size_t n = entries_.size();
    outPts.resize(n * 3u);
    outCams.resize(n * 3u);
    for (size_t i = 0; i < n; ++i) {
      const Entry &e = entries_[i];
      const double inv = 1.0 / static_cast<double>(e.count);
      outPts[i * 3u] = static_cast<float>(e.sx * inv);
      outPts[i * 3u + 1u] = static_cast<float>(e.sy * inv);
      outPts[i * 3u + 2u] = static_cast<float>(e.sz * inv);
      outCams[i * 3u] = static_cast<float>(e.cx * inv);
      outCams[i * 3u + 1u] = static_cast<float>(e.cy * inv);
      outCams[i * 3u + 2u] = static_cast<float>(e.cz * inv);
    }
  }

 private:
  struct Slot {
    uint64_t key;
    int32_t idx;
  };

  void rehash(size_t newCap) {
    slots_.assign(newCap, Slot{kEmptyKey, -1});
    const size_t mask = newCap - 1u;
    for (size_t i = 0; i < entries_.size(); ++i) {
      const uint64_t key = entries_[i].key;
      size_t pos = static_cast<size_t>(hashVoxelKey(key)) & mask;
      while (slots_[pos].key != kEmptyKey) {
        pos = (pos + 1u) & mask;
      }
      slots_[pos] = Slot{key, static_cast<int32_t>(i)};
    }
  }

  std::vector<Slot> slots_;
  std::vector<Entry> entries_;
};

// Open-addressed flat key -> int32 map with insertion-order preservation (replaces LinkedHashMap / HashMap).
class FlatInsertionIndexMap {
 public:
  void reset(size_t expectedUnique) {
    const size_t wantCap = nextPow2(std::max<size_t>(16u, expectedUnique * 2u));
    if (slots_.size() < wantCap) {
      slots_.assign(wantCap, Slot{kEmptyKey, -1});
    } else {
      std::fill(slots_.begin(), slots_.end(), Slot{kEmptyKey, -1});
    }
    orderedKeys_.clear();
    orderedVals_.clear();
    if (orderedKeys_.capacity() < expectedUnique) {
      orderedKeys_.reserve(expectedUnique);
      orderedVals_.reserve(expectedUnique);
    }
  }

  // Returns pointer to stored value in insertion-ordered array, setting `inserted = true` on new key.
  int32_t &findOrInsert(uint64_t key, int32_t initVal, bool &inserted) {
    if (slots_.empty()) reset(64u);
    if ((orderedKeys_.size() + 1u) * 2u > slots_.size()) {
      rehash(slots_.size() * 2u);
    }
    const size_t mask = slots_.size() - 1u;
    size_t pos = static_cast<size_t>(hashVoxelKey(key)) & mask;
    while (true) {
      Slot &sl = slots_[pos];
      if (sl.key == kEmptyKey) {
        const int32_t ordIdx = static_cast<int32_t>(orderedKeys_.size());
        sl.key = key;
        sl.ordIdx = ordIdx;
        orderedKeys_.push_back(key);
        orderedVals_.push_back(initVal);
        inserted = true;
        return orderedVals_.back();
      }
      if (sl.key == key) {
        inserted = false;
        return orderedVals_[static_cast<size_t>(sl.ordIdx)];
      }
      pos = (pos + 1u) & mask;
    }
  }

  void putOverwrite(uint64_t key, int32_t val) {
    bool inserted = false;
    int32_t &ref = findOrInsert(key, val, inserted);
    if (!inserted) ref = val;
  }

  int32_t find(uint64_t key) const {
    if (slots_.empty()) return -1;
    const size_t mask = slots_.size() - 1u;
    size_t pos = static_cast<size_t>(hashVoxelKey(key)) & mask;
    while (true) {
      const Slot &sl = slots_[pos];
      if (sl.key == kEmptyKey) return -1;
      if (sl.key == key) return orderedVals_[static_cast<size_t>(sl.ordIdx)];
      pos = (pos + 1u) & mask;
    }
  }

  const std::vector<int32_t> &values() const { return orderedVals_; }

 private:
  struct Slot {
    uint64_t key;
    int32_t ordIdx;
  };

  void rehash(size_t newCap) {
    slots_.assign(newCap, Slot{kEmptyKey, -1});
    const size_t mask = newCap - 1u;
    for (size_t i = 0; i < orderedKeys_.size(); ++i) {
      const uint64_t key = orderedKeys_[i];
      size_t pos = static_cast<size_t>(hashVoxelKey(key)) & mask;
      while (slots_[pos].key != kEmptyKey) {
        pos = (pos + 1u) & mask;
      }
      slots_[pos] = Slot{key, static_cast<int32_t>(i)};
    }
  }

  std::vector<Slot> slots_;
  std::vector<uint64_t> orderedKeys_;
  std::vector<int32_t> orderedVals_;
};

// CSR-packed open-addressed flat 3D spatial surface for lock-free, zero-allocation nearest-neighbor
// queries in LaserIcp and surface residual evaluations. All points belonging to a voxel cell are
// stored contiguously in `points_[slot.offset .. slot.offset + slot.count - 1]` in exact insertion order.
class FlatSpatialSurface {
 public:
  struct alignas(16) Point {
    float px, py, pz;
    uint32_t hasNormal;
    float nx, ny, nz;
    float pad;
  };

  FlatSpatialSurface() = default;

  void build(double cellSizeM, const float *positions, size_t floatCount, const float *normals = nullptr, size_t normalFloats = 0) {
    cellSizeM_ = cellSizeM;
    points_.clear();
    slots_.clear();

    const size_t n = floatCount / 3u;
    if (n == 0u) return;

    struct TempPt {
      Point pt;
      int32_t cellId;
    };
    std::vector<TempPt> temp;
    temp.reserve(n);

    const size_t tempCap = nextPow2(std::max<size_t>(16u, n * 2u));
    const size_t tempMask = tempCap - 1u;
    struct CellIdSlot {
      uint64_t key;
      int32_t cellId;
    };
    std::vector<CellIdSlot> idTable(tempCap, CellIdSlot{kEmptyKey, -1});
    std::vector<uint64_t> cellKeys;
    std::vector<int32_t> cellCounts;
    cellKeys.reserve(n);
    cellCounts.reserve(n);

    for (size_t i = 0; i < n; ++i) {
      const size_t o = i * 3u;
      const float x = positions[o];
      const float y = positions[o + 1u];
      const float z = positions[o + 2u];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;

      Point p{};
      p.px = x;
      p.py = y;
      p.pz = z;
      p.hasNormal = 0u;
      p.nx = 0.0f;
      p.ny = 0.0f;
      p.nz = 0.0f;
      p.pad = 0.0f;
      if (normals != nullptr && o + 2u < normalFloats) {
        const float a = normals[o];
        const float b = normals[o + 1u];
        const float c = normals[o + 2u];
        const float len = std::sqrt(a * a + b * b + c * c);
        if (len > 0.5f && std::isfinite(len)) {
          p.nx = a / len;
          p.ny = b / len;
          p.nz = c / len;
          p.hasNormal = 1u;
        }
      }

      const uint64_t key = packVoxel(static_cast<double>(x), static_cast<double>(y), static_cast<double>(z), cellSizeM_);
      size_t pos = static_cast<size_t>(hashVoxelKey(key)) & tempMask;
      int32_t cid = -1;
      while (true) {
        CellIdSlot &sl = idTable[pos];
        if (sl.key == kEmptyKey) {
          cid = static_cast<int32_t>(cellKeys.size());
          sl.key = key;
          sl.cellId = cid;
          cellKeys.push_back(key);
          cellCounts.push_back(1);
          break;
        }
        if (sl.key == key) {
          cid = sl.cellId;
          cellCounts[static_cast<size_t>(cid)] += 1;
          break;
        }
        pos = (pos + 1u) & tempMask;
      }
      temp.push_back(TempPt{p, cid});
    }

    const size_t validN = temp.size();
    if (validN == 0u) return;

    const size_t numCells = cellKeys.size();
    const size_t slotCap = nextPow2(std::max<size_t>(16u, numCells * 2u));
    const size_t slotMask = slotCap - 1u;
    slots_.assign(slotCap, CellSlot{kEmptyKey, 0, 0});

    std::vector<int32_t> cursors(numCells, 0);
    int32_t offset = 0;
    for (size_t c = 0; c < numCells; ++c) {
      const int32_t cnt = cellCounts[c];
      cursors[c] = offset;
      const uint64_t key = cellKeys[c];
      size_t pos = static_cast<size_t>(hashVoxelKey(key)) & slotMask;
      while (slots_[pos].key != kEmptyKey) {
        pos = (pos + 1u) & slotMask;
      }
      slots_[pos] = CellSlot{key, offset, cnt};
      offset += cnt;
    }

    points_.resize(validN);
    for (size_t i = 0; i < validN; ++i) {
      const int32_t dst = cursors[static_cast<size_t>(temp[i].cellId)]++;
      points_[static_cast<size_t>(dst)] = temp[i].pt;
    }
  }

  int size() const { return static_cast<int>(points_.size()); }

  int findNearest(double qx, double qy, double qz, double maxDistM) const {
    return findNearestCompatible(qx, qy, qz, 0.0, 0.0, 0.0, false, maxDistM, -2.0);
  }

  int findNearestCompatible(
      double qx, double qy, double qz,
      double snx, double sny, double snz,
      bool hasSrcNormal,
      double maxDistM,
      double minNormalDot = 0.25) const {
    if (slots_.empty() || points_.empty()) return -1;
    const int32_t ix = floorToInt(qx / cellSizeM_);
    const int32_t iy = floorToInt(qy / cellSizeM_);
    const int32_t iz = floorToInt(qz / cellSizeM_);
    int rad = static_cast<int>(std::ceil(maxDistM / cellSizeM_));
    if (rad < 1) rad = 1;
    if (rad > 5) rad = 5;

    int bestIdx = -1;
    double bestD2 = maxDistM * maxDistM;
    const size_t mask = slots_.size() - 1u;

    for (int dz = -rad; dz <= rad; ++dz) {
      for (int dy = -rad; dy <= rad; ++dy) {
        for (int dx = -rad; dx <= rad; ++dx) {
          const uint64_t key = packIntKey(ix + dx, iy + dy, iz + dz);
          size_t pos = static_cast<size_t>(hashVoxelKey(key)) & mask;
          while (true) {
            const CellSlot &sl = slots_[pos];
            if (sl.key == kEmptyKey) break;
            if (sl.key == key) {
              const int32_t end = sl.offset + sl.count;
              for (int32_t idx = sl.offset; idx < end; ++idx) {
                const Point &pt = points_[static_cast<size_t>(idx)];
                const double ex = qx - static_cast<double>(pt.px);
                const double ey = qy - static_cast<double>(pt.py);
                const double ez = qz - static_cast<double>(pt.pz);
                const double d2 = ex * ex + ey * ey + ez * ez;
                if (d2 >= bestD2) continue;
                if (hasSrcNormal && pt.hasNormal != 0u) {
                  const double dot = snx * static_cast<double>(pt.nx) +
                                     sny * static_cast<double>(pt.ny) +
                                     snz * static_cast<double>(pt.nz);
                  if (dot < minNormalDot) continue;
                }
                bestD2 = d2;
                bestIdx = idx;
              }
              break;
            }
            pos = (pos + 1u) & mask;
          }
        }
      }
    }
    return bestIdx;
  }

  double pointX(int i) const { return static_cast<double>(points_[static_cast<size_t>(i)].px); }
  double pointY(int i) const { return static_cast<double>(points_[static_cast<size_t>(i)].py); }
  double pointZ(int i) const { return static_cast<double>(points_[static_cast<size_t>(i)].pz); }
  bool hasNormal(int i) const { return points_[static_cast<size_t>(i)].hasNormal != 0u; }
  double normalX(int i) const { return static_cast<double>(points_[static_cast<size_t>(i)].nx); }
  double normalY(int i) const { return static_cast<double>(points_[static_cast<size_t>(i)].ny); }
  double normalZ(int i) const { return static_cast<double>(points_[static_cast<size_t>(i)].nz); }

 private:
  struct CellSlot {
    uint64_t key;
    int32_t offset;
    int32_t count;
  };

  double cellSizeM_ = 0.030;
  std::vector<CellSlot> slots_;
  std::vector<Point> points_;
};

// ---------------------------------------------------------------------------
// Bounded Scoped Worker Thread Pool (std::min(4u, hardware_concurrency()),
// ALL_CORES unpinned on spawned workers for post-scan offline speed)
// ---------------------------------------------------------------------------

class ScopedThreadPool {
 public:
  explicit ScopedThreadPool(unsigned int maxWorkers) {
    const unsigned int hw = std::thread::hardware_concurrency();
    const unsigned int effHw = (hw == 0u) ? 2u : hw;
    numWorkers_ = std::max(1u, std::min(maxWorkers, effHw));
    if (numWorkers_ <= 1u) return;

    workers_.reserve(numWorkers_ - 1u);
    for (unsigned int t = 1u; t < numWorkers_; ++t) {
      workers_.emplace_back([this]() {
        unpinCurrentWorkerThread();
        uint64_t seenGen = 0u;
        while (true) {
          std::function<void(int)> job;
          int jobCount = 0;
          {
            std::unique_lock<std::mutex> lk(mu_);
            cvWork_.wait(lk, [&]() { return stop_ || gen_ != seenGen; });
            if (stop_) return;
            seenGen = gen_;
            job = curFn_;
            jobCount = curCount_;
          }
          while (true) {
            const int idx = nextIdx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= jobCount) break;
            job(idx);
          }
          {
            std::lock_guard<std::mutex> lk(mu_);
            if (--pendingWorkers_ == 0) {
              cvDone_.notify_one();
            }
          }
        }
      });
    }
  }

  ~ScopedThreadPool() {
    if (workers_.empty()) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cvWork_.notify_all();
    for (auto &w : workers_) {
      if (w.joinable()) w.join();
    }
  }

  template <typename Fn>
  void forEach(int count, Fn &&fn) {
    if (count <= 0) return;
    if (numWorkers_ <= 1u || count == 1) {
      for (int i = 0; i < count; ++i) fn(i);
      return;
    }
    nextIdx_.store(0, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(mu_);
      pendingWorkers_ = static_cast<int>(numWorkers_);
      curCount_ = count;
      curFn_ = std::cref(fn);
      gen_ += 1u;
    }
    cvWork_.notify_all();

    while (true) {
      const int idx = nextIdx_.fetch_add(1, std::memory_order_relaxed);
      if (idx >= count) break;
      fn(idx);
    }
    {
      std::unique_lock<std::mutex> lk(mu_);
      --pendingWorkers_;
      cvDone_.wait(lk, [&]() { return pendingWorkers_ == 0; });
    }
  }

 private:
  static void unpinCurrentWorkerThread() {
#if defined(__linux__)
    const int nCpus = std::min<int>(static_cast<int>(sysconf(_SC_NPROCESSORS_CONF)), static_cast<int>(CPU_SETSIZE));
    if (nCpus > 1) {
      cpu_set_t mask;
      CPU_ZERO(&mask);
      for (int c = 0; c < nCpus; ++c) CPU_SET(c, &mask);
      (void)sched_setaffinity(0, sizeof(mask), &mask);
    }
#endif
  }

  unsigned int numWorkers_ = 1u;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cvWork_;
  std::condition_variable cvDone_;
  bool stop_ = false;
  uint64_t gen_ = 0u;
  int curCount_ = 0;
  int pendingWorkers_ = 0;
  std::function<void(int)> curFn_;
  std::atomic<int> nextIdx_{0};
};

// ---------------------------------------------------------------------------
// 6-DoF Hybrid Point-to-Plane + Point-to-Point LaserIcp
// ---------------------------------------------------------------------------

struct IcpResult {
  bool accepted = false;
  RigidPose refinedPose = identityPose();
  int inlierCount = 0;
  int sourceCount = 0;
  double overlapFraction = 0.0;
  double initialMedianResidualMm = std::numeric_limits<double>::quiet_NaN();
  double finalMedianResidualMm = std::numeric_limits<double>::quiet_NaN();
  double correctionTranslationM = 0.0;
  double correctionRotationDeg = 0.0;
};

inline double huberWeight(double absR, double delta) {
  return (absR <= delta) ? 1.0 : (delta / absR);
}

inline void accumNormalEq(double h[36], double g[6], const double j[6], double r, double w) {
  for (int a = 0; a < 6; ++a) {
    const double wa = w * j[a];
    g[a] -= wa * r;
    const int row = a * 6;
    for (int b = a; b < 6; ++b) {
      h[row + b] += wa * j[b];
    }
  }
}

// Solves symmetric positive-definite 6x6 system A * x = b via Cholesky decomposition.
inline bool solveSymmetric6x6(const double a[36], const double b[6], double x[6]) {
  double l[36] = {};
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = a[j * 6 + i];
      for (int k = 0; k < j; ++k) sum -= l[i * 6 + k] * l[j * 6 + k];
      if (i == j) {
        if (sum <= 1e-15 || !std::isfinite(sum)) return false;
        l[i * 6 + j] = std::sqrt(sum);
      } else {
        l[i * 6 + j] = sum / l[j * 6 + j];
      }
    }
  }
  double y[6];
  for (int i = 0; i < 6; ++i) {
    double sum = b[i];
    for (int k = 0; k < i; ++k) sum -= l[i * 6 + k] * y[k];
    y[i] = sum / l[i * 6 + i];
  }
  for (int i = 5; i >= 0; --i) {
    double sum = y[i];
    for (int k = i + 1; k < 6; ++k) sum -= l[k * 6 + i] * x[k];
    x[i] = sum / l[i * 6 + i];
  }
  return true;
}

IcpResult alignLaserIcp(
    const FlatSpatialSurface &target,
    const std::vector<float> &sourceCamM,
    const RigidPose &initialPose,
    const IcpConfig &config,
    const std::vector<float> *sourceNormalsCamM = nullptr) {
  IcpResult failRes;
  failRes.accepted = false;
  failRes.refinedPose = initialPose;

  const int srcCount = static_cast<int>(sourceCamM.size() / 3u);
  failRes.sourceCount = srcCount;
  if (srcCount < config.minInliers || target.size() < config.minInliers) {
    return failRes;
  }

  std::vector<double> initWorld(static_cast<size_t>(srcCount) * 3u);
  const bool hasSrcNormals =
      sourceNormalsCamM != nullptr && sourceNormalsCamM->size() >= static_cast<size_t>(srcCount) * 3u;
  std::vector<double> initWorldNormals;
  std::vector<uint8_t> initHasNormal;
  if (hasSrcNormals) {
    initWorldNormals.resize(static_cast<size_t>(srcCount) * 3u, 0.0);
    initHasNormal.resize(static_cast<size_t>(srcCount), 0u);
  }

  int validSrc = 0;
  double c0x = 0.0, c0y = 0.0, c0z = 0.0;
  for (int i = 0; i < srcCount; ++i) {
    const double x = static_cast<double>(sourceCamM[static_cast<size_t>(i) * 3u]);
    const double y = static_cast<double>(sourceCamM[static_cast<size_t>(i) * 3u + 1u]);
    const double z = static_cast<double>(sourceCamM[static_cast<size_t>(i) * 3u + 2u]);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z <= 0.02 || z > 20.0) continue;

    double wx, wy, wz;
    cameraToWorld(initialPose, x, y, z, wx, wy, wz);
    const size_t vo = static_cast<size_t>(validSrc) * 3u;
    initWorld[vo] = wx;
    initWorld[vo + 1u] = wy;
    initWorld[vo + 2u] = wz;
    c0x += wx;
    c0y += wy;
    c0z += wz;

    if (hasSrcNormals) {
      const double lnx = static_cast<double>((*sourceNormalsCamM)[static_cast<size_t>(i) * 3u]);
      const double lny = static_cast<double>((*sourceNormalsCamM)[static_cast<size_t>(i) * 3u + 1u]);
      const double lnz = static_cast<double>((*sourceNormalsCamM)[static_cast<size_t>(i) * 3u + 2u]);
      const double nLen = std::sqrt(lnx * lnx + lny * lny + lnz * lnz);
      if (nLen > 0.5 && std::isfinite(nLen)) {
        const double invN = 1.0 / nLen;
        const double ux = lnx * invN;
        const double uy = lny * invN;
        const double uz = lnz * invN;
        initWorldNormals[vo] = initialPose.r[0] * ux + initialPose.r[3] * uy + initialPose.r[6] * uz;
        initWorldNormals[vo + 1u] = initialPose.r[1] * ux + initialPose.r[4] * uy + initialPose.r[7] * uz;
        initWorldNormals[vo + 2u] = initialPose.r[2] * ux + initialPose.r[5] * uy + initialPose.r[8] * uz;
        initHasNormal[static_cast<size_t>(validSrc)] = 1u;
      }
    }
    validSrc++;
  }
  failRes.sourceCount = validSrc;
  if (validSrc < config.minInliers) {
    return failRes;
  }
  c0x /= static_cast<double>(validSrc);
  c0y /= static_cast<double>(validSrc);
  c0z /= static_cast<double>(validSrc);

  double dR[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  double dt[3] = {0.0, 0.0, 0.0};

  double initialMedMm = std::numeric_limits<double>::quiet_NaN();
  double finalMedMm = std::numeric_limits<double>::quiet_NaN();
  int lastInliers = 0;
  std::vector<double> residuals;
  residuals.reserve(static_cast<size_t>(validSrc));
  double hMat[36];
  double gVec[6];
  double jRow[6];

  const bool isLocalPrior = config.priorWeightTrans > 0.0 && config.maxCorrectionTranslationM <= 0.050;
  const double coarseDist = isLocalPrior
      ? std::min(0.032, config.maxCorrDistM * 1.8)
      : std::min(0.088, config.maxCorrDistM * 3.4);
  const double midDist = isLocalPrior
      ? std::min(0.022, config.maxCorrDistM * 1.3)
      : std::min(0.048, config.maxCorrDistM * 1.8);
  const int coarseIters = isLocalPrior ? 3 : 6;
  const int midIters = isLocalPrior ? 3 : 5;
  const int preFineIters = coarseIters + midIters;
  const int totalIters = config.maxIterations + preFineIters;
  const bool skipFrontierNoNormal = (config.pointToPointWeight <= 0.0 && config.priorWeightTrans > 0.0);

  for (int iter = 0; iter < totalIters; ++iter) {
    const double iterCorrDist = (iter < coarseIters)
        ? coarseDist
        : ((iter < preFineIters) ? midDist : config.maxCorrDistM);
    const double iterHuber = (iter < coarseIters)
        ? std::max(config.huberDeltaM, coarseDist * 0.20)
        : ((iter < preFineIters) ? std::max(config.huberDeltaM, midDist * 0.18) : config.huberDeltaM);

    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int i = 0; i < validSrc; ++i) {
      const size_t o = static_cast<size_t>(i) * 3u;
      const double ox = initWorld[o];
      const double oy = initWorld[o + 1u];
      const double oz = initWorld[o + 2u];
      cx += dR[0] * ox + dR[1] * oy + dR[2] * oz + dt[0];
      cy += dR[3] * ox + dR[4] * oy + dR[5] * oz + dt[1];
      cz += dR[6] * ox + dR[7] * oy + dR[8] * oz + dt[2];
    }
    cx /= static_cast<double>(validSrc);
    cy /= static_cast<double>(validSrc);
    cz /= static_cast<double>(validSrc);

    std::memset(hMat, 0, sizeof(hMat));
    std::memset(gVec, 0, sizeof(gVec));
    residuals.clear();
    int inliers = 0;

    for (int i = 0; i < validSrc; ++i) {
      const size_t o = static_cast<size_t>(i) * 3u;
      const double ox = initWorld[o];
      const double oy = initWorld[o + 1u];
      const double oz = initWorld[o + 2u];
      const double px = dR[0] * ox + dR[1] * oy + dR[2] * oz + dt[0];
      const double py = dR[3] * ox + dR[4] * oy + dR[5] * oz + dt[1];
      const double pz = dR[6] * ox + dR[7] * oy + dR[8] * oz + dt[2];

      int tid;
      if (hasSrcNormals && initHasNormal[static_cast<size_t>(i)] != 0u) {
        const double onx = initWorldNormals[o];
        const double ony = initWorldNormals[o + 1u];
        const double onz = initWorldNormals[o + 2u];
        const double snx = dR[0] * onx + dR[1] * ony + dR[2] * onz;
        const double sny = dR[3] * onx + dR[4] * ony + dR[5] * onz;
        const double snz = dR[6] * onx + dR[7] * ony + dR[8] * onz;
        tid = target.findNearestCompatible(px, py, pz, snx, sny, snz, true, iterCorrDist, 0.25);
      } else {
        tid = target.findNearest(px, py, pz, iterCorrDist);
      }
      if (tid < 0) continue;

      const bool usePlane = target.hasNormal(tid);
      if (!usePlane && skipFrontierNoNormal) continue;
      inliers++;

      const double qx = target.pointX(tid);
      const double qy = target.pointY(tid);
      const double qz = target.pointZ(tid);
      const double ex = px - qx;
      const double ey = py - qy;
      const double ez = pz - qz;
      const double dist = std::sqrt(ex * ex + ey * ey + ez * ez);
      const double pcx = px - cx;
      const double pcy = py - cy;
      const double pcz = pz - cz;

      if (usePlane) {
        const double nx = target.normalX(tid);
        const double ny = target.normalY(tid);
        const double nz = target.normalZ(tid);
        const double rPlane = nx * ex + ny * ey + nz * ez;
        const double absPlane = std::fabs(rPlane);
        residuals.push_back(absPlane * 1000.0);
        const double w = huberWeight(absPlane, iterHuber);
        jRow[0] = pcy * nz - pcz * ny;
        jRow[1] = pcz * nx - pcx * nz;
        jRow[2] = pcx * ny - pcy * nx;
        jRow[3] = nx;
        jRow[4] = ny;
        jRow[5] = nz;
        accumNormalEq(hMat, gVec, jRow, rPlane, w);
      } else {
        residuals.push_back(dist * 1000.0);
      }

      const double wPt = (usePlane ? config.pointToPointWeight : 1.0) * huberWeight(dist, iterHuber);
      if (wPt > 0.0) {
        jRow[0] = 0.0;  jRow[1] = pcz;  jRow[2] = -pcy; jRow[3] = 1.0; jRow[4] = 0.0; jRow[5] = 0.0;
        accumNormalEq(hMat, gVec, jRow, ex, wPt);
        jRow[0] = -pcz; jRow[1] = 0.0;  jRow[2] = pcx;  jRow[3] = 0.0; jRow[4] = 1.0; jRow[5] = 0.0;
        accumNormalEq(hMat, gVec, jRow, ey, wPt);
        jRow[0] = pcy;  jRow[1] = -pcx; jRow[2] = 0.0;  jRow[3] = 0.0; jRow[4] = 0.0; jRow[5] = 1.0;
        accumNormalEq(hMat, gVec, jRow, ez, wPt);
      }
    }

    lastInliers = inliers;
    if (inliers < config.minInliers) break;
    const double medMm = medianInPlace(residuals);
    if (iter == 0) initialMedMm = medMm;
    finalMedMm = medMm;

    if (config.priorWeightRot > 0.0) {
      const double vx = 0.5 * (dR[7] - dR[5]);
      const double vy = 0.5 * (dR[2] - dR[6]);
      const double vz = 0.5 * (dR[3] - dR[1]);
      const double sinTh = std::sqrt(vx * vx + vy * vy + vz * vz);
      const double cosTh = std::clamp((dR[0] + dR[4] + dR[8] - 1.0) * 0.5, -1.0, 1.0);
      const double th = std::atan2(sinTh, cosTh);
      double wx, wy, wz;
      if (sinTh > 1e-7) {
        const double sc = th / sinTh;
        wx = vx * sc;
        wy = vy * sc;
        wz = vz * sc;
      } else if (cosTh > 0.0) {
        wx = vx;
        wy = vy;
        wz = vz;
      } else {
        const double ax = std::sqrt(std::max(0.0, (dR[0] + 1.0) * 0.5));
        const double ay = std::sqrt(std::max(0.0, (dR[4] + 1.0) * 0.5));
        const double az = std::sqrt(std::max(0.0, (dR[8] + 1.0) * 0.5));
        const double sy = (dR[1] + dR[3] < 0.0) ? -ay : ay;
        const double sz = (dR[2] + dR[6] < 0.0) ? -az : az;
        const double aLen = std::max(1e-12, std::sqrt(ax * ax + sy * sy + sz * sz));
        wx = th * ax / aLen;
        wy = th * sy / aLen;
        wz = th * sz / aLen;
      }
      const double wr = config.priorWeightRot;
      hMat[0] += wr;  gVec[0] -= wr * wx;
      hMat[7] += wr;  gVec[1] -= wr * wy;
      hMat[14] += wr; gVec[2] -= wr * wz;
    }
    if (config.priorWeightTrans > 0.0) {
      const double wt = config.priorWeightTrans;
      hMat[21] += wt; gVec[3] -= wt * (cx - c0x);
      hMat[28] += wt; gVec[4] -= wt * (cy - c0y);
      hMat[35] += wt; gVec[5] -= wt * (cz - c0z);
    }

    for (int d = 0; d < 6; ++d) hMat[d * 6 + d] += 1e-4;
    double xi[6];
    if (!solveSymmetric6x6(hMat, gVec, xi)) break;
    double wNorm = std::sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]);
    double tNorm = std::sqrt(xi[3] * xi[3] + xi[4] * xi[4] + xi[5] * xi[5]);
    if (!std::isfinite(wNorm) || !std::isfinite(tNorm)) break;

    constexpr double maxWStep = 0.14;
    constexpr double maxTStep = 0.025;
    if (wNorm > maxWStep) {
      const double s = maxWStep / wNorm;
      xi[0] *= s; xi[1] *= s; xi[2] *= s;
      wNorm = maxWStep;
    }
    if (tNorm > maxTStep) {
      const double s = maxTStep / tNorm;
      xi[3] *= s; xi[4] *= s; xi[5] *= s;
      tNorm = maxTStep;
    }

    double rStep[9], nextDR[9];
    rodriguesIcp(xi[0], xi[1], xi[2], rStep);
    const double dmc0 = dt[0] - cx;
    const double dmc1 = dt[1] - cy;
    const double dmc2 = dt[2] - cz;
    mul3(rStep, dR, nextDR);
    std::memcpy(dR, nextDR, sizeof(dR));
    dt[0] = rStep[0] * dmc0 + rStep[1] * dmc1 + rStep[2] * dmc2 + cx + xi[3];
    dt[1] = rStep[3] * dmc0 + rStep[4] * dmc1 + rStep[5] * dmc2 + cy + xi[4];
    dt[2] = rStep[6] * dmc0 + rStep[7] * dmc1 + rStep[8] * dmc2 + cz + xi[5];

    if (iter >= preFineIters && wNorm < 1e-4 && tNorm < 1e-5) break;
  }

  const RigidPose refined = applyWorldCorrection(initialPose, dR, dt);
  const double corrTrans = translationDeltaM(initialPose, refined);
  const double corrRot = rotationDeltaDeg(initialPose, refined);

  if (lastInliers >= config.minInliers) {
    residuals.clear();
    int finalInliers = 0;
    for (int i = 0; i < validSrc; ++i) {
      const size_t o = static_cast<size_t>(i) * 3u;
      const double ox = initWorld[o];
      const double oy = initWorld[o + 1u];
      const double oz = initWorld[o + 2u];
      const double px = dR[0] * ox + dR[1] * oy + dR[2] * oz + dt[0];
      const double py = dR[3] * ox + dR[4] * oy + dR[5] * oz + dt[1];
      const double pz = dR[6] * ox + dR[7] * oy + dR[8] * oz + dt[2];

      int tid;
      if (hasSrcNormals && initHasNormal[static_cast<size_t>(i)] != 0u) {
        const double onx = initWorldNormals[o];
        const double ony = initWorldNormals[o + 1u];
        const double onz = initWorldNormals[o + 2u];
        const double snx = dR[0] * onx + dR[1] * ony + dR[2] * onz;
        const double sny = dR[3] * onx + dR[4] * ony + dR[5] * onz;
        const double snz = dR[6] * onx + dR[7] * ony + dR[8] * onz;
        tid = target.findNearestCompatible(px, py, pz, snx, sny, snz, true, config.maxCorrDistM, 0.25);
      } else {
        tid = target.findNearest(px, py, pz, config.maxCorrDistM);
      }
      if (tid < 0) continue;
      const bool usePlane = target.hasNormal(tid);
      if (!usePlane && skipFrontierNoNormal) continue;
      finalInliers++;
      const double ex = px - target.pointX(tid);
      const double ey = py - target.pointY(tid);
      const double ez = pz - target.pointZ(tid);
      const double err = usePlane
          ? std::fabs(target.normalX(tid) * ex + target.normalY(tid) * ey + target.normalZ(tid) * ez)
          : std::sqrt(ex * ex + ey * ey + ez * ez);
      residuals.push_back(err * 1000.0);
    }
    lastInliers = finalInliers;
    finalMedMm = !residuals.empty() ? medianInPlace(residuals) : std::numeric_limits<double>::quiet_NaN();
  }

  const double finalOverlap = static_cast<double>(lastInliers) / static_cast<double>(validSrc);
  const bool accepted =
      lastInliers >= config.minInliers &&
      finalOverlap >= config.minOverlapFraction &&
      std::isfinite(finalMedMm) && finalMedMm <= config.maxMedianResidualMm &&
      corrTrans <= config.maxCorrectionTranslationM &&
      corrRot <= config.maxCorrectionRotationDeg;

  IcpResult res;
  res.accepted = accepted;
  res.refinedPose = accepted ? refined : initialPose;
  res.inlierCount = lastInliers;
  res.sourceCount = validSrc;
  res.overlapFraction = finalOverlap;
  res.initialMedianResidualMm = initialMedMm;
  res.finalMedianResidualMm = finalMedMm;
  res.correctionTranslationM = corrTrans;
  res.correctionRotationDeg = corrRot;
  return res;
}

// ---------------------------------------------------------------------------
// 6-DoF SE(3) PatchPoseGraph Levenberg-Marquardt / Gauss-Newton Solver
// ---------------------------------------------------------------------------

struct PoseGraphEdge {
  int a;
  int b;
  RigidPose rel;
  double weight;
};

inline RigidPose applyPoseGraphDelta(const RigidPose &p, const double *x, int base) {
  double rd[9];
  expSO3(x[base], x[base + 1], x[base + 2], rd);
  RigidPose out;
  mul3(rd, p.r, out.r);
  out.t[0] = rd[0] * p.t[0] + rd[1] * p.t[1] + rd[2] * p.t[2] + x[base + 3];
  out.t[1] = rd[3] * p.t[0] + rd[4] * p.t[1] + rd[5] * p.t[2] + x[base + 4];
  out.t[2] = rd[6] * p.t[0] + rd[7] * p.t[1] + rd[8] * p.t[2] + x[base + 5];
  return out;
}

inline void poseGraphEdgeResidual(
    const RigidPose &pa, const RigidPose &pb,
    const RigidPose &invRel, double weight, double out[6]) {
  const RigidPose predicted = compose(pb, invert(pa));
  const RigidPose err = compose(invRel, predicted);
  double rv[3];
  logSO3(err.r, rv);
  out[0] = weight * rv[0];
  out[1] = weight * rv[1];
  out[2] = weight * rv[2];
  out[3] = weight * err.t[0];
  out[4] = weight * err.t[1];
  out[5] = weight * err.t[2];
}

inline double poseGraphTotalCost(
    const std::vector<RigidPose> &curPoses,
    const std::vector<double> &x,
    const std::vector<PoseGraphEdge> &edges,
    const std::vector<RigidPose> &invRels) {
  double sumSq = 0.0;
  for (int k = 0; k < 6; ++k) {
    const double g = 1e6 * x[static_cast<size_t>(k)];
    sumSq += g * g;
  }
  double tmp[6];
  for (size_t ei = 0; ei < edges.size(); ++ei) {
    const PoseGraphEdge &e = edges[ei];
    poseGraphEdgeResidual(
        curPoses[static_cast<size_t>(e.a)],
        curPoses[static_cast<size_t>(e.b)],
        invRels[ei], e.weight, tmp);
    for (int k = 0; k < 6; ++k) sumSq += tmp[k] * tmp[k];
  }
  return std::sqrt(sumSq);
}

inline bool solveLinearDense(int n, std::vector<double> &m, std::vector<double> &rhs, std::vector<double> &outX) {
  outX.assign(static_cast<size_t>(n), 0.0);
  for (int col = 0; col < n; ++col) {
    int piv = col;
    double maxAbs = std::fabs(m[static_cast<size_t>(col * n + col)]);
    for (int r = col + 1; r < n; ++r) {
      const double v = std::fabs(m[static_cast<size_t>(r * n + col)]);
      if (v > maxAbs) {
        maxAbs = v;
        piv = r;
      }
    }
    if (maxAbs < 1e-14 || !std::isfinite(maxAbs)) return false;
    if (piv != col) {
      for (int c = col; c < n; ++c) {
        std::swap(m[static_cast<size_t>(piv * n + c)], m[static_cast<size_t>(col * n + c)]);
      }
      std::swap(rhs[static_cast<size_t>(piv)], rhs[static_cast<size_t>(col)]);
    }
    const double d = m[static_cast<size_t>(col * n + col)];
    for (int r = col + 1; r < n; ++r) {
      const double f = m[static_cast<size_t>(r * n + col)] / d;
      if (f == 0.0) continue;
      const size_t rRow = static_cast<size_t>(r * n);
      const size_t cRow = static_cast<size_t>(col * n);
      for (int c = col; c < n; ++c) {
        m[rRow + static_cast<size_t>(c)] -= f * m[cRow + static_cast<size_t>(c)];
      }
      rhs[static_cast<size_t>(r)] -= f * rhs[static_cast<size_t>(col)];
    }
  }
  for (int r = n - 1; r >= 0; --r) {
    double s = rhs[static_cast<size_t>(r)];
    const size_t rRow = static_cast<size_t>(r * n);
    for (int c = r + 1; c < n; ++c) {
      s -= m[rRow + static_cast<size_t>(c)] * outX[static_cast<size_t>(c)];
    }
    outX[static_cast<size_t>(r)] = s / m[rRow + static_cast<size_t>(r)];
  }
  return true;
}

std::vector<RigidPose> optimizePatchPoseGraph(
    const std::vector<RigidPose> &poses,
    const std::vector<PoseGraphEdge> &edges,
    int iterations = 14) {
  if (poses.size() < 2u || edges.empty()) return poses;
  const int n = static_cast<int>(poses.size());
  const int m = n * 6;
  std::vector<double> x(static_cast<size_t>(m), 0.0);
  double lambda = 1e-3;

  std::vector<RigidPose> invRels(edges.size());
  for (size_t ei = 0; ei < edges.size(); ++ei) {
    invRels[ei] = invert(edges[ei].rel);
  }

  std::vector<RigidPose> curPoses(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    curPoses[static_cast<size_t>(i)] = applyPoseGraphDelta(poses[static_cast<size_t>(i)], x.data(), i * 6);
  }
  double cost = poseGraphTotalCost(curPoses, x, edges, invRels);

  std::vector<double> jtj(static_cast<size_t>(m * m), 0.0);
  std::vector<double> jtr(static_cast<size_t>(m), 0.0);
  std::vector<double> rhs(static_cast<size_t>(m), 0.0);
  std::vector<double> dx(static_cast<size_t>(m), 0.0);
  double r0[6];
  double r1[6];
  double ja[6][6];
  double jb[6][6];
  constexpr double gaugeWeight = 1e6;
  constexpr double g2 = gaugeWeight * gaugeWeight;

  for (int iter = 0; iter < iterations; ++iter) {
    std::fill(jtj.begin(), jtj.end(), 0.0);
    std::fill(jtr.begin(), jtr.end(), 0.0);

    for (int k = 0; k < 6; ++k) {
      jtj[static_cast<size_t>(k * m + k)] += g2;
      jtr[static_cast<size_t>(k)] += g2 * x[static_cast<size_t>(k)];
    }

    for (size_t ei = 0; ei < edges.size(); ++ei) {
      const PoseGraphEdge &e = edges[ei];
      const RigidPose &pa = curPoses[static_cast<size_t>(e.a)];
      const RigidPose &pb = curPoses[static_cast<size_t>(e.b)];
      const RigidPose &invRel = invRels[ei];
      poseGraphEdgeResidual(pa, pb, invRel, e.weight, r0);

      const int aBase = e.a * 6;
      const int bBase = e.b * 6;
      for (int k = 0; k < 6; ++k) {
        const double h = (k < 3) ? 1e-7 : 1e-4;
        x[static_cast<size_t>(aBase + k)] += h;
        const RigidPose paPert = applyPoseGraphDelta(poses[static_cast<size_t>(e.a)], x.data(), aBase);
        x[static_cast<size_t>(aBase + k)] -= h;
        poseGraphEdgeResidual(paPert, pb, invRel, e.weight, r1);
        const double invH = 1.0 / h;
        for (int row = 0; row < 6; ++row) ja[row][k] = (r1[row] - r0[row]) * invH;
      }
      for (int k = 0; k < 6; ++k) {
        const double h = (k < 3) ? 1e-7 : 1e-4;
        x[static_cast<size_t>(bBase + k)] += h;
        const RigidPose pbPert = applyPoseGraphDelta(poses[static_cast<size_t>(e.b)], x.data(), bBase);
        x[static_cast<size_t>(bBase + k)] -= h;
        poseGraphEdgeResidual(pa, pbPert, invRel, e.weight, r1);
        const double invH = 1.0 / h;
        for (int row = 0; row < 6; ++row) jb[row][k] = (r1[row] - r0[row]) * invH;
      }

      for (int row = 0; row < 6; ++row) {
        const double rr = r0[row];
        const double *jar = ja[row];
        const double *jbr = jb[row];
        for (int p = 0; p < 6; ++p) {
          const double ap = jar[p];
          const double bp = jbr[p];
          jtr[static_cast<size_t>(aBase + p)] += ap * rr;
          jtr[static_cast<size_t>(bBase + p)] += bp * rr;
          double *rowA = &jtj[static_cast<size_t>((aBase + p) * m)];
          double *rowB = &jtj[static_cast<size_t>((bBase + p) * m)];
          for (int q = 0; q < 6; ++q) {
            rowA[aBase + q] += ap * jar[q];
            rowA[bBase + q] += ap * jbr[q];
            rowB[aBase + q] += bp * jar[q];
            rowB[bBase + q] += bp * jbr[q];
          }
        }
      }
    }

    for (int p = 0; p < m; ++p) {
      jtj[static_cast<size_t>(p * m + p)] = jtj[static_cast<size_t>(p * m + p)] * (1.0 + lambda) + 1e-9;
      rhs[static_cast<size_t>(p)] = -jtr[static_cast<size_t>(p)];
    }

    if (!solveLinearDense(m, jtj, rhs, dx)) {
      return curPoses;
    }
    bool allFinite = true;
    for (int k = 0; k < m; ++k) {
      if (!std::isfinite(dx[static_cast<size_t>(k)])) {
        allFinite = false;
        break;
      }
    }
    if (!allFinite) {
      lambda *= 7.0;
      continue;
    }

    for (int k = 0; k < m; ++k) x[static_cast<size_t>(k)] += dx[static_cast<size_t>(k)];
    std::vector<RigidPose> nextPoses(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      nextPoses[static_cast<size_t>(i)] = applyPoseGraphDelta(poses[static_cast<size_t>(i)], x.data(), i * 6);
    }
    const double c2 = poseGraphTotalCost(nextPoses, x, edges, invRels);
    if (!std::isfinite(c2) || (c2 > cost && std::isfinite(cost))) {
      for (int k = 0; k < m; ++k) x[static_cast<size_t>(k)] -= dx[static_cast<size_t>(k)];
      lambda *= 7.0;
    } else {
      curPoses = std::move(nextPoses);
      cost = c2;
      lambda = std::max(1e-5, lambda * 0.5);
    }
  }
  return curPoses;
}

// ---------------------------------------------------------------------------
// Voxel Resampling, Camera-Oriented Local PCA Normals & Chunk Construction
// ---------------------------------------------------------------------------

struct FrameView {
  RigidPose pose;
  const float *ptsCamM = nullptr;
  int ptCount = 0;
  double timestampSec = std::numeric_limits<double>::quiet_NaN();
};

std::pair<std::vector<float>, double> uniformVoxelCap(
    const std::vector<float> &rawPts,
    int maxPts,
    double startVoxelM,
    FlatVoxelAccumulator &acc) {
  const int count = static_cast<int>(rawPts.size() / 3u);
  if (count <= maxPts) return {rawPts, startVoxelM};

  std::vector<float> cur = rawPts;
  std::vector<float> next;
  double voxelM = startVoxelM;

  for (int pass = 0; pass < 6; ++pass) {
    const int curCount = static_cast<int>(cur.size() / 3u);
    if (curCount <= maxPts) break;
    const double scale = std::clamp(
        std::sqrt(static_cast<double>(curCount) / (static_cast<double>(maxPts) * 0.90)),
        1.20, 2.2);
    voxelM *= scale;
    acc.reset(static_cast<size_t>(maxPts) * 2u);
    for (int i = 0; i < curCount; ++i) {
      const size_t o = static_cast<size_t>(i) * 3u;
      const double x = static_cast<double>(cur[o]);
      const double y = static_cast<double>(cur[o + 1u]);
      const double z = static_cast<double>(cur[o + 2u]);
      acc.add(packVoxel(x, y, z, voxelM), x, y, z);
    }
    acc.extractCentroids(next);
    cur.swap(next);
  }

  const int finalCount = static_cast<int>(cur.size() / 3u);
  if (finalCount <= maxPts) return {std::move(cur), voxelM};

  std::vector<float> sampled(static_cast<size_t>(maxPts) * 3u);
  for (int s = 0; s < maxPts; ++s) {
    const size_t src = static_cast<size_t>((static_cast<int64_t>(s) * finalCount) / maxPts) * 3u;
    const size_t dst = static_cast<size_t>(s) * 3u;
    sampled[dst] = cur[src];
    sampled[dst + 1u] = cur[src + 1u];
    sampled[dst + 2u] = cur[src + 2u];
  }
  return {std::move(sampled), voxelM};
}

// Estimates local unit surface normals via 3x3 neighborhood PCA using a CSR flat spatial hash grid.
std::vector<float> estimateCameraOrientedNormals(
    const std::vector<float> &localPts,
    double radiusM,
    const std::vector<float> *camCentres = nullptr) {
  const int n = static_cast<int>(localPts.size() / 3u);
  std::vector<float> normals(static_cast<size_t>(n) * 3u, 0.0f);
  if (n < NORMAL_MIN_NEIGHBORS) return normals;

  const double cellSize = radiusM;
  const size_t tempCap = nextPow2(std::max<size_t>(16u, static_cast<size_t>(n) * 2u));
  const size_t tempMask = tempCap - 1u;

  struct CellIdSlot {
    uint64_t key;
    int32_t cellId;
  };
  std::vector<CellIdSlot> idTable(tempCap, CellIdSlot{kEmptyKey, -1});
  std::vector<uint64_t> cellKeys;
  std::vector<int32_t> cellCounts;
  std::vector<int32_t> ptCell(static_cast<size_t>(n), 0);
  cellKeys.reserve(static_cast<size_t>(n));
  cellCounts.reserve(static_cast<size_t>(n));

  for (int i = 0; i < n; ++i) {
    const size_t o = static_cast<size_t>(i) * 3u;
    const uint64_t key = packVoxel(
        static_cast<double>(localPts[o]),
        static_cast<double>(localPts[o + 1u]),
        static_cast<double>(localPts[o + 2u]),
        cellSize);
    size_t pos = static_cast<size_t>(hashVoxelKey(key)) & tempMask;
    while (true) {
      CellIdSlot &sl = idTable[pos];
      if (sl.key == kEmptyKey) {
        const int32_t cid = static_cast<int32_t>(cellKeys.size());
        sl.key = key;
        sl.cellId = cid;
        cellKeys.push_back(key);
        cellCounts.push_back(1);
        ptCell[static_cast<size_t>(i)] = cid;
        break;
      }
      if (sl.key == key) {
        cellCounts[static_cast<size_t>(sl.cellId)] += 1;
        ptCell[static_cast<size_t>(i)] = sl.cellId;
        break;
      }
      pos = (pos + 1u) & tempMask;
    }
  }

  const size_t numCells = cellKeys.size();
  const size_t slotCap = nextPow2(std::max<size_t>(16u, numCells * 2u));
  const size_t slotMask = slotCap - 1u;
  struct CellSlot {
    uint64_t key;
    int32_t offset;
    int32_t count;
  };
  std::vector<CellSlot> slots(slotCap, CellSlot{kEmptyKey, 0, 0});
  std::vector<int32_t> cursors(numCells, 0);
  int32_t offset = 0;
  for (size_t c = 0; c < numCells; ++c) {
    const int32_t cnt = cellCounts[c];
    cursors[c] = offset;
    const uint64_t key = cellKeys[c];
    size_t pos = static_cast<size_t>(hashVoxelKey(key)) & slotMask;
    while (slots[pos].key != kEmptyKey) {
      pos = (pos + 1u) & slotMask;
    }
    slots[pos] = CellSlot{key, offset, cnt};
    offset += cnt;
  }

  std::vector<float> sortedPts(static_cast<size_t>(n) * 3u);
  for (int i = 0; i < n; ++i) {
    const size_t dst = static_cast<size_t>(cursors[static_cast<size_t>(ptCell[static_cast<size_t>(i)])]++) * 3u;
    const size_t src = static_cast<size_t>(i) * 3u;
    sortedPts[dst] = localPts[src];
    sortedPts[dst + 1u] = localPts[src + 1u];
    sortedPts[dst + 2u] = localPts[src + 2u];
  }

  const double r2 = radiusM * radiusM;
  float nbPts[64 * 3];
  double eigVals[3];
  double eigVecs[9];

  for (int i = 0; i < n; ++i) {
    const size_t o = static_cast<size_t>(i) * 3u;
    const double px = static_cast<double>(localPts[o]);
    const double py = static_cast<double>(localPts[o + 1u]);
    const double pz = static_cast<double>(localPts[o + 2u]);
    const int32_t ix = floorToInt(px / cellSize);
    const int32_t iy = floorToInt(py / cellSize);
    const int32_t iz = floorToInt(pz / cellSize);

    int nbCount = 0;
    double mx = 0.0, my = 0.0, mz = 0.0;
    bool full = false;
    for (int dz = -1; dz <= 1 && !full; ++dz) {
      for (int dy = -1; dy <= 1 && !full; ++dy) {
        for (int dx = -1; dx <= 1 && !full; ++dx) {
          const uint64_t key = packIntKey(ix + dx, iy + dy, iz + dz);
          size_t pos = static_cast<size_t>(hashVoxelKey(key)) & slotMask;
          while (true) {
            const CellSlot &sl = slots[pos];
            if (sl.key == kEmptyKey) break;
            if (sl.key == key) {
              const int32_t end = sl.offset + sl.count;
              for (int32_t k = sl.offset; k < end; ++k) {
                const size_t jo = static_cast<size_t>(k) * 3u;
                const float jx = sortedPts[jo];
                const float jy = sortedPts[jo + 1u];
                const float jz = sortedPts[jo + 2u];
                const double ex = static_cast<double>(jx) - px;
                const double ey = static_cast<double>(jy) - py;
                const double ez = static_cast<double>(jz) - pz;
                if (ex * ex + ey * ey + ez * ez <= r2) {
                  nbPts[nbCount * 3] = jx;
                  nbPts[nbCount * 3 + 1] = jy;
                  nbPts[nbCount * 3 + 2] = jz;
                  nbCount++;
                  mx += static_cast<double>(jx);
                  my += static_cast<double>(jy);
                  mz += static_cast<double>(jz);
                  if (nbCount >= 64) {
                    full = true;
                    break;
                  }
                }
              }
              break;
            }
            pos = (pos + 1u) & slotMask;
          }
        }
      }
    }
    if (nbCount < NORMAL_MIN_NEIGHBORS) continue;

    const double inv = 1.0 / static_cast<double>(nbCount);
    mx *= inv;
    my *= inv;
    mz *= inv;
    double cxx = 0.0, cxy = 0.0, cxz = 0.0;
    double cyy = 0.0, cyz = 0.0, czz = 0.0;
    for (int k = 0; k < nbCount; ++k) {
      const double dx = static_cast<double>(nbPts[k * 3]) - mx;
      const double dy = static_cast<double>(nbPts[k * 3 + 1]) - my;
      const double dz = static_cast<double>(nbPts[k * 3 + 2]) - mz;
      cxx += dx * dx; cxy += dx * dy; cxz += dx * dz;
      cyy += dy * dy; cyz += dy * dz; czz += dz * dz;
    }
    jacobiEigen3x3(
        cxx * inv, cxy * inv, cxz * inv,
        cyy * inv, cyz * inv, czz * inv,
        eigVals, eigVecs);

    int minIdx = 0;
    if (eigVals[1] < eigVals[minIdx]) minIdx = 1;
    if (eigVals[2] < eigVals[minIdx]) minIdx = 2;
    const double trace = eigVals[0] + eigVals[1] + eigVals[2];
    if (trace <= 1e-10) continue;
    const double surfaceVar = eigVals[minIdx] / trace;
    const int otherA = (minIdx + 1) % 3;
    const int otherB = (minIdx + 2) % 3;
    const double midVal = std::min(eigVals[otherA], eigVals[otherB]);
    if (surfaceVar > 0.16 || midVal <= 1e-8) continue;

    double nx = eigVecs[minIdx];
    double ny = eigVecs[3 + minIdx];
    double nz = eigVecs[6 + minIdx];
    const double nLen = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nLen < 0.5) continue;
    nx /= nLen;
    ny /= nLen;
    nz /= nLen;

    const double vx = (camCentres != nullptr) ? (static_cast<double>((*camCentres)[o]) - px) : -px;
    const double vy = (camCentres != nullptr) ? (static_cast<double>((*camCentres)[o + 1u]) - py) : -py;
    const double vz = (camCentres != nullptr) ? (static_cast<double>((*camCentres)[o + 2u]) - pz) : -pz;
    if (nx * vx + ny * vy + nz * vz < 0.0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }
    normals[o] = static_cast<float>(nx);
    normals[o + 1u] = static_cast<float>(ny);
    normals[o + 2u] = static_cast<float>(nz);
  }
  return normals;
}

double evalSurfaceErrorMm(
    const FlatSpatialSurface &target,
    const std::vector<float> &localPts,
    const RigidPose &pose,
    double radiusM,
    int minMatches,
    std::vector<double> &scratchDists) {
  const int n = static_cast<int>(localPts.size() / 3u);
  scratchDists.clear();
  if (scratchDists.capacity() < static_cast<size_t>(n)) {
    scratchDists.reserve(static_cast<size_t>(n));
  }
  for (int i = 0; i < n; ++i) {
    const size_t o = static_cast<size_t>(i) * 3u;
    double wx, wy, wz;
    cameraToWorld(
        pose,
        static_cast<double>(localPts[o]),
        static_cast<double>(localPts[o + 1u]),
        static_cast<double>(localPts[o + 2u]),
        wx, wy, wz);
    const int tid = target.findNearest(wx, wy, wz, radiusM);
    if (tid < 0) continue;
    const double ex = wx - target.pointX(tid);
    const double ey = wy - target.pointY(tid);
    const double ez = wz - target.pointZ(tid);
    const double err = target.hasNormal(tid)
        ? std::fabs(target.normalX(tid) * ex + target.normalY(tid) * ey + target.normalZ(tid) * ez)
        : std::sqrt(ex * ex + ey * ey + ez * ez);
    scratchDists.push_back(err * 1000.0);
  }
  if (static_cast<int>(scratchDists.size()) < minMatches) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return medianInPlace(scratchDists);
}

// ---------------------------------------------------------------------------
// Stage A: VIO Teleport Jump Detection/Repair & Local Strip Alignment
// ---------------------------------------------------------------------------

struct StripDef {
  int first;
  int last;
  bool startedWithJump;
};

struct LocalStageResult {
  std::vector<FrameView> frames;
  int alignedStrips = 0;
  int jumpsRepaired = 0;
  double beforeErrMm = 0.0;
  double afterErrMm = 0.0;
  double maxShiftMm = 0.0;
  double maxShiftDeg = 0.0;
};

std::optional<LocalStageResult> alignLocalStrips(
    const std::vector<FrameView> &frames,
    ScopedThreadPool &pool) {
  const int n = static_cast<int>(frames.size());
  if (n < 20) return std::nullopt;

  // 1. Frame-to-frame VIO steps & physical velocity jump detection.
  std::vector<double> stepM(static_cast<size_t>(n), 0.0);
  std::vector<double> stepDeg(static_cast<size_t>(n), 0.0);
  std::vector<double> stepSpeed(static_cast<size_t>(n), 0.0);
  bool haveTimestamps = true;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(frames[static_cast<size_t>(i)].timestampSec)) {
      haveTimestamps = false;
      break;
    }
  }
  for (int i = 1; i < n; ++i) {
    const FrameView &prev = frames[static_cast<size_t>(i - 1)];
    const FrameView &cur = frames[static_cast<size_t>(i)];
    stepM[static_cast<size_t>(i)] = translationDeltaM(prev.pose, cur.pose);
    stepDeg[static_cast<size_t>(i)] = rotationDeltaDeg(prev.pose, cur.pose);
    if (haveTimestamps) {
      const double dt = cur.timestampSec - prev.timestampSec;
      stepSpeed[static_cast<size_t>(i)] =
          (dt > 0.004 && dt < 0.5) ? (stepM[static_cast<size_t>(i)] / dt) : 0.0;
    } else {
      stepSpeed[static_cast<size_t>(i)] = stepM[static_cast<size_t>(i)];
    }
  }

  std::vector<uint8_t> isJump(static_cast<size_t>(n), 0u);
  double winScratch[17];
  for (int i = 1; i < n; ++i) {
    const double minStepM = haveTimestamps ? 0.0065 : 0.0045;
    if (stepM[static_cast<size_t>(i)] <= minStepM || stepDeg[static_cast<size_t>(i)] >= 1.8) continue;
    if (haveTimestamps) {
      const double dt =
          frames[static_cast<size_t>(i)].timestampSec - frames[static_cast<size_t>(i - 1)].timestampSec;
      if (dt <= 0.004 || dt > 0.085 || stepSpeed[static_cast<size_t>(i)] < 0.45) continue;
      const double prevSpd = (i > 1) ? stepSpeed[static_cast<size_t>(i - 1)] : 0.0;
      const double nextSpd = (i + 1 < n) ? stepSpeed[static_cast<size_t>(i + 1)] : 0.0;
      if (std::min(prevSpd, nextSpd) > stepSpeed[static_cast<size_t>(i)] * 0.55) continue;
    }
    int wc = 0;
    const int lo = std::max(1, i - 8);
    const int hi = std::min(n - 1, i + 8);
    for (int k = lo; k <= hi; ++k) {
      if (k != i) winScratch[wc++] = stepSpeed[static_cast<size_t>(k)];
    }
    if (wc < 4) continue;
    std::sort(winScratch, winScratch + wc);
    const double medMetric = winScratch[wc / 2];
    if (stepSpeed[static_cast<size_t>(i)] > std::max(haveTimestamps ? 0.45 : 0.0045, medMetric * 4.0)) {
      isJump[static_cast<size_t>(i)] = 1u;
    }
  }

  // 2. Partition into short internally-rigid strips cut cleanly at every VIO jump.
  std::vector<StripDef> strips;
  strips.reserve(static_cast<size_t>(n / 8 + 4));
  int sStart = 0;
  bool sStartJump = false;
  double rotAcc = 0.0;
  double transAcc = 0.0;
  int ptAcc = 0;
  for (int i = 0; i < n; ++i) {
    if (i > 0 && isJump[static_cast<size_t>(i)] != 0u) {
      if (i > sStart) {
        strips.push_back(StripDef{sStart, i - 1, sStartJump});
        sStart = i;
        rotAcc = 0.0;
        transAcc = 0.0;
        ptAcc = 0;
      }
      sStartJump = true;
    }
    ptAcc += frames[static_cast<size_t>(i)].ptCount;
    if (i > sStart) {
      rotAcc += stepDeg[static_cast<size_t>(i)];
      transAcc += stepM[static_cast<size_t>(i)];
    }
    const int cnt = i - sStart + 1;
    const bool reached =
        (cnt >= 8 && ptAcc >= 240 && (rotAcc >= 7.5 || transAcc >= 0.028 || cnt >= 18)) || cnt >= 28;
    if (reached && i < n - 1) {
      strips.push_back(StripDef{sStart, i, sStartJump});
      sStart = i + 1;
      sStartJump = false;
      rotAcc = 0.0;
      transAcc = 0.0;
      ptAcc = 0;
    }
  }
  if (sStart < n) strips.push_back(StripDef{sStart, n - 1, sStartJump});
  if (strips.size() < 4u) return std::nullopt;

  // 3. Build local downsampled points & PCA normals in each strip's anchor frame (parallel across strips).
  const int stripCount = static_cast<int>(strips.size());
  std::vector<int> anchorIdx(static_cast<size_t>(stripCount), 0);
  std::vector<RigidPose> anchorOrigPose(static_cast<size_t>(stripCount));
  for (int s = 0; s < stripCount; ++s) {
    const int a = (strips[static_cast<size_t>(s)].first + strips[static_cast<size_t>(s)].last) / 2;
    anchorIdx[static_cast<size_t>(s)] = a;
    anchorOrigPose[static_cast<size_t>(s)] = frames[static_cast<size_t>(a)].pose;
  }

  std::vector<std::vector<float>> stripLocalPts(static_cast<size_t>(stripCount));
  std::vector<std::vector<float>> stripLocalNrm(static_cast<size_t>(stripCount));

  pool.forEach(stripCount, [&](int s) {
    const StripDef &sd = strips[static_cast<size_t>(s)];
    const int aIdx = anchorIdx[static_cast<size_t>(s)];
    const RigidPose &aPose = anchorOrigPose[static_cast<size_t>(s)];

    FlatVoxelAccumulator voxAcc;
    voxAcc.reset(512u);
    for (int fi = sd.first; fi <= sd.last; ++fi) {
      const FrameView &f = frames[static_cast<size_t>(fi)];
      if (f.ptCount <= 0 || f.ptsCamM == nullptr) continue;
      const bool hasRel = (fi != aIdx);
      const RigidPose rel = hasRel ? compose(aPose, invert(f.pose)) : identityPose();
      const int nFloats = f.ptCount * 3;
      for (int k = 0; k + 2 < nFloats; k += 3) {
        const double x = static_cast<double>(f.ptsCamM[k]);
        const double y = static_cast<double>(f.ptsCamM[k + 1]);
        const double z = static_cast<double>(f.ptsCamM[k + 2]);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z < 0.05 || z > 3.0) continue;
        double lx, ly, lz;
        if (!hasRel) {
          lx = x; ly = y; lz = z;
        } else {
          lx = rel.r[0] * x + rel.r[1] * y + rel.r[2] * z + rel.t[0];
          ly = rel.r[3] * x + rel.r[4] * y + rel.r[5] * z + rel.t[1];
          lz = rel.r[6] * x + rel.r[7] * y + rel.r[8] * z + rel.t[2];
        }
        voxAcc.add(packVoxel(lx, ly, lz, 0.0035), lx, ly, lz);
      }
    }
    if (voxAcc.size() < 20u) return;
    std::vector<float> raw;
    voxAcc.extractCentroids(raw);
    auto cappedPair = uniformVoxelCap(raw, 360, 0.0035, voxAcc);
    std::vector<float> &capped = cappedPair.first;
    const double voxM = cappedPair.second;
    std::vector<float> nrm = estimateCameraOrientedNormals(capped, std::max(0.015, voxM * 3.2), nullptr);
    stripLocalPts[static_cast<size_t>(s)] = std::move(capped);
    stripLocalNrm[static_cast<size_t>(s)] = std::move(nrm);
  });

  // 4. Sequential rolling hemisphere-filtered local voxel submap alignment.
  std::vector<RigidPose> alignedAnchorPose = anchorOrigPose;
  std::vector<RigidPose> stripDelta(static_cast<size_t>(stripCount), identityPose());

  FlatSubmapVoxelAccumulator submapAcc;
  FlatVoxelAccumulator capAcc;
  FlatInsertionIndexMap camHash;
  std::vector<int> earlier;
  std::vector<int> recent;
  std::vector<int> selected;
  std::vector<float> wPts;
  std::vector<float> camCentres;
  std::vector<float> finalCamC;
  std::vector<double> scratchDists;

  auto buildLocalSubmap = [&](int upToStripExclusive, const double queryViewDir[3], FlatSpatialSurface &outSurf) -> bool {
    const int recentFrom = std::max(0, upToStripExclusive - 20);
    earlier.clear();
    recent.clear();
    for (int s = 0; s < upToStripExclusive; ++s) {
      if (stripLocalPts[static_cast<size_t>(s)].size() < 9u) continue;
      double vd[3];
      viewDirOf(alignedAnchorPose[static_cast<size_t>(s)], vd);
      const double dot = vd[0] * queryViewDir[0] + vd[1] * queryViewDir[1] + vd[2] * queryViewDir[2];
      if (s >= recentFrom) {
        if (dot >= 0.50) recent.push_back(s);
      } else if (dot >= 0.82) {
        earlier.push_back(s);
      }
    }
    if (recent.empty() && earlier.empty()) return false;

    selected.clear();
    if (earlier.size() <= 10u) {
      selected.insert(selected.end(), earlier.begin(), earlier.end());
    } else {
      for (int k = 0; k < 10; ++k) {
        const size_t idx = static_cast<size_t>((static_cast<int64_t>(k) * static_cast<int64_t>(earlier.size())) / 10);
        selected.push_back(earlier[idx]);
      }
    }
    selected.insert(selected.end(), recent.begin(), recent.end());

    submapAcc.reset(2048u);
    for (int s : selected) {
      const std::vector<float> &lpts = stripLocalPts[static_cast<size_t>(s)];
      if (lpts.size() < 9u) continue;
      const RigidPose &p = alignedAnchorPose[static_cast<size_t>(s)];
      double ccx, ccy, ccz;
      cameraCentre(p, ccx, ccy, ccz);
      const size_t np = lpts.size() / 3u;
      for (size_t i = 0; i < np; ++i) {
        const size_t o = i * 3u;
        double wx, wy, wz;
        cameraToWorld(
            p,
            static_cast<double>(lpts[o]),
            static_cast<double>(lpts[o + 1u]),
            static_cast<double>(lpts[o + 2u]),
            wx, wy, wz);
        submapAcc.add(packVoxel(wx, wy, wz, 0.004), wx, wy, wz, ccx, ccy, ccz);
      }
    }
    if (submapAcc.size() < 40u) return false;
    const size_t nVox = submapAcc.size();
    submapAcc.extractCentroidsAndCams(wPts, camCentres);

    auto cappedPair = uniformVoxelCap(wPts, 1200, 0.004, capAcc);
    const std::vector<float> &finalPts = cappedPair.first;
    const double voxM = cappedPair.second;
    finalCamC.resize(finalPts.size());
    camHash.reset(nVox * 2u);
    for (size_t i = 0; i < nVox; ++i) {
      const size_t o = i * 3u;
      camHash.putOverwrite(
          packVoxel(
              static_cast<double>(wPts[o]),
              static_cast<double>(wPts[o + 1u]),
              static_cast<double>(wPts[o + 2u]),
              voxM),
          static_cast<int32_t>(i));
    }
    double fbCamX, fbCamY, fbCamZ;
    cameraCentre(alignedAnchorPose[static_cast<size_t>(selected.back())], fbCamX, fbCamY, fbCamZ);
    const size_t fn = finalPts.size() / 3u;
    for (size_t i = 0; i < fn; ++i) {
      const size_t o = i * 3u;
      const int32_t match = camHash.find(
          packVoxel(
              static_cast<double>(finalPts[o]),
              static_cast<double>(finalPts[o + 1u]),
              static_cast<double>(finalPts[o + 2u]),
              voxM));
      if (match >= 0) {
        const size_t mo = static_cast<size_t>(match) * 3u;
        finalCamC[o] = camCentres[mo];
        finalCamC[o + 1u] = camCentres[mo + 1u];
        finalCamC[o + 2u] = camCentres[mo + 2u];
      } else {
        finalCamC[o] = static_cast<float>(fbCamX);
        finalCamC[o + 1u] = static_cast<float>(fbCamY);
        finalCamC[o + 2u] = static_cast<float>(fbCamZ);
      }
    }
    const std::vector<float> worldNormals =
        estimateCameraOrientedNormals(finalPts, std::max(0.016, voxM * 3.2), &finalCamC);
    outSurf.build(0.022, finalPts.data(), finalPts.size(), worldNormals.data(), worldNormals.size());
    return outSurf.size() > 0;
  };

  FlatSpatialSurface submap;
  bool hasSubmap = false;
  int lastSubmapStrip = -1;
  bool hasLastSubmapVd = false;
  double lastSubmapVd[3] = {0.0, 0.0, 1.0};

  int alignedCount = 0;
  int acceptedJumpCount = 0;
  double beforeErrSum = 0.0;
  double afterErrSum = 0.0;
  int evalPairs = 0;

  for (int s = 1; s < stripCount; ++s) {
    const RigidPose &origPose = anchorOrigPose[static_cast<size_t>(s)];
    const RigidPose &prevDelta = stripDelta[static_cast<size_t>(s - 1)];
    const RigidPose shiftedOrigPose = compose(origPose, prevDelta);
    RigidPose predictedPose = shiftedOrigPose;

    double queryVd[3];
    viewDirOf(predictedPose, queryVd);
    const bool viewTurned = !hasLastSubmapVd ||
        (lastSubmapVd[0] * queryVd[0] + lastSubmapVd[1] * queryVd[1] + lastSubmapVd[2] * queryVd[2]) < 0.978;
    if (!hasSubmap || s - lastSubmapStrip >= 3 || strips[static_cast<size_t>(s)].startedWithJump || viewTurned) {
      hasSubmap = buildLocalSubmap(s, queryVd, submap);
      lastSubmapStrip = s;
      lastSubmapVd[0] = queryVd[0];
      lastSubmapVd[1] = queryVd[1];
      lastSubmapVd[2] = queryVd[2];
      hasLastSubmapVd = true;
    }

    const std::vector<float> &lpts = stripLocalPts[static_cast<size_t>(s)];
    const std::vector<float> &lnrm = stripLocalNrm[static_cast<size_t>(s)];
    bool appliedJumpClamp = false;
    double unclampedMm = std::numeric_limits<double>::quiet_NaN();
    double clampedMm = std::numeric_limits<double>::quiet_NaN();

    if (strips[static_cast<size_t>(s)].startedWithJump && hasSubmap && lpts.size() >= 28u * 3u) {
      const int prevEndIdx = strips[static_cast<size_t>(s - 1)].last;
      const int curStartIdx = strips[static_cast<size_t>(s)].first;
      const RigidPose prevEndAligned = compose(frames[static_cast<size_t>(prevEndIdx)].pose, prevDelta);
      const RigidPose curStartPred = compose(frames[static_cast<size_t>(curStartIdx)].pose, prevDelta);
      double cPrev[3], cCur[3];
      cameraCentre(prevEndAligned, cPrev[0], cPrev[1], cPrev[2]);
      cameraCentre(curStartPred, cCur[0], cCur[1], cCur[2]);
      double exX = 0.0, exY = 0.0, exZ = 0.0;
      if (prevEndIdx > strips[static_cast<size_t>(s - 1)].first) {
        const RigidPose prevPrevAligned = compose(frames[static_cast<size_t>(prevEndIdx - 1)].pose, prevDelta);
        double cPrev2[3];
        cameraCentre(prevPrevAligned, cPrev2[0], cPrev2[1], cPrev2[2]);
        double dx = cPrev[0] - cPrev2[0];
        double dy = cPrev[1] - cPrev2[1];
        double dz = cPrev[2] - cPrev2[2];
        if (haveTimestamps) {
          const double dtPrev =
              frames[static_cast<size_t>(prevEndIdx)].timestampSec -
              frames[static_cast<size_t>(prevEndIdx - 1)].timestampSec;
          const double dtJump =
              frames[static_cast<size_t>(curStartIdx)].timestampSec -
              frames[static_cast<size_t>(prevEndIdx)].timestampSec;
          if (dtPrev > 0.004 && dtJump > 0.004 && dtJump < 0.1) {
            const double scale = std::clamp(dtJump / dtPrev, 0.25, 2.5);
            dx *= scale; dy *= scale; dz *= scale;
          }
        }
        const double mag = std::sqrt(dx * dx + dy * dy + dz * dz);
        constexpr double cap = 0.003;
        if (mag > 1e-6) {
          const double sClamped = (mag > cap) ? (cap / mag) : 1.0;
          exX = dx * sClamped;
          exY = dy * sClamped;
          exZ = dz * sClamped;
        }
      }
      const double jd[3] = {
          (cPrev[0] + exX) - cCur[0],
          (cPrev[1] + exY) - cCur[1],
          (cPrev[2] + exZ) - cCur[2],
      };
      constexpr double idR[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
      const RigidPose clampedPose = applyWorldCorrection(shiftedOrigPose, idR, jd);
      unclampedMm = evalSurfaceErrorMm(submap, lpts, shiftedOrigPose, 0.045, 16, scratchDists);
      clampedMm = evalSurfaceErrorMm(submap, lpts, clampedPose, 0.045, 16, scratchDists);
      if (std::isfinite(clampedMm) && (!std::isfinite(unclampedMm) || clampedMm < unclampedMm * 0.85)) {
        predictedPose = clampedPose;
        appliedJumpClamp = true;
      }
    }

    if (!hasSubmap || lpts.size() < 28u * 3u) {
      alignedAnchorPose[static_cast<size_t>(s)] = predictedPose;
      stripDelta[static_cast<size_t>(s)] = compose(invert(origPose), predictedPose);
      continue;
    }

    const double beforeMm = std::isfinite(unclampedMm)
        ? unclampedMm
        : (appliedJumpClamp
               ? evalSurfaceErrorMm(submap, lpts, shiftedOrigPose, 0.12, 16, scratchDists)
               : evalSurfaceErrorMm(submap, lpts, shiftedOrigPose, 0.045, 16, scratchDists));
    const double predMm = appliedJumpClamp ? clampedMm : beforeMm;
    const IcpConfig &cfg = appliedJumpClamp ? JUMP_STRIP_ICP_CONFIG : LOCAL_STRIP_ICP_CONFIG;
    const IcpResult res = alignLaserIcp(submap, lpts, predictedPose, cfg, &lnrm);

    const bool clampImprovedDirectly = appliedJumpClamp && std::isfinite(predMm) && (
        (std::isfinite(beforeMm) && predMm < beforeMm * 0.7) ||
        (!std::isfinite(beforeMm) && predMm <= cfg.maxMedianResidualMm));

    RigidPose chosenPose = shiftedOrigPose;
    if (res.accepted) {
      const double afterMm = evalSurfaceErrorMm(submap, lpts, res.refinedPose, 0.045, 16, scratchDists);
      if (std::isfinite(afterMm) && afterMm <= cfg.maxMedianResidualMm &&
          (!std::isfinite(predMm) || afterMm <= predMm * 1.02 + 0.25)) {
        if (std::isfinite(beforeMm)) {
          beforeErrSum += beforeMm;
          afterErrSum += afterMm;
          evalPairs++;
        }
        alignedCount++;
        if (appliedJumpClamp) acceptedJumpCount++;
        chosenPose = res.refinedPose;
      } else if (clampImprovedDirectly) {
        if (std::isfinite(beforeMm)) {
          beforeErrSum += beforeMm;
          afterErrSum += predMm;
          evalPairs++;
        }
        alignedCount++;
        acceptedJumpCount++;
        chosenPose = predictedPose;
      }
    } else if (clampImprovedDirectly) {
      if (std::isfinite(beforeMm)) {
        beforeErrSum += beforeMm;
        afterErrSum += predMm;
        evalPairs++;
      }
      alignedCount++;
      acceptedJumpCount++;
      chosenPose = predictedPose;
    }

    alignedAnchorPose[static_cast<size_t>(s)] = chosenPose;
    stripDelta[static_cast<size_t>(s)] = compose(invert(origPose), chosenPose);
  }

  if (evalPairs < 3 || alignedCount < 3) return std::nullopt;
  const double beforeAvg = beforeErrSum / static_cast<double>(evalPairs);
  const double afterAvg = afterErrSum / static_cast<double>(evalPairs);

  // 5. Smooth SE(3) interpolation across normal strip boundaries; sharp step at teleport jumps.
  std::vector<FrameView> outFrames(static_cast<size_t>(n));
  double maxShiftMm = 0.0;
  double maxShiftDeg = 0.0;
  for (int s = 0; s < stripCount; ++s) {
    const StripDef &sd = strips[static_cast<size_t>(s)];
    const int aCur = anchorIdx[static_cast<size_t>(s)];
    const RigidPose &dCur = stripDelta[static_cast<size_t>(s)];
    const bool hasSmoothPrev = s > 0 && !sd.startedWithJump;
    const bool hasSmoothNext = (s + 1 < stripCount) && !strips[static_cast<size_t>(s + 1)].startedWithJump;

    for (int fi = sd.first; fi <= sd.last; ++fi) {
      RigidPose dFrame = dCur;
      if (fi < aCur && hasSmoothPrev) {
        const int aPrev = anchorIdx[static_cast<size_t>(s - 1)];
        const double alpha = (aCur > aPrev)
            ? std::clamp(static_cast<double>(fi - aPrev) / static_cast<double>(aCur - aPrev), 0.0, 1.0)
            : 1.0;
        dFrame = interpSe3(stripDelta[static_cast<size_t>(s - 1)], dCur, alpha);
      } else if (fi > aCur && hasSmoothNext) {
        const int aNext = anchorIdx[static_cast<size_t>(s + 1)];
        const double alpha = (aNext > aCur)
            ? std::clamp(static_cast<double>(fi - aCur) / static_cast<double>(aNext - aCur), 0.0, 1.0)
            : 0.0;
        dFrame = interpSe3(dCur, stripDelta[static_cast<size_t>(s + 1)], alpha);
      }
      const FrameView &origF = frames[static_cast<size_t>(fi)];
      const RigidPose newPose = compose(origF.pose, dFrame);
      const double dm = translationDeltaM(origF.pose, newPose) * 1000.0;
      const double dr = rotationDeltaDeg(origF.pose, newPose);
      if (dm > maxShiftMm) maxShiftMm = dm;
      if (dr > maxShiftDeg) maxShiftDeg = dr;
      outFrames[static_cast<size_t>(fi)] = FrameView{newPose, origF.ptsCamM, origF.ptCount, origF.timestampSec};
    }
  }

  if (afterAvg >= beforeAvg - 0.15 || maxShiftMm < 1.2) return std::nullopt;

  LocalStageResult res;
  res.frames = std::move(outFrames);
  res.alignedStrips = alignedCount;
  res.jumpsRepaired = acceptedJumpCount;
  res.beforeErrMm = beforeAvg;
  res.afterErrMm = afterAvg;
  res.maxShiftMm = maxShiftMm;
  res.maxShiftDeg = maxShiftDeg;
  return res;
}

// ---------------------------------------------------------------------------
// Stage B: Chunking, Candidate Discovery, Converged Geometry Verification,
// Global SE(3) Pose Graph & Rollback Verification
// ---------------------------------------------------------------------------

struct Chunk {
  int id = 0;
  int startIdx = 0;
  int endIdx = 0;
  int anchorIdx = 0;
  RigidPose anchorPose = identityPose();
  double viewDirWorld[3] = {0.0, 0.0, 1.0};
  std::vector<float> localPts;
  std::vector<float> localNormals;
  std::vector<float> sourceLocalPts;
  std::vector<float> sourceLocalNormals;
  std::vector<float> worldPts;
  std::vector<float> worldNormals;
  double aabbMin[3] = {0.0, 0.0, 0.0};
  double aabbMax[3] = {0.0, 0.0, 0.0};

  int pointCount() const { return static_cast<int>(localPts.size() / 3u); }
  int sourcePointCount() const { return static_cast<int>(sourceLocalPts.size() / 3u); }
};

struct CandidatePair {
  int i;
  int j;
  double score;
};

struct LoopEdge {
  int i;
  int j;
  RigidPose rel;
  double weight;
  double corrTransM;
  double corrRotDeg;
  double finalMedMm;
};

struct GeometryCheck {
  bool valid = false;
  double normalCompatFrac = 0.0;
  double diversityRatio = 0.0;
};

std::optional<Chunk> buildSingleChunk(
    const std::vector<FrameView> &frames,
    int rangeFirst,
    int rangeLast) {
  const int anchorIdx = (rangeFirst + rangeLast) / 2;
  const RigidPose anchorPose = frames[static_cast<size_t>(anchorIdx)].pose;

  FlatVoxelAccumulator voxAcc;
  voxAcc.reset(2048u);
  for (int fi = rangeFirst; fi <= rangeLast; ++fi) {
    const FrameView &f = frames[static_cast<size_t>(fi)];
    if (f.ptCount <= 0 || f.ptsCamM == nullptr) continue;
    const bool hasRel = (fi != anchorIdx);
    const RigidPose rel = hasRel ? compose(anchorPose, invert(f.pose)) : identityPose();
    const int nFloats = f.ptCount * 3;
    for (int k = 0; k + 2 < nFloats; k += 3) {
      const double x = static_cast<double>(f.ptsCamM[k]);
      const double y = static_cast<double>(f.ptsCamM[k + 1]);
      const double z = static_cast<double>(f.ptsCamM[k + 2]);
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z < 0.05 || z > 3.0) continue;
      double lx, ly, lz;
      if (!hasRel) {
        lx = x; ly = y; lz = z;
      } else {
        lx = rel.r[0] * x + rel.r[1] * y + rel.r[2] * z + rel.t[0];
        ly = rel.r[3] * x + rel.r[4] * y + rel.r[5] * z + rel.t[1];
        lz = rel.r[6] * x + rel.r[7] * y + rel.r[8] * z + rel.t[2];
      }
      voxAcc.add(packVoxel(lx, ly, lz, VOXEL_SIZE_M), lx, ly, lz);
    }
  }

  if (static_cast<int>(voxAcc.size()) < MIN_CHUNK_VOXELS) return std::nullopt;
  std::vector<float> rawLocal;
  voxAcc.extractCentroids(rawLocal);

  auto cappedPair = uniformVoxelCap(rawLocal, MAX_TARGET_POINTS, VOXEL_SIZE_M, voxAcc);
  std::vector<float> localPts = std::move(cappedPair.first);
  const double effectiveVoxelM = cappedPair.second;
  const double normalRadiusM = std::max(0.015, std::min(0.024, effectiveVoxelM * 3.2));
  std::vector<float> localNormals = estimateCameraOrientedNormals(localPts, normalRadiusM, nullptr);
  const int nPts = static_cast<int>(localPts.size() / 3u);

  // Normal-balanced source subset (<= MAX_SOURCE_POINTS): caps dominant tabletop plane to <= 45%.
  std::vector<float> sourceLocalPts;
  std::vector<float> sourceLocalNormals;
  if (nPts > MAX_SOURCE_POINTS) {
    double mxx = 0.0, mxy = 0.0, mxz = 0.0;
    double myy = 0.0, myz = 0.0, mzz = 0.0;
    int nValidNrm = 0;
    for (int i = 0; i < nPts; ++i) {
      const size_t o = static_cast<size_t>(i) * 3u;
      const double nx = static_cast<double>(localNormals[o]);
      const double ny = static_cast<double>(localNormals[o + 1u]);
      const double nz = static_cast<double>(localNormals[o + 2u]);
      if (nx * nx + ny * ny + nz * nz > 0.5) {
        mxx += nx * nx; mxy += nx * ny; mxz += nx * nz;
        myy += ny * ny; myz += ny * nz; mzz += nz * nz;
        nValidNrm++;
      }
    }
    double domNx = 0.0, domNy = 0.0, domNz = 1.0;
    bool hasDom = false;
    if (nValidNrm >= 30) {
      double eVals[3], eVecs[9];
      jacobiEigen3x3(mxx, mxy, mxz, myy, myz, mzz, eVals, eVecs);
      int maxI = 0;
      if (eVals[1] > eVals[maxI]) maxI = 1;
      if (eVals[2] > eVals[maxI]) maxI = 2;
      domNx = eVecs[maxI];
      domNy = eVecs[3 + maxI];
      domNz = eVecs[6 + maxI];
      hasDom = true;
    }

    std::vector<int32_t> featureIdx;
    std::vector<int32_t> planeIdx;
    featureIdx.reserve(static_cast<size_t>(nPts / 2));
    planeIdx.reserve(static_cast<size_t>(nPts));
    for (int i = 0; i < nPts; ++i) {
      const size_t o = static_cast<size_t>(i) * 3u;
      const double nx = static_cast<double>(localNormals[o]);
      const double ny = static_cast<double>(localNormals[o + 1u]);
      const double nz = static_cast<double>(localNormals[o + 2u]);
      const bool hasN = (nx * nx + ny * ny + nz * nz > 0.5);
      if (hasDom && hasN && std::fabs(nx * domNx + ny * domNy + nz * domNz) <= 0.94) {
        featureIdx.push_back(i);
      } else {
        planeIdx.push_back(i);
      }
    }

    FlatInsertionIndexMap chosenMap;
    auto coarseSubsample = [&](const std::vector<int32_t> &pool, int cap) -> std::vector<int32_t> {
      if (static_cast<int>(pool.size()) <= cap) return pool;
      const double srcVoxelM = VOXEL_SIZE_M * std::max(
          1.2, std::sqrt(static_cast<double>(pool.size()) / (static_cast<double>(cap) * 0.85)));
      chosenMap.reset(static_cast<size_t>(cap) * 2u);
      for (int32_t idx : pool) {
        const size_t o = static_cast<size_t>(idx) * 3u;
        const uint64_t key = packVoxel(
            static_cast<double>(localPts[o]),
            static_cast<double>(localPts[o + 1u]),
            static_cast<double>(localPts[o + 2u]),
            srcVoxelM);
        bool inserted = false;
        int32_t &slotVal = chosenMap.findOrInsert(key, idx, inserted);
        if (!inserted) {
          const size_t prevO = static_cast<size_t>(slotVal) * 3u;
          const bool prevHasN =
              localNormals[prevO] != 0.0f || localNormals[prevO + 1u] != 0.0f || localNormals[prevO + 2u] != 0.0f;
          const bool curHasN =
              localNormals[o] != 0.0f || localNormals[o + 1u] != 0.0f || localNormals[o + 2u] != 0.0f;
          if (!prevHasN && curHasN) slotVal = idx;
        }
      }
      const std::vector<int32_t> &arr = chosenMap.values();
      if (static_cast<int>(arr.size()) <= cap) return arr;
      std::vector<int32_t> out(static_cast<size_t>(cap));
      for (int s = 0; s < cap; ++s) {
        out[static_cast<size_t>(s)] =
            arr[static_cast<size_t>((static_cast<int64_t>(s) * static_cast<int64_t>(arr.size())) / cap)];
      }
      return out;
    };

    std::vector<int32_t> picked;
    if (featureIdx.size() >= 24u && static_cast<int>(planeIdx.size()) > (MAX_SOURCE_POINTS * 45) / 100) {
      std::vector<int32_t> featKeep = coarseSubsample(featureIdx, (MAX_SOURCE_POINTS * 65) / 100);
      const int planeCap = std::max(
          80,
          std::min((MAX_SOURCE_POINTS * 45) / 100, MAX_SOURCE_POINTS - static_cast<int>(featKeep.size())));
      std::vector<int32_t> planeKeep = coarseSubsample(planeIdx, planeCap);
      picked.reserve(featKeep.size() + planeKeep.size());
      picked.insert(picked.end(), featKeep.begin(), featKeep.end());
      picked.insert(picked.end(), planeKeep.begin(), planeKeep.end());
    } else {
      std::vector<int32_t> allIdx(static_cast<size_t>(nPts));
      for (int i = 0; i < nPts; ++i) allIdx[static_cast<size_t>(i)] = i;
      picked = coarseSubsample(allIdx, MAX_SOURCE_POINTS);
    }

    sourceLocalPts.resize(picked.size() * 3u);
    sourceLocalNormals.resize(picked.size() * 3u);
    for (size_t s = 0; s < picked.size(); ++s) {
      const size_t so = static_cast<size_t>(picked[s]) * 3u;
      const size_t dst = s * 3u;
      sourceLocalPts[dst] = localPts[so];
      sourceLocalPts[dst + 1u] = localPts[so + 1u];
      sourceLocalPts[dst + 2u] = localPts[so + 2u];
      sourceLocalNormals[dst] = localNormals[so];
      sourceLocalNormals[dst + 1u] = localNormals[so + 1u];
      sourceLocalNormals[dst + 2u] = localNormals[so + 2u];
    }
  } else {
    sourceLocalPts = localPts;
    sourceLocalNormals = localNormals;
  }

  Chunk c;
  c.startIdx = rangeFirst;
  c.endIdx = rangeLast;
  c.anchorIdx = anchorIdx;
  c.anchorPose = anchorPose;
  viewDirOf(anchorPose, c.viewDirWorld);

  c.worldPts.resize(static_cast<size_t>(nPts) * 3u);
  c.worldNormals.assign(static_cast<size_t>(nPts) * 3u, 0.0f);
  c.aabbMin[0] = c.aabbMin[1] = c.aabbMin[2] = std::numeric_limits<double>::infinity();
  c.aabbMax[0] = c.aabbMax[1] = c.aabbMax[2] = -std::numeric_limits<double>::infinity();

  for (int i = 0; i < nPts; ++i) {
    const size_t o = static_cast<size_t>(i) * 3u;
    double wx, wy, wz;
    cameraToWorld(
        anchorPose,
        static_cast<double>(localPts[o]),
        static_cast<double>(localPts[o + 1u]),
        static_cast<double>(localPts[o + 2u]),
        wx, wy, wz);
    c.worldPts[o] = static_cast<float>(wx);
    c.worldPts[o + 1u] = static_cast<float>(wy);
    c.worldPts[o + 2u] = static_cast<float>(wz);
    if (wx < c.aabbMin[0]) c.aabbMin[0] = wx;
    if (wy < c.aabbMin[1]) c.aabbMin[1] = wy;
    if (wz < c.aabbMin[2]) c.aabbMin[2] = wz;
    if (wx > c.aabbMax[0]) c.aabbMax[0] = wx;
    if (wy > c.aabbMax[1]) c.aabbMax[1] = wy;
    if (wz > c.aabbMax[2]) c.aabbMax[2] = wz;

    const double nx = static_cast<double>(localNormals[o]);
    const double ny = static_cast<double>(localNormals[o + 1u]);
    const double nz = static_cast<double>(localNormals[o + 2u]);
    if (nx * nx + ny * ny + nz * nz > 0.5) {
      c.worldNormals[o] = static_cast<float>(anchorPose.r[0] * nx + anchorPose.r[3] * ny + anchorPose.r[6] * nz);
      c.worldNormals[o + 1u] = static_cast<float>(anchorPose.r[1] * nx + anchorPose.r[4] * ny + anchorPose.r[7] * nz);
      c.worldNormals[o + 2u] = static_cast<float>(anchorPose.r[2] * nx + anchorPose.r[5] * ny + anchorPose.r[8] * nz);
    }
  }

  c.localPts = std::move(localPts);
  c.localNormals = std::move(localNormals);
  c.sourceLocalPts = std::move(sourceLocalPts);
  c.sourceLocalNormals = std::move(sourceLocalNormals);
  return c;
}

std::vector<Chunk> buildChunks(const std::vector<FrameView> &frames, ScopedThreadPool &pool) {
  const int total = static_cast<int>(frames.size());
  const int minFramesPerChunk = std::max(8, (total + MAX_CHUNKS - 1) / MAX_CHUNKS);
  const int maxFramesPerChunk = std::max(minFramesPerChunk * 2, (total + 9) / 10);

  std::vector<std::pair<int, int>> ranges;
  ranges.reserve(MAX_CHUNKS + 8);
  int start = 0;
  double rotAcc = 0.0;
  double transAcc = 0.0;
  int ptAcc = 0;

  for (int i = 0; i < total; ++i) {
    ptAcc += frames[static_cast<size_t>(i)].ptCount;
    if (i > start) {
      rotAcc += rotationDeltaDeg(frames[static_cast<size_t>(i - 1)].pose, frames[static_cast<size_t>(i)].pose);
      transAcc += translationDeltaM(frames[static_cast<size_t>(i - 1)].pose, frames[static_cast<size_t>(i)].pose);
    }
    const int count = i - start + 1;
    const bool reachedRegular = count >= minFramesPerChunk && ptAcc >= CHUNK_MIN_RAW_PTS && (
        rotAcc >= CHUNK_ROT_DEG || transAcc >= CHUNK_TRANS_M || count >= maxFramesPerChunk);
    const bool reachedFastSwing = count >= 10 && ptAcc >= CHUNK_MIN_RAW_PTS && (
        rotAcc >= CHUNK_MAX_ROT_DEG || transAcc >= CHUNK_MAX_TRANS_M);
    if ((reachedRegular || reachedFastSwing) && i < total - 1) {
      ranges.emplace_back(start, i);
      start = i + 1;
      rotAcc = 0.0;
      transAcc = 0.0;
      ptAcc = 0;
    }
  }
  if (start < total) {
    const int tailCount = total - start;
    if (!ranges.empty() && (tailCount < minFramesPerChunk / 2 || ptAcc < CHUNK_MIN_RAW_PTS)) {
      ranges.back().second = total - 1;
    } else {
      ranges.emplace_back(start, total - 1);
    }
  }

  while (static_cast<int>(ranges.size()) > MAX_CHUNKS) {
    size_t bestMerge = 0u;
    double bestSpan = std::numeric_limits<double>::infinity();
    for (size_t k = 0; k + 1u < ranges.size(); ++k) {
      const RigidPose &pFirst = frames[static_cast<size_t>(ranges[k].first)].pose;
      const RigidPose &pLast = frames[static_cast<size_t>(ranges[k + 1u].second)].pose;
      const double rotSpan = rotationDeltaDeg(pFirst, pLast);
      const double transSpan = translationDeltaM(pFirst, pLast);
      const double score = rotSpan / CHUNK_ROT_DEG + transSpan / CHUNK_TRANS_M;
      if (score < bestSpan) {
        bestSpan = score;
        bestMerge = k;
      }
    }
    ranges[bestMerge].second = ranges[bestMerge + 1u].second;
    ranges.erase(ranges.begin() + static_cast<ptrdiff_t>(bestMerge + 1u));
  }

  std::vector<std::optional<Chunk>> built(ranges.size());
  pool.forEach(static_cast<int>(ranges.size()), [&](int r) {
    const auto &rng = ranges[static_cast<size_t>(r)];
    built[static_cast<size_t>(r)] = buildSingleChunk(frames, rng.first, rng.second);
  });

  std::vector<Chunk> out;
  out.reserve(ranges.size());
  for (size_t r = 0; r < built.size(); ++r) {
    if (built[r].has_value()) {
      built[r]->id = static_cast<int>(out.size());
      out.push_back(std::move(*built[r]));
    }
  }
  return out;
}

double computeObjectSpanM(const std::vector<Chunk> &chunks) {
  double minX = std::numeric_limits<double>::infinity();
  double minY = std::numeric_limits<double>::infinity();
  double minZ = std::numeric_limits<double>::infinity();
  double maxX = -std::numeric_limits<double>::infinity();
  double maxY = -std::numeric_limits<double>::infinity();
  double maxZ = -std::numeric_limits<double>::infinity();
  for (const Chunk &c : chunks) {
    minX = std::min(minX, c.aabbMin[0]);
    minY = std::min(minY, c.aabbMin[1]);
    minZ = std::min(minZ, c.aabbMin[2]);
    maxX = std::max(maxX, c.aabbMax[0]);
    maxY = std::max(maxY, c.aabbMax[1]);
    maxZ = std::max(maxZ, c.aabbMax[2]);
  }
  return std::clamp(std::max(maxX - minX, std::max(maxY - minY, maxZ - minZ)), 0.08, 3.0);
}

inline bool aabbOverlaps(const double aMin[3], const double aMax[3], const double bMin[3], const double bMax[3], double pad) {
  return aMin[0] - pad <= bMax[0] && aMax[0] + pad >= bMin[0] &&
         aMin[1] - pad <= bMax[1] && aMax[1] + pad >= bMin[1] &&
         aMin[2] - pad <= bMax[2] && aMax[2] + pad >= bMin[2];
}

std::vector<CandidatePair> findCandidatePairs(const std::vector<Chunk> &chunks, double objectSpanM) {
  const int nChunks = static_cast<int>(chunks.size());
  const int gap = (nChunks <= 6) ? 2 : std::max(MIN_CHUNK_GAP, nChunks / 4);
  const double maxCamDistM = std::max(0.35, objectSpanM * 1.6);

  std::vector<CandidatePair> cands;
  for (int i = 0; i < nChunks; ++i) {
    const Chunk &ci = chunks[static_cast<size_t>(i)];
    for (int j = i + gap; j < nChunks; ++j) {
      const Chunk &cj = chunks[static_cast<size_t>(j)];
      const double vDot =
          ci.viewDirWorld[0] * cj.viewDirWorld[0] +
          ci.viewDirWorld[1] * cj.viewDirWorld[1] +
          ci.viewDirWorld[2] * cj.viewDirWorld[2];
      if (vDot < MIN_VIEW_DOT) continue;
      if (!aabbOverlaps(ci.aabbMin, ci.aabbMax, cj.aabbMin, cj.aabbMax, AABB_PAD_M)) continue;
      if (translationDeltaM(ci.anchorPose, cj.anchorPose) > maxCamDistM) continue;
      const double score = static_cast<double>(j - i) * (0.5 + 0.5 * vDot);
      cands.push_back(CandidatePair{i, j, score});
    }
  }

  std::stable_sort(cands.begin(), cands.end(), [](const CandidatePair &a, const CandidatePair &b) {
    return a.score > b.score;
  });
  if (static_cast<int>(cands.size()) <= MAX_ICP_CANDIDATES) return cands;

  std::vector<CandidatePair> picked;
  picked.reserve(MAX_ICP_CANDIDATES);
  std::vector<CandidatePair> deferred;
  std::vector<int> countI(static_cast<size_t>(nChunks), 0);
  std::vector<int> countJ(static_cast<size_t>(nChunks), 0);
  for (const CandidatePair &c : cands) {
    if (static_cast<int>(picked.size()) >= MAX_ICP_CANDIDATES) break;
    if (countJ[static_cast<size_t>(c.j)] < 3 && countI[static_cast<size_t>(c.i)] < 4) {
      picked.push_back(c);
      countI[static_cast<size_t>(c.i)]++;
      countJ[static_cast<size_t>(c.j)]++;
    } else {
      deferred.push_back(c);
    }
  }
  for (const CandidatePair &c : deferred) {
    if (static_cast<int>(picked.size()) >= MAX_ICP_CANDIDATES) break;
    picked.push_back(c);
  }
  return picked;
}

GeometryCheck verifyConvergedGeometryRaw(
    const FlatSpatialSurface &target,
    const std::vector<float> &pts,
    const std::vector<float> &nrm,
    const RigidPose &initPose,
    const RigidPose &srcPose,
    double maxCorrDistM) {
  const int n = static_cast<int>(pts.size() / 3u);
  int matched = 0;
  int normalChecked = 0;
  int normalCompatible = 0;
  double mxx = 0.0, mxy = 0.0, mxz = 0.0;
  double myy = 0.0, myz = 0.0, mzz = 0.0;
  int normAccumCount = 0;
  double dcx = 0.0, dcy = 0.0, dcz = 0.0;

  for (int i = 0; i < n; ++i) {
    const size_t o = static_cast<size_t>(i) * 3u;
    const double lx = static_cast<double>(pts[o]);
    const double ly = static_cast<double>(pts[o + 1u]);
    const double lz = static_cast<double>(pts[o + 2u]);
    double wx, wy, wz;
    cameraToWorld(srcPose, lx, ly, lz, wx, wy, wz);
    const int tid = target.findNearest(wx, wy, wz, maxCorrDistM);
    if (tid < 0) continue;
    matched++;
    if (target.hasNormal(tid)) {
      double w0x, w0y, w0z;
      cameraToWorld(initPose, lx, ly, lz, w0x, w0y, w0z);
      dcx += wx - w0x;
      dcy += wy - w0y;
      dcz += wz - w0z;
      const double tnx = target.normalX(tid);
      const double tny = target.normalY(tid);
      const double tnz = target.normalZ(tid);
      if (o + 2u < nrm.size()) {
        const double lnx = static_cast<double>(nrm[o]);
        const double lny = static_cast<double>(nrm[o + 1u]);
        const double lnz = static_cast<double>(nrm[o + 2u]);
        if (lnx * lnx + lny * lny + lnz * lnz > 0.5) {
          const double snx = srcPose.r[0] * lnx + srcPose.r[3] * lny + srcPose.r[6] * lnz;
          const double sny = srcPose.r[1] * lnx + srcPose.r[4] * lny + srcPose.r[7] * lnz;
          const double snz = srcPose.r[2] * lnx + srcPose.r[5] * lny + srcPose.r[8] * lnz;
          normalChecked++;
          if (snx * tnx + sny * tny + snz * tnz >= MIN_NORMAL_COMPAT_DOT) {
            normalCompatible++;
          }
        }
      }
      mxx += tnx * tnx; mxy += tnx * tny; mxz += tnx * tnz;
      myy += tny * tny; myz += tny * tnz; mzz += tnz * tnz;
      normAccumCount++;
    }
  }

  if (matched < LOOP_ICP_CONFIG.minInliers) return GeometryCheck{false, 0.0, 0.0};
  if (normalChecked < 15) return GeometryCheck{false, 0.0, 0.0};
  const double compatFrac = static_cast<double>(normalCompatible) / static_cast<double>(normalChecked);
  if (compatFrac < MIN_NORMAL_COMPAT_FRAC) return GeometryCheck{false, compatFrac, 0.0};
  if (normAccumCount < 20) return GeometryCheck{false, compatFrac, 0.0};

  double vals[3], vecs[9];
  jacobiEigen3x3(mxx, mxy, mxz, myy, myz, mzz, vals, vecs);
  std::sort(vals, vals + 3);
  const double ratio = (vals[2] > 1e-9) ? (vals[0] / vals[2]) : 0.0;
  if (ratio < MIN_NORMAL_DIVERSITY_RATIO) {
    return GeometryCheck{false, compatFrac, ratio};
  }

  const double invN = 1.0 / static_cast<double>(normAccumCount);
  const double sx = dcx * invN;
  const double sy = dcy * invN;
  const double sz = dcz * invN;
  const double shiftM = std::sqrt(sx * sx + sy * sy + sz * sz);
  if (shiftM > 0.015) {
    const double ux = sx / shiftM;
    const double uy = sy / shiftM;
    const double uz = sz / shiftM;
    const double motionSupport = (
        ux * (mxx * ux + mxy * uy + mxz * uz) +
        uy * (mxy * ux + myy * uy + myz * uz) +
        uz * (mxz * ux + myz * uy + mzz * uz)) * invN;
    if (motionSupport < 0.08) {
      return GeometryCheck{false, compatFrac, ratio};
    }
  }
  return GeometryCheck{true, compatFrac, ratio};
}

std::vector<LoopEdge> filterConsistentLoopEdges(const std::vector<LoopEdge> &edges) {
  if (edges.size() < 3u) return edges;
  std::vector<double> transSorted(edges.size());
  std::vector<double> rotSorted(edges.size());
  for (size_t i = 0; i < edges.size(); ++i) {
    transSorted[i] = edges[i].corrTransM;
    rotSorted[i] = edges[i].corrRotDeg;
  }
  const double medTrans = medianInPlace(transSorted);
  const double medRot = medianInPlace(rotSorted);
  const double maxTrans = std::max(0.020, medTrans * 3.0 + 0.015);
  const double maxRot = std::max(5.0, medRot * 3.0 + 4.0);

  std::vector<LoopEdge> out;
  out.reserve(edges.size());
  for (const LoopEdge &e : edges) {
    if (e.corrTransM <= maxTrans && e.corrRotDeg <= maxRot) {
      out.push_back(e);
    }
  }
  return out;
}

double evalGlobalLoopErrorMm(
    const std::vector<Chunk> &chunks,
    const std::vector<LoopEdge> &edges,
    const std::vector<RigidPose> &chunkPoses,
    ScopedThreadPool &pool) {
  if (edges.empty()) return std::numeric_limits<double>::quiet_NaN();

  std::vector<uint8_t> needSurf(chunks.size(), 0u);
  std::vector<int> surfIds;
  surfIds.reserve(chunks.size());
  for (const LoopEdge &e : edges) {
    if (needSurf[static_cast<size_t>(e.i)] == 0u) {
      needSurf[static_cast<size_t>(e.i)] = 1u;
      surfIds.push_back(e.i);
    }
  }

  std::vector<FlatSpatialSurface> surfaces(chunks.size());
  pool.forEach(static_cast<int>(surfIds.size()), [&](int k) {
    const int idx = surfIds[static_cast<size_t>(k)];
    const Chunk &c = chunks[static_cast<size_t>(idx)];
    const RigidPose &p = chunkPoses[static_cast<size_t>(idx)];
    const int n = c.pointCount();
    std::vector<float> wPts(static_cast<size_t>(n) * 3u);
    std::vector<float> wNrm(static_cast<size_t>(n) * 3u, 0.0f);
    for (int pt = 0; pt < n; ++pt) {
      const size_t o = static_cast<size_t>(pt) * 3u;
      double wx, wy, wz;
      cameraToWorld(
          p,
          static_cast<double>(c.localPts[o]),
          static_cast<double>(c.localPts[o + 1u]),
          static_cast<double>(c.localPts[o + 2u]),
          wx, wy, wz);
      wPts[o] = static_cast<float>(wx);
      wPts[o + 1u] = static_cast<float>(wy);
      wPts[o + 2u] = static_cast<float>(wz);
      const double lnx = static_cast<double>(c.localNormals[o]);
      const double lny = static_cast<double>(c.localNormals[o + 1u]);
      const double lnz = static_cast<double>(c.localNormals[o + 2u]);
      if (lnx * lnx + lny * lny + lnz * lnz > 0.5) {
        wNrm[o] = static_cast<float>(p.r[0] * lnx + p.r[3] * lny + p.r[6] * lnz);
        wNrm[o + 1u] = static_cast<float>(p.r[1] * lnx + p.r[4] * lny + p.r[7] * lnz);
        wNrm[o + 2u] = static_cast<float>(p.r[2] * lnx + p.r[5] * lny + p.r[8] * lnz);
      }
    }
    surfaces[static_cast<size_t>(idx)].build(SURFACE_CELL_SIZE_M, wPts.data(), wPts.size(), wNrm.data(), wNrm.size());
  });

  std::vector<double> edgeErrors(edges.size(), std::numeric_limits<double>::quiet_NaN());
  pool.forEach(static_cast<int>(edges.size()), [&](int k) {
    const LoopEdge &e = edges[static_cast<size_t>(k)];
    std::vector<double> dists;
    edgeErrors[static_cast<size_t>(k)] = evalSurfaceErrorMm(
        surfaces[static_cast<size_t>(e.i)],
        chunks[static_cast<size_t>(e.j)].sourceLocalPts,
        chunkPoses[static_cast<size_t>(e.j)],
        EVAL_RADIUS_M,
        20,
        dists);
  });

  double sum = 0.0;
  int count = 0;
  for (double err : edgeErrors) {
    if (std::isfinite(err)) {
      sum += err;
      count++;
    }
  }
  return (count > 0) ? (sum / static_cast<double>(count)) : std::numeric_limits<double>::quiet_NaN();
}

std::vector<RigidPose> interpolateRefinedPoses(
    const std::vector<FrameView> &frames,
    const std::vector<Chunk> &chunks,
    const std::vector<RigidPose> &solvedChunkPoses) {
  const size_t nChunks = chunks.size();
  std::vector<RigidPose> deltas(nChunks);
  std::vector<int> anchors(nChunks);
  for (size_t c = 0; c < nChunks; ++c) {
    deltas[c] = compose(invert(chunks[c].anchorPose), solvedChunkPoses[c]);
    anchors[c] = chunks[c].anchorIdx;
  }

  const int nFrames = static_cast<int>(frames.size());
  std::vector<RigidPose> out(static_cast<size_t>(nFrames));
  size_t seg = 0u;
  for (int fi = 0; fi < nFrames; ++fi) {
    while (seg + 1u < nChunks - 1u && fi > anchors[seg + 1u]) {
      seg++;
    }
    RigidPose dInterp;
    if (fi <= anchors[0]) {
      dInterp = deltas[0];
    } else if (fi >= anchors[nChunks - 1u]) {
      dInterp = deltas[nChunks - 1u];
    } else {
      const int a0 = anchors[seg];
      const int a1 = anchors[seg + 1u];
      const double alpha = (a1 > a0)
          ? std::clamp(static_cast<double>(fi - a0) / static_cast<double>(a1 - a0), 0.0, 1.0)
          : 0.0;
      dInterp = interpSe3(deltas[seg], deltas[seg + 1u], alpha);
    }
    out[static_cast<size_t>(fi)] = compose(frames[static_cast<size_t>(fi)].pose, dInterp);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Top-Level Two-Stage Refinement Pipeline
// ---------------------------------------------------------------------------

struct LoopCloseOutput {
  std::vector<RigidPose> refinedPoses;
  int chunkCount = 0;
  int loopEdgesAccepted = 0;
  double initialLoopErrorMm = 0.0;
  double finalLoopErrorMm = 0.0;
  double maxPoseShiftMm = 0.0;
  double maxPoseShiftDeg = 0.0;
  int localStripsAligned = 0;
  int vioJumpsRepaired = 0;
};

bool refineLaserSweepTrajectory(
    const std::vector<FrameView> &frames,
    LoopCloseOutput &out) {
  if (static_cast<int>(frames.size()) < MIN_TOTAL_FRAMES) return false;

  ScopedThreadPool pool(4u);

  const std::optional<LocalStageResult> localRes = alignLocalStrips(frames, pool);
  const std::vector<FrameView> &workFrames = localRes.has_value() ? localRes->frames : frames;

  const std::vector<Chunk> chunks = buildChunks(workFrames, pool);
  auto emitLocalOnly = [&]() -> bool {
    if (!localRes.has_value()) return false;
    out.refinedPoses.resize(localRes->frames.size());
    for (size_t i = 0; i < localRes->frames.size(); ++i) {
      out.refinedPoses[i] = localRes->frames[i].pose;
    }
    out.chunkCount = static_cast<int>(chunks.size());
    out.loopEdgesAccepted = 0;
    out.initialLoopErrorMm = localRes->beforeErrMm;
    out.finalLoopErrorMm = localRes->afterErrMm;
    out.maxPoseShiftMm = localRes->maxShiftMm;
    out.maxPoseShiftDeg = localRes->maxShiftDeg;
    out.localStripsAligned = localRes->alignedStrips;
    out.vioJumpsRepaired = localRes->jumpsRepaired;
    return true;
  };

  if (static_cast<int>(chunks.size()) < MIN_CHUNKS) {
    return emitLocalOnly();
  }

  const double objectSpanM = computeObjectSpanM(chunks);
  const std::vector<CandidatePair> candidates = findCandidatePairs(chunks, objectSpanM);
  if (candidates.empty()) {
    return emitLocalOnly();
  }

  // Pre-build read-only target spatial surfaces for all distinct cand.i chunks in parallel.
  std::vector<uint8_t> needTarget(chunks.size(), 0u);
  std::vector<int> targetIds;
  targetIds.reserve(chunks.size());
  for (const CandidatePair &cand : candidates) {
    if (needTarget[static_cast<size_t>(cand.i)] == 0u) {
      needTarget[static_cast<size_t>(cand.i)] = 1u;
      targetIds.push_back(cand.i);
    }
  }
  std::vector<FlatSpatialSurface> surfaces(chunks.size());
  pool.forEach(static_cast<int>(targetIds.size()), [&](int k) {
    const int idx = targetIds[static_cast<size_t>(k)];
    const Chunk &c = chunks[static_cast<size_t>(idx)];
    surfaces[static_cast<size_t>(idx)].build(
        SURFACE_CELL_SIZE_M,
        c.worldPts.data(), c.worldPts.size(),
        c.worldNormals.data(), c.worldNormals.size());
  });

  // Evaluate all candidate loop pairs in parallel while collecting accepted edges deterministically.
  std::vector<std::optional<LoopEdge>> candEdges(candidates.size());
  pool.forEach(static_cast<int>(candidates.size()), [&](int k) {
    const CandidatePair &cand = candidates[static_cast<size_t>(k)];
    const Chunk &ci = chunks[static_cast<size_t>(cand.i)];
    const Chunk &cj = chunks[static_cast<size_t>(cand.j)];
    const FlatSpatialSurface &targetSurface = surfaces[static_cast<size_t>(cand.i)];

    const IcpResult res = alignLaserIcp(
        targetSurface,
        cj.sourceLocalPts,
        cj.anchorPose,
        LOOP_ICP_CONFIG,
        &cj.sourceLocalNormals);
    if (!res.accepted) return;

    const GeometryCheck check = verifyConvergedGeometryRaw(
        targetSurface,
        cj.sourceLocalPts,
        cj.sourceLocalNormals,
        cj.anchorPose,
        res.refinedPose,
        LOOP_ICP_CONFIG.maxCorrDistM);
    if (!check.valid) return;

    std::vector<double> scratchDists;
    const double beforeMm = evalSurfaceErrorMm(
        targetSurface, cj.sourceLocalPts, cj.anchorPose, EVAL_RADIUS_M, 20, scratchDists);
    const double afterMm = evalSurfaceErrorMm(
        targetSurface, cj.sourceLocalPts, res.refinedPose, EVAL_RADIUS_M, 20, scratchDists);
    if (!std::isfinite(afterMm) || afterMm > LOOP_ICP_CONFIG.maxMedianResidualMm) return;
    if (std::isfinite(beforeMm) && afterMm > beforeMm * 0.96 && afterMm > 1.8) return;

    const RigidPose rel = compose(res.refinedPose, invert(ci.anchorPose));
    const double divFactor = std::clamp(check.diversityRatio / 0.25, 0.35, 1.0);
    const double quality = (1.0 + 2.5 * res.overlapFraction) * divFactor / std::max(0.8, afterMm);
    const double weight = std::clamp(quality, 0.8, 3.5);
    candEdges[static_cast<size_t>(k)] = LoopEdge{
        cand.i, cand.j, rel, weight, res.correctionTranslationM, res.correctionRotationDeg, afterMm};
  });

  std::vector<LoopEdge> acceptedEdges;
  acceptedEdges.reserve(candidates.size());
  for (const auto &optEdge : candEdges) {
    if (optEdge.has_value()) acceptedEdges.push_back(*optEdge);
  }

  const std::vector<LoopEdge> consistentEdges = filterConsistentLoopEdges(acceptedEdges);
  if (consistentEdges.empty()) {
    return emitLocalOnly();
  }

  std::vector<RigidPose> initialChunkPoses(chunks.size());
  for (size_t c = 0; c < chunks.size(); ++c) {
    initialChunkPoses[c] = chunks[c].anchorPose;
  }

  std::vector<PoseGraphEdge> graphEdges;
  graphEdges.reserve(chunks.size() + consistentEdges.size());
  for (size_t c = 0; c + 1u < chunks.size(); ++c) {
    const RigidPose rel = compose(chunks[c + 1u].anchorPose, invert(chunks[c].anchorPose));
    graphEdges.push_back(PoseGraphEdge{static_cast<int>(c), static_cast<int>(c + 1u), rel, 1.0});
  }
  for (const LoopEdge &e : consistentEdges) {
    graphEdges.push_back(PoseGraphEdge{e.i, e.j, e.rel, e.weight});
  }

  const std::vector<RigidPose> solvedChunkPoses = optimizePatchPoseGraph(initialChunkPoses, graphEdges, 14);
  if (solvedChunkPoses.size() != chunks.size()) {
    return emitLocalOnly();
  }

  double maxShiftMm = localRes.has_value() ? localRes->maxShiftMm : 0.0;
  double maxShiftDeg = localRes.has_value() ? localRes->maxShiftDeg : 0.0;
  for (size_t c = 0; c < chunks.size(); ++c) {
    const RigidPose &p = solvedChunkPoses[c];
    if (!isPoseFinite(p)) return emitLocalOnly();
    const double dm = translationDeltaM(initialChunkPoses[c], p) * 1000.0;
    const double dr = rotationDeltaDeg(initialChunkPoses[c], p);
    if (dm > maxShiftMm) maxShiftMm = dm;
    if (dr > maxShiftDeg) maxShiftDeg = dr;
  }
  for (size_t c = 0; c + 1u < chunks.size(); ++c) {
    const RigidPose relOrig = compose(initialChunkPoses[c + 1u], invert(initialChunkPoses[c]));
    const RigidPose relNew = compose(solvedChunkPoses[c + 1u], invert(solvedChunkPoses[c]));
    const double stepShiftM = translationDeltaM(relOrig, relNew);
    const double stepShiftDeg = rotationDeltaDeg(relOrig, relNew);
    if (stepShiftM > MAX_ODOM_STEP_SHIFT_M || stepShiftDeg > MAX_ODOM_STEP_SHIFT_DEG) {
      return emitLocalOnly();
    }
  }

  const double beforeErr = evalGlobalLoopErrorMm(chunks, consistentEdges, initialChunkPoses, pool);
  const double afterErr = evalGlobalLoopErrorMm(chunks, consistentEdges, solvedChunkPoses, pool);
  if (!std::isfinite(beforeErr) || !std::isfinite(afterErr)) {
    return emitLocalOnly();
  }
  if (afterErr >= beforeErr - 0.10) {
    return emitLocalOnly();
  }

  double rawBeforeErr = std::numeric_limits<double>::quiet_NaN();
  if (localRes.has_value()) {
    std::vector<RigidPose> rawChunkPoses(chunks.size());
    for (size_t c = 0; c < chunks.size(); ++c) {
      rawChunkPoses[c] = frames[static_cast<size_t>(chunks[c].anchorIdx)].pose;
    }
    rawBeforeErr = evalGlobalLoopErrorMm(chunks, consistentEdges, rawChunkPoses, pool);
  }
  const double reportedBeforeErr = std::isfinite(rawBeforeErr) ? std::max(beforeErr, rawBeforeErr) : beforeErr;

  out.refinedPoses = interpolateRefinedPoses(workFrames, chunks, solvedChunkPoses);
  out.chunkCount = static_cast<int>(chunks.size());
  out.loopEdgesAccepted = static_cast<int>(consistentEdges.size());
  out.initialLoopErrorMm = reportedBeforeErr;
  out.finalLoopErrorMm = afterErr;
  out.maxPoseShiftMm = maxShiftMm;
  out.maxPoseShiftDeg = maxShiftDeg;
  out.localStripsAligned = localRes.has_value() ? localRes->alignedStrips : 0;
  out.vioJumpsRepaired = localRes.has_value() ? localRes->jumpsRepaired : 0;
  return true;
}

}  // namespace laser_sweep_loop_closer

#ifndef LASER_SWEEP_LOOP_CLOSER_HOST_TEST

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLaserSweepLoopClose(
    JNIEnv *env,
    jclass /*clazz*/,
    jint frameCount,
    jdoubleArray poses12J,
    jdoubleArray timestampsSecJ,
    jfloatArray allPointsCamMJ,
    jintArray framePointOffsetsJ,
    jintArray framePointCountsJ,
    jdoubleArray outPoses12J,
    jintArray outStatsInt4J,
    jdoubleArray outStatsDouble4J) {
  using namespace laser_sweep_loop_closer;

  if (frameCount < MIN_TOTAL_FRAMES ||
      !poses12J || !timestampsSecJ || !allPointsCamMJ ||
      !framePointOffsetsJ || !framePointCountsJ ||
      !outPoses12J || !outStatsInt4J || !outStatsDouble4J) {
    return JNI_FALSE;
  }

  const jsize n = static_cast<jsize>(frameCount);
  const int64_t needPoseDoubles = static_cast<int64_t>(n) * 12LL;
  if (needPoseDoubles > static_cast<int64_t>(std::numeric_limits<jsize>::max())) {
    return JNI_FALSE;
  }
  const jsize poseLen = static_cast<jsize>(needPoseDoubles);

  if (env->GetArrayLength(poses12J) < poseLen ||
      env->GetArrayLength(timestampsSecJ) < n ||
      env->GetArrayLength(framePointOffsetsJ) < n ||
      env->GetArrayLength(framePointCountsJ) < n ||
      env->GetArrayLength(outPoses12J) < poseLen ||
      env->GetArrayLength(outStatsInt4J) < 4 ||
      env->GetArrayLength(outStatsDouble4J) < 4) {
    return JNI_FALSE;
  }

  const jsize allFloatsLen = env->GetArrayLength(allPointsCamMJ);
  if (allFloatsLen < 0) return JNI_FALSE;

  std::vector<double> poses12(static_cast<size_t>(poseLen));
  std::vector<double> timestampsSec(static_cast<size_t>(n));
  std::vector<jint> offsets(static_cast<size_t>(n));
  std::vector<jint> counts(static_cast<size_t>(n));
  std::vector<float> allPoints(static_cast<size_t>(allFloatsLen));

  env->GetDoubleArrayRegion(poses12J, 0, poseLen, poses12.data());
  env->GetDoubleArrayRegion(timestampsSecJ, 0, n, timestampsSec.data());
  env->GetIntArrayRegion(framePointOffsetsJ, 0, n, offsets.data());
  env->GetIntArrayRegion(framePointCountsJ, 0, n, counts.data());
  if (allFloatsLen > 0) {
    env->GetFloatArrayRegion(allPointsCamMJ, 0, allFloatsLen, allPoints.data());
  }
  if (env->ExceptionCheck()) return JNI_FALSE;

  std::vector<FrameView> frames(static_cast<size_t>(n));
  for (jsize i = 0; i < n; ++i) {
    const int64_t ptOff = static_cast<int64_t>(offsets[static_cast<size_t>(i)]);
    const int64_t ptCnt = static_cast<int64_t>(counts[static_cast<size_t>(i)]);
    if (ptOff < 0 || ptCnt < 0 || (ptOff + ptCnt) * 3LL > static_cast<int64_t>(allFloatsLen)) {
      return JNI_FALSE;
    }
    FrameView &fv = frames[static_cast<size_t>(i)];
    const double *pSrc = &poses12[static_cast<size_t>(i) * 12u];
    std::memcpy(fv.pose.r, pSrc, 9u * sizeof(double));
    std::memcpy(fv.pose.t, pSrc + 9u, 3u * sizeof(double));
    fv.ptsCamM = (ptCnt > 0 && !allPoints.empty()) ? &allPoints[static_cast<size_t>(ptOff * 3LL)] : nullptr;
    fv.ptCount = static_cast<int>(ptCnt);
    fv.timestampSec = timestampsSec[static_cast<size_t>(i)];
  }

  LoopCloseOutput result;
  if (!refineLaserSweepTrajectory(frames, result) ||
      static_cast<jsize>(result.refinedPoses.size()) != n) {
    return JNI_FALSE;
  }

  std::vector<double> outPoses12(static_cast<size_t>(poseLen));
  for (jsize i = 0; i < n; ++i) {
    const RigidPose &rp = result.refinedPoses[static_cast<size_t>(i)];
    double *dst = &outPoses12[static_cast<size_t>(i) * 12u];
    std::memcpy(dst, rp.r, 9u * sizeof(double));
    std::memcpy(dst + 9u, rp.t, 3u * sizeof(double));
  }

  const jint statsInt4[4] = {
      static_cast<jint>(result.chunkCount),
      static_cast<jint>(result.loopEdgesAccepted),
      static_cast<jint>(result.localStripsAligned),
      static_cast<jint>(result.vioJumpsRepaired),
  };
  const jdouble statsDouble4[4] = {
      static_cast<jdouble>(result.initialLoopErrorMm),
      static_cast<jdouble>(result.finalLoopErrorMm),
      static_cast<jdouble>(result.maxPoseShiftMm),
      static_cast<jdouble>(result.maxPoseShiftDeg),
  };

  env->SetDoubleArrayRegion(outPoses12J, 0, poseLen, outPoses12.data());
  env->SetIntArrayRegion(outStatsInt4J, 0, 4, statsInt4);
  env->SetDoubleArrayRegion(outStatsDouble4J, 0, 4, statsDouble4);
  return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
}

#endif  // LASER_SWEEP_LOOP_CLOSER_HOST_TEST
