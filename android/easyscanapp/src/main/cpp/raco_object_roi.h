#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace supervins {

/// World-space oriented 3D Scan Box (displayed VIO world coordinates, Z-up).
struct ObjectBox3D {
  double wx = 0.0;
  double wy = 0.0;
  double wz = 0.0;
  double hx = 0.0;
  double hy = 0.0;
  double hz = 0.0;
  double yaw = 0.0;
  double cosYaw = 1.0;
  double sinYaw = 0.0;
  bool active = false;

  /// True if 3D point `(x, y, z)` in displayed VIO world coordinates lies inside the
  /// oriented 3D Scan Box expanded by `marginM` metres on each face.
  inline bool containsWorld3D(double x, double y, double z, double marginM = 0.015) const {
    if (!active) return false;
    const double dz = z - wz;
    if (std::fabs(dz) > hz + marginM) return false;
    const double dx = x - wx;
    const double dy = y - wy;
    const double lx = cosYaw * dx + sinYaw * dy;
    const double ly = -sinYaw * dx + cosYaw * dy;
    return std::fabs(lx) <= hx + marginM && std::fabs(ly) <= hy + marginM;
  }
};

/// Projected 2D silhouette (tight convex hull polygon + AABB) of the 3D Scan Box
/// (or legacy 2D tracking ROI) in canonical 640x480 VIO cam0 pixels.
struct ObjectRoi2D {
  static constexpr int kMaxPolyVerts = 12;

  float x0 = 0.0f;
  float y0 = 0.0f;
  float x1 = 0.0f;
  float y1 = 0.0f;
  float quota = 0.70f;
  float polyArea = 0.0f;
  float polyX[kMaxPolyVerts] = {};
  float polyY[kMaxPolyVerts] = {};
  int polyN = 0;
  bool active = false;
  bool userExplicit = false;
  bool is3DBox = false;

  bool validForQuota(float frameW = 640.0f, float frameH = 480.0f) const {
    if (!active) return false;
    const float w = x1 - x0;
    const float h = y1 - y0;
    if (w < 12.0f || h < 12.0f) return false;
    const float area = (polyN >= 3 && polyArea > 1.0f) ? polyArea : (w * h);
    const float maxAreaFrac = (userExplicit || is3DBox) ? 0.96f : 0.85f;
    if (area >= maxAreaFrac * frameW * frameH) return false;
    return true;
  }

  inline bool contains(float x, float y) const {
    if (!active || x < x0 || x > x1 || y < y0 || y > y1) return false;
    if (polyN >= 3) {
      // Exact point-in-CCW-convex-polygon test (~6-8 FMA ops, rejects bloated AABB corners).
      for (int i = 0; i < polyN; ++i) {
        const int j = (i + 1 < polyN) ? (i + 1) : 0;
        const float ex = polyX[j] - polyX[i];
        const float ey = polyY[j] - polyY[i];
        const float cross = ex * (y - polyY[i]) - ey * (x - polyX[i]);
        if (cross < -1e-2f) return false;
      }
    }
    return true;
  }
};

/// Computes the CCW 2D convex hull of `inPts` (Andrew's monotone chain), optionally expands each
/// vertex outward from the centroid by `padPx`, clamps to `[0, maxW-1] x [0, maxH-1]`, and writes
/// up to `ObjectRoi2D::kMaxPolyVerts` vertices. Returns vertex count (0 if degenerate).
inline int buildConvexHullCCW(
    const float* inX,
    const float* inY,
    int inN,
    float padPx,
    float maxW,
    float maxH,
    float* outX,
    float* outY) {
  if (!inX || !inY || !outX || !outY || inN < 3) return 0;
  struct Pt { float x, y; };
  std::vector<Pt> pts;
  pts.reserve((size_t)inN);
  for (int i = 0; i < inN; ++i) {
    if (std::isfinite(inX[i]) && std::isfinite(inY[i])) {
      pts.push_back({inX[i], inY[i]});
    }
  }
  if (pts.size() < 3) return 0;

  std::sort(pts.begin(), pts.end(), [](const Pt& a, const Pt& b) {
    return (a.x != b.x) ? (a.x < b.x) : (a.y < b.y);
  });
  // Deduplicate nearly identical vertices.
  std::vector<Pt> uniq;
  uniq.reserve(pts.size());
  for (const auto& p : pts) {
    if (!uniq.empty() && std::fabs(p.x - uniq.back().x) < 1e-3f && std::fabs(p.y - uniq.back().y) < 1e-3f) {
      continue;
    }
    uniq.push_back(p);
  }
  if (uniq.size() < 3) return 0;

  auto cross2 = [](const Pt& o, const Pt& a, const Pt& b) -> float {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  };

  std::vector<Pt> hull;
  hull.reserve(uniq.size() * 2);
  for (const auto& p : uniq) {
    while (hull.size() >= 2 && cross2(hull[hull.size() - 2], hull.back(), p) <= 0.0f) {
      hull.pop_back();
    }
    hull.push_back(p);
  }
  const size_t lowerSz = hull.size();
  for (int i = (int)uniq.size() - 2; i >= 0; --i) {
    const auto& p = uniq[(size_t)i];
    while (hull.size() > lowerSz && cross2(hull[hull.size() - 2], hull.back(), p) <= 0.0f) {
      hull.pop_back();
    }
    hull.push_back(p);
  }
  if (!hull.empty()) hull.pop_back();  // remove duplicated start point
  if (hull.size() < 3) return 0;

  // Small outward radial expansion around centroid (tight sub-pixel margin), then exact
  // Sutherland-Hodgman clip against [0, maxW-1] x [0, maxH-1] so boxes extending past the
  // frame edge keep their exact silhouette slopes without corner distortion.
  if (padPx > 0.0f) {
    float cx = 0.0f, cy = 0.0f;
    for (const auto& p : hull) { cx += p.x; cy += p.y; }
    cx /= (float)hull.size();
    cy /= (float)hull.size();
    for (auto& p : hull) {
      const float dx = p.x - cx;
      const float dy = p.y - cy;
      const float len = std::hypot(dx, dy);
      if (len > 1e-3f) {
        p.x += (dx / len) * padPx;
        p.y += (dy / len) * padPx;
      }
    }
  }

  const float clipXMax = std::max(1.0f, maxW - 1.0f);
  const float clipYMax = std::max(1.0f, maxH - 1.0f);
  auto clipHalfPlane = [](const std::vector<Pt>& poly, auto inside, auto intersect) {
    std::vector<Pt> out;
    if (poly.empty()) return out;
    out.reserve(poly.size() + 2);
    Pt prev = poly.back();
    bool prevIn = inside(prev);
    for (const auto& cur : poly) {
      const bool curIn = inside(cur);
      if (curIn) {
        if (!prevIn) out.push_back(intersect(prev, cur));
        out.push_back(cur);
      } else if (prevIn) {
        out.push_back(intersect(prev, cur));
      }
      prev = cur;
      prevIn = curIn;
    }
    return out;
  };
  hull = clipHalfPlane(hull,
      [](const Pt& p) { return p.x >= 0.0f; },
      [](const Pt& a, const Pt& b) {
        const float t = (0.0f - a.x) / (b.x - a.x);
        return Pt{0.0f, a.y + t * (b.y - a.y)};
      });
  hull = clipHalfPlane(hull,
      [clipXMax](const Pt& p) { return p.x <= clipXMax; },
      [clipXMax](const Pt& a, const Pt& b) {
        const float t = (clipXMax - a.x) / (b.x - a.x);
        return Pt{clipXMax, a.y + t * (b.y - a.y)};
      });
  hull = clipHalfPlane(hull,
      [](const Pt& p) { return p.y >= 0.0f; },
      [](const Pt& a, const Pt& b) {
        const float t = (0.0f - a.y) / (b.y - a.y);
        return Pt{a.x + t * (b.x - a.x), 0.0f};
      });
  hull = clipHalfPlane(hull,
      [clipYMax](const Pt& p) { return p.y <= clipYMax; },
      [clipYMax](const Pt& a, const Pt& b) {
        const float t = (clipYMax - a.y) / (b.y - a.y);
        return Pt{a.x + t * (b.x - a.x), clipYMax};
      });
  // Drop near-duplicate consecutive vertices produced at corners.
  {
    std::vector<Pt> cleaned;
    cleaned.reserve(hull.size());
    for (const auto& p : hull) {
      if (!cleaned.empty() &&
          std::fabs(p.x - cleaned.back().x) < 1e-2f &&
          std::fabs(p.y - cleaned.back().y) < 1e-2f) {
        continue;
      }
      cleaned.push_back(p);
    }
    if (cleaned.size() >= 2 &&
        std::fabs(cleaned.front().x - cleaned.back().x) < 1e-2f &&
        std::fabs(cleaned.front().y - cleaned.back().y) < 1e-2f) {
      cleaned.pop_back();
    }
    hull.swap(cleaned);
  }
  if (hull.size() < 3) return 0;

  // If > kMaxPolyVerts (rare after near-plane + border clipping), subsample uniformly keeping CCW order.
  const int outN = std::min<int>((int)hull.size(), ObjectRoi2D::kMaxPolyVerts);
  if ((int)hull.size() <= ObjectRoi2D::kMaxPolyVerts) {
    for (int i = 0; i < outN; ++i) {
      outX[i] = hull[(size_t)i].x;
      outY[i] = hull[(size_t)i].y;
    }
  } else {
    for (int i = 0; i < outN; ++i) {
      const size_t idx = (size_t)((i * (int)hull.size()) / outN);
      outX[i] = hull[idx].x;
      outY[i] = hull[idx].y;
    }
  }
  return outN;
}

/// Torn-free lock-free-reader seqlock store for `ObjectRoi2D` (zero mutex on RaCo/Frontend hot path;
/// writers are serialized by `write_mtx` so concurrent UI / vio-vis updates can never tear seq parity).
struct ObjectRoiSeqlock {
  std::atomic<uint32_t> seq{0};
  ObjectRoi2D data{};
  mutable std::mutex write_mtx;

  void write(const ObjectRoi2D& v) {
    std::lock_guard<std::mutex> wlk(write_mtx);
    uint32_t s = seq.load(std::memory_order_relaxed);
    seq.store(s + 1, std::memory_order_release);  // odd = write in progress
    std::atomic_thread_fence(std::memory_order_acq_rel);
    data = v;
    std::atomic_thread_fence(std::memory_order_release);
    seq.store(s + 2, std::memory_order_release);  // even = stable
  }

  ObjectRoi2D read() const {
    ObjectRoi2D out{};
    for (int attempt = 0; attempt < 16; ++attempt) {
      const uint32_t s1 = seq.load(std::memory_order_acquire);
      if (s1 & 1u) continue;
      out = data;
      std::atomic_thread_fence(std::memory_order_acquire);
      const uint32_t s2 = seq.load(std::memory_order_acquire);
      if (s1 == s2) return out;
    }
    return ObjectRoi2D{};
  }
};

struct ObjectBox3DSeqlock {
  std::atomic<uint32_t> seq{0};
  ObjectBox3D data{};
  mutable std::mutex write_mtx;

  void write(const ObjectBox3D& v) {
    std::lock_guard<std::mutex> wlk(write_mtx);
    uint32_t s = seq.load(std::memory_order_relaxed);
    seq.store(s + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_acq_rel);
    data = v;
    std::atomic_thread_fence(std::memory_order_release);
    seq.store(s + 2, std::memory_order_release);
  }

  ObjectBox3D read() const {
    ObjectBox3D out{};
    for (int attempt = 0; attempt < 16; ++attempt) {
      const uint32_t s1 = seq.load(std::memory_order_acquire);
      if (s1 & 1u) continue;
      out = data;
      std::atomic_thread_fence(std::memory_order_acquire);
      const uint32_t s2 = seq.load(std::memory_order_acquire);
      if (s1 == s2) return out;
    }
    return ObjectBox3D{};
  }
};

inline ObjectRoiSeqlock& globalObjectRoiStore() {
  static ObjectRoiSeqlock s;
  return s;
}

inline ObjectRoiSeqlock& globalUserTrackRoiStore() {
  static ObjectRoiSeqlock s;
  return s;
}

inline ObjectBox3DSeqlock& globalObjectBox3DStore() {
  static ObjectBox3DSeqlock s;
  return s;
}

inline void setGlobalObjectBox3D(
    double wx, double wy, double wz,
    double hx, double hy, double hz,
    double yawRad, bool active) {
  ObjectBox3D b{};
  if (active && std::isfinite(wx) && std::isfinite(wy) && std::isfinite(wz) &&
      std::isfinite(hx) && std::isfinite(hy) && std::isfinite(hz) &&
      std::isfinite(yawRad) && hx > 1e-4 && hy > 1e-4 && hz > 1e-4) {
    b.wx = wx; b.wy = wy; b.wz = wz;
    b.hx = hx; b.hy = hy; b.hz = hz;
    b.yaw = yawRad;
    b.cosYaw = std::cos(yawRad);
    b.sinYaw = std::sin(yawRad);
    b.active = true;
  }
  globalObjectBox3DStore().write(b);
}

inline ObjectBox3D getGlobalObjectBox3D() {
  return globalObjectBox3DStore().read();
}

inline bool isGlobalObjectBox3DActive() {
  return globalObjectBox3DStore().read().active;
}

inline void setObjectRoiPoly640(
    const float* polyX,
    const float* polyY,
    int polyN,
    float quotaFrac,
    bool userExplicit,
    bool is3DBox,
    bool active) {
  ObjectRoi2D r{};
  if (!active || !polyX || !polyY || polyN < 3) {
    globalObjectRoiStore().write(r);
    return;
  }
  const int n = std::min(polyN, ObjectRoi2D::kMaxPolyVerts);
  float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
  double area2 = 0.0;
  for (int i = 0; i < n; ++i) {
    const float x = polyX[i];
    const float y = polyY[i];
    if (!std::isfinite(x) || !std::isfinite(y)) {
      globalObjectRoiStore().write(ObjectRoi2D{});
      return;
    }
    r.polyX[i] = x;
    r.polyY[i] = y;
    minX = std::min(minX, x);
    minY = std::min(minY, y);
    maxX = std::max(maxX, x);
    maxY = std::max(maxY, y);
    const int j = (i + 1 < n) ? (i + 1) : 0;
    area2 += (double)x * (double)polyY[j] - (double)polyX[j] * (double)y;
  }
  if (area2 < 0.0) {
    // Flip CW -> CCW so contains() cross-product test is strictly positive inside.
    std::reverse(r.polyX, r.polyX + n);
    std::reverse(r.polyY, r.polyY + n);
    area2 = -area2;
  }
  if (maxX - minX < 12.0f || maxY - minY < 12.0f || area2 < 200.0) {
    globalObjectRoiStore().write(ObjectRoi2D{});
    return;
  }
  r.x0 = minX;
  r.y0 = minY;
  r.x1 = maxX;
  r.y1 = maxY;
  r.polyN = n;
  r.polyArea = (float)(0.5 * area2);
  r.quota = std::isfinite(quotaFrac) ? std::clamp(quotaFrac, 0.10f, 0.95f) : 0.70f;
  r.userExplicit = userExplicit;
  r.is3DBox = is3DBox;
  r.active = true;
  globalObjectRoiStore().write(r);
}

inline void setObjectRoi640(
    float x0, float y0, float x1, float y1, bool active,
    float quotaFrac = 0.70f, bool userExplicit = false, bool is3DBox = false) {
  ObjectRoi2D r{};
  if (active && std::isfinite(x0) && std::isfinite(y0) && std::isfinite(x1) && std::isfinite(y1) &&
      x1 - x0 >= 12.0f && y1 - y0 >= 12.0f) {
    r.x0 = x0;
    r.y0 = y0;
    r.x1 = x1;
    r.y1 = y1;
    r.polyN = 0;
    r.polyArea = (x1 - x0) * (y1 - y0);
    r.quota = std::isfinite(quotaFrac) ? std::clamp(quotaFrac, 0.10f, 0.95f) : 0.70f;
    r.userExplicit = userExplicit;
    r.is3DBox = is3DBox;
    r.active = true;
  }
  globalObjectRoiStore().write(r);
}

inline void setUserTrackRoi640(float x0, float y0, float x1, float y1, float quotaFrac, bool active) {
  ObjectRoi2D r{};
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
    r.is3DBox = false;
    r.active = true;
  }
  globalUserTrackRoiStore().write(r);
}

/// Returns the active object ROI in canonical 640x480 cam0 coordinates.
/// Priority: active 3D Scan Box convex hull > explicit legacy 2D user square.
inline ObjectRoi2D getObjectRoi640() {
  const ObjectRoi2D obj = globalObjectRoiStore().read();
  if (obj.active && obj.is3DBox) return obj;
  const ObjectRoi2D u = globalUserTrackRoiStore().read();
  if (u.active) return u;
  return obj;
}

/// Per-feature-id true 3D volume classification against the 3D Scan Box.
/// Status per `fid`: `+1` = confirmed inside 3D box, `-1` = confirmed outside 3D box (wall/table),
/// `0` = depth unknown (new 2D feature -> fall back to projected 2D convex hull until triangulated).
struct Track3DGateSnapshot {
  bool active = false;
  std::vector<std::pair<int, int8_t>> entries;  // sorted ascending by fid

  inline int8_t classify(int fid) const {
    if (!active || entries.empty()) return 0;
    auto it = std::lower_bound(
        entries.begin(), entries.end(), fid,
        [](const std::pair<int, int8_t>& p, int id) { return p.first < id; });
    if (it != entries.end() && it->first == fid) return it->second;
    return 0;
  }
};

struct Track3DGateStore {
  std::mutex mtx;
  bool active = false;
  std::vector<std::pair<int, int8_t>> backend_entries;  // authoritative multi-view Ceres 3D
  std::vector<std::pair<int, int8_t>> stereo_entries;   // immediate frame-1 Stereo PyrLK 3D
  std::vector<std::pair<int, int8_t>> merged;           // sorted ascending by fid

  void rebuildMergedLocked() {
    merged = backend_entries;
    if (!stereo_entries.empty()) {
      for (const auto& se : stereo_entries) {
        auto it = std::lower_bound(
            backend_entries.begin(), backend_entries.end(), se.first,
            [](const std::pair<int, int8_t>& p, int id) { return p.first < id; });
        if (it == backend_entries.end() || it->first != se.first) {
          merged.push_back(se);
        }
      }
      std::sort(merged.begin(), merged.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    }
  }
};

inline Track3DGateStore& globalTrack3DGateStore() {
  static Track3DGateStore s;
  return s;
}

inline void clearTrack3DGate() {
  auto& s = globalTrack3DGateStore();
  std::lock_guard<std::mutex> lk(s.mtx);
  s.active = false;
  s.backend_entries.clear();
  s.stereo_entries.clear();
  s.merged.clear();
}

inline void updateBackendTrack3DGate(std::vector<std::pair<int, int8_t>>&& entries, bool active) {
  auto& s = globalTrack3DGateStore();
  std::sort(entries.begin(), entries.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  std::lock_guard<std::mutex> lk(s.mtx);
  s.active = active;
  if (!active) {
    s.backend_entries.clear();
    s.stereo_entries.clear();
    s.merged.clear();
    return;
  }
  s.backend_entries = std::move(entries);
  s.rebuildMergedLocked();
}

inline void updateStereoTrack3DGate(std::vector<std::pair<int, int8_t>>&& entries, bool active) {
  auto& s = globalTrack3DGateStore();
  std::sort(entries.begin(), entries.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  std::lock_guard<std::mutex> lk(s.mtx);
  if (!active) {
    s.stereo_entries.clear();
    if (!s.active) s.merged.clear();
    return;
  }
  s.active = true;
  s.stereo_entries = std::move(entries);
  s.rebuildMergedLocked();
}

inline void snapshotTrack3DGate(Track3DGateSnapshot& out) {
  auto& s = globalTrack3DGateStore();
  std::lock_guard<std::mutex> lk(s.mtx);
  out.active = s.active;
  if (s.active) {
    out.entries = s.merged;
  } else {
    out.entries.clear();
  }
}

/// Minimum total VIO feature safety floor when an explicit 3D Scan Box / ROI gate is active
/// so zooming close onto a small 36 mm object never leaves 250+ feature slots empty and
/// destabilizes rotation.
inline constexpr int kMinTotalVioFeatures = 240;

/// Selects up to `cap` RaCo keypoints while reserving at least `quotaFrac` (e.g. 70%–95% for the
/// 3D Scan Box point gate) for crisp keypoints inside `roi` so high-contrast floors/walls cannot
/// starve the target region. Any unused quota returns cleanly to the global top-K pool so VIO
/// never loses tracking on blank/untextured surfaces.
///
/// Requires `KpT` fields: `x640`, `y640`, `rank`, `sxx`, `syy`.
template <typename KpT>
inline void selectTopKWithObjectRoi(
    std::vector<KpT>& kps,
    int cap,
    const ObjectRoi2D& roi,
    bool hasCov,
    float quotaFrac = 0.70f,
    int* outObjPicked = nullptr) {
  if (outObjPicked) *outObjPicked = 0;
  if (cap <= 0) {
    kps.clear();
    return;
  }
  if (kps.empty()) return;
  const float qClamped = std::clamp(quotaFrac, 0.10f, 0.95f);
  const bool explicitGate = roi.userExplicit || roi.is3DBox || qClamped >= 0.55f;
  if (!roi.validForQuota() || (!explicitGate && (int)kps.size() <= cap)) {
    if ((int)kps.size() > cap) {
      std::partial_sort(kps.begin(), kps.begin() + cap, kps.end(),
                        [](const KpT& a, const KpT& b) { return a.rank > b.rank; });
      kps.resize((size_t)cap);
    } else {
      std::sort(kps.begin(), kps.end(),
                [](const KpT& a, const KpT& b) { return a.rank > b.rank; });
    }
    if (outObjPicked && roi.active) {
      int cnt = 0;
      for (const auto& p : kps) if (roi.contains(p.x640, p.y640)) ++cnt;
      *outObjPicked = cnt;
    }
    return;
  }

  std::sort(kps.begin(), kps.end(),
            [](const KpT& a, const KpT& b) { return a.rank > b.rank; });

  const size_t n = kps.size();
  const float rTop = kps[0].rank;
  const float rCut = kps[std::min(n - 1, (size_t)(cap - 1))].rank;
  const float rMed = kps[n / 2].rank;
  const float span = std::max(0.05f, rTop - rCut);
  // For the active 3D Scan Box gate, allow valid lower-contrast corners inside the box
  // even when high-contrast room clutter outside dominates the global score median.
  const float minObjRank = explicitGate
      ? std::min(rMed, rCut - 1.50f * span)
      : std::max(rMed, rCut - 0.65f * span);
  const float maxObjCovTrace = explicitGate ? 36.0f : 24.5f;
  const float objDedupDist2 = roi.is3DBox ? 9.0f : 16.0f;  // 3 px inside 3D box (denser on small objects)

  const int objQuota = std::max(
      1, std::min(cap, (int)std::ceil(cap * qClamped)));

  std::vector<uint8_t> picked(n, 0);
  std::vector<KpT> selected;
  selected.reserve((size_t)cap);
  int objPicked = 0;

  // Pass 1: reserve up to objQuota detections inside the active 3D box polygon.
  for (size_t i = 0; i < n && objPicked < objQuota; ++i) {
    const auto& p = kps[i];
    const float pr = p.rank;
    if (!explicitGate && pr < minObjRank) break;  // kps is sorted descending by rank
    if (!roi.contains(p.x640, p.y640)) continue;
    if (hasCov && (p.sxx + p.syy) > maxObjCovTrace) continue;
    bool dup = false;
    for (const auto& q : selected) {
      const float dx = p.x640 - q.x640;
      const float dy = p.y640 - q.y640;
      if (dx * dx + dy * dy < objDedupDist2) {
        dup = true;
        break;
      }
    }
    if (dup) continue;
    picked[i] = 1;
    selected.push_back(p);
    ++objPicked;
  }

  // Pass 2: fill outside slots respecting the user's actual Box % ratio while keeping a
  // balanced 240-pt wide-FOV safety floor!
  // Previously a 100-pt floor left 250+ feature slots empty when zooming close onto a small
  // 36 mm object, destabilizing rotation. Now, whenever the box is genuinely in view
  // (objPicked >= 20), ALL objPicked box peaks stay prioritized first, outside points honor
  // ceil(objPicked * (1 - q) / q) with a 240-pt total safety floor distributed evenly across
  // the 4x3 grid outside the box, and full wide-FOV fallback runs if the user pans away.
  if (explicitGate && objPicked >= 20) {
    constexpr int kMinTotalVio = kMinTotalVioFeatures;
    const int maxOutByRatio = (int)std::ceil((double)objPicked * (1.0 - (double)qClamped) / (double)qClamped);
    const int floorOut = std::max(0, kMinTotalVio - objPicked);
    const int wantOutside = std::min(std::max(0, cap - objPicked), std::max(maxOutByRatio, floorOut));
    if (wantOutside > 0) {
      // Spread the allowed outside anchor points across a 4x3 grid so even 10% background points
      // give wide-FOV rotational leverage instead of clumping on one cluttered corner.
      constexpr int kGridC = 4;
      constexpr int kGridR = 3;
      constexpr int kCells = kGridC * kGridR;
      std::vector<size_t> cellLists[kCells];
      for (size_t i = 0; i < n; ++i) {
        if (picked[i] || roi.contains(kps[i].x640, kps[i].y640)) continue;
        const int gx = std::clamp((int)(kps[i].x640 * (float)kGridC / 640.0f), 0, kGridC - 1);
        const int gy = std::clamp((int)(kps[i].y640 * (float)kGridR / 480.0f), 0, kGridR - 1);
        cellLists[gy * kGridC + gx].push_back(i);
      }
      size_t cursor[kCells] = {};
      int outAdded = 0;
      bool progressed = true;
      while (outAdded < wantOutside && progressed) {
        progressed = false;
        for (int c = 0; c < kCells && outAdded < wantOutside; ++c) {
          if (cursor[c] < cellLists[c].size()) {
            const size_t idx = cellLists[c][cursor[c]++];
            picked[idx] = 1;
            selected.push_back(kps[idx]);
            ++outAdded;
            progressed = true;
          }
        }
      }
    }
  } else {
    for (size_t i = 0; i < n && (int)selected.size() < cap; ++i) {
      if (picked[i]) continue;
      picked[i] = 1;
      selected.push_back(kps[i]);
    }
  }

  if (explicitGate && objPicked > 0) {
    // Keep ALL objPicked box peaks prioritized first (sorted descending by rank), followed by
    // the balanced outside anchors (sorted descending by rank) so downstream caps never drop
    // lower-contrast box features in favor of high-contrast background clutter.
    std::sort(selected.begin(), selected.begin() + objPicked,
              [](const KpT& a, const KpT& b) { return a.rank > b.rank; });
    std::sort(selected.begin() + objPicked, selected.end(),
              [](const KpT& a, const KpT& b) { return a.rank > b.rank; });
  } else {
    std::sort(selected.begin(), selected.end(),
              [](const KpT& a, const KpT& b) { return a.rank > b.rank; });
  }
  kps.swap(selected);
  if (outObjPicked) *outObjPicked = objPicked;
}

}  // namespace supervins
