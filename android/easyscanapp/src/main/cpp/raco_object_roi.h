#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>

namespace supervins {

/// Projected 2D bounding box of the user's 3D Scan Box in canonical 640x480 VIO cam0 pixels.
struct ObjectRoi2D {
  float x0 = 0.0f;
  float y0 = 0.0f;
  float x1 = 0.0f;
  float y1 = 0.0f;
  bool active = false;

  bool validForQuota(float frameW = 640.0f, float frameH = 480.0f) const {
    if (!active) return false;
    const float w = x1 - x0;
    const float h = y1 - y0;
    if (w < 12.0f || h < 12.0f) return false;
    // If the box already fills >= 85% of the frame, normal global top-K already covers it.
    if (w * h >= 0.85f * frameW * frameH) return false;
    return true;
  }

  bool contains(float x, float y) const {
    return active && x >= x0 && x <= x1 && y >= y0 && y <= y1;
  }
};

struct ObjectRoiAtomics {
  std::atomic<float> x0{0.0f};
  std::atomic<float> y0{0.0f};
  std::atomic<float> x1{0.0f};
  std::atomic<float> y1{0.0f};
  std::atomic<int> active{0};
};

inline ObjectRoiAtomics& globalObjectRoiAtomics() {
  static ObjectRoiAtomics s;
  return s;
}

inline void setObjectRoi640(float x0, float y0, float x1, float y1, bool active) {
  auto& s = globalObjectRoiAtomics();
  if (!active || !std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) || !std::isfinite(y1) ||
      x1 - x0 < 12.0f || y1 - y0 < 12.0f) {
    s.active.store(0, std::memory_order_release);
    return;
  }
  s.x0.store(x0, std::memory_order_relaxed);
  s.y0.store(y0, std::memory_order_relaxed);
  s.x1.store(x1, std::memory_order_relaxed);
  s.y1.store(y1, std::memory_order_relaxed);
  s.active.store(1, std::memory_order_release);
}

inline ObjectRoi2D getObjectRoi640() {
  const auto& s = globalObjectRoiAtomics();
  ObjectRoi2D r;
  if (s.active.load(std::memory_order_acquire) == 0) return r;
  r.x0 = s.x0.load(std::memory_order_relaxed);
  r.y0 = s.y0.load(std::memory_order_relaxed);
  r.x1 = s.x1.load(std::memory_order_relaxed);
  r.y1 = s.y1.load(std::memory_order_relaxed);
  r.active = (r.x1 - r.x0 >= 12.0f && r.y1 - r.y0 >= 12.0f);
  return r;
}

/// Selects up to `cap` RaCo keypoints while reserving up to `quotaFrac` (default 35%) for
/// crisp keypoints inside `roi` so high-contrast floors/walls cannot starve the scanned object.
/// Never forces low-quality noise on smooth/blank surfaces (scale-invariant rank & sigma floor);
/// any unused object quota returns cleanly to the global top-K pool.
///
/// Requires `KpT` fields: `x640`, `y640`, `rank`, `sxx`, `syy`.
template <typename KpT>
inline void selectTopKWithObjectRoi(
    std::vector<KpT>& kps,
    int cap,
    const ObjectRoi2D& roi,
    bool hasCov,
    float quotaFrac = 0.35f,
    int* outObjPicked = nullptr) {
  if (outObjPicked) *outObjPicked = 0;
  if (cap <= 0) {
    kps.clear();
    return;
  }
  if (!roi.validForQuota() || (int)kps.size() <= cap) {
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
  const float rCut = kps[(size_t)(cap - 1)].rank;
  const float rMed = kps[n / 2].rank;
  const float span = std::max(0.05f, rTop - rCut);
  // Scale-invariant quality floor: object candidates must be in the upper half of peaks AND
  // within 65% of the top-cap dynamic range below the global cutoff.
  const float minObjRank = std::max(rMed, rCut - 0.65f * span);
  // Reject blurry/flat blotches if RaCo-C covariance is present (RMS sigma > 3.5 px => trace > 24.5).
  constexpr float kMaxObjCovTrace = 24.5f;
  constexpr float kObjDedupDist2 = 16.0f;  // 4 px dedup inside ROI

  const int objQuota = std::max(1, std::min(cap / 2, (int)std::lround(cap * std::clamp(quotaFrac, 0.05f, 0.50f))));

  std::vector<uint8_t> picked(n, 0);
  std::vector<KpT> selected;
  selected.reserve((size_t)cap);
  int objPicked = 0;

  // Pass 1: reserve up to objQuota high-quality detections inside the 3D Scan Box.
  for (size_t i = 0; i < n && objPicked < objQuota; ++i) {
    const auto& p = kps[i];
    const float pr = p.rank;
    if (pr < minObjRank) break;  // kps is sorted descending by rank
    if (!roi.contains(p.x640, p.y640)) continue;
    if (hasCov && (p.sxx + p.syy) > kMaxObjCovTrace) continue;
    bool dup = false;
    for (const auto& q : selected) {
      const float dx = p.x640 - q.x640;
      const float dy = p.y640 - q.y640;
      if (dx * dx + dy * dy < kObjDedupDist2) {
        dup = true;
        break;
      }
    }
    if (dup) continue;
    picked[i] = 1;
    selected.push_back(p);
    ++objPicked;
  }

  // Pass 2: fill all remaining slots from the global rank-sorted pool (wide-FOV VIO stability).
  for (size_t i = 0; i < n && (int)selected.size() < cap; ++i) {
    if (picked[i]) continue;
    picked[i] = 1;
    selected.push_back(kps[i]);
    if (roi.contains(kps[i].x640, kps[i].y640)) ++objPicked;
  }

  // Keep output sorted descending by rank (preserves global ordering when box already had >= quota).
  std::sort(selected.begin(), selected.end(),
            [](const KpT& a, const KpT& b) { return a.rank > b.rank; });
  kps = std::move(selected);
  if (outObjPicked) *outObjPicked = objPicked;
}

}  // namespace supervins
