#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace fastsam {

static constexpr int kMaskW = 80;
static constexpr int kMaskH = 60;
static constexpr int kMaskBytes = kMaskW * kMaskH;
static constexpr int kHiResMaskW = 160;
static constexpr int kHiResMaskH = 120;
static constexpr int kHiResMaskBytes = kHiResMaskW * kHiResMaskH;
static constexpr uint8_t kMaskCoreVal = 255u;
static constexpr uint8_t kMaskGlowVal = 128u;
static constexpr int kGlowRadiusCells = 2;  // Manhattan radius <= 2 (~16 px at 640x480)

enum LockSource : int {
  LOCK_NONE = 0,
  LOCK_TAP = 1,
  LOCK_3D_ANCHOR = 2,
  LOCK_TEMPORAL_IOU = 3,
  LOCK_CENTER_COLD = 4,
};

struct CandidateInstance {
  float x0 = 0.f, y0 = 0.f, x1 = 0.f, y1 = 0.f;  // normalized [0..1] Wide coords
  float cx = 0.5f, cy = 0.5f;                    // mask centroid [0..1]
  float score = 0.f;
  float area_frac = 0.f;                         // mask pixel fraction in [0..1]
  float shadow_penalty = 1.0f;                   // 1.0 = normal object, <1.0 = pure desk cast shadow
  int pixel_count = 0;
  int det_index = -1;                            // index into kept FastSAM detections (for hi-res decode)
  uint8_t mask[kMaskBytes] = {};                 // 0 or 255
};

struct YuvGrid80x60 {
  const uint8_t* y = nullptr;
  const uint8_t* u = nullptr;
  const uint8_t* v = nullptr;
  const uint8_t* grad = nullptr;
};

struct SelectionParams {
  float min_area_frac = 0.012f;   // reject tiny specks (< 1.2% of frame; lowered for strict tap)
  float max_area_frac = 0.72f;    // reject giant table/wall slabs (> 72% of frame)
  float cold_max_area_frac = 0.58f;
  float tap_u = -1.f;             // [0..1] user tap override, or <0 when inactive
  float tap_v = -1.f;
  bool strict_tap_only = false;   // when true, never fall through to center/anchor if tap misses
  const float* anchor_uv = nullptr;  // packed [u0, v0, u1, v1, ...] projected 3D object landmarks
  int num_anchors = 0;
  const uint8_t* prev_mask = nullptr;  // kMaskBytes (0 or non-zero) from previous lock
  float prev_cx = -1.f;
  float prev_cy = -1.f;
};

struct SelectionResult {
  int best_idx = -1;
  int lock_source = LOCK_NONE;
  bool promoted_superset = false;
  std::vector<int> merged_indices;  // includes best_idx plus any flush adjacent co-object parts
};

namespace detail {

inline int countTouchedBorders(const CandidateInstance& c) {
  int b = 0;
  if (c.x0 <= 0.025f) ++b;
  if (c.x1 >= 0.975f) ++b;
  if (c.y0 <= 0.025f) ++b;
  if (c.y1 >= 0.975f) ++b;
  return b;
}

inline int maskIntersectionCount(const uint8_t* a, const uint8_t* b) {
  int inter = 0;
  for (int i = 0; i < kMaskBytes; ++i) {
    if (a[i] != 0u && b[i] != 0u) ++inter;
  }
  return inter;
}

/// Promotes a tapped sub-part (e.g. printed sticker, lid, or one face of a box) to an enclosing
/// whole-object candidate when one exists, while rejecting giant desk/wall background slabs.
inline int promoteTapToWholeObject(
    const std::vector<CandidateInstance>& cands,
    int seedIdx,
    float maxWholeArea = 0.42f) {
  if (seedIdx < 0 || seedIdx >= (int)cands.size()) return seedIdx;
  int cur = seedIdx;
  for (int pass = 0; pass < 2; ++pass) {
    const auto& base = cands[cur];
    if (base.pixel_count <= 0) break;
    int bestSup = -1;
    float bestSupScore = -1.f;
    for (int i = 0; i < (int)cands.size(); ++i) {
      if (i == cur) continue;
      const auto& sup = cands[i];
      if (sup.pixel_count <= base.pixel_count) continue;
      if (sup.area_frac > maxWholeArea) continue;
      if (sup.area_frac < base.area_frac * 1.15f) continue;
      if (sup.area_frac > base.area_frac * 12.0f) continue;
      if (sup.shadow_penalty < 0.5f) continue;
      if (sup.score < 0.28f || sup.score < base.score * 0.50f) continue;
      // Reject tabletops / walls that hug 3+ edges of the camera frame.
      const int supBorders = countTouchedBorders(sup);
      if (supBorders >= 3) continue;
      if (supBorders >= 2 && sup.area_frac > 0.28f) continue;

      const int inter = maskIntersectionCount(base.mask, sup.mask);
      const float containFrac = (float)inter / (float)base.pixel_count;
      if (containFrac < 0.78f) continue;

      // Prefer crisp high-confidence whole-object supersets without letting giant slabs win.
      const float areaFit = (sup.area_frac <= 0.28f) ? 1.0f : (1.0f - (sup.area_frac - 0.28f) * 2.2f);
      const float sc = (0.35f + 0.65f * sup.score) * containFrac * std::max(0.25f, areaFit);
      if (sc > bestSupScore) {
        bestSupScore = sc;
        bestSup = i;
      }
    }
    if (bestSup < 0) break;
    cur = bestSup;
  }
  return cur;
}

/// When FastSAM splits a single 3D box/object into adjacent faces (e.g. lit front face + shaded
/// side face + top face) with no enclosing superset, collects flush touching co-object parts
/// sharing a substantial seam while rejecting desks/backgrounds and detached clutter.
inline std::vector<int> collectAdjacentObjectParts(
    const std::vector<CandidateInstance>& cands,
    int seedIdx,
    float maxMergedArea = 0.38f) {
  std::vector<int> group;
  if (seedIdx < 0 || seedIdx >= (int)cands.size()) return group;
  group.push_back(seedIdx);

  uint8_t curMask[kMaskBytes];
  std::memcpy(curMask, cands[seedIdx].mask, kMaskBytes);
  int curPixels = cands[seedIdx].pixel_count;
  const int seedPixels = curPixels;
  if (curPixels <= 0) return group;

  auto borderCount = [](const uint8_t* m) -> int {
    int cnt = 0;
    for (int y = 0; y < kMaskH; ++y) {
      for (int x = 0; x < kMaskW; ++x) {
        const int idx = y * kMaskW + x;
        if (m[idx] == 0u) continue;
        if (x == 0 || x == kMaskW - 1 || y == 0 || y == kMaskH - 1 ||
            m[idx - 1] == 0u || m[idx + 1] == 0u || m[idx - kMaskW] == 0u || m[idx + kMaskW] == 0u) {
          ++cnt;
        }
      }
    }
    return cnt;
  };

  std::vector<uint8_t> used(cands.size(), 0u);
  used[seedIdx] = 1u;

  // Up to 3 merge rounds (e.g. front face -> +side face -> +top face).
  for (int round = 0; round < 3 && group.size() < 4; ++round) {
    const int curPerim = std::max(1, borderCount(curMask));
    int bestCand = -1;
    float bestScore = -1.f;
    for (int i = 0; i < (int)cands.size(); ++i) {
      if (used[i]) continue;
      const auto& nb = cands[i];
      if (nb.pixel_count < 14) continue;
      if (nb.shadow_penalty < 0.5f) continue;
      if (nb.score < 0.28f) continue;
      if (nb.area_frac > 0.26f) continue;
      if (nb.pixel_count > seedPixels * 3.5f) continue;
      if (countTouchedBorders(nb) >= 2) continue;

      // Measure overlap & flush shared seam (1-cell 8-neighborhood contact).
      int inter = 0;
      int nbPerim = 0;
      int sharedEdge = 0;
      for (int y = 0; y < kMaskH; ++y) {
        for (int x = 0; x < kMaskW; ++x) {
          const int idx = y * kMaskW + x;
          if (nb.mask[idx] == 0u) continue;
          if (curMask[idx] != 0u) {
            ++inter;
            continue;
          }
          const bool nbOnBorder = (x == 0 || x == kMaskW - 1 || y == 0 || y == kMaskH - 1 ||
                                   nb.mask[idx - 1] == 0u || nb.mask[idx + 1] == 0u ||
                                   nb.mask[idx - kMaskW] == 0u || nb.mask[idx + kMaskW] == 0u);
          if (!nbOnBorder) continue;
          ++nbPerim;
          bool touchesCur = false;
          for (int dy = -1; dy <= 1 && !touchesCur; ++dy) {
            const int yy = y + dy;
            if (yy < 0 || yy >= kMaskH) continue;
            for (int dx = -1; dx <= 1; ++dx) {
              const int xx = x + dx;
              if (xx < 0 || xx >= kMaskW) continue;
              if (curMask[yy * kMaskW + xx] != 0u) {
                touchesCur = true;
                break;
              }
            }
          }
          if (touchesCur) ++sharedEdge;
        }
      }
      // Skip parts already mostly inside curMask or with no flush seam.
      const int addedPixels = nb.pixel_count - inter;
      if (addedPixels < 12) continue;
      if ((float)inter / (float)nb.pixel_count > 0.70f) continue;
      const int minPerim = std::max(1, std::min(curPerim, nbPerim));
      const float seamFrac = (float)sharedEdge / (float)minPerim;
      if (sharedEdge < 4 || seamFrac < 0.14f) continue;

      const int mergedPix = curPixels + addedPixels;
      const float mergedArea = (float)mergedPix / (float)kMaskBytes;
      if (mergedArea > maxMergedArea) continue;

      // Require compact merged silhouette (two faces of a 3D box fill >= 42% of their union bbox).
      int minX = kMaskW, maxX = -1, minY = kMaskH, maxY = -1;
      for (int y = 0; y < kMaskH; ++y) {
        for (int x = 0; x < kMaskW; ++x) {
          const int idx = y * kMaskW + x;
          if (curMask[idx] != 0u || nb.mask[idx] != 0u) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      const int bboxArea = std::max(1, (maxX - minX + 1) * (maxY - minY + 1));
      const float solidity = (float)mergedPix / (float)bboxArea;
      if (solidity < 0.42f) continue;

      const float sc = seamFrac * (0.4f + 0.6f * nb.score) * solidity;
      if (sc > bestScore) {
        bestScore = sc;
        bestCand = i;
      }
    }
    if (bestCand < 0) break;
    used[bestCand] = 1u;
    group.push_back(bestCand);
    const auto& add = cands[bestCand];
    curPixels = 0;
    for (int k = 0; k < kMaskBytes; ++k) {
      if (add.mask[k] != 0u) curMask[k] = 255u;
      if (curMask[k] != 0u) ++curPixels;
    }
  }
  return group;
}

}  // namespace detail

/// Selects the target object instance from FastSAM-S candidate masks:
///   1. Explicit user tap (if tap_u/tap_v >= 0): picks tightest valid mask covering the tap.
///      When `strict_tap_only` is true, returns `LOCK_NONE` on a miss instead of falling back.
///   2. VIO-projected 3D object landmarks (anchor_uv).
///   3. Temporal mask continuity (prev_mask).
///   4. Cold start near center aim zone.
inline SelectionResult selectTargetInstance(
    const std::vector<CandidateInstance>& cands,
    const SelectionParams& p) {
  SelectionResult res;
  if (cands.empty()) return res;

  auto isValid = [&](const CandidateInstance& c, float maxA) -> bool {
    return c.pixel_count > 0 && c.area_frac >= p.min_area_frac && c.area_frac <= maxA;
  };

  auto maskHits = [](const CandidateInstance& c, float u, float v, int radiusCells) -> bool {
    if (u < 0.f || u > 1.f || v < 0.f || v > 1.f) return false;
    const int gx = std::clamp((int)(u * kMaskW), 0, kMaskW - 1);
    const int gy = std::clamp((int)(v * kMaskH), 0, kMaskH - 1);
    if (c.mask[gy * kMaskW + gx] != 0) return true;
    if (radiusCells <= 0) return false;
    for (int dy = -radiusCells; dy <= radiusCells; ++dy) {
      const int yy = gy + dy;
      if (yy < 0 || yy >= kMaskH) continue;
      for (int dx = -radiusCells; dx <= radiusCells; ++dx) {
        const int xx = gx + dx;
        if (xx < 0 || xx >= kMaskW) continue;
        if (dx * dx + dy * dy <= radiusCells * radiusCells && c.mask[yy * kMaskW + xx] != 0) {
          return true;
        }
      }
    }
    return false;
  };

  // 1. Explicit user tap: match candidates containing the EXACT tapped cell first; only fall back
  //    to a small 2-cell (~2.5%) halo if zero valid masks cover the exact pixel.
  //    Prefer whole-object masks (2–32% area) over tiny sub-parts (printed logos / single panels)
  //    while rejecting giant border-hugging tabletop/wall slabs, then promote nested sub-parts to
  //    their enclosing whole object and merge flush adjacent co-object faces (e.g. lit + shaded
  //    sides of a box).
  if (p.tap_u >= 0.f && p.tap_u <= 1.f && p.tap_v >= 0.f && p.tap_v <= 1.f) {
    auto pickAtRadius = [&](int radiusCells) -> int {
      int best = -1;
      float bestScore = -1.f;
      for (int i = 0; i < (int)cands.size(); ++i) {
        const auto& c = cands[i];
        if (!isValid(c, p.max_area_frac)) continue;
        if (!maskHits(c, p.tap_u, p.tap_v, radiusCells)) continue;
        const float tapShadowScale = (c.shadow_penalty < 0.5f) ? 0.45f : 1.0f;
        const int borders = detail::countTouchedBorders(c);
        const float bgPen = (borders >= 3 && c.area_frac > 0.22f) ? 0.18f
                            : (borders >= 2 && c.area_frac > 0.32f) ? 0.35f
                            : (c.area_frac > 0.42f) ? 0.30f
                            : 1.0f;
        // Gentle area curve: never let a 1.5% sub-label beat an 8% whole box, while still
        // preferring tighter objects over 40–70% background slabs.
        const float subPartPen = (c.area_frac < 0.020f) ? (0.60f + 20.f * c.area_frac) : 1.0f;
        const float s = (0.30f + 0.70f * c.score) * tapShadowScale * bgPen * subPartPen /
                        std::pow(c.area_frac + 0.10f, 0.22f);
        if (s > bestScore) {
          bestScore = s;
          best = i;
        }
      }
      return best;
    };
    int best = pickAtRadius(0);
    if (best < 0) best = pickAtRadius(2);
    if (best >= 0) {
      const int promoted = detail::promoteTapToWholeObject(cands, best);
      res.promoted_superset = (promoted != best);
      res.best_idx = promoted;
      res.lock_source = LOCK_TAP;
      res.merged_indices = detail::collectAdjacentObjectParts(cands, promoted);
      return res;
    }
    if (p.strict_tap_only) {
      return res;  // Never jump silently to an unrelated object elsewhere in the frame!
    }
  } else if (p.strict_tap_only) {
    return res;
  }

  // Compute temporal IoU against prev_mask CORE cells (>= 200).
  std::vector<float> prevIou(cands.size(), 0.f);
  int prevCount = 0;
  float prevArea = 0.f;
  if (p.prev_mask != nullptr) {
    for (int k = 0; k < kMaskBytes; ++k) {
      if (p.prev_mask[k] >= 200u) ++prevCount;
    }
    prevArea = (float)prevCount / (float)kMaskBytes;
    if (prevCount > 0) {
      for (int i = 0; i < (int)cands.size(); ++i) {
        const auto& c = cands[i];
        if (!isValid(c, p.max_area_frac)) continue;
        int inter = 0;
        for (int k = 0; k < kMaskBytes; ++k) {
          if (c.mask[k] != 0 && p.prev_mask[k] >= 200u) ++inter;
        }
        const int uni = c.pixel_count + prevCount - inter;
        if (uni > 0) prevIou[i] = (float)inter / (float)uni;
      }
    }
  }

  // 2. VIO-projected 3D object landmarks.
  if (p.anchor_uv != nullptr && p.num_anchors >= 3) {
    int best = -1;
    float bestScore = -1.f;
    const int minHits = std::max(2, std::min(5, p.num_anchors / 4));
    for (int i = 0; i < (int)cands.size(); ++i) {
      const auto& c = cands[i];
      if (!isValid(c, p.max_area_frac)) continue;
      int hits = 0;
      for (int a = 0; a < p.num_anchors; ++a) {
        if (maskHits(c, p.anchor_uv[a * 2], p.anchor_uv[a * 2 + 1], 1)) {
          ++hits;
        }
      }
      if (hits < minHits) continue;
      const float recall = (float)hits / (float)p.num_anchors;
      const float tightness = 1.0f / std::pow(c.area_frac + 0.012f, 0.78f);
      const float iouBoost = 1.0f + 0.75f * prevIou[i];
      float bloatPen = 1.0f;
      if (prevArea > 0.01f && c.area_frac > prevArea * 1.40f) {
        bloatPen = std::pow(prevArea / c.area_frac, 0.65f);
      }
      const float s = recall * tightness * (0.65f + 0.35f * c.score) * iouBoost * bloatPen * c.shadow_penalty;
      if (s > bestScore) {
        bestScore = s;
        best = i;
      }
    }
    if (best >= 0) {
      res.best_idx = best;
      res.lock_source = LOCK_3D_ANCHOR;
      return res;
    }
  }

  // 3. Temporal mask continuity.
  if (p.prev_mask != nullptr && prevCount > 0) {
    int best = -1;
    float bestScore = -1.f;
    for (int i = 0; i < (int)cands.size(); ++i) {
      const auto& c = cands[i];
      if (!isValid(c, p.max_area_frac)) continue;
      float prox = 0.f;
      if (p.prev_cx >= 0.f && p.prev_cy >= 0.f) {
        const float dx = c.cx - p.prev_cx;
        const float dy = c.cy - p.prev_cy;
        const float d = std::sqrt(dx * dx + dy * dy);
        if (d < 0.28f) prox = (0.28f - d) / 0.28f;
      }
      if (prevIou[i] < 0.14f && prox < 0.35f) continue;
      float bloatPen = 1.0f;
      if (prevArea > 0.01f && c.area_frac > prevArea * 1.45f) {
        bloatPen = std::pow(prevArea / c.area_frac, 0.55f);
      }
      const float s = (prevIou[i] * 2.4f + prox * 0.45f + 0.12f * c.score) * bloatPen * c.shadow_penalty;
      if (s > bestScore) {
        bestScore = s;
        best = i;
      }
    }
    if (best >= 0) {
      res.best_idx = best;
      res.lock_source = LOCK_TEMPORAL_IOU;
      return res;
    }
  }

  // 4. Cold start near center aim zone.
  int best = -1;
  float bestScore = -1.f;
  for (int i = 0; i < (int)cands.size(); ++i) {
    const auto& c = cands[i];
    if (!isValid(c, p.cold_max_area_frac)) continue;
    const bool hitsCenter = maskHits(c, 0.5f, 0.5f, 3);
    const float dx = c.cx - 0.5f;
    const float dy = c.cy - 0.5f;
    const float dist = std::sqrt(dx * dx + dy * dy);
    if (!hitsCenter && dist > 0.26f) continue;
    const float centerTerm = hitsCenter ? 1.6f : (1.0f - dist / 0.30f);
    const float areaPen = (c.area_frac > 0.38f) ? (1.0f - (c.area_frac - 0.38f) * 2.0f) : 1.0f;
    const float s = centerTerm * std::max(0.25f, areaPen) * (0.45f + 0.55f * c.score) * c.shadow_penalty /
                    std::pow(c.area_frac + 0.02f, 0.45f);
    if (s > bestScore) {
      bestScore = s;
      best = i;
    }
  }
  if (best >= 0) {
    res.best_idx = best;
    res.lock_source = LOCK_CENTER_COLD;
  }
  return res;
}

inline void applyMaskGlow80x60(
    const uint8_t* coreMask,
    uint8_t* outMask,
    float& outX0, float& outY0, float& outX1, float& outY1,
    float& outAreaFrac,
    int radiusCells = kGlowRadiusCells) {
  std::memset(outMask, 0, kMaskBytes);
  const int r = std::clamp(radiusCells, 0, 4);
  int cnt = 0;
  int minGx = kMaskW, maxGx = -1, minGy = kMaskH, maxGy = -1;
  for (int y = 0; y < kMaskH; ++y) {
    for (int x = 0; x < kMaskW; ++x) {
      const int idx = y * kMaskW + x;
      if (coreMask[idx] >= 200u) {
        outMask[idx] = kMaskCoreVal;
        ++cnt;
        if (x < minGx) minGx = x;
        if (x > maxGx) maxGx = x;
        if (y < minGy) minGy = y;
        if (y > maxGy) maxGy = y;
        continue;
      }
      if (r <= 0) continue;
      bool nearCore = false;
      for (int dy = -r; dy <= r && !nearCore; ++dy) {
        const int yy = y + dy;
        if (yy < 0 || yy >= kMaskH) continue;
        const int rem = r - std::abs(dy);
        const int xLo = std::max(0, x - rem);
        const int xHi = std::min(kMaskW - 1, x + rem);
        const uint8_t* row = coreMask + yy * kMaskW;
        for (int xx = xLo; xx <= xHi; ++xx) {
          if (row[xx] >= 200u) {
            nearCore = true;
            break;
          }
        }
      }
      if (nearCore) {
        outMask[idx] = kMaskGlowVal;
        ++cnt;
        if (x < minGx) minGx = x;
        if (x > maxGx) maxGx = x;
        if (y < minGy) minGy = y;
        if (y > maxGy) maxGy = y;
      }
    }
  }
  outAreaFrac = (float)cnt / (float)kMaskBytes;
  if (cnt > 0) {
    outX0 = (float)minGx / (float)kMaskW;
    outY0 = (float)minGy / (float)kMaskH;
    outX1 = (float)(maxGx + 1) / (float)kMaskW;
    outY1 = (float)(maxGy + 1) / (float)kMaskH;
  } else {
    outX0 = outY0 = outX1 = outY1 = 0.f;
  }
}

namespace detail {

inline bool computeLitRingStats(
    const CandidateInstance& c,
    const YuvGrid80x60& yuv,
    float& outBgY75,
    float& outBgU,
    float& outBgV) {
  if (!yuv.y) return false;
  const int gx0 = std::clamp((int)std::floor(c.x0 * kMaskW) - 4, 0, kMaskW - 1);
  const int gy0 = std::clamp((int)std::floor(c.y0 * kMaskH) - 4, 0, kMaskH - 1);
  const int gx1 = std::clamp((int)std::ceil(c.x1 * kMaskW) + 3, gx0, kMaskW - 1);
  const int gy1 = std::clamp((int)std::ceil(c.y1 * kMaskH) + 3, gy0, kMaskH - 1);

  std::vector<uint8_t> ringY;
  std::vector<int> ringIdx;
  ringY.reserve(512);
  ringIdx.reserve(512);
  for (int y = gy0; y <= gy1; ++y) {
    for (int x = gx0; x <= gx1; ++x) {
      const int idx = y * kMaskW + x;
      if (c.mask[idx] != 0) continue;
      bool near4 = false;
      bool near1 = false;
      const int dyLo = std::max(-4, -y), dyHi = std::min(4, kMaskH - 1 - y);
      const int dxLo = std::max(-4, -x), dxHi = std::min(4, kMaskW - 1 - x);
      for (int dy = dyLo; dy <= dyHi && !near1; ++dy) {
        const uint8_t* mRow = c.mask + (y + dy) * kMaskW;
        for (int dx = dxLo; dx <= dxHi; ++dx) {
          if (mRow[x + dx] != 0) {
            const int md = std::abs(dx) + std::abs(dy);
            if (md <= 1) { near1 = true; break; }
            if (md <= 4) near4 = true;
          }
        }
      }
      if (near4 && !near1 && yuv.y[idx] >= 35u) {
        ringY.push_back(yuv.y[idx]);
        ringIdx.push_back(idx);
      }
    }
  }
  if (ringY.size() < 12) return false;
  std::vector<uint8_t> sortedY = ringY;
  const size_t p75Idx = (sortedY.size() * 3) / 4;
  std::nth_element(sortedY.begin(), sortedY.begin() + p75Idx, sortedY.end());
  outBgY75 = (float)sortedY[p75Idx];
  const uint8_t litCut = (uint8_t)std::max(35, (int)(outBgY75 * 0.78f));

  if (yuv.u && yuv.v) {
    std::vector<uint8_t> litU, litV;
    litU.reserve(ringIdx.size());
    litV.reserve(ringIdx.size());
    for (int idx : ringIdx) {
      if (yuv.y[idx] >= litCut) {
        litU.push_back(yuv.u[idx]);
        litV.push_back(yuv.v[idx]);
      }
    }
    if (!litU.empty()) {
      const size_t mid = litU.size() / 2;
      std::nth_element(litU.begin(), litU.begin() + mid, litU.end());
      std::nth_element(litV.begin(), litV.begin() + mid, litV.end());
      outBgU = (float)litU[mid];
      outBgV = (float)litV[mid];
      return true;
    }
  }
  outBgU = 128.f;
  outBgV = 128.f;
  return true;
}

}  // namespace detail

inline void scorePureShadowCandidates(
    std::vector<CandidateInstance>& cands,
    const YuvGrid80x60& yuv) {
  if (!yuv.y || !yuv.grad) return;
  const bool hasUv = (yuv.u != nullptr && yuv.v != nullptr);
  std::vector<uint8_t> objY, objU, objV, objG;
  objY.reserve(512);
  objU.reserve(512);
  objV.reserve(512);
  objG.reserve(512);
  for (auto& c : cands) {
    c.shadow_penalty = 1.0f;
    if (c.pixel_count < 16 || c.area_frac > 0.45f) continue;
    float bgY75 = 0.f, bgU = 128.f, bgV = 128.f;
    if (!detail::computeLitRingStats(c, yuv, bgY75, bgU, bgV)) continue;
    if (bgY75 < 60.f) continue;

    objY.clear(); objU.clear(); objV.clear(); objG.clear();
    const int gx0 = std::clamp((int)std::floor(c.x0 * kMaskW), 0, kMaskW - 1);
    const int gy0 = std::clamp((int)std::floor(c.y0 * kMaskH), 0, kMaskH - 1);
    const int gx1 = std::clamp((int)std::ceil(c.x1 * kMaskW) - 1, gx0, kMaskW - 1);
    const int gy1 = std::clamp((int)std::ceil(c.y1 * kMaskH) - 1, gy0, kMaskH - 1);
    for (int y = gy0; y <= gy1; ++y) {
      for (int x = gx0; x <= gx1; ++x) {
        const int idx = y * kMaskW + x;
        if (c.mask[idx] == 0) continue;
        objY.push_back(yuv.y[idx]);
        objG.push_back(yuv.grad[idx]);
        if (hasUv) {
          objU.push_back(yuv.u[idx]);
          objV.push_back(yuv.v[idx]);
        }
      }
    }
    if (objY.size() < 16) continue;
    const size_t n = objY.size();
    const size_t p50 = n / 2;
    const size_t p80 = (n * 4) / 5;
    std::nth_element(objY.begin(), objY.begin() + p80, objY.end());
    const float y80 = (float)objY[p80];
    std::nth_element(objY.begin(), objY.begin() + p50, objY.begin() + p80);
    const float y50 = (float)objY[p50];
    std::nth_element(objG.begin(), objG.begin() + p50, objG.end());
    const float g50 = (float)objG[p50];

    float uvDiff = 0.f;
    if (hasUv && !objU.empty()) {
      std::nth_element(objU.begin(), objU.begin() + p50, objU.end());
      std::nth_element(objV.begin(), objV.begin() + p50, objV.end());
      uvDiff = std::fabs((float)objU[p50] - bgU) + std::fabs((float)objV[p50] - bgV);
    }

    if (y80 < bgY75 * 0.78f && (bgY75 - y50) >= 20.f && uvDiff <= 18.f && g50 <= 16.f && y50 >= 14.f) {
      c.shadow_penalty = 0.25f;
    }
  }
}

/// Shaves off boundary-connected dark, flat, desk-chroma cast-shadow lobes fused onto a winning
/// object mask. Protected by bimodal luminance (`objY75 >= 60`) and minimum-remaining-core
/// (`>= 35%`) guards so solid black/dark objects are never eroded.
/// If `outTrimmed80x60` is non-null, writes 1 at each trimmed 80x60 cell (and 0 everywhere else)
/// so callers decoding at native 160x120 resolution can exclude ONLY trimmed shadow lobes without
/// quantizing un-trimmed object edges to the coarse 80x60 grid.
inline int trimCastShadowFringe(
    CandidateInstance& win,
    const YuvGrid80x60& yuv,
    uint8_t* outTrimmed80x60 = nullptr) {
  if (outTrimmed80x60) std::memset(outTrimmed80x60, 0, kMaskBytes);
  if (!yuv.y || !yuv.grad || win.pixel_count < 24) return 0;
  const bool hasUv = (yuv.u != nullptr && yuv.v != nullptr);
  float bgY75 = 0.f, bgU = 128.f, bgV = 128.f;
  if (!detail::computeLitRingStats(win, yuv, bgY75, bgU, bgV)) return 0;
  if (bgY75 < 55.f) return 0;

  std::vector<uint8_t> objY;
  objY.reserve((size_t)win.pixel_count);
  for (int i = 0; i < kMaskBytes; ++i) {
    if (win.mask[i] != 0) objY.push_back(yuv.y[i]);
  }
  if (objY.size() < 24) return 0;
  const size_t p75 = (objY.size() * 3) / 4;
  std::nth_element(objY.begin(), objY.begin() + p75, objY.end());
  const float objY75 = (float)objY[p75];
  if (objY75 < 60.f) return 0;

  const float maxShadowY = std::min(objY75 * 0.55f, bgY75 * 0.68f);
  auto isShadowCell = [&](int idx) -> bool {
    const float yv = (float)yuv.y[idx];
    if (yv >= maxShadowY || (bgY75 - yv) < 24.f) return false;
    if ((float)yuv.grad[idx] > 12.f) return false;
    if (hasUv) {
      const float uvDiff = std::fabs((float)yuv.u[idx] - bgU) + std::fabs((float)yuv.v[idx] - bgV);
      if (uvDiff > 12.f) return false;
    }
    return true;
  };

  uint8_t trimmed[kMaskBytes] = {};
  std::vector<int> q;
  q.reserve((size_t)win.pixel_count);
  for (int y = 0; y < kMaskH; ++y) {
    for (int x = 0; x < kMaskW; ++x) {
      const int idx = y * kMaskW + x;
      if (win.mask[idx] == 0) continue;
      const bool onBorder = (x == 0 || x == kMaskW - 1 || y == 0 || y == kMaskH - 1 ||
                             win.mask[idx - 1] == 0 || win.mask[idx + 1] == 0 ||
                             win.mask[idx - kMaskW] == 0 || win.mask[idx + kMaskW] == 0);
      if (onBorder && isShadowCell(idx)) {
        trimmed[idx] = 1u;
        q.push_back(idx);
      }
    }
  }
  if (q.empty()) return 0;

  static constexpr int kDx[4] = {-1, 1, 0, 0};
  static constexpr int kDy[4] = {0, 0, -1, 1};
  size_t head = 0;
  while (head < q.size()) {
    const int cur = q[head++];
    const int cx = cur % kMaskW;
    const int cy = cur / kMaskW;
    for (int d = 0; d < 4; ++d) {
      const int nx = cx + kDx[d];
      const int ny = cy + kDy[d];
      if (nx < 0 || nx >= kMaskW || ny < 0 || ny >= kMaskH) continue;
      const int nidx = ny * kMaskW + nx;
      if (win.mask[nidx] != 0 && !trimmed[nidx] && isShadowCell(nidx)) {
        trimmed[nidx] = 1u;
        q.push_back(nidx);
      }
    }
  }

  const int trimCnt = (int)q.size();
  const int remain = win.pixel_count - trimCnt;
  // Never chew off more than 28% of the object mask (protects shaded side faces of boxes).
  if (remain < std::max(16, (win.pixel_count * 72) / 100)) {
    return 0;
  }

  int pixCnt = 0;
  float sumX = 0.f, sumY = 0.f;
  int minGx = kMaskW, maxGx = -1, minGy = kMaskH, maxGy = -1;
  for (int y = 0; y < kMaskH; ++y) {
    for (int x = 0; x < kMaskW; ++x) {
      const int idx = y * kMaskW + x;
      if (trimmed[idx]) {
        win.mask[idx] = 0u;
      } else if (win.mask[idx] != 0) {
        ++pixCnt;
        sumX += ((float)x + 0.5f) / (float)kMaskW;
        sumY += ((float)y + 0.5f) / (float)kMaskH;
        if (x < minGx) minGx = x;
        if (x > maxGx) maxGx = x;
        if (y < minGy) minGy = y;
        if (y > maxGy) maxGy = y;
      }
    }
  }
  if (pixCnt <= 0) return 0;
  if (outTrimmed80x60) std::memcpy(outTrimmed80x60, trimmed, kMaskBytes);
  win.pixel_count = pixCnt;
  win.area_frac = (float)pixCnt / (float)kMaskBytes;
  win.cx = sumX / (float)pixCnt;
  win.cy = sumY / (float)pixCnt;
  win.x0 = (float)minGx / (float)kMaskW;
  win.y0 = (float)minGy / (float)kMaskH;
  win.x1 = (float)(maxGx + 1) / (float)kMaskW;
  win.y1 = (float)(maxGy + 1) / (float)kMaskH;
  return trimCnt;
}

}  // namespace fastsam
