#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "high_res_laser_pool.h"
#include "vk_compute_hub.h"

namespace high_res_uw_gate {

constexpr int MODE_RED = 0;
constexpr int MODE_GREEN = 1;
constexpr int MODE_AUTO = 2;

constexpr int MIN_UW_GATE_SCORE = 14;
constexpr int MIN_UW_GATE_CONTRAST = 8;
constexpr int MAX_GATE_PEAKS = 4;
constexpr int MAX_GATE_PROF_LEN = 81;

inline int unpackY(uint32_t p) { return static_cast<int>(p & 0xFFu); }
inline int unpackCh(uint32_t p) { return static_cast<int>((p >> 8u) & 0xFFu); }
inline int unpackSc(uint32_t p) { return static_cast<int>((p >> 16u) & 0xFFu); }

// Bit-for-bit faithful port of `sampleUwPlaneLaserPacked` in `shaders/uw_plane_gate.comp`.
inline uint32_t sampleUwPlaneLaserPacked(
    const supervins::VkComputeHub::UwPlaneGateConfig& pc,
    const uint8_t* uwY,
    const uint8_t* uwU,
    const uint8_t* uwV,
    int xi,
    int yi) {
  if (xi < 0 || xi >= pc.uwW || yi < pc.yRowBase || yi >= pc.uwH) return 0u;
  const int yIdx = (yi - pc.yRowBase) * pc.uwYStride + xi;
  if (yIdx < 0 || yIdx >= pc.uwYLen) return 0u;
  const int uvRow = (yi >> 1) - pc.uvRowBase;
  if (uvRow < 0) return 0u;
  const int uvIdx = uvRow * pc.uwUvStride + (xi >> 1) * pc.uwUvPixStride;
  if (uvIdx < 0 || uvIdx >= pc.uwULen || uvIdx >= pc.uwVLen) return 0u;

  const int yv = static_cast<int>(uwY[static_cast<uint32_t>(yIdx)]);
  const int cb = static_cast<int>(uwU[static_cast<uint32_t>(uvIdx)]) - 128;
  const int cr = static_cast<int>(uwV[static_cast<uint32_t>(uvIdx)]) - 128;
  const int r = std::max(0, yv + ((359 * cr + 128) >> 8));
  const int g = std::max(0, yv - ((88 * cb + 183 * cr + 128) >> 8));
  const int b = std::max(0, yv + ((454 * cb + 128) >> 8));

  const int mx = std::max(r, std::max(g, b));
  const int mn = std::min(r, std::min(g, b));
  const int c = mx - mn;
  // Exact integer reciprocal for / 75 across mx in 166..239 (22*(mx-165) in 22..1628).
  const int sat = (mx <= 165) ? 44 : ((mx >= 240) ? 22 : (44 - (((22 * (mx - 165)) * 874) >> 16)));

  int chromaScore = 0;
  if (c > 0 && 510 * c >= (2 * sat - 1) * mx) {
    const bool greenOk = (g == mx) || (b == mx && (
        (g >= 200 && b >= 230 && g > r + 40 && 60 * (r - g) < -42 * c) ||
        60 * (r - g) < -48 * c));
    const bool redSatClip = (r >= 244 && r - b >= 55 && g >= b && 60 * (g - b) < 46 * c);
    const bool redOk = (r == mx) && (
        redSatClip ||
        (g >= b && 60 * (g - b) < 18 * c) ||
        (g < b && (r >= 165 || 10 * (r - b) >= 3 * c)));
    if (pc.mode == MODE_GREEN) {
      if (greenOk) chromaScore = c;
    } else if (pc.mode == MODE_AUTO) {
      if (greenOk || redOk) chromaScore = c;
    } else {
      if (redOk) chromaScore = c;
    }
  }

  int whiteCoreBoost = 0;
  if (yv >= 205) {
    int bias = 0;
    bool satCore = false;
    if (pc.mode == MODE_GREEN) {
      const int rb = std::max(r, b);
      bias = (g > rb) ? (g - rb) : 0;
      satCore = (yv >= 236 && g >= 235 && g + 4 >= r && g + 4 >= b);
    } else if (pc.mode == MODE_AUTO) {
      const int gb = std::max(g, b);
      const int rb = std::max(r, b);
      const int b1 = (r > gb) ? (r - gb) : 0;
      const int b2 = (g > rb) ? (g - rb) : 0;
      bias = std::max(b1, b2);
      satCore = (yv >= 236 && ((r >= 235 && r + 4 >= g && r + 4 >= b) ||
                               (g >= 235 && g + 4 >= r && g + 4 >= b))) ||
                (yv >= 205 && r >= 246 && r - b >= 55 && r + 4 >= g);
    } else {
      const int gb = std::max(g, b);
      bias = (r > gb) ? (r - gb) : 0;
      satCore = (yv >= 236 && r >= 235 && r + 4 >= g && r + 4 >= b) ||
                (yv >= 205 && r >= 246 && r - b >= 55 && r + 4 >= g);
    }
    if (satCore) {
      whiteCoreBoost = yv;
    } else if (yv >= 215 && bias >= 8) {
      whiteCoreBoost = std::max(0, yv - 160);
    }
  }

  const int sc = std::min(255, std::max(chromaScore, whiteCoreBoost));
  const int ch = std::min(255, chromaScore);
  return static_cast<uint32_t>(yv) |
         (static_cast<uint32_t>(ch) << 8u) |
         (static_cast<uint32_t>(sc) << 16u);
}

struct Cand {
  float s = 0.0f;
  float u = 0.0f;
  float v = 0.0f;
  int sc = 0;
  int par = 0;
};

inline void insertOrMergeCandidate(
    Cand cand[8], int& foundN, float mergeSep,
    float sSub, float uPos, float vPos, int cSc, int parFlag) {
  bool merged = false;
  for (int fi = 0; fi < foundN; ++fi) {
    if (!merged && std::fabs(cand[fi].s - sSub) < mergeSep) {
      if (cSc > cand[fi].sc) {
        cand[fi] = {sSub, uPos, vPos, cSc, parFlag};
      }
      merged = true;
    }
  }
  if (!merged && foundN < 8) {
    cand[foundN] = {sSub, uPos, vPos, cSc, parFlag};
    foundN++;
  }
}

// Bit-for-bit faithful CPU port of `shaders/uw_plane_gate.comp` for high-res (> 2048) frames,
// avoiding the 3rd synchronous Vulkan submit/fence stall while reading cached 960x720 UW RAM.
inline void runPhase1CpuBitExact(
    const supervins::VkComputeHub::UwPlaneGateConfig& pc,
    const uint8_t* uwY,
    const uint8_t* uwU,
    const uint8_t* uwV,
    const std::vector<supervins::VkComputeHub::UwRayJob>& jobs,
    std::vector<supervins::VkComputeHub::UwRayResult>& outResults) {
  const size_t rawCount = jobs.size();
  outResults.resize(rawCount);

  const int profLen = std::min(MAX_GATE_PROF_LEN, 2 * pc.searchHalf + 1);
  const float invSmWsum = 1.0f / static_cast<float>((pc.smR + 1) * (pc.smR + 1));
  const int sepSplitMin = std::max(3, static_cast<int>(std::floor(3.5f * pc.uwScale + 0.5f)));
  const int sepForceMin = std::max(5, static_cast<int>(std::floor(5.5f * pc.uwScale + 0.5f)));
  const int perpOffsets[5] = {
      0, -pc.perpStep1, pc.perpStep1, -2 * pc.perpStep1, 2 * pc.perpStep1
  };

  const auto* jobsPtr = jobs.data();
  auto* outPtr = outResults.data();

  // Deduplicate YUV->RGB->HSV laser scoring across the narrow UW band around the projected stripe:
  // consecutive 4K Wide rays land ~0.25 px apart on 960x720 UW, so each UW pixel along the stripe
  // was previously scored 15-25x. Precomputing only the active per-row [rowXMin..rowXMax] strip in
  // parallel keeps 100% 0-ULP bit-exactness while cutting UW pixel scoring ~15x.
  const int lutH = std::max(0, pc.uwH - pc.yRowBase);
  const size_t lutTotal = static_cast<size_t>(lutH) * static_cast<size_t>(std::max(0, pc.uwW));
  const bool useLut = (rawCount >= 64u && lutH > 0 && pc.uwW > 0 && lutTotal <= 4000000u);
  thread_local std::vector<int> tlBaseXMin, tlBaseXMax, tlRowXMin, tlRowXMax, tlActiveRows;
  thread_local std::vector<uint32_t> tlPackedLut;
  const int* rowXMinPtr = nullptr;
  const int* rowXMaxPtr = nullptr;
  const uint32_t* lutPtr = nullptr;
  if (useLut) {
    const int reach = std::max(pc.searchHalf, std::max(pc.sh1, pc.sh2)) + 2 * pc.perpStep1 + 2;
    tlBaseXMin.assign(static_cast<size_t>(lutH), pc.uwW);
    tlBaseXMax.assign(static_cast<size_t>(lutH), -1);
    for (size_t i = 0; i < rawCount; ++i) {
      const auto& job = jobsPtr[i];
      if ((job.flags & 1u) == 0u) continue;
      const int vC = std::clamp(static_cast<int>(std::floor(job.vMid)) - pc.yRowBase, 0, lutH - 1);
      const int u0 = std::clamp(static_cast<int>(std::floor(job.uMid)) - reach, 0, pc.uwW - 1);
      const int u1 = std::clamp(static_cast<int>(std::ceil(job.uMid)) + reach, 0, pc.uwW - 1);
      if (u0 < tlBaseXMin[static_cast<size_t>(vC)]) tlBaseXMin[static_cast<size_t>(vC)] = u0;
      if (u1 > tlBaseXMax[static_cast<size_t>(vC)]) tlBaseXMax[static_cast<size_t>(vC)] = u1;
    }
    tlRowXMin.resize(static_cast<size_t>(lutH));
    tlRowXMax.resize(static_cast<size_t>(lutH));
    tlActiveRows.clear();
    const int reachY = reach + 1;
    for (int r = 0; r < lutH; ++r) {
      const int qLo = std::max(0, r - reachY);
      const int qHi = std::min(lutH - 1, r + reachY);
      int mn = pc.uwW;
      int mx = -1;
      for (int q = qLo; q <= qHi; ++q) {
        const int bMin = tlBaseXMin[static_cast<size_t>(q)];
        const int bMax = tlBaseXMax[static_cast<size_t>(q)];
        if (bMin < mn) mn = bMin;
        if (bMax > mx) mx = bMax;
      }
      tlRowXMin[static_cast<size_t>(r)] = mn;
      tlRowXMax[static_cast<size_t>(r)] = mx;
      if (mn <= mx) tlActiveRows.push_back(r);
    }
    if (tlPackedLut.size() < lutTotal) tlPackedLut.resize(lutTotal);
    const int* activePtr = tlActiveRows.data();
    rowXMinPtr = tlRowXMin.data();
    rowXMaxPtr = tlRowXMax.data();
    uint32_t* lutMut = tlPackedLut.data();
    high_res_laser_pool::parallelFor(tlActiveRows.size(), 16u, [&](size_t rb, size_t re) {
      for (size_t idx = rb; idx < re; ++idx) {
        const int r = activePtr[idx];
        const int yi = r + pc.yRowBase;
        const int x0 = rowXMinPtr[r];
        const int x1 = rowXMaxPtr[r];
        uint32_t* dstRow = lutMut + static_cast<size_t>(r) * static_cast<size_t>(pc.uwW);
        for (int xi = x0; xi <= x1; ++xi) {
          dstRow[xi] = sampleUwPlaneLaserPacked(pc, uwY, uwU, uwV, xi, yi);
        }
      }
    });
    lutPtr = lutMut;
  }

  high_res_laser_pool::parallelFor(rawCount, 128u, [&](size_t begin, size_t end) {
    auto samplePixel = [&](int xi, int yi) -> uint32_t {
      if (useLut) {
        if (xi < 0 || xi >= pc.uwW || yi < pc.yRowBase || yi >= pc.uwH) return 0u;
        const int r = yi - pc.yRowBase;
        if (xi >= rowXMinPtr[r] && xi <= rowXMaxPtr[r]) {
          return lutPtr[static_cast<size_t>(r) * static_cast<size_t>(pc.uwW) + static_cast<size_t>(xi)];
        }
      }
      return sampleUwPlaneLaserPacked(pc, uwY, uwU, uwV, xi, yi);
    };
    uint32_t pack[84];
    uint32_t perpPack[4];
    float en[84];
    float enSm[84];
    int bandPkK[81];
    float bandPkE[81];
    Cand cands[8];

    for (size_t i = begin; i < end; ++i) {
      const auto& job = jobsPtr[i];
      const bool validJob = (job.flags & 1u) != 0u;
      if (!validJob) {
        outPtr[i] = {};
        continue;
      }

    const float uMid = job.uMid;
    const float vMid = job.vMid;
    const float tx = job.tx;
    const float ty = job.ty;
    const bool wideParallelToEpi = (job.flags & 2u) != 0u;
    const float px = -ty;
    const float py = tx;

    int foundN = 0;
    bool hasClose = false;

    for (int pIdx = 0; pIdx < 5; ++pIdx) {
      const int po = perpOffsets[pIdx];
      const float bu = uMid + px * static_cast<float>(po);
      const float bv = vMid + py * static_cast<float>(po);

      uint32_t maxSc = 0u;
      for (int k = 0; k < profLen; ++k) {
        const int s = k - pc.searchHalf;
        const int xi = static_cast<int>(bu + tx * static_cast<float>(s) + 0.5f);
        const int yi = static_cast<int>(bv + ty * static_cast<float>(s) + 0.5f);
        const uint32_t packed = samplePixel(xi, yi);
        pack[k] = packed;
        const uint32_t sc = (packed >> 16u) & 0xFFu;
        if (sc > maxSc) maxSc = sc;
      }

      if (static_cast<int>(maxSc) >= MIN_UW_GATE_SCORE) {
        if (wideParallelToEpi) {
          for (int si = 0; si < 4; ++si) {
            const float dist = ((si & 1) == 0) ? static_cast<float>(pc.sh1) : static_cast<float>(pc.sh2);
            const float sgn = (si < 2) ? -1.0f : 1.0f;
            const int xi = static_cast<int>(bu + px * sgn * dist + 0.5f);
            const int yi = static_cast<int>(bv + py * sgn * dist + 0.5f);
            perpPack[si] = samplePixel(xi, yi);
          }
        }

        int b0 = 0;
        while (b0 < profLen) {
          if (unpackSc(pack[b0]) < MIN_UW_GATE_SCORE) {
            b0++;
          } else {
            int b1 = b0;
            while (b1 + 1 < profLen &&
                   (unpackSc(pack[b1 + 1]) >= MIN_UW_GATE_SCORE ||
                    (b1 + 2 < profLen && unpackSc(pack[b1 + 2]) >= MIN_UW_GATE_SCORE))) {
              b1++;
            }

            const int bgL = (b0 > 0) ? unpackY(pack[b0 - 1]) : unpackY(pack[0]);
            const int bgR = (b1 + 1 < profLen) ? unpackY(pack[b1 + 1]) : unpackY(pack[profLen - 1]);
            const float flatBg = static_cast<float>(std::max(bgL, bgR));
            for (int k = b0; k <= b1; ++k) {
              const uint32_t pk = pack[k];
              const int sc = unpackSc(pk);
              if (sc < MIN_UW_GATE_SCORE) {
                if (k > b0 && k < b1) {
                  const int yv = unpackY(pk);
                  const float yExc = std::max(0.0f, static_cast<float>(yv) - flatBg);
                  const int scL = unpackSc(pack[k - 1]);
                  const int scR = unpackSc(pack[k + 1]);
                  const float interpSc = 0.5f * static_cast<float>(std::min(scL, scR));
                  en[k] = 0.65f * interpSc + 4.0f * yExc;
                } else {
                  en[k] = 0.0f;
                }
              } else {
                const int ch = unpackCh(pk);
                const int yv = unpackY(pk);
                const float yExc = std::max(0.0f, static_cast<float>(yv) - flatBg);
                const float effSc = (sc > ch)
                    ? std::max(static_cast<float>(ch), std::min(static_cast<float>(sc), 5.0f * yExc))
                    : static_cast<float>(sc);
                en[k] = 0.65f * effSc + 4.0f * yExc;
              }
            }

            float bandMaxE = 0.0f;
            for (int k = b0; k <= b1; ++k) {
              if (unpackSc(pack[k]) < MIN_UW_GATE_SCORE && !(k > b0 && k < b1)) {
                enSm[k] = 0.0f;
              } else {
                float sum = 0.0f;
                for (int d = -pc.smR; d <= pc.smR; ++d) {
                  const int j = k + d;
                  const float ej = (j >= b0 && j <= b1) ? en[j] : 0.0f;
                  sum += static_cast<float>(pc.smR + 1 - std::abs(d)) * ej;
                }
                const float smVal = sum * invSmWsum;
                enSm[k] = smVal;
                if (smVal > bandMaxE) bandMaxE = smVal;
              }
            }

            int bpN = 0;
            int k = b0;
            while (k <= b1) {
              const float ek = enSm[k];
              if (ek <= 0.0f) {
                k++;
              } else {
                int kEnd = k;
                while (kEnd + 1 <= b1 && std::fabs(enSm[kEnd + 1] - ek) <= 0.5f) {
                  kEnd++;
                }
                const float el = (k > b0) ? enSm[k - 1] : 0.0f;
                const float er = (kEnd < b1) ? enSm[kEnd + 1] : 0.0f;
                if (ek >= el && ek >= er && (ek > el || ek > er || (k == b0 && kEnd == b1))) {
                  const int pkCenter = (k + kEnd) >> 1;
                  bool mergedPrev = false;
                  if (bpN > 0) {
                    const int prevK = bandPkK[bpN - 1];
                    const float prevE = bandPkE[bpN - 1];
                    float minVal = 1e30f;
                    int minY = 255;
                    for (int j = prevK; j <= pkCenter; ++j) {
                      if (enSm[j] < minVal) minVal = enSm[j];
                      const int yj = unpackY(pack[j]);
                      if (yj < minY) minY = yj;
                    }
                    const int yPrev = unpackY(pack[prevK]);
                    const int yCur = unpackY(pack[pkCenter]);
                    const int peakMinY = std::min(yPrev, yCur);
                    const int sep = pkCenter - prevK;
                    const float minPkE = std::min(prevE, ek);
                    const bool isHaloRing = ((yPrev >= yCur + 14 && minY >= yCur - 3) ||
                                             (yCur >= yPrev + 14 && minY >= yPrev - 3));
                    const bool distinctDoubleStripe =
                        (sep >= sepForceMin && minPkE >= 0.55f * bandMaxE && minVal <= 0.985f * minPkE) ||
                        (sep >= sepSplitMin && minPkE >= 0.42f * bandMaxE &&
                         (minVal <= 0.88f * minPkE || minY <= peakMinY - 20));
                    const bool shouldMerge = isHaloRing || (!distinctDoubleStripe && (minVal > 0.65f * minPkE));
                    if (shouldMerge) {
                      const bool takeCur = isHaloRing ? (yCur > yPrev) : (ek > prevE);
                      if (takeCur) {
                        bandPkK[bpN - 1] = pkCenter;
                        bandPkE[bpN - 1] = ek;
                      }
                      mergedPrev = true;
                    }
                  }
                  if (!mergedPrev) {
                    bandPkK[bpN] = pkCenter;
                    bandPkE[bpN] = ek;
                    bpN++;
                  }
                }
                k = kEnd + 1;
              }
            }

            if (bpN == 0) {
              int bestK = b0;
              for (int j = b0; j <= b1; ++j) {
                if (enSm[j] > enSm[bestK]) bestK = j;
              }
              bandPkK[0] = bestK;
              bandPkE[0] = enSm[bestK];
              bpN = 1;
            }

            for (int pi = 0; pi < bpN; ++pi) {
              const int pkK = bandPkK[pi];
              const float pkE = bandPkE[pi];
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

              const int kL1 = std::max(0, pkK - pc.sh1);
              const int kL2 = std::max(0, pkK - pc.sh2);
              const int kR1 = std::min(profLen - 1, pkK + pc.sh1);
              const int kR2 = std::min(profLen - 1, pkK + pc.sh2);

              int shL = std::min(unpackSc(pack[kL1]), unpackSc(pack[kL2]));
              int shR = std::min(unpackSc(pack[kR1]), unpackSc(pack[kR2]));
              int chL = std::min(unpackCh(pack[kL1]), unpackCh(pack[kL2]));
              int chR = std::min(unpackCh(pack[kR1]), unpackCh(pack[kR2]));
              int yL = std::min(unpackY(pack[kL1]), unpackY(pack[kL2]));
              int yR = std::min(unpackY(pack[kR1]), unpackY(pack[kR2]));

              if (pi > 0) {
                shL = std::min(shL, unpackSc(pack[leftBound]));
                chL = std::min(chL, unpackCh(pack[leftBound]));
                yL = std::min(yL, unpackY(pack[leftBound]));
              } else if (b0 > 0 && pkK - b0 <= pc.sh2) {
                shL = std::min(shL, unpackSc(pack[b0 - 1]));
                chL = std::min(chL, unpackCh(pack[b0 - 1]));
                yL = std::min(yL, unpackY(pack[b0 - 1]));
              }
              if (pi + 1 < bpN) {
                shR = std::min(shR, unpackSc(pack[rightBound]));
                chR = std::min(chR, unpackCh(pack[rightBound]));
                yR = std::min(yR, unpackY(pack[rightBound]));
              } else if (b1 + 1 < profLen && b1 - pkK <= pc.sh2) {
                shR = std::min(shR, unpackSc(pack[b1 + 1]));
                chR = std::min(chR, unpackCh(pack[b1 + 1]));
                yR = std::min(yR, unpackY(pack[b1 + 1]));
              }

              const int shMax = std::max(shL, shR);
              const int chMax = std::max(chL, chR);
              const int ySh = std::max(yL, yR);

              int peakSc = 0;
              int peakCh = 0;
              int peakY = 0;
              for (int j = leftBound; j <= rightBound; ++j) {
                const uint32_t pj = pack[j];
                peakSc = std::max(peakSc, unpackSc(pj));
                peakCh = std::max(peakCh, unpackCh(pj));
                peakY = std::max(peakY, unpackY(pj));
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
                  const int hLo = std::max(0, leftBound - pc.sh1);
                  const int hHi = std::min(profLen - 1, rightBound + pc.sh1);
                  for (int j = hLo; j <= hHi; ++j) {
                    if (unpackCh(pack[j]) >= 18) hasHalo = true;
                  }
                  if (!hasHalo) contrastOk = false;
                }
              }

              if (contrastOk) {
                int cLo = leftBound;
                float curMinL = pkE;
                for (int j = pkK - 1; j >= leftBound; --j) {
                  if (enSm[j] > curMinL + 2.0f) {
                    cLo = j + 1;
                    break;
                  } else if (enSm[j] < curMinL) {
                    curMinL = enSm[j];
                  }
                }
                int cHi = rightBound;
                float curMinR = pkE;
                for (int j = pkK + 1; j <= rightBound; ++j) {
                  if (enSm[j] > curMinR + 2.0f) {
                    cHi = j - 1;
                    break;
                  } else if (enSm[j] < curMinR) {
                    curMinR = enSm[j];
                  }
                }

                const float ped = 0.45f * pkE;
                float wsum = 0.0f;
                float msum = 0.0f;
                for (int j = cLo; j <= cHi; ++j) {
                  const float wv = enSm[j] - ped;
                  if (wv > 0.0f) {
                    wsum += wv;
                    msum += wv * static_cast<float>(j - pc.searchHalf);
                  }
                }
                const float sSub = (wsum > 0.0f) ? (msum / wsum) : static_cast<float>(pkK - pc.searchHalf);
                const int cSc = peakSc - std::abs(po) * 2;
                insertOrMergeCandidate(cands, foundN, pc.mergeSep, sSub, bu + tx * sSub, bv + ty * sSub, cSc, 0);
              }
            }
            b0 = b1 + 1;
          }
        }

        bool hasNearPeak = false;
        for (int fi = 0; fi < foundN; ++fi) {
          if (std::fabs(cands[fi].s) < 2.2f * pc.uwScale) hasNearPeak = true;
        }
        if (wideParallelToEpi && !hasNearPeak) {
          const int k0 = pc.searchHalf;
          const int v0 = unpackSc(pack[k0]);
          const int ch0 = unpackCh(pack[k0]);
          if (v0 >= MIN_UW_GATE_SCORE &&
              unpackSc(pack[k0 - pc.stepChk]) >= 12 &&
              unpackSc(pack[k0 + pc.stepChk]) >= 12) {
            const int pshL = std::min(unpackSc(perpPack[0]), unpackSc(perpPack[1]));
            const int pchL = std::min(unpackCh(perpPack[0]), unpackCh(perpPack[1]));
            const int pshR = std::min(unpackSc(perpPack[2]), unpackSc(perpPack[3]));
            const int pchR = std::min(unpackCh(perpPack[2]), unpackCh(perpPack[3]));
            const int psh = std::max(pshL, pshR);
            const int pch = std::max(pchL, pchR);
            if ((ch0 >= MIN_UW_GATE_SCORE && ch0 - pch >= MIN_UW_GATE_CONTRAST &&
                 pch <= static_cast<int>(static_cast<float>(ch0) * 0.80f)) ||
                (v0 - psh >= MIN_UW_GATE_CONTRAST &&
                 psh <= static_cast<int>(static_cast<float>(v0) * 0.80f))) {
              if (foundN < 8) {
                cands[foundN] = {0.0f, bu, bv, v0 - std::abs(po) * 2, 1};
                foundN++;
              }
            }
          }
        }

        for (int fi = 0; fi < foundN; ++fi) {
          if (std::fabs(cands[fi].s) <= pc.earlyExitCap) {
            hasClose = true;
          }
        }
      }

      if (hasClose) break;
    }

    for (int a = 1; a < foundN; ++a) {
      const Cand tmp = cands[a];
      int b = a - 1;
      while (b >= 0 && std::fabs(cands[b].s) > std::fabs(tmp.s)) {
        cands[b + 1] = cands[b];
        b--;
      }
      cands[b + 1] = tmp;
    }

    const int storeN = std::min(foundN, MAX_GATE_PEAKS);
    supervins::VkComputeHub::UwRayResult res{};
    res.pkCount = storeN;
    uint32_t mask = 0u;
    for (int k = 0; k < storeN; ++k) {
      res.pkSc[k] = cands[k].sc;
      res.pkS[k] = cands[k].s;
      res.pkU[k] = cands[k].u;
      res.pkV[k] = cands[k].v;
      if (cands[k].par != 0) mask |= (1u << k);
    }
    res.pkParMask = mask;
    outPtr[i] = res;
    }
  });
}

}  // namespace high_res_uw_gate
