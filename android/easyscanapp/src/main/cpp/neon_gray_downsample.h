#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace supervins {

namespace detail {

// Exact zero-phase 2x2 box average of two cached source rows (`srcW = dstW * 2`) into `dstRow`.
inline void box2x2Row(const uint8_t* r0, const uint8_t* r1, uint8_t* dstRow, int dstW) {
  int dx = 0;
#if defined(__aarch64__)
  for (; dx + 16 <= dstW; dx += 16) {
    const uint8x16x2_t t0 = vld2q_u8(r0 + dx * 2);
    const uint8x16x2_t t1 = vld2q_u8(r1 + dx * 2);
    uint16x8_t sLo = vaddl_u8(vget_low_u8(t0.val[0]), vget_low_u8(t0.val[1]));
    sLo = vaddw_u8(sLo, vget_low_u8(t1.val[0]));
    sLo = vaddw_u8(sLo, vget_low_u8(t1.val[1]));
    uint16x8_t sHi = vaddl_high_u8(t0.val[0], t0.val[1]);
    sHi = vaddw_high_u8(sHi, t1.val[0]);
    sHi = vaddw_high_u8(sHi, t1.val[1]);
    vst1q_u8(dstRow + dx, vcombine_u8(vrshrn_n_u16(sLo, 2), vrshrn_n_u16(sHi, 2)));
  }
#endif
  for (; dx < dstW; ++dx) {
    const int sx = dx * 2;
    const int s = static_cast<int>(r0[sx]) + static_cast<int>(r0[sx + 1]) +
                  static_cast<int>(r1[sx]) + static_cast<int>(r1[sx + 1]);
    dstRow[dx] = static_cast<uint8_t>((s + 2) >> 2);
  }
}

// Exact zero-phase 3x3 box average of three cached source rows (`srcW = dstW * 3`) into `dstRow`.
inline void box3x3Row(const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, uint8_t* dstRow, int dstW) {
  int dx = 0;
#if defined(__aarch64__)
  for (; dx + 16 <= dstW; dx += 16) {
    const uint8x16x3_t t0 = vld3q_u8(r0 + dx * 3);
    const uint8x16x3_t t1 = vld3q_u8(r1 + dx * 3);
    const uint8x16x3_t t2 = vld3q_u8(r2 + dx * 3);
    uint16x8_t sLo = vaddl_u8(vget_low_u8(t0.val[0]), vget_low_u8(t0.val[1]));
    sLo = vaddw_u8(sLo, vget_low_u8(t0.val[2]));
    sLo = vaddw_u8(sLo, vget_low_u8(t1.val[0]));
    sLo = vaddw_u8(sLo, vget_low_u8(t1.val[1]));
    sLo = vaddw_u8(sLo, vget_low_u8(t1.val[2]));
    sLo = vaddw_u8(sLo, vget_low_u8(t2.val[0]));
    sLo = vaddw_u8(sLo, vget_low_u8(t2.val[1]));
    sLo = vaddw_u8(sLo, vget_low_u8(t2.val[2]));

    uint16x8_t sHi = vaddl_high_u8(t0.val[0], t0.val[1]);
    sHi = vaddw_high_u8(sHi, t0.val[2]);
    sHi = vaddw_high_u8(sHi, t1.val[0]);
    sHi = vaddw_high_u8(sHi, t1.val[1]);
    sHi = vaddw_high_u8(sHi, t1.val[2]);
    sHi = vaddw_high_u8(sHi, t2.val[0]);
    sHi = vaddw_high_u8(sHi, t2.val[1]);
    sHi = vaddw_high_u8(sHi, t2.val[2]);

    const uint16x8_t qLo = vreinterpretq_u16_s16(vqrdmulhq_n_s16(vreinterpretq_s16_u16(sLo), 3641));
    const uint16x8_t qHi = vreinterpretq_u16_s16(vqrdmulhq_n_s16(vreinterpretq_s16_u16(sHi), 3641));
    vst1q_u8(dstRow + dx, vcombine_u8(vmovn_u16(qLo), vmovn_u16(qHi)));
  }
#endif
  for (; dx < dstW; ++dx) {
    const int sx = dx * 3;
    const int s = static_cast<int>(r0[sx]) + static_cast<int>(r0[sx + 1]) + static_cast<int>(r0[sx + 2]) +
                  static_cast<int>(r1[sx]) + static_cast<int>(r1[sx + 1]) + static_cast<int>(r1[sx + 2]) +
                  static_cast<int>(r2[sx]) + static_cast<int>(r2[sx + 1]) + static_cast<int>(r2[sx + 2]);
    dstRow[dx] = static_cast<uint8_t>((s * 7282 + 32768) >> 16);
  }
}

// Exact zero-phase 4x4 box average of four cached source rows (`srcW = dstW * 4`) into `dstRow`.
inline void box4x4Row(
    const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    uint8_t* dstRow, int dstW) {
  int dx = 0;
#if defined(__aarch64__)
  for (; dx + 16 <= dstW; dx += 16) {
    const uint8x16x4_t t0 = vld4q_u8(r0 + dx * 4);
    const uint8x16x4_t t1 = vld4q_u8(r1 + dx * 4);
    const uint8x16x4_t t2 = vld4q_u8(r2 + dx * 4);
    const uint8x16x4_t t3 = vld4q_u8(r3 + dx * 4);
    uint16x8_t sLo = vaddl_u8(vget_low_u8(t0.val[0]), vget_low_u8(t0.val[1]));
    sLo = vaddw_u8(sLo, vget_low_u8(t0.val[2]));
    sLo = vaddw_u8(sLo, vget_low_u8(t0.val[3]));
    sLo = vaddw_u8(sLo, vget_low_u8(t1.val[0]));
    sLo = vaddw_u8(sLo, vget_low_u8(t1.val[1]));
    sLo = vaddw_u8(sLo, vget_low_u8(t1.val[2]));
    sLo = vaddw_u8(sLo, vget_low_u8(t1.val[3]));
    sLo = vaddw_u8(sLo, vget_low_u8(t2.val[0]));
    sLo = vaddw_u8(sLo, vget_low_u8(t2.val[1]));
    sLo = vaddw_u8(sLo, vget_low_u8(t2.val[2]));
    sLo = vaddw_u8(sLo, vget_low_u8(t2.val[3]));
    sLo = vaddw_u8(sLo, vget_low_u8(t3.val[0]));
    sLo = vaddw_u8(sLo, vget_low_u8(t3.val[1]));
    sLo = vaddw_u8(sLo, vget_low_u8(t3.val[2]));
    sLo = vaddw_u8(sLo, vget_low_u8(t3.val[3]));

    uint16x8_t sHi = vaddl_high_u8(t0.val[0], t0.val[1]);
    sHi = vaddw_high_u8(sHi, t0.val[2]);
    sHi = vaddw_high_u8(sHi, t0.val[3]);
    sHi = vaddw_high_u8(sHi, t1.val[0]);
    sHi = vaddw_high_u8(sHi, t1.val[1]);
    sHi = vaddw_high_u8(sHi, t1.val[2]);
    sHi = vaddw_high_u8(sHi, t1.val[3]);
    sHi = vaddw_high_u8(sHi, t2.val[0]);
    sHi = vaddw_high_u8(sHi, t2.val[1]);
    sHi = vaddw_high_u8(sHi, t2.val[2]);
    sHi = vaddw_high_u8(sHi, t2.val[3]);
    sHi = vaddw_high_u8(sHi, t3.val[0]);
    sHi = vaddw_high_u8(sHi, t3.val[1]);
    sHi = vaddw_high_u8(sHi, t3.val[2]);
    sHi = vaddw_high_u8(sHi, t3.val[3]);

    vst1q_u8(dstRow + dx, vcombine_u8(vrshrn_n_u16(sLo, 4), vrshrn_n_u16(sHi, 4)));
  }
#endif
  for (; dx < dstW; ++dx) {
    const int sx = dx * 4;
    const int s =
        static_cast<int>(r0[sx]) + static_cast<int>(r0[sx + 1]) + static_cast<int>(r0[sx + 2]) + static_cast<int>(r0[sx + 3]) +
        static_cast<int>(r1[sx]) + static_cast<int>(r1[sx + 1]) + static_cast<int>(r1[sx + 2]) + static_cast<int>(r1[sx + 3]) +
        static_cast<int>(r2[sx]) + static_cast<int>(r2[sx + 1]) + static_cast<int>(r2[sx + 2]) + static_cast<int>(r2[sx + 3]) +
        static_cast<int>(r3[sx]) + static_cast<int>(r3[sx + 1]) + static_cast<int>(r3[sx + 2]) + static_cast<int>(r3[sx + 3]);
    dstRow[dx] = static_cast<uint8_t>((s + 8) >> 4);
  }
}

// Horizontal 2x box (`srcW = outW * 2`) on a single L1-cached row: exact zero-phase pixel center.
inline void horizBox2xRow(const uint8_t* r, uint8_t* out, int outW) {
  int j = 0;
#if defined(__aarch64__)
  for (; j + 16 <= outW; j += 16) {
    const uint8x16x2_t t = vld2q_u8(r + j * 2);
    vst1q_u8(out + j, vrhaddq_u8(t.val[0], t.val[1]));
  }
#endif
  for (; j < outW; ++j) {
    out[j] = static_cast<uint8_t>((static_cast<int>(r[j * 2]) + static_cast<int>(r[j * 2 + 1]) + 1) >> 1);
  }
}

// Fused horizontal 2x box (`srcW = outW * 2`) + vertical linear blend (`wy` in 1..255, `wy0 = 256 - wy`)
// across two L1-cached source rows in ONE pass (4x2 = 8-pixel anti-aliased zero-phase footprint).
inline void horizBox2xAndVertBlend(
    const uint8_t* r0, const uint8_t* r1, uint8_t wy0, uint8_t wy,
    uint8_t* out, int outW) {
  int j = 0;
#if defined(__aarch64__)
  const uint8x8_t vWy0 = vdup_n_u8(wy0);
  const uint8x8_t vWy = vdup_n_u8(wy);
  for (; j + 16 <= outW; j += 16) {
    const uint8x16x2_t t0 = vld2q_u8(r0 + j * 2);
    const uint8x16x2_t t1 = vld2q_u8(r1 + j * 2);
    const uint8x16_t h0 = vrhaddq_u8(t0.val[0], t0.val[1]);
    const uint8x16_t h1 = vrhaddq_u8(t1.val[0], t1.val[1]);
    const uint16x8_t lo = vmlal_u8(vmull_u8(vget_low_u8(h0), vWy0), vget_low_u8(h1), vWy);
    const uint16x8_t hi = vmlal_u8(vmull_u8(vget_high_u8(h0), vWy0), vget_high_u8(h1), vWy);
    vst1q_u8(out + j, vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8)));
  }
#endif
  for (; j < outW; ++j) {
    const int h0 = (static_cast<int>(r0[j * 2]) + static_cast<int>(r0[j * 2 + 1]) + 1) >> 1;
    const int h1 = (static_cast<int>(r1[j * 2]) + static_cast<int>(r1[j * 2 + 1]) + 1) >> 1;
    out[j] = static_cast<uint8_t>((h0 * wy0 + h1 * wy + 128) >> 8);
  }
}

// Vertical linear blend (`wy` in 1..255, `wy0 = 256 - wy`) of two L1-cached rows of width `w`.
inline void vertBlendRow(
    const uint8_t* r0, const uint8_t* r1, uint8_t wy0, uint8_t wy,
    uint8_t* out, int w) {
  int x = 0;
#if defined(__aarch64__)
  const uint8x8_t vWy0 = vdup_n_u8(wy0);
  const uint8x8_t vWy = vdup_n_u8(wy);
  for (; x + 16 <= w; x += 16) {
    const uint8x16_t a = vld1q_u8(r0 + x);
    const uint8x16_t b = vld1q_u8(r1 + x);
    const uint16x8_t lo = vmlal_u8(vmull_u8(vget_low_u8(a), vWy0), vget_low_u8(b), vWy);
    const uint16x8_t hi = vmlal_u8(vmull_u8(vget_high_u8(a), vWy0), vget_high_u8(b), vWy);
    vst1q_u8(out + x, vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8)));
  }
#endif
  for (; x < w; ++x) {
    out[x] = static_cast<uint8_t>((static_cast<int>(r0[x]) * wy0 + static_cast<int>(r1[x]) * wy + 128) >> 8);
  }
}

// Precomputed zero-phase 2-tap horizontal bilinear plan for `1.0 < effW / dstW <= 2.75`.
// Every 16-pixel output chunk spans <= 44 source bytes, fitting strictly inside a single
// 48-byte ARM64 NEON `vqtbl3q_u8` lookup (faster & half the ops of 4-tap `vqtbl4q_u8`).
// Uses exact identity `s0 * (255 - w1) + s0 + s1 * w1 == s0 * (256 - w1) + s1 * w1` so
// w1 in [0..255] never overflows uint8_t and maps exact integers (w1 == 0) bit-identically.
struct BilinHorizPlan {
  int effW = 0;
  int dstW = 0;
  int dstWPad = 0;
  int numChunks = 0;
  bool valid = false;
  std::vector<int> chunkBase;
  std::vector<uint8_t> idx0, idx1;
  std::vector<uint8_t> w0m1, w1;

  void build(int inW, int outW) {
    effW = inW;
    dstW = outW;
    valid = false;
    if (inW <= outW || outW <= 0) return;
    const double scale = static_cast<double>(inW) / static_cast<double>(outW);
    if (scale > 2.85) return;

    dstWPad = (outW + 15) & ~15;
    numChunks = dstWPad / 16;
    chunkBase.assign(static_cast<size_t>(numChunks), 0);
    idx0.assign(static_cast<size_t>(dstWPad), 0);
    idx1.assign(static_cast<size_t>(dstWPad), 0);
    w0m1.assign(static_cast<size_t>(dstWPad), 255);
    w1.assign(static_cast<size_t>(dstWPad), 0);

    std::vector<int> ix0Arr(static_cast<size_t>(outW), 0);
    std::vector<int> ix1Arr(static_cast<size_t>(outW), 0);
    std::vector<uint8_t> w1Arr(static_cast<size_t>(outW), 0);

    for (int dx = 0; dx < outW; ++dx) {
      const double sx = std::clamp((static_cast<double>(dx) + 0.5) * scale - 0.5,
                                   0.0, static_cast<double>(inW - 1));
      int i0 = static_cast<int>(std::floor(sx));
      int i1 = std::min(inW - 1, i0 + 1);
      int q = static_cast<int>(std::lround((sx - static_cast<double>(i0)) * 256.0));
      if (q >= 256) {
        i0 = i1;
        q = 0;
      } else if (q < 0) {
        q = 0;
      }
      ix0Arr[static_cast<size_t>(dx)] = i0;
      ix1Arr[static_cast<size_t>(dx)] = i1;
      w1Arr[static_cast<size_t>(dx)] = static_cast<uint8_t>(q);
    }

    for (int c = 0; c < numChunks; ++c) {
      const int dx0 = c * 16;
      const int base = ix0Arr[static_cast<size_t>(dx0)];
      chunkBase[static_cast<size_t>(c)] = base;
      for (int i = 0; i < 16; ++i) {
        const int dx = dx0 + i;
        if (dx >= outW) break;
        const int o0 = ix0Arr[static_cast<size_t>(dx)] - base;
        const int o1 = ix1Arr[static_cast<size_t>(dx)] - base;
        if (o0 < 0 || o0 > 47 || o1 < 0 || o1 > 47) return;
        const size_t u = static_cast<size_t>(dx);
        idx0[u] = static_cast<uint8_t>(o0);
        idx1[u] = static_cast<uint8_t>(o1);
        w1[u] = w1Arr[u];
        w0m1[u] = static_cast<uint8_t>(255u - w1Arr[u]);
      }
    }
    valid = true;
  }
};

// 4-slot thread-local plan cache so alternating 4000->960 and 4000->1920 NEVER rebuilds tables.
inline const BilinHorizPlan* getCachedBilinPlan(int effW, int dstW) {
  thread_local std::array<BilinHorizPlan, 4> cache;
  thread_local int nextVictim = 0;
  for (auto& p : cache) {
    if (p.effW == effW && p.dstW == dstW) {
      return p.valid ? &p : nullptr;
    }
  }
  BilinHorizPlan& slot = cache[static_cast<size_t>(nextVictim)];
  nextVictim = (nextVictim + 1) & 3;
  slot.build(effW, dstW);
  return slot.valid ? &slot : nullptr;
}

// Runs 2-tap zero-phase horizontal bilinear on a cached, >= (effW + 48)-byte padded row.
inline void bilinHorizRow(const uint8_t* effRow, const BilinHorizPlan& plan, uint8_t* dstRow) {
  const int nChunks = plan.numChunks;
  const int dstW = plan.dstW;
#if defined(__aarch64__)
  const int fullChunks = dstW / 16;
  for (int c = 0; c < fullChunks; ++c) {
    const int dx = c * 16;
    const uint8_t* p = effRow + plan.chunkBase[static_cast<size_t>(c)];
    const uint8x16x3_t tbl = {{
        vld1q_u8(p),
        vld1q_u8(p + 16),
        vld1q_u8(p + 32),
    }};
    const uint8x16_t s0 = vqtbl3q_u8(tbl, vld1q_u8(plan.idx0.data() + dx));
    const uint8x16_t s1 = vqtbl3q_u8(tbl, vld1q_u8(plan.idx1.data() + dx));
    const uint8x16_t kw0m1 = vld1q_u8(plan.w0m1.data() + dx);
    const uint8x16_t kw1 = vld1q_u8(plan.w1.data() + dx);

    uint16x8_t lo = vmull_u8(vget_low_u8(s0), vget_low_u8(kw0m1));
    lo = vaddw_u8(lo, vget_low_u8(s0));
    lo = vmlal_u8(lo, vget_low_u8(s1), vget_low_u8(kw1));

    uint16x8_t hi = vmull_high_u8(s0, kw0m1);
    hi = vaddw_high_u8(hi, s0);
    hi = vmlal_high_u8(hi, s1, kw1);

    vst1q_u8(dstRow + dx, vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8)));
  }
  if (fullChunks < nChunks) {
    const int c = fullChunks;
    const int dx0 = c * 16;
    const uint8_t* p = effRow + plan.chunkBase[static_cast<size_t>(c)];
    for (int dx = dx0; dx < dstW; ++dx) {
      const size_t u = static_cast<size_t>(dx);
      const int v0 = p[plan.idx0[u]];
      const int v1 = p[plan.idx1[u]];
      const int k1 = plan.w1[u];
      dstRow[u] = static_cast<uint8_t>((v0 * (256 - k1) + v1 * k1 + 128) >> 8);
    }
  }
#else
  for (int c = 0; c < nChunks; ++c) {
    const int dx0 = c * 16;
    const uint8_t* p = effRow + plan.chunkBase[static_cast<size_t>(c)];
    const int lim = std::min(dx0 + 16, dstW);
    for (int dx = dx0; dx < lim; ++dx) {
      const size_t u = static_cast<size_t>(dx);
      const int v0 = p[plan.idx0[u]];
      const int v1 = p[plan.idx1[u]];
      const int k1 = plan.w1[u];
      dstRow[u] = static_cast<uint8_t>((v0 * (256 - k1) + v1 * k1 + 128) >> 8);
    }
  }
#endif
}

}  // namespace detail

/**
 * Single-pass streaming zero-phase ARM64 NEON grayscale downsampler.
 *
 * Tuned for Camera2 uncached Gralloc DMA-BUF Y planes (e.g. `4000x3000` / `4080x3060` ->
 * `960x720` or `1920x1440`) on mobile cores:
 * - Exact integer 2x2 / 3x3 / 4x4 ratios run dedicated NEON `vld2/3/4q_u8` box kernels.
 * - Fractional ratios up to 5.5x read ONLY the 2 bracketing rows per output row sequentially
 *   via `memcpy` into L1 cache (52% less uncached Gralloc traffic at 4x: 1440 vs 3000 rows!),
 *   fuse optional zero-phase 2x horizontal box + vertical linear blend in L1, and finish with
 *   a 2-tap `vqtbl3q_u8` horizontal pass backed by a 4-slot thread-local plan cache.
 * - Zero pixel-center phase error (0.000 px shift) matching OpenCV & `scaleIntrinsicsForVio`.
 */
inline bool downsampleGrayStreamingNeon(
    const uint8_t* src, int srcStride, int srcW, int srcH,
    uint8_t* dst, int dstW, int dstH,
    bool srcIsUncached) {
  if (!src || !dst || srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0 || srcStride < srcW) {
    return false;
  }

  // Path 0: Exact identity copy (sequential stride-strip).
  if (srcW == dstW && srcH == dstH) {
    if (srcStride == dstW) {
      std::memcpy(dst, src, static_cast<size_t>(dstW) * static_cast<size_t>(dstH));
    } else {
      for (int y = 0; y < dstH; ++y) {
        std::memcpy(dst + static_cast<size_t>(y) * dstW,
                    src + static_cast<size_t>(y) * srcStride,
                    static_cast<size_t>(dstW));
      }
    }
    return true;
  }

  // Thread-local L1-hot row staging buffers (zero per-frame heap allocations).
  thread_local std::vector<uint8_t> rawStrip0, rawStrip1, rawStrip2, rawStrip3;
  auto ensureRaw = [&](std::vector<uint8_t>& v, size_t n) {
    if (v.size() < n) v.resize(n);
  };
  auto loadRow = [&](const uint8_t* rowPtr, std::vector<uint8_t>& scratch, int w) -> const uint8_t* {
    if (!srcIsUncached) return rowPtr;
    ensureRaw(scratch, static_cast<size_t>(w));
    std::memcpy(scratch.data(), rowPtr, static_cast<size_t>(w));
    return scratch.data();
  };

  // Path 1: Exact 2x2 zero-phase box (e.g. 1920x1440 -> 960x720, 1280x960 -> 640x480).
  if (srcW == dstW * 2 && srcH == dstH * 2) {
    for (int dy = 0; dy < dstH; ++dy) {
      const uint8_t* s0 = src + static_cast<size_t>(dy * 2) * srcStride;
      const uint8_t* r0 = loadRow(s0, rawStrip0, srcW);
      const uint8_t* r1 = loadRow(s0 + srcStride, rawStrip1, srcW);
      detail::box2x2Row(r0, r1, dst + static_cast<size_t>(dy) * dstW, dstW);
    }
    return true;
  }

  // Path 2: Exact 3x3 zero-phase box (e.g. 1920x1440 -> 640x480).
  if (srcW == dstW * 3 && srcH == dstH * 3) {
    for (int dy = 0; dy < dstH; ++dy) {
      const uint8_t* s0 = src + static_cast<size_t>(dy * 3) * srcStride;
      const uint8_t* r0 = loadRow(s0, rawStrip0, srcW);
      const uint8_t* r1 = loadRow(s0 + srcStride, rawStrip1, srcW);
      const uint8_t* r2 = loadRow(s0 + static_cast<size_t>(srcStride) * 2u, rawStrip2, srcW);
      detail::box3x3Row(r0, r1, r2, dst + static_cast<size_t>(dy) * dstW, dstW);
    }
    return true;
  }

  // Path 3: Exact 4x4 zero-phase box (e.g. 3840x2880 -> 960x720).
  if (srcW == dstW * 4 && srcH == dstH * 4) {
    for (int dy = 0; dy < dstH; ++dy) {
      const uint8_t* s0 = src + static_cast<size_t>(dy * 4) * srcStride;
      const uint8_t* r0 = loadRow(s0, rawStrip0, srcW);
      const uint8_t* r1 = loadRow(s0 + srcStride, rawStrip1, srcW);
      const uint8_t* r2 = loadRow(s0 + static_cast<size_t>(srcStride) * 2u, rawStrip2, srcW);
      const uint8_t* r3 = loadRow(s0 + static_cast<size_t>(srcStride) * 3u, rawStrip3, srcW);
      detail::box4x4Row(r0, r1, r2, r3, dst + static_cast<size_t>(dy) * dstW, dstW);
    }
    return true;
  }

  // Path 4: Fast 2-row streaming zero-phase NEON downsampler (1.01x .. 5.5x).
  // For >= 2.8x horizontal downscales with even srcW (e.g. 4000->960, 4080->960, 3264->960),
  // fuse an exact zero-phase 2x horizontal box with the vertical blend in L1 (4x2 footprint),
  // reading ONLY the 2 bracketing rows per output row (~52% less uncached Gralloc traffic!).
  if (srcW <= dstW || srcH <= dstH) {
    return false;
  }
  const double scaleXRaw = static_cast<double>(srcW) / static_cast<double>(dstW);
  const bool horizPreHalf = ((srcW & 1) == 0) && (scaleXRaw > 2.75);
  const int effW = horizPreHalf ? (srcW >> 1) : srcW;
  const detail::BilinHorizPlan* plan = detail::getCachedBilinPlan(effW, dstW);
  if (!plan) {
    return false;
  }

  const double scaleY = static_cast<double>(srcH) / static_cast<double>(dstH);
  thread_local std::vector<uint8_t> blendRow;
  ensureRaw(rawStrip0, static_cast<size_t>(srcW + 48));
  ensureRaw(rawStrip1, static_cast<size_t>(srcW + 48));
  ensureRaw(blendRow, static_cast<size_t>(effW + 48));

  // 2-slot L1 cache of recently copied Gralloc rows so shared boundary rows are NEVER re-read.
  int slotRowIdx[2] = {-1, -1};
  std::vector<uint8_t>* slotBuf[2] = {&rawStrip0, &rawStrip1};
  int nextSlot = 0;

  auto fetchSrcRow = [&](int sy) -> const uint8_t* {
    if (!srcIsUncached) {
      return src + static_cast<size_t>(sy) * srcStride;
    }
    if (slotRowIdx[0] == sy) return slotBuf[0]->data();
    if (slotRowIdx[1] == sy) return slotBuf[1]->data();
    const int s = nextSlot;
    nextSlot = 1 - nextSlot;
    uint8_t* dstB = slotBuf[s]->data();
    std::memcpy(dstB, src + static_cast<size_t>(sy) * srcStride, static_cast<size_t>(srcW));
    std::memset(dstB + srcW, dstB[srcW - 1], 48u);
    slotRowIdx[s] = sy;
    return dstB;
  };

  for (int dy = 0; dy < dstH; ++dy) {
    const double sy = std::clamp((static_cast<double>(dy) + 0.5) * scaleY - 0.5,
                                 0.0, static_cast<double>(srcH - 1));
    const int iy0 = static_cast<int>(std::floor(sy));
    const int iy1 = std::min(srcH - 1, iy0 + 1);
    const int wy = std::clamp(static_cast<int>(std::lround((sy - static_cast<double>(iy0)) * 256.0)), 0, 256);

    const uint8_t* rowForHoriz = nullptr;
    if (wy == 0 || iy0 == iy1) {
      const uint8_t* r0 = fetchSrcRow(iy0);
      if (horizPreHalf) {
        detail::horizBox2xRow(r0, blendRow.data(), effW);
        std::memset(blendRow.data() + effW, blendRow[static_cast<size_t>(effW - 1)], 48u);
        rowForHoriz = blendRow.data();
      } else if (!srcIsUncached && (iy0 == srcH - 1 || srcStride < effW + 48)) {
        std::memcpy(blendRow.data(), r0, static_cast<size_t>(effW));
        std::memset(blendRow.data() + effW, blendRow[static_cast<size_t>(effW - 1)], 48u);
        rowForHoriz = blendRow.data();
      } else {
        rowForHoriz = r0;
      }
    } else if (wy == 256) {
      const uint8_t* r1 = fetchSrcRow(iy1);
      if (horizPreHalf) {
        detail::horizBox2xRow(r1, blendRow.data(), effW);
        std::memset(blendRow.data() + effW, blendRow[static_cast<size_t>(effW - 1)], 48u);
        rowForHoriz = blendRow.data();
      } else if (!srcIsUncached && (iy1 == srcH - 1 || srcStride < effW + 48)) {
        std::memcpy(blendRow.data(), r1, static_cast<size_t>(effW));
        std::memset(blendRow.data() + effW, blendRow[static_cast<size_t>(effW - 1)], 48u);
        rowForHoriz = blendRow.data();
      } else {
        rowForHoriz = r1;
      }
    } else {
      const uint8_t* r0 = fetchSrcRow(iy0);
      const uint8_t* r1 = fetchSrcRow(iy1);
      const uint8_t wyU8 = static_cast<uint8_t>(wy);
      const uint8_t wy0U8 = static_cast<uint8_t>(256 - wy);
      if (horizPreHalf) {
        detail::horizBox2xAndVertBlend(r0, r1, wy0U8, wyU8, blendRow.data(), effW);
      } else {
        detail::vertBlendRow(r0, r1, wy0U8, wyU8, blendRow.data(), effW);
      }
      std::memset(blendRow.data() + effW, blendRow[static_cast<size_t>(effW - 1)], 48u);
      rowForHoriz = blendRow.data();
    }

    detail::bilinHorizRow(rowForHoriz, *plan, dst + static_cast<size_t>(dy) * dstW);
  }
  return true;
}

}  // namespace supervins
