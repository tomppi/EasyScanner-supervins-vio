#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "cpu_topology.h"

namespace supervins {

inline int pyrReflect101(int i, int n) {
  if (n <= 1) return 0;
  if (i < 0) i = -i;
  if (i >= n) i = 2 * n - 2 - i;
  return std::clamp(i, 0, n - 1);
}

/// Fills one padded `whole_img` row `[0 .. w + 2*win)` from `src_row[0 .. w)` using exact
/// `BORDER_REFLECT_101` left/right reflection.
inline void fillPaddedPyrImgRow(uint8_t* dst_row, const uint8_t* src_row, int w, int win) {
  uint8_t* interior = dst_row + win;
  std::memcpy(interior, src_row, static_cast<size_t>(w));
  for (int b = 1; b <= win; ++b) {
    dst_row[win - b] = interior[pyrReflect101(-b, w)];
    dst_row[win + w - 1 + b] = interior[pyrReflect101(w - 1 + b, w)];
  }
}

/// Computes OpenCV `CV_16SC2` Scharr `[dIx, dIy]` over horizontal span `[x0, x1)` (`0 <= x0 < x1 <= w`)
/// directly from three already `BORDER_REFLECT_101`-padded `whole_img` interior row pointers (`rm1`, `r0`,
/// `rp1`, each pointing to column `win`, so `r[-1]` and `r[w]` already contain the exact reflected border
/// pixels!). Zero boundary special cases and 100.000% bit-identical to full-frame OpenCV Scharr.
inline void computeScharrSpanFromPaddedRow(
    const uint8_t* rm1,
    const uint8_t* r0,
    const uint8_t* rp1,
    int x0,
    int x1,
    int16_t* dst) {
  int x = x0;
#if defined(__aarch64__)
  for (; x + 16 <= x1; x += 16) {
    const uint8x16_t a0 = vld1q_u8(rm1 + x - 1);
    const uint8x16_t b0 = vld1q_u8(rm1 + x);
    const uint8x16_t c0 = vld1q_u8(rm1 + x + 1);
    const uint8x16_t a1 = vld1q_u8(r0 + x - 1);
    const uint8x16_t c1 = vld1q_u8(r0 + x + 1);
    const uint8x16_t a2 = vld1q_u8(rp1 + x - 1);
    const uint8x16_t b2 = vld1q_u8(rp1 + x);
    const uint8x16_t c2 = vld1q_u8(rp1 + x + 1);

    {
      const int16x8_t dx_top = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(c0), vget_low_u8(a0)));
      const int16x8_t dx_bot = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(c2), vget_low_u8(a2)));
      const int16x8_t dx_mid = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(c1), vget_low_u8(a1)));
      const int16x8_t dIx = vmlaq_n_s16(vmulq_n_s16(vaddq_s16(dx_top, dx_bot), 3), dx_mid, 10);

      const int16x8_t dy_lft = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(a2), vget_low_u8(a0)));
      const int16x8_t dy_rgt = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(c2), vget_low_u8(c0)));
      const int16x8_t dy_mid = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(b2), vget_low_u8(b0)));
      const int16x8_t dIy = vmlaq_n_s16(vmulq_n_s16(vaddq_s16(dy_lft, dy_rgt), 3), dy_mid, 10);

      int16x8x2_t pair;
      pair.val[0] = dIx;
      pair.val[1] = dIy;
      vst2q_s16(dst + x * 2, pair);
    }
    {
      const int16x8_t dx_top = vreinterpretq_s16_u16(vsubl_high_u8(c0, a0));
      const int16x8_t dx_bot = vreinterpretq_s16_u16(vsubl_high_u8(c2, a2));
      const int16x8_t dx_mid = vreinterpretq_s16_u16(vsubl_high_u8(c1, a1));
      const int16x8_t dIx = vmlaq_n_s16(vmulq_n_s16(vaddq_s16(dx_top, dx_bot), 3), dx_mid, 10);

      const int16x8_t dy_lft = vreinterpretq_s16_u16(vsubl_high_u8(a2, a0));
      const int16x8_t dy_rgt = vreinterpretq_s16_u16(vsubl_high_u8(c2, c0));
      const int16x8_t dy_mid = vreinterpretq_s16_u16(vsubl_high_u8(b2, b0));
      const int16x8_t dIy = vmlaq_n_s16(vmulq_n_s16(vaddq_s16(dy_lft, dy_rgt), 3), dy_mid, 10);

      int16x8x2_t pair;
      pair.val[0] = dIx;
      pair.val[1] = dIy;
      vst2q_s16(dst + (x + 8) * 2, pair);
    }
  }
#endif
#if defined(__aarch64__) || defined(__ARM_NEON)
  for (; x + 8 <= x1; x += 8) {
    const int16x8_t v00 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rm1 + x - 1)));
    const int16x8_t v01 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rm1 + x)));
    const int16x8_t v02 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rm1 + x + 1)));
    const int16x8_t v10 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + x - 1)));
    const int16x8_t v12 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + x + 1)));
    const int16x8_t v20 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rp1 + x - 1)));
    const int16x8_t v21 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rp1 + x)));
    const int16x8_t v22 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rp1 + x + 1)));

    const int16x8_t dx_tb = vaddq_s16(vsubq_s16(v02, v00), vsubq_s16(v22, v20));
    const int16x8_t dx_m  = vsubq_s16(v12, v10);
    const int16x8_t dIx   = vmlaq_n_s16(vmulq_n_s16(dx_tb, 3), dx_m, 10);

    const int16x8_t dy_lr = vaddq_s16(vsubq_s16(v20, v00), vsubq_s16(v22, v02));
    const int16x8_t dy_m  = vsubq_s16(v21, v01);
    const int16x8_t dIy   = vmlaq_n_s16(vmulq_n_s16(dy_lr, 3), dy_m, 10);

    int16x8x2_t pair;
    pair.val[0] = dIx;
    pair.val[1] = dIy;
    vst2q_s16(dst + x * 2, pair);
  }
#endif
  for (; x < x1; ++x) {
    const int p00 = rm1[x - 1], p01 = rm1[x], p02 = rm1[x + 1];
    const int p10 = r0[x - 1],                p12 = r0[x + 1];
    const int p20 = rp1[x - 1], p21 = rp1[x], p22 = rp1[x + 1];
    dst[x * 2 + 0] = static_cast<int16_t>(3 * (p02 - p00 + p22 - p20) + 10 * (p12 - p10));
    dst[x * 2 + 1] = static_cast<int16_t>(3 * (p20 - p00 + p22 - p02) + 10 * (p21 - p01));
  }
}

/// Refcount-safe pre-allocated OpenCV optical-flow pyramid slab pool.
///
/// OpenCV's `calcOpticalFlowPyrLK` expects `[img0, deriv0, img1, deriv1, ...]` where each `img`
/// (`CV_8UC1`) and `deriv` (`CV_16SC2` Scharr) is a `w x h` sub-Mat ROI centered inside a
/// `(w + 2*win) x (h + 2*win)` parent allocation (`adjustROI` reads negative border offsets).
///
/// Allocating `(1920+50)x(1440+50)` `CV_16SC2` (~11.7 MB at level 0, ~19 MB per pyramid, ~57 MB
/// across mono + stereo pyramids) every frame triggers Android Scudo `mmap`/`munmap` syscalls and
/// ~9,000 kernel 4 KB page faults per frame.
///
/// `PyramidSlabPool` caches persistent slabs and only reuses a slab when every level's `UMatData`
/// `refcount == 1` (meaning `prev_pyr_`, `cur_pyr`, `stereo_pyr0`, `stereo_pyr1`, and any caller
/// hold zero live `cv::Mat` references to it). Furthermore, `whole_deriv`'s outer `win`-wide zero
/// border is zeroed ONCE upon slab creation and never written again, saving ~1 MB of scattered
/// border `memset`s per pyramid per frame while keeping every byte 100% bit-exact.
class PyramidSlabPool {
 public:
  static constexpr int kMaxLevels = 5;

  struct Slab {
    static constexpr int kTileW = 64;
    int num_levels = 0;
    int win = 0;
    int lvl_w[kMaxLevels] = {};
    int lvl_h[kMaxLevels] = {};
    int tiles_x[kMaxLevels] = {};
    uint32_t deriv_epoch = 1u;
    cv::Mat whole_img[kMaxLevels];
    cv::Mat whole_deriv[kMaxLevels];
    std::vector<uint32_t> deriv_tile_stamp[kMaxLevels];
    std::mutex deriv_mtx;

    void bumpDerivEpoch() {
      std::lock_guard<std::mutex> dlk(deriv_mtx);
      ++deriv_epoch;
      if (deriv_epoch == 0u) {
        deriv_epoch = 1u;
        for (int l = 0; l < num_levels; ++l) {
          std::fill(deriv_tile_stamp[l].begin(), deriv_tile_stamp[l].end(), 0u);
        }
      }
    }

    bool matches(int n_lvl, const int* w, const int* h, int req_win) const {
      if (num_levels != n_lvl || win != req_win) return false;
      for (int l = 0; l < n_lvl; ++l) {
        if (lvl_w[l] != w[l] || lvl_h[l] != h[l]) return false;
      }
      return true;
    }

    bool isExclusivelyOwned() const {
      for (int l = 0; l < num_levels; ++l) {
        if (!whole_img[l].u ||
            __atomic_load_n(&whole_img[l].u->refcount, __ATOMIC_ACQUIRE) != 1) {
          return false;
        }
        if (!whole_deriv[l].u ||
            __atomic_load_n(&whole_deriv[l].u->refcount, __ATOMIC_ACQUIRE) != 1) {
          return false;
        }
      }
      return true;
    }

    void exportRois(std::vector<cv::Mat>& out_pyr) const {
      out_pyr.clear();
      out_pyr.resize(static_cast<size_t>(num_levels) * 2u);
      for (int l = 0; l < num_levels; ++l) {
        const cv::Rect roi(win, win, lvl_w[l], lvl_h[l]);
        out_pyr[static_cast<size_t>(l) * 2u + 0u] = whole_img[l](roi);
        out_pyr[static_cast<size_t>(l) * 2u + 1u] = whole_deriv[l](roi);
      }
    }
  };

  static PyramidSlabPool& instance() {
    static PyramidSlabPool pool;
    return pool;
  }

  Slab* acquireAndBind(
      int num_levels,
      const int* lvl_w,
      const int* lvl_h,
      int win,
      std::vector<cv::Mat>& out_pyr) {
    out_pyr.clear();
    if (num_levels <= 0 || num_levels > kMaxLevels || win < 1) return nullptr;
    std::lock_guard<std::mutex> lk(mtx_);

    for (auto& s : slabs_) {
      if (s->matches(num_levels, lvl_w, lvl_h, win) && s->isExclusivelyOwned()) {
        // Bind out_pyr ROIs while holding mtx_ so refcount becomes 2 immediately (100% atomic against
        // back-to-back stereo slab0/slab1 acquires and concurrent callers!).
        s->bumpDerivEpoch();
        s->exportRois(out_pyr);
        return s.get();
      }
    }

    // Prune any idle stale-dimension slabs if resolution/window changed so RAM stays bounded.
    if (slabs_.size() >= 8) {
      slabs_.erase(
          std::remove_if(slabs_.begin(), slabs_.end(), [&](const std::unique_ptr<Slab>& s) {
            return !s->matches(num_levels, lvl_w, lvl_h, win) && s->isExclusivelyOwned();
          }),
          slabs_.end());
    }

    auto slab = std::make_unique<Slab>();
    slab->num_levels = num_levels;
    slab->win = win;
    slab->deriv_epoch = 1u;
    for (int l = 0; l < num_levels; ++l) {
      const int w = lvl_w[l];
      const int h = lvl_h[l];
      slab->lvl_w[l] = w;
      slab->lvl_h[l] = h;
      slab->tiles_x[l] = (w + Slab::kTileW - 1) / Slab::kTileW;
      slab->deriv_tile_stamp[l].assign(
          static_cast<size_t>(slab->tiles_x[l]) * static_cast<size_t>(h), 0u);
      const int pad_w = w + 2 * win;
      const int pad_h = h + 2 * win;
      slab->whole_img[l].create(pad_h, pad_w, CV_8UC1);
      // Zero whole_deriv once at creation so top/bottom/left/right `win` borders stay 0 forever.
      slab->whole_deriv[l] = cv::Mat::zeros(pad_h, pad_w, CV_16SC2);
    }
    slab->exportRois(out_pyr);
    Slab* ptr = slab.get();
    slabs_.push_back(std::move(slab));
    return ptr;
  }

  /// Populates 16-wide NEON `CV_16SC2` Scharr derivatives ONLY for the 64-px horizontal tiles
  /// intersecting `(win_size + 4) x (win_size + 4)` patches around `pts` on `pyr` (`prevPyr`).
  /// Cuts `whole_deriv` CPU DRAM writes by ~20-25x (47.5 MB -> ~1.8 MB L2/L3-cache-hot, zero extra
  /// GPU load) while keeping every pixel read by `cv::calcOpticalFlowPyrLK` 100.000% bit-identical!
  void ensureDerivForPoints(
      const std::vector<cv::Mat>& pyr,
      const std::vector<cv::Point2f>& pts,
      cv::Size win_size,
      int max_level) {
    if (pyr.size() < 2u || pts.empty() || !pyr[0].u) return;
    Slab* slab = nullptr;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      for (auto& s : slabs_) {
        if (s->num_levels > 0 && s->whole_img[0].u == pyr[0].u) {
          slab = s.get();
          break;
        }
      }
    }
    if (!slab) return;

    std::lock_guard<std::mutex> dlk(slab->deriv_mtx);
    const int avail_lvl = std::min(slab->num_levels - 1, static_cast<int>(pyr.size() / 2u) - 1);
    if (avail_lvl < 0) return;
    const int eff_max = std::clamp(max_level, 0, avail_lvl);
    const float half_wx = (static_cast<float>(win_size.width) - 1.0f) * 0.5f;
    const float half_wy = (static_cast<float>(win_size.height) - 1.0f) * 0.5f;
    const int win = slab->win;
    const uint32_t ep = slab->deriv_epoch;

    for (int l = 0; l <= eff_max; ++l) {
      const int w = slab->lvl_w[l];
      const int h = slab->lvl_h[l];
      const int tx_cnt = slab->tiles_x[l];
      if (w <= 0 || h <= 0 || tx_cnt <= 0) continue;
      uint32_t* stamps = slab->deriv_tile_stamp[l].data();
      const cv::Mat& wimg = slab->whole_img[l];
      cv::Mat& wderiv = slab->whole_deriv[l];
      const float scale = 1.0f / static_cast<float>(1 << l);

      for (const cv::Point2f& pt : pts) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) continue;
        const float px = pt.x * scale - half_wx;
        const float py = pt.y * scale - half_wy;
        if (px < -4096.0f || px > static_cast<float>(w + 4096) ||
            py < -4096.0f || py > static_cast<float>(h + 4096)) {
          continue;
        }
        const int ix = static_cast<int>(std::floor(px));
        const int iy = static_cast<int>(std::floor(py));
        if (ix < -win_size.width - 2 || ix >= w + 2 ||
            iy < -win_size.height - 2 || iy >= h + 2) {
          continue;
        }
        const int x0 = std::max(0, ix - 2);
        const int x1 = std::min(w - 1, ix + win_size.width + 2);
        const int y0 = std::max(0, iy - 2);
        const int y1 = std::min(h - 1, iy + win_size.height + 2);
        if (x0 > x1 || y0 > y1) continue;

        const int t0 = x0 / Slab::kTileW;
        const int t1 = std::min(tx_cnt - 1, x1 / Slab::kTileW);
        for (int y = y0; y <= y1; ++y) {
          uint32_t* row_stamps = stamps + static_cast<size_t>(y) * static_cast<size_t>(tx_cnt);
          for (int t = t0; t <= t1; ++t) {
            if (row_stamps[t] != ep) {
              row_stamps[t] = ep;
              const int sx0 = t * Slab::kTileW;
              const int sx1 = std::min(w, sx0 + Slab::kTileW);
              const uint8_t* rm1 = wimg.ptr<uint8_t>(win + y - 1) + win;
              const uint8_t* r0  = wimg.ptr<uint8_t>(win + y) + win;
              const uint8_t* rp1 = wimg.ptr<uint8_t>(win + y + 1) + win;
              int16_t* dst = wderiv.ptr<int16_t>(win + y) + static_cast<size_t>(win) * 2u;
              computeScharrSpanFromPaddedRow(rm1, r0, rp1, sx0, sx1, dst);
            }
          }
        }
      }
    }
  }

 private:
  std::mutex mtx_;
  std::vector<std::unique_ptr<Slab>> slabs_;
};

/// Computes one row `y` of OpenCV `CV_16SC2` Scharr `[dIx, dIy]` directly from three read-only
/// unpadded source rows (`rm1`, `r0`, `rp1`, already reflected vertically via `pyrReflect101`).
/// Zero inter-row barrier is needed because all reads come directly from `src`!
inline void computeScharrRowDirect(
    const uint8_t* rm1,
    const uint8_t* r0,
    const uint8_t* rp1,
    int w,
    int16_t* dst) {
  if (w <= 0) return;
  if (w == 1) {
    // reflect101(-1, 1) == 0, reflect101(1, 1) == 0 -> dIx = 0, dIy = 16 * (rp1[0] - rm1[0])
    dst[0] = 0;
    dst[1] = static_cast<int16_t>(16 * (static_cast<int>(rp1[0]) - static_cast<int>(rm1[0])));
    return;
  }

  // Left boundary x = 0 (reflect101(-1, w) == 1)
  {
    const int xm1 = pyrReflect101(-1, w);
    const int p00 = rm1[xm1], p01 = rm1[0], p02 = rm1[1];
    const int p10 = r0[xm1],                p12 = r0[1];
    const int p20 = rp1[xm1], p21 = rp1[0], p22 = rp1[1];
    dst[0] = static_cast<int16_t>(3 * (p02 - p00 + p22 - p20) + 10 * (p12 - p10));
    dst[1] = static_cast<int16_t>(3 * (p20 - p00 + p22 - p02) + 10 * (p21 - p01));
  }

  // Interior x = 1 .. w - 2 (16-wide ARMv8 USUBL/USUBL2 NEON + 8-wide tail, 100% bit-identical)
  int x = 1;
#if defined(__aarch64__)
  for (; x + 16 <= w - 1; x += 16) {
    const uint8x16_t a0 = vld1q_u8(rm1 + x - 1);
    const uint8x16_t b0 = vld1q_u8(rm1 + x);
    const uint8x16_t c0 = vld1q_u8(rm1 + x + 1);
    const uint8x16_t a1 = vld1q_u8(r0 + x - 1);
    const uint8x16_t c1 = vld1q_u8(r0 + x + 1);
    const uint8x16_t a2 = vld1q_u8(rp1 + x - 1);
    const uint8x16_t b2 = vld1q_u8(rp1 + x);
    const uint8x16_t c2 = vld1q_u8(rp1 + x + 1);

    // Low 8 pixels [x .. x+7]
    {
      const int16x8_t dx_top = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(c0), vget_low_u8(a0)));
      const int16x8_t dx_bot = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(c2), vget_low_u8(a2)));
      const int16x8_t dx_mid = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(c1), vget_low_u8(a1)));
      const int16x8_t dIx = vmlaq_n_s16(vmulq_n_s16(vaddq_s16(dx_top, dx_bot), 3), dx_mid, 10);

      const int16x8_t dy_lft = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(a2), vget_low_u8(a0)));
      const int16x8_t dy_rgt = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(c2), vget_low_u8(c0)));
      const int16x8_t dy_mid = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(b2), vget_low_u8(b0)));
      const int16x8_t dIy = vmlaq_n_s16(vmulq_n_s16(vaddq_s16(dy_lft, dy_rgt), 3), dy_mid, 10);

      int16x8x2_t pair;
      pair.val[0] = dIx;
      pair.val[1] = dIy;
      vst2q_s16(dst + x * 2, pair);
    }

    // High 8 pixels [x+8 .. x+15]
    {
      const int16x8_t dx_top = vreinterpretq_s16_u16(vsubl_high_u8(c0, a0));
      const int16x8_t dx_bot = vreinterpretq_s16_u16(vsubl_high_u8(c2, a2));
      const int16x8_t dx_mid = vreinterpretq_s16_u16(vsubl_high_u8(c1, a1));
      const int16x8_t dIx = vmlaq_n_s16(vmulq_n_s16(vaddq_s16(dx_top, dx_bot), 3), dx_mid, 10);

      const int16x8_t dy_lft = vreinterpretq_s16_u16(vsubl_high_u8(a2, a0));
      const int16x8_t dy_rgt = vreinterpretq_s16_u16(vsubl_high_u8(c2, c0));
      const int16x8_t dy_mid = vreinterpretq_s16_u16(vsubl_high_u8(b2, b0));
      const int16x8_t dIy = vmlaq_n_s16(vmulq_n_s16(vaddq_s16(dy_lft, dy_rgt), 3), dy_mid, 10);

      int16x8x2_t pair;
      pair.val[0] = dIx;
      pair.val[1] = dIy;
      vst2q_s16(dst + (x + 8) * 2, pair);
    }
  }
#endif
#if defined(__aarch64__) || defined(__ARM_NEON)
  for (; x + 8 <= w - 1; x += 8) {
    const int16x8_t v00 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rm1 + x - 1)));
    const int16x8_t v01 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rm1 + x)));
    const int16x8_t v02 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rm1 + x + 1)));
    const int16x8_t v10 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + x - 1)));
    const int16x8_t v12 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + x + 1)));
    const int16x8_t v20 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rp1 + x - 1)));
    const int16x8_t v21 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rp1 + x)));
    const int16x8_t v22 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rp1 + x + 1)));

    const int16x8_t dx_tb = vaddq_s16(vsubq_s16(v02, v00), vsubq_s16(v22, v20));
    const int16x8_t dx_m  = vsubq_s16(v12, v10);
    const int16x8_t dIx   = vmlaq_n_s16(vmulq_n_s16(dx_tb, 3), dx_m, 10);

    const int16x8_t dy_lr = vaddq_s16(vsubq_s16(v20, v00), vsubq_s16(v22, v02));
    const int16x8_t dy_m  = vsubq_s16(v21, v01);
    const int16x8_t dIy   = vmlaq_n_s16(vmulq_n_s16(dy_lr, 3), dy_m, 10);

    int16x8x2_t pair;
    pair.val[0] = dIx;
    pair.val[1] = dIy;
    vst2q_s16(dst + x * 2, pair);
  }
#endif
  for (; x < w - 1; ++x) {
    const int p00 = rm1[x - 1], p01 = rm1[x], p02 = rm1[x + 1];
    const int p10 = r0[x - 1],                p12 = r0[x + 1];
    const int p20 = rp1[x - 1], p21 = rp1[x], p22 = rp1[x + 1];
    dst[x * 2 + 0] = static_cast<int16_t>(3 * (p02 - p00 + p22 - p20) + 10 * (p12 - p10));
    dst[x * 2 + 1] = static_cast<int16_t>(3 * (p20 - p00 + p22 - p02) + 10 * (p21 - p01));
  }

  // Right boundary x = w - 1 (reflect101(w, w) == w - 2)
  {
    const int rx = w - 1;
    const int xp1 = pyrReflect101(w, w);
    const int p00 = rm1[rx - 1], p01 = rm1[rx], p02 = rm1[xp1];
    const int p10 = r0[rx - 1],                 p12 = r0[xp1];
    const int p20 = rp1[rx - 1], p21 = rp1[rx], p22 = rp1[xp1];
    dst[rx * 2 + 0] = static_cast<int16_t>(3 * (p02 - p00 + p22 - p20) + 10 * (p12 - p10));
    dst[rx * 2 + 1] = static_cast<int16_t>(3 * (p20 - p00 + p22 - p02) + 10 * (p21 - p01));
  }
}

/// Persistent BIG_VIO work-stealing pool for lock-free row-striped pyramid + NEON Scharr assembly
/// and division-free bit-exact 3x3 bilateral filtering.
class ParallelPyrBuilder {
 public:
  struct LevelDesc {
    const uint8_t* src = nullptr;
    size_t src_stride = 0;
    int w = 0;
    int h = 0;
    int win = 0;
    cv::Mat* whole_img = nullptr;
    cv::Mat* whole_deriv = nullptr;
  };

  static ParallelPyrBuilder& instance() {
    static ParallelPyrBuilder inst;
    return inst;
  }

  /// Assembles one or more pyramids (`[levels...]`) in parallel across row chunks with zero dynamic
  /// image allocations and zero inter-row barriers.
  void assembleLevels(const LevelDesc* levels, int count) {
    if (!levels || count <= 0) return;

    std::vector<RowChunk> chunks;
    chunks.reserve(static_cast<size_t>(count) * 48u);
    for (int li = 0; li < count; ++li) {
      const LevelDesc& ld = levels[li];
      if (!ld.src || !ld.whole_img || !ld.whole_deriv || ld.w <= 0 || ld.h <= 0) continue;
      const int step = (ld.h >= 720) ? 64 : ((ld.h >= 240) ? 48 : ld.h);
      for (int y0 = 0; y0 < ld.h; y0 += step) {
        chunks.push_back(RowChunk{&ld, y0, std::min(ld.h, y0 + step)});
      }
    }
    if (chunks.empty()) return;

    if (chunks.size() <= 1 || workers_.empty()) {
      for (const auto& c : chunks) runPyrChunk(c);
      return;
    }

    dispatchTask(chunks.size(), [&](size_t idx) {
      runPyrChunk(chunks[idx]);
    });
  }

  /// Convenience helper: acquires a pooled `Slab`, runs lock-free row-striped copy + NEON Scharr
  /// over GPU-packed pyramid levels, and exports `out_pyr` ROIs.
  bool buildFromGpuPacked(
      const uint8_t* pyr_base,
      const uint32_t* off_u32,
      const uint32_t* stride_u32,
      const int* lvl_w,
      const int* lvl_h,
      int num_levels,
      int win,
      std::vector<cv::Mat>& out_pyr) {
    if (!pyr_base || num_levels <= 0 || num_levels > PyramidSlabPool::kMaxLevels) return false;
    auto* slab = PyramidSlabPool::instance().acquireAndBind(num_levels, lvl_w, lvl_h, win, out_pyr);
    if (!slab) return false;

    LevelDesc descs[PyramidSlabPool::kMaxLevels];
    for (int l = 0; l < num_levels; ++l) {
      descs[l].src = pyr_base + static_cast<size_t>(off_u32[l]) * 4u;
      descs[l].src_stride = static_cast<size_t>(stride_u32[l]) * 4u;
      descs[l].w = lvl_w[l];
      descs[l].h = lvl_h[l];
      descs[l].win = win;
      descs[l].whole_img = &slab->whole_img[l];
      descs[l].whole_deriv = &slab->whole_deriv[l];
    }
    assembleLevels(descs, num_levels);
    return !out_pyr.empty();
  }

  /// Assembles two stereo pyramids (`out_pyr0`, `out_pyr1`) concurrently in a single work-stealing
  /// dispatch so worker threads never stall at a per-camera join barrier.
  bool buildStereoFromGpuPacked(
      const uint8_t* pyr_base,
      const uint32_t* cam0_off_u32,
      const uint32_t* cam1_off_u32,
      const uint32_t* stride_u32,
      const int* lvl_w,
      const int* lvl_h,
      int num_levels,
      int win,
      std::vector<cv::Mat>& out_pyr0,
      std::vector<cv::Mat>& out_pyr1) {
    if (!pyr_base || num_levels <= 0 || num_levels > PyramidSlabPool::kMaxLevels) return false;
    auto* slab0 = PyramidSlabPool::instance().acquireAndBind(num_levels, lvl_w, lvl_h, win, out_pyr0);
    auto* slab1 = PyramidSlabPool::instance().acquireAndBind(num_levels, lvl_w, lvl_h, win, out_pyr1);
    if (!slab0 || !slab1 || slab0 == slab1) {
      out_pyr0.clear();
      out_pyr1.clear();
      return false;
    }

    LevelDesc descs[PyramidSlabPool::kMaxLevels * 2];
    for (int l = 0; l < num_levels; ++l) {
      descs[l].src = pyr_base + static_cast<size_t>(cam0_off_u32[l]) * 4u;
      descs[l].src_stride = static_cast<size_t>(stride_u32[l]) * 4u;
      descs[l].w = lvl_w[l];
      descs[l].h = lvl_h[l];
      descs[l].win = win;
      descs[l].whole_img = &slab0->whole_img[l];
      descs[l].whole_deriv = &slab0->whole_deriv[l];

      const int k = num_levels + l;
      descs[k].src = pyr_base + static_cast<size_t>(cam1_off_u32[l]) * 4u;
      descs[k].src_stride = static_cast<size_t>(stride_u32[l]) * 4u;
      descs[k].w = lvl_w[l];
      descs[k].h = lvl_h[l];
      descs[k].win = win;
      descs[k].whole_img = &slab1->whole_img[l];
      descs[k].whole_deriv = &slab1->whole_deriv[l];
    }
    assembleLevels(descs, num_levels * 2);
    return !out_pyr0.empty() && !out_pyr1.empty();
  }

  /// Assembles all three 1920x1440 pyramids (`out_mono`, `out_pyr0`, `out_pyr1`) in ONE single fused
  /// work-stealing dispatch before waking `vio-vis`, eliminating the extra join barrier AND preventing
  /// `vio-stereo` + `vio-pyr-0` from colliding with `vio-lk-0..1` on `BIG_VIO` during KLT PyrLK.
  bool buildMonoAndStereoFromGpuPacked(
      const uint8_t* pyr_base,
      const uint32_t* mono_off_u32,
      const uint32_t* mono_stride_u32,
      const int* mono_lvl_w,
      const int* mono_lvl_h,
      int mono_num_levels,
      int mono_win,
      std::vector<cv::Mat>& out_mono,
      const uint32_t* cam0_off_u32,
      const uint32_t* cam1_off_u32,
      const uint32_t* st_stride_u32,
      const int* st_lvl_w,
      const int* st_lvl_h,
      int st_num_levels,
      int st_win,
      std::vector<cv::Mat>& out_pyr0,
      std::vector<cv::Mat>& out_pyr1) {
    if (!pyr_base ||
        mono_num_levels <= 0 || mono_num_levels > PyramidSlabPool::kMaxLevels ||
        st_num_levels <= 0 || st_num_levels > PyramidSlabPool::kMaxLevels) {
      return false;
    }
    auto* slabM = PyramidSlabPool::instance().acquireAndBind(
        mono_num_levels, mono_lvl_w, mono_lvl_h, mono_win, out_mono);
    auto* slab0 = PyramidSlabPool::instance().acquireAndBind(
        st_num_levels, st_lvl_w, st_lvl_h, st_win, out_pyr0);
    auto* slab1 = PyramidSlabPool::instance().acquireAndBind(
        st_num_levels, st_lvl_w, st_lvl_h, st_win, out_pyr1);
    if (!slabM || !slab0 || !slab1 || slabM == slab0 || slabM == slab1 || slab0 == slab1) {
      out_mono.clear();
      out_pyr0.clear();
      out_pyr1.clear();
      return false;
    }

    LevelDesc descs[PyramidSlabPool::kMaxLevels * 3];
    int n_desc = 0;
    for (int l = 0; l < mono_num_levels; ++l) {
      LevelDesc& d = descs[n_desc++];
      d.src = pyr_base + static_cast<size_t>(mono_off_u32[l]) * 4u;
      d.src_stride = static_cast<size_t>(mono_stride_u32[l]) * 4u;
      d.w = mono_lvl_w[l];
      d.h = mono_lvl_h[l];
      d.win = mono_win;
      d.whole_img = &slabM->whole_img[l];
      d.whole_deriv = &slabM->whole_deriv[l];
    }
    for (int l = 0; l < st_num_levels; ++l) {
      LevelDesc& d0 = descs[n_desc++];
      d0.src = pyr_base + static_cast<size_t>(cam0_off_u32[l]) * 4u;
      d0.src_stride = static_cast<size_t>(st_stride_u32[l]) * 4u;
      d0.w = st_lvl_w[l];
      d0.h = st_lvl_h[l];
      d0.win = st_win;
      d0.whole_img = &slab0->whole_img[l];
      d0.whole_deriv = &slab0->whole_deriv[l];

      LevelDesc& d1 = descs[n_desc++];
      d1.src = pyr_base + static_cast<size_t>(cam1_off_u32[l]) * 4u;
      d1.src_stride = static_cast<size_t>(st_stride_u32[l]) * 4u;
      d1.w = st_lvl_w[l];
      d1.h = st_lvl_h[l];
      d1.win = st_win;
      d1.whole_img = &slab1->whole_img[l];
      d1.whole_deriv = &slab1->whole_deriv[l];
    }
    assembleLevels(descs, n_desc);
    return !out_mono.empty() && !out_pyr0.empty() && !out_pyr1.empty();
  }

  /// Pooled + multi-threaded CPU pyramid builder (replaces single-threaded `cv::buildOpticalFlowPyramid`
  /// and its 19 MB per-call `mmap` allocation in CPU fallback paths).
  int buildFromCpuMat(
      const cv::Mat& base,
      int max_level,
      int win,
      std::vector<cv::Mat>& out_pyr) {
    if (base.empty() || base.type() != CV_8UC1) {
      out_pyr.clear();
      return -1;
    }
    const int req_max = std::clamp(max_level, 0, PyramidSlabPool::kMaxLevels - 1);
    int lvl_w[PyramidSlabPool::kMaxLevels] = {};
    int lvl_h[PyramidSlabPool::kMaxLevels] = {};
    lvl_w[0] = base.cols;
    lvl_h[0] = base.rows;
    int actual_max = 0;
    for (int l = 1; l <= req_max; ++l) {
      const int nw = (lvl_w[l - 1] + 1) / 2;
      const int nh = (lvl_h[l - 1] + 1) / 2;
      if (nw < 4 || nh < 4) break;
      lvl_w[l] = nw;
      lvl_h[l] = nh;
      actual_max = l;
    }
    const int num_levels = actual_max + 1;

    cv::Mat down_lvls[PyramidSlabPool::kMaxLevels];
    down_lvls[0] = base;
    for (int l = 1; l < num_levels; ++l) {
      cv::pyrDown(down_lvls[l - 1], down_lvls[l], cv::Size(lvl_w[l], lvl_h[l]));
    }

    auto* slab = PyramidSlabPool::instance().acquireAndBind(num_levels, lvl_w, lvl_h, win, out_pyr);
    if (!slab) {
      out_pyr.clear();
      return -1;
    }

    LevelDesc descs[PyramidSlabPool::kMaxLevels];
    for (int l = 0; l < num_levels; ++l) {
      descs[l].src = down_lvls[l].data;
      descs[l].src_stride = down_lvls[l].step[0];
      descs[l].w = lvl_w[l];
      descs[l].h = lvl_h[l];
      descs[l].win = win;
      descs[l].whole_img = &slab->whole_img[l];
      descs[l].whole_deriv = &slab->whole_deriv[l];
    }
    assembleLevels(descs, num_levels);
    return actual_max;
  }

  /// Bit-exact division-free row-parallel 3x3 edge-preserving bilateral filter for CPU fallback.
  /// Uses exact 64-bit reciprocal multiplication (`((sum + (wsum >> 1)) * recip[wsum]) >> 32`),
  /// producing 100.000% identical uint8 pixels to `(sum + (wsum >> 1)) / wsum` for every input!
  void bilateral3x3Parallel(const cv::Mat& src, cv::Mat& dst, float sigma_r) {
    if (src.empty() || src.type() != CV_8UC1 || sigma_r < 0.5f || src.cols < 3 || src.rows < 3) {
      dst = src;
      return;
    }
    if (dst.rows != src.rows || dst.cols != src.cols || dst.type() != CV_8UC1 || dst.data == src.data) {
      dst.create(src.rows, src.cols, CV_8UC1);
    }

    uint16_t lut_ax[256];
    uint16_t lut_dg[256];
    const double inv_2sig2 = 0.5 / (static_cast<double>(sigma_r) * static_cast<double>(sigma_r));
    for (int d = 0; d < 256; ++d) {
      const double rw = std::exp(-static_cast<double>(d * d) * inv_2sig2);
      lut_ax[d] = static_cast<uint16_t>(std::lround(256.0 * 0.60653066 * rw));
      lut_dg[d] = static_cast<uint16_t>(std::lround(256.0 * 0.36787944 * rw));
    }

    // Max possible wsum = 256 + 4*155 + 4*94 = 1252 < 1280.
    uint64_t recip[1280];
    recip[0] = 0;
    for (uint32_t w = 1; w < 1280; ++w) {
      recip[w] = (uint64_t(1) << 32) / w + 1ull;
    }

    const int w = src.cols;
    const int h = src.rows;
    const int step = 32;
    const size_t n_chunks = static_cast<size_t>((h + step - 1) / step);

    auto runRowChunk = [&](size_t ci) {
      const int y0 = static_cast<int>(ci) * step;
      const int y1 = std::min(h, y0 + step);
      for (int y = y0; y < y1; ++y) {
        const uint8_t* rm1 = src.ptr<uint8_t>(std::max(0, y - 1));
        const uint8_t* r0  = src.ptr<uint8_t>(y);
        const uint8_t* rp1 = src.ptr<uint8_t>(std::min(h - 1, y + 1));
        uint8_t* out = dst.ptr<uint8_t>(y);
        for (int x = 0; x < w; ++x) {
          const int xm1 = (x > 0) ? (x - 1) : 0;
          const int xp1 = (x + 1 < w) ? (x + 1) : (w - 1);
          const int c = r0[x];
          uint32_t wsum = 256u;
          uint32_t sum = static_cast<uint32_t>(c) * 256u;

          const int a0 = r0[xm1], a1 = r0[xp1], a2 = rm1[x], a3 = rp1[x];
          uint32_t wa;
          wa = lut_ax[std::abs(a0 - c)]; sum += wa * a0; wsum += wa;
          wa = lut_ax[std::abs(a1 - c)]; sum += wa * a1; wsum += wa;
          wa = lut_ax[std::abs(a2 - c)]; sum += wa * a2; wsum += wa;
          wa = lut_ax[std::abs(a3 - c)]; sum += wa * a3; wsum += wa;

          const int d0 = rm1[xm1], d1 = rm1[xp1], d2 = rp1[xm1], d3 = rp1[xp1];
          uint32_t wd;
          wd = lut_dg[std::abs(d0 - c)]; sum += wd * d0; wsum += wd;
          wd = lut_dg[std::abs(d1 - c)]; sum += wd * d1; wsum += wd;
          wd = lut_dg[std::abs(d2 - c)]; sum += wd * d2; wsum += wd;
          wd = lut_dg[std::abs(d3 - c)]; sum += wd * d3; wsum += wd;

          out[x] = static_cast<uint8_t>((static_cast<uint64_t>(sum + (wsum >> 1)) * recip[wsum]) >> 32);
        }
      }
    };

    if (n_chunks <= 1 || workers_.empty()) {
      for (size_t ci = 0; ci < n_chunks; ++ci) runRowChunk(ci);
      return;
    }
    dispatchTask(n_chunks, runRowChunk);
  }

  /// Allows a waiting caller (e.g. `vio-vis` on `PRIME {cpu7}` inside `awaitCam0Pyr`) to join the
  /// lock-free work-stealing loop safely while `vio-stereo` + `vio-pyr-0` assemble pyramids.
  /// Reference-counted via `active_helpers_` so `dispatchTask` never tears down `task_fn_` early.
  bool helpActiveTask() {
    if (!accepting_helpers_.load(std::memory_order_acquire)) return false;
    active_helpers_.fetch_add(1, std::memory_order_acq_rel);
    bool helped = false;
    if (accepting_helpers_.load(std::memory_order_acquire) &&
        next_idx_.load(std::memory_order_relaxed) < total_items_) {
      drainItems();
      helped = true;
    }
    if (active_helpers_.fetch_sub(1, std::memory_order_acq_rel) == 1 &&
        !accepting_helpers_.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> dlk(done_mtx_);
      done_cv_.notify_all();
    }
    return helped;
  }

 private:
  struct RowChunk {
    const LevelDesc* ld = nullptr;
    int y0 = 0;
    int y1 = 0;
  };

  static void runPyrChunk(const RowChunk& c) {
    const LevelDesc& ld = *c.ld;
    const int w = ld.w;
    const int h = ld.h;
    const int win = ld.win;
    const uint8_t* src = ld.src;
    const size_t stride = ld.src_stride;
    cv::Mat& whole_img = *ld.whole_img;
    cv::Mat& whole_deriv = *ld.whole_deriv;

    // Top reflected border rows [0 .. win - 1] owned exclusively by chunk starting at y0 == 0
    if (c.y0 == 0) {
      for (int b = 1; b <= win; ++b) {
        const int sy = pyrReflect101(-b, h);
        fillPaddedPyrImgRow(whole_img.ptr<uint8_t>(win - b), src + static_cast<size_t>(sy) * stride, w, win);
      }
    }

    // Interior rows [y0 .. y1) — copy + reflect `whole_img` only (~11.9 MB across 3 pyramids);
    // `whole_deriv` Scharr tiles are populated lazily on-demand for active `prevPts` patches in
    // `PyramidSlabPool::ensureDerivForPoints` (~1.8 MB vs 47.5 MB, 100% bit-identical)!
    for (int y = c.y0; y < c.y1; ++y) {
      const uint8_t* r0 = src + static_cast<size_t>(y) * stride;
      fillPaddedPyrImgRow(whole_img.ptr<uint8_t>(win + y), r0, w, win);
    }

    // Bottom reflected border rows [win + h .. win + h + win - 1] owned exclusively by chunk ending at h
    if (c.y1 == h) {
      for (int b = 1; b <= win; ++b) {
        const int sy = pyrReflect101(h - 1 + b, h);
        fillPaddedPyrImgRow(
            whole_img.ptr<uint8_t>(win + h - 1 + b),
            src + static_cast<size_t>(sy) * stride,
            w,
            win);
      }
    }
  }

  template <typename Fn>
  void dispatchTask(size_t total_items, Fn&& fn) {
    std::lock_guard<std::mutex> call_lk(call_mtx_);
    const int n_workers = static_cast<int>(workers_.size());
    task_fn_ = [&](size_t idx) { fn(idx); };
    total_items_ = total_items;
    next_idx_.store(0, std::memory_order_relaxed);
    rem_workers_.store(n_workers, std::memory_order_release);

    {
      std::lock_guard<std::mutex> lk(mtx_);
      accepting_helpers_.store(true, std::memory_order_release);
      ++epoch_;
    }
    cv_.notify_all();

    // Calling thread (e.g. vio-stereo on BIG_VIO) steals chunks alongside worker threads + PRIME helper.
    drainItems();
    accepting_helpers_.store(false, std::memory_order_release);

    if (rem_workers_.load(std::memory_order_acquire) > 0 ||
        active_helpers_.load(std::memory_order_acquire) > 0) {
      std::unique_lock<std::mutex> dlk(done_mtx_);
      done_cv_.wait(dlk, [&] {
        return rem_workers_.load(std::memory_order_acquire) == 0 &&
               active_helpers_.load(std::memory_order_acquire) == 0;
      });
    }
    task_fn_ = nullptr;
  }

  void drainItems() {
    for (;;) {
      const size_t i = next_idx_.fetch_add(1, std::memory_order_relaxed);
      if (i >= total_items_) break;
      task_fn_(i);
    }
  }

  ParallelPyrBuilder() {
    const auto& topo = cachedCpuTopology();
    // Spawn 1 helper worker strictly on BIG_VIO {cpu5, cpu6} alongside caller `vio-stereo` on
    // BIG_VIO {cpu5, cpu6} (= 1:1 2-thread match to the 2 BIG_VIO cores, zero contention with
    // BIG_LASER {cpu3, cpu4} and zero contention with PRIME {cpu7}!).
    const int n_workers = (topo.total_cpus > 2) ? 1 : 0;
    workers_.reserve(static_cast<size_t>(n_workers));
    for (int i = 0; i < n_workers; ++i) {
      workers_.emplace_back([this, i] { workerLoop(i); });
    }
  }

  ~ParallelPyrBuilder() {
    {
      std::lock_guard<std::mutex> lk(mtx_);
      stop_ = true;
      ++epoch_;
    }
    cv_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  void workerLoop(int idx) {
    char tag[24];
    std::snprintf(tag, sizeof(tag), "vio-pyr-%d", idx);
    pinCurrentThreadToCluster(vioBigCluster(), tag, -4);

    uint64_t seen_epoch = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [&] { return stop_ || epoch_ != seen_epoch; });
        if (stop_) break;
        seen_epoch = epoch_;
      }
      ensureCurrentThreadPinnedPeriodic(vioBigCluster(), tag, -4);
      drainItems();
      if (rem_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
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
  std::function<void(size_t)> task_fn_;
  size_t total_items_ = 0;
  std::atomic<size_t> next_idx_{0};
  std::atomic<int> rem_workers_{0};
  std::atomic<bool> accepting_helpers_{false};
  std::atomic<int> active_helpers_{0};
  std::vector<std::thread> workers_;
};

}  // namespace supervins
