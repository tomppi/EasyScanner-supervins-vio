#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_set>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/core/core.hpp>

#include "raco_object_roi.h"

#define RACO_DOWNSAMPLE_ONLY
#include "raco_tflite.cpp"
#undef RACO_DOWNSAMPLE_ONLY

#define TEST_CHECK(cond)                                                                           \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

namespace {

static std::vector<float> makeUnitDesc(uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> d(64);
  float s2 = 0.0f;
  for (int i = 0; i < 64; ++i) {
    d[i] = dist(rng);
    s2 += d[i] * d[i];
  }
  const float inv = 1.0f / std::sqrt(std::max(1e-8f, s2));
  for (int i = 0; i < 64; ++i) d[i] *= inv;
  return d;
}

// Smooth, rich multi-frequency 2D texture so bilinear sampling + 37-tap ZNCC have strong 2D corners
// everywhere without flat regions or 1D edges.
static double evalSynthTex(double x, double y) {
  const double v =
      128.0 +
      42.0 * std::sin(0.37 * x + 0.11 * y) * std::cos(0.41 * y - 0.09 * x) +
      32.0 * std::cos(0.73 * x - 0.29 * y) * std::sin(0.67 * y + 0.17 * x) +
      18.0 * std::sin(1.13 * x + 0.89 * y);
  return std::clamp(v, 4.0, 251.0);
}

static void renderSynthImage(
    std::vector<uint8_t> &img, int w, int h,
    double gain = 1.0, double bias = 0.0,
    double shift_x = 0.0, double shift_y = 0.0) {
  img.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const double v = gain * evalSynthTex(static_cast<double>(x) - shift_x,
                                           static_cast<double>(y) - shift_y) + bias;
      img[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] =
          static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
    }
  }
}


static void testRaCoAreaDownsampling() {
  int16_t idLut[256];
  for (int i = 0; i < 256; ++i) idLut[i] = static_cast<int16_t>(i);

  // A. Pixel-center alignment on 1920x1440 -> 384x288, 640x480 -> 384x288, and cropped 1920x1440 (0.7).
  auto checkGaussianCenter = [&](int srcW, int srcH, int dstW, int dstH, float cropFrac,
                                 double cx_src, double cy_src, bool testFloat) {
    std::vector<uint8_t> yPlane(static_cast<size_t>(srcW) * srcH, 10);
    const double sigma = 2.5 * (static_cast<double>(srcW) / static_cast<double>(dstW));
    for (int y = 0; y < srcH; ++y) {
      for (int x = 0; x < srcW; ++x) {
        const double dx = static_cast<double>(x) - cx_src;
        const double dy = static_cast<double>(y) - cy_src;
        const double v = 10.0 + 230.0 * std::exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma));
        yPlane[static_cast<size_t>(y) * srcW + x] = static_cast<uint8_t>(std::lround(v));
      }
    }
    const int uvW = (srcW + 1) >> 1;
    const int uvH = (srcH + 1) >> 1;
    std::vector<uint8_t> uvPlane(static_cast<size_t>(uvW) * uvH * 2, 128);

    std::vector<int16_t> dst16(static_cast<size_t>(dstW) * dstH * 3, 0);
    std::vector<float> dstF(static_cast<size_t>(dstW) * dstH * 3, 0.0f);
    if (!testFloat) {
      fillRgbFromYuvInt16(
          yPlane.data(), static_cast<int>(yPlane.size()),
          uvPlane.data(), static_cast<int>(uvPlane.size()),
          uvPlane.data() + 1, static_cast<int>(uvPlane.size() - 1),
          srcW, uvW * 2, 2, srcW, srcH, dstW, dstH, idLut, dst16.data(), cropFrac);
    } else {
      fillRgbFromYuv(
          yPlane.data(), static_cast<int>(yPlane.size()),
          uvPlane.data(), static_cast<int>(uvPlane.size()),
          uvPlane.data() + 1, static_cast<int>(uvPlane.size() - 1),
          srcW, uvW * 2, 2, srcW, srcH, dstW, dstH, dstF.data(), cropFrac);
    }

    // Compute intensity-weighted centroid above baseline in dst space.
    double sumW = 0.0, sumX = 0.0, sumY = 0.0;
    for (int dy = 0; dy < dstH; ++dy) {
      for (int dx = 0; dx < dstW; ++dx) {
        const double val = testFloat
            ? static_cast<double>(dstF[(static_cast<size_t>(dy) * dstW + dx) * 3]) * 255.0
            : static_cast<double>(dst16[(static_cast<size_t>(dy) * dstW + dx) * 3]);
        const double w = std::max(0.0, val - 20.0);
        sumW += w;
        sumX += w * dx;
        sumY += w * dy;
      }
    }
    TEST_CHECK(sumW > 100.0);
    const double dst_cx = sumX / sumW;
    const double dst_cy = sumY / sumW;

    // Map dst pixel center back to source pixel center using RaCo's exact pixel-center formula.
    const double roiW = static_cast<double>(srcW) * cropFrac;
    const double roiH = static_cast<double>(srcH) * cropFrac;
    const double roiX0 = 0.5 * (static_cast<double>(srcW) - roiW);
    const double roiY0 = 0.5 * (static_cast<double>(srcH) - roiH);
    const double rec_x = roiX0 + (dst_cx + 0.5) * (roiW / dstW) - 0.5;
    const double rec_y = roiY0 + (dst_cy + 0.5) * (roiH / dstH) - 0.5;
    // Express error in destination (384x288) pixels (0.5 px shift would show up as 0.5!).
    const double err_dst_x = std::fabs(rec_x - cx_src) * (dstW / roiW);
    const double err_dst_y = std::fabs(rec_y - cy_src) * (dstH / roiH);
    TEST_CHECK(err_dst_x < 0.08 && err_dst_y < 0.08);
  };

  checkGaussianCenter(1920, 1440, 384, 288, 1.0f, 712.4, 531.7, false);
  checkGaussianCenter(1920, 1440, 384, 288, 1.0f, 712.4, 531.7, true);
  checkGaussianCenter(1920, 1440, 384, 288, 0.70f, 920.3, 680.8, false);
  checkGaussianCenter(640, 480, 384, 288, 1.0f, 243.6, 178.2, false);
  checkGaussianCenter(1280, 960, 384, 288, 1.0f, 511.2, 392.9, false);

  // Also test fillRgbFromRgbInt16 pixel-center alignment & checkerboard suppression on 640x480 -> 384x288.
  {
    const int srcW = 640, srcH = 480, dstW = 384, dstH = 288;
    std::vector<uint8_t> rgb(static_cast<size_t>(srcW) * srcH * 3);
    for (int y = 0; y < srcH; ++y) {
      for (int x = 0; x < srcW; ++x) {
        const uint8_t v = ((x + y) & 1) ? 240 : 16;
        const size_t o = (static_cast<size_t>(y) * srcW + x) * 3;
        rgb[o + 0] = v; rgb[o + 1] = v; rgb[o + 2] = v;
      }
    }
    std::vector<int16_t> dst16(static_cast<size_t>(dstW) * dstH * 3);
    std::vector<float> dstF(static_cast<size_t>(dstW) * dstH * 3);
    fillRgbFromRgbInt16(rgb.data(), srcW, srcH, dstW, dstH, idLut, dst16.data());
    fillRgbFromRgbFloat(rgb.data(), srcW, srcH, dstW, dstH, dstF.data());
    double s1 = 0.0, s2 = 0.0;
    const size_t n = static_cast<size_t>(dstW) * dstH;
    for (size_t i = 0; i < n; ++i) {
      const double v = dst16[i * 3];
      TEST_CHECK(std::fabs(static_cast<double>(dstF[i * 3]) * 255.0 - v) < 1e-3);
      s1 += v; s2 += v * v;
    }
    const double mean = s1 / n;
    const double sd = std::sqrt(std::max(0.0, s2 / n - mean * mean));
    TEST_CHECK(std::fabs(mean - 128.0) < 2.0);
    TEST_CHECK(sd < 28.0);  // nearest-neighbor gives sd == 112.0!
  }

  // B. Nyquist checkerboard aliasing suppression on 1920x1440 -> 384x288 (5x5 box) & 192x144 (10x10 box).
  {
    const int srcW = 1920, srcH = 1440;
    std::vector<uint8_t> yChecker(static_cast<size_t>(srcW) * srcH);
    for (int y = 0; y < srcH; ++y) {
      for (int x = 0; x < srcW; ++x) {
        yChecker[static_cast<size_t>(y) * srcW + x] = ((x + y) & 1) ? 240 : 16;
      }
    }
    const int uvW = srcW / 2, uvH = srcH / 2;
    std::vector<uint8_t> uvPlane(static_cast<size_t>(uvW) * uvH * 2, 128);
    std::vector<int16_t> out384(384 * 288 * 3);
    fillRgbFromYuvInt16(
        yChecker.data(), static_cast<int>(yChecker.size()),
        uvPlane.data(), static_cast<int>(uvPlane.size()),
        uvPlane.data() + 1, static_cast<int>(uvPlane.size() - 1),
        srcW, uvW * 2, 2, srcW, srcH, 384, 288, idLut, out384.data(), 1.0f);
    double s1 = 0.0, s2 = 0.0;
    int mn = 255, mx = 0;
    for (int i = 0; i < 384 * 288; ++i) {
      const int v = out384[i * 3];
      mn = std::min(mn, v);
      mx = std::max(mx, v);
      s1 += v;
      s2 += static_cast<double>(v) * v;
    }
    const double mean = s1 / (384 * 288);
    const double sd = std::sqrt(std::max(0.0, s2 / (384 * 288) - mean * mean));
    TEST_CHECK(std::fabs(mean - 128.0) < 1.0);
    TEST_CHECK(sd < 6.0 && (mx - mn) <= 10);  // 5x5 average of {16,240} is 124 or 132 (sd=4.5 vs NN sd=112!)

    // 10x10 box (1920x1440 -> 192x144) completely annihilates Nyquist checkerboard (sd == 0).
    std::vector<int16_t> out192(192 * 144 * 3);
    fillRgbFromYuvInt16(
        yChecker.data(), static_cast<int>(yChecker.size()),
        uvPlane.data(), static_cast<int>(uvPlane.size()),
        uvPlane.data() + 1, static_cast<int>(uvPlane.size() - 1),
        srcW, uvW * 2, 2, srcW, srcH, 192, 144, idLut, out192.data(), 1.0f);
    for (int i = 0; i < 192 * 144; ++i) {
      TEST_CHECK(out192[i * 3] == 128);
    }

    // Benchmark 1920x1440 -> 384x288 (with NV21 chroma).
    constexpr int kIters = 50;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
      fillRgbFromYuvInt16(
          yChecker.data(), static_cast<int>(yChecker.size()),
          uvPlane.data(), static_cast<int>(uvPlane.size()),
          uvPlane.data() + 1, static_cast<int>(uvPlane.size() - 1),
          srcW, uvW * 2, 2, srcW, srcH, 384, 288, idLut, out384.data(), 1.0f);
    }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count() / kIters;
    std::printf("[PASS] RaCo area downsampling: pixel-center aligned (<0.08px), Nyquist sd=%.2f (vs 112 NN), 1920x1440->384x288 %.3f ms/frame\n",
                sd, ms);
  }
}

static void testRoiSlotFill() {
  struct TestKp {
    float x640;
    float y640;
    float rank;
    float sxx;
    float syy;
  };

  // Small 36 mm object projected to a 60x60 box in center of 640x480 frame.
  supervins::ObjectRoi2D roi{};
  roi.x0 = 290.0f;
  roi.y0 = 210.0f;
  roi.x1 = 350.0f;
  roi.y1 = 270.0f;
  roi.polyArea = 60.0f * 60.0f;
  roi.quota = 0.85f;
  roi.active = true;
  roi.userExplicit = true;
  roi.is3DBox = true;

  std::vector<TestKp> kps;
  // 42 box peaks spaced 8 px apart (rank 0.4..0.82, intentionally lower than background clutter!).
  int boxCount = 0;
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 7; ++c) {
      kps.push_back(TestKp{
          296.0f + c * 8.0f,
          216.0f + r * 8.0f,
          0.40f + 0.01f * static_cast<float>(boxCount),
          1.2f, 1.2f});
      ++boxCount;
    }
  }
  TEST_CHECK(boxCount == 42);

  // 600 strong background peaks spread uniformly across the 4x3 grid outside the box (rank 1.5..2.5).
  for (int gy = 0; gy < 20; ++gy) {
    for (int gx = 0; gx < 30; ++gx) {
      const float x = 10.0f + gx * 21.0f;
      const float y = 10.0f + gy * 23.0f;
      if (roi.contains(x, y)) continue;
      kps.push_back(TestKp{x, y, 1.50f + 0.001f * static_cast<float>(gy * 30 + gx), 1.0f, 1.0f});
    }
  }

  int objPicked = 0;
  supervins::selectTopKWithObjectRoi(kps, 400, roi, true, 0.85f, &objPicked);
  TEST_CHECK(objPicked == 42);
  TEST_CHECK(static_cast<int>(kps.size()) >= 240);
  TEST_CHECK(static_cast<int>(kps.size()) == 240);

  // Verify ALL 42 box peaks are prioritized first!
  for (int i = 0; i < objPicked; ++i) {
    TEST_CHECK(roi.contains(kps[static_cast<size_t>(i)].x640, kps[static_cast<size_t>(i)].y640));
  }

  // Verify outside features are balanced across all 12 cells of the 4x3 grid.
  int cellCnt[12] = {};
  int outCnt = 0;
  for (size_t i = static_cast<size_t>(objPicked); i < kps.size(); ++i) {
    TEST_CHECK(!roi.contains(kps[i].x640, kps[i].y640));
    const int gx = std::clamp(static_cast<int>(kps[i].x640 * 4.0f / 640.0f), 0, 3);
    const int gy = std::clamp(static_cast<int>(kps[i].y640 * 3.0f / 480.0f), 0, 2);
    cellCnt[gy * 4 + gx]++;
    ++outCnt;
  }
  TEST_CHECK(outCnt == 198);
  int minCell = 999, maxCell = 0;
  for (int c = 0; c < 12; ++c) {
    minCell = std::min(minCell, cellCnt[c]);
    maxCell = std::max(maxCell, cellCnt[c]);
  }
  TEST_CHECK(minCell >= 12);

  // Also test larger box where user ratio (80% box / 20% outside) governs above the 240 floor.
  supervins::ObjectRoi2D bigRoi = roi;
  bigRoi.x0 = 120.0f; bigRoi.y0 = 80.0f; bigRoi.x1 = 520.0f; bigRoi.y1 = 400.0f;
  bigRoi.polyArea = 400.0f * 320.0f;
  bigRoi.quota = 0.80f;
  std::vector<TestKp> kpsBig;
  for (int r = 0; r < 14; ++r) {
    for (int c = 0; c < 20; ++c) {
      kpsBig.push_back(TestKp{130.0f + c * 19.0f, 90.0f + r * 22.0f, 0.8f, 1.0f, 1.0f});
    }
  }  // 280 inside
  for (int i = 0; i < 200; ++i) {
    kpsBig.push_back(TestKp{20.0f + static_cast<float>(i % 20) * 4.0f,
                            20.0f + static_cast<float>(i / 20) * 40.0f, 2.0f, 1.0f, 1.0f});
  }
  int bigObjPicked = 0;
  supervins::selectTopKWithObjectRoi(kpsBig, 400, bigRoi, true, 0.80f, &bigObjPicked);
  TEST_CHECK(bigObjPicked == 280);
  // ceil(280 * 0.2 / 0.8) = 70 outside -> total 350.
  TEST_CHECK(static_cast<int>(kpsBig.size()) == 350);

  std::printf("[PASS] ROI slot fill: small-box obj=%d total=%zu (4x3 grid min=%d max=%d), big-box obj=%d total=%zu\n",
              objPicked, kps.size(), minCell, maxCell, bigObjPicked, kpsBig.size());
}

}  // namespace

int main() {
  testRaCoAreaDownsampling();
  testRoiSlotFill();
  std::printf("ALL PHASE 3B HOST TESTS PASSED!\n");
  return 0;
}
