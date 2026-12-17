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

#include "persistent_vio_map.h"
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

static void testPersistentMapConstantsAndDedupAndRefinement() {
  using Map = supervins::PersistentVioMap;
  static_assert(Map::kMaxLandmarks == 100000, "kMaxLandmarks must be 100000");
  static_assert(Map::kMaxObsPerFrame == 96, "kMaxObsPerFrame must be 96");
  static_assert(Map::kMaxRenderPoints == 20000, "kMaxRenderPoints must be 20000");
  TEST_CHECK(std::fabs(Map::kDedupCellM - 0.0025) < 1e-12);
  TEST_CHECK(std::fabs(Map::kDedupDist2M - 0.0025 * 0.0025) < 1e-15);
  TEST_CHECK(std::fabs(Map::kFreezeGapSec - 1.2) < 1e-12);

  // Verify safe defaults on BundledLandmark and IngestCandidate.
  {
    Map::BundledLandmark bl;
    Map::IngestCandidate ic;
    TEST_CHECK(!bl.has_patch);
    TEST_CHECK(!ic.has_patch);
    for (int i = 0; i < 15 * 15; ++i) {
      TEST_CHECK(bl.patch15[i] == 0);
      TEST_CHECK(ic.patch15[i] == 0);
    }
  }

  // Clear global 3D box so ingest is unrestricted.
  supervins::setGlobalObjectBox3D(0, 0, 0, 0, 0, 0, 0, false);
  supervins::setObjectRoi640(0, 0, 0, 0, false);

  Map map;
  const auto d0 = makeUnitDesc(101);
  const Eigen::Vector3d vd(0.0, 0.0, 1.0);
  const Eigen::Vector3d p0(0.0, 0.0, 0.500);
  const Eigen::Vector3d p_3p5mm(0.0035, 0.0, 0.500);  // 3.5 mm > 2.5 mm -> MUST NOT dedup!
  const Eigen::Vector3d p_1p8mm(0.0018, 0.0, 0.500);  // 1.8 mm < 2.5 mm -> MUST dedup & refine!

  Map::IngestCandidate c0;
  c0.fid = 1;
  c0.p_w = p0;
  c0.view_dir = vd;
  c0.desc = d0.data();
  c0.quality_score = 10.0;

  Map::IngestCandidate c1 = c0;
  c1.fid = 2;
  c1.p_w = p_3p5mm;

  map.ingestFromWindow(1.0, {1, 2}, {c0, c1});
  TEST_CHECK(map.size() == 2);  // 2.5 mm dedup keeps 3.5 mm landmarks distinct!

  // 3 running-average multi-view refinements on landmark 0 within kFreezeGapSec = 1.2 s
  // (at t = 1.6 s, dt = 0.6 s would have frozen under old 0.45 s, now stays unfrozen!).
  const Eigen::Vector3d r1(0.0012, 0.0004, 0.5004);
  const Eigen::Vector3d r2(0.0008, -0.0004, 0.4996);
  const Eigen::Vector3d r3(0.0016, 0.0000, 0.5000);
  const Eigen::Vector3d r4(0.0020, 0.0000, 0.5015);  // 4th attempt MUST be ignored (frozen after 3)!

  Map::IngestCandidate cr = c0;
  cr.fid = 10; cr.p_w = r1; map.ingestFromWindow(1.6, {10, 2}, {cr});
  TEST_CHECK(map.size() == 2);
  cr.fid = 11; cr.p_w = r2; map.ingestFromWindow(2.0, {11, 2}, {cr});
  TEST_CHECK(map.size() == 2);
  cr.fid = 12; cr.p_w = r3; map.ingestFromWindow(2.4, {12, 2}, {cr});
  TEST_CHECK(map.size() == 2);
  // After 3 refinements, landmark 0 must be frozen.
  TEST_CHECK(map.telemetry().frozen_landmarks >= 1);
  // 4th refinement must NOT shift landmark 0!
  cr.fid = 13; cr.p_w = r4; map.ingestFromWindow(2.5, {13, 2}, {cr});
  TEST_CHECK(map.size() == 2);

  std::vector<Eigen::Vector3d> frustum_pts;
  map.copyFrustumLandmarks(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 0.05, 2.0, 10, frustum_pts);
  TEST_CHECK(frustum_pts.size() == 2);
  const Eigen::Vector3d expected_avg = (p0 + r1 + r2 + r3) / 4.0;
  double best_err = 1e9;
  for (const auto &pt : frustum_pts) {
    best_err = std::min(best_err, (pt - expected_avg).norm());
  }
  TEST_CHECK(best_err < 1e-9);

  // Verify BA-locked landmarks remain permanently frozen against ingestFromWindow.
  std::vector<Map::BundledLandmark> bundled(1);
  bundled[0].p_w = Eigen::Vector3d(0.10, -0.05, 0.60);
  bundled[0].view_dirs[0] = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
  bundled[0].num_views = 1;
  std::memcpy(bundled[0].desc, d0.data(), 64 * sizeof(float));
  TEST_CHECK(map.installBundledMap(5.0, bundled) == 1);
  TEST_CHECK(map.baLocked());

  Map::IngestCandidate c_ba = c0;
  c_ba.fid = 99;
  c_ba.p_w = bundled[0].p_w + Eigen::Vector3d(0.001, 0.001, 0.0);
  c_ba.quality_score = 9999.0;
  map.ingestFromWindow(5.1, {99}, {c_ba});
  map.copyFrustumLandmarks(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 0.05, 2.0, 10, frustum_pts);
  TEST_CHECK(frustum_pts.size() == 1);
  TEST_CHECK((frustum_pts[0] - bundled[0].p_w).norm() < 1e-12);
  std::printf("[PASS] PersistentVioMap constants, 2.5mm dedup, 1.2s/3-step running avg, BA lock\n");
}

static void testExtractPatch15() {
  using Map = supervins::PersistentVioMap;
  const int W = 128, H = 96;
  std::vector<uint8_t> flat(static_cast<size_t>(W) * H, 128);
  uint8_t patch[15 * 15] = {};
  TEST_CHECK(!Map::extractPatch15(flat.data(), W, H, W, 64.0f, 48.0f, patch));
  TEST_CHECK(!Map::extractPatch15(nullptr, W, H, W, 64.0f, 48.0f, patch));

  // Low-contrast ramp with std < 4.0 must be rejected.
  std::vector<uint8_t> low_c(static_cast<size_t>(W) * H, 100);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      low_c[static_cast<size_t>(y) * W + x] = static_cast<uint8_t>(100 + (x % 4));
    }
  }
  TEST_CHECK(!Map::extractPatch15(low_c.data(), W, H, W, 64.0f, 48.0f, patch));

  // Rich synthetic texture must succeed in bounds and reject out-of-bounds.
  std::vector<uint8_t> tex;
  renderSynthImage(tex, W, H);
  TEST_CHECK(!Map::extractPatch15(tex.data(), W, H, W, 6.5f, 48.0f, patch));
  TEST_CHECK(!Map::extractPatch15(tex.data(), W, H, W, 64.0f, 6.9f, patch));
  TEST_CHECK(!Map::extractPatch15(tex.data(), W, H, W, static_cast<float>(W - 8), 48.0f, patch));
  TEST_CHECK(!Map::extractPatch15(tex.data(), W, H, W, 64.0f, static_cast<float>(H - 8), patch));
  TEST_CHECK(Map::extractPatch15(tex.data(), W, H, W, 40.35f, 35.70f, patch));

  // Verify bilinear accuracy at center (7, 7) against analytical texture.
  const double expected_center = evalSynthTex(40.35, 35.70);
  TEST_CHECK(std::fabs(static_cast<double>(patch[7 * 15 + 7]) - expected_center) < 3.0);
  std::printf("[PASS] PersistentVioMap::extractPatch15 bounds, flat rejection & bilinear accuracy\n");
}

static void testMatchFrame96CapAndZncc(int live_w, int live_h) {
  using Map = supervins::PersistentVioMap;
  supervins::setGlobalObjectBox3D(0, 0, 0, 0, 0, 0, 0, false);
  supervins::setObjectRoi640(0, 0, 0, 0, false);

  supervins::CameraModel cam;
  cam.fx = 450.0;
  cam.fy = 450.0;
  cam.cx = 320.0;
  cam.cy = 240.0;
  cam.width = 640;
  cam.height = 480;

  // Render reference texture (used to extract landmark patches) and live texture with
  // photometric gain+bias shift (proving ZNCC invariance).
  std::vector<uint8_t> ref_luma, live_luma;
  renderSynthImage(ref_luma, live_w, live_h, 1.0, 0.0);
  renderSynthImage(live_luma, live_w, live_h, 1.12, 9.0);

  const double sx = static_cast<double>(live_w) / 640.0;
  const double sy = static_cast<double>(live_h) / 480.0;

  // Build 140 3D landmarks across a 14x10 grid in front of the camera (Z in [0.45, 0.85] m).
  const Eigen::Matrix3d R_WC = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d p_CinW(0.0, 0.0, 0.0);

  std::vector<Map::BundledLandmark> bundled;
  std::vector<Eigen::Vector2d> gt_uv;
  std::vector<std::vector<float>> descs;
  std::mt19937 rng(2026);
  std::uniform_real_distribution<double> z_dist(0.45, 0.85);
  std::uniform_real_distribution<double> jit_dist(-6.0, 6.0);

  for (int gy = 0; gy < 10; ++gy) {
    for (int gx = 0; gx < 14; ++gx) {
      const double u_gt = 48.0 + gx * 42.0 + jit_dist(rng);
      const double v_gt = 44.0 + gy * 43.0 + jit_dist(rng);
      const double z = z_dist(rng);
      const Eigen::Vector3d pw((u_gt - cam.cx) * z / cam.fx,
                               (v_gt - cam.cy) * z / cam.fy,
                               z);
      const float u_live = static_cast<float>((u_gt + 0.5) * sx - 0.5);
      const float v_live = static_cast<float>((v_gt + 0.5) * sy - 0.5);

      Map::BundledLandmark bl;
      bl.p_w = pw;
      bl.view_dirs[0] = pw.normalized().cast<float>();
      bl.num_views = 1;
      auto d = makeUnitDesc(static_cast<uint32_t>(1000 + gy * 100 + gx));
      std::memcpy(bl.desc, d.data(), 64 * sizeof(float));
      bl.obs_count = 5;
      bl.max_parallax_deg = 22.0f;
      bl.rms_reproj_px = 0.4f;
      bl.has_patch = Map::extractPatch15(ref_luma.data(), live_w, live_h, live_w, u_live, v_live, bl.patch15);
      TEST_CHECK(bl.has_patch);

      bundled.push_back(bl);
      gt_uv.emplace_back(u_gt, v_gt);
      descs.push_back(std::move(d));
    }
  }

  Map map;
  TEST_CHECK(map.installBundledMap(10.0, bundled) == 140);

  // Build live detections with deliberate RaCo localization error (~1.4..1.8 canonical px),
  // varied per keypoint so PoseLib pose recovers accurately while every raw detection is noisy.
  std::uniform_real_distribution<double> shift_mag(1.1, 1.5);
  std::uniform_real_distribution<double> ang_dist(0.0, 2.0 * M_PI);
  std::vector<float> kp_xy(bundled.size() * 2);
  std::vector<float> desc_flat(bundled.size() * 64);
  for (size_t i = 0; i < bundled.size(); ++i) {
    const double r = shift_mag(rng);
    const double a = ang_dist(rng);
    kp_xy[2 * i + 0] = static_cast<float>(gt_uv[i].x() + r * std::cos(a));
    kp_xy[2 * i + 1] = static_cast<float>(gt_uv[i].y() + r * std::sin(a));
    std::memcpy(desc_flat.data() + i * 64, descs[i].data(), 64 * sizeof(float));
  }

  // 1) Backward-compatible call (without live_luma) must still accept and emit 96 obs with zncc_refined == 0.
  SplatObsFrame frame_raw;
  std::unordered_set<int> empty_active;
  const auto st_raw = map.matchFrame(
      12.0, R_WC, p_CinW, cam, empty_active,
      kp_xy.data(), desc_flat.data(), nullptr, static_cast<int>(bundled.size()), frame_raw);
  if (!st_raw.accepted) {
    std::fprintf(stderr, "st_raw rejected: reason=%s proj=%d mnn=%d inl=%d emit=%d med=%.3f grav=%.3f shift=%.2fmm rot=%.3f\n",
                 st_raw.reject_reason, st_raw.projected, st_raw.mnn_pairs, st_raw.pnp_inliers,
                 st_raw.emitted, st_raw.med_reproj_px, st_raw.grav_err_deg, st_raw.shift_mm, st_raw.rot_deg);
  }
  TEST_CHECK(st_raw.accepted);
  TEST_CHECK(st_raw.emitted == 96);
  TEST_CHECK(st_raw.zncc_refined == 0);
  TEST_CHECK(frame_raw.obs.size() == 96);

  // 2) Live ZNCC refinement call with live_luma at live_w x live_h!
  SplatObsFrame frame_zncc;
  const auto st_zncc = map.matchFrame(
      12.5, R_WC, p_CinW, cam, empty_active,
      kp_xy.data(), desc_flat.data(), nullptr, static_cast<int>(bundled.size()),
      frame_zncc, nullptr, nullptr,
      live_luma.data(), live_w, live_h, live_w);
  TEST_CHECK(st_zncc.accepted);
  TEST_CHECK(st_zncc.emitted == 96);
  TEST_CHECK(st_zncc.zncc_refined >= 92);

  // Measure sub-pixel recovery error against exact ground-truth projections.
  std::vector<double> raw_errs, zncc_errs;
  for (size_t i = 0; i < frame_zncc.obs.size(); ++i) {
    const auto &o = frame_zncc.obs[i];
    const Eigen::Vector2d gt_un(o.p_w_vio.x() / o.p_w_vio.z(), o.p_w_vio.y() / o.p_w_vio.z());
    const double err_z = (o.uv_norm - gt_un).norm() * cam.fx;
    zncc_errs.push_back(err_z);
    const auto &o_raw = frame_raw.obs[i];
    const Eigen::Vector2d gt_un_r(o_raw.p_w_vio.x() / o_raw.p_w_vio.z(), o_raw.p_w_vio.y() / o_raw.p_w_vio.z());
    raw_errs.push_back((o_raw.uv_norm - gt_un_r).norm() * cam.fx);
  }
  std::sort(raw_errs.begin(), raw_errs.end());
  std::sort(zncc_errs.begin(), zncc_errs.end());
  const double med_raw = raw_errs[raw_errs.size() / 2];
  const double med_zncc = zncc_errs[zncc_errs.size() / 2];
  const double p90_zncc = zncc_errs[(zncc_errs.size() * 9) / 10];
  std::printf("[PASS] PersistentVioMap matchFrame (%dx%d): emitted=%d zncc_refined=%d raw_med=%.3fpx -> zncc_med=%.4fpx (p90=%.4fpx)\n",
              live_w, live_h, st_zncc.emitted, st_zncc.zncc_refined, med_raw, med_zncc, p90_zncc);
  TEST_CHECK(med_raw > 1.0);
  TEST_CHECK(med_zncc < 0.15);
  TEST_CHECK(p90_zncc < 0.15);

  // 3a) Guard test: flat/occluded live_luma MUST reject 100% of ZNCC refinements and leave raw obs bit-exact!
  std::vector<uint8_t> flat_luma(static_cast<size_t>(live_w) * static_cast<size_t>(live_h), 128);
  SplatObsFrame frame_flat;
  const auto st_flat = map.matchFrame(
      13.0, R_WC, p_CinW, cam, empty_active,
      kp_xy.data(), desc_flat.data(), nullptr, static_cast<int>(bundled.size()),
      frame_flat, nullptr, nullptr,
      flat_luma.data(), live_w, live_h, live_w);
  TEST_CHECK(st_flat.accepted);
  TEST_CHECK(st_flat.emitted == 96);
  TEST_CHECK(st_flat.zncc_refined == 0);
  for (size_t i = 0; i < frame_flat.obs.size(); ++i) {
    TEST_CHECK((frame_flat.obs[i].uv_norm - frame_raw.obs[i].uv_norm).norm() < 1e-12);
  }

  // 3b) Guard test: uncorrelated random noise live_luma must reject >= 97% of ZNCC refinements!
  std::vector<uint8_t> wrong_luma(static_cast<size_t>(live_w) * static_cast<size_t>(live_h));
  std::mt19937 noise_rng(98765);
  std::uniform_int_distribution<int> pix_dist(0, 255);
  for (auto &px : wrong_luma) px = static_cast<uint8_t>(pix_dist(noise_rng));
  SplatObsFrame frame_bad;
  const auto st_bad = map.matchFrame(
      13.5, R_WC, p_CinW, cam, empty_active,
      kp_xy.data(), desc_flat.data(), nullptr, static_cast<int>(bundled.size()),
      frame_bad, nullptr, nullptr,
      wrong_luma.data(), live_w, live_h, live_w);
  TEST_CHECK(st_bad.accepted);
  TEST_CHECK(st_bad.emitted == 96);
  TEST_CHECK(st_bad.zncc_refined <= 2);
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
  testPersistentMapConstantsAndDedupAndRefinement();
  testExtractPatch15();
  testMatchFrame96CapAndZncc(640, 480);
  testMatchFrame96CapAndZncc(1920, 1440);
  testRaCoAreaDownsampling();
  testRoiSlotFill();
  std::printf("ALL PHASE 3B HOST TESTS PASSED!\n");
  return 0;
}
