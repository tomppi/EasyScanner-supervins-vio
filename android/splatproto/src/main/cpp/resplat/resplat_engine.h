#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace resplat {

constexpr int kImgH = 512;
constexpr int kImgW = 384;
constexpr int kVitH = 504;
constexpr int kVitW = 378;
constexpr int kLatH = 128;
constexpr int kLatW = 96;
constexpr int kH8 = 64;
constexpr int kW8 = 48;
constexpr int kH32 = 16;
constexpr int kW32 = 12;
constexpr int kHmv = 32;
constexpr int kWmv = 24;

struct Config {
  std::string model_dir;        // Directory containing the 34 rs_*.tflite files
  std::string qnn_skel_dir;     // Directory containing libQnnHtp.so & libQnnHtpV73Skel.so
  std::string qnn_cache_dir;    // Writable directory for persistent QNN HTP context cache
  bool use_qnn_htp = true;
  bool keep_refine_resident = true;
  int num_threads = 6;
  int num_refine = 4;           // 0, 2, or 4
  float near_plane = 0.01f;
  float far_plane = 200.0f;
  float pose_scale = 6.0f;      // World-to-DL3DV scale already applied to input c2w translations
  int rot_code = 90;            // Upright rotation (0/90/180/270) persisted in .resplat.state
  std::string save_state_path;  // Optional path to persist compact RSS1 .resplat.state checkpoint
  int inter_invoke_sleep_ms = 0;// Optional HTP breather between invokes during live VIO coexistence
  int max_anchors = 4;          // Overlapping Base anchor views for O(1) FixAB live patch
  float carve_margin_mm = 12.0f;// Free-space carving margin (metric mm) against Base solid depth
  std::function<void(const std::string&)> log_cb;
  // Optional progress callback: returns false to cancel.
  std::function<bool(const std::string&, float)> progress_cb;
};

struct StateHeaderInfo {
  bool valid = false;
  int V = 0;
  int rot_code = 90;
  float pose_scale = 6.0f;
  float near_plane = 0.01f;
  float far_plane = 200.0f;
};

struct PatchResult {
  bool ok = false;
  int total_views = 0;
  int total_gaussians = 0;
  int carved_gaussians = 0;
  int anchors_used = 0;
  std::string error;
};

struct InputView {
  const uint8_t* rgb_u8 = nullptr; // [kImgH * kImgW * 3] RGB NHWC
  float c2w[16] = {};              // Row-major 4x4 camera-to-world (in scaled scene units)
  float K_norm[9] = {};            // Row-major 3x3 normalized by (kImgW, kImgH)
};

struct ModelTiming {
  std::string name;
  std::string backend;
  double load_ms = 0.0;
  double invoke_ms = 0.0;
  int invokes = 0;
};

struct StageProfile {
  double group_a_ms = 0.0;
  double group_b_ms = 0.0;
  double group_c_ms = 0.0;
  double cost_vol_ms = 0.0;
  double sdpa_ms = 0.0;
  double kdtree_ms = 0.0;
  double knn_attn_ms = 0.0;
  double render_ms = 0.0;
  double total_ms = 0.0;
  long peak_rss_kb = 0;
  std::vector<ModelTiming> models;
};

struct Gaussians {
  int V = 0;
  int N = 0;                       // V * kLatH * kLatW
  float pose_scale = 1.0f;
  std::vector<float> means;        // [N * 3] in scaled scene units
  std::vector<float> scales;       // [N * 3]
  std::vector<float> rots_xyzw;    // [N * 4] normalized camera-local xyzw
  std::vector<float> opacities;    // [N] in (0, 1)
  std::vector<float> sh_c16;       // [N * 3 * 16] channel-major (R0..R15, G0..G15, B0..B15)
  std::vector<float> cov9;         // [N * 9] world-space 3x3 covariance
  std::vector<float> view_c2w;     // [V * 16] per-view c2w for fixed-rotation world PLY export
};

bool runReSplat(
    const Config& cfg,
    const std::vector<InputView>& views,
    Gaussians& out_gaussians,
    StageProfile& out_profile,
    const std::function<void(int, const Gaussians&)>& step_cb = nullptr);

void renderViews(
    const Gaussians& g,
    const std::vector<const float*>& c2ws,
    const std::vector<const float*>& K_norms,
    float near_plane,
    float far_plane,
    int num_threads,
    std::vector<float>& out_rgb);

bool writeMetricPly(const std::string& path, const Gaussians& g);

bool readStateHeader(const std::string& state_path, StateHeaderInfo& out_info);

// Incremental O(1) Live Patch Refinement (FixAB):
//   1. Picks up to cfg.max_anchors nearest overlapping Base views from `state_path`
//   2. Runs Anchor-Guided Group A+B on [anchors + new_views] and slices ONLY `new_views`
//   3. Applies Free-Space Carving against Base rendered depth (suppresses front stereo floaters)
//   4. Runs O(1) Local-Window Group C on [anchors + carved new_views] while rendering frozen Base
//   5. Atomically commits updated `state_path` and `out_ply_path`
bool runReSplatPatchFixAB(
    const Config& cfg,
    const std::string& state_path,
    const std::string& out_ply_path,
    const std::vector<InputView>& new_views,
    PatchResult& out_res,
    StageProfile& out_profile);

}  // namespace resplat
