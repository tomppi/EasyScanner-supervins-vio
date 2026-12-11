#pragma once

#include <cstdint>
#include <string>

namespace splatlock {

struct alignas(16) VkLockProjG {
  float u, v, con_x, con_y;
  float con_z, alpha_eff, r, g;
  float b, z_cam, pad0, pad1;
};
static_assert(sizeof(VkLockProjG) == 48, "VkLockProjG must match GLSL std430 layout");

class SplatLockVulkan {
 public:
  SplatLockVulkan();
  ~SplatLockVulkan();

  SplatLockVulkan(const SplatLockVulkan&) = delete;
  SplatLockVulkan& operator=(const SplatLockVulkan&) = delete;

  bool init();
  bool isReady() const { return ready_; }
  bool hasScene() const { return ready_ && scene_G_ > 0; }
  const std::string& deviceName() const { return device_name_; }

  // Uploads static 3DGS scene attributes once into persistent GPU buffers (zero per-frame upload).
  bool uploadScene(
      int G,
      int sh_degree,
      const float* means3,
      const float* cov9,
      const float* opacities,
      const float* sh);

  // Full 5-pass single-submit GPU render: Project -> Prefix -> Bin -> TileBitonicSort -> Raster.
  // Renders arbitrary (H, W) (e.g. 320x240 in ~2-4 ms at 20 Hz, or 640x480 in ~6-8 ms).
  bool renderSceneGpu(
      const float c2w[16],
      const float K[9],
      int H,
      int W,
      float eps2d,
      float* out_rgb,
      float* out_depth,
      float* out_alpha);

  // Legacy raster-only pass (kept for parity self-test and CPU-projected fallback).
  bool runRasterRgbDepthAlpha(
      const VkLockProjG* proj, int num_proj,
      const int32_t* tile_indices, int num_indices,
      const uint32_t* tile_ranges, int tiles_x, int tiles_y,
      int H, int W,
      float* out_rgb,
      float* out_depth,
      float* out_alpha);

  void release();

 private:
  struct Impl;
  Impl* impl_ = nullptr;
  bool ready_ = false;
  int scene_G_ = 0;
  int scene_sh_deg_ = 0;
  uint32_t scene_sh_stride_u32_ = 0;
  std::string device_name_;
};

}  // namespace splatlock
