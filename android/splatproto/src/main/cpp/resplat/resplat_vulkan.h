#pragma once

#include <cstdint>
#include <string>

namespace resplat {

struct alignas(16) VkProjG {
  float u, v, con_x, con_y;
  float con_z, alpha_eff, r, g;
  float b, pad0, pad1, pad2;
};
static_assert(sizeof(VkProjG) == 48, "VkProjG must match GLSL std430 layout");

class ResplatVulkan {
 public:
  ResplatVulkan();
  ~ResplatVulkan();

  ResplatVulkan(const ResplatVulkan&) = delete;
  ResplatVulkan& operator=(const ResplatVulkan&) = delete;

  // Initializes Vulkan compute device, pipelines, and runs a quick CPU-parity self-test.
  bool init();
  bool isReady() const { return ready_; }
  const std::string& deviceName() const { return device_name_; }

  // Exact FP32 tiled FlashAttention-2 on GPU.
  // qkv: [L, 3, H, D], out: [L, H, D], D <= 64.
  bool runFlashSdpa(const float* qkv, int L, int H, int D, float* out);

  // Exact gsplat v1.5.3 forward antialiased 3DGS tile rasterizer on GPU.
  bool runGsplatRaster(
      const VkProjG* proj, int num_proj,
      const int32_t* tile_indices, int num_indices,
      const uint32_t* tile_ranges, int tiles_x, int tiles_y,
      int H, int W,
      float* out_rgb);

  void release();

 private:
  struct Impl;
  Impl* impl_ = nullptr;
  bool ready_ = false;
  std::string device_name_;
};

}  // namespace resplat
