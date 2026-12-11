#include "splat_lock_vulkan.h"

#include "splat_lock_bin_spv.h"
#include "splat_lock_prefix_spv.h"
#include "splat_lock_project_spv.h"
#include "splat_lock_raster_spv.h"
#include "splat_lock_tilesort_spv.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#define SLVK_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "SplatLockVk", __VA_ARGS__)
#define SLVK_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "SplatLockVk", __VA_ARGS__)
#else
#define SLVK_LOGI(...) do { std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#define SLVK_LOGW(...) do { std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif

namespace splatlock {

namespace {

constexpr uint32_t kMaxTileGauss = 2048u;
constexpr uint32_t kMaxGlobalTileIndices = 2500000u;

struct GpuBuf {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void* mapped = nullptr;
  size_t capacity = 0;
  bool is_coherent = true;
};

struct ComputePass {
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout pl = VK_NULL_HANDLE;
  VkPipeline pipe = VK_NULL_HANDLE;
  VkDescriptorSet ds = VK_NULL_HANDLE;
};

struct alignas(16) ProjectPush {
  float m0[4];
  float m1[4];
  float m2[4];
  float cam_w_eps[4];
  float intr[4];
  uint32_t dims[4];  // G, H, W, tiles_x
  uint32_t cfg[4];   // tiles_y, sh_deg, sh_stride_u32, max_proj
};
static_assert(sizeof(ProjectPush) == 112, "ProjectPush must match GLSL push_constant layout");

struct PrefixPush {
  uint32_t num_tiles;
  uint32_t max_per_tile;
  uint32_t max_total_indices;
  uint32_t pad;
};

struct BinPush {
  uint32_t tiles_x;
  uint32_t tiles_y;
  uint32_t max_proj;
  uint32_t pad;
};

struct SortPush {
  uint32_t tiles_x;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};

struct RasterPush {
  uint32_t H;
  uint32_t W;
  uint32_t tiles_x;
  uint32_t tiles_y;
};

static inline uint16_t floatToHalf(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant = (mant | 0x00800000u) >> (1 - exp);
    return uint16_t(sign | ((mant + 0x00001000u) >> 13));
  } else if (exp >= 31) {
    if (exp == 143 && mant != 0) return uint16_t(sign | 0x7E00u);
    return uint16_t(sign | 0x7BFFu);
  }
  uint32_t rounded = (uint32_t(exp) << 10) + ((mant + 0x00001000u) >> 13);
  if (rounded >= 0x7C00u) rounded = 0x7BFFu;
  return uint16_t(sign | rounded);
}

static inline uint32_t packHalf2(float a, float b) {
  return uint32_t(floatToHalf(a)) | (uint32_t(floatToHalf(b)) << 16u);
}

static inline void invertRigidC2w(const float c2w[16], float w2c[16]) {
  const float R00 = c2w[0], R01 = c2w[1], R02 = c2w[2], tx = c2w[3];
  const float R10 = c2w[4], R11 = c2w[5], R12 = c2w[6], ty = c2w[7];
  const float R20 = c2w[8], R21 = c2w[9], R22 = c2w[10], tz = c2w[11];
  w2c[0] = R00; w2c[1] = R10; w2c[2] = R20;
  w2c[3] = -(R00 * tx + R10 * ty + R20 * tz);
  w2c[4] = R01; w2c[5] = R11; w2c[6] = R21;
  w2c[7] = -(R01 * tx + R11 * ty + R21 * tz);
  w2c[8] = R02; w2c[9] = R12; w2c[10] = R22;
  w2c[11] = -(R02 * tx + R12 * ty + R22 * tz);
  w2c[12] = 0.0f; w2c[13] = 0.0f; w2c[14] = 0.0f; w2c[15] = 1.0f;
}

}  // namespace

struct SplatLockVulkan::Impl {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t q_family = 0;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool = VK_NULL_HANDLE;

  ComputePass pass_project;
  ComputePass pass_prefix;
  ComputePass pass_bin;
  ComputePass pass_sort;
  ComputePass pass_raster;

  // Persistent GPU scene buffers (uploaded once on load / hot-swap)
  GpuBuf buf_scene_mean_op, buf_scene_cov_a, buf_scene_cov_b, buf_scene_sh;

  // Per-frame transient buffers (grown lazily, zero realloc in steady state)
  GpuBuf buf_proj, buf_rect, buf_counters, buf_tile_counts, buf_tile_cursor;
  GpuBuf buf_tidx, buf_tkey, buf_trng;
  GpuBuf buf_rgb, buf_depth, buf_alpha;

  uint32_t findMemType(uint32_t type_bits, VkMemoryPropertyFlags req) const {
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) && ((props.memoryTypes[i].propertyFlags & req) == req)) {
        return i;
      }
    }
    return UINT32_MAX;
  }

  void freeBuf(GpuBuf& b) {
    if (b.mapped) { vkUnmapMemory(device, b.mem); b.mapped = nullptr; }
    if (b.buf) { vkDestroyBuffer(device, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
    if (b.mem) { vkFreeMemory(device, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
    b.capacity = 0;
    b.is_coherent = true;
  }

  void invalidateIfNeeded(const GpuBuf& b) const {
    if (b.is_coherent || !b.mem) return;
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    range.memory = b.mem;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    vkInvalidateMappedMemoryRanges(device, 1, &range);
  }

  bool ensureBuf(GpuBuf& b, size_t need_bytes, VkBufferUsageFlags extra_usage = 0, bool prefer_cached_readback = false) {
    const size_t min_bytes = std::max<size_t>(256, need_bytes);
    if (b.buf && b.capacity >= min_bytes) return true;
    freeBuf(b);
    const size_t alloc_sz = (min_bytes + 4095u) & ~size_t(4095u);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = alloc_sz;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra_usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bci, nullptr, &b.buf) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, b.buf, &req);
    uint32_t mt = UINT32_MAX;
    if (prefer_cached_readback) {
      // Adreno 740 readback: HOST_CACHED avoids ~30x slower uncached write-combining CPU reads on ARM64!
      mt = findMemType(req.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
      if (mt == UINT32_MAX) {
        mt = findMemType(req.memoryTypeBits,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
      }
    }
    if (mt == UINT32_MAX) {
      mt = findMemType(req.memoryTypeBits,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mt == UINT32_MAX) {
      mt = findMemType(req.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mt == UINT32_MAX) { freeBuf(b); return false; }

    VkPhysicalDeviceMemoryProperties mprops{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mprops);
    b.is_coherent = (mprops.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vkAllocateMemory(device, &mai, nullptr, &b.mem) != VK_SUCCESS) { freeBuf(b); return false; }
    if (vkBindBufferMemory(device, b.buf, b.mem, 0) != VK_SUCCESS) { freeBuf(b); return false; }
    if (vkMapMemory(device, b.mem, 0, alloc_sz, 0, &b.mapped) != VK_SUCCESS) { freeBuf(b); return false; }
    b.capacity = alloc_sz;
    return true;
  }

  bool buildPass(ComputePass& p, uint32_t num_bufs, uint32_t push_bytes,
                 const unsigned char* spv_bytes_ptr, size_t spv_bytes) {
    std::vector<VkDescriptorSetLayoutBinding> binds(num_bufs);
    for (uint32_t i = 0; i < num_bufs; ++i) {
      binds[i] = {};
      binds[i].binding = i;
      binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      binds[i].descriptorCount = 1;
      binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl_ci.bindingCount = num_bufs;
    dsl_ci.pBindings = binds.data();
    if (vkCreateDescriptorSetLayout(device, &dsl_ci, nullptr, &p.dsl) != VK_SUCCESS) return false;

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &p.dsl;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(device, &pl_ci, nullptr, &p.pl) != VK_SUCCESS) return false;

    std::vector<uint32_t> spv_words(spv_bytes / 4);
    std::memcpy(spv_words.data(), spv_bytes_ptr, spv_bytes);
    VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm_ci.codeSize = spv_bytes;
    sm_ci.pCode = spv_words.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &sm_ci, nullptr, &sm) != VK_SUCCESS) return false;

    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = sm;
    cpi.stage.pName = "main";
    cpi.layout = p.pl;
    VkResult pres = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe);
    vkDestroyShaderModule(device, sm, nullptr);
    if (pres != VK_SUCCESS) return false;

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = desc_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &p.dsl;
    return vkAllocateDescriptorSets(device, &dsai, &p.ds) == VK_SUCCESS;
  }

  void destroyPass(ComputePass& p) {
    if (p.pipe) { vkDestroyPipeline(device, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
    if (p.pl) { vkDestroyPipelineLayout(device, p.pl, nullptr); p.pl = VK_NULL_HANDLE; }
    if (p.dsl) { vkDestroyDescriptorSetLayout(device, p.dsl, nullptr); p.dsl = VK_NULL_HANDLE; }
    p.ds = VK_NULL_HANDLE;
  }

  void bindPassBuffers(const ComputePass& p, const std::vector<const GpuBuf*>& bufs) {
    std::vector<VkDescriptorBufferInfo> infos(bufs.size());
    std::vector<VkWriteDescriptorSet> writes(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
      infos[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
      writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      writes[i].dstSet = p.ds;
      writes[i].dstBinding = uint32_t(i);
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device, uint32_t(writes.size()), writes.data(), 0, nullptr);
  }

  void computeBarrier(VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      VkAccessFlags src_access = VK_ACCESS_SHADER_WRITE_BIT) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd_buf, src_stage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
  }

  void hostReadBarrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
  }

  bool submitAndWait() {
    if (vkEndCommandBuffer(cmd_buf) != VK_SUCCESS) return false;
    vkResetFences(device, 1, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_buf;
    if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
    return vkWaitForFences(device, 1, &fence, VK_TRUE, 3000000000ULL) == VK_SUCCESS;
  }

  void destroy(bool wait_idle) {
    if (device) {
      if (wait_idle) vkDeviceWaitIdle(device);
      freeBuf(buf_scene_mean_op);
      freeBuf(buf_scene_cov_a);
      freeBuf(buf_scene_cov_b);
      freeBuf(buf_scene_sh);
      freeBuf(buf_proj);
      freeBuf(buf_rect);
      freeBuf(buf_counters);
      freeBuf(buf_tile_counts);
      freeBuf(buf_tile_cursor);
      freeBuf(buf_tidx);
      freeBuf(buf_tkey);
      freeBuf(buf_trng);
      freeBuf(buf_rgb);
      freeBuf(buf_depth);
      freeBuf(buf_alpha);
      destroyPass(pass_project);
      destroyPass(pass_prefix);
      destroyPass(pass_bin);
      destroyPass(pass_sort);
      destroyPass(pass_raster);
      if (desc_pool) vkDestroyDescriptorPool(device, desc_pool, nullptr);
      if (fence) vkDestroyFence(device, fence, nullptr);
      if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
      vkDestroyDevice(device, nullptr);
      device = VK_NULL_HANDLE;
    }
    if (instance) {
      vkDestroyInstance(instance, nullptr);
      instance = VK_NULL_HANDLE;
    }
  }
};

SplatLockVulkan::SplatLockVulkan() = default;
SplatLockVulkan::~SplatLockVulkan() { release(); }

void SplatLockVulkan::release() {
  const bool was_ready = ready_;
  ready_ = false;
  scene_G_ = 0;
  scene_sh_deg_ = 0;
  scene_sh_stride_u32_ = 0;
  if (impl_) {
    impl_->destroy(was_ready);
    delete impl_;
    impl_ = nullptr;
  }
}

bool SplatLockVulkan::init() {
  if (ready_) return true;
  release();
  impl_ = new Impl();

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "SplatLockVk";
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  if (vkCreateInstance(&ici, nullptr, &impl_->instance) != VK_SUCCESS) {
    SLVK_LOGW("vkCreateInstance failed");
    release();
    return false;
  }

  uint32_t dev_count = 0;
  if (vkEnumeratePhysicalDevices(impl_->instance, &dev_count, nullptr) != VK_SUCCESS || dev_count == 0) {
    SLVK_LOGW("No Vulkan physical devices");
    release();
    return false;
  }
  std::vector<VkPhysicalDevice> devs(dev_count);
  vkEnumeratePhysicalDevices(impl_->instance, &dev_count, devs.data());

  bool found = false;
  for (VkPhysicalDevice pd : devs) {
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs.data());
    for (uint32_t qi = 0; qi < qf_count; ++qi) {
      if (qfs[qi].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        impl_->phys = pd;
        impl_->q_family = qi;
        VkPhysicalDeviceProperties dp{};
        vkGetPhysicalDeviceProperties(pd, &dp);
        device_name_ = dp.deviceName;
        found = true;
        break;
      }
    }
    if (found) break;
  }
  if (!found) { release(); return false; }

  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = impl_->q_family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;

  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  if (vkCreateDevice(impl_->phys, &dci, nullptr, &impl_->device) != VK_SUCCESS) {
    SLVK_LOGW("vkCreateDevice failed");
    release();
    return false;
  }
  vkGetDeviceQueue(impl_->device, impl_->q_family, 0, &impl_->queue);

  VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpci.queueFamilyIndex = impl_->q_family;
  if (vkCreateCommandPool(impl_->device, &cpci, nullptr, &impl_->cmd_pool) != VK_SUCCESS) {
    release();
    return false;
  }
  VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbai.commandPool = impl_->cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  if (vkAllocateCommandBuffers(impl_->device, &cbai, &impl_->cmd_buf) != VK_SUCCESS) {
    release();
    return false;
  }
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  if (vkCreateFence(impl_->device, &fci, nullptr, &impl_->fence) != VK_SUCCESS) {
    release();
    return false;
  }

  // 5 pipelines need 8 + 3 + 7 + 3 + 6 = 27 storage buffer descriptors
  VkDescriptorPoolSize pool_sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = 8;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &pool_sz;
  if (vkCreateDescriptorPool(impl_->device, &dpci, nullptr, &impl_->desc_pool) != VK_SUCCESS) {
    release();
    return false;
  }

  if (!impl_->buildPass(impl_->pass_project, 8, sizeof(ProjectPush),
                        splat_lock_project_spv, sizeof(splat_lock_project_spv)) ||
      !impl_->buildPass(impl_->pass_prefix, 3, sizeof(PrefixPush),
                        splat_lock_prefix_spv, sizeof(splat_lock_prefix_spv)) ||
      !impl_->buildPass(impl_->pass_bin, 7, sizeof(BinPush),
                        splat_lock_bin_spv, sizeof(splat_lock_bin_spv)) ||
      !impl_->buildPass(impl_->pass_sort, 3, sizeof(SortPush),
                        splat_lock_tilesort_spv, sizeof(splat_lock_tilesort_spv)) ||
      !impl_->buildPass(impl_->pass_raster, 6, sizeof(RasterPush),
                        splat_lock_raster_spv, sizeof(splat_lock_raster_spv))) {
    SLVK_LOGW("Failed to build 5-pass Vulkan SplatLock pipelines");
    release();
    return false;
  }

  ready_ = true;

  // End-to-end 5-pass GPU parity self-test:
  // Two overlapping Gaussians supplied in REVERSE depth order (far blue first, near red second)
  // -> validates GPU projection, prefix sum, tile binning, shared-mem bitonic depth sort, and raster!
  const float test_means[6] = {0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 1.0f};
  const float s2 = 0.04f * 0.04f;
  const float test_cov9[18] = {
      s2, 0, 0, 0, s2, 0, 0, 0, s2,
      s2, 0, 0, 0, s2, 0, 0, 0, s2,
  };
  const float test_ops[2] = {0.9f, 0.8f};
  // SH DC: rgb = kC0 * dc + 0.5; blue=(0,0,1) -> dc=(-1.7725,-1.7725,+1.7725), red=(1,0,0) -> (+1.7725,-1.7725,-1.7725)
  const float dc_hi = 0.5f / 0.28209479f;
  const float test_sh[6] = {
      -dc_hi, -dc_hi, +dc_hi,
      +dc_hi, -dc_hi, -dc_hi,
  };
  const float eye_c2w[16] = {
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
  };
  const float test_K[9] = {
      100.0f, 0.0f, 16.5f,
      0.0f, 100.0f, 16.5f,
      0.0f, 0.0f, 1.0f,
  };
  std::vector<float> rgb(32 * 32 * 3, -1.0f);
  std::vector<float> dep(32 * 32, -1.0f);
  std::vector<float> alp(32 * 32, -1.0f);
  if (!uploadScene(2, 0, test_means, test_cov9, test_ops, test_sh) ||
      !renderSceneGpu(eye_c2w, test_K, 32, 32, 0.1f, rgb.data(), dep.data(), alp.data())) {
    SLVK_LOGW("Vulkan SplatLock 5-pass self-test execution failed");
    release();
    return false;
  }
  const int cidx = 16 * 32 + 16;
  // Near red (z=1.0, op=0.8) MUST sort ahead of far blue (z=2.0, op=0.9) -> r > 0.7, b < 0.25, z ~ 1.15
  const float rr = rgb[cidx * 3 + 0];
  const float bb = rgb[cidx * 3 + 2];
  const float dd = dep[cidx];
  const float aa = alp[cidx];
  scene_G_ = 0;
  if (!std::isfinite(rr) || !std::isfinite(dd) || rr < 0.65f || bb > 0.30f || dd < 0.95f || dd > 1.35f || aa < 0.90f) {
    SLVK_LOGW("Vulkan SplatLock 5-pass parity FAILED: r=%.3f b=%.3f d=%.3f a=%.3f", rr, bb, dd, aa);
    release();
    return false;
  }
  SLVK_LOGI("Vulkan SplatLock 5-pass GPU pipeline READY on %s (self-test r=%.2f b=%.2f d=%.2f a=%.2f)",
            device_name_.c_str(), rr, bb, dd, aa);
  return true;
}

bool SplatLockVulkan::uploadScene(
    int G,
    int sh_degree,
    const float* means3,
    const float* cov9,
    const float* opacities,
    const float* sh) {
  if (!ready_ || !impl_ || G <= 0 || !means3 || !cov9 || !opacities || !sh) return false;
  const int deg = std::clamp(sh_degree, 0, 3);
  const int d_sh = (deg + 1) * (deg + 1);
  const int n_sh_floats = d_sh * 3;
  const uint32_t sh_stride_u32 = uint32_t((n_sh_floats + 1) / 2);

  const size_t vec4_bytes = size_t(G) * 4 * sizeof(float);
  const size_t sh_bytes = size_t(G) * size_t(sh_stride_u32) * sizeof(uint32_t);
  if (!impl_->ensureBuf(impl_->buf_scene_mean_op, vec4_bytes) ||
      !impl_->ensureBuf(impl_->buf_scene_cov_a, vec4_bytes) ||
      !impl_->ensureBuf(impl_->buf_scene_cov_b, vec4_bytes) ||
      !impl_->ensureBuf(impl_->buf_scene_sh, sh_bytes)) {
    SLVK_LOGW("uploadScene failed to allocate GPU buffers for G=%d", G);
    scene_G_ = 0;
    return false;
  }

  auto* mean_op = static_cast<float*>(impl_->buf_scene_mean_op.mapped);
  auto* cov_a = static_cast<float*>(impl_->buf_scene_cov_a.mapped);
  auto* cov_b = static_cast<float*>(impl_->buf_scene_cov_b.mapped);
  auto* sh_u32 = static_cast<uint32_t*>(impl_->buf_scene_sh.mapped);

  for (int i = 0; i < G; ++i) {
    mean_op[i * 4 + 0] = means3[size_t(i) * 3 + 0];
    mean_op[i * 4 + 1] = means3[size_t(i) * 3 + 1];
    mean_op[i * 4 + 2] = means3[size_t(i) * 3 + 2];
    mean_op[i * 4 + 3] = opacities[i];

    const float* C = cov9 + size_t(i) * 9;
    cov_a[i * 4 + 0] = C[0];  // c00
    cov_a[i * 4 + 1] = C[1];  // c01
    cov_a[i * 4 + 2] = C[2];  // c02
    cov_a[i * 4 + 3] = C[4];  // c11
    cov_b[i * 4 + 0] = C[5];  // c12
    cov_b[i * 4 + 1] = C[8];  // c22
    cov_b[i * 4 + 2] = 0.0f;
    cov_b[i * 4 + 3] = 0.0f;

    const float* s_in = sh + size_t(i) * size_t(n_sh_floats);
    uint32_t* s_out = sh_u32 + size_t(i) * size_t(sh_stride_u32);
    for (uint32_t k = 0; k < sh_stride_u32; ++k) {
      const int idx0 = int(k * 2u);
      const float f0 = s_in[idx0];
      const float f1 = (idx0 + 1 < n_sh_floats) ? s_in[idx0 + 1] : 0.0f;
      s_out[k] = packHalf2(f0, f1);
    }
  }

  scene_G_ = G;
  scene_sh_deg_ = deg;
  scene_sh_stride_u32_ = sh_stride_u32;
  SLVK_LOGI("Uploaded persistent GPU scene: G=%d sh_deg=%d (%.1f MB)",
            G, deg, double(vec4_bytes * 3 + sh_bytes) / (1024.0 * 1024.0));
  return true;
}

bool SplatLockVulkan::renderSceneGpu(
    const float c2w[16],
    const float K[9],
    int H,
    int W,
    float eps2d,
    float* out_rgb,
    float* out_depth,
    float* out_alpha) {
  if (!ready_ || !impl_ || scene_G_ <= 0 || H <= 0 || W <= 0) return false;

  const uint32_t G = uint32_t(scene_G_);
  const uint32_t tiles_x = uint32_t((W + 15) / 16);
  const uint32_t tiles_y = uint32_t((H + 15) / 16);
  const uint32_t num_tiles = tiles_x * tiles_y;
  const uint32_t max_total_indices = std::min<uint32_t>(num_tiles * kMaxTileGauss, kMaxGlobalTileIndices);

  const size_t pix_count = size_t(H) * size_t(W);
  const size_t rgb_bytes = pix_count * 3 * sizeof(float);
  const size_t map_bytes = pix_count * sizeof(float);

  if (!impl_->ensureBuf(impl_->buf_proj, size_t(G) * sizeof(VkLockProjG)) ||
      !impl_->ensureBuf(impl_->buf_rect, size_t(G) * sizeof(uint32_t)) ||
      !impl_->ensureBuf(impl_->buf_counters, 16) ||
      !impl_->ensureBuf(impl_->buf_tile_counts, size_t(num_tiles) * sizeof(uint32_t)) ||
      !impl_->ensureBuf(impl_->buf_tile_cursor, size_t(num_tiles) * sizeof(uint32_t)) ||
      !impl_->ensureBuf(impl_->buf_trng, size_t(num_tiles) * 2 * sizeof(uint32_t)) ||
      !impl_->ensureBuf(impl_->buf_tidx, size_t(max_total_indices) * sizeof(int32_t)) ||
      !impl_->ensureBuf(impl_->buf_tkey, size_t(max_total_indices) * sizeof(uint32_t)) ||
      !impl_->ensureBuf(impl_->buf_rgb, rgb_bytes, 0, /*prefer_cached_readback=*/true) ||
      !impl_->ensureBuf(impl_->buf_depth, map_bytes, 0, /*prefer_cached_readback=*/true) ||
      !impl_->ensureBuf(impl_->buf_alpha, map_bytes, 0, /*prefer_cached_readback=*/true)) {
    return false;
  }

  impl_->bindPassBuffers(impl_->pass_project, {
      &impl_->buf_scene_mean_op, &impl_->buf_scene_cov_a, &impl_->buf_scene_cov_b,
      &impl_->buf_scene_sh, &impl_->buf_proj, &impl_->buf_rect,
      &impl_->buf_counters, &impl_->buf_tile_counts});
  impl_->bindPassBuffers(impl_->pass_prefix, {
      &impl_->buf_tile_counts, &impl_->buf_trng, &impl_->buf_tile_cursor});
  impl_->bindPassBuffers(impl_->pass_bin, {
      &impl_->buf_counters, &impl_->buf_proj, &impl_->buf_rect,
      &impl_->buf_trng, &impl_->buf_tile_cursor, &impl_->buf_tidx, &impl_->buf_tkey});
  impl_->bindPassBuffers(impl_->pass_sort, {
      &impl_->buf_trng, &impl_->buf_tidx, &impl_->buf_tkey});
  impl_->bindPassBuffers(impl_->pass_raster, {
      &impl_->buf_proj, &impl_->buf_tidx, &impl_->buf_trng,
      &impl_->buf_rgb, &impl_->buf_depth, &impl_->buf_alpha});

  float M[16];
  invertRigidC2w(c2w, M);

  ProjectPush p1{};
  p1.m0[0] = M[0]; p1.m0[1] = M[1]; p1.m0[2] = M[2]; p1.m0[3] = M[3];
  p1.m1[0] = M[4]; p1.m1[1] = M[5]; p1.m1[2] = M[6]; p1.m1[3] = M[7];
  p1.m2[0] = M[8]; p1.m2[1] = M[9]; p1.m2[2] = M[10]; p1.m2[3] = M[11];
  p1.cam_w_eps[0] = c2w[3]; p1.cam_w_eps[1] = c2w[7]; p1.cam_w_eps[2] = c2w[11]; p1.cam_w_eps[3] = eps2d;
  p1.intr[0] = K[0]; p1.intr[1] = K[4]; p1.intr[2] = K[2]; p1.intr[3] = K[5];
  p1.dims[0] = G; p1.dims[1] = uint32_t(H); p1.dims[2] = uint32_t(W); p1.dims[3] = tiles_x;
  p1.cfg[0] = tiles_y; p1.cfg[1] = uint32_t(scene_sh_deg_); p1.cfg[2] = scene_sh_stride_u32_; p1.cfg[3] = G;

  const PrefixPush p2{num_tiles, kMaxTileGauss, max_total_indices, 0u};
  const BinPush p3{tiles_x, tiles_y, G, 0u};
  const SortPush p4{tiles_x, 0u, 0u, 0u};
  const RasterPush p5{uint32_t(H), uint32_t(W), tiles_x, tiles_y};
  const uint32_t groups_g = (G + 255u) / 256u;

  vkResetCommandBuffer(impl_->cmd_buf, 0);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(impl_->cmd_buf, &bi) != VK_SUCCESS) return false;

  // Clear counters & tile_counts on GPU
  vkCmdFillBuffer(impl_->cmd_buf, impl_->buf_counters.buf, 0, 16, 0u);
  vkCmdFillBuffer(impl_->cmd_buf, impl_->buf_tile_counts.buf, 0, size_t(num_tiles) * sizeof(uint32_t), 0u);
  impl_->computeBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

  // Pass 1: Project + SH + Tile counts
  vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pass_project.pipe);
  vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pass_project.pl,
                          0, 1, &impl_->pass_project.ds, 0, nullptr);
  vkCmdPushConstants(impl_->cmd_buf, impl_->pass_project.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p1), &p1);
  vkCmdDispatch(impl_->cmd_buf, groups_g, 1, 1);
  impl_->computeBarrier();

  // Pass 2: Prefix sum over tiles
  vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pass_prefix.pipe);
  vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pass_prefix.pl,
                          0, 1, &impl_->pass_prefix.ds, 0, nullptr);
  vkCmdPushConstants(impl_->cmd_buf, impl_->pass_prefix.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p2), &p2);
  vkCmdDispatch(impl_->cmd_buf, 1, 1, 1);
  impl_->computeBarrier();

  // Pass 3: Scatter Gaussians into tile lists
  vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pass_bin.pipe);
  vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pass_bin.pl,
                          0, 1, &impl_->pass_bin.ds, 0, nullptr);
  vkCmdPushConstants(impl_->cmd_buf, impl_->pass_bin.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p3), &p3);
  vkCmdDispatch(impl_->cmd_buf, groups_g, 1, 1);
  impl_->computeBarrier();

  // Pass 4: Per-tile shared-memory Bitonic depth sort
  vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pass_sort.pipe);
  vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pass_sort.pl,
                          0, 1, &impl_->pass_sort.ds, 0, nullptr);
  vkCmdPushConstants(impl_->cmd_buf, impl_->pass_sort.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p4), &p4);
  vkCmdDispatch(impl_->cmd_buf, tiles_x, tiles_y, 1);
  impl_->computeBarrier();

  // Pass 5: Forward 3DGS RGB + Depth + Alpha rasterization
  vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pass_raster.pipe);
  vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pass_raster.pl,
                          0, 1, &impl_->pass_raster.ds, 0, nullptr);
  vkCmdPushConstants(impl_->cmd_buf, impl_->pass_raster.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p5), &p5);
  vkCmdDispatch(impl_->cmd_buf, tiles_x, tiles_y, 1);
  impl_->hostReadBarrier();

  if (!impl_->submitAndWait()) {
    SLVK_LOGW("SplatLock 5-pass Vulkan render failed/device lost -> CPU fallback");
    ready_ = false;
    return false;
  }

  impl_->invalidateIfNeeded(impl_->buf_rgb);
  impl_->invalidateIfNeeded(impl_->buf_depth);
  impl_->invalidateIfNeeded(impl_->buf_alpha);
  std::memcpy(out_rgb, impl_->buf_rgb.mapped, rgb_bytes);
  std::memcpy(out_depth, impl_->buf_depth.mapped, map_bytes);
  std::memcpy(out_alpha, impl_->buf_alpha.mapped, map_bytes);
  return true;
}

bool SplatLockVulkan::runRasterRgbDepthAlpha(
    const VkLockProjG* proj, int num_proj,
    const int32_t* tile_indices, int num_indices,
    const uint32_t* tile_ranges, int tiles_x, int tiles_y,
    int H, int W,
    float* out_rgb,
    float* out_depth,
    float* out_alpha) {
  if (!ready_ || !impl_) return false;
  const size_t proj_bytes = std::max<size_t>(1, size_t(num_proj)) * sizeof(VkLockProjG);
  const size_t tidx_bytes = std::max<size_t>(1, size_t(num_indices)) * sizeof(int32_t);
  const size_t trng_bytes = size_t(tiles_x) * tiles_y * 2 * sizeof(uint32_t);
  const size_t pix_count = size_t(H) * W;
  const size_t rgb_bytes = pix_count * 3 * sizeof(float);
  const size_t map_bytes = pix_count * sizeof(float);

  if (!impl_->ensureBuf(impl_->buf_proj, proj_bytes) ||
      !impl_->ensureBuf(impl_->buf_tidx, tidx_bytes) ||
      !impl_->ensureBuf(impl_->buf_trng, trng_bytes) ||
      !impl_->ensureBuf(impl_->buf_rgb, rgb_bytes, 0, /*prefer_cached_readback=*/true) ||
      !impl_->ensureBuf(impl_->buf_depth, map_bytes, 0, /*prefer_cached_readback=*/true) ||
      !impl_->ensureBuf(impl_->buf_alpha, map_bytes, 0, /*prefer_cached_readback=*/true)) {
    return false;
  }
  if (num_proj > 0) std::memcpy(impl_->buf_proj.mapped, proj, size_t(num_proj) * sizeof(VkLockProjG));
  if (num_indices > 0) std::memcpy(impl_->buf_tidx.mapped, tile_indices, size_t(num_indices) * sizeof(int32_t));
  std::memcpy(impl_->buf_trng.mapped, tile_ranges, trng_bytes);

  impl_->bindPassBuffers(impl_->pass_raster, {
      &impl_->buf_proj, &impl_->buf_tidx, &impl_->buf_trng,
      &impl_->buf_rgb, &impl_->buf_depth, &impl_->buf_alpha});

  vkResetCommandBuffer(impl_->cmd_buf, 0);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(impl_->cmd_buf, &bi) != VK_SUCCESS) return false;
  vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pass_raster.pipe);
  vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pass_raster.pl,
                          0, 1, &impl_->pass_raster.ds, 0, nullptr);
  RasterPush pc{uint32_t(H), uint32_t(W), uint32_t(tiles_x), uint32_t(tiles_y)};
  vkCmdPushConstants(impl_->cmd_buf, impl_->pass_raster.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
  vkCmdDispatch(impl_->cmd_buf, uint32_t(tiles_x), uint32_t(tiles_y), 1);
  impl_->hostReadBarrier();
  if (!impl_->submitAndWait()) {
    SLVK_LOGW("SplatLock Vulkan Raster submit failed/device lost -> CPU fallback");
    ready_ = false;
    return false;
  }

  impl_->invalidateIfNeeded(impl_->buf_rgb);
  impl_->invalidateIfNeeded(impl_->buf_depth);
  impl_->invalidateIfNeeded(impl_->buf_alpha);
  std::memcpy(out_rgb, impl_->buf_rgb.mapped, rgb_bytes);
  std::memcpy(out_depth, impl_->buf_depth.mapped, map_bytes);
  std::memcpy(out_alpha, impl_->buf_alpha.mapped, map_bytes);
  return true;
}

}  // namespace splatlock
