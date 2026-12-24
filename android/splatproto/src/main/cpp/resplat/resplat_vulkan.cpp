#include "resplat_vulkan.h"

#include "resplat_flash_sdpa_spv.h"
#include "resplat_gsplat_raster_spv.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#define VK_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "ReSplatVk", __VA_ARGS__)
#define VK_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "ReSplatVk", __VA_ARGS__)
#else
#define VK_LOGI(...) do { std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#define VK_LOGW(...) do { std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif

namespace resplat {

namespace {

struct GpuBuf {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void* mapped = nullptr;
  size_t capacity = 0;
};

struct SdpaPush {
  uint32_t L;
  uint32_t H;
  uint32_t D;
  uint32_t head_offset;
  uint32_t q_offset;
  uint32_t q_count;
  float inv_sqrt_d;
};

struct RasterPush {
  uint32_t H;
  uint32_t W;
  uint32_t tiles_x;
  uint32_t tiles_y;
};

}  // namespace

struct ResplatVulkan::Impl {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t q_family = 0;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool = VK_NULL_HANDLE;
  VkPipelineCache pipe_cache = VK_NULL_HANDLE;

  // Vulkan 1.3 capabilities & function pointers
  uint32_t active_api_version = VK_API_VERSION_1_1;
  uint32_t subgroup_size = 0;
  bool sync2_ok = false;
  bool full_subgroups_ok = false;
  bool maint4_ok = false;
  bool fp16_ok = false;
  bool timeline_sem_ok = false;
  PFN_vkCmdPipelineBarrier2 pfn_cmd_pipeline_barrier2 = nullptr;
  PFN_vkQueueSubmit2 pfn_queue_submit2 = nullptr;

  // SDPA pipeline (2 storage buffers, requires Vulkan 1.3 FP16 + subgroup shuffle >= 16)
  bool sdpa_ready = false;
  VkDescriptorSetLayout sdpa_dsl = VK_NULL_HANDLE;
  VkPipelineLayout sdpa_pl = VK_NULL_HANDLE;
  VkPipeline sdpa_pipe = VK_NULL_HANDLE;
  VkDescriptorSet sdpa_ds = VK_NULL_HANDLE;

  // Raster pipeline (4 storage buffers)
  VkDescriptorSetLayout rast_dsl = VK_NULL_HANDLE;
  VkPipelineLayout rast_pl = VK_NULL_HANDLE;
  VkPipeline rast_pipe = VK_NULL_HANDLE;
  VkDescriptorSet rast_ds = VK_NULL_HANDLE;

  // Persistent unified-memory buffers
  GpuBuf buf_qkv, buf_sdpa_out;
  GpuBuf buf_proj, buf_tidx, buf_trng, buf_rgb;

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
  }

  bool ensureBuf(GpuBuf& b, size_t need_bytes) {
    const size_t min_bytes = std::max<size_t>(256, need_bytes);
    if (b.buf && b.capacity >= min_bytes) return true;
    freeBuf(b);
    const size_t alloc_sz = (min_bytes + 4095u) & ~size_t(4095u);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = alloc_sz;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bci, nullptr, &b.buf) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, b.buf, &req);
    // Prefer 0xf (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED) on Adreno 740:
    // coherent with GPU L2 + fast L1/L2 cached CPU reads on readback, zero flush/invalidate ioctls.
    uint32_t mt = findMemType(req.memoryTypeBits,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                              VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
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

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vkAllocateMemory(device, &mai, nullptr, &b.mem) != VK_SUCCESS) { freeBuf(b); return false; }
    if (vkBindBufferMemory(device, b.buf, b.mem, 0) != VK_SUCCESS) { freeBuf(b); return false; }
    if (vkMapMemory(device, b.mem, 0, alloc_sz, 0, &b.mapped) != VK_SUCCESS) { freeBuf(b); return false; }
    b.capacity = alloc_sz;
    return true;
  }

  bool createComputePipeline(
      const unsigned char* spv_data, size_t spv_bytes,
      uint32_t num_buffers, uint32_t push_bytes,
      VkDescriptorSetLayout& out_dsl, VkPipelineLayout& out_pl,
      VkPipeline& out_pipe, VkDescriptorSet& out_ds) {
    if (!spv_data || spv_bytes == 0 || (spv_bytes % 4) != 0) return false;
    std::vector<uint32_t> spv_words(spv_bytes / 4);
    std::memcpy(spv_words.data(), spv_data, spv_bytes);

    std::vector<VkDescriptorSetLayoutBinding> binds(num_buffers);
    for (uint32_t i = 0; i < num_buffers; ++i) {
      binds[i] = {};
      binds[i].binding = i;
      binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      binds[i].descriptorCount = 1;
      binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl_ci.bindingCount = num_buffers;
    dsl_ci.pBindings = binds.data();
    if (vkCreateDescriptorSetLayout(device, &dsl_ci, nullptr, &out_dsl) != VK_SUCCESS) return false;

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_bytes;

    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &out_dsl;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(device, &pl_ci, nullptr, &out_pl) != VK_SUCCESS) return false;

    VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm_ci.codeSize = spv_bytes;
    sm_ci.pCode = spv_words.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &sm_ci, nullptr, &sm) != VK_SUCCESS) return false;

    VkComputePipelineCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.flags = full_subgroups_ok
        ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
        : 0u;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = sm;
    cp_ci.stage.pName = "main";
    cp_ci.layout = out_pl;
    VkResult res = vkCreateComputePipelines(device, pipe_cache, 1, &cp_ci, nullptr, &out_pipe);
    vkDestroyShaderModule(device, sm, nullptr);
    if (res != VK_SUCCESS) {
      VK_LOGW("vkCreateComputePipelines failed (res=%d, fullSg=%d)", int(res), int(full_subgroups_ok));
      return false;
    }

    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ds_ai.descriptorPool = desc_pool;
    ds_ai.descriptorSetCount = 1;
    ds_ai.pSetLayouts = &out_dsl;
    return vkAllocateDescriptorSets(device, &ds_ai, &out_ds) == VK_SUCCESS;
  }

  void bindBuffers(VkDescriptorSet ds, const std::vector<const GpuBuf*>& bufs) {
    std::vector<VkDescriptorBufferInfo> infos(bufs.size());
    std::vector<VkWriteDescriptorSet> writes(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
      infos[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
      writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      writes[i].dstSet = ds;
      writes[i].dstBinding = uint32_t(i);
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device, uint32_t(writes.size()), writes.data(), 0, nullptr);
  }

  bool submitAndWait() {
    if (sync2_ok && pfn_cmd_pipeline_barrier2) {
      VkMemoryBarrier2 mb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      mb2.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb2.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      mb2.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
      mb2.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
      VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      dep.memoryBarrierCount = 1;
      dep.pMemoryBarriers = &mb2;
      pfn_cmd_pipeline_barrier2(cmd_buf, &dep);
    }
    if (vkEndCommandBuffer(cmd_buf) != VK_SUCCESS) return false;
    vkResetFences(device, 1, &fence);
    if (sync2_ok && pfn_queue_submit2) {
      VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
      cbi.commandBuffer = cmd_buf;
      VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
      si2.commandBufferInfoCount = 1;
      si2.pCommandBufferInfos = &cbi;
      if (pfn_queue_submit2(queue, 1, &si2, fence) != VK_SUCCESS) return false;
    } else {
      VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      si.commandBufferCount = 1;
      si.pCommandBuffers = &cmd_buf;
      if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
    }
    return vkWaitForFences(device, 1, &fence, VK_TRUE, 15000000000ULL) == VK_SUCCESS;
  }

  void destroy(bool wait_idle) {
    if (device) {
      if (wait_idle) vkDeviceWaitIdle(device);
      freeBuf(buf_qkv);
      freeBuf(buf_sdpa_out);
      freeBuf(buf_proj);
      freeBuf(buf_tidx);
      freeBuf(buf_trng);
      freeBuf(buf_rgb);
      if (sdpa_pipe) vkDestroyPipeline(device, sdpa_pipe, nullptr);
      if (sdpa_pl) vkDestroyPipelineLayout(device, sdpa_pl, nullptr);
      if (sdpa_dsl) vkDestroyDescriptorSetLayout(device, sdpa_dsl, nullptr);
      if (rast_pipe) vkDestroyPipeline(device, rast_pipe, nullptr);
      if (rast_pl) vkDestroyPipelineLayout(device, rast_pl, nullptr);
      if (rast_dsl) vkDestroyDescriptorSetLayout(device, rast_dsl, nullptr);
      if (pipe_cache) vkDestroyPipelineCache(device, pipe_cache, nullptr);
      if (desc_pool) vkDestroyDescriptorPool(device, desc_pool, nullptr);
      if (fence) vkDestroyFence(device, fence, nullptr);
      if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (instance) vkDestroyInstance(instance, nullptr);
    device = VK_NULL_HANDLE;
    instance = VK_NULL_HANDLE;
  }
};

ResplatVulkan::ResplatVulkan() = default;
ResplatVulkan::~ResplatVulkan() { release(); }

void ResplatVulkan::release() {
  if (impl_) {
    impl_->destroy(ready_);
    delete impl_;
    impl_ = nullptr;
  }
  ready_ = false;
}

bool ResplatVulkan::init() {
  release();
  impl_ = new Impl();

  uint32_t loader_ver = VK_API_VERSION_1_1;
  auto pfn_enum_inst_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
      vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
  if (pfn_enum_inst_ver) {
    pfn_enum_inst_ver(&loader_ver);
  }
  const uint32_t req_api_ver =
      (loader_ver >= VK_API_VERSION_1_3) ? VK_API_VERSION_1_3 : VK_API_VERSION_1_1;

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "ReSplat";
  app.apiVersion = req_api_ver;

  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  if (vkCreateInstance(&ici, nullptr, &impl_->instance) != VK_SUCCESS) {
    VK_LOGW("vkCreateInstance(%u.%u) failed",
            VK_VERSION_MAJOR(req_api_ver), VK_VERSION_MINOR(req_api_ver));
    release();
    return false;
  }

  uint32_t n_dev = 0;
  vkEnumeratePhysicalDevices(impl_->instance, &n_dev, nullptr);
  if (n_dev == 0) { release(); return false; }
  std::vector<VkPhysicalDevice> devs(n_dev);
  vkEnumeratePhysicalDevices(impl_->instance, &n_dev, devs.data());
  impl_->phys = devs[0];

  VkPhysicalDeviceSubgroupProperties sub_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  props2.pNext = &sub_props;
  vkGetPhysicalDeviceProperties2(impl_->phys, &props2);
  device_name_ = props2.properties.deviceName;
  impl_->subgroup_size = sub_props.subgroupSize;
  const bool dev_vk13 =
      (req_api_ver >= VK_API_VERSION_1_3) && (props2.properties.apiVersion >= VK_API_VERSION_1_3);
  impl_->active_api_version = dev_vk13 ? VK_API_VERSION_1_3 : VK_API_VERSION_1_1;

  const bool subgroup_shuffle_ok =
      (sub_props.subgroupSize >= 16u) &&
      ((sub_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
      ((sub_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u);
  const bool subgroup_vote_ok =
      ((sub_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
      ((sub_props.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) != 0u) &&
      ((sub_props.supportedOperations & VK_SUBGROUP_FEATURE_VOTE_BIT) != 0u);

  VkPhysicalDeviceVulkan11Features en_v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features en_v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan13Features en_v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  if (dev_vk13) {
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 feats2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feats2.pNext = &v11;
    v11.pNext = &v12;
    v12.pNext = &v13;
    vkGetPhysicalDeviceFeatures2(impl_->phys, &feats2);

    impl_->fp16_ok = (v12.shaderFloat16 == VK_TRUE);
    impl_->timeline_sem_ok = (v12.timelineSemaphore == VK_TRUE);
    impl_->sync2_ok = (v13.synchronization2 == VK_TRUE);
    impl_->full_subgroups_ok =
        (v13.subgroupSizeControl == VK_TRUE) &&
        (v13.computeFullSubgroups == VK_TRUE) &&
        (sub_props.subgroupSize >= 8u) &&
        (sub_props.subgroupSize <= 64u) &&
        ((sub_props.subgroupSize & (sub_props.subgroupSize - 1u)) == 0u);
    impl_->maint4_ok = (v13.maintenance4 == VK_TRUE);

    en_v11.storageBuffer16BitAccess = v11.storageBuffer16BitAccess;
    en_v12.shaderFloat16 = impl_->fp16_ok ? VK_TRUE : VK_FALSE;
    en_v12.storageBuffer8BitAccess = v12.storageBuffer8BitAccess;
    en_v12.timelineSemaphore = impl_->timeline_sem_ok ? VK_TRUE : VK_FALSE;
    en_v13.synchronization2 = impl_->sync2_ok ? VK_TRUE : VK_FALSE;
    en_v13.subgroupSizeControl = impl_->full_subgroups_ok ? VK_TRUE : VK_FALSE;
    en_v13.computeFullSubgroups = impl_->full_subgroups_ok ? VK_TRUE : VK_FALSE;
    en_v13.maintenance4 = impl_->maint4_ok ? VK_TRUE : VK_FALSE;
  }

  uint32_t n_qf = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(impl_->phys, &n_qf, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(n_qf);
  vkGetPhysicalDeviceQueueFamilyProperties(impl_->phys, &n_qf, qfs.data());
  bool found_q = false;
  for (uint32_t i = 0; i < n_qf; ++i) {
    if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      impl_->q_family = i;
      found_q = true;
      break;
    }
  }
  if (!found_q) { release(); return false; }

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = impl_->q_family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;

  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  if (dev_vk13) {
    en_v11.pNext = &en_v12;
    en_v12.pNext = &en_v13;
    dci.pNext = &en_v11;
  }
  if (vkCreateDevice(impl_->phys, &dci, nullptr, &impl_->device) != VK_SUCCESS) {
    release();
    return false;
  }
  if (impl_->sync2_ok) {
    impl_->pfn_cmd_pipeline_barrier2 = reinterpret_cast<PFN_vkCmdPipelineBarrier2>(
        vkGetDeviceProcAddr(impl_->device, "vkCmdPipelineBarrier2"));
    impl_->pfn_queue_submit2 = reinterpret_cast<PFN_vkQueueSubmit2>(
        vkGetDeviceProcAddr(impl_->device, "vkQueueSubmit2"));
    if (!impl_->pfn_cmd_pipeline_barrier2 || !impl_->pfn_queue_submit2) {
      impl_->sync2_ok = false;
    }
  }
  vkGetDeviceQueue(impl_->device, impl_->q_family, 0, &impl_->queue);

  VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  if (vkCreatePipelineCache(impl_->device, &pcci, nullptr, &impl_->pipe_cache) != VK_SUCCESS) {
    impl_->pipe_cache = VK_NULL_HANDLE;
  }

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

  VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = 4;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &dps;
  if (vkCreateDescriptorPool(impl_->device, &dpci, nullptr, &impl_->desc_pool) != VK_SUCCESS) {
    release();
    return false;
  }

  if (subgroup_shuffle_ok && impl_->fp16_ok) {
    if (impl_->createComputePipeline(
            resplat_flash_sdpa_spv, resplat_flash_sdpa_spv_len, 2, sizeof(SdpaPush),
            impl_->sdpa_dsl, impl_->sdpa_pl, impl_->sdpa_pipe, impl_->sdpa_ds)) {
      impl_->sdpa_ready = true;
    } else {
      VK_LOGW("Failed to create Vulkan 1.3 Wave64 FP16-KV SDPA compute pipeline");
    }
  } else {
    VK_LOGW("Device lacks Vulkan 1.3 subgroup shuffle/FP16 (sg=%u ops=0x%x fp16=%d); SDPA disabled",
            sub_props.subgroupSize, sub_props.supportedOperations, int(impl_->fp16_ok));
  }
  if (!subgroup_vote_ok || !impl_->createComputePipeline(
          resplat_gsplat_raster_spv, resplat_gsplat_raster_spv_len, 4, sizeof(RasterPush),
          impl_->rast_dsl, impl_->rast_pl, impl_->rast_pipe, impl_->rast_ds)) {
    VK_LOGW("Failed to create Vulkan 1.3 Raster compute pipeline (vote=%d)", int(subgroup_vote_ok));
    release();
    return false;
  }

  // Self-test 1D Wave64 FlashAttention against CPU reference on D=32 (L=13), D=64 (L=19),
  // AND forced multi-chunk q_offset + head_offset (L=35, D=64, q_chunk=12, heads_per_sub=1)!
  ready_ = true;
  {
    float max_err = 0.0f;
    if (impl_->sdpa_ready) {
      auto runSdpaTestChunked = [&](const float* qkv, int L, int H, int D, int heads_per_sub, int q_chunk, float* out) -> bool {
        const size_t qkv_bytes = size_t(L) * 3 * H * D * sizeof(float);
        const size_t out_bytes = size_t(L) * H * D * sizeof(float);
        if (!impl_->ensureBuf(impl_->buf_qkv, qkv_bytes) ||
            !impl_->ensureBuf(impl_->buf_sdpa_out, out_bytes)) return false;
        std::memcpy(impl_->buf_qkv.mapped, qkv, qkv_bytes);
        impl_->bindBuffers(impl_->sdpa_ds, {&impl_->buf_qkv, &impl_->buf_sdpa_out});
        const float inv_s = 1.0f / std::sqrt(float(D));
        for (int h0 = 0; h0 < H; h0 += heads_per_sub) {
          const int hc = std::min(heads_per_sub, H - h0);
          for (int q0 = 0; q0 < L; q0 += q_chunk) {
            const int qc = std::min(q_chunk, L - q0);
            const uint32_t gx = uint32_t((qc + 3) / 4);
            vkResetCommandBuffer(impl_->cmd_buf, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            if (vkBeginCommandBuffer(impl_->cmd_buf, &bi) != VK_SUCCESS) return false;
            vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->sdpa_pipe);
            vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->sdpa_pl, 0, 1, &impl_->sdpa_ds, 0, nullptr);
            SdpaPush pc{uint32_t(L), uint32_t(H), uint32_t(D), uint32_t(h0), uint32_t(q0), uint32_t(qc), inv_s};
            vkCmdPushConstants(impl_->cmd_buf, impl_->sdpa_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(impl_->cmd_buf, gx, uint32_t(hc), 1);
            if (!impl_->submitAndWait()) return false;
          }
        }
        std::memcpy(out, impl_->buf_sdpa_out.mapped, out_bytes);
        return true;
      };
      auto testSdpa = [&](int L, int H, int D, int hps, int qc) -> bool {
        std::vector<float> qkv(size_t(L) * 3 * H * D);
        for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = 0.25f * std::sin(float(i * 17 + 3) * 0.1f);
        std::vector<float> gpu_out(size_t(L) * H * D, 0.0f);
        const bool ran = (hps == 0)
            ? runFlashSdpa(qkv.data(), L, H, D, gpu_out.data())
            : runSdpaTestChunked(qkv.data(), L, H, D, hps, qc, gpu_out.data());
        if (!ran) return false;
        const float scale = 1.0f / std::sqrt(float(D));
        std::vector<float> sc(L);
        for (int h = 0; h < H; ++h) {
          for (int qi = 0; qi < L; ++qi) {
            float mx = -1e30f;
            const float* q = qkv.data() + (qi * 3 * H + h) * D;
            for (int ki = 0; ki < L; ++ki) {
              const float* k = qkv.data() + ((ki * 3 + 1) * H + h) * D;
              float s = 0.0f;
              for (int d = 0; d < D; ++d) s += q[d] * k[d];
              sc[ki] = s * scale;
              mx = std::max(mx, sc[ki]);
            }
            float sum = 0.0f;
            for (int ki = 0; ki < L; ++ki) { sc[ki] = std::exp(sc[ki] - mx); sum += sc[ki]; }
            for (int d = 0; d < D; ++d) {
              float ref = 0.0f;
              for (int ki = 0; ki < L; ++ki) {
                const float* v = qkv.data() + ((ki * 3 + 2) * H + h) * D;
                ref += (sc[ki] / sum) * v[d];
              }
              max_err = std::max(max_err, std::abs(ref - gpu_out[(qi * H + h) * D + d]));
            }
          }
        }
        return std::isfinite(max_err) && max_err <= 1e-3f;
      };
      if (!testSdpa(13, 4, 32, 0, 0) || !testSdpa(19, 4, 64, 0, 0) || !testSdpa(35, 4, 64, 1, 12)) {
        VK_LOGW("Vulkan 1D-Wave64 SDPA self-test parity failed (max_err=%g) -> disabling GPU SDPA", max_err);
        impl_->sdpa_ready = false;
      }
    }
    // Self-test 3DGS rasterizer on 1 Gaussian in a 16x16 tile
    VkProjG g0{8.5f, 8.5f, 0.25f, 0.0f, 0.25f, 0.8f, 0.7f, 0.4f, 0.2f, 0.0f, 0.0f, 0.0f};
    int32_t idx0 = 0;
    uint32_t rng0[2] = {0u, 1u};
    std::vector<float> rgb(16 * 16 * 3, -1.0f);
    if (!runGsplatRaster(&g0, 1, &idx0, 1, rng0, 1, 1, 16, 16, rgb.data())) {
      VK_LOGW("Vulkan Raster self-test failed to execute");
      release();
      return false;
    }
    const float ref_r = 0.8f * 0.7f; // at (8,8), px=8.5, py=8.5 -> dx=dy=0 -> power=0 -> alpha=0.8
    const float r_err = std::abs(rgb[(8 * 16 + 8) * 3 + 0] - ref_r);
    if (!std::isfinite(r_err) || r_err > 1e-3f) {
      VK_LOGW("Vulkan Raster self-test parity failed: r_err=%g", r_err);
      release();
      return false;
    }
    VK_LOGI("Vulkan %u.%u compute ready on %s (sync2=%d fullSg=%d maint4=%d fp16=%d tsem=%d Wave64-SDPA=%s sg=%u err=%.2e, Raster err=%.2e)",
            VK_VERSION_MAJOR(impl_->active_api_version),
            VK_VERSION_MINOR(impl_->active_api_version),
            device_name_.c_str(),
            int(impl_->sync2_ok),
            int(impl_->full_subgroups_ok),
            int(impl_->maint4_ok),
            int(impl_->fp16_ok),
            int(impl_->timeline_sem_ok),
            impl_->sdpa_ready ? "ON" : "OFF",
            sub_props.subgroupSize, max_err, r_err);
  }
  return true;
}

bool ResplatVulkan::runFlashSdpa(const float* qkv, int L, int H, int D, float* out) {
  if (!ready_ || !impl_ || !impl_->sdpa_ready || D <= 0 || D > 64 || (D & 3) != 0) return false;
  const size_t qkv_bytes = size_t(L) * 3 * H * D * sizeof(float);
  const size_t out_bytes = size_t(L) * H * D * sizeof(float);
  if (!impl_->ensureBuf(impl_->buf_qkv, qkv_bytes) ||
      !impl_->ensureBuf(impl_->buf_sdpa_out, out_bytes)) {
    return false;
  }
  std::memcpy(impl_->buf_qkv.mapped, qkv, qkv_bytes);
  impl_->bindBuffers(impl_->sdpa_ds, {&impl_->buf_qkv, &impl_->buf_sdpa_out});

  // Chunk queries & heads so EVERY GPU submit stays <= ~12 GFLOPs (~6-12 ms on Adreno 740):
  // zero GPU TDR risk, instant preemption for 60 fps CamX / HWUI / SplatLockVk!
  const int heads_per_sub = (L <= 2048) ? H : 1;
  int q_chunk = L;
  if (L > 2048) {
    const double flops_per_q = 4.0 * double(L) * double(D);
    const int raw_q = std::max(256, int(12.0e9 / std::max(1.0, flops_per_q)));
    q_chunk = std::min(L, ((raw_q + 63) / 64) * 64);
  }
  const float inv_s = 1.0f / std::sqrt(float(D));

  for (int h0 = 0; h0 < H; h0 += heads_per_sub) {
    const int hc = std::min(heads_per_sub, H - h0);
    for (int q0 = 0; q0 < L; q0 += q_chunk) {
      const int qc = std::min(q_chunk, L - q0);
      const uint32_t gx = uint32_t((qc + 3) / 4); // 4 queries per Wave64 workgroup
      vkResetCommandBuffer(impl_->cmd_buf, 0);
      VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      if (vkBeginCommandBuffer(impl_->cmd_buf, &bi) != VK_SUCCESS) return false;
      vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->sdpa_pipe);
      vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->sdpa_pl, 0, 1, &impl_->sdpa_ds, 0, nullptr);
      SdpaPush pc{uint32_t(L), uint32_t(H), uint32_t(D), uint32_t(h0), uint32_t(q0), uint32_t(qc), inv_s};
      vkCmdPushConstants(impl_->cmd_buf, impl_->sdpa_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      vkCmdDispatch(impl_->cmd_buf, gx, uint32_t(hc), 1);
      if (!impl_->submitAndWait()) {
        VK_LOGW("Vulkan Wave64 SDPA submit failed/device lost (L=%d D=%d q0=%d) -> disabling GPU", L, D, q0);
        ready_ = false;
        return false;
      }
    }
  }

  std::memcpy(out, impl_->buf_sdpa_out.mapped, out_bytes);
  return true;
}

bool ResplatVulkan::runGsplatRaster(
    const VkProjG* proj, int num_proj,
    const int32_t* tile_indices, int num_indices,
    const uint32_t* tile_ranges, int tiles_x, int tiles_y,
    int H, int W,
    float* out_rgb) {
  if (!ready_ || !impl_) return false;
  const size_t proj_bytes = std::max<size_t>(1, size_t(num_proj)) * sizeof(VkProjG);
  const size_t tidx_bytes = std::max<size_t>(1, size_t(num_indices)) * sizeof(int32_t);
  const size_t trng_bytes = size_t(tiles_x) * tiles_y * 2 * sizeof(uint32_t);
  const size_t rgb_bytes = size_t(H) * W * 3 * sizeof(float);

  if (!impl_->ensureBuf(impl_->buf_proj, proj_bytes) ||
      !impl_->ensureBuf(impl_->buf_tidx, tidx_bytes) ||
      !impl_->ensureBuf(impl_->buf_trng, trng_bytes) ||
      !impl_->ensureBuf(impl_->buf_rgb, rgb_bytes)) {
    return false;
  }
  if (num_proj > 0) std::memcpy(impl_->buf_proj.mapped, proj, size_t(num_proj) * sizeof(VkProjG));
  if (num_indices > 0) std::memcpy(impl_->buf_tidx.mapped, tile_indices, size_t(num_indices) * sizeof(int32_t));
  std::memcpy(impl_->buf_trng.mapped, tile_ranges, trng_bytes);

  impl_->bindBuffers(impl_->rast_ds, {&impl_->buf_proj, &impl_->buf_tidx, &impl_->buf_trng, &impl_->buf_rgb});

  vkResetCommandBuffer(impl_->cmd_buf, 0);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(impl_->cmd_buf, &bi) != VK_SUCCESS) return false;
  vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->rast_pipe);
  vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->rast_pl, 0, 1, &impl_->rast_ds, 0, nullptr);
  RasterPush pc{uint32_t(H), uint32_t(W), uint32_t(tiles_x), uint32_t(tiles_y)};
  vkCmdPushConstants(impl_->cmd_buf, impl_->rast_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
  vkCmdDispatch(impl_->cmd_buf, uint32_t(tiles_x), uint32_t(tiles_y), 1);
  if (!impl_->submitAndWait()) {
    VK_LOGW("Vulkan Raster submit failed/device lost -> disabling GPU for remainder of pass");
    ready_ = false;
    return false;
  }

  std::memcpy(out_rgb, impl_->buf_rgb.mapped, rgb_bytes);
  return true;
}

}  // namespace resplat
