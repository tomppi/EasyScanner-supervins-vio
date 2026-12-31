#include "vk_compute_hub.h"

#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)

#include "flight_log.h"
#include "cpu_topology.h"
#include "optical_flow_pyr_pool.h"
#include "vk_mnn_batch_planner.h"
#include "mnn64_batch_spv.h"
#include "mnn128_batch_spv.h"
#include "zncc_batch_spv.h"
#include "bilat_q8_spv.h"
#include "stereo_rect_pyr_spv.h"
#include "pyr_down_spv.h"
#include "pyr_lk_spv.h"
#include "uw_plane_gate_spv.h"
#include "laser_ridge_filter_spv.h"
#include "voxel_normals_spv.h"
#include "voxel_normals_smooth_spv.h"

#include <android/log.h>
#include <vulkan/vulkan.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#define VKHUB_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "VkComputeHub", __VA_ARGS__)
#define VKHUB_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "VkComputeHub", __VA_ARGS__)
#define VKHUB_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "VkComputeHub", __VA_ARGS__)

namespace supervins {

namespace {

static constexpr int kDescDim = 64;
static constexpr uint32_t kMaxMnnKpPerKf = 2048u;
static constexpr uint32_t kMaxZnccBuckets = 4u;
static constexpr size_t kMaxSafeSsboBytes = 512u * 1024u * 1024u;
static constexpr size_t kMaxBatchOutBytes = 32u * 1024u * 1024u;
static constexpr size_t kMaxPersistBufBytes = 8u * 1024u * 1024u;
static constexpr size_t kMaxBucketImgBytes = 192u * 1024u * 1024u;
static constexpr size_t kMaxPassVramBytes = 512u * 1024u * 1024u;
static constexpr size_t kTargetStagingBytes = 16u * 1024u * 1024u;
static constexpr uint64_t kFenceTimeoutNs = 15000000000ULL;  // 15 s
static constexpr size_t kMaxPipeCacheBlobBytes = 16u * 1024u * 1024u;

std::mutex g_pipe_cache_path_mtx;
std::string g_pipe_cache_path_override;

struct PipeCacheFileHeader {
  uint32_t magic = 0x43504B56u;  // "VKPC"
  uint32_t version = 1u;
  uint32_t vendor_id = 0u;
  uint32_t device_id = 0u;
  uint32_t driver_ver = 0u;
  uint32_t api_ver = 0u;
  uint64_t shader_sig = 0ull;
  uint8_t uuid[VK_UUID_SIZE] = {};
};

inline uint64_t fnv1aUpdate(uint64_t h, const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < bytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

uint64_t computeEmbeddedShadersSignature() {
  uint64_t h = 14695981039346656037ull;
  h = fnv1aUpdate(h, mnn64_batch_spv, mnn64_batch_spv_len);
  h = fnv1aUpdate(h, mnn128_batch_spv, mnn128_batch_spv_len);
  h = fnv1aUpdate(h, zncc_batch_spv, zncc_batch_spv_len);
  h = fnv1aUpdate(h, bilat_q8_spv, bilat_q8_spv_len);
  h = fnv1aUpdate(h, stereo_rect_pyr_spv, stereo_rect_pyr_spv_len);
  h = fnv1aUpdate(h, pyr_down_spv, pyr_down_spv_len);
  h = fnv1aUpdate(h, pyr_lk_spv, pyr_lk_spv_len);
  h = fnv1aUpdate(h, uw_plane_gate_spv, uw_plane_gate_spv_len);
  h = fnv1aUpdate(h, laser_ridge_filter_spv, laser_ridge_filter_spv_len);
  h = fnv1aUpdate(h, voxel_normals_spv, voxel_normals_spv_len);
  h = fnv1aUpdate(h, voxel_normals_smooth_spv, voxel_normals_smooth_spv_len);
  return h;
}

std::string resolvePipelineCacheFilePath(uint32_t vendor_id, uint32_t device_id, uint32_t driver_ver) {
  std::string override_path;
  {
    std::lock_guard<std::mutex> lk(g_pipe_cache_path_mtx);
    override_path = g_pipe_cache_path_override;
  }
  if (!override_path.empty()) return override_path;

  std::ifstream cmd("/proc/self/cmdline", std::ios::binary);
  if (!cmd) return {};
  std::string pkg;
  std::getline(cmd, pkg, '\0');
  if (pkg.empty() || pkg.size() > 128u) return {};
  for (unsigned char c : pkg) {
    if (!std::isalnum(c) && c != '.' && c != '_') return {};
  }
  char fname[128];
  std::snprintf(fname, sizeof(fname), "vk_compute_hub_pipe_v1_%04x_%04x_%08x.bin",
                vendor_id, device_id, driver_ver);
  return std::string("/data/user/0/") + pkg + "/cache/" + fname;
}

enum class MemKind {
  Upload,
  Readback,
  DeviceLocal,
};

struct GpuBuf {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void* mapped = nullptr;
  size_t capacity = 0;
  bool coherent = true;
  uint64_t gen = 0;
};

struct GpuImageArray {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t layers = 0;
};

struct alignas(16) GpuPairInfo {
  uint32_t offA;
  uint32_t cntA;
  uint32_t offB;
  uint32_t cntB;
};
static_assert(sizeof(GpuPairInfo) == 16, "GpuPairInfo must match GLSL uvec4");

struct MnnPush {
  uint32_t num_pairs;
  uint32_t max_matches_per_pair;
  float min_dot;
  float ratio2;
};
static_assert(sizeof(MnnPush) == 16, "MnnPush layout mismatch");

struct UwPlaneGatePush {
  uint32_t rawCount;
  int32_t uwW;
  int32_t uwH;
  int32_t yRowBase;
  int32_t uwYStride;
  int32_t uwYLen;
  int32_t uvRowBase;
  int32_t uwUvStride;
  int32_t uwUvPixStride;
  int32_t uwULen;
  int32_t uwVLen;
  int32_t mode;
  int32_t searchHalf;
  int32_t sh1;
  int32_t sh2;
  int32_t smR;
  int32_t stepChk;
  int32_t perpStep1;
  float mergeSep;
  float earlyExitCap;
  float uwScale;
  uint32_t pad0;
};
static_assert(sizeof(UwPlaneGatePush) == 88, "UwPlaneGatePush layout mismatch");

struct LaserRidgePush {
  uint32_t count;
  int32_t width;
  int32_t height;
  int32_t yRowBase;
  int32_t yStride;
  int32_t yBandLen;
  int32_t uvRowBase;
  int32_t uvStride;
  int32_t uvPixStride;
  int32_t uvBandLen;
  int32_t coreOff;
  int32_t midDist;
  int32_t shDist;
  int32_t shOuter;
  int32_t mode;
  int32_t uvInterleaved;
};
static_assert(sizeof(LaserRidgePush) == 64, "LaserRidgePush layout mismatch");

struct alignas(16) GpuImageMeta {
  uint32_t bucket_idx;
  uint32_t layer_idx;
  float width;
  float height;
  float inv_width;
  float inv_height;
  float max_x;
  float max_y;
};
static_assert(sizeof(GpuImageMeta) == 32, "GpuImageMeta must match GLSL std430");

struct alignas(16) GpuZnccJob {
  int32_t ref_img_idx;
  int32_t tgt_img_idx;
  float ref_u;
  float ref_v;
  float tgt_u;
  float tgt_v;
  float a00;
  float a01;
  float a10;
  float a11;
  float max_shift_px;
  float min_zncc;
  float tpl_scale;
  int32_t pad0;
  int32_t pad1;
  int32_t pad2;
};
static_assert(sizeof(GpuZnccJob) == 64, "GpuZnccJob must match GLSL std430");

static_assert(sizeof(VkComputeHub::ZnccResult) == 20, "ZnccResult must match GLSL std430");

struct ZnccPush {
  uint32_t job_offset;
  uint32_t job_count;
  uint32_t num_images;
};
static_assert(sizeof(ZnccPush) == 12, "ZnccPush layout mismatch");

struct BilatQ8Push {
  uint32_t src_w;
  uint32_t src_h;
  uint32_t mono_stride_u32;
  uint32_t mono_offset_u32;
  uint32_t q8_stride_u32;
  uint32_t q8_offset_u32;
  // Bit 0: write_mono, Bit 1: write_q8, Bits 8..23: bilat sigma_r in Q8 fixed point.
  uint32_t flags;
  uint32_t src_offset_bytes;
};
static_assert(sizeof(BilatQ8Push) == 32, "BilatQ8Push layout must be 32 B");

inline uint32_t packBilatFlags(bool write_mono, bool write_q8, float bilat_sigma_r) {
  uint32_t flags = (write_mono ? 1u : 0u) | (write_q8 ? 2u : 0u);
  if (std::isfinite(bilat_sigma_r) && bilat_sigma_r >= 0.5f) {
    const float clamped = std::min(bilat_sigma_r, 64.0f);
    const uint32_t q8 = static_cast<uint32_t>(std::lround(clamped * 256.0f)) & 0xFFFFu;
    flags |= (q8 << 8u);
  }
  return flags;
}

struct StereoRectPush {
  uint32_t dst_w;
  uint32_t dst_h;
  uint32_t dst_stride_u32;
  uint32_t dst_offset_u32;
  uint32_t src_w;
  uint32_t src_h;
  uint32_t q8_stride_u32;
  uint32_t q8_offset_u32;
  float inv_rect_fx;
  float inv_rect_fy;
  float rect_cx;
  float rect_cy;
  float fx_src;
  float fy_src;
  float cx_src;
  float cy_src;
  float k1;
  float k2;
  float p1;
  float p2;
  float r00, r01, r02;
  float r10, r11, r12;
  float r20, r21, r22;
  float photo_gain;
  float photo_offset;
  // Bit 0: apply_photo, Bit 1: identity_pass.
  uint32_t flags_bilat;
};
static_assert(sizeof(StereoRectPush) == 128, "StereoRectPush layout must be 128 B");

inline uint32_t packStereoFlags(bool apply_photo, bool identity_pass, float bilat_sigma_r) {
  uint32_t flags = (apply_photo ? 1u : 0u) | (identity_pass ? 2u : 0u);
  if (std::isfinite(bilat_sigma_r) && bilat_sigma_r >= 0.5f) {
    const float clamped = std::min(bilat_sigma_r, 64.0f);
    const uint32_t q8 = static_cast<uint32_t>(std::lround(clamped * 256.0f)) & 0xFFFFu;
    flags |= (q8 << 8u);
  }
  return flags;
}

struct PyrDownPush {
  uint32_t src_w;
  uint32_t src_h;
  uint32_t src_stride_u32;
  uint32_t src_offset_u32;
  uint32_t dst_w;
  uint32_t dst_h;
  uint32_t dst_stride_u32;
  uint32_t dst_offset_u32;
};
static_assert(sizeof(PyrDownPush) == 32, "PyrDownPush layout mismatch");

struct PyrLkPush {
  uint32_t num_pts_pc;
  uint32_t win_size_pc;
  uint32_t reserved0;
  uint32_t reserved1;
};
static_assert(sizeof(PyrLkPush) == 16, "PyrLkPush layout mismatch");

struct alignas(16) LkHeaderGpu {
  uint32_t num_pts;
  uint32_t win_size;
  float eps_sq;
  float min_eig_thr;
  uint32_t pyr0_w_03[4];
  uint32_t pyr0_h_03[4];
  uint32_t pyr0_st_03[4];
  uint32_t pyr0_off_03[4];
  uint32_t pyr0_l4[4];
  uint32_t pyr1_w_03[4];
  uint32_t pyr1_h_03[4];
  uint32_t pyr1_st_03[4];
  uint32_t pyr1_off_03[4];
  uint32_t pyr1_l4[4];
};
static_assert(sizeof(LkHeaderGpu) == 176, "LkHeaderGpu std430 layout mismatch");

struct alignas(16) LkPointInGpu {
  float prev_x;
  float prev_y;
  float init_x;
  float init_y;
  uint32_t max_level;
  uint32_t packed_cfg;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(LkPointInGpu) == 32, "LkPointInGpu must match 2x uvec4 in GLSL");

struct alignas(16) LkPointOutGpu {
  float next_x;
  float next_y;
  float err;
  uint32_t status;
};
static_assert(sizeof(LkPointOutGpu) == 16, "LkPointOutGpu std430 layout mismatch");

static constexpr uint32_t kMaxGpuPyrSlots = 16u;

struct PyrSlotTable {
  std::atomic<int32_t> pins[kMaxGpuPyrSlots];
  PyrSlotTable() {
    for (uint32_t i = 0; i < kMaxGpuPyrSlots; ++i) {
      pins[i].store(0, std::memory_order_relaxed);
    }
  }
};

struct VoxelNormalsPush {
  uint32_t start_idx;
  uint32_t count;
  uint32_t hash_mask;
  float inv_two_sigma2;
};
static_assert(sizeof(VoxelNormalsPush) == 16, "VoxelNormalsPush layout mismatch");

template <typename T>
inline T vkInit(VkStructureType stype) {
  T v{};
  v.sType = stype;
  return v;
}

inline uint16_t floatToHalfScalar(float f) {
  if (!std::isfinite(f)) return 0u;
  if (f > 65504.0f) f = 65504.0f;
  if (f < -65504.0f) f = -65504.0f;
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = int32_t((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t half_lsb = 1u << (shift - 1u);
    const uint32_t rounded = mant + half_lsb - 1u + ((mant >> shift) & 1u);
    return static_cast<uint16_t>(sign | (rounded >> shift));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
  if (rounded & 0x00800000u) {
    rounded = 0u;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

void convertFloatToHalfArray(const float* src, uint16_t* dst, size_t count) {
  size_t i = 0;
#if defined(__aarch64__)
  const float32x4_t vmin = vdupq_n_f32(-65504.0f);
  const float32x4_t vmax = vdupq_n_f32(65504.0f);
  const uint32x4_t vexp_mask = vdupq_n_u32(0x7F800000u);
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  for (; i + 4u <= count; i += 4u) {
    float32x4_t v = vld1q_f32(src + i);
    // Replace NaN/Inf with 0.0f before FP16 conversion.
    const uint32x4_t is_nonfinite = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), vexp_mask), vexp_mask);
    v = vbslq_f32(is_nonfinite, vzero, v);
    v = vminq_f32(vmaxq_f32(v, vmin), vmax);
    const float16x4_t h = vcvt_f16_f32(v);
    vst1_u16(dst + i, vreinterpret_u16_f16(h));
  }
#endif
  for (; i < count; ++i) {
    dst[i] = floatToHalfScalar(src[i]);
  }
}

struct ImageChunk {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<int> image_indices;
  size_t totalBytes() const {
    return static_cast<size_t>(width) * static_cast<size_t>(height) * image_indices.size();
  }
};

}  // namespace

struct VkComputeHub::Impl {
  // Primary lane mutex: guards one-time Vulkan init, VIO stereo/mono pyramids, MNN64/128, and ZNCC.
  std::timed_mutex mtx;
  // Dedicated PyrLK compute lane mutex: decouples GPU Stereo/Mono optical flow from
  // buildVioPyramidsGpu and laser lanes. Lock order when multiple are held: mtx -> lk_mtx -> laser_mtx.
  std::timed_mutex lk_mtx;
  // Dedicated laser compute lane mutex: completely decouples UW epipolar gate, Wide narrow-ridge
  // filter, and cached Wide YUV band borrowing from buildVioPyramids.
  std::timed_mutex laser_mtx;
  // Serializes ONLY vkQueueSubmit (~15 us) when multiple command buffers share `queue`.
  std::mutex queue_mtx;
  std::atomic<uint32_t> vio_pyr_waiters{0};
  std::atomic<int64_t> last_vio_pyr_ns{0};

  static int64_t steadyNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  bool isLiveVioActive() const {
    const int64_t last = last_vio_pyr_ns.load(std::memory_order_relaxed);
    return last > 0 && (steadyNowNs() - last) <= 250000000LL;  // 250 ms
  }
  std::atomic<bool> init_done{false};
  bool init_attempted = false;
  bool mnn64_ready = false;
  bool mnn128_ready = false;
  bool zncc_ready = false;
  bool stereo_ready = false;
  bool pyr_lk_ready = false;
  bool uw_gate_ready = false;
  bool laser_ridge_ready = false;
  bool voxel_normals_ready = false;

  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  VkQueue laser_queue = VK_NULL_HANDLE;
  bool share_queue = true;
  uint32_t q_family = 0;

  VkPhysicalDeviceMemoryProperties mem_props{};
  VkPhysicalDeviceLimits limits{};
  uint32_t subgroup_size = 0;
  uint32_t active_api_version = VK_API_VERSION_1_1;
  bool sync2_ok = false;
  bool full_subgroups_ok = false;
  bool maint4_ok = false;
  bool storage_8bit_ok = false;
  bool storage_16bit_ok = false;
  bool shader_int16_ok = false;
  bool timeline_sem_ok = false;
  PFN_vkCmdPipelineBarrier2 pfn_cmd_pipeline_barrier2 = nullptr;
  PFN_vkQueueSubmit2 pfn_queue_submit2 = nullptr;
  std::string device_name;

  VkPipelineCache pipe_cache = VK_NULL_HANDLE;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkCommandPool lk_cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer lk_cmd_buf = VK_NULL_HANDLE;
  VkFence lk_fence = VK_NULL_HANDLE;
  VkCommandPool laser_cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer laser_cmd_buf = VK_NULL_HANDLE;
  VkFence laser_fence = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool = VK_NULL_HANDLE;

  // MNN64 compute pipeline (4 storage buffers)
  VkDescriptorSetLayout mnn_dsl = VK_NULL_HANDLE;
  VkPipelineLayout mnn_pl = VK_NULL_HANDLE;
  VkPipeline mnn_pipe = VK_NULL_HANDLE;
  VkDescriptorSet mnn_ds = VK_NULL_HANDLE;

  // MNN128 compute pipeline (4 storage buffers, offline 128-D ALIKED)
  VkDescriptorSetLayout mnn128_dsl = VK_NULL_HANDLE;
  VkPipelineLayout mnn128_pl = VK_NULL_HANDLE;
  VkPipeline mnn128_pipe = VK_NULL_HANDLE;
  VkDescriptorSet mnn128_ds = VK_NULL_HANDLE;

  // ZNCC compute pipeline (3 storage buffers + 4 combined image samplers)
  VkDescriptorSetLayout zncc_dsl = VK_NULL_HANDLE;
  VkPipelineLayout zncc_pl = VK_NULL_HANDLE;
  VkPipeline zncc_pipe = VK_NULL_HANDLE;
  VkDescriptorSet zncc_ds = VK_NULL_HANDLE;
  VkSampler linear_sampler = VK_NULL_HANDLE;
  GpuImageArray dummy_img;

  // Shared-memory 3x3 bilateral + stereo rectify + 4-level Gaussian pyramid pipelines
  VkDescriptorSetLayout bilat_dsl = VK_NULL_HANDLE;
  VkPipelineLayout bilat_pl = VK_NULL_HANDLE;
  VkPipeline bilat_pipe = VK_NULL_HANDLE;
  VkDescriptorSet bilat_ds = VK_NULL_HANDLE;

  VkDescriptorSetLayout stereo_rect_dsl = VK_NULL_HANDLE;
  VkPipelineLayout stereo_rect_pl = VK_NULL_HANDLE;
  VkPipeline stereo_rect_pipe = VK_NULL_HANDLE;
  VkDescriptorSet stereo_rect_ds = VK_NULL_HANDLE;

  VkDescriptorSetLayout pyr_down_dsl = VK_NULL_HANDLE;
  VkPipelineLayout pyr_down_pl = VK_NULL_HANDLE;
  VkPipeline pyr_down_pipe = VK_NULL_HANDLE;
  VkDescriptorSet pyr_down_ds = VK_NULL_HANDLE;

  VkDescriptorSetLayout pyr_lk_dsl = VK_NULL_HANDLE;
  VkPipelineLayout pyr_lk_pl = VK_NULL_HANDLE;
  VkPipeline pyr_lk_pipe = VK_NULL_HANDLE;
  VkDescriptorSet pyr_lk_ds = VK_NULL_HANDLE;

  // GPU Laser reflection-gate pipelines (UW epipolar gate + Wide narrow-ridge filter)
  VkDescriptorSetLayout uw_gate_dsl = VK_NULL_HANDLE;
  VkPipelineLayout uw_gate_pl = VK_NULL_HANDLE;
  VkPipeline uw_gate_pipe = VK_NULL_HANDLE;
  VkDescriptorSet uw_gate_ds = VK_NULL_HANDLE;

  VkDescriptorSetLayout laser_ridge_dsl = VK_NULL_HANDLE;
  VkPipelineLayout laser_ridge_pl = VK_NULL_HANDLE;
  VkPipeline laser_ridge_pipe = VK_NULL_HANDLE;
  VkDescriptorSet laser_ridge_ds = VK_NULL_HANDLE;

  // Post-scan laser exporter Vulkan 1.3 voxel normal PCA + bilateral smoothing pipelines
  VkDescriptorSetLayout voxel_norm_dsl = VK_NULL_HANDLE;
  VkPipelineLayout voxel_norm_pl = VK_NULL_HANDLE;
  VkPipeline voxel_norm_pipe = VK_NULL_HANDLE;
  VkDescriptorSet voxel_norm_ds = VK_NULL_HANDLE;

  VkDescriptorSetLayout voxel_smooth_dsl = VK_NULL_HANDLE;
  VkPipelineLayout voxel_smooth_pl = VK_NULL_HANDLE;
  VkPipeline voxel_smooth_pipe = VK_NULL_HANDLE;
  VkDescriptorSet voxel_smooth_ds = VK_NULL_HANDLE;

  GpuBuf buf_uw_y;
  GpuBuf buf_uw_u;
  GpuBuf buf_uw_v;
  GpuBuf buf_uw_jobs;
  GpuBuf buf_uw_res;
  uint64_t bound_uw_gen[5] = {0u, 0u, 0u, 0u, 0u};

  GpuBuf buf_wide_y;
  GpuBuf buf_wide_u;
  GpuBuf buf_wide_v;
  GpuBuf buf_ridge_pts;
  GpuBuf buf_ridge_codes;
  uint64_t bound_ridge_gen[5] = {0u, 0u, 0u, 0u, 0u};

  // Cached metadata for buf_wide_y/u/v (HOST_CACHED) so DiodeRayV3 reuses the staged Wide band
  // without a second uncached Camera2 gralloc copy.
  const uint8_t* cached_wide_src_y = nullptr;
  VkComputeHub::CachedWideYuvBand cached_wide_band{};
  bool cached_wide_valid = false;
  uint64_t uw_gate_gpu_frames = 0u;
  double uw_gate_gpu_ms_sum = 0.0;
  uint64_t ridge_gpu_frames = 0u;
  double ridge_gpu_ms_sum = 0.0;

  GpuBuf buf_stereo_stage;
  GpuBuf buf_bilat_q8;
  GpuBuf buf_stereo_pyr;
  GpuBuf buf_gpu_pyr_ring;
  GpuBuf buf_lk_in;
  GpuBuf buf_lk_out;
  std::shared_ptr<PyrSlotTable> pyr_slot_table = std::make_shared<PyrSlotTable>();
  uint32_t pyr_ring_num_slots = 0u;
  uint32_t pyr_ring_slot_u32 = 0u;
  uint32_t pyr_ring_rr = 0u;
  uint64_t next_pyr_slot_gen = 1u;
  std::atomic<uint64_t> pyr_ring_gen_atomic{0u};
  uint64_t bound_lk_gen[3] = {0u, 0u, 0u};
  std::atomic<uint64_t> next_res_gen{1u};
  uint64_t bound_bilat_stage_gen = 0u;
  uint64_t bound_bilat_pyr_gen = 0u;
  uint64_t bound_bilat_q8_gen = 0u;
  uint64_t bound_rect_pyr_gen = 0u;
  uint64_t bound_rect_q8_gen = 0u;
  uint64_t bound_pyr_down_gen = 0u;

  // Reusable buffers (large buffers > kMaxPersistBufBytes are released after each batch)
  GpuBuf buf_descs;
  GpuBuf buf_pair_infos;
  GpuBuf buf_match_out;
  GpuBuf buf_count_out;

  GpuBuf buf_staging;
  GpuBuf buf_img_meta;
  GpuBuf buf_zncc_jobs;
  GpuBuf buf_zncc_results;

  uint32_t findMemType(uint32_t type_bits, MemKind kind, bool& out_coherent) const {
    auto search = [&](VkMemoryPropertyFlags req) -> uint32_t {
      for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            ((mem_props.memoryTypes[i].propertyFlags & req) == req)) {
          out_coherent = (mem_props.memoryTypes[i].propertyFlags &
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
          return i;
        }
      }
      return UINT32_MAX;
    };

    if (kind == MemKind::Readback) {
      static constexpr VkMemoryPropertyFlags kPrefs[] = {
          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
              VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
      };
      for (VkMemoryPropertyFlags req : kPrefs) {
        const uint32_t mt = search(req);
        if (mt != UINT32_MAX) return mt;
      }
      return UINT32_MAX;
    }

    if (kind == MemKind::Upload) {
      static constexpr VkMemoryPropertyFlags kPrefs[] = {
          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
      };
      for (VkMemoryPropertyFlags req : kPrefs) {
        const uint32_t mt = search(req);
        if (mt != UINT32_MAX) return mt;
      }
      return UINT32_MAX;
    }

    // DeviceLocal (e.g., VkImage optimal tiling backing memory)
    uint32_t mt = search(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt != UINT32_MAX) return mt;
    return search(0u);
  }

  void freeBuf(GpuBuf& b) {
    if (b.mapped && b.mem) {
      vkUnmapMemory(device, b.mem);
      b.mapped = nullptr;
    }
    if (b.buf) {
      vkDestroyBuffer(device, b.buf, nullptr);
      b.buf = VK_NULL_HANDLE;
    }
    if (b.mem) {
      vkFreeMemory(device, b.mem, nullptr);
      b.mem = VK_NULL_HANDLE;
    }
    b.capacity = 0;
    b.coherent = true;
    b.gen = 0u;
  }

  void trimLargeBuf(GpuBuf& b) {
    if (b.capacity > kMaxPersistBufBytes) {
      freeBuf(b);
    }
  }

  bool ensureBuf(GpuBuf& b, size_t need_bytes, VkBufferUsageFlags usage, MemKind kind) {
    const size_t min_bytes = std::max<size_t>(256u, need_bytes);
    if (b.buf && b.capacity >= min_bytes) return true;
    freeBuf(b);

    const size_t alloc_sz = (min_bytes + 4095u) & ~size_t(4095u);
    auto bci = vkInit<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    bci.size = alloc_sz;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bci, nullptr, &b.buf) != VK_SUCCESS) {
      freeBuf(b);
      return false;
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, b.buf, &req);
    bool coherent = true;
    const uint32_t mt = findMemType(req.memoryTypeBits, kind, coherent);
    if (mt == UINT32_MAX) {
      freeBuf(b);
      return false;
    }

    auto mai = vkInit<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vkAllocateMemory(device, &mai, nullptr, &b.mem) != VK_SUCCESS) {
      freeBuf(b);
      return false;
    }
    if (vkBindBufferMemory(device, b.buf, b.mem, 0) != VK_SUCCESS) {
      freeBuf(b);
      return false;
    }
    if (kind != MemKind::DeviceLocal) {
      if (vkMapMemory(device, b.mem, 0, alloc_sz, 0, &b.mapped) != VK_SUCCESS) {
        freeBuf(b);
        return false;
      }
    }
    b.capacity = alloc_sz;
    b.coherent = coherent;
    b.gen = next_res_gen.fetch_add(1u, std::memory_order_relaxed);
    return true;
  }

  void flushBufRange(const GpuBuf& b, size_t offset, size_t size) const {
    if (!b.coherent && b.mem != VK_NULL_HANDLE && size > 0u && offset < b.capacity) {
      const size_t atom = std::max<size_t>(1u, static_cast<size_t>(limits.nonCoherentAtomSize));
      const size_t aligned_off = (offset / atom) * atom;
      const size_t end = std::min(b.capacity, offset + size);
      size_t aligned_end = ((end + atom - 1u) / atom) * atom;
      if (aligned_end > b.capacity) aligned_end = b.capacity;
      auto rng = vkInit<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
      rng.memory = b.mem;
      rng.offset = static_cast<VkDeviceSize>(aligned_off);
      rng.size = (aligned_end >= b.capacity)
                     ? VK_WHOLE_SIZE
                     : static_cast<VkDeviceSize>(aligned_end - aligned_off);
      vkFlushMappedMemoryRanges(device, 1, &rng);
    }
  }

  void flushBuf(const GpuBuf& b) const {
    flushBufRange(b, 0u, b.capacity);
  }

  void invalidateBufRange(const GpuBuf& b, size_t offset, size_t size) const {
    if (!b.coherent && b.mem != VK_NULL_HANDLE && size > 0u && offset < b.capacity) {
      const size_t atom = std::max<size_t>(1u, static_cast<size_t>(limits.nonCoherentAtomSize));
      const size_t aligned_off = (offset / atom) * atom;
      const size_t end = std::min(b.capacity, offset + size);
      size_t aligned_end = ((end + atom - 1u) / atom) * atom;
      if (aligned_end > b.capacity) aligned_end = b.capacity;
      auto rng = vkInit<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
      rng.memory = b.mem;
      rng.offset = static_cast<VkDeviceSize>(aligned_off);
      rng.size = (aligned_end >= b.capacity)
                     ? VK_WHOLE_SIZE
                     : static_cast<VkDeviceSize>(aligned_end - aligned_off);
      vkInvalidateMappedMemoryRanges(device, 1, &rng);
    }
  }

  void invalidateBuf(const GpuBuf& b) const {
    invalidateBufRange(b, 0u, b.capacity);
  }

  void freeImageArray(GpuImageArray& img) {
    if (img.view) {
      vkDestroyImageView(device, img.view, nullptr);
      img.view = VK_NULL_HANDLE;
    }
    if (img.image) {
      vkDestroyImage(device, img.image, nullptr);
      img.image = VK_NULL_HANDLE;
    }
    if (img.mem) {
      vkFreeMemory(device, img.mem, nullptr);
      img.mem = VK_NULL_HANDLE;
    }
    img.width = 0;
    img.height = 0;
    img.layers = 0;
  }

  bool createImageArray(uint32_t w, uint32_t h, uint32_t layers, GpuImageArray& out) {
    freeImageArray(out);
    if (w == 0u || h == 0u || layers == 0u) return false;

    auto ici = vkInit<VkImageCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8_UNORM;
    ici.extent = {w, h, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device, &ici, nullptr, &out.image) != VK_SUCCESS) {
      freeImageArray(out);
      return false;
    }

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device, out.image, &req);
    bool unused_coherent = true;
    const uint32_t mt = findMemType(req.memoryTypeBits, MemKind::DeviceLocal, unused_coherent);
    if (mt == UINT32_MAX) {
      freeImageArray(out);
      return false;
    }

    auto mai = vkInit<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vkAllocateMemory(device, &mai, nullptr, &out.mem) != VK_SUCCESS) {
      freeImageArray(out);
      return false;
    }
    if (vkBindImageMemory(device, out.image, out.mem, 0) != VK_SUCCESS) {
      freeImageArray(out);
      return false;
    }

    auto ivci = vkInit<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
    ivci.image = out.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    ivci.format = VK_FORMAT_R8_UNORM;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.baseMipLevel = 0u;
    ivci.subresourceRange.levelCount = 1u;
    ivci.subresourceRange.baseArrayLayer = 0u;
    ivci.subresourceRange.layerCount = layers;
    if (vkCreateImageView(device, &ivci, nullptr, &out.view) != VK_SUCCESS) {
      freeImageArray(out);
      return false;
    }

    out.width = w;
    out.height = h;
    out.layers = layers;
    return true;
  }

  void ensureInitialized() {
    if (!init_done.load(std::memory_order_acquire)) {
      std::lock_guard<std::timed_mutex> init_lk(mtx);
      ensureInitializedLocked();
    }
  }

  bool beginCmd() {
    if (vkResetCommandBuffer(cmd_buf, 0) != VK_SUCCESS) return false;
    auto bi = vkInit<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return vkBeginCommandBuffer(cmd_buf, &bi) == VK_SUCCESS;
  }

  void cmdComputeToComputeBarrier(VkCommandBuffer cb) const {
    if (sync2_ok && pfn_cmd_pipeline_barrier2) {
      auto mb2 = vkInit<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
      mb2.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb2.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      mb2.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb2.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
      auto dep = vkInit<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
      dep.memoryBarrierCount = 1u;
      dep.pMemoryBarriers = &mb2;
      pfn_cmd_pipeline_barrier2(cb, &dep);
    } else {
      auto mb = vkInit<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1u, &mb, 0, nullptr, 0, nullptr);
    }
  }

  void cmdComputeToHostBarrier(VkCommandBuffer cb) const {
    if (sync2_ok && pfn_cmd_pipeline_barrier2) {
      auto mb2 = vkInit<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
      mb2.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb2.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      mb2.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
      mb2.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
      auto dep = vkInit<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
      dep.memoryBarrierCount = 1;
      dep.pMemoryBarriers = &mb2;
      pfn_cmd_pipeline_barrier2(cb, &dep);
    } else {
      auto mb = vkInit<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
  }

  void cmdImageArrayBarriers(
      VkCommandBuffer cb,
      const GpuImageArray* imgs,
      size_t count,
      VkImageLayout old_layout,
      VkImageLayout new_layout,
      bool to_transfer_dst) const {
    if (count == 0u) return;
    if (sync2_ok && pfn_cmd_pipeline_barrier2) {
      std::vector<VkImageMemoryBarrier2> b2(count);
      for (size_t i = 0; i < count; ++i) {
        b2[i] = vkInit<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
        b2[i].srcStageMask = to_transfer_dst ? VK_PIPELINE_STAGE_2_NONE
                                             : VK_PIPELINE_STAGE_2_COPY_BIT;
        b2[i].srcAccessMask = to_transfer_dst ? VK_ACCESS_2_NONE
                                              : VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b2[i].dstStageMask = to_transfer_dst ? VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
                                             : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b2[i].dstAccessMask = to_transfer_dst ? VK_ACCESS_2_TRANSFER_WRITE_BIT
                                              : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b2[i].oldLayout = old_layout;
        b2[i].newLayout = new_layout;
        b2[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2[i].image = imgs[i].image;
        b2[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, imgs[i].layers};
      }
      auto dep = vkInit<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
      dep.imageMemoryBarrierCount = static_cast<uint32_t>(b2.size());
      dep.pImageMemoryBarriers = b2.data();
      pfn_cmd_pipeline_barrier2(cb, &dep);
    } else {
      std::vector<VkImageMemoryBarrier> b1(count);
      for (size_t i = 0; i < count; ++i) {
        b1[i] = vkInit<VkImageMemoryBarrier>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER);
        b1[i].srcAccessMask = to_transfer_dst ? 0u : VK_ACCESS_TRANSFER_WRITE_BIT;
        b1[i].dstAccessMask = to_transfer_dst ? VK_ACCESS_TRANSFER_WRITE_BIT
                                              : VK_ACCESS_SHADER_READ_BIT;
        b1[i].oldLayout = old_layout;
        b1[i].newLayout = new_layout;
        b1[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1[i].image = imgs[i].image;
        b1[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, imgs[i].layers};
      }
      vkCmdPipelineBarrier(
          cb,
          to_transfer_dst ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT,
          to_transfer_dst ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0, 0, nullptr, 0, nullptr, static_cast<uint32_t>(b1.size()), b1.data());
    }
  }

  bool submitQueue(VkQueue q, VkCommandBuffer cb, VkFence f) {
    const bool need_q_lock = share_queue || (q == queue);
    if (sync2_ok && pfn_queue_submit2) {
      auto cbi = vkInit<VkCommandBufferSubmitInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO);
      cbi.commandBuffer = cb;
      auto si2 = vkInit<VkSubmitInfo2>(VK_STRUCTURE_TYPE_SUBMIT_INFO_2);
      si2.commandBufferInfoCount = 1;
      si2.pCommandBufferInfos = &cbi;
      if (need_q_lock) {
        std::lock_guard<std::mutex> qlk(queue_mtx);
        return pfn_queue_submit2(q, 1, &si2, f) == VK_SUCCESS;
      }
      return pfn_queue_submit2(q, 1, &si2, f) == VK_SUCCESS;
    }
    auto si = vkInit<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    if (need_q_lock) {
      std::lock_guard<std::mutex> qlk(queue_mtx);
      return vkQueueSubmit(q, 1, &si, f) == VK_SUCCESS;
    }
    return vkQueueSubmit(q, 1, &si, f) == VK_SUCCESS;
  }

  bool submitAsync() {
    if (vkEndCommandBuffer(cmd_buf) != VK_SUCCESS) return false;
    if (vkResetFences(device, 1, &fence) != VK_SUCCESS) return false;
    return submitQueue(queue, cmd_buf, fence);
  }

  bool waitFence() {
    return vkWaitForFences(device, 1, &fence, VK_TRUE, kFenceTimeoutNs) == VK_SUCCESS;
  }

  bool submitAndWait() {
    return submitAsync() && waitFence();
  }

  bool beginLkCmd() {
    if (vkResetCommandBuffer(lk_cmd_buf, 0) != VK_SUCCESS) return false;
    auto bi = vkInit<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return vkBeginCommandBuffer(lk_cmd_buf, &bi) == VK_SUCCESS;
  }

  bool submitLkAndWait() {
    if (vkEndCommandBuffer(lk_cmd_buf) != VK_SUCCESS) return false;
    if (vkResetFences(device, 1, &lk_fence) != VK_SUCCESS) return false;
    if (!submitQueue(queue, lk_cmd_buf, lk_fence)) return false;
    return vkWaitForFences(device, 1, &lk_fence, VK_TRUE, kFenceTimeoutNs) == VK_SUCCESS;
  }

  bool ensureGpuPyrRingLocked(uint32_t need_slot_u32) {
    const uint32_t aligned_slot_u32 = (need_slot_u32 + 15u) & ~15u;
    if (buf_gpu_pyr_ring.buf != VK_NULL_HANDLE &&
        pyr_ring_num_slots > 0u &&
        aligned_slot_u32 <= pyr_ring_slot_u32) {
      return true;
    }
    const uint32_t target_slots =
        (static_cast<size_t>(aligned_slot_u32) * 4u > 2u * 1024u * 1024u) ? 12u : kMaxGpuPyrSlots;
    const size_t total_bytes =
        static_cast<size_t>(aligned_slot_u32) * static_cast<size_t>(target_slots) * 4u;
    const size_t max_ssbo = std::min<size_t>(limits.maxStorageBufferRange, kMaxSafeSsboBytes);
    if (total_bytes == 0u || total_bytes > max_ssbo) return false;

    // Acquire lk_mtx (lock order: mtx -> lk_mtx) so no PyrLK dispatch reads buf_gpu_pyr_ring
    // across reallocation.
    std::lock_guard<std::timed_mutex> lk_guard(lk_mtx);
    freeBuf(buf_gpu_pyr_ring);
    if (!ensureBuf(buf_gpu_pyr_ring, total_bytes,
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                   MemKind::DeviceLocal)) {
      pyr_ring_num_slots = 0u;
      pyr_ring_slot_u32 = 0u;
      pyr_ring_gen_atomic.store(0u, std::memory_order_release);
      return false;
    }
    pyr_ring_num_slots = target_slots;
    pyr_ring_slot_u32 = aligned_slot_u32;
    pyr_ring_rr = 0u;
    pyr_slot_table = std::make_shared<PyrSlotTable>();
    pyr_ring_gen_atomic.store(buf_gpu_pyr_ring.gen, std::memory_order_release);
    bound_lk_gen[0] = 0u;
    VKHUB_LOGI("Allocated DeviceLocal GPU pyramid ring: %u slots x %.2f MB = %.2f MB (gen=%llu)",
               target_slots,
               static_cast<double>(aligned_slot_u32) * 4.0 / (1024.0 * 1024.0),
               static_cast<double>(total_bytes) / (1024.0 * 1024.0),
               static_cast<unsigned long long>(buf_gpu_pyr_ring.gen));
    return true;
  }

  std::shared_ptr<VkComputeHub::GpuPyrLease> acquirePyrSlotLocked(
      const int* lvl_w,
      const int* lvl_h,
      const uint32_t* stride_u32,
      const uint32_t* rel_off_u32,
      int num_levels) {
    if (pyr_ring_num_slots == 0u || buf_gpu_pyr_ring.buf == VK_NULL_HANDLE || !pyr_slot_table) {
      return nullptr;
    }
    int32_t chosen = -1;
    for (uint32_t i = 0u; i < pyr_ring_num_slots; ++i) {
      const uint32_t cand = (pyr_ring_rr + i) % pyr_ring_num_slots;
      int32_t expected = 0;
      if (pyr_slot_table->pins[cand].compare_exchange_strong(
              expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        chosen = static_cast<int32_t>(cand);
        pyr_ring_rr = (cand + 1u) % pyr_ring_num_slots;
        break;
      }
    }
    if (chosen < 0) {
      VKHUB_LOGW("All %u GPU pyramid ring slots are pinned; cannot allocate slot", pyr_ring_num_slots);
      return nullptr;
    }
    auto lease = std::make_shared<VkComputeHub::GpuPyrLease>();
    lease->slot = chosen;
    lease->gen = next_pyr_slot_gen++;
    lease->ring_gen = buf_gpu_pyr_ring.gen;
    lease->width = lvl_w[0];
    lease->height = lvl_h[0];
    lease->num_levels = num_levels;
    const uint32_t base_u32 = static_cast<uint32_t>(chosen) * pyr_ring_slot_u32;
    for (int l = 0; l < num_levels && l < 5; ++l) {
      lease->lvl_w[l] = lvl_w[l];
      lease->lvl_h[l] = lvl_h[l];
      lease->stride_u32[l] = stride_u32[l];
      lease->off_u32[l] = base_u32 + rel_off_u32[l];
    }
    std::shared_ptr<PyrSlotTable> tbl = pyr_slot_table;
    lease->release_fn = [tbl, chosen]() {
      tbl->pins[static_cast<uint32_t>(chosen)].fetch_sub(1, std::memory_order_release);
    };
    return lease;
  }

  bool beginLaserCmd() {
    if (vkResetCommandBuffer(laser_cmd_buf, 0) != VK_SUCCESS) return false;
    auto bi = vkInit<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return vkBeginCommandBuffer(laser_cmd_buf, &bi) == VK_SUCCESS;
  }

  bool submitLaserAndWait() {
    if (vkEndCommandBuffer(laser_cmd_buf) != VK_SUCCESS) return false;
    if (vkResetFences(device, 1, &laser_fence) != VK_SUCCESS) return false;
    if (!submitQueue(laser_queue, laser_cmd_buf, laser_fence)) return false;
    return vkWaitForFences(device, 1, &laser_fence, VK_TRUE, kFenceTimeoutNs) == VK_SUCCESS;
  }

  bool createComputePipeline(
      const unsigned char* spv_data,
      size_t spv_bytes,
      uint32_t num_ssbos,
      uint32_t num_samplers,
      uint32_t push_bytes,
      VkDescriptorSetLayout& out_dsl,
      VkPipelineLayout& out_pl,
      VkPipeline& out_pipe,
      VkDescriptorSet& out_ds,
      bool require_full_subgroups = false) {
    if (!spv_data || spv_bytes == 0 || (spv_bytes % 4u) != 0u) return false;
    std::vector<uint32_t> spv_words(spv_bytes / 4u);
    std::memcpy(spv_words.data(), spv_data, spv_bytes);

    std::vector<VkDescriptorSetLayoutBinding> binds;
    binds.reserve(num_ssbos + num_samplers);
    for (uint32_t i = 0; i < num_ssbos; ++i) {
      VkDescriptorSetLayoutBinding b{};
      b.binding = i;
      b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      b.descriptorCount = 1;
      b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      binds.push_back(b);
    }
    for (uint32_t i = 0; i < num_samplers; ++i) {
      VkDescriptorSetLayoutBinding b{};
      b.binding = num_ssbos + i;
      b.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      b.descriptorCount = 1;
      b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      binds.push_back(b);
    }

    auto dsl_ci = vkInit<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    dsl_ci.bindingCount = static_cast<uint32_t>(binds.size());
    dsl_ci.pBindings = binds.data();
    if (vkCreateDescriptorSetLayout(device, &dsl_ci, nullptr, &out_dsl) != VK_SUCCESS) return false;

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_bytes;

    auto pl_ci = vkInit<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &out_dsl;
    pl_ci.pushConstantRangeCount = (push_bytes > 0u) ? 1u : 0u;
    pl_ci.pPushConstantRanges = (push_bytes > 0u) ? &pcr : nullptr;
    if (vkCreatePipelineLayout(device, &pl_ci, nullptr, &out_pl) != VK_SUCCESS) return false;

    auto sm_ci = vkInit<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    sm_ci.codeSize = spv_bytes;
    sm_ci.pCode = spv_words.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &sm_ci, nullptr, &sm) != VK_SUCCESS) return false;

    const bool use_full_sg = require_full_subgroups && full_subgroups_ok;
    auto cp_ci = vkInit<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.flags = use_full_sg
        ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
        : 0u;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = sm;
    cp_ci.stage.pName = "main";
    cp_ci.layout = out_pl;
    const VkResult res = vkCreateComputePipelines(device, pipe_cache, 1, &cp_ci, nullptr, &out_pipe);
    vkDestroyShaderModule(device, sm, nullptr);
    if (res != VK_SUCCESS) {
      VKHUB_LOGE("vkCreateComputePipelines failed (res=%d, spvBytes=%zu, ssbos=%u, samplers=%u, push=%u, fullSg=%d)",
                 int(res), spv_bytes, num_ssbos, num_samplers, push_bytes, int(use_full_sg));
      flightLog(FlightLevel::FAIL, "VK_HUB",
                "vkCreateComputePipelines failed res=%d spv=%zuB ssbos=%u samplers=%u push=%u fullSg=%d",
                int(res), spv_bytes, num_ssbos, num_samplers, push_bytes, int(use_full_sg));
      return false;
    }

    auto ds_ai = vkInit<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    ds_ai.descriptorPool = desc_pool;
    ds_ai.descriptorSetCount = 1;
    ds_ai.pSetLayouts = &out_dsl;
    return vkAllocateDescriptorSets(device, &ds_ai, &out_ds) == VK_SUCCESS;
  }

  bool initDummyImage() {
    if (!createImageArray(1u, 1u, 1u, dummy_img)) return false;
    if (!beginCmd()) return false;

    cmdImageArrayBarriers(cmd_buf, &dummy_img, 1u,
                          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true);

    VkClearColorValue zero_color{};
    VkImageSubresourceRange clear_rng = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    vkCmdClearColorImage(cmd_buf, dummy_img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         &zero_color, 1, &clear_rng);

    cmdImageArrayBarriers(cmd_buf, &dummy_img, 1u,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);

    return submitAndWait();
  }

  void ensureInitializedLocked() {
    if (init_attempted) return;
    init_attempted = true;
    struct InitDoneGuard {
      std::atomic<bool>& f;
      ~InitDoneGuard() { f.store(true, std::memory_order_release); }
    } done_guard{init_done};

    uint32_t loader_ver = VK_API_VERSION_1_1;
    auto pfn_enum_inst_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    if (pfn_enum_inst_ver) {
      pfn_enum_inst_ver(&loader_ver);
    }
    const uint32_t req_api_ver =
        (loader_ver >= VK_API_VERSION_1_3) ? VK_API_VERSION_1_3 : VK_API_VERSION_1_1;

    auto app = vkInit<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.pApplicationName = "EasyScannerVkComputeHub";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "SuperVINS";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = req_api_ver;

    auto ici = vkInit<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
      VKHUB_LOGW("vkCreateInstance(%u.%u) failed; GPU compute disabled",
                 VK_VERSION_MAJOR(req_api_ver), VK_VERSION_MINOR(req_api_ver));
      destroyLocked(false);
      return;
    }

    uint32_t n_dev = 0;
    if (vkEnumeratePhysicalDevices(instance, &n_dev, nullptr) != VK_SUCCESS || n_dev == 0) {
      VKHUB_LOGW("No Vulkan physical devices found");
      destroyLocked(false);
      return;
    }
    std::vector<VkPhysicalDevice> devs(n_dev);
    if (vkEnumeratePhysicalDevices(instance, &n_dev, devs.data()) != VK_SUCCESS) {
      destroyLocked(false);
      return;
    }

    // Pick best Vulkan 1.1+ physical device with a compute queue.
    int best_score = -1;
    uint32_t best_qf = 0;
    uint32_t best_qf_count = 1u;
    for (VkPhysicalDevice cand : devs) {
      VkPhysicalDeviceProperties p{};
      vkGetPhysicalDeviceProperties(cand, &p);
      if (p.apiVersion < VK_API_VERSION_1_1) continue;

      uint32_t n_qf = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(cand, &n_qf, nullptr);
      if (n_qf == 0) continue;
      std::vector<VkQueueFamilyProperties> qfs(n_qf);
      vkGetPhysicalDeviceQueueFamilyProperties(cand, &n_qf, qfs.data());

      uint32_t chosen_qf = UINT32_MAX;
      for (uint32_t i = 0; i < n_qf; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
          chosen_qf = i;
          // Prefer a dedicated compute queue if available, otherwise take first compute-capable.
          if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0u) break;
        }
      }
      if (chosen_qf == UINT32_MAX) continue;

      int score = 1;
      if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 4;
      else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 3;
      else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 2;

      if (score > best_score) {
        best_score = score;
        phys = cand;
        best_qf = chosen_qf;
        best_qf_count = std::max<uint32_t>(1u, qfs[chosen_qf].queueCount);
      }
    }

    if (phys == VK_NULL_HANDLE) {
      VKHUB_LOGW("No Vulkan 1.1+ compute-capable physical device found");
      destroyLocked(false);
      return;
    }
    q_family = best_qf;

    // Query physical device properties, limits, and Vulkan 1.1 subgroup capabilities.
    auto sub_props = vkInit<VkPhysicalDeviceSubgroupProperties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
    auto props2 = vkInit<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
    props2.pNext = &sub_props;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    limits = props2.properties.limits;
    subgroup_size = sub_props.subgroupSize;
    device_name = props2.properties.deviceName;
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    const bool wg64_ok =
        limits.maxComputeWorkGroupInvocations >= 64u &&
        limits.maxComputeWorkGroupSize[0] >= 64u &&
        limits.maxPerStageDescriptorStorageBuffers >= 4u;

    const bool zncc_subgroup_ok =
        wg64_ok &&
        limits.maxPerStageDescriptorSampledImages >= kMaxZnccBuckets &&
        subgroup_size >= 8u &&
        ((sub_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
        ((sub_props.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) != 0u) &&
        ((sub_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u);

    VkFormatProperties fmt_props{};
    vkGetPhysicalDeviceFormatProperties(phys, VK_FORMAT_R8_UNORM, &fmt_props);
    const VkFormatFeatureFlags req_img_feats =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    const bool r8_linear_ok = (fmt_props.optimalTilingFeatures & req_img_feats) == req_img_feats;

    const bool dev_vk13 =
        (req_api_ver >= VK_API_VERSION_1_3) && (props2.properties.apiVersion >= VK_API_VERSION_1_3);
    active_api_version = dev_vk13 ? VK_API_VERSION_1_3 : VK_API_VERSION_1_1;

    bool fp16_ok = false;
    bool has_ext_fp16 = false;
    bool has_ext_16bit_storage = false;
    bool has_ext_8bit_storage = false;
    sync2_ok = false;
    full_subgroups_ok = false;
    maint4_ok = false;
    storage_8bit_ok = false;
    storage_16bit_ok = false;
    shader_int16_ok = false;
    timeline_sem_ok = false;

    auto en_feats2 = vkInit<VkPhysicalDeviceFeatures2>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    auto en_v11 = vkInit<VkPhysicalDeviceVulkan11Features>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    auto en_v12 = vkInit<VkPhysicalDeviceVulkan12Features>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    auto en_v13 = vkInit<VkPhysicalDeviceVulkan13Features>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    auto en_feat16 = vkInit<VkPhysicalDevice16BitStorageFeatures>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES);
    auto en_feat_fp16 = vkInit<VkPhysicalDeviceShaderFloat16Int8FeaturesKHR>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR);
    auto en_feat8 = vkInit<VkPhysicalDevice8BitStorageFeaturesKHR>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR);
    std::vector<const char*> enabled_exts;

    if (dev_vk13) {
      auto v11 = vkInit<VkPhysicalDeviceVulkan11Features>(
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
      auto v12 = vkInit<VkPhysicalDeviceVulkan12Features>(
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
      auto v13 = vkInit<VkPhysicalDeviceVulkan13Features>(
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
      auto feats2 = vkInit<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
      feats2.pNext = &v11;
      v11.pNext = &v12;
      v12.pNext = &v13;
      vkGetPhysicalDeviceFeatures2(phys, &feats2);

      storage_16bit_ok = (v11.storageBuffer16BitAccess == VK_TRUE);
      shader_int16_ok = (feats2.features.shaderInt16 == VK_TRUE);
      fp16_ok =
          wg64_ok &&
          (v12.shaderFloat16 == VK_TRUE) &&
          storage_16bit_ok &&
          (limits.maxComputeSharedMemorySize >= 14000u);
      storage_8bit_ok = (v12.storageBuffer8BitAccess == VK_TRUE);
      timeline_sem_ok = (v12.timelineSemaphore == VK_TRUE);
      sync2_ok = (v13.synchronization2 == VK_TRUE);
      full_subgroups_ok =
          (v13.subgroupSizeControl == VK_TRUE) &&
          (v13.computeFullSubgroups == VK_TRUE) &&
          (subgroup_size >= 8u) &&
          (subgroup_size <= 64u) &&
          ((subgroup_size & (subgroup_size - 1u)) == 0u);
      maint4_ok = (v13.maintenance4 == VK_TRUE);

      en_feats2.features.shaderInt16 = shader_int16_ok ? VK_TRUE : VK_FALSE;
      en_v11.storageBuffer16BitAccess = storage_16bit_ok ? VK_TRUE : VK_FALSE;
      en_v12.shaderFloat16 = fp16_ok ? VK_TRUE : VK_FALSE;
      en_v12.storageBuffer8BitAccess = storage_8bit_ok ? VK_TRUE : VK_FALSE;
      en_v12.timelineSemaphore = timeline_sem_ok ? VK_TRUE : VK_FALSE;
      en_v13.synchronization2 = sync2_ok ? VK_TRUE : VK_FALSE;
      en_v13.subgroupSizeControl = full_subgroups_ok ? VK_TRUE : VK_FALSE;
      en_v13.computeFullSubgroups = full_subgroups_ok ? VK_TRUE : VK_FALSE;
      en_v13.maintenance4 = maint4_ok ? VK_TRUE : VK_FALSE;
    } else {
      // Legacy Vulkan 1.1 fallback probe for non-1.3 devices.
      uint32_t n_ext = 0;
      vkEnumerateDeviceExtensionProperties(phys, nullptr, &n_ext, nullptr);
      std::vector<VkExtensionProperties> exts(n_ext);
      if (n_ext > 0) {
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &n_ext, exts.data());
      }
      for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) == 0) {
          has_ext_fp16 = true;
        } else if (std::strcmp(e.extensionName, VK_KHR_16BIT_STORAGE_EXTENSION_NAME) == 0) {
          has_ext_16bit_storage = true;
        } else if (std::strcmp(e.extensionName, VK_KHR_8BIT_STORAGE_EXTENSION_NAME) == 0) {
          has_ext_8bit_storage = true;
        }
      }
      auto feat16 = vkInit<VkPhysicalDevice16BitStorageFeatures>(
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES);
      auto feat_fp16 = vkInit<VkPhysicalDeviceShaderFloat16Int8FeaturesKHR>(
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR);
      auto feat8 = vkInit<VkPhysicalDevice8BitStorageFeaturesKHR>(
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR);
      auto feats2 = vkInit<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
      void** tail = &feats2.pNext;
      *tail = &feat16; tail = &feat16.pNext;
      if (has_ext_fp16) { *tail = &feat_fp16; tail = &feat_fp16.pNext; }
      if (has_ext_8bit_storage) { *tail = &feat8; tail = &feat8.pNext; }
      vkGetPhysicalDeviceFeatures2(phys, &feats2);

      storage_16bit_ok = (feat16.storageBuffer16BitAccess == VK_TRUE);
      shader_int16_ok = (feats2.features.shaderInt16 == VK_TRUE);
      fp16_ok =
          wg64_ok &&
          has_ext_fp16 &&
          (feat_fp16.shaderFloat16 == VK_TRUE) &&
          storage_16bit_ok &&
          (limits.maxComputeSharedMemorySize >= 14000u);
      storage_8bit_ok = has_ext_8bit_storage && (feat8.storageBuffer8BitAccess == VK_TRUE);
    }

    const bool want_zncc = zncc_subgroup_ok && r8_linear_ok;
    const bool stereo_wg_ok =
        limits.maxComputeWorkGroupInvocations >= 128u &&
        limits.maxComputeWorkGroupSize[0] >= 16u &&
        limits.maxComputeWorkGroupSize[1] >= 8u &&
        limits.maxComputeSharedMemorySize >= 8192u &&
        limits.maxPushConstantsSize >= sizeof(StereoRectPush) &&
        limits.maxPerStageDescriptorStorageBuffers >= 3u;
    const bool want_stereo =
        stereo_wg_ok && storage_8bit_ok && storage_16bit_ok && shader_int16_ok && fp16_ok;

    if (!fp16_ok && !want_zncc && !want_stereo) {
      VKHUB_LOGW("Device %s lacks required Vulkan compute capabilities (fp16=%d zncc_sg=%d stereo=%d r8=%d)",
                 device_name.c_str(), int(fp16_ok), int(zncc_subgroup_ok), int(stereo_wg_ok), int(r8_linear_ok));
      destroyLocked(false);
      init_done.store(true, std::memory_order_release);
      return;
    }

    const uint32_t want_queues = (best_qf_count >= 2u) ? 2u : 1u;
    const float prios[2] = {1.0f, 1.0f};
    auto qci = vkInit<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    qci.queueFamilyIndex = q_family;
    qci.queueCount = want_queues;
    qci.pQueuePriorities = prios;

    auto dci = vkInit<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    if (dev_vk13) {
      en_feats2.pNext = &en_v11;
      en_v11.pNext = &en_v12;
      en_v12.pNext = &en_v13;
      dci.pNext = &en_feats2;
    } else {
      en_feats2.features.shaderInt16 = shader_int16_ok ? VK_TRUE : VK_FALSE;
      dci.pNext = &en_feats2;
      void** tail = &en_feats2.pNext;
      if (fp16_ok) {
        enabled_exts.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
        if (has_ext_16bit_storage) {
          enabled_exts.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
        }
        en_feat16.storageBuffer16BitAccess = VK_TRUE;
        en_feat_fp16.shaderFloat16 = VK_TRUE;
        *tail = &en_feat16; tail = &en_feat16.pNext;
        *tail = &en_feat_fp16; tail = &en_feat_fp16.pNext;
      }
      if (storage_8bit_ok) {
        enabled_exts.push_back(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
        en_feat8.storageBuffer8BitAccess = VK_TRUE;
        *tail = &en_feat8; tail = &en_feat8.pNext;
      }
    }
    dci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
    dci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();

    if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) {
      VKHUB_LOGW("vkCreateDevice failed on %s", device_name.c_str());
      destroyLocked(false);
      return;
    }
    if (sync2_ok) {
      pfn_cmd_pipeline_barrier2 = reinterpret_cast<PFN_vkCmdPipelineBarrier2>(
          vkGetDeviceProcAddr(device, "vkCmdPipelineBarrier2"));
      pfn_queue_submit2 = reinterpret_cast<PFN_vkQueueSubmit2>(
          vkGetDeviceProcAddr(device, "vkQueueSubmit2"));
      if (!pfn_cmd_pipeline_barrier2 || !pfn_queue_submit2) {
        sync2_ok = false;
      }
    }
    vkGetDeviceQueue(device, q_family, 0, &queue);
    if (want_queues >= 2u) {
      vkGetDeviceQueue(device, q_family, 1, &laser_queue);
      share_queue = false;
    } else {
      laser_queue = queue;
      share_queue = true;
    }

    PipeCacheFileHeader pipe_cache_hdr{};
    pipe_cache_hdr.vendor_id = props2.properties.vendorID;
    pipe_cache_hdr.device_id = props2.properties.deviceID;
    pipe_cache_hdr.driver_ver = props2.properties.driverVersion;
    pipe_cache_hdr.api_ver = active_api_version;
    pipe_cache_hdr.shader_sig = computeEmbeddedShadersSignature();
    std::memcpy(pipe_cache_hdr.uuid, props2.properties.pipelineCacheUUID, VK_UUID_SIZE);

    const std::string pipe_cache_path = resolvePipelineCacheFilePath(
        pipe_cache_hdr.vendor_id, pipe_cache_hdr.device_id, pipe_cache_hdr.driver_ver);
    std::vector<uint8_t> loaded_cache_blob;
    bool pipe_cache_loaded = false;
    if (!pipe_cache_path.empty()) {
      std::ifstream ifs(pipe_cache_path, std::ios::binary | std::ios::ate);
      if (ifs) {
        const std::streamoff fsz = ifs.tellg();
        if (fsz > static_cast<std::streamoff>(sizeof(PipeCacheFileHeader)) &&
            fsz <= static_cast<std::streamoff>(sizeof(PipeCacheFileHeader) + kMaxPipeCacheBlobBytes)) {
          ifs.seekg(0, std::ios::beg);
          PipeCacheFileHeader disk_hdr{};
          if (ifs.read(reinterpret_cast<char*>(&disk_hdr), sizeof(disk_hdr)) &&
              std::memcmp(&disk_hdr, &pipe_cache_hdr, sizeof(disk_hdr)) == 0) {
            const size_t blob_sz = static_cast<size_t>(fsz) - sizeof(PipeCacheFileHeader);
            loaded_cache_blob.resize(blob_sz);
            if (ifs.read(reinterpret_cast<char*>(loaded_cache_blob.data()), static_cast<std::streamsize>(blob_sz))) {
              pipe_cache_loaded = true;
            } else {
              loaded_cache_blob.clear();
            }
          }
        }
      }
    }

    auto pcci = vkInit<VkPipelineCacheCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO);
    if (pipe_cache_loaded && !loaded_cache_blob.empty()) {
      pcci.initialDataSize = loaded_cache_blob.size();
      pcci.pInitialData = loaded_cache_blob.data();
    }
    if (vkCreatePipelineCache(device, &pcci, nullptr, &pipe_cache) != VK_SUCCESS) {
      pipe_cache_loaded = false;
      loaded_cache_blob.clear();
      pcci.initialDataSize = 0u;
      pcci.pInitialData = nullptr;
      if (vkCreatePipelineCache(device, &pcci, nullptr, &pipe_cache) != VK_SUCCESS) {
        pipe_cache = VK_NULL_HANDLE;  // non-fatal; pipelines still compile without cache
      }
    }

    auto cpci = vkInit<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = q_family;
    if (vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) {
      destroyLocked(false);
      return;
    }

    auto cbai = vkInit<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device, &cbai, &cmd_buf) != VK_SUCCESS) {
      destroyLocked(false);
      return;
    }

    auto fci = vkInit<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) {
      destroyLocked(false);
      return;
    }

    auto lkcpci = vkInit<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    lkcpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    lkcpci.queueFamilyIndex = q_family;
    if (vkCreateCommandPool(device, &lkcpci, nullptr, &lk_cmd_pool) != VK_SUCCESS) {
      destroyLocked(false);
      return;
    }

    auto lkcbai = vkInit<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    lkcbai.commandPool = lk_cmd_pool;
    lkcbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    lkcbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device, &lkcbai, &lk_cmd_buf) != VK_SUCCESS) {
      destroyLocked(false);
      return;
    }

    auto lkfci = vkInit<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    if (vkCreateFence(device, &lkfci, nullptr, &lk_fence) != VK_SUCCESS) {
      destroyLocked(false);
      return;
    }

    auto lcpci = vkInit<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    lcpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    lcpci.queueFamilyIndex = q_family;
    if (vkCreateCommandPool(device, &lcpci, nullptr, &laser_cmd_pool) != VK_SUCCESS) {
      destroyLocked(false);
      return;
    }

    auto lcbai = vkInit<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    lcbai.commandPool = laser_cmd_pool;
    lcbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    lcbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device, &lcbai, &laser_cmd_buf) != VK_SUCCESS) {
      destroyLocked(false);
      return;
    }

    auto lfci = vkInit<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    if (vkCreateFence(device, &lfci, nullptr, &laser_fence) != VK_SUCCESS) {
      destroyLocked(false);
      return;
    }

    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 96u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxZnccBuckets + 8u},
    };
    auto dpci = vkInit<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    dpci.maxSets = 32u;
    dpci.poolSizeCount = 2u;
    dpci.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(device, &dpci, nullptr, &desc_pool) != VK_SUCCESS) {
      destroyLocked(false);
      init_done.store(true, std::memory_order_release);
      return;
    }

    if (fp16_ok) {
      if (createComputePipeline(
              mnn64_batch_spv, mnn64_batch_spv_len, 4u, 0u, sizeof(MnnPush),
              mnn_dsl, mnn_pl, mnn_pipe, mnn_ds, /*require_full_subgroups=*/true)) {
        mnn64_ready = true;
      } else {
        VKHUB_LOGE("Failed to create mnn64_batch compute pipeline — CPU fallback disabled!");
      }
      if (createComputePipeline(
              mnn128_batch_spv, mnn128_batch_spv_len, 4u, 0u, sizeof(MnnPush),
              mnn128_dsl, mnn128_pl, mnn128_pipe, mnn128_ds, /*require_full_subgroups=*/true)) {
        mnn128_ready = true;
      } else {
        VKHUB_LOGE("Failed to create mnn128_batch compute pipeline — CPU fallback disabled!");
      }
    } else {
      VKHUB_LOGW("Device %s lacks FP16/16-bit storage; MNN64/128 will use CPU NEON", device_name.c_str());
    }

    if (want_zncc) {
      auto sci = vkInit<VkSamplerCreateInfo>(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO);
      sci.magFilter = VK_FILTER_LINEAR;
      sci.minFilter = VK_FILTER_LINEAR;
      sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
      sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      sci.minLod = 0.0f;
      sci.maxLod = 0.0f;
      sci.unnormalizedCoordinates = VK_FALSE;
      if (vkCreateSampler(device, &sci, nullptr, &linear_sampler) != VK_SUCCESS) {
        linear_sampler = VK_NULL_HANDLE;
      }
    }

    if (want_zncc) {
      if (linear_sampler != VK_NULL_HANDLE &&
          initDummyImage() &&
          createComputePipeline(
              zncc_batch_spv, zncc_batch_spv_len, 3u, kMaxZnccBuckets, sizeof(ZnccPush),
              zncc_dsl, zncc_pl, zncc_pipe, zncc_ds, /*require_full_subgroups=*/true)) {
        zncc_ready = true;
      } else {
        VKHUB_LOGE("Failed to create zncc_batch compute pipeline — CPU fallback disabled!");
      }
    } else {
      VKHUB_LOGW("Device %s lacks subgroup arithmetic (sg=%u ops=0x%x) or R8 linear; ZNCC will use CPU",
                 device_name.c_str(), subgroup_size, sub_props.supportedOperations);
    }

    if (want_stereo) {
      const bool ok_bilat = createComputePipeline(
          bilat_q8_spv, bilat_q8_spv_len, 3u, 0u, sizeof(BilatQ8Push),
          bilat_dsl, bilat_pl, bilat_pipe, bilat_ds);
      const bool ok_rect = ok_bilat && createComputePipeline(
          stereo_rect_pyr_spv, stereo_rect_pyr_spv_len, 2u, 0u, sizeof(StereoRectPush),
          stereo_rect_dsl, stereo_rect_pl, stereo_rect_pipe, stereo_rect_ds);
      const bool ok_pyr = ok_rect && createComputePipeline(
          pyr_down_spv, pyr_down_spv_len, 1u, 0u, sizeof(PyrDownPush),
          pyr_down_dsl, pyr_down_pl, pyr_down_pipe, pyr_down_ds);
      if (ok_pyr) {
        stereo_ready = true;
        if (zncc_subgroup_ok &&
            createComputePipeline(
                pyr_lk_spv, pyr_lk_spv_len, 3u, 0u, sizeof(PyrLkPush),
                pyr_lk_dsl, pyr_lk_pl, pyr_lk_pipe, pyr_lk_ds, /*require_full_subgroups=*/true)) {
          pyr_lk_ready = true;
        } else {
          VKHUB_LOGE("Failed to create Vulkan 1.3 pyr_lk compute pipeline!");
        }
      } else {
        VKHUB_LOGE("Failed to create Vulkan 1.3 bilat_q8/stereo_rect_pyr/pyr_down pipelines — CPU fallback disabled!");
      }
    } else {
      VKHUB_LOGE("Device %s lacks Vulkan 1.3 8/16-bit storage or int16/fp16 for stereo pipeline — CPU fallback disabled!",
                 device_name.c_str());
    }

    if (createComputePipeline(
            uw_plane_gate_spv, uw_plane_gate_spv_len, 5u, 0u, sizeof(UwPlaneGatePush),
            uw_gate_dsl, uw_gate_pl, uw_gate_pipe, uw_gate_ds)) {
      uw_gate_ready = true;
      flightSetStatus("UW_GATE", SubsysState::OK, "Vulkan uw_plane_gate ready");
    } else {
      VKHUB_LOGE("Failed to create uw_plane_gate compute pipeline — CPU fallback disabled!");
      flightSetStatus("UW_GATE", SubsysState::FAIL, "uw_plane_gate pipeline compile failed (CPU fallback disabled)");
    }
    if (createComputePipeline(
            laser_ridge_filter_spv, laser_ridge_filter_spv_len, 5u, 0u, sizeof(LaserRidgePush),
            laser_ridge_dsl, laser_ridge_pl, laser_ridge_pipe, laser_ridge_ds)) {
      laser_ridge_ready = true;
      flightSetStatus("LASER_RIDGE", SubsysState::OK, "Vulkan laser_ridge_filter ready");
    } else {
      VKHUB_LOGE("Failed to create laser_ridge_filter compute pipeline — CPU fallback disabled!");
      flightSetStatus("LASER_RIDGE", SubsysState::FAIL, "laser_ridge_filter pipeline compile failed");
    }
    if (createComputePipeline(
            voxel_normals_spv, voxel_normals_spv_len, 5u, 0u, sizeof(VoxelNormalsPush),
            voxel_norm_dsl, voxel_norm_pl, voxel_norm_pipe, voxel_norm_ds) &&
        createComputePipeline(
            voxel_normals_smooth_spv, voxel_normals_smooth_spv_len, 6u, 0u, sizeof(VoxelNormalsPush),
            voxel_smooth_dsl, voxel_smooth_pl, voxel_smooth_pipe, voxel_smooth_ds)) {
      voxel_normals_ready = true;
    } else {
      VKHUB_LOGE("Failed to create voxel_normals/voxel_normals_smooth compute pipelines — CPU fallback disabled!");
    }

    if (!mnn64_ready && !mnn128_ready && !zncc_ready && !stereo_ready &&
        !uw_gate_ready && !laser_ridge_ready && !voxel_normals_ready) {
      flightSetStatus("VK_HUB", SubsysState::FAIL, "All Vulkan compute pipelines failed on %s", device_name.c_str());
      flightLog(FlightLevel::FAIL, "VK_HUB", "All Vulkan compute pipelines failed on %s", device_name.c_str());
      destroyLocked(false);
      init_done.store(true, std::memory_order_release);
      return;
    }

    // Persist compiled VkPipelineCache to app cache directory so cold starts skip shader recompilation.
    size_t saved_cache_bytes = loaded_cache_blob.size();
    bool pipe_cache_saved = false;
    if (pipe_cache != VK_NULL_HANDLE && !pipe_cache_path.empty()) {
      size_t blob_sz = 0u;
      if (vkGetPipelineCacheData(device, pipe_cache, &blob_sz, nullptr) == VK_SUCCESS &&
          blob_sz > 0u && blob_sz <= kMaxPipeCacheBlobBytes) {
        std::vector<uint8_t> cur_blob(blob_sz);
        if (vkGetPipelineCacheData(device, pipe_cache, &blob_sz, cur_blob.data()) == VK_SUCCESS &&
            blob_sz > 0u) {
          cur_blob.resize(blob_sz);
          const bool changed = !pipe_cache_loaded ||
                               cur_blob.size() != loaded_cache_blob.size() ||
                               std::memcmp(cur_blob.data(), loaded_cache_blob.data(), cur_blob.size()) != 0;
          if (changed) {
            const std::string tmp_path = pipe_cache_path + ".tmp";
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (ofs &&
                ofs.write(reinterpret_cast<const char*>(&pipe_cache_hdr), sizeof(pipe_cache_hdr)) &&
                ofs.write(reinterpret_cast<const char*>(cur_blob.data()), static_cast<std::streamsize>(cur_blob.size()))) {
              ofs.flush();
              ofs.close();
              if (std::rename(tmp_path.c_str(), pipe_cache_path.c_str()) == 0) {
                pipe_cache_saved = true;
                saved_cache_bytes = cur_blob.size();
              } else {
                std::remove(tmp_path.c_str());
              }
            }
          }
        }
      }
    }

    init_done.store(true, std::memory_order_release);
    const bool all_core_ok = mnn64_ready && mnn128_ready && zncc_ready && stereo_ready &&
                             pyr_lk_ready && uw_gate_ready && laser_ridge_ready && voxel_normals_ready;
    flightSetStatus(
        "VK_HUB",
        all_core_ok ? SubsysState::OK : SubsysState::FAIL,
        "%s API %u.%u: stereo=%d pyrLk=%d uwGate=%d ridge=%d mnn64=%d mnn128=%d zncc=%d voxNorm=%d",
        device_name.c_str(),
        VK_VERSION_MAJOR(active_api_version), VK_VERSION_MINOR(active_api_version),
        int(stereo_ready), int(pyr_lk_ready), int(uw_gate_ready), int(laser_ridge_ready),
        int(mnn64_ready), int(mnn128_ready), int(zncc_ready), int(voxel_normals_ready));
    flightLog(
        all_core_ok ? FlightLevel::OK : FlightLevel::FAIL,
        "VK_HUB",
        "Init %s (API %u.%u sg=%u q=%u/%u pcache=%s/%zuKB): stereo=%d pyrLk=%d uwGate=%d ridge=%d mnn64=%d mnn128=%d zncc=%d voxNorm=%d",
        device_name.c_str(),
        VK_VERSION_MAJOR(active_api_version), VK_VERSION_MINOR(active_api_version),
        subgroup_size, share_queue ? 1u : 2u, best_qf_count,
        pipe_cache_loaded ? "HIT" : (pipe_cache_saved ? "SAVED" : "MISS"),
        saved_cache_bytes / 1024u,
        int(stereo_ready), int(pyr_lk_ready), int(uw_gate_ready), int(laser_ridge_ready),
        int(mnn64_ready), int(mnn128_ready), int(zncc_ready), int(voxel_normals_ready));
    flightSetStatus("VIO_PYR", stereo_ready ? SubsysState::OK : SubsysState::FAIL,
                    stereo_ready ? (pyr_lk_ready ? "Vulkan stereo_rect_pyr + pyr_down + pyr_lk ready"
                                                 : "Vulkan stereo_rect_pyr + pyr_down ready")
                                 : "Vulkan stereo pyramid pipeline failed");
    VKHUB_LOGI("Initialized on %s (API %u.%u active=%u.%u sync2=%d fullSg=%d maint4=%d s8=%d s16=%d i16=%d fp16=%d tsem=%d, sg=%u, queues=%u/%u, pcache=%s/%zuKB, maxSSBO=%uMB, maxLayers=%u, mnn64=%d, mnn128=%d, zncc=%d, stereo=%d, pyrLk=%d, uwGate=%d, ridge=%d, voxNorm=%d)",
               device_name.c_str(),
               VK_VERSION_MAJOR(props2.properties.apiVersion),
               VK_VERSION_MINOR(props2.properties.apiVersion),
               VK_VERSION_MAJOR(active_api_version),
               VK_VERSION_MINOR(active_api_version),
               int(sync2_ok),
               int(full_subgroups_ok),
               int(maint4_ok),
               int(storage_8bit_ok),
               int(storage_16bit_ok),
               int(shader_int16_ok),
               int(fp16_ok),
               int(timeline_sem_ok),
               subgroup_size,
               share_queue ? 1u : 2u,
               best_qf_count,
               pipe_cache_loaded ? "HIT" : (pipe_cache_saved ? "SAVED" : "MISS"),
               saved_cache_bytes / 1024u,
               unsigned(limits.maxStorageBufferRange / (1024u * 1024u)),
               limits.maxImageArrayLayers,
               int(mnn64_ready),
               int(mnn128_ready),
               int(zncc_ready),
               int(stereo_ready),
               int(pyr_lk_ready),
               int(uw_gate_ready),
               int(laser_ridge_ready),
               int(voxel_normals_ready));
  }

  void destroyLocked(bool wait_idle) {
    mnn64_ready = false;
    mnn128_ready = false;
    zncc_ready = false;
    stereo_ready = false;
    pyr_lk_ready = false;
    uw_gate_ready = false;
    laser_ridge_ready = false;
    voxel_normals_ready = false;
    cached_wide_valid = false;
    cached_wide_src_y = nullptr;
    pyr_ring_num_slots = 0u;
    pyr_ring_slot_u32 = 0u;
    pyr_ring_gen_atomic.store(0u, std::memory_order_release);
    for (int i = 0; i < 3; ++i) bound_lk_gen[i] = 0u;
    for (int i = 0; i < 5; ++i) {
      bound_uw_gen[i] = 0u;
      bound_ridge_gen[i] = 0u;
    }
    bound_bilat_stage_gen = 0u;
    bound_bilat_pyr_gen = 0u;
    bound_bilat_q8_gen = 0u;
    bound_rect_pyr_gen = 0u;
    bound_rect_q8_gen = 0u;
    bound_pyr_down_gen = 0u;
    if (device != VK_NULL_HANDLE) {
      if (wait_idle) vkDeviceWaitIdle(device);

      freeBuf(buf_descs);
      freeBuf(buf_pair_infos);
      freeBuf(buf_match_out);
      freeBuf(buf_count_out);
      freeBuf(buf_staging);
      freeBuf(buf_img_meta);
      freeBuf(buf_zncc_jobs);
      freeBuf(buf_zncc_results);
      freeBuf(buf_stereo_stage);
      freeBuf(buf_bilat_q8);
      freeBuf(buf_stereo_pyr);
      freeBuf(buf_gpu_pyr_ring);
      freeBuf(buf_lk_in);
      freeBuf(buf_lk_out);
      freeBuf(buf_uw_y);
      freeBuf(buf_uw_u);
      freeBuf(buf_uw_v);
      freeBuf(buf_uw_jobs);
      freeBuf(buf_uw_res);
      freeBuf(buf_wide_y);
      freeBuf(buf_wide_u);
      freeBuf(buf_wide_v);
      freeBuf(buf_ridge_pts);
      freeBuf(buf_ridge_codes);

      freeImageArray(dummy_img);
      if (linear_sampler) {
        vkDestroySampler(device, linear_sampler, nullptr);
        linear_sampler = VK_NULL_HANDLE;
      }

      if (mnn_pipe) { vkDestroyPipeline(device, mnn_pipe, nullptr); mnn_pipe = VK_NULL_HANDLE; }
      if (mnn_pl) { vkDestroyPipelineLayout(device, mnn_pl, nullptr); mnn_pl = VK_NULL_HANDLE; }
      if (mnn_dsl) { vkDestroyDescriptorSetLayout(device, mnn_dsl, nullptr); mnn_dsl = VK_NULL_HANDLE; }

      if (mnn128_pipe) { vkDestroyPipeline(device, mnn128_pipe, nullptr); mnn128_pipe = VK_NULL_HANDLE; }
      if (mnn128_pl) { vkDestroyPipelineLayout(device, mnn128_pl, nullptr); mnn128_pl = VK_NULL_HANDLE; }
      if (mnn128_dsl) { vkDestroyDescriptorSetLayout(device, mnn128_dsl, nullptr); mnn128_dsl = VK_NULL_HANDLE; }
      mnn128_ds = VK_NULL_HANDLE;

      if (zncc_pipe) { vkDestroyPipeline(device, zncc_pipe, nullptr); zncc_pipe = VK_NULL_HANDLE; }
      if (zncc_pl) { vkDestroyPipelineLayout(device, zncc_pl, nullptr); zncc_pl = VK_NULL_HANDLE; }
      if (zncc_dsl) { vkDestroyDescriptorSetLayout(device, zncc_dsl, nullptr); zncc_dsl = VK_NULL_HANDLE; }

      if (bilat_pipe) { vkDestroyPipeline(device, bilat_pipe, nullptr); bilat_pipe = VK_NULL_HANDLE; }
      if (bilat_pl) { vkDestroyPipelineLayout(device, bilat_pl, nullptr); bilat_pl = VK_NULL_HANDLE; }
      if (bilat_dsl) { vkDestroyDescriptorSetLayout(device, bilat_dsl, nullptr); bilat_dsl = VK_NULL_HANDLE; }
      bilat_ds = VK_NULL_HANDLE;

      if (stereo_rect_pipe) { vkDestroyPipeline(device, stereo_rect_pipe, nullptr); stereo_rect_pipe = VK_NULL_HANDLE; }
      if (stereo_rect_pl) { vkDestroyPipelineLayout(device, stereo_rect_pl, nullptr); stereo_rect_pl = VK_NULL_HANDLE; }
      if (stereo_rect_dsl) { vkDestroyDescriptorSetLayout(device, stereo_rect_dsl, nullptr); stereo_rect_dsl = VK_NULL_HANDLE; }
      stereo_rect_ds = VK_NULL_HANDLE;

      if (pyr_down_pipe) { vkDestroyPipeline(device, pyr_down_pipe, nullptr); pyr_down_pipe = VK_NULL_HANDLE; }
      if (pyr_down_pl) { vkDestroyPipelineLayout(device, pyr_down_pl, nullptr); pyr_down_pl = VK_NULL_HANDLE; }
      if (pyr_down_dsl) { vkDestroyDescriptorSetLayout(device, pyr_down_dsl, nullptr); pyr_down_dsl = VK_NULL_HANDLE; }
      pyr_down_ds = VK_NULL_HANDLE;

      if (pyr_lk_pipe) { vkDestroyPipeline(device, pyr_lk_pipe, nullptr); pyr_lk_pipe = VK_NULL_HANDLE; }
      if (pyr_lk_pl) { vkDestroyPipelineLayout(device, pyr_lk_pl, nullptr); pyr_lk_pl = VK_NULL_HANDLE; }
      if (pyr_lk_dsl) { vkDestroyDescriptorSetLayout(device, pyr_lk_dsl, nullptr); pyr_lk_dsl = VK_NULL_HANDLE; }
      pyr_lk_ds = VK_NULL_HANDLE;

      if (uw_gate_pipe) { vkDestroyPipeline(device, uw_gate_pipe, nullptr); uw_gate_pipe = VK_NULL_HANDLE; }
      if (uw_gate_pl) { vkDestroyPipelineLayout(device, uw_gate_pl, nullptr); uw_gate_pl = VK_NULL_HANDLE; }
      if (uw_gate_dsl) { vkDestroyDescriptorSetLayout(device, uw_gate_dsl, nullptr); uw_gate_dsl = VK_NULL_HANDLE; }
      uw_gate_ds = VK_NULL_HANDLE;

      if (laser_ridge_pipe) { vkDestroyPipeline(device, laser_ridge_pipe, nullptr); laser_ridge_pipe = VK_NULL_HANDLE; }
      if (laser_ridge_pl) { vkDestroyPipelineLayout(device, laser_ridge_pl, nullptr); laser_ridge_pl = VK_NULL_HANDLE; }
      if (laser_ridge_dsl) { vkDestroyDescriptorSetLayout(device, laser_ridge_dsl, nullptr); laser_ridge_dsl = VK_NULL_HANDLE; }
      laser_ridge_ds = VK_NULL_HANDLE;

      if (voxel_norm_pipe) { vkDestroyPipeline(device, voxel_norm_pipe, nullptr); voxel_norm_pipe = VK_NULL_HANDLE; }
      if (voxel_norm_pl) { vkDestroyPipelineLayout(device, voxel_norm_pl, nullptr); voxel_norm_pl = VK_NULL_HANDLE; }
      if (voxel_norm_dsl) { vkDestroyDescriptorSetLayout(device, voxel_norm_dsl, nullptr); voxel_norm_dsl = VK_NULL_HANDLE; }
      voxel_norm_ds = VK_NULL_HANDLE;

      if (voxel_smooth_pipe) { vkDestroyPipeline(device, voxel_smooth_pipe, nullptr); voxel_smooth_pipe = VK_NULL_HANDLE; }
      if (voxel_smooth_pl) { vkDestroyPipelineLayout(device, voxel_smooth_pl, nullptr); voxel_smooth_pl = VK_NULL_HANDLE; }
      if (voxel_smooth_dsl) { vkDestroyDescriptorSetLayout(device, voxel_smooth_dsl, nullptr); voxel_smooth_dsl = VK_NULL_HANDLE; }
      voxel_smooth_ds = VK_NULL_HANDLE;

      if (pipe_cache) { vkDestroyPipelineCache(device, pipe_cache, nullptr); pipe_cache = VK_NULL_HANDLE; }
      if (desc_pool) { vkDestroyDescriptorPool(device, desc_pool, nullptr); desc_pool = VK_NULL_HANDLE; }
      if (laser_fence) { vkDestroyFence(device, laser_fence, nullptr); laser_fence = VK_NULL_HANDLE; }
      if (laser_cmd_pool) { vkDestroyCommandPool(device, laser_cmd_pool, nullptr); laser_cmd_pool = VK_NULL_HANDLE; }
      laser_cmd_buf = VK_NULL_HANDLE;
      if (lk_fence) { vkDestroyFence(device, lk_fence, nullptr); lk_fence = VK_NULL_HANDLE; }
      if (lk_cmd_pool) { vkDestroyCommandPool(device, lk_cmd_pool, nullptr); lk_cmd_pool = VK_NULL_HANDLE; }
      lk_cmd_buf = VK_NULL_HANDLE;
      if (fence) { vkDestroyFence(device, fence, nullptr); fence = VK_NULL_HANDLE; }
      if (cmd_pool) { vkDestroyCommandPool(device, cmd_pool, nullptr); cmd_pool = VK_NULL_HANDLE; }
      cmd_buf = VK_NULL_HANDLE;

      vkDestroyDevice(device, nullptr);
      device = VK_NULL_HANDLE;
    }
    if (instance != VK_NULL_HANDLE) {
      vkDestroyInstance(instance, nullptr);
      instance = VK_NULL_HANDLE;
    }
    phys = VK_NULL_HANDLE;
    queue = VK_NULL_HANDLE;
    laser_queue = VK_NULL_HANDLE;
    share_queue = true;
  }

  bool uploadBuckets(
      const std::vector<VkComputeHub::FullImageView>& images,
      const std::vector<ImageChunk>& all_chunks,
      const std::vector<int>& pass_chunk_ids,
      std::vector<GpuImageArray>& out_buckets) {
    out_buckets.resize(pass_chunk_ids.size());

    size_t max_single_img_bytes = 0;
    for (size_t s = 0; s < pass_chunk_ids.size(); ++s) {
      const ImageChunk& ch = all_chunks[static_cast<size_t>(pass_chunk_ids[s])];
      if (!createImageArray(ch.width, ch.height,
                            static_cast<uint32_t>(ch.image_indices.size()), out_buckets[s])) {
        return false;
      }
      const size_t img_sz = static_cast<size_t>(ch.width) * static_cast<size_t>(ch.height);
      max_single_img_bytes = std::max(max_single_img_bytes, img_sz);
    }

    const size_t max_ssbo = std::min<size_t>(limits.maxStorageBufferRange, kMaxSafeSsboBytes);
    const size_t aligned_single = (max_single_img_bytes + 15u) & ~size_t(15u);
    const size_t stage_cap = std::max(aligned_single, std::min(kTargetStagingBytes, max_ssbo));
    if (!ensureBuf(buf_staging, stage_cap, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemKind::Upload)) {
      return false;
    }

    // Transition all newly created buckets UNDEFINED -> TRANSFER_DST_OPTIMAL.
    if (!beginCmd()) return false;
    cmdImageArrayBarriers(cmd_buf, out_buckets.data(), out_buckets.size(),
                          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true);

    size_t stage_off = 0;
    struct PendingCopy {
      size_t slot;
      VkBufferImageCopy region;
    };
    std::vector<PendingCopy> pending_copies;
    pending_copies.reserve(64);

    auto flushStagingCopies = [&](bool final_batch) -> bool {
      if (!pending_copies.empty()) {
        flushBuf(buf_staging);
        for (const auto& pc : pending_copies) {
          vkCmdCopyBufferToImage(cmd_buf, buf_staging.buf, out_buckets[pc.slot].image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &pc.region);
        }
        pending_copies.clear();
      }
      if (final_batch) {
        cmdImageArrayBarriers(cmd_buf, out_buckets.data(), out_buckets.size(),
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
      }
      if (!submitAndWait()) return false;
      stage_off = 0;
      if (!final_batch) {
        if (!beginCmd()) return false;
      }
      return true;
    };

    uint8_t* stage_ptr = static_cast<uint8_t*>(buf_staging.mapped);
    for (size_t s = 0; s < pass_chunk_ids.size(); ++s) {
      const ImageChunk& ch = all_chunks[static_cast<size_t>(pass_chunk_ids[s])];
      const size_t img_bytes = static_cast<size_t>(ch.width) * static_cast<size_t>(ch.height);
      const size_t step_bytes = (img_bytes + 15u) & ~size_t(15u);

      for (uint32_t layer = 0; layer < static_cast<uint32_t>(ch.image_indices.size()); ++layer) {
        if (stage_off + step_bytes > buf_staging.capacity) {
          if (!flushStagingCopies(false)) return false;
        }
        const int img_idx = ch.image_indices[layer];
        std::memcpy(stage_ptr + stage_off, images[static_cast<size_t>(img_idx)].luma, img_bytes);

        VkBufferImageCopy region{};
        region.bufferOffset = static_cast<VkDeviceSize>(stage_off);
        region.bufferRowLength = 0u;
        region.bufferImageHeight = 0u;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, layer, 1u};
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {ch.width, ch.height, 1u};
        pending_copies.push_back({s, region});
        stage_off += step_bytes;
      }
    }

    return flushStagingCopies(true);
  }

  bool executeZnccPass(
      const std::vector<VkComputeHub::FullImageView>& images,
      const std::vector<ImageChunk>& all_chunks,
      const std::vector<int>& pass_chunk_ids,
      const std::vector<VkComputeHub::ZnccJob>& jobs,
      const std::vector<size_t>& pass_job_indices,
      std::vector<VkComputeHub::ZnccResult>& out_results) {
    std::vector<GpuImageArray> buckets;
    auto cleanupBuckets = [&]() {
      for (auto& b : buckets) freeImageArray(b);
      buckets.clear();
    };

    if (!uploadBuckets(images, all_chunks, pass_chunk_ids, buckets)) {
      cleanupBuckets();
      return false;
    }

    // Build per-image metadata SSBO for this pass.
    const size_t meta_bytes = images.size() * sizeof(GpuImageMeta);
    const size_t max_ssbo = std::min<size_t>(limits.maxStorageBufferRange, kMaxSafeSsboBytes);
    if (meta_bytes > max_ssbo ||
        !ensureBuf(buf_img_meta, meta_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload)) {
      cleanupBuckets();
      return false;
    }

    auto* meta_dst = static_cast<GpuImageMeta*>(buf_img_meta.mapped);
    for (size_t i = 0; i < images.size(); ++i) {
      meta_dst[i] = {0xFFFFFFFFu, 0u, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    for (size_t s = 0; s < pass_chunk_ids.size(); ++s) {
      const ImageChunk& ch = all_chunks[static_cast<size_t>(pass_chunk_ids[s])];
      const float wf = static_cast<float>(ch.width);
      const float hf = static_cast<float>(ch.height);
      const float inv_w = 1.0f / wf;
      const float inv_h = 1.0f / hf;
      const float max_x = wf - 1.0f;
      const float max_y = hf - 1.0f;
      for (uint32_t layer = 0; layer < static_cast<uint32_t>(ch.image_indices.size()); ++layer) {
        const int idx = ch.image_indices[layer];
        meta_dst[static_cast<size_t>(idx)] = {
            static_cast<uint32_t>(s), layer, wf, hf, inv_w, inv_h, max_x, max_y};
      }
    }
    flushBuf(buf_img_meta);

    // Sub-batch jobs to keep job + result SSBOs within safe limits.
    const size_t max_sub_bytes = std::min<size_t>(kMaxBatchOutBytes, max_ssbo);
    const size_t max_jobs_per_sub =
        std::max<size_t>(1u, max_sub_bytes / sizeof(GpuZnccJob));
    const uint32_t max_wg_x = std::min<uint32_t>(limits.maxComputeWorkGroupCount[0], 65535u);

    const size_t alloc_jobs = std::min(pass_job_indices.size(), max_jobs_per_sub);
    if (!ensureBuf(buf_zncc_jobs, alloc_jobs * sizeof(GpuZnccJob),
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
        !ensureBuf(buf_zncc_results, alloc_jobs * sizeof(VkComputeHub::ZnccResult),
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Readback)) {
      cleanupBuckets();
      return false;
    }

    // Update descriptor set once for this pass.
    VkDescriptorBufferInfo buf_infos[3] = {
        {buf_img_meta.buf, 0, VK_WHOLE_SIZE},
        {buf_zncc_jobs.buf, 0, VK_WHOLE_SIZE},
        {buf_zncc_results.buf, 0, VK_WHOLE_SIZE},
    };
    VkDescriptorImageInfo img_infos[kMaxZnccBuckets];
    for (uint32_t s = 0; s < kMaxZnccBuckets; ++s) {
      img_infos[s].sampler = linear_sampler;
      img_infos[s].imageView = (s < buckets.size()) ? buckets[s].view : dummy_img.view;
      img_infos[s].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    VkWriteDescriptorSet writes[3 + kMaxZnccBuckets];
    for (uint32_t i = 0; i < 3u; ++i) {
      writes[i] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[i].dstSet = zncc_ds;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &buf_infos[i];
    }
    for (uint32_t s = 0; s < kMaxZnccBuckets; ++s) {
      writes[3u + s] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[3u + s].dstSet = zncc_ds;
      writes[3u + s].dstBinding = 3u + s;
      writes[3u + s].descriptorCount = 1;
      writes[3u + s].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      writes[3u + s].pImageInfo = &img_infos[s];
    }
    vkUpdateDescriptorSets(device, 3u + kMaxZnccBuckets, writes, 0, nullptr);

    auto* job_dst = static_cast<GpuZnccJob*>(buf_zncc_jobs.mapped);
    const auto* res_src = static_cast<const VkComputeHub::ZnccResult*>(buf_zncc_results.mapped);

    for (size_t j0 = 0; j0 < pass_job_indices.size(); j0 += max_jobs_per_sub) {
      const size_t sub_n = std::min(max_jobs_per_sub, pass_job_indices.size() - j0);
      for (size_t k = 0; k < sub_n; ++k) {
        const VkComputeHub::ZnccJob& src = jobs[pass_job_indices[j0 + k]];
        job_dst[k] = {
            src.ref_img_idx, src.tgt_img_idx,
            src.ref_u, src.ref_v,
            src.tgt_u, src.tgt_v,
            src.a00, src.a01, src.a10, src.a11,
            src.max_shift_px, src.min_zncc, src.tpl_scale,
            0, 0, 0};
      }
      flushBuf(buf_zncc_jobs);

      if (!beginCmd()) {
        cleanupBuckets();
        return false;
      }
      vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, zncc_pipe);
      vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, zncc_pl,
                              0, 1, &zncc_ds, 0, nullptr);

      for (size_t off = 0; off < sub_n; off += max_wg_x) {
        const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(max_wg_x, sub_n - off));
        const ZnccPush pc{static_cast<uint32_t>(off), cnt, static_cast<uint32_t>(images.size())};
        vkCmdPushConstants(cmd_buf, zncc_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd_buf, cnt, 1u, 1u);
      }

      cmdComputeToHostBarrier(cmd_buf);

      if (!submitAndWait()) {
        cleanupBuckets();
        return false;
      }
      invalidateBuf(buf_zncc_results);

      for (size_t k = 0; k < sub_n; ++k) {
        out_results[pass_job_indices[j0 + k]] = res_src[k];
      }
    }

    cleanupBuckets();
    return true;
  }
};

VkComputeHub::VkComputeHub() : impl_(new Impl()) {}

VkComputeHub::~VkComputeHub() {
  if (impl_) {
    {
      std::scoped_lock lock(impl_->mtx, impl_->lk_mtx, impl_->laser_mtx);
      impl_->destroyLocked(true);
    }
    delete impl_;
    impl_ = nullptr;
  }
}

VkComputeHub& VkComputeHub::instance() {
  static VkComputeHub hub;
  return hub;
}

bool VkComputeHub::isAvailable() {
  impl_->ensureInitialized();
  return impl_->mnn64_ready || impl_->mnn128_ready || impl_->zncc_ready || impl_->stereo_ready;
}

bool VkComputeHub::isStereoAvailable() {
  impl_->ensureInitialized();
  return impl_->stereo_ready;
}

bool VkComputeHub::isPyrLkAvailable() {
  impl_->ensureInitialized();
  return impl_->stereo_ready && impl_->pyr_lk_ready;
}

bool VkComputeHub::buildVioPyramids(
    const cv::Mat& raw0,
    const cv::Mat& raw1,
    bool want_mono,
    int mono_max_level,
    int mono_lk_win,
    float mono_bilat_sigma_r,
    bool want_stereo,
    const StereoRectConfig& cfg,
    std::vector<cv::Mat>& out_mono_pyr,
    const std::function<void(std::vector<cv::Mat>&)>& on_mono_ready,
    std::vector<cv::Mat>& out_stereo_pyr0,
    std::vector<cv::Mat>& out_stereo_pyr1,
    bool eager_cam0,
    const std::atomic<bool>* cancel_flag) {
  if (!want_mono && !want_stereo) return false;
  if (raw0.empty() || raw0.type() != CV_8UC1 || raw0.cols < 64 || raw0.rows < 64) {
    return false;
  }
  const bool have_cam1 = want_stereo && !raw1.empty();
  if (want_stereo) {
    if (cfg.dst_w < 64 || cfg.dst_h < 64 ||
        !std::isfinite(cfg.rect_fx) || cfg.rect_fx <= 1.0f ||
        !std::isfinite(cfg.rect_fy) || cfg.rect_fy <= 1.0f ||
        !std::isfinite(cfg.cam0.fx_src) || cfg.cam0.fx_src <= 1.0f) {
      return false;
    }
    if (have_cam1 &&
        (raw1.type() != CV_8UC1 || raw1.cols < 64 || raw1.rows < 64 ||
         !std::isfinite(cfg.cam1.fx_src) || cfg.cam1.fx_src <= 1.0f)) {
      return false;
    }
  }

  if (!impl_->init_done.load(std::memory_order_acquire)) {
    std::lock_guard<std::timed_mutex> init_lk(impl_->mtx);
    impl_->ensureInitializedLocked();
  }
  if (!impl_->stereo_ready) return false;

  // Bounded wait (22 ms) + priority waiter signal so background `vio-loop` MNN64 (~1 ms) and
  // 1920x1440 ZNCC passes (~8-14 ms) never kick live 60 Hz VIO onto ~22 ms CPU pyramid fallback,
  // while still yielding cleanly if Offline BA owns the GPU for hundreds of milliseconds.
  struct PyrWaiterGuard {
    std::atomic<uint32_t>& cnt;
    bool active = true;
    explicit PyrWaiterGuard(std::atomic<uint32_t>& c) : cnt(c) {
      cnt.fetch_add(1u, std::memory_order_relaxed);
    }
    void release() {
      if (active) {
        active = false;
        cnt.fetch_sub(1u, std::memory_order_relaxed);
      }
    }
    ~PyrWaiterGuard() { release(); }
  } waiter_guard(impl_->vio_pyr_waiters);
  std::unique_lock<std::timed_mutex> lock(impl_->mtx, std::chrono::milliseconds(22));
  if (!lock.owns_lock()) {
    VKHUB_LOGE("buildVioPyramids FAILED: VkComputeHub::mtx timed out after 22ms");
    flightSetStatus("VIO_PYR", SubsysState::FAIL, "VkComputeHub::mtx timed out (>22ms)");
    flightLogRateLimited("vk_vio_pyr_mtx", FlightLevel::FAIL, "VIO_PYR", 5000,
                         "buildVioPyramids FAILED: VkComputeHub::mtx timed out after 22ms");
    return false;
  }
  if (!impl_->stereo_ready) {
    VKHUB_LOGE("buildVioPyramids FAILED: Vulkan stereo pipeline not ready");
    flightSetStatus("VIO_PYR", SubsysState::FAIL, "Vulkan stereo pyramid pipeline not ready");
    flightLogRateLimited("vk_vio_pyr_ready", FlightLevel::FAIL, "VIO_PYR", 5000,
                         "buildVioPyramids FAILED: Vulkan stereo pipeline not ready");
    return false;
  }
  flightLogRecovered("vk_vio_pyr_mtx", "VIO_PYR", "buildVioPyramids lock acquired cleanly");
  impl_->last_vio_pyr_ns.store(Impl::steadyNowNs(), std::memory_order_relaxed);

  const uint32_t max_dim = impl_->limits.maxImageDimension2D;
  if (static_cast<uint32_t>(raw0.cols) > max_dim || static_cast<uint32_t>(raw0.rows) > max_dim) {
    return false;
  }
  if (want_stereo &&
      (static_cast<uint32_t>(cfg.dst_w) > max_dim || static_cast<uint32_t>(cfg.dst_h) > max_dim)) {
    return false;
  }
  if (have_cam1 &&
      (static_cast<uint32_t>(raw1.cols) > max_dim || static_cast<uint32_t>(raw1.rows) > max_dim)) {
    return false;
  }

  int mono_lvl_w[5] = {}, mono_lvl_h[5] = {};
  uint32_t mono_stride_u32[5] = {}, mono_off_u32[5] = {};
  int mono_actual_max = 0;
  int mono_num_levels = 0;

  int st_lvl_w[5] = {}, st_lvl_h[5] = {};
  uint32_t st_stride_u32[5] = {}, cam0_off_u32[5] = {}, cam1_off_u32[5] = {};
  int st_actual_max = 0;
  int st_num_levels = 0;

  uint32_t cursor_u32 = 0u;
  if (want_mono) {
    const int req_mono = std::clamp(mono_max_level, 0, 4);
    mono_lvl_w[0] = raw0.cols;
    mono_lvl_h[0] = raw0.rows;
    mono_stride_u32[0] = (static_cast<uint32_t>(mono_lvl_w[0]) + 3u) / 4u;
    for (int l = 1; l <= req_mono; ++l) {
      const int nw = (mono_lvl_w[l - 1] + 1) / 2;
      const int nh = (mono_lvl_h[l - 1] + 1) / 2;
      if (nw < 4 || nh < 4) break;
      mono_lvl_w[l] = nw;
      mono_lvl_h[l] = nh;
      mono_stride_u32[l] = (static_cast<uint32_t>(nw) + 3u) / 4u;
      mono_actual_max = l;
    }
    mono_num_levels = mono_actual_max + 1;
    for (int l = 0; l < mono_num_levels; ++l) {
      mono_off_u32[l] = cursor_u32;
      cursor_u32 += (mono_stride_u32[l] * static_cast<uint32_t>(mono_lvl_h[l]) + 3u) & ~3u;
    }
  }

  uint32_t cam0_end_u32 = cursor_u32;
  if (want_stereo) {
    const int req_st = std::clamp(cfg.max_level, 0, 4);
    st_lvl_w[0] = cfg.dst_w;
    st_lvl_h[0] = cfg.dst_h;
    st_stride_u32[0] = (static_cast<uint32_t>(st_lvl_w[0]) + 3u) / 4u;
    for (int l = 1; l <= req_st; ++l) {
      const int nw = (st_lvl_w[l - 1] + 1) / 2;
      const int nh = (st_lvl_h[l - 1] + 1) / 2;
      if (nw < 4 || nh < 4) break;
      st_lvl_w[l] = nw;
      st_lvl_h[l] = nh;
      st_stride_u32[l] = (static_cast<uint32_t>(nw) + 3u) / 4u;
      st_actual_max = l;
    }
    st_num_levels = st_actual_max + 1;
    for (int l = 0; l < st_num_levels; ++l) {
      cam0_off_u32[l] = cursor_u32;
      cursor_u32 += (st_stride_u32[l] * static_cast<uint32_t>(st_lvl_h[l]) + 3u) & ~3u;
    }
    cam0_end_u32 = cursor_u32;
    if (have_cam1) {
      for (int l = 0; l < st_num_levels; ++l) {
        cam1_off_u32[l] = cursor_u32;
        cursor_u32 += (st_stride_u32[l] * static_cast<uint32_t>(st_lvl_h[l]) + 3u) & ~3u;
      }
    }
  }

  const size_t pyr_bytes = static_cast<size_t>(cursor_u32) * 4u;
  const size_t max_ssbo = std::min<size_t>(impl_->limits.maxStorageBufferRange, kMaxSafeSsboBytes);
  if (pyr_bytes == 0u || pyr_bytes > max_ssbo) return false;

  uint32_t q8_stride_u32[2] = {0u, 0u};
  uint32_t q8_off_u32[2] = {0u, 0u};
  uint32_t q8_total_u32 = 0u;
  if (want_stereo) {
    q8_stride_u32[0] = (((static_cast<uint32_t>(raw0.cols) + 1u) / 2u) + 3u) & ~3u;
    q8_off_u32[0] = 0u;
    q8_total_u32 += (q8_stride_u32[0] * static_cast<uint32_t>(raw0.rows) + 3u) & ~3u;

    if (have_cam1) {
      q8_stride_u32[1] = (((static_cast<uint32_t>(raw1.cols) + 1u) / 2u) + 3u) & ~3u;
      q8_off_u32[1] = q8_total_u32;
      q8_total_u32 += (q8_stride_u32[1] * static_cast<uint32_t>(raw1.rows) + 3u) & ~3u;
    }
  }
  const size_t q8_bytes = static_cast<size_t>(q8_total_u32) * 4u;
  if (q8_bytes > max_ssbo) return false;

  const size_t raw0_bytes = static_cast<size_t>(raw0.cols) * static_cast<size_t>(raw0.rows);
  const size_t off1_bytes = have_cam1 ? ((raw0_bytes + 15u) & ~size_t(15u)) : 0u;
  const size_t raw1_bytes = have_cam1 ? (static_cast<size_t>(raw1.cols) * static_cast<size_t>(raw1.rows)) : 0u;
  const size_t stage_bytes = have_cam1 ? (off1_bytes + raw1_bytes) : raw0_bytes;

  if (!impl_->ensureBuf(impl_->buf_stereo_stage, stage_bytes,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
      !impl_->ensureBuf(impl_->buf_bilat_q8, std::max<size_t>(256u, q8_bytes),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::DeviceLocal) ||
      !impl_->ensureBuf(impl_->buf_stereo_pyr, pyr_bytes,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Readback)) {
    return false;
  }

  auto copyMatToPtr = [](const cv::Mat& m, uint8_t* dst) {
    const size_t w = static_cast<size_t>(m.cols);
    const size_t h = static_cast<size_t>(m.rows);
    if (m.isContinuous()) {
      std::memcpy(dst, m.data, w * h);
    } else {
      for (int r = 0; r < m.rows; ++r) {
        std::memcpy(dst + static_cast<size_t>(r) * w, m.ptr<uint8_t>(r), w);
      }
    }
  };
  uint8_t* stage_ptr = static_cast<uint8_t*>(impl_->buf_stereo_stage.mapped);

  const uint64_t cur_stage_gen = impl_->buf_stereo_stage.gen;
  const uint64_t cur_pyr_gen = impl_->buf_stereo_pyr.gen;
  const uint64_t cur_q8_gen = impl_->buf_bilat_q8.gen;
  const bool bilat_changed =
      (cur_pyr_gen == 0u || impl_->bound_bilat_pyr_gen != cur_pyr_gen) ||
      (cur_q8_gen == 0u || impl_->bound_bilat_q8_gen != cur_q8_gen) ||
      (cur_stage_gen == 0u || impl_->bound_bilat_stage_gen != cur_stage_gen);
  const bool rect_changed = want_stereo && (
      (cur_pyr_gen == 0u || impl_->bound_rect_pyr_gen != cur_pyr_gen) ||
      (cur_q8_gen == 0u || impl_->bound_rect_q8_gen != cur_q8_gen));
  const bool pyrd_changed = (cur_pyr_gen == 0u || impl_->bound_pyr_down_gen != cur_pyr_gen);

  if (bilat_changed || rect_changed || pyrd_changed) {
    VkDescriptorBufferInfo pyr_binfo{impl_->buf_stereo_pyr.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo q8_binfo{impl_->buf_bilat_q8.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo stage_binfo{impl_->buf_stereo_stage.buf, 0, VK_WHOLE_SIZE};

    VkWriteDescriptorSet writes[6];
    uint32_t wcnt = 0u;
    if (bilat_changed) {
      writes[wcnt] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[wcnt].dstSet = impl_->bilat_ds;
      writes[wcnt].dstBinding = 0u;
      writes[wcnt].descriptorCount = 1u;
      writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[wcnt].pBufferInfo = &pyr_binfo;
      ++wcnt;

      writes[wcnt] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[wcnt].dstSet = impl_->bilat_ds;
      writes[wcnt].dstBinding = 1u;
      writes[wcnt].descriptorCount = 1u;
      writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[wcnt].pBufferInfo = &q8_binfo;
      ++wcnt;

      writes[wcnt] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[wcnt].dstSet = impl_->bilat_ds;
      writes[wcnt].dstBinding = 2u;
      writes[wcnt].descriptorCount = 1u;
      writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[wcnt].pBufferInfo = &stage_binfo;
      ++wcnt;

      impl_->bound_bilat_pyr_gen = cur_pyr_gen;
      impl_->bound_bilat_q8_gen = cur_q8_gen;
      impl_->bound_bilat_stage_gen = cur_stage_gen;
    }
    if (rect_changed) {
      writes[wcnt] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[wcnt].dstSet = impl_->stereo_rect_ds;
      writes[wcnt].dstBinding = 0u;
      writes[wcnt].descriptorCount = 1u;
      writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[wcnt].pBufferInfo = &pyr_binfo;
      ++wcnt;

      writes[wcnt] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[wcnt].dstSet = impl_->stereo_rect_ds;
      writes[wcnt].dstBinding = 1u;
      writes[wcnt].descriptorCount = 1u;
      writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[wcnt].pBufferInfo = &q8_binfo;
      ++wcnt;

      impl_->bound_rect_pyr_gen = cur_pyr_gen;
      impl_->bound_rect_q8_gen = cur_q8_gen;
    }
    if (pyrd_changed) {
      writes[wcnt] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[wcnt].dstSet = impl_->pyr_down_ds;
      writes[wcnt].dstBinding = 0u;
      writes[wcnt].descriptorCount = 1u;
      writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[wcnt].pBufferInfo = &pyr_binfo;
      ++wcnt;
      impl_->bound_pyr_down_gen = cur_pyr_gen;
    }
    if (wcnt > 0u) {
      vkUpdateDescriptorSets(impl_->device, wcnt, writes, 0, nullptr);
    }
  }

  auto makeRectPush = [&](const StereoRectCameraParams& c, int src_w, int src_h,
                          uint32_t q8_stride, uint32_t q8_off, uint32_t out_off) {
    StereoRectPush pc{};
    pc.dst_w = static_cast<uint32_t>(cfg.dst_w);
    pc.dst_h = static_cast<uint32_t>(cfg.dst_h);
    pc.dst_stride_u32 = st_stride_u32[0];
    pc.dst_offset_u32 = out_off;
    pc.src_w = static_cast<uint32_t>(src_w);
    pc.src_h = static_cast<uint32_t>(src_h);
    pc.q8_stride_u32 = q8_stride;
    pc.q8_offset_u32 = q8_off;
    pc.inv_rect_fx = 1.0f / cfg.rect_fx;
    pc.inv_rect_fy = 1.0f / cfg.rect_fy;
    pc.rect_cx = cfg.rect_cx;
    pc.rect_cy = cfg.rect_cy;
    pc.fx_src = c.fx_src;
    pc.fy_src = c.fy_src;
    pc.cx_src = c.cx_src;
    pc.cy_src = c.cy_src;
    pc.k1 = c.k1;
    pc.k2 = c.k2;
    pc.p1 = c.p1;
    pc.p2 = c.p2;
    pc.r00 = c.R_c_from_r[0]; pc.r01 = c.R_c_from_r[1]; pc.r02 = c.R_c_from_r[2];
    pc.r10 = c.R_c_from_r[3]; pc.r11 = c.R_c_from_r[4]; pc.r12 = c.R_c_from_r[5];
    pc.r20 = c.R_c_from_r[6]; pc.r21 = c.R_c_from_r[7]; pc.r22 = c.R_c_from_r[8];
    pc.photo_gain = c.photo_gain;
    pc.photo_offset = c.photo_offset;
    pc.flags_bilat = packStereoFlags(c.apply_photo, false, 0.0f);
    return pc;
  };

  // Fast 2-pass pipelined stereo0 -> stereo1 mode (`!want_mono && want_stereo && have_cam1 && eager_cam0`):
  // Pass 1 builds ONLY `stereo0` (cam0 rectified, 4.1 MB) while overlapping `raw1` CPU staging on CPU,
  // and immediately wakes `PRIME` via `on_mono_ready(stereo0)` (~4.5 ms) so temporal KLT + PoseLib run
  // concurrently with Pass 2 (`stereo1` cam1 rectified, 4.1 MB) on Adreno 740.
  if (!want_mono && want_stereo && have_cam1 && eager_cam0 && on_mono_ready) {
    copyMatToPtr(raw0, stage_ptr);
    impl_->flushBufRange(impl_->buf_stereo_stage, 0u, raw0_bytes);

    if (!impl_->beginCmd()) return false;

    const uint32_t raw0_words = (static_cast<uint32_t>(raw0.cols) + 3u) / 4u;
    const uint32_t b0_gx = (raw0_words + 15u) / 16u;
    const uint32_t b0_gy = (static_cast<uint32_t>(raw0.rows) + 7u) / 8u;
    BilatQ8Push bp0{};
    bp0.src_w = static_cast<uint32_t>(raw0.cols);
    bp0.src_h = static_cast<uint32_t>(raw0.rows);
    bp0.q8_stride_u32 = q8_stride_u32[0];
    bp0.q8_offset_u32 = q8_off_u32[0];
    bp0.flags = packBilatFlags(false, true, cfg.cam0.bilat_sigma_r);
    bp0.src_offset_bytes = 0u;
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->bilat_pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->bilat_pl,
                            0u, 1u, &impl_->bilat_ds, 0u, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->bilat_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(bp0), &bp0);
    vkCmdDispatch(impl_->cmd_buf, b0_gx, b0_gy, 1u);

    impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);

    const uint32_t rect_gx = (st_stride_u32[0] + 15u) / 16u;
    const uint32_t rect_gy = (static_cast<uint32_t>(cfg.dst_h) + 7u) / 8u;
    const StereoRectPush pc0 = makeRectPush(
        cfg.cam0, raw0.cols, raw0.rows, q8_stride_u32[0], q8_off_u32[0], cam0_off_u32[0]);
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->stereo_rect_pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->stereo_rect_pl,
                            0u, 1u, &impl_->stereo_rect_ds, 0u, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->stereo_rect_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(pc0), &pc0);
    vkCmdDispatch(impl_->cmd_buf, rect_gx, rect_gy, 1u);

    if (st_actual_max > 0) {
      vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_down_pipe);
      vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_down_pl,
                              0u, 1u, &impl_->pyr_down_ds, 0u, nullptr);
      for (int l = 1; l <= st_actual_max; ++l) {
        impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);
        const uint32_t pyr_gx = (static_cast<uint32_t>(st_lvl_w[l]) + 31u) / 32u;
        const uint32_t pyr_gy = (static_cast<uint32_t>(st_lvl_h[l]) + 7u) / 8u;
        const PyrDownPush pd0{
            static_cast<uint32_t>(st_lvl_w[l - 1]), static_cast<uint32_t>(st_lvl_h[l - 1]),
            st_stride_u32[l - 1], cam0_off_u32[l - 1],
            static_cast<uint32_t>(st_lvl_w[l]), static_cast<uint32_t>(st_lvl_h[l]),
            st_stride_u32[l], cam0_off_u32[l],
        };
        vkCmdPushConstants(impl_->cmd_buf, impl_->pyr_down_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(pd0), &pd0);
        vkCmdDispatch(impl_->cmd_buf, pyr_gx, pyr_gy, 1u);
      }
    }

    impl_->cmdComputeToHostBarrier(impl_->cmd_buf);

    if (!impl_->submitAsync()) return false;

    // Overlap `raw1` CPU staging + flush while Adreno 740 executes Pass 1 (`stereo0`).
    copyMatToPtr(raw1, stage_ptr + off1_bytes);
    impl_->flushBufRange(impl_->buf_stereo_stage, off1_bytes, raw1_bytes);

    if (!impl_->waitFence()) return false;

    const size_t cam0_pyr_bytes = static_cast<size_t>(cam0_end_u32) * 4u;
    impl_->invalidateBufRange(impl_->buf_stereo_pyr, 0u, cam0_pyr_bytes);

    // Copy Pass 1 readback out of mapped GPU buffer into thread-local scratch (~0.12 ms) so we
    // can submit Pass 2 immediately (overlapping Adreno GPU Pass 2 with stereo0 CPU NEON unpack)
    // and unlock `impl_->mtx` BEFORE stereo1 CPU NEON Scharr unpacking!
    thread_local std::vector<uint8_t> pyr_readback_scratch;
    if (pyr_readback_scratch.size() < pyr_bytes) {
      pyr_readback_scratch.resize(pyr_bytes);
    }
    const auto* gpu_pyr_ptr = static_cast<const uint8_t*>(impl_->buf_stereo_pyr.mapped);
    std::memcpy(pyr_readback_scratch.data(), gpu_pyr_ptr, cam0_pyr_bytes);

    const int st_win = std::clamp(cfg.lk_win_size, 5, 41);
    const bool cancelled_after_p1 = (cancel_flag && cancel_flag->load(std::memory_order_acquire));
    if (cancelled_after_p1) {
      lock.unlock();
      waiter_guard.release();
      if (!ParallelPyrBuilder::instance().buildFromGpuPacked(
              pyr_readback_scratch.data(), cam0_off_u32, st_stride_u32,
              st_lvl_w, st_lvl_h, st_num_levels, st_win, out_stereo_pyr0)) {
        return false;
      }
      {
        std::vector<cv::Mat> mono_alias = out_stereo_pyr0;
        on_mono_ready(mono_alias);
      }
      out_stereo_pyr1.clear();
      return true;
    }

    // Pass 2: Launch `stereo1` (cam1 rectified) asynchronously on GPU right away so it overlaps
    // `stereo0` CPU NEON Scharr unpacking + `on_mono_ready` wakeup!
    if (!impl_->beginCmd()) return false;

    const uint32_t raw1_words = (static_cast<uint32_t>(raw1.cols) + 3u) / 4u;
    const uint32_t b1_gx = (raw1_words + 15u) / 16u;
    const uint32_t b1_gy = (static_cast<uint32_t>(raw1.rows) + 7u) / 8u;
    BilatQ8Push bp1{};
    bp1.src_w = static_cast<uint32_t>(raw1.cols);
    bp1.src_h = static_cast<uint32_t>(raw1.rows);
    bp1.q8_stride_u32 = q8_stride_u32[1];
    bp1.q8_offset_u32 = q8_off_u32[1];
    bp1.flags = packBilatFlags(false, true, cfg.cam1.bilat_sigma_r);
    bp1.src_offset_bytes = static_cast<uint32_t>(off1_bytes);
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->bilat_pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->bilat_pl,
                            0u, 1u, &impl_->bilat_ds, 0u, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->bilat_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(bp1), &bp1);
    vkCmdDispatch(impl_->cmd_buf, b1_gx, b1_gy, 1u);

    impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);

    const StereoRectPush pc1 = makeRectPush(
        cfg.cam1, raw1.cols, raw1.rows, q8_stride_u32[1], q8_off_u32[1], cam1_off_u32[0]);
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->stereo_rect_pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->stereo_rect_pl,
                            0u, 1u, &impl_->stereo_rect_ds, 0u, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->stereo_rect_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(pc1), &pc1);
    vkCmdDispatch(impl_->cmd_buf, rect_gx, rect_gy, 1u);

    if (st_actual_max > 0) {
      vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_down_pipe);
      vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_down_pl,
                              0u, 1u, &impl_->pyr_down_ds, 0u, nullptr);
      for (int l = 1; l <= st_actual_max; ++l) {
        impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);
        const uint32_t pyr_gx = (static_cast<uint32_t>(st_lvl_w[l]) + 31u) / 32u;
        const uint32_t pyr_gy = (static_cast<uint32_t>(st_lvl_h[l]) + 7u) / 8u;
        const PyrDownPush pd1{
            static_cast<uint32_t>(st_lvl_w[l - 1]), static_cast<uint32_t>(st_lvl_h[l - 1]),
            st_stride_u32[l - 1], cam1_off_u32[l - 1],
            static_cast<uint32_t>(st_lvl_w[l]), static_cast<uint32_t>(st_lvl_h[l]),
            st_stride_u32[l], cam1_off_u32[l],
        };
        vkCmdPushConstants(impl_->cmd_buf, impl_->pyr_down_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(pd1), &pd1);
        vkCmdDispatch(impl_->cmd_buf, pyr_gx, pyr_gy, 1u);
      }
    }

    impl_->cmdComputeToHostBarrier(impl_->cmd_buf);

    if (!impl_->submitAsync()) return false;

    // Unpack `stereo0` from local scratch & wake `PRIME` while Adreno executes Pass 2!
    if (!ParallelPyrBuilder::instance().buildFromGpuPacked(
            pyr_readback_scratch.data(), cam0_off_u32, st_stride_u32,
            st_lvl_w, st_lvl_h, st_num_levels, st_win, out_stereo_pyr0)) {
      impl_->waitFence();
      return false;
    }
    {
      std::vector<cv::Mat> mono_alias = out_stereo_pyr0;
      on_mono_ready(mono_alias);
    }

    if (!impl_->waitFence()) return false;
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      lock.unlock();
      waiter_guard.release();
      out_stereo_pyr1.clear();
      return true;
    }
    impl_->invalidateBufRange(impl_->buf_stereo_pyr, cam0_pyr_bytes, pyr_bytes - cam0_pyr_bytes);
    std::memcpy(pyr_readback_scratch.data() + cam0_pyr_bytes,
                gpu_pyr_ptr + cam0_pyr_bytes,
                pyr_bytes - cam0_pyr_bytes);
    // Unlock `impl_->mtx` BEFORE CPU NEON Scharr unpacking of `stereo1` so other GPU lanes never stall!
    lock.unlock();
    waiter_guard.release();

    return ParallelPyrBuilder::instance().buildFromGpuPacked(
        pyr_readback_scratch.data(), cam1_off_u32, st_stride_u32,
        st_lvl_w, st_lvl_h, st_num_levels, st_win, out_stereo_pyr1);
  }

  copyMatToPtr(raw0, stage_ptr);
  if (have_cam1) {
    copyMatToPtr(raw1, stage_ptr + off1_bytes);
  }
  impl_->flushBufRange(impl_->buf_stereo_stage, 0u, stage_bytes);

  if (!impl_->beginCmd()) return false;

  // Stage 1: Vulkan 1.3 direct-SSBO shared-memory 3x3 bilateral filter ONCE per camera.
  vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->bilat_pipe);
  vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->bilat_pl,
                          0u, 1u, &impl_->bilat_ds, 0u, nullptr);
  const uint32_t raw0_words = (static_cast<uint32_t>(raw0.cols) + 3u) / 4u;
  const uint32_t b0_gx = (raw0_words + 15u) / 16u;
  const uint32_t b0_gy = (static_cast<uint32_t>(raw0.rows) + 7u) / 8u;
  const bool same_cam0_sigma =
      !want_mono || !want_stereo || (std::fabs(mono_bilat_sigma_r - cfg.cam0.bilat_sigma_r) <= 1e-3f);
  if (want_mono || want_stereo) {
    if (same_cam0_sigma) {
      BilatQ8Push bp0{};
      bp0.src_w = static_cast<uint32_t>(raw0.cols);
      bp0.src_h = static_cast<uint32_t>(raw0.rows);
      bp0.mono_stride_u32 = want_mono ? mono_stride_u32[0] : 0u;
      bp0.mono_offset_u32 = want_mono ? mono_off_u32[0] : 0u;
      bp0.q8_stride_u32 = want_stereo ? q8_stride_u32[0] : 0u;
      bp0.q8_offset_u32 = want_stereo ? q8_off_u32[0] : 0u;
      bp0.flags = packBilatFlags(
          want_mono, want_stereo, want_mono ? mono_bilat_sigma_r : cfg.cam0.bilat_sigma_r);
      bp0.src_offset_bytes = 0u;
      vkCmdPushConstants(impl_->cmd_buf, impl_->bilat_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                         0u, sizeof(bp0), &bp0);
      vkCmdDispatch(impl_->cmd_buf, b0_gx, b0_gy, 1u);
    } else {
      BilatQ8Push bpm{};
      bpm.src_w = static_cast<uint32_t>(raw0.cols);
      bpm.src_h = static_cast<uint32_t>(raw0.rows);
      bpm.mono_stride_u32 = mono_stride_u32[0];
      bpm.mono_offset_u32 = mono_off_u32[0];
      bpm.flags = packBilatFlags(true, false, mono_bilat_sigma_r);
      bpm.src_offset_bytes = 0u;
      vkCmdPushConstants(impl_->cmd_buf, impl_->bilat_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                         0u, sizeof(bpm), &bpm);
      vkCmdDispatch(impl_->cmd_buf, b0_gx, b0_gy, 1u);

      BilatQ8Push bpc0{};
      bpc0.src_w = static_cast<uint32_t>(raw0.cols);
      bpc0.src_h = static_cast<uint32_t>(raw0.rows);
      bpc0.q8_stride_u32 = q8_stride_u32[0];
      bpc0.q8_offset_u32 = q8_off_u32[0];
      bpc0.flags = packBilatFlags(false, true, cfg.cam0.bilat_sigma_r);
      bpc0.src_offset_bytes = 0u;
      vkCmdPushConstants(impl_->cmd_buf, impl_->bilat_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                         0u, sizeof(bpc0), &bpc0);
      vkCmdDispatch(impl_->cmd_buf, b0_gx, b0_gy, 1u);
    }
  }

  if (want_stereo) {
    if (have_cam1) {
      const uint32_t raw1_words = (static_cast<uint32_t>(raw1.cols) + 3u) / 4u;
      const uint32_t b1_gx = (raw1_words + 15u) / 16u;
      const uint32_t b1_gy = (static_cast<uint32_t>(raw1.rows) + 7u) / 8u;
      BilatQ8Push bp1{};
      bp1.src_w = static_cast<uint32_t>(raw1.cols);
      bp1.src_h = static_cast<uint32_t>(raw1.rows);
      bp1.q8_stride_u32 = q8_stride_u32[1];
      bp1.q8_offset_u32 = q8_off_u32[1];
      bp1.flags = packBilatFlags(false, true, cfg.cam1.bilat_sigma_r);
      bp1.src_offset_bytes = static_cast<uint32_t>(off1_bytes);
      vkCmdPushConstants(impl_->cmd_buf, impl_->bilat_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                         0u, sizeof(bp1), &bp1);
      vkCmdDispatch(impl_->cmd_buf, b1_gx, b1_gy, 1u);
    }

    impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);

    // Stage 2: Exact FP32 Brown-Conrady undistort+rectify + native uint16 Q8.8 2x2 bilinear.
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->stereo_rect_pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->stereo_rect_pl,
                            0u, 1u, &impl_->stereo_rect_ds, 0u, nullptr);
    const uint32_t rect_gx = (st_stride_u32[0] + 15u) / 16u;
    const uint32_t rect_gy = (static_cast<uint32_t>(cfg.dst_h) + 7u) / 8u;

    const StereoRectPush pc0 = makeRectPush(
        cfg.cam0, raw0.cols, raw0.rows, q8_stride_u32[0], q8_off_u32[0], cam0_off_u32[0]);
    vkCmdPushConstants(impl_->cmd_buf, impl_->stereo_rect_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(pc0), &pc0);
    vkCmdDispatch(impl_->cmd_buf, rect_gx, rect_gy, 1u);

    if (have_cam1) {
      const StereoRectPush pc1 = makeRectPush(
          cfg.cam1, raw1.cols, raw1.rows, q8_stride_u32[1], q8_off_u32[1], cam1_off_u32[0]);
      vkCmdPushConstants(impl_->cmd_buf, impl_->stereo_rect_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                         0u, sizeof(pc1), &pc1);
      vkCmdDispatch(impl_->cmd_buf, rect_gx, rect_gy, 1u);
    }
  }

  const int max_any_level = std::max(want_mono ? mono_actual_max : 0, want_stereo ? st_actual_max : 0);
  if (max_any_level > 0) {
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_down_pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_down_pl,
                            0u, 1u, &impl_->pyr_down_ds, 0u, nullptr);
    for (int l = 1; l <= max_any_level; ++l) {
      impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);

      if (want_mono && l <= mono_actual_max) {
        const uint32_t pyr_gx = (static_cast<uint32_t>(mono_lvl_w[l]) + 31u) / 32u;
        const uint32_t pyr_gy = (static_cast<uint32_t>(mono_lvl_h[l]) + 7u) / 8u;
        const PyrDownPush pdm{
            static_cast<uint32_t>(mono_lvl_w[l - 1]), static_cast<uint32_t>(mono_lvl_h[l - 1]),
            mono_stride_u32[l - 1], mono_off_u32[l - 1],
            static_cast<uint32_t>(mono_lvl_w[l]), static_cast<uint32_t>(mono_lvl_h[l]),
            mono_stride_u32[l], mono_off_u32[l],
        };
        vkCmdPushConstants(impl_->cmd_buf, impl_->pyr_down_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(pdm), &pdm);
        vkCmdDispatch(impl_->cmd_buf, pyr_gx, pyr_gy, 1u);
      }

      if (want_stereo && l <= st_actual_max) {
        const uint32_t pyr_gx = (static_cast<uint32_t>(st_lvl_w[l]) + 31u) / 32u;
        const uint32_t pyr_gy = (static_cast<uint32_t>(st_lvl_h[l]) + 7u) / 8u;
        const PyrDownPush pd0{
            static_cast<uint32_t>(st_lvl_w[l - 1]), static_cast<uint32_t>(st_lvl_h[l - 1]),
            st_stride_u32[l - 1], cam0_off_u32[l - 1],
            static_cast<uint32_t>(st_lvl_w[l]), static_cast<uint32_t>(st_lvl_h[l]),
            st_stride_u32[l], cam0_off_u32[l],
        };
        vkCmdPushConstants(impl_->cmd_buf, impl_->pyr_down_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(pd0), &pd0);
        vkCmdDispatch(impl_->cmd_buf, pyr_gx, pyr_gy, 1u);

        if (have_cam1) {
          const PyrDownPush pd1{
              static_cast<uint32_t>(st_lvl_w[l - 1]), static_cast<uint32_t>(st_lvl_h[l - 1]),
              st_stride_u32[l - 1], cam1_off_u32[l - 1],
              static_cast<uint32_t>(st_lvl_w[l]), static_cast<uint32_t>(st_lvl_h[l]),
              st_stride_u32[l], cam1_off_u32[l],
          };
          vkCmdPushConstants(impl_->cmd_buf, impl_->pyr_down_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                             0u, sizeof(pd1), &pd1);
          vkCmdDispatch(impl_->cmd_buf, pyr_gx, pyr_gy, 1u);
        }
      }
    }
  }

  impl_->cmdComputeToHostBarrier(impl_->cmd_buf);

  if (!impl_->submitAndWait()) return false;

  // Copy GPU readback into thread-local scratch (~0.25 ms at LPDDR5X speed) and IMMEDIATELY
  // release `impl_->mtx` BEFORE running CPU NEON Scharr unpacking or `on_mono_ready(...)`,
  // eliminating `VkComputeHub::mtx timed out (>22ms)` contention stalls!
  impl_->invalidateBufRange(impl_->buf_stereo_pyr, 0u, pyr_bytes);
  thread_local std::vector<uint8_t> pyr_readback_scratch;
  if (pyr_readback_scratch.size() < pyr_bytes) {
    pyr_readback_scratch.resize(pyr_bytes);
  }
  std::memcpy(pyr_readback_scratch.data(), impl_->buf_stereo_pyr.mapped, pyr_bytes);
  lock.unlock();
  waiter_guard.release();

  const uint8_t* pyr_bytes_ptr = pyr_readback_scratch.data();
  bool ok = true;
  if (want_mono && want_stereo && have_cam1) {
    const int m_win = std::clamp(mono_lk_win, 5, 41);
    const int st_win = std::clamp(cfg.lk_win_size, 5, 41);
    ok = ParallelPyrBuilder::instance().buildMonoAndStereoFromGpuPacked(
        pyr_bytes_ptr,
        mono_off_u32, mono_stride_u32, mono_lvl_w, mono_lvl_h, mono_num_levels, m_win, out_mono_pyr,
        cam0_off_u32, cam1_off_u32, st_stride_u32, st_lvl_w, st_lvl_h, st_num_levels, st_win,
        out_stereo_pyr0, out_stereo_pyr1);
    if (ok && on_mono_ready) {
      on_mono_ready(out_mono_pyr);
    }
  } else if (!want_mono && want_stereo && have_cam1) {
    const int st_win = std::clamp(cfg.lk_win_size, 5, 41);
    if (on_mono_ready) {
      // Single-submit eager-stereo0 unpack (already unlocked from `impl_->mtx`!).
      ok = ParallelPyrBuilder::instance().buildFromGpuPacked(
          pyr_bytes_ptr, cam0_off_u32, st_stride_u32,
          st_lvl_w, st_lvl_h, st_num_levels, st_win, out_stereo_pyr0);
      if (ok) {
        std::vector<cv::Mat> mono_alias = out_stereo_pyr0;
        on_mono_ready(mono_alias);
      }
      if (ok && !(cancel_flag && cancel_flag->load(std::memory_order_acquire))) {
        ok = ParallelPyrBuilder::instance().buildFromGpuPacked(
            pyr_bytes_ptr, cam1_off_u32, st_stride_u32,
            st_lvl_w, st_lvl_h, st_num_levels, st_win, out_stereo_pyr1);
      } else if (ok) {
        out_stereo_pyr1.clear();
      }
    } else {
      ok = ParallelPyrBuilder::instance().buildStereoFromGpuPacked(
          pyr_bytes_ptr, cam0_off_u32, cam1_off_u32, st_stride_u32,
          st_lvl_w, st_lvl_h, st_num_levels, st_win, out_stereo_pyr0, out_stereo_pyr1);
      if (ok && on_mono_ready) {
        std::vector<cv::Mat> mono_alias = out_stereo_pyr0;
        on_mono_ready(mono_alias);
      }
    }
  } else if (!want_mono && want_stereo) {
    out_stereo_pyr1.clear();
    const int st_win = std::clamp(cfg.lk_win_size, 5, 41);
    ok = ParallelPyrBuilder::instance().buildFromGpuPacked(
        pyr_bytes_ptr, cam0_off_u32, st_stride_u32,
        st_lvl_w, st_lvl_h, st_num_levels, st_win, out_stereo_pyr0);
    if (ok && on_mono_ready) {
      std::vector<cv::Mat> mono_alias = out_stereo_pyr0;
      on_mono_ready(mono_alias);
    }
  } else if (want_mono) {
    const int m_win = std::clamp(mono_lk_win, 5, 41);
    ok = ParallelPyrBuilder::instance().buildFromGpuPacked(
        pyr_bytes_ptr, mono_off_u32, mono_stride_u32,
        mono_lvl_w, mono_lvl_h, mono_num_levels, m_win, out_mono_pyr);
    if (ok && on_mono_ready) {
      on_mono_ready(out_mono_pyr);
    }
  }
  return ok;
}

bool VkComputeHub::buildVioPyramidsGpu(
    const cv::Mat& raw0,
    const cv::Mat& raw1,
    bool want_mono,
    int mono_max_level,
    float mono_bilat_sigma_r,
    bool want_stereo,
    const StereoRectConfig& cfg,
    GpuPyrPtr& out_mono_pyr,
    const std::function<void(GpuPyrPtr)>& on_mono_ready,
    GpuPyrPtr& out_stereo_pyr0,
    GpuPyrPtr& out_stereo_pyr1,
    bool eager_cam0,
    const std::atomic<bool>* cancel_flag) {
  out_mono_pyr.reset();
  out_stereo_pyr0.reset();
  out_stereo_pyr1.reset();
  if ((!want_mono && !want_stereo) || raw0.empty() || raw0.type() != CV_8UC1 ||
      raw0.cols <= 0 || raw0.rows <= 0) {
    return false;
  }
  const bool have_cam1 =
      want_stereo && !raw1.empty() && raw1.type() == CV_8UC1 && raw1.cols > 0 && raw1.rows > 0;
  if (want_stereo && (cfg.dst_w <= 0 || cfg.dst_h <= 0 || cfg.rect_fx <= 0.0f || cfg.rect_fy <= 0.0f)) {
    return false;
  }

  impl_->ensureInitialized();
  if (!impl_->stereo_ready || !impl_->pyr_lk_ready) return false;

  struct VioPyrWaiterGuard {
    std::atomic<uint32_t>& w;
    bool active = true;
    explicit VioPyrWaiterGuard(std::atomic<uint32_t>& counter) : w(counter) {
      w.fetch_add(1u, std::memory_order_acq_rel);
    }
    void release() {
      if (active) {
        w.fetch_sub(1u, std::memory_order_acq_rel);
        active = false;
      }
    }
    ~VioPyrWaiterGuard() { release(); }
  } waiter_guard(impl_->vio_pyr_waiters);

  std::unique_lock<std::timed_mutex> lock(impl_->mtx, std::defer_lock);
  if (!lock.try_lock_for(std::chrono::milliseconds(22))) {
    VKHUB_LOGE("buildVioPyramidsGpu FAILED: VkComputeHub::mtx timed out after 22ms");
    flightLogRateLimited("vk_vio_pyr_mtx", FlightLevel::FAIL, "VIO_PYR", 5000,
                         "buildVioPyramidsGpu FAILED: VkComputeHub::mtx timed out after 22ms");
    return false;
  }
  if (!impl_->stereo_ready || !impl_->pyr_lk_ready) {
    return false;
  }
  flightLogRecovered("vk_vio_pyr_mtx", "VIO_PYR", "buildVioPyramidsGpu lock acquired cleanly");
  impl_->last_vio_pyr_ns.store(Impl::steadyNowNs(), std::memory_order_relaxed);

  const uint32_t max_dim = impl_->limits.maxImageDimension2D;
  if (static_cast<uint32_t>(raw0.cols) > max_dim || static_cast<uint32_t>(raw0.rows) > max_dim) {
    return false;
  }
  if (want_stereo &&
      (static_cast<uint32_t>(cfg.dst_w) > max_dim || static_cast<uint32_t>(cfg.dst_h) > max_dim)) {
    return false;
  }
  if (have_cam1 &&
      (static_cast<uint32_t>(raw1.cols) > max_dim || static_cast<uint32_t>(raw1.rows) > max_dim)) {
    return false;
  }

  int mono_lvl_w[5] = {}, mono_lvl_h[5] = {};
  uint32_t mono_stride_u32[5] = {}, mono_rel_off_u32[5] = {};
  int mono_actual_max = 0;
  int mono_num_levels = 0;
  uint32_t mono_slot_u32 = 0u;
  if (want_mono) {
    const int req_mono = std::clamp(mono_max_level, 0, 4);
    mono_lvl_w[0] = raw0.cols;
    mono_lvl_h[0] = raw0.rows;
    mono_stride_u32[0] = (static_cast<uint32_t>(mono_lvl_w[0]) + 3u) / 4u;
    for (int l = 1; l <= req_mono; ++l) {
      const int nw = (mono_lvl_w[l - 1] + 1) / 2;
      const int nh = (mono_lvl_h[l - 1] + 1) / 2;
      if (nw < 4 || nh < 4) break;
      mono_lvl_w[l] = nw;
      mono_lvl_h[l] = nh;
      mono_stride_u32[l] = (static_cast<uint32_t>(nw) + 3u) / 4u;
      mono_actual_max = l;
    }
    mono_num_levels = mono_actual_max + 1;
    for (int l = 0; l < mono_num_levels; ++l) {
      mono_rel_off_u32[l] = mono_slot_u32;
      mono_slot_u32 += (mono_stride_u32[l] * static_cast<uint32_t>(mono_lvl_h[l]) + 3u) & ~3u;
    }
  }

  int st_lvl_w[5] = {}, st_lvl_h[5] = {};
  uint32_t st_stride_u32[5] = {}, st_rel_off_u32[5] = {};
  int st_actual_max = 0;
  int st_num_levels = 0;
  uint32_t st_slot_u32 = 0u;
  if (want_stereo) {
    const int req_st = std::clamp(cfg.max_level, 0, 4);
    st_lvl_w[0] = cfg.dst_w;
    st_lvl_h[0] = cfg.dst_h;
    st_stride_u32[0] = (static_cast<uint32_t>(st_lvl_w[0]) + 3u) / 4u;
    for (int l = 1; l <= req_st; ++l) {
      const int nw = (st_lvl_w[l - 1] + 1) / 2;
      const int nh = (st_lvl_h[l - 1] + 1) / 2;
      if (nw < 4 || nh < 4) break;
      st_lvl_w[l] = nw;
      st_lvl_h[l] = nh;
      st_stride_u32[l] = (static_cast<uint32_t>(nw) + 3u) / 4u;
      st_actual_max = l;
    }
    st_num_levels = st_actual_max + 1;
    for (int l = 0; l < st_num_levels; ++l) {
      st_rel_off_u32[l] = st_slot_u32;
      st_slot_u32 += (st_stride_u32[l] * static_cast<uint32_t>(st_lvl_h[l]) + 3u) & ~3u;
    }
  }

  const uint32_t need_slot_u32 = std::max(mono_slot_u32, st_slot_u32);
  if (need_slot_u32 == 0u || !impl_->ensureGpuPyrRingLocked(need_slot_u32)) {
    return false;
  }

  uint32_t q8_stride_u32[2] = {0u, 0u};
  uint32_t q8_off_u32[2] = {0u, 0u};
  uint32_t q8_total_u32 = 0u;
  if (want_stereo) {
    q8_stride_u32[0] = (((static_cast<uint32_t>(raw0.cols) + 1u) / 2u) + 3u) & ~3u;
    q8_off_u32[0] = 0u;
    q8_total_u32 += (q8_stride_u32[0] * static_cast<uint32_t>(raw0.rows) + 3u) & ~3u;
    if (have_cam1) {
      q8_stride_u32[1] = (((static_cast<uint32_t>(raw1.cols) + 1u) / 2u) + 3u) & ~3u;
      q8_off_u32[1] = q8_total_u32;
      q8_total_u32 += (q8_stride_u32[1] * static_cast<uint32_t>(raw1.rows) + 3u) & ~3u;
    }
  }
  const size_t q8_bytes = static_cast<size_t>(q8_total_u32) * 4u;
  const size_t max_ssbo = std::min<size_t>(impl_->limits.maxStorageBufferRange, kMaxSafeSsboBytes);
  if (q8_bytes > max_ssbo) return false;

  const size_t raw0_bytes = static_cast<size_t>(raw0.cols) * static_cast<size_t>(raw0.rows);
  const size_t off1_bytes = have_cam1 ? ((raw0_bytes + 15u) & ~size_t(15u)) : 0u;
  const size_t raw1_bytes = have_cam1 ? (static_cast<size_t>(raw1.cols) * static_cast<size_t>(raw1.rows)) : 0u;
  const size_t stage_bytes = have_cam1 ? (off1_bytes + raw1_bytes) : raw0_bytes;

  if (!impl_->ensureBuf(impl_->buf_stereo_stage, stage_bytes,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
      !impl_->ensureBuf(impl_->buf_bilat_q8, std::max<size_t>(256u, q8_bytes),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::DeviceLocal)) {
    return false;
  }

  std::shared_ptr<GpuPyrLease> mono_lease;
  std::shared_ptr<GpuPyrLease> st0_lease;
  std::shared_ptr<GpuPyrLease> st1_lease;
  if (want_mono) {
    mono_lease = impl_->acquirePyrSlotLocked(
        mono_lvl_w, mono_lvl_h, mono_stride_u32, mono_rel_off_u32, mono_num_levels);
    if (!mono_lease) return false;
  }
  if (want_stereo) {
    st0_lease = impl_->acquirePyrSlotLocked(
        st_lvl_w, st_lvl_h, st_stride_u32, st_rel_off_u32, st_num_levels);
    if (!st0_lease) return false;
  }
  if (have_cam1) {
    st1_lease = impl_->acquirePyrSlotLocked(
        st_lvl_w, st_lvl_h, st_stride_u32, st_rel_off_u32, st_num_levels);
    if (!st1_lease) return false;
  }

  auto copyMatToPtr = [](const cv::Mat& m, uint8_t* dst) {
    const size_t w = static_cast<size_t>(m.cols);
    const size_t h = static_cast<size_t>(m.rows);
    if (m.isContinuous()) {
      std::memcpy(dst, m.data, w * h);
    } else {
      for (int r = 0; r < m.rows; ++r) {
        std::memcpy(dst + static_cast<size_t>(r) * w, m.ptr<uint8_t>(r), w);
      }
    }
  };
  uint8_t* stage_ptr = static_cast<uint8_t*>(impl_->buf_stereo_stage.mapped);

  const uint64_t cur_stage_gen = impl_->buf_stereo_stage.gen;
  const uint64_t cur_pyr_gen = impl_->buf_gpu_pyr_ring.gen;
  const uint64_t cur_q8_gen = impl_->buf_bilat_q8.gen;
  const bool bilat_changed =
      (cur_pyr_gen == 0u || impl_->bound_bilat_pyr_gen != cur_pyr_gen) ||
      (cur_q8_gen == 0u || impl_->bound_bilat_q8_gen != cur_q8_gen) ||
      (cur_stage_gen == 0u || impl_->bound_bilat_stage_gen != cur_stage_gen);
  const bool rect_changed = want_stereo && (
      (cur_pyr_gen == 0u || impl_->bound_rect_pyr_gen != cur_pyr_gen) ||
      (cur_q8_gen == 0u || impl_->bound_rect_q8_gen != cur_q8_gen));
  const bool pyrd_changed = (cur_pyr_gen == 0u || impl_->bound_pyr_down_gen != cur_pyr_gen);

  if (bilat_changed || rect_changed || pyrd_changed) {
    VkDescriptorBufferInfo pyr_binfo{impl_->buf_gpu_pyr_ring.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo q8_binfo{impl_->buf_bilat_q8.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo stage_binfo{impl_->buf_stereo_stage.buf, 0, VK_WHOLE_SIZE};

    VkWriteDescriptorSet writes[6];
    uint32_t wcnt = 0u;
    if (bilat_changed) {
      writes[wcnt] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[wcnt].dstSet = impl_->bilat_ds;
      writes[wcnt].dstBinding = 0u;
      writes[wcnt].descriptorCount = 1u;
      writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[wcnt].pBufferInfo = &pyr_binfo;
      ++wcnt;

      writes[wcnt] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[wcnt].dstSet = impl_->bilat_ds;
      writes[wcnt].dstBinding = 1u;
      writes[wcnt].descriptorCount = 1u;
      writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[wcnt].pBufferInfo = &q8_binfo;
      ++wcnt;

      writes[wcnt] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[wcnt].dstSet = impl_->bilat_ds;
      writes[wcnt].dstBinding = 2u;
      writes[wcnt].descriptorCount = 1u;
      writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[wcnt].pBufferInfo = &stage_binfo;
      ++wcnt;

      impl_->bound_bilat_pyr_gen = cur_pyr_gen;
      impl_->bound_bilat_q8_gen = cur_q8_gen;
      impl_->bound_bilat_stage_gen = cur_stage_gen;
    }
    if (rect_changed) {
      writes[wcnt] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[wcnt].dstSet = impl_->stereo_rect_ds;
      writes[wcnt].dstBinding = 0u;
      writes[wcnt].descriptorCount = 1u;
      writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[wcnt].pBufferInfo = &pyr_binfo;
      ++wcnt;

      writes[wcnt] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[wcnt].dstSet = impl_->stereo_rect_ds;
      writes[wcnt].dstBinding = 1u;
      writes[wcnt].descriptorCount = 1u;
      writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[wcnt].pBufferInfo = &q8_binfo;
      ++wcnt;

      impl_->bound_rect_pyr_gen = cur_pyr_gen;
      impl_->bound_rect_q8_gen = cur_q8_gen;
    }
    if (pyrd_changed) {
      writes[wcnt] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[wcnt].dstSet = impl_->pyr_down_ds;
      writes[wcnt].dstBinding = 0u;
      writes[wcnt].descriptorCount = 1u;
      writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[wcnt].pBufferInfo = &pyr_binfo;
      ++wcnt;
      impl_->bound_pyr_down_gen = cur_pyr_gen;
    }
    if (wcnt > 0u) {
      vkUpdateDescriptorSets(impl_->device, wcnt, writes, 0, nullptr);
    }
  }

  auto makeRectPush = [&](const StereoRectCameraParams& c, int src_w, int src_h,
                          uint32_t q8_stride, uint32_t q8_off, uint32_t out_off) {
    StereoRectPush pc{};
    pc.dst_w = static_cast<uint32_t>(cfg.dst_w);
    pc.dst_h = static_cast<uint32_t>(cfg.dst_h);
    pc.dst_stride_u32 = st_stride_u32[0];
    pc.dst_offset_u32 = out_off;
    pc.src_w = static_cast<uint32_t>(src_w);
    pc.src_h = static_cast<uint32_t>(src_h);
    pc.q8_stride_u32 = q8_stride;
    pc.q8_offset_u32 = q8_off;
    pc.inv_rect_fx = 1.0f / cfg.rect_fx;
    pc.inv_rect_fy = 1.0f / cfg.rect_fy;
    pc.rect_cx = cfg.rect_cx;
    pc.rect_cy = cfg.rect_cy;
    pc.fx_src = c.fx_src;
    pc.fy_src = c.fy_src;
    pc.cx_src = c.cx_src;
    pc.cy_src = c.cy_src;
    pc.k1 = c.k1;
    pc.k2 = c.k2;
    pc.p1 = c.p1;
    pc.p2 = c.p2;
    pc.r00 = c.R_c_from_r[0]; pc.r01 = c.R_c_from_r[1]; pc.r02 = c.R_c_from_r[2];
    pc.r10 = c.R_c_from_r[3]; pc.r11 = c.R_c_from_r[4]; pc.r12 = c.R_c_from_r[5];
    pc.r20 = c.R_c_from_r[6]; pc.r21 = c.R_c_from_r[7]; pc.r22 = c.R_c_from_r[8];
    pc.photo_gain = c.photo_gain;
    pc.photo_offset = c.photo_offset;
    pc.flags_bilat = packStereoFlags(c.apply_photo, false, 0.0f);
    return pc;
  };

  // Fast 2-pass eager zero-readback stereo0 -> stereo1 mode:
  // Pass 1 builds `stereo0` directly into DeviceLocal ring slot `st0_lease` while CPU stages `raw1`,
  // then IMMEDIATELY wakes `vio-vis` with the 8-byte `GpuPyrPtr` (~1 ms, zero readback, zero unpack!)
  // so mono GPU PyrLK on `lk_mtx` overlaps Pass 2 (`stereo1 -> st1_lease`) cleanly!
  if (!want_mono && want_stereo && have_cam1 && eager_cam0 && on_mono_ready) {
    copyMatToPtr(raw0, stage_ptr);
    impl_->flushBufRange(impl_->buf_stereo_stage, 0u, raw0_bytes);

    if (!impl_->beginCmd()) return false;

    const uint32_t raw0_words = (static_cast<uint32_t>(raw0.cols) + 3u) / 4u;
    const uint32_t b0_gx = (raw0_words + 15u) / 16u;
    const uint32_t b0_gy = (static_cast<uint32_t>(raw0.rows) + 7u) / 8u;
    BilatQ8Push bp0{};
    bp0.src_w = static_cast<uint32_t>(raw0.cols);
    bp0.src_h = static_cast<uint32_t>(raw0.rows);
    bp0.q8_stride_u32 = q8_stride_u32[0];
    bp0.q8_offset_u32 = q8_off_u32[0];
    bp0.flags = packBilatFlags(false, true, cfg.cam0.bilat_sigma_r);
    bp0.src_offset_bytes = 0u;
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->bilat_pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->bilat_pl,
                            0u, 1u, &impl_->bilat_ds, 0u, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->bilat_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(bp0), &bp0);
    vkCmdDispatch(impl_->cmd_buf, b0_gx, b0_gy, 1u);

    impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);

    const uint32_t rect_gx = (st_stride_u32[0] + 15u) / 16u;
    const uint32_t rect_gy = (static_cast<uint32_t>(cfg.dst_h) + 7u) / 8u;
    const StereoRectPush pc0 = makeRectPush(
        cfg.cam0, raw0.cols, raw0.rows, q8_stride_u32[0], q8_off_u32[0], st0_lease->off_u32[0]);
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->stereo_rect_pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->stereo_rect_pl,
                            0u, 1u, &impl_->stereo_rect_ds, 0u, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->stereo_rect_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(pc0), &pc0);
    vkCmdDispatch(impl_->cmd_buf, rect_gx, rect_gy, 1u);

    if (st_actual_max > 0) {
      vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_down_pipe);
      vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_down_pl,
                              0u, 1u, &impl_->pyr_down_ds, 0u, nullptr);
      for (int l = 1; l <= st_actual_max; ++l) {
        impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);
        const uint32_t pyr_gx = (static_cast<uint32_t>(st_lvl_w[l]) + 31u) / 32u;
        const uint32_t pyr_gy = (static_cast<uint32_t>(st_lvl_h[l]) + 7u) / 8u;
        const PyrDownPush pd0{
            static_cast<uint32_t>(st_lvl_w[l - 1]), static_cast<uint32_t>(st_lvl_h[l - 1]),
            st_stride_u32[l - 1], st0_lease->off_u32[l - 1],
            static_cast<uint32_t>(st_lvl_w[l]), static_cast<uint32_t>(st_lvl_h[l]),
            st_stride_u32[l], st0_lease->off_u32[l],
        };
        vkCmdPushConstants(impl_->cmd_buf, impl_->pyr_down_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(pd0), &pd0);
        vkCmdDispatch(impl_->cmd_buf, pyr_gx, pyr_gy, 1u);
      }
    }

    impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);
    if (!impl_->submitAsync()) return false;

    // Overlap `raw1` CPU staging + flush while Adreno 740 executes Pass 1 (`stereo0`).
    copyMatToPtr(raw1, stage_ptr + off1_bytes);
    impl_->flushBufRange(impl_->buf_stereo_stage, off1_bytes, raw1_bytes);

    if (!impl_->waitFence()) return false;

    // Immediately wake `vio-vis` with the ready `stereo0` GPU slot (takes ~2 us, never touches VkComputeHub)!
    on_mono_ready(st0_lease);

    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      lock.unlock();
      waiter_guard.release();
      out_stereo_pyr0 = std::move(st0_lease);
      out_stereo_pyr1.reset();
      return true;
    }

    // Pass 2: Build `stereo1` directly into DeviceLocal ring slot `st1_lease`.
    if (!impl_->beginCmd()) return false;

    const uint32_t raw1_words = (static_cast<uint32_t>(raw1.cols) + 3u) / 4u;
    const uint32_t b1_gx = (raw1_words + 15u) / 16u;
    const uint32_t b1_gy = (static_cast<uint32_t>(raw1.rows) + 7u) / 8u;
    BilatQ8Push bp1{};
    bp1.src_w = static_cast<uint32_t>(raw1.cols);
    bp1.src_h = static_cast<uint32_t>(raw1.rows);
    bp1.q8_stride_u32 = q8_stride_u32[1];
    bp1.q8_offset_u32 = q8_off_u32[1];
    bp1.flags = packBilatFlags(false, true, cfg.cam1.bilat_sigma_r);
    bp1.src_offset_bytes = static_cast<uint32_t>(off1_bytes);
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->bilat_pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->bilat_pl,
                            0u, 1u, &impl_->bilat_ds, 0u, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->bilat_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(bp1), &bp1);
    vkCmdDispatch(impl_->cmd_buf, b1_gx, b1_gy, 1u);

    impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);

    const StereoRectPush pc1 = makeRectPush(
        cfg.cam1, raw1.cols, raw1.rows, q8_stride_u32[1], q8_off_u32[1], st1_lease->off_u32[0]);
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->stereo_rect_pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->stereo_rect_pl,
                            0u, 1u, &impl_->stereo_rect_ds, 0u, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->stereo_rect_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(pc1), &pc1);
    vkCmdDispatch(impl_->cmd_buf, rect_gx, rect_gy, 1u);

    if (st_actual_max > 0) {
      vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_down_pipe);
      vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_down_pl,
                              0u, 1u, &impl_->pyr_down_ds, 0u, nullptr);
      for (int l = 1; l <= st_actual_max; ++l) {
        impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);
        const uint32_t pyr_gx = (static_cast<uint32_t>(st_lvl_w[l]) + 31u) / 32u;
        const uint32_t pyr_gy = (static_cast<uint32_t>(st_lvl_h[l]) + 7u) / 8u;
        const PyrDownPush pd1{
            static_cast<uint32_t>(st_lvl_w[l - 1]), static_cast<uint32_t>(st_lvl_h[l - 1]),
            st_stride_u32[l - 1], st1_lease->off_u32[l - 1],
            static_cast<uint32_t>(st_lvl_w[l]), static_cast<uint32_t>(st_lvl_h[l]),
            st_stride_u32[l], st1_lease->off_u32[l],
        };
        vkCmdPushConstants(impl_->cmd_buf, impl_->pyr_down_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(pd1), &pd1);
        vkCmdDispatch(impl_->cmd_buf, pyr_gx, pyr_gy, 1u);
      }
    }

    impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);
    if (!impl_->submitAndWait()) return false;

    lock.unlock();
    waiter_guard.release();
    out_stereo_pyr0 = std::move(st0_lease);
    out_stereo_pyr1 = std::move(st1_lease);
    return true;
  }

  // Unified single-submit path (mono-only, stereo0-only, or non-eager stereo).
  copyMatToPtr(raw0, stage_ptr);
  if (have_cam1) {
    copyMatToPtr(raw1, stage_ptr + off1_bytes);
  }
  impl_->flushBufRange(impl_->buf_stereo_stage, 0u, stage_bytes);

  if (!impl_->beginCmd()) return false;

  vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->bilat_pipe);
  vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->bilat_pl,
                          0u, 1u, &impl_->bilat_ds, 0u, nullptr);
  const uint32_t raw0_words = (static_cast<uint32_t>(raw0.cols) + 3u) / 4u;
  const uint32_t b0_gx = (raw0_words + 15u) / 16u;
  const uint32_t b0_gy = (static_cast<uint32_t>(raw0.rows) + 7u) / 8u;
  const bool same_cam0_sigma =
      !want_mono || !want_stereo || (std::fabs(mono_bilat_sigma_r - cfg.cam0.bilat_sigma_r) <= 1e-3f);
  if (want_mono || want_stereo) {
    if (same_cam0_sigma) {
      BilatQ8Push bp0{};
      bp0.src_w = static_cast<uint32_t>(raw0.cols);
      bp0.src_h = static_cast<uint32_t>(raw0.rows);
      bp0.mono_stride_u32 = want_mono ? mono_stride_u32[0] : 0u;
      bp0.mono_offset_u32 = want_mono ? mono_lease->off_u32[0] : 0u;
      bp0.q8_stride_u32 = want_stereo ? q8_stride_u32[0] : 0u;
      bp0.q8_offset_u32 = want_stereo ? q8_off_u32[0] : 0u;
      bp0.flags = packBilatFlags(want_mono, want_stereo,
                                 want_stereo ? cfg.cam0.bilat_sigma_r : mono_bilat_sigma_r);
      bp0.src_offset_bytes = 0u;
      vkCmdPushConstants(impl_->cmd_buf, impl_->bilat_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                         0u, sizeof(bp0), &bp0);
      vkCmdDispatch(impl_->cmd_buf, b0_gx, b0_gy, 1u);
    } else {
      BilatQ8Push bpm{};
      bpm.src_w = static_cast<uint32_t>(raw0.cols);
      bpm.src_h = static_cast<uint32_t>(raw0.rows);
      bpm.mono_stride_u32 = mono_stride_u32[0];
      bpm.mono_offset_u32 = mono_lease->off_u32[0];
      bpm.flags = packBilatFlags(true, false, mono_bilat_sigma_r);
      bpm.src_offset_bytes = 0u;
      vkCmdPushConstants(impl_->cmd_buf, impl_->bilat_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                         0u, sizeof(bpm), &bpm);
      vkCmdDispatch(impl_->cmd_buf, b0_gx, b0_gy, 1u);

      BilatQ8Push bps{};
      bps.src_w = static_cast<uint32_t>(raw0.cols);
      bps.src_h = static_cast<uint32_t>(raw0.rows);
      bps.q8_stride_u32 = q8_stride_u32[0];
      bps.q8_offset_u32 = q8_off_u32[0];
      bps.flags = packBilatFlags(false, true, cfg.cam0.bilat_sigma_r);
      bps.src_offset_bytes = 0u;
      vkCmdPushConstants(impl_->cmd_buf, impl_->bilat_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                         0u, sizeof(bps), &bps);
      vkCmdDispatch(impl_->cmd_buf, b0_gx, b0_gy, 1u);
    }
  }
  if (have_cam1) {
    const uint32_t raw1_words = (static_cast<uint32_t>(raw1.cols) + 3u) / 4u;
    const uint32_t b1_gx = (raw1_words + 15u) / 16u;
    const uint32_t b1_gy = (static_cast<uint32_t>(raw1.rows) + 7u) / 8u;
    BilatQ8Push bp1{};
    bp1.src_w = static_cast<uint32_t>(raw1.cols);
    bp1.src_h = static_cast<uint32_t>(raw1.rows);
    bp1.q8_stride_u32 = q8_stride_u32[1];
    bp1.q8_offset_u32 = q8_off_u32[1];
    bp1.flags = packBilatFlags(false, true, cfg.cam1.bilat_sigma_r);
    bp1.src_offset_bytes = static_cast<uint32_t>(off1_bytes);
    vkCmdPushConstants(impl_->cmd_buf, impl_->bilat_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(bp1), &bp1);
    vkCmdDispatch(impl_->cmd_buf, b1_gx, b1_gy, 1u);
  }

  if (want_stereo) {
    impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);
    const uint32_t rect_gx = (st_stride_u32[0] + 15u) / 16u;
    const uint32_t rect_gy = (static_cast<uint32_t>(cfg.dst_h) + 7u) / 8u;
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->stereo_rect_pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->stereo_rect_pl,
                            0u, 1u, &impl_->stereo_rect_ds, 0u, nullptr);
    const StereoRectPush pc0 = makeRectPush(
        cfg.cam0, raw0.cols, raw0.rows, q8_stride_u32[0], q8_off_u32[0], st0_lease->off_u32[0]);
    vkCmdPushConstants(impl_->cmd_buf, impl_->stereo_rect_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(pc0), &pc0);
    vkCmdDispatch(impl_->cmd_buf, rect_gx, rect_gy, 1u);

    if (have_cam1) {
      const StereoRectPush pc1 = makeRectPush(
          cfg.cam1, raw1.cols, raw1.rows, q8_stride_u32[1], q8_off_u32[1], st1_lease->off_u32[0]);
      vkCmdPushConstants(impl_->cmd_buf, impl_->stereo_rect_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                         0u, sizeof(pc1), &pc1);
      vkCmdDispatch(impl_->cmd_buf, rect_gx, rect_gy, 1u);
    }
  }

  const int max_down = std::max(want_mono ? mono_actual_max : 0, want_stereo ? st_actual_max : 0);
  if (max_down > 0) {
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_down_pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_down_pl,
                            0u, 1u, &impl_->pyr_down_ds, 0u, nullptr);
    for (int l = 1; l <= max_down; ++l) {
      impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);
      if (want_mono && l <= mono_actual_max) {
        const uint32_t pyr_gx = (static_cast<uint32_t>(mono_lvl_w[l]) + 31u) / 32u;
        const uint32_t pyr_gy = (static_cast<uint32_t>(mono_lvl_h[l]) + 7u) / 8u;
        const PyrDownPush pdm{
            static_cast<uint32_t>(mono_lvl_w[l - 1]), static_cast<uint32_t>(mono_lvl_h[l - 1]),
            mono_stride_u32[l - 1], mono_lease->off_u32[l - 1],
            static_cast<uint32_t>(mono_lvl_w[l]), static_cast<uint32_t>(mono_lvl_h[l]),
            mono_stride_u32[l], mono_lease->off_u32[l],
        };
        vkCmdPushConstants(impl_->cmd_buf, impl_->pyr_down_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(pdm), &pdm);
        vkCmdDispatch(impl_->cmd_buf, pyr_gx, pyr_gy, 1u);
      }
      if (want_stereo && l <= st_actual_max) {
        const uint32_t pyr_gx = (static_cast<uint32_t>(st_lvl_w[l]) + 31u) / 32u;
        const uint32_t pyr_gy = (static_cast<uint32_t>(st_lvl_h[l]) + 7u) / 8u;
        const PyrDownPush pd0{
            static_cast<uint32_t>(st_lvl_w[l - 1]), static_cast<uint32_t>(st_lvl_h[l - 1]),
            st_stride_u32[l - 1], st0_lease->off_u32[l - 1],
            static_cast<uint32_t>(st_lvl_w[l]), static_cast<uint32_t>(st_lvl_h[l]),
            st_stride_u32[l], st0_lease->off_u32[l],
        };
        vkCmdPushConstants(impl_->cmd_buf, impl_->pyr_down_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(pd0), &pd0);
        vkCmdDispatch(impl_->cmd_buf, pyr_gx, pyr_gy, 1u);

        if (have_cam1) {
          const PyrDownPush pd1{
              static_cast<uint32_t>(st_lvl_w[l - 1]), static_cast<uint32_t>(st_lvl_h[l - 1]),
              st_stride_u32[l - 1], st1_lease->off_u32[l - 1],
              static_cast<uint32_t>(st_lvl_w[l]), static_cast<uint32_t>(st_lvl_h[l]),
              st_stride_u32[l], st1_lease->off_u32[l],
          };
          vkCmdPushConstants(impl_->cmd_buf, impl_->pyr_down_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                             0u, sizeof(pd1), &pd1);
          vkCmdDispatch(impl_->cmd_buf, pyr_gx, pyr_gy, 1u);
        }
      }
    }
  }

  impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);
  if (!impl_->submitAndWait()) return false;

  lock.unlock();
  waiter_guard.release();

  if (want_mono) {
    out_mono_pyr = std::move(mono_lease);
    if (on_mono_ready) on_mono_ready(out_mono_pyr);
  }
  if (want_stereo) {
    out_stereo_pyr0 = std::move(st0_lease);
    out_stereo_pyr1 = std::move(st1_lease);
    if (!want_mono && on_mono_ready) on_mono_ready(out_stereo_pyr0);
  }
  return true;
}

bool VkComputeHub::calcOpticalFlowPyrLKBatch(
    const GpuPyrPtr& pyr0,
    const GpuPyrPtr& pyr1,
    const std::vector<PyrLkPointSpec>& specs,
    std::vector<cv::Point2f>& out_next_pts,
    std::vector<uint8_t>& out_status,
    std::vector<float>& out_err,
    int win_size,
    float eps,
    float min_eig_threshold) {
  const size_t n = specs.size();
  if (n == 0u) {
    out_next_pts.clear();
    out_status.clear();
    out_err.clear();
    return true;
  }
  if (!pyr0 || !pyr1 || pyr0->num_levels <= 0 || pyr1->num_levels <= 0) {
    return false;
  }

  impl_->ensureInitialized();
  if (!impl_->pyr_lk_ready) return false;

  std::unique_lock<std::timed_mutex> lock(impl_->lk_mtx, std::defer_lock);
  if (!lock.try_lock_for(std::chrono::milliseconds(25))) {
    VKHUB_LOGW("calcOpticalFlowPyrLKBatch timed out acquiring lk_mtx");
    return false;
  }
  const uint64_t cur_ring_gen = impl_->pyr_ring_gen_atomic.load(std::memory_order_acquire);
  if (!impl_->pyr_lk_ready || cur_ring_gen == 0u ||
      pyr0->ring_gen != cur_ring_gen || pyr1->ring_gen != cur_ring_gen ||
      impl_->buf_gpu_pyr_ring.buf == VK_NULL_HANDLE) {
    return false;
  }

  const uint32_t win = static_cast<uint32_t>(std::clamp(win_size, 5, 25));
  const uint32_t shared_max_lvl =
      static_cast<uint32_t>(std::clamp(std::min(pyr0->num_levels, pyr1->num_levels) - 1, 0, 4));
  const float eff_eps = (std::isfinite(eps) && eps > 0.0f) ? eps : 0.02f;
  const float eff_min_eig =
      (std::isfinite(min_eig_threshold) && min_eig_threshold > 0.0f) ? min_eig_threshold : 1e-4f;

  const size_t in_bytes = sizeof(LkHeaderGpu) + n * sizeof(LkPointInGpu);
  const size_t out_bytes = n * sizeof(LkPointOutGpu);
  if (!impl_->ensureBuf(impl_->buf_lk_in, in_bytes,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
      !impl_->ensureBuf(impl_->buf_lk_out, out_bytes,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Readback)) {
    return false;
  }

  const uint64_t gens[3] = {
      impl_->buf_gpu_pyr_ring.gen,
      impl_->buf_lk_in.gen,
      impl_->buf_lk_out.gen,
  };
  if (gens[0] != impl_->bound_lk_gen[0] ||
      gens[1] != impl_->bound_lk_gen[1] ||
      gens[2] != impl_->bound_lk_gen[2]) {
    VkDescriptorBufferInfo binfos[3] = {
        {impl_->buf_gpu_pyr_ring.buf, 0, VK_WHOLE_SIZE},
        {impl_->buf_lk_in.buf, 0, VK_WHOLE_SIZE},
        {impl_->buf_lk_out.buf, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet writes[3];
    for (uint32_t i = 0u; i < 3u; ++i) {
      writes[i] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[i].dstSet = impl_->pyr_lk_ds;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1u;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &binfos[i];
      impl_->bound_lk_gen[i] = gens[i];
    }
    vkUpdateDescriptorSets(impl_->device, 3u, writes, 0, nullptr);
  }

  auto* in_bytes_ptr = static_cast<uint8_t*>(impl_->buf_lk_in.mapped);
  LkHeaderGpu hdr{};
  hdr.num_pts = static_cast<uint32_t>(n);
  hdr.win_size = win;
  hdr.eps_sq = eff_eps * eff_eps;
  hdr.min_eig_thr = eff_min_eig;
  auto fillPyrHdr = [](const GpuPyrLease& p,
                       uint32_t w03[4], uint32_t h03[4], uint32_t st03[4],
                       uint32_t off03[4], uint32_t l4[4]) {
    for (int l = 0; l < 4; ++l) {
      if (l < p.num_levels) {
        w03[l] = static_cast<uint32_t>(p.lvl_w[l]);
        h03[l] = static_cast<uint32_t>(p.lvl_h[l]);
        st03[l] = p.stride_u32[l];
        off03[l] = p.off_u32[l];
      }
    }
    if (p.num_levels >= 5) {
      l4[0] = static_cast<uint32_t>(p.lvl_w[4]);
      l4[1] = static_cast<uint32_t>(p.lvl_h[4]);
      l4[2] = p.stride_u32[4];
      l4[3] = p.off_u32[4];
    }
  };
  fillPyrHdr(*pyr0, hdr.pyr0_w_03, hdr.pyr0_h_03, hdr.pyr0_st_03, hdr.pyr0_off_03, hdr.pyr0_l4);
  fillPyrHdr(*pyr1, hdr.pyr1_w_03, hdr.pyr1_h_03, hdr.pyr1_st_03, hdr.pyr1_off_03, hdr.pyr1_l4);
  std::memcpy(in_bytes_ptr, &hdr, sizeof(hdr));

  auto* pts_dst = reinterpret_cast<LkPointInGpu*>(in_bytes_ptr + sizeof(LkHeaderGpu));
  for (size_t i = 0u; i < n; ++i) {
    const PyrLkPointSpec& s = specs[i];
    const uint32_t ml = std::min<uint32_t>(s.max_level, shared_max_lvl);
    const uint32_t mi = std::clamp<uint32_t>(s.max_iter, 1u, 100u);
    pts_dst[i] = LkPointInGpu{
        s.prev_x,
        s.prev_y,
        s.use_init_flow ? s.init_x : s.prev_x,
        s.use_init_flow ? s.init_y : s.prev_y,
        ml,
        (mi & 0xFFFFu) | (s.use_init_flow ? 0x10000u : 0u),
        0u,
        0u,
    };
  }
  impl_->flushBufRange(impl_->buf_lk_in, 0u, in_bytes);

  if (!impl_->beginLkCmd()) return false;
  vkCmdBindPipeline(impl_->lk_cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_lk_pipe);
  vkCmdBindDescriptorSets(impl_->lk_cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pyr_lk_pl,
                          0u, 1u, &impl_->pyr_lk_ds, 0u, nullptr);
  const PyrLkPush pc{static_cast<uint32_t>(n), win, 0u, 0u};
  vkCmdPushConstants(impl_->lk_cmd_buf, impl_->pyr_lk_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                     0u, sizeof(pc), &pc);
  vkCmdDispatch(impl_->lk_cmd_buf, static_cast<uint32_t>(n), 1u, 1u);
  impl_->cmdComputeToHostBarrier(impl_->lk_cmd_buf);

  if (!impl_->submitLkAndWait()) return false;

  impl_->invalidateBufRange(impl_->buf_lk_out, 0u, out_bytes);
  const auto* out_src = static_cast<const LkPointOutGpu*>(impl_->buf_lk_out.mapped);
  out_next_pts.resize(n);
  out_status.resize(n);
  out_err.resize(n);
  for (size_t i = 0u; i < n; ++i) {
    out_next_pts[i] = cv::Point2f(out_src[i].next_x, out_src[i].next_y);
    out_status[i] = (out_src[i].status != 0u) ? uint8_t(1) : uint8_t(0);
    out_err[i] = out_src[i].err;
  }
  return true;
}

bool VkComputeHub::calcOpticalFlowPyrLK(
    const GpuPyrPtr& pyr0,
    const GpuPyrPtr& pyr1,
    const std::vector<cv::Point2f>& prev_pts,
    std::vector<cv::Point2f>& next_pts,
    std::vector<uint8_t>& status,
    std::vector<float>& err,
    int win_size,
    int max_level,
    int max_iter,
    float eps,
    bool use_init_flow,
    float min_eig_threshold) {
  const size_t n = prev_pts.size();
  if (n == 0u) {
    next_pts.clear();
    status.clear();
    err.clear();
    return true;
  }
  const bool eff_init = use_init_flow && (next_pts.size() == n);
  std::vector<PyrLkPointSpec> specs(n);
  const uint32_t ml = static_cast<uint32_t>(std::clamp(max_level, 0, 4));
  const uint32_t mi = static_cast<uint32_t>(std::clamp(max_iter, 1, 100));
  for (size_t i = 0u; i < n; ++i) {
    specs[i] = PyrLkPointSpec{
        prev_pts[i].x,
        prev_pts[i].y,
        eff_init ? next_pts[i].x : prev_pts[i].x,
        eff_init ? next_pts[i].y : prev_pts[i].y,
        ml,
        mi,
        eff_init,
    };
  }
  return calcOpticalFlowPyrLKBatch(
      pyr0, pyr1, specs, next_pts, status, err, win_size, eps, min_eig_threshold);
}

bool VkComputeHub::readbackGpuPyrForDebug(
    const GpuPyrPtr& pyr,
    int win_size,
    std::vector<cv::Mat>& out_cpu_pyr) {
  out_cpu_pyr.clear();
  if (!pyr || pyr->num_levels <= 0) return false;
  impl_->ensureInitialized();
  std::unique_lock<std::timed_mutex> lock(impl_->mtx, std::defer_lock);
  if (!lock.try_lock_for(std::chrono::milliseconds(50))) return false;
  if (pyr->ring_gen != impl_->buf_gpu_pyr_ring.gen ||
      impl_->buf_gpu_pyr_ring.buf == VK_NULL_HANDLE) {
    return false;
  }

  const uint32_t base_u32 = pyr->off_u32[0];
  uint32_t rel_off_u32[5] = {};
  uint32_t slot_u32 = 0u;
  for (int l = 0; l < pyr->num_levels && l < 5; ++l) {
    rel_off_u32[l] = pyr->off_u32[l] - base_u32;
    const uint32_t lvl_end =
        rel_off_u32[l] + ((pyr->stride_u32[l] * static_cast<uint32_t>(pyr->lvl_h[l]) + 3u) & ~3u);
    slot_u32 = std::max(slot_u32, lvl_end);
  }
  const size_t copy_bytes = static_cast<size_t>(slot_u32) * 4u;
  const size_t src_off_bytes = static_cast<size_t>(base_u32) * 4u;
  if (copy_bytes == 0u || src_off_bytes + copy_bytes > impl_->buf_gpu_pyr_ring.capacity) {
    return false;
  }

  GpuBuf tmp_rb;
  if (!impl_->ensureBuf(tmp_rb, copy_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemKind::Readback)) {
    return false;
  }
  bool ok = false;
  if (impl_->beginCmd()) {
    VkBufferCopy reg{};
    reg.srcOffset = static_cast<VkDeviceSize>(src_off_bytes);
    reg.dstOffset = 0u;
    reg.size = static_cast<VkDeviceSize>(copy_bytes);
    vkCmdCopyBuffer(impl_->cmd_buf, impl_->buf_gpu_pyr_ring.buf, tmp_rb.buf, 1u, &reg);

    auto mb = vkInit<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(impl_->cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1u, &mb, 0, nullptr, 0, nullptr);
    ok = impl_->submitAndWait();
  }
  std::vector<uint8_t> bytes;
  if (ok) {
    impl_->invalidateBufRange(tmp_rb, 0u, copy_bytes);
    bytes.resize(copy_bytes);
    std::memcpy(bytes.data(), tmp_rb.mapped, copy_bytes);
  }
  impl_->freeBuf(tmp_rb);
  lock.unlock();
  if (!ok) return false;

  const int st_win = std::clamp(win_size, 5, 41);
  return ParallelPyrBuilder::instance().buildFromGpuPacked(
      bytes.data(), rel_off_u32, pyr->stride_u32,
      pyr->lvl_w, pyr->lvl_h, pyr->num_levels, st_win, out_cpu_pyr);
}

template <typename ImplT>
static bool matchMnnBatchCommon(
    ImplT* impl,
    std::unique_lock<std::timed_mutex>& lock,
    const bool* ready_flag,
    int desc_dim,
    VkPipeline pipe,
    VkPipelineLayout pl,
    VkDescriptorSet ds,
    const float* all_descs,
    int total_descs,
    const int* kf_desc_offsets,
    const int* kf_desc_counts,
    const std::vector<std::pair<int, int>>& pairs,
    float min_dot,
    float max_ratio,
    int max_matches_per_pair,
    std::vector<std::vector<int>>& out_pair_matches) {
  if (pairs.empty()) {
    out_pair_matches.clear();
    return true;
  }
  if (!all_descs || total_descs <= 0 || !kf_desc_offsets || !kf_desc_counts ||
      max_matches_per_pair <= 0 || !std::isfinite(min_dot) || !std::isfinite(max_ratio)) {
    return false;
  }

  // Read immutable device limits while holding lock, then release `impl->mtx` across all pure-CPU
  // batch planning & FP32->FP16 conversion so live 60 Hz `buildVioPyramids` is never stalled.
  const size_t max_ssbo = std::min<size_t>(impl->limits.maxStorageBufferRange, kMaxSafeSsboBytes);
  const uint32_t max_wg_x = std::min<uint32_t>(impl->limits.maxComputeWorkGroupCount[0], 65535u);
  const size_t desc_bytes = static_cast<size_t>(total_descs) * static_cast<size_t>(desc_dim) * sizeof(uint16_t);
  const size_t per_pair_match_bytes =
      static_cast<size_t>(max_matches_per_pair) * 2u * sizeof(int32_t);
  const size_t max_out_bytes = std::min<size_t>(kMaxBatchOutBytes, max_ssbo);
  if (per_pair_match_bytes > max_out_bytes) return false;

  lock.unlock();

  bool single_pass_whole_map = false;
  std::vector<MnnDescriptorBatch> desc_batches;
  if (!planMnnDescriptorBatches(
          total_descs, kf_desc_offsets, kf_desc_counts, desc_dim, kMaxMnnKpPerKf,
          max_ssbo, pairs, single_pass_whole_map, desc_batches)) {
    VKHUB_LOGW("matchMnn%dBatch: invalid inputs or single pair > %zu B SSBO limit; falling back to CPU",
               desc_dim, max_ssbo);
    return false;
  }

  const size_t hw_max_chunk_pairs = std::min<size_t>(
      pairs.size(),
      std::min<size_t>(max_wg_x, std::max<size_t>(1u, max_out_bytes / per_pair_match_bytes)));

  size_t peak_desc_bytes = desc_bytes;
  std::vector<uint16_t> whole_half_descs;
  std::vector<GpuPairInfo> all_pair_infos;
  if (single_pass_whole_map) {
    // Convert FP32->FP16 entirely outside `impl->mtx`.
    const size_t n_elems = static_cast<size_t>(total_descs) * static_cast<size_t>(desc_dim);
    whole_half_descs.resize(n_elems);
    convertFloatToHalfArray(all_descs, whole_half_descs.data(), n_elems);
    all_pair_infos.resize(pairs.size());
    for (size_t p = 0; p < pairs.size(); ++p) {
      const int ka = pairs[p].first;
      const int kb = pairs[p].second;
      all_pair_infos[p] = {
          static_cast<uint32_t>(kf_desc_offsets[ka]),
          static_cast<uint32_t>(kf_desc_counts[ka]),
          static_cast<uint32_t>(kf_desc_offsets[kb]),
          static_cast<uint32_t>(kf_desc_counts[kb]),
      };
    }
  } else {
    peak_desc_bytes = 0u;
    for (const auto& b : desc_batches) {
      const size_t b_bytes = static_cast<size_t>(b.total_descs) * static_cast<size_t>(desc_dim) * sizeof(uint16_t);
      if (b_bytes > peak_desc_bytes) peak_desc_bytes = b_bytes;
    }
    VKHUB_LOGI("matchMnn%dBatch: descriptor map %zu MB > %zu MB SSBO limit -> auto-chunked into %zu GPU batches (%zu pairs)",
               desc_dim, desc_bytes / (1024u * 1024u), max_ssbo / (1024u * 1024u),
               desc_batches.size(), pairs.size());
  }

  out_pair_matches.assign(pairs.size(), {});
  const float ratio2 = max_ratio * max_ratio;

  auto yieldForVioLocked = [&]() {
    if (impl->vio_pyr_waiters.load(std::memory_order_relaxed) > 0u || impl->isLiveVioActive()) {
      lock.unlock();
      if (impl->vio_pyr_waiters.load(std::memory_order_relaxed) > 0u) {
        for (int spin = 0; spin < 24 && impl->vio_pyr_waiters.load(std::memory_order_relaxed) > 0u; ++spin) {
          std::this_thread::sleep_for(std::chrono::microseconds(250));
        }
      } else {
        std::this_thread::yield();
      }
      lock.lock();
    }
  };

  auto trimBuffers = [&]() {
    impl->trimLargeBuf(impl->buf_descs);
    impl->trimLargeBuf(impl->buf_pair_infos);
    impl->trimLargeBuf(impl->buf_match_out);
    impl->trimLargeBuf(impl->buf_count_out);
  };

  // Yield before re-acquiring lock if a 60 Hz VIO pyramid build is waiting.
  for (int spin = 0; spin < 16 && impl->vio_pyr_waiters.load(std::memory_order_relaxed) > 0u; ++spin) {
    std::this_thread::sleep_for(std::chrono::microseconds(250));
  }
  lock.lock();
  if (!(*ready_flag)) return false;

  auto ensureAndBindMnnBuffers = [&](size_t chunk_cap_pairs,
                                     const uint16_t* active_half_descs,
                                     size_t active_half_bytes) -> bool {
    if (!impl->ensureBuf(impl->buf_descs, std::max<size_t>(256u, peak_desc_bytes),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
        !impl->ensureBuf(impl->buf_pair_infos, chunk_cap_pairs * sizeof(GpuPairInfo),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
        !impl->ensureBuf(impl->buf_match_out, chunk_cap_pairs * per_pair_match_bytes,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Readback) ||
        !impl->ensureBuf(impl->buf_count_out, chunk_cap_pairs * sizeof(uint32_t),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Readback)) {
      return false;
    }
    const GpuBuf* bufs[4] = {
        &impl->buf_descs,
        &impl->buf_pair_infos,
        &impl->buf_match_out,
        &impl->buf_count_out,
    };
    VkDescriptorBufferInfo binfos[4];
    VkWriteDescriptorSet writes[4];
    for (uint32_t i = 0; i < 4u; ++i) {
      binfos[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
      writes[i] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[i].dstSet = ds;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &binfos[i];
    }
    vkUpdateDescriptorSets(impl->device, 4u, writes, 0, nullptr);
    if (active_half_descs && active_half_bytes > 0u) {
      std::memcpy(impl->buf_descs.mapped, active_half_descs, active_half_bytes);
      impl->flushBuf(impl->buf_descs);
    }
    return true;
  };

  // Cap slice size to <= 128 pairs during live 60 Hz VIO (~1.5-2.5 ms/slice, well under the 22 ms
  // `buildVioPyramids` timeout) while keeping full batch size for offline post-scan BA.
  constexpr size_t kLiveVioMaxMnnPairsPerSlice = 128u;
  const size_t initial_chunk_cap = impl->isLiveVioActive()
      ? std::min(hw_max_chunk_pairs, kLiveVioMaxMnnPairsPerSlice)
      : hw_max_chunk_pairs;

  auto dispatchPairsSlice = [&](const GpuPairInfo* pinfos,
                                const size_t* orig_indices,
                                size_t num_pairs_in_batch,
                                const uint16_t* active_half_descs,
                                size_t active_half_bytes) -> bool {
    VkBuffer bound_desc_buf = impl->buf_descs.buf;
    VkBuffer bound_pair_buf = impl->buf_pair_infos.buf;
    VkBuffer bound_out_buf = impl->buf_match_out.buf;
    VkBuffer bound_cnt_buf = impl->buf_count_out.buf;

    for (size_t p0 = 0; p0 < num_pairs_in_batch; ) {
      const bool live_now = impl->isLiveVioActive();
      const size_t slice_cap = live_now
          ? std::min(initial_chunk_cap, kLiveVioMaxMnnPairsPerSlice)
          : initial_chunk_cap;
      const size_t n = std::min(slice_cap, num_pairs_in_batch - p0);

      std::memcpy(impl->buf_pair_infos.mapped, pinfos + p0, n * sizeof(GpuPairInfo));
      impl->flushBuf(impl->buf_pair_infos);

      if (!impl->beginCmd()) return false;
      vkCmdBindPipeline(impl->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      vkCmdBindDescriptorSets(impl->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pl,
                              0, 1, &ds, 0, nullptr);

      const MnnPush pc{
          static_cast<uint32_t>(n),
          static_cast<uint32_t>(max_matches_per_pair),
          min_dot,
          ratio2,
      };
      vkCmdPushConstants(impl->cmd_buf, pl, VK_SHADER_STAGE_COMPUTE_BIT,
                         0, sizeof(pc), &pc);
      vkCmdDispatch(impl->cmd_buf, static_cast<uint32_t>(n), 1u, 1u);

      impl->cmdComputeToHostBarrier(impl->cmd_buf);

      if (!impl->submitAndWait()) return false;
      impl->invalidateBuf(impl->buf_match_out);
      impl->invalidateBuf(impl->buf_count_out);

      const auto* match_src = static_cast<const int32_t*>(impl->buf_match_out.mapped);
      const auto* count_src = static_cast<const uint32_t*>(impl->buf_count_out.mapped);
      for (size_t k = 0; k < n; ++k) {
        const uint32_t cnt = std::min(count_src[k], static_cast<uint32_t>(max_matches_per_pair));
        if (cnt == 0u) continue;
        const int32_t* src = match_src + k * static_cast<size_t>(max_matches_per_pair) * 2u;
        const size_t out_idx = orig_indices ? orig_indices[p0 + k] : (p0 + k);
        auto& dst = out_pair_matches[out_idx];
        dst.resize(static_cast<size_t>(cnt) * 2u);
        std::memcpy(dst.data(), src, static_cast<size_t>(cnt) * 2u * sizeof(int32_t));
      }

      p0 += n;
      if (p0 < num_pairs_in_batch) {
        yieldForVioLocked();
        if (!(*ready_flag)) return false;
        if (impl->buf_descs.buf != bound_desc_buf ||
            impl->buf_pair_infos.buf != bound_pair_buf ||
            impl->buf_match_out.buf != bound_out_buf ||
            impl->buf_count_out.buf != bound_cnt_buf ||
            impl->buf_descs.capacity < active_half_bytes) {
          if (!ensureAndBindMnnBuffers(initial_chunk_cap, active_half_descs, active_half_bytes)) {
            return false;
          }
          bound_desc_buf = impl->buf_descs.buf;
          bound_pair_buf = impl->buf_pair_infos.buf;
          bound_out_buf = impl->buf_match_out.buf;
          bound_cnt_buf = impl->buf_count_out.buf;
        }
      }
    }
    return true;
  };

  if (single_pass_whole_map) {
    const size_t half_bytes = whole_half_descs.size() * sizeof(uint16_t);
    if (!ensureAndBindMnnBuffers(initial_chunk_cap, whole_half_descs.data(), half_bytes)) {
      trimBuffers();
      return false;
    }
    if (!dispatchPairsSlice(all_pair_infos.data(), nullptr, all_pair_infos.size(),
                            whole_half_descs.data(), half_bytes)) {
      trimBuffers();
      return false;
    }
  } else {
    std::vector<uint16_t> batch_half_descs;
    std::vector<GpuPairInfo> batch_pinfos;
    std::vector<size_t> batch_orig_idx;
    for (size_t bi = 0; bi < desc_batches.size(); ++bi) {
      const auto& b = desc_batches[bi];
      // Convert this batch's FP32 descriptors -> FP16 outside `impl->mtx`.
      lock.unlock();
      batch_half_descs.assign(static_cast<size_t>(b.total_descs) * static_cast<size_t>(desc_dim), 0u);
      for (size_t i = 0; i < b.kf_ids.size(); ++i) {
        const int kf = b.kf_ids[i];
        const int cnt = kf_desc_counts[kf];
        if (cnt <= 0) continue;
        const size_t src_floats = static_cast<size_t>(kf_desc_offsets[kf]) * static_cast<size_t>(desc_dim);
        const size_t dst_halves = static_cast<size_t>(b.kf_local_offsets[i]) * static_cast<size_t>(desc_dim);
        convertFloatToHalfArray(all_descs + src_floats, batch_half_descs.data() + dst_halves,
                                static_cast<size_t>(cnt) * static_cast<size_t>(desc_dim));
      }
      batch_pinfos.resize(b.pairs.size());
      batch_orig_idx.resize(b.pairs.size());
      for (size_t i = 0; i < b.pairs.size(); ++i) {
        batch_pinfos[i] = {b.pairs[i].offA, b.pairs[i].cntA, b.pairs[i].offB, b.pairs[i].cntB};
        batch_orig_idx[i] = b.pairs[i].orig_pair_idx;
      }
      for (int spin = 0; spin < 16 && impl->vio_pyr_waiters.load(std::memory_order_relaxed) > 0u; ++spin) {
        std::this_thread::sleep_for(std::chrono::microseconds(250));
      }
      lock.lock();
      if (!(*ready_flag)) return false;

      const size_t b_bytes = batch_half_descs.size() * sizeof(uint16_t);
      if (!ensureAndBindMnnBuffers(initial_chunk_cap, batch_half_descs.data(), b_bytes)) {
        trimBuffers();
        return false;
      }
      if (!dispatchPairsSlice(batch_pinfos.data(), batch_orig_idx.data(), batch_pinfos.size(),
                              batch_half_descs.data(), b_bytes)) {
        trimBuffers();
        return false;
      }
    }
  }

  trimBuffers();
  return true;
}

bool VkComputeHub::matchMnn64Batch(
    const float* all_descs,
    int total_descs,
    const int* kf_desc_offsets,
    const int* kf_desc_counts,
    const std::vector<std::pair<int, int>>& pairs,
    float min_dot,
    float max_ratio,
    int max_matches_per_pair,
    std::vector<std::vector<int>>& out_pair_matches) {
  for (int spin = 0; spin < 16 && impl_->vio_pyr_waiters.load(std::memory_order_relaxed) > 0u; ++spin) {
    std::this_thread::sleep_for(std::chrono::microseconds(250));
  }
  std::unique_lock<std::timed_mutex> lock(impl_->mtx);
  impl_->ensureInitializedLocked();
  if (!impl_->mnn64_ready) {
    VKHUB_LOGE("matchMnn64Batch FAILED: Vulkan mnn64 pipeline not ready");
    return false;
  }
  return matchMnnBatchCommon(
      impl_, lock, &impl_->mnn64_ready, kDescDim, impl_->mnn_pipe, impl_->mnn_pl, impl_->mnn_ds,
      all_descs, total_descs, kf_desc_offsets, kf_desc_counts,
      pairs, min_dot, max_ratio, max_matches_per_pair, out_pair_matches);
}

bool VkComputeHub::matchMnn128Batch(
    const float* all_descs,
    int total_descs,
    const int* kf_desc_offsets,
    const int* kf_desc_counts,
    const std::vector<std::pair<int, int>>& pairs,
    float min_dot,
    float max_ratio,
    int max_matches_per_pair,
    std::vector<std::vector<int>>& out_pair_matches) {
  for (int spin = 0; spin < 16 && impl_->vio_pyr_waiters.load(std::memory_order_relaxed) > 0u; ++spin) {
    std::this_thread::sleep_for(std::chrono::microseconds(250));
  }
  std::unique_lock<std::timed_mutex> lock(impl_->mtx);
  impl_->ensureInitializedLocked();
  if (!impl_->mnn128_ready) {
    VKHUB_LOGE("matchMnn128Batch FAILED: Vulkan mnn128 pipeline not ready");
    return false;
  }
  return matchMnnBatchCommon(
      impl_, lock, &impl_->mnn128_ready, 128, impl_->mnn128_pipe, impl_->mnn128_pl, impl_->mnn128_ds,
      all_descs, total_descs, kf_desc_offsets, kf_desc_counts,
      pairs, min_dot, max_ratio, max_matches_per_pair, out_pair_matches);
}

bool VkComputeHub::alignZnccBatch(
    const std::vector<FullImageView>& images,
    const std::vector<ZnccJob>& jobs,
    std::vector<ZnccResult>& out_results) {
  // Yield before locking if a live 60 Hz VIO pyramid build is already waiting on `impl_->mtx`.
  for (int spin = 0; spin < 16 && impl_->vio_pyr_waiters.load(std::memory_order_relaxed) > 0u; ++spin) {
    std::this_thread::sleep_for(std::chrono::microseconds(250));
  }
  std::unique_lock<std::timed_mutex> lock(impl_->mtx);
  impl_->ensureInitializedLocked();
  if (!impl_->zncc_ready) {
    VKHUB_LOGE("alignZnccBatch FAILED: Vulkan zncc pipeline not ready");
    return false;
  }

  out_results.assign(jobs.size(), ZnccResult{});
  if (jobs.empty() || images.empty()) return true;

  const bool live_vio = impl_->isLiveVioActive();
  const uint32_t max_dim = impl_->limits.maxImageDimension2D;
  const uint32_t max_layers_hw = std::max<uint32_t>(1u, impl_->limits.maxImageArrayLayers);

  std::vector<uint8_t> img_valid(images.size(), 0u);
  for (size_t i = 0; i < images.size(); ++i) {
    if (images[i].luma != nullptr && images[i].width > 0 && images[i].height > 0 &&
        static_cast<uint32_t>(images[i].width) <= max_dim &&
        static_cast<uint32_t>(images[i].height) <= max_dim) {
      img_valid[i] = 1u;
    }
  }

  std::vector<uint8_t> img_used(images.size(), 0u);
  std::vector<size_t> runnable_jobs;
  runnable_jobs.reserve(jobs.size());
  for (size_t j = 0; j < jobs.size(); ++j) {
    const int r = jobs[j].ref_img_idx;
    const int t = jobs[j].tgt_img_idx;
    if (r >= 0 && t >= 0 &&
        static_cast<size_t>(r) < images.size() && static_cast<size_t>(t) < images.size() &&
        img_valid[static_cast<size_t>(r)] && img_valid[static_cast<size_t>(t)]) {
      img_used[static_cast<size_t>(r)] = 1u;
      img_used[static_cast<size_t>(t)] = 1u;
      runnable_jobs.push_back(j);
    }
  }
  if (runnable_jobs.empty()) return true;

  // Group referenced images by unique (width, height).
  std::map<std::pair<int, int>, std::vector<int>> res_groups;
  for (size_t i = 0; i < images.size(); ++i) {
    if (!img_used[i]) continue;
    res_groups[{images[i].width, images[i].height}].push_back(static_cast<int>(i));
  }

  // Partition each resolution group into hardware-safe ImageChunks.
  // During live 60 Hz VIO (`live_vio == true`), micro-chunk to <= 4 layers/chunk (~11 MB) and
  // <= 2 chunks/pass (~22 MB, < 1.4 ms lock hold) so background loop-closure ZNCC never stalls
  // `vio-stereo` for 15-17 ms; Offline Post-Scan BA (`live_vio == false`) retains full 192/512 MB throughput.
  std::vector<ImageChunk> chunks;
  std::vector<int> img_to_chunk(images.size(), -1);
  size_t total_chunk_bytes = 0;

  for (const auto& kv : res_groups) {
    const uint32_t w = static_cast<uint32_t>(kv.first.first);
    const uint32_t h = static_cast<uint32_t>(kv.first.second);
    const size_t img_bytes = static_cast<size_t>(w) * static_cast<size_t>(h);
    const uint32_t max_layers_mem =
        static_cast<uint32_t>(std::max<size_t>(1u, kMaxBucketImgBytes / std::max<size_t>(1u, img_bytes)));
    uint32_t max_layers = std::min(max_layers_hw, max_layers_mem);
    if (live_vio) {
      max_layers = std::min<uint32_t>(max_layers, 4u);
    }

    const auto& idxs = kv.second;
    for (size_t off = 0; off < idxs.size(); off += max_layers) {
      const size_t cnt = std::min<size_t>(max_layers, idxs.size() - off);
      const int cid = static_cast<int>(chunks.size());
      ImageChunk ch;
      ch.width = w;
      ch.height = h;
      ch.image_indices.assign(idxs.begin() + static_cast<ptrdiff_t>(off),
                              idxs.begin() + static_cast<ptrdiff_t>(off + cnt));
      for (int idx : ch.image_indices) {
        img_to_chunk[static_cast<size_t>(idx)] = cid;
      }
      total_chunk_bytes += ch.totalBytes();
      chunks.push_back(std::move(ch));
    }
  }

  auto trimBuffers = [&]() {
    impl_->trimLargeBuf(impl_->buf_staging);
    impl_->trimLargeBuf(impl_->buf_img_meta);
    impl_->trimLargeBuf(impl_->buf_zncc_jobs);
    impl_->trimLargeBuf(impl_->buf_zncc_results);
  };

  const size_t eff_max_buckets = live_vio ? 2u : kMaxZnccBuckets;
  const size_t eff_max_pass_vram = live_vio ? (24u * 1024u * 1024u) : kMaxPassVramBytes;

  // Fast single-pass path (used for small live batches <= 24 MB and full Offline BA <= 512 MB).
  if (chunks.size() <= eff_max_buckets && total_chunk_bytes <= eff_max_pass_vram) {
    std::vector<int> all_ids(chunks.size());
    for (size_t i = 0; i < chunks.size(); ++i) all_ids[i] = static_cast<int>(i);
    const bool ok = impl_->executeZnccPass(images, chunks, all_ids, jobs, runnable_jobs, out_results);
    trimBuffers();
    return ok;
  }

  // Multi-pass chunk scheduling when >4 buckets or >512 MB of full-res images are referenced.
  struct PairGroup {
    int cA = 0;
    int cB = 0;
    std::vector<size_t> job_indices;
    bool done = false;
  };
  std::map<std::pair<int, int>, size_t> group_map;
  std::vector<PairGroup> groups;
  for (size_t j : runnable_jobs) {
    int cA = img_to_chunk[static_cast<size_t>(jobs[j].ref_img_idx)];
    int cB = img_to_chunk[static_cast<size_t>(jobs[j].tgt_img_idx)];
    if (cA > cB) std::swap(cA, cB);
    auto key = std::make_pair(cA, cB);
    auto it = group_map.find(key);
    if (it == group_map.end()) {
      const size_t gid = groups.size();
      group_map.emplace(key, gid);
      groups.push_back({cA, cB, {j}, false});
    } else {
      groups[it->second].job_indices.push_back(j);
    }
  }

  while (true) {
    // Pick largest remaining unprocessed chunk-pair group as the pass seed.
    int seed_g = -1;
    size_t seed_cnt = 0;
    for (size_t g = 0; g < groups.size(); ++g) {
      if (!groups[g].done && groups[g].job_indices.size() > seed_cnt) {
        seed_cnt = groups[g].job_indices.size();
        seed_g = static_cast<int>(g);
      }
    }
    if (seed_g < 0) break;

    std::vector<int> pass_chunks;
    std::vector<uint8_t> in_pass(chunks.size(), 0u);
    size_t pass_vram = 0;

    auto addChunk = [&](int cid) {
      if (!in_pass[static_cast<size_t>(cid)]) {
        in_pass[static_cast<size_t>(cid)] = 1u;
        pass_chunks.push_back(cid);
        pass_vram += chunks[static_cast<size_t>(cid)].totalBytes();
      }
    };
    addChunk(groups[static_cast<size_t>(seed_g)].cA);
    addChunk(groups[static_cast<size_t>(seed_g)].cB);

    // Greedily fill remaining bucket slots within VRAM budget to maximize covered jobs.
    while (pass_chunks.size() < eff_max_buckets) {
      int best_c = -1;
      size_t best_gain = 0;
      for (size_t c = 0; c < chunks.size(); ++c) {
        if (in_pass[c]) continue;
        if (pass_vram + chunks[c].totalBytes() > eff_max_pass_vram) continue;
        size_t gain = 0;
        for (const auto& grp : groups) {
          if (grp.done) continue;
          const bool a_ok = in_pass[static_cast<size_t>(grp.cA)] || (grp.cA == static_cast<int>(c));
          const bool b_ok = in_pass[static_cast<size_t>(grp.cB)] || (grp.cB == static_cast<int>(c));
          if (a_ok && b_ok) gain += grp.job_indices.size();
        }
        if (gain > best_gain) {
          best_gain = gain;
          best_c = static_cast<int>(c);
        }
      }
      if (best_c < 0) break;
      addChunk(best_c);
    }

    std::vector<size_t> pass_jobs;
    for (auto& grp : groups) {
      if (grp.done) continue;
      if (in_pass[static_cast<size_t>(grp.cA)] && in_pass[static_cast<size_t>(grp.cB)]) {
        pass_jobs.insert(pass_jobs.end(), grp.job_indices.begin(), grp.job_indices.end());
        grp.done = true;
      }
    }

    if (!impl_->executeZnccPass(images, chunks, pass_chunks, jobs, pass_jobs, out_results)) {
      trimBuffers();
      return false;
    }
    // Yield Vulkan lock between ZNCC passes whenever live 60 Hz VIO is active or waiting to build pyramids.
    if (impl_->vio_pyr_waiters.load(std::memory_order_relaxed) > 0u || live_vio) {
      lock.unlock();
      if (impl_->vio_pyr_waiters.load(std::memory_order_relaxed) > 0u) {
        for (int spin = 0; spin < 24 && impl_->vio_pyr_waiters.load(std::memory_order_relaxed) > 0u; ++spin) {
          std::this_thread::sleep_for(std::chrono::microseconds(250));
        }
      } else {
        std::this_thread::yield();
      }
      lock.lock();
      if (!impl_->zncc_ready) {
    VKHUB_LOGE("alignZnccBatch FAILED: Vulkan zncc pipeline not ready");
    return false;
  }
    }
  }

  trimBuffers();
  return true;
}

bool VkComputeHub::isLaserGateAvailable() {
  impl_->ensureInitialized();
  return impl_->uw_gate_ready || impl_->laser_ridge_ready;
}

bool VkComputeHub::runUwPlaneGatePhase1(
    const UwPlaneGateConfig& cfg,
    const std::function<bool(uint8_t* dstY, uint8_t* dstU, uint8_t* dstV)>& fillYuv,
    const std::vector<UwRayJob>& jobs,
    std::vector<UwRayResult>& out_results) {
  if (jobs.empty() || !fillYuv || cfg.uwYLen <= 0 || cfg.uwULen <= 0 || cfg.uwVLen <= 0) {
    return false;
  }
  impl_->ensureInitialized();
  if (!impl_->uw_gate_ready) {
    VKHUB_LOGE("runUwPlaneGatePhase1 FAILED: Vulkan uw_plane_gate pipeline not ready");
    flightSetStatus("UW_GATE", SubsysState::FAIL, "uw_plane_gate pipeline not ready (bypassed)");
    flightLogRateLimited("vk_uw_gate_nr", FlightLevel::FAIL, "UW_GATE", 5000,
                         "runUwPlaneGatePhase1 FAILED: uw_plane_gate pipeline not ready (pts=%zu)", jobs.size());
    return false;
  }
  // Dedicated laser lane lock + command pool/buffer/fence: runs concurrently with buildVioPyramids
  // without ever contending on impl_->mtx.
  std::unique_lock<std::timed_mutex> lock(impl_->laser_mtx, std::chrono::milliseconds(25));
  if (!lock.owns_lock()) {
    VKHUB_LOGE("runUwPlaneGatePhase1 FAILED: VkComputeHub::laser_mtx timed out after 25ms (pts=%zu)", jobs.size());
    flightSetStatus("UW_GATE", SubsysState::FAIL, "laser_mtx timed out (>25ms)");
    flightLogRateLimited("vk_uw_gate_mtx", FlightLevel::FAIL, "UW_GATE", 5000,
                         "runUwPlaneGatePhase1 FAILED: laser_mtx timed out after 25ms (pts=%zu)", jobs.size());
    return false;
  }
  if (!impl_->uw_gate_ready) {
    VKHUB_LOGE("runUwPlaneGatePhase1 FAILED: Vulkan uw_plane_gate pipeline not ready");
    return false;
  }

  const uint32_t rawCount = static_cast<uint32_t>(jobs.size());
  if (rawCount > impl_->limits.maxComputeWorkGroupCount[0]) {
    VKHUB_LOGE("runUwPlaneGatePhase1 FAILED: rawCount=%u exceeds maxComputeWorkGroupCount[0]=%u",
               rawCount, impl_->limits.maxComputeWorkGroupCount[0]);
    return false;
  }

  const size_t yBytes = (static_cast<size_t>(cfg.uwYLen) + 3u) & ~size_t(3u);
  const size_t uBytes = (static_cast<size_t>(cfg.uwULen) + 3u) & ~size_t(3u);
  const size_t vBytes = (static_cast<size_t>(cfg.uwVLen) + 3u) & ~size_t(3u);
  const size_t jobBytes = static_cast<size_t>(rawCount) * sizeof(UwRayJob);
  const size_t resBytes = static_cast<size_t>(rawCount) * sizeof(UwRayResult);

  if (!impl_->ensureBuf(impl_->buf_uw_y, std::max<size_t>(256u, yBytes),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
      !impl_->ensureBuf(impl_->buf_uw_u, std::max<size_t>(256u, uBytes),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
      !impl_->ensureBuf(impl_->buf_uw_v, std::max<size_t>(256u, vBytes),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
      !impl_->ensureBuf(impl_->buf_uw_jobs, std::max<size_t>(256u, jobBytes),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
      !impl_->ensureBuf(impl_->buf_uw_res, std::max<size_t>(256u, resBytes),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Readback)) {
    VKHUB_LOGE("runUwPlaneGatePhase1 FAILED: ensureBuf failed (pts=%u y=%zu u=%zu v=%zu)",
               rawCount, yBytes, uBytes, vBytes);
    return false;
  }

  auto* dstY = static_cast<uint8_t*>(impl_->buf_uw_y.mapped);
  auto* dstU = static_cast<uint8_t*>(impl_->buf_uw_u.mapped);
  auto* dstV = static_cast<uint8_t*>(impl_->buf_uw_v.mapped);
  if (!fillYuv(dstY, dstU, dstV)) return false;
  // Zero trailing alignment pad bytes so uint loads at the end are deterministic.
  for (size_t k = static_cast<size_t>(cfg.uwYLen); k < yBytes; ++k) dstY[k] = 0u;
  for (size_t k = static_cast<size_t>(cfg.uwULen); k < uBytes; ++k) dstU[k] = 0u;
  for (size_t k = static_cast<size_t>(cfg.uwVLen); k < vBytes; ++k) dstV[k] = 0u;

  std::memcpy(impl_->buf_uw_jobs.mapped, jobs.data(), jobBytes);
  impl_->flushBufRange(impl_->buf_uw_y, 0u, yBytes);
  impl_->flushBufRange(impl_->buf_uw_u, 0u, uBytes);
  impl_->flushBufRange(impl_->buf_uw_v, 0u, vBytes);
  impl_->flushBufRange(impl_->buf_uw_jobs, 0u, jobBytes);

  const GpuBuf* bufs[5] = {
      &impl_->buf_uw_y,
      &impl_->buf_uw_u,
      &impl_->buf_uw_v,
      &impl_->buf_uw_jobs,
      &impl_->buf_uw_res,
  };
  bool dirty = false;
  for (int i = 0; i < 5; ++i) {
    if (impl_->bound_uw_gen[i] != bufs[i]->gen) {
      dirty = true;
      break;
    }
  }
  if (dirty) {
    VkDescriptorBufferInfo binfos[5];
    VkWriteDescriptorSet writes[5];
    for (uint32_t i = 0; i < 5u; ++i) {
      binfos[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
      writes[i] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[i].dstSet = impl_->uw_gate_ds;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &binfos[i];
      impl_->bound_uw_gen[i] = bufs[i]->gen;
    }
    vkUpdateDescriptorSets(impl_->device, 5u, writes, 0, nullptr);
  }

  if (!impl_->beginLaserCmd()) {
    VKHUB_LOGE("runUwPlaneGatePhase1 FAILED: beginLaserCmd failed");
    return false;
  }
  const int64_t t_gpu0 = Impl::steadyNowNs();
  vkCmdBindPipeline(impl_->laser_cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->uw_gate_pipe);
  vkCmdBindDescriptorSets(impl_->laser_cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->uw_gate_pl,
                          0, 1, &impl_->uw_gate_ds, 0, nullptr);

  const UwPlaneGatePush pc{
      rawCount,
      cfg.uwW,
      cfg.uwH,
      cfg.yRowBase,
      cfg.uwYStride,
      cfg.uwYLen,
      cfg.uvRowBase,
      cfg.uwUvStride,
      cfg.uwUvPixStride,
      cfg.uwULen,
      cfg.uwVLen,
      cfg.mode,
      cfg.searchHalf,
      cfg.sh1,
      cfg.sh2,
      cfg.smR,
      cfg.stepChk,
      cfg.perpStep1,
      cfg.mergeSep,
      cfg.earlyExitCap,
      cfg.uwScale,
      0u,
  };
  vkCmdPushConstants(impl_->laser_cmd_buf, impl_->uw_gate_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                     0, sizeof(pc), &pc);
  vkCmdDispatch(impl_->laser_cmd_buf, rawCount, 1u, 1u);
  impl_->cmdComputeToHostBarrier(impl_->laser_cmd_buf);

  if (!impl_->submitLaserAndWait()) {
    VKHUB_LOGE("runUwPlaneGatePhase1 FAILED: submitLaserAndWait failed (pts=%u)", rawCount);
    flightSetStatus("UW_GATE", SubsysState::FAIL, "GPU submit/wait failed (pts=%u)", rawCount);
    flightLogRateLimited("vk_uw_gate_sub", FlightLevel::FAIL, "UW_GATE", 5000,
                         "runUwPlaneGatePhase1 FAILED: submitLaserAndWait failed (pts=%u)", rawCount);
    return false;
  }
  flightLogRecovered("vk_uw_gate_mtx", "UW_GATE", "runUwPlaneGatePhase1 GPU dispatch succeeded");
  flightLogRecovered("vk_uw_gate_sub", "UW_GATE", "runUwPlaneGatePhase1 GPU dispatch succeeded");
  impl_->invalidateBufRange(impl_->buf_uw_res, 0u, resBytes);

  out_results.resize(rawCount);
  std::memcpy(out_results.data(), impl_->buf_uw_res.mapped, resBytes);
  const double gpu_ms = static_cast<double>(Impl::steadyNowNs() - t_gpu0) * 1e-6;
  impl_->uw_gate_gpu_frames++;
  impl_->uw_gate_gpu_ms_sum += gpu_ms;
  if (impl_->uw_gate_gpu_frames == 1u || (impl_->uw_gate_gpu_frames % 120u) == 0u) {
    const double denom = (impl_->uw_gate_gpu_frames == 1u) ? 1.0 : 120.0;
    VKHUB_LOGI("GpuUwGate frames=%llu pts=%u band=%d..%d gpu=%.2fms",
               static_cast<unsigned long long>(impl_->uw_gate_gpu_frames),
               rawCount, cfg.yRowBase, cfg.yRowBase + (cfg.uwYLen / std::max(1, cfg.uwYStride)),
               impl_->uw_gate_gpu_ms_sum / denom);
    impl_->uw_gate_gpu_ms_sum = 0.0;
  }
  return true;
}

bool VkComputeHub::classifyLaserRidgePoints(
    const LaserRidgeConfig& cfg,
    const uint8_t* srcYPtr,
    const std::function<bool(uint8_t* dstY, uint8_t* dstU, uint8_t* dstV)>& fillYuv,
    const std::vector<LaserRidgePointIn>& pts,
    std::vector<int8_t>& out_codes) {
  if (pts.empty() || !fillYuv || cfg.yBandLen <= 0 || cfg.uvBandLen <= 0) {
    return false;
  }
  impl_->ensureInitialized();
  if (!impl_->laser_ridge_ready) {
    VKHUB_LOGE("classifyLaserRidgePoints FAILED: Vulkan laser_ridge_filter pipeline not ready");
    flightSetStatus("LASER_RIDGE", SubsysState::FAIL, "laser_ridge_filter pipeline not ready");
    flightLogRateLimited("vk_ridge_nr", FlightLevel::FAIL, "LASER_RIDGE", 5000,
                         "classifyLaserRidgePoints FAILED: pipeline not ready (pts=%zu)", pts.size());
    return false;
  }
  std::unique_lock<std::timed_mutex> lock(impl_->laser_mtx, std::chrono::milliseconds(25));
  if (!lock.owns_lock()) {
    VKHUB_LOGE("classifyLaserRidgePoints FAILED: VkComputeHub::laser_mtx timed out after 25ms (pts=%zu)", pts.size());
    flightSetStatus("LASER_RIDGE", SubsysState::FAIL, "laser_mtx timed out (>25ms)");
    flightLogRateLimited("vk_ridge_mtx", FlightLevel::FAIL, "LASER_RIDGE", 5000,
                         "classifyLaserRidgePoints FAILED: laser_mtx timed out after 25ms (pts=%zu)", pts.size());
    return false;
  }
  if (!impl_->laser_ridge_ready) {
    VKHUB_LOGE("classifyLaserRidgePoints FAILED: Vulkan laser_ridge_filter pipeline not ready");
    return false;
  }

  const uint32_t count = static_cast<uint32_t>(pts.size());
  const bool interleavedUv = (cfg.uvInterleaved == 1 || cfg.uvInterleaved == 2);
  const size_t yBytes = (static_cast<size_t>(cfg.yBandLen) + 3u) & ~size_t(3u);
  const size_t uBytes = (static_cast<size_t>(cfg.uvBandLen) + 3u) & ~size_t(3u);
  const size_t vBytes = interleavedUv ? 256u : uBytes;
  const size_t ptBytes = static_cast<size_t>(count) * sizeof(LaserRidgePointIn);
  const size_t codeBytes = static_cast<size_t>(count) * sizeof(int32_t);

  // Allocate Wide Y/U/V staging with MemKind::Readback (DEVICE_LOCAL | HOST_COHERENT | HOST_CACHED
  // on Adreno 740) so GPU reads at full speed AND DiodeRayV3 on CPU can zero-copy borrow it cached!
  impl_->cached_wide_valid = false;
  if (!impl_->ensureBuf(impl_->buf_wide_y, std::max<size_t>(256u, yBytes),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Readback) ||
      !impl_->ensureBuf(impl_->buf_wide_u, std::max<size_t>(256u, uBytes),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Readback) ||
      !impl_->ensureBuf(impl_->buf_wide_v, std::max<size_t>(256u, vBytes),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Readback) ||
      !impl_->ensureBuf(impl_->buf_ridge_pts, std::max<size_t>(256u, ptBytes),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
      !impl_->ensureBuf(impl_->buf_ridge_codes, std::max<size_t>(256u, codeBytes),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Readback)) {
    VKHUB_LOGE("classifyLaserRidgePoints FAILED: ensureBuf failed (pts=%u y=%zu uv=%zu)",
               count, yBytes, uBytes);
    return false;
  }

  auto* dstY = static_cast<uint8_t*>(impl_->buf_wide_y.mapped);
  auto* dstU = static_cast<uint8_t*>(impl_->buf_wide_u.mapped);
  auto* dstV = interleavedUv ? nullptr : static_cast<uint8_t*>(impl_->buf_wide_v.mapped);
  if (!fillYuv(dstY, dstU, dstV)) return false;
  for (size_t k = static_cast<size_t>(cfg.yBandLen); k < yBytes; ++k) dstY[k] = 0u;
  for (size_t k = static_cast<size_t>(cfg.uvBandLen); k < uBytes; ++k) dstU[k] = 0u;
  if (dstV) {
    for (size_t k = static_cast<size_t>(cfg.uvBandLen); k < vBytes; ++k) dstV[k] = 0u;
  }

  std::memcpy(impl_->buf_ridge_pts.mapped, pts.data(), ptBytes);
  impl_->flushBufRange(impl_->buf_wide_y, 0u, yBytes);
  impl_->flushBufRange(impl_->buf_wide_u, 0u, uBytes);
  if (dstV) impl_->flushBufRange(impl_->buf_wide_v, 0u, vBytes);
  impl_->flushBufRange(impl_->buf_ridge_pts, 0u, ptBytes);

  // Record cached Wide YUV band metadata for instant DiodeRayV3 reuse on the exact same frame.
  // For interleaved NV12/NV21 (`uvInterleaved` 1 or 2), expose exact U and V pointers into the
  // single staged `dstU` plane so DiodeRayV3 stays zero-copy with half the gralloc memcpy traffic!
  const uint8_t* cachedU = dstU;
  const uint8_t* cachedV = dstV;
  int cachedUvLen = cfg.uvBandLen;
  if (cfg.uvInterleaved == 1 && cfg.uvBandLen > 1) {
    cachedU = dstU;
    cachedV = dstU + 1;
    cachedUvLen = cfg.uvBandLen - 1;
  } else if (cfg.uvInterleaved == 2 && cfg.uvBandLen > 1) {
    cachedU = dstU + 1;
    cachedV = dstU;
    cachedUvLen = cfg.uvBandLen - 1;
  }
  impl_->cached_wide_src_y = srcYPtr;
  impl_->cached_wide_band = CachedWideYuvBand{
      dstY, cachedU, cachedV,
      cfg.yRowBase, cfg.yRowHi, cfg.yBandLen,
      cfg.uvRowBase, cfg.uvRowHi, cachedUvLen,
      cfg.width, cfg.height, cfg.yStride, cfg.uvStride, cfg.uvPixStride,
  };
  impl_->cached_wide_valid = (srcYPtr != nullptr);

  const GpuBuf* bufs[5] = {
      &impl_->buf_wide_y,
      &impl_->buf_wide_u,
      &impl_->buf_wide_v,
      &impl_->buf_ridge_pts,
      &impl_->buf_ridge_codes,
  };
  bool dirty = false;
  for (int i = 0; i < 5; ++i) {
    if (impl_->bound_ridge_gen[i] != bufs[i]->gen) {
      dirty = true;
      break;
    }
  }
  if (dirty) {
    VkDescriptorBufferInfo binfos[5];
    VkWriteDescriptorSet writes[5];
    for (uint32_t i = 0; i < 5u; ++i) {
      binfos[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
      writes[i] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[i].dstSet = impl_->laser_ridge_ds;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &binfos[i];
      impl_->bound_ridge_gen[i] = bufs[i]->gen;
    }
    vkUpdateDescriptorSets(impl_->device, 5u, writes, 0, nullptr);
  }

  if (!impl_->beginLaserCmd()) {
    VKHUB_LOGE("classifyLaserRidgePoints FAILED: beginLaserCmd failed");
    return false;
  }
  const int64_t t_gpu0 = Impl::steadyNowNs();
  vkCmdBindPipeline(impl_->laser_cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->laser_ridge_pipe);
  vkCmdBindDescriptorSets(impl_->laser_cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->laser_ridge_pl,
                          0, 1, &impl_->laser_ridge_ds, 0, nullptr);

  const LaserRidgePush pc{
      count,
      cfg.width,
      cfg.height,
      cfg.yRowBase,
      cfg.yStride,
      cfg.yBandLen,
      cfg.uvRowBase,
      cfg.uvStride,
      cfg.uvPixStride,
      cfg.uvBandLen,
      cfg.coreOff,
      cfg.midDist,
      cfg.shDist,
      cfg.shOuter,
      cfg.mode,
      cfg.uvInterleaved,
  };
  vkCmdPushConstants(impl_->laser_cmd_buf, impl_->laser_ridge_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                     0, sizeof(pc), &pc);
  const uint32_t wgX = (count + 63u) / 64u;
  vkCmdDispatch(impl_->laser_cmd_buf, wgX, 1u, 1u);
  impl_->cmdComputeToHostBarrier(impl_->laser_cmd_buf);

  if (!impl_->submitLaserAndWait()) {
    VKHUB_LOGE("classifyLaserRidgePoints FAILED: submitLaserAndWait failed (pts=%u)", count);
    return false;
  }
  impl_->invalidateBuf(impl_->buf_ridge_codes);

  const auto* src_codes = static_cast<const int32_t*>(impl_->buf_ridge_codes.mapped);
  out_codes.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    out_codes[i] = static_cast<int8_t>(src_codes[i]);
  }
  const double gpu_ms = static_cast<double>(Impl::steadyNowNs() - t_gpu0) * 1e-6;
  impl_->ridge_gpu_frames++;
  impl_->ridge_gpu_ms_sum += gpu_ms;
  if (impl_->ridge_gpu_frames == 1u || (impl_->ridge_gpu_frames % 120u) == 0u) {
    const double denom = (impl_->ridge_gpu_frames == 1u) ? 1.0 : 120.0;
    VKHUB_LOGI("GpuLaserRidge frames=%llu pts=%u band=%d..%d gpu=%.2fms",
               static_cast<unsigned long long>(impl_->ridge_gpu_frames),
               count, cfg.yRowBase, cfg.yRowHi,
               impl_->ridge_gpu_ms_sum / denom);
    impl_->ridge_gpu_ms_sum = 0.0;
  }
  return true;
}

bool VkComputeHub::tryBorrowCachedWideYuvBand(
    const uint8_t* srcYPtr,
    int width,
    int height,
    int yStride,
    int uvStride,
    int uvPixStride,
    int needYRowLo,
    int needYRowHi,
    CachedWideYuvBand& out_band) {
  if (!srcYPtr) return false;
  std::unique_lock<std::timed_mutex> lock(impl_->laser_mtx, std::chrono::milliseconds(5));
  if (!lock.owns_lock()) return false;
  if (!impl_->cached_wide_valid || impl_->cached_wide_src_y != srcYPtr) return false;
  const auto& b = impl_->cached_wide_band;
  if (!b.y || !b.u || !b.v || b.width != width || b.height != height ||
      b.yStride != yStride || b.uvStride != uvStride || b.uvPixStride != uvPixStride) {
    return false;
  }
  if (needYRowLo < b.yRowBase || needYRowHi > b.yRowHi) return false;
  out_band = b;
  return true;
}

bool VkComputeHub::estimateVoxelCameraNormalsGpu(
    size_t hash_capacity,
    const std::function<void(VoxelHashSlot* dst)>& fill_hash_slots,
    const int32_t* vox_coords3,
    const float* out_xyz_m,
    const float* out_cam_m,
    const float* out_weights,
    int count,
    float vox_m,
    std::vector<float>& out_normals) {
  if (count <= 0 || !fill_hash_slots || !vox_coords3 || !out_xyz_m || !out_cam_m || !out_weights ||
      hash_capacity == 0u || (hash_capacity & (hash_capacity - 1u)) != 0u) {
    return false;
  }
  if (!impl_->init_done.load(std::memory_order_acquire)) {
    std::lock_guard<std::timed_mutex> init_lk(impl_->mtx);
    impl_->ensureInitializedLocked();
  }
  std::lock_guard<std::timed_mutex> lock(impl_->mtx);
  if (!impl_->voxel_normals_ready) {
    VKHUB_LOGE("estimateVoxelCameraNormalsGpu FAILED: Vulkan 1.3 voxel normal pipelines not ready");
    return false;
  }

  const auto t0 = std::chrono::steady_clock::now();
  const size_t n = static_cast<size_t>(count);
  const size_t hash_bytes = hash_capacity * sizeof(VoxelHashSlot);
  const size_t vec4_bytes = n * 16u;
  const size_t max_ssbo = std::min<size_t>(impl_->limits.maxStorageBufferRange, kMaxSafeSsboBytes);
  if (hash_bytes > max_ssbo || vec4_bytes > max_ssbo) {
    VKHUB_LOGE("estimateVoxelCameraNormalsGpu FAILED: SSBO size exceeds limit (hash=%zu vec4=%zu max=%zu)",
               hash_bytes, vec4_bytes, max_ssbo);
    return false;
  }

  GpuBuf buf_hash, buf_coords, buf_pos_w, buf_cam, buf_raw_n, buf_smooth_n;
  struct BufGuard {
    Impl* impl;
    GpuBuf* bufs[6];
    ~BufGuard() {
      for (GpuBuf* b : bufs) impl->freeBuf(*b);
    }
  } guard{impl_, {&buf_hash, &buf_coords, &buf_pos_w, &buf_cam, &buf_raw_n, &buf_smooth_n}};

  if (!impl_->ensureBuf(buf_hash, hash_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
      !impl_->ensureBuf(buf_coords, vec4_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
      !impl_->ensureBuf(buf_pos_w, vec4_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
      !impl_->ensureBuf(buf_cam, vec4_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Upload) ||
      !impl_->ensureBuf(buf_raw_n, vec4_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::DeviceLocal) ||
      !impl_->ensureBuf(buf_smooth_n, vec4_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Readback)) {
    VKHUB_LOGE("estimateVoxelCameraNormalsGpu FAILED: buffer allocation failed for %d voxels", count);
    return false;
  }

  fill_hash_slots(static_cast<VoxelHashSlot*>(buf_hash.mapped));
  auto* dst_coords = static_cast<int32_t*>(buf_coords.mapped);
  auto* dst_pos_w = static_cast<float*>(buf_pos_w.mapped);
  auto* dst_cam = static_cast<float*>(buf_cam.mapped);
  for (size_t i = 0; i < n; ++i) {
    const size_t i3 = i * 3u;
    const size_t i4 = i * 4u;
    dst_coords[i4 + 0u] = vox_coords3[i3 + 0u];
    dst_coords[i4 + 1u] = vox_coords3[i3 + 1u];
    dst_coords[i4 + 2u] = vox_coords3[i3 + 2u];
    dst_coords[i4 + 3u] = 0;
    dst_pos_w[i4 + 0u] = out_xyz_m[i3 + 0u];
    dst_pos_w[i4 + 1u] = out_xyz_m[i3 + 1u];
    dst_pos_w[i4 + 2u] = out_xyz_m[i3 + 2u];
    dst_pos_w[i4 + 3u] = std::min(16.0f, out_weights[i]);
    dst_cam[i4 + 0u] = out_cam_m[i3 + 0u];
    dst_cam[i4 + 1u] = out_cam_m[i3 + 1u];
    dst_cam[i4 + 2u] = out_cam_m[i3 + 2u];
    dst_cam[i4 + 3u] = 0.0f;
  }
  impl_->flushBufRange(buf_hash, 0u, hash_bytes);
  impl_->flushBufRange(buf_coords, 0u, vec4_bytes);
  impl_->flushBufRange(buf_pos_w, 0u, vec4_bytes);
  impl_->flushBufRange(buf_cam, 0u, vec4_bytes);

  const VkDescriptorBufferInfo binfos[6] = {
      {buf_hash.buf, 0, VK_WHOLE_SIZE},
      {buf_coords.buf, 0, VK_WHOLE_SIZE},
      {buf_pos_w.buf, 0, VK_WHOLE_SIZE},
      {buf_cam.buf, 0, VK_WHOLE_SIZE},
      {buf_raw_n.buf, 0, VK_WHOLE_SIZE},
      {buf_smooth_n.buf, 0, VK_WHOLE_SIZE},
  };
  VkWriteDescriptorSet writes[11];
  for (uint32_t i = 0; i < 5u; ++i) {
    writes[i] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
    writes[i].dstSet = impl_->voxel_norm_ds;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1u;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &binfos[i];
  }
  for (uint32_t i = 0; i < 6u; ++i) {
    writes[5u + i] = vkInit<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
    writes[5u + i].dstSet = impl_->voxel_smooth_ds;
    writes[5u + i].dstBinding = i;
    writes[5u + i].descriptorCount = 1u;
    writes[5u + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[5u + i].pBufferInfo = &binfos[i];
  }
  vkUpdateDescriptorSets(impl_->device, 11u, writes, 0, nullptr);

  const auto t1 = std::chrono::steady_clock::now();
  if (!impl_->beginCmd()) return false;

  const float sigma2 = std::max(1e-8f, (2.2f * vox_m) * (2.2f * vox_m));
  const float inv_two_sigma2 = 0.5f / sigma2;
  const uint32_t hash_mask = static_cast<uint32_t>(hash_capacity - 1u);
  const uint32_t max_wg_x = std::min<uint32_t>(impl_->limits.maxComputeWorkGroupCount[0], 65535u);
  const uint32_t max_chunk = max_wg_x * 64u;

  // Pass 1: 27/125-neighbor PCA camera-oriented normals
  vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->voxel_norm_pipe);
  vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->voxel_norm_pl,
                          0u, 1u, &impl_->voxel_norm_ds, 0u, nullptr);
  for (uint32_t off = 0u; off < static_cast<uint32_t>(count); off += max_chunk) {
    const uint32_t chunk = std::min<uint32_t>(max_chunk, static_cast<uint32_t>(count) - off);
    const VoxelNormalsPush pc{off, chunk, hash_mask, inv_two_sigma2};
    vkCmdPushConstants(impl_->cmd_buf, impl_->voxel_norm_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(pc), &pc);
    vkCmdDispatch(impl_->cmd_buf, (chunk + 63u) / 64u, 1u, 1u);
  }

  impl_->cmdComputeToComputeBarrier(impl_->cmd_buf);

  // Pass 2: 26-neighbor bilateral crease-preserving normal smoothing
  vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->voxel_smooth_pipe);
  vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->voxel_smooth_pl,
                          0u, 1u, &impl_->voxel_smooth_ds, 0u, nullptr);
  for (uint32_t off = 0u; off < static_cast<uint32_t>(count); off += max_chunk) {
    const uint32_t chunk = std::min<uint32_t>(max_chunk, static_cast<uint32_t>(count) - off);
    const VoxelNormalsPush pc{off, chunk, hash_mask, inv_two_sigma2};
    vkCmdPushConstants(impl_->cmd_buf, impl_->voxel_smooth_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(pc), &pc);
    vkCmdDispatch(impl_->cmd_buf, (chunk + 63u) / 64u, 1u, 1u);
  }

  impl_->cmdComputeToHostBarrier(impl_->cmd_buf);
  if (!impl_->submitAndWait()) {
    VKHUB_LOGE("estimateVoxelCameraNormalsGpu FAILED: Vulkan submit/wait failed for %d voxels", count);
    return false;
  }

  const auto t2 = std::chrono::steady_clock::now();
  impl_->invalidateBufRange(buf_smooth_n, 0u, vec4_bytes);
  const auto* src_n = static_cast<const float*>(buf_smooth_n.mapped);
  out_normals.resize(n * 3u);
  for (size_t i = 0; i < n; ++i) {
    const size_t i3 = i * 3u;
    const size_t i4 = i * 4u;
    out_normals[i3 + 0u] = src_n[i4 + 0u];
    out_normals[i3 + 1u] = src_n[i4 + 1u];
    out_normals[i3 + 2u] = src_n[i4 + 2u];
  }
  const auto t3 = std::chrono::steady_clock::now();
  VKHUB_LOGI("estimateVoxelCameraNormalsGpu: %d voxels (hashCap=%zu) in %.2f ms (up=%.2f gpu=%.2f read=%.2f)",
             count, hash_capacity,
             std::chrono::duration<double, std::milli>(t3 - t0).count(),
             std::chrono::duration<double, std::milli>(t1 - t0).count(),
             std::chrono::duration<double, std::milli>(t2 - t1).count(),
             std::chrono::duration<double, std::milli>(t3 - t2).count());
  return true;
}

}  // namespace supervins

extern "C" void vk_compute_hub_set_pipeline_cache_path(const char* path) {
  std::lock_guard<std::mutex> lk(supervins::g_pipe_cache_path_mtx);
  supervins::g_pipe_cache_path_override = (path && path[0]) ? std::string(path) : std::string();
}

#endif  // __ANDROID__ && !VIO_LOOP_HOST_TEST && !GLOBAL_RACO_BA_HOST_TEST
