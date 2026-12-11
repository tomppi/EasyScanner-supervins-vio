#include "splatrender/palette_assigner.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "palette_assign_comp.spv.h"
#include "palette_assign_fast_comp.spv.h"
#include "palette_assign_lanes_comp.spv.h"
#include "palette_assign_tiled_comp.spv.h"
#include "palette_assign_vec4_comp.spv.h"

namespace splatrender {
namespace {

using splatcore::Status;

constexpr std::size_t kPointBytes = sizeof(float) * splatcore::kSh1Dims;

struct Push {
    std::uint32_t base;
    std::uint32_t count;
    std::uint32_t k;
    std::uint32_t stride;
};

void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                    VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = src_stage;
    barrier.srcAccessMask = src_access;
    barrier.dstStageMask = dst_stage;
    barrier.dstAccessMask = dst_access;
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

}  // namespace

Status PaletteAssigner::init(Context& context, std::size_t max_points, std::uint32_t max_k,
                             std::uint32_t workgroup_size, PaletteKernel kernel, std::uint32_t tile) {
    destroy();
    if (max_points == 0 || max_k == 0 || max_k > splatcore::kMaxPaletteSize || workgroup_size == 0) {
        return Status::failure("palette assigner: bad capacity");
    }
    m_context = &context;
    m_workgroup = workgroup_size;
    m_max_k = max_k;
    const std::size_t range_points = context.max_storage_buffer_range() / kPointBytes;
    m_slice_points = std::min(max_points, range_points);
    const VkDeviceSize point_bytes = static_cast<VkDeviceSize>(m_slice_points) * kPointBytes;
    const std::uint32_t max_stride = (max_k + 7u) & ~7u;
    const VkDeviceSize centroid_bytes =
        static_cast<VkDeviceSize>(max_stride) * (splatcore::kSh1Dims + 1) * 4u;
    const VkDeviceSize label_bytes = static_cast<VkDeviceSize>(m_slice_points) * 4u;
    VmaAllocator a = context.allocator();
    constexpr VmaAllocationCreateFlags kUpload =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    constexpr VmaAllocationCreateFlags kReadback =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    constexpr VkBufferUsageFlags kStorageDst =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    for (Status s : {m_points.init(a, point_bytes, kStorageDst),
                     m_points_staging.init(a, point_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kUpload),
                     m_centroids.init(a, centroid_bytes, kStorageDst),
                     m_centroids_staging.init(a, centroid_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kUpload),
                     m_labels.init(a, label_bytes,
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                     m_labels_readback.init(a, label_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kReadback)}) {
        if (!s.ok()) return s;
    }

    const VkDevice device = context.device();
    const std::array bindings = {storage_binding(0, VK_SHADER_STAGE_COMPUTE_BIT),
                                 storage_binding(1, VK_SHADER_STAGE_COMPUTE_BIT),
                                 storage_binding(2, VK_SHADER_STAGE_COMPUTE_BIT)};
    if (Status s = m_layout.init(device, bindings); !s.ok()) return s;
    const std::array sizes = {VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}};
    if (Status s = m_pool.init(device, sizes, 1); !s.ok()) return s;
    splatcore::Result<VkDescriptorSet> set = m_pool.allocate(m_layout.handle());
    if (!set) return Status::failure(set.error());
    m_set = set.value();
    write_buffer_descriptor(device, m_set, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, m_points.handle());
    write_buffer_descriptor(device, m_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, m_centroids.handle());
    write_buffer_descriptor(device, m_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, m_labels.handle());

    const std::array set_layouts = {m_layout.handle()};
    ComputePipelineCreateInfo info;
    const std::array tile_constant = {tile};
    if (kernel == PaletteKernel::tiled) {
        if (tile == 0) return Status::failure("palette assigner: bad tile");
        info.spirv = std::span(k_palette_assign_tiled_comp_spv);
        info.constants = tile_constant;
    } else if (kernel == PaletteKernel::fast) {
        info.spirv = std::span(k_palette_assign_fast_comp_spv);
    } else if (kernel == PaletteKernel::lanes) {
        info.spirv = std::span(k_palette_assign_lanes_comp_spv);
    } else if (kernel == PaletteKernel::vec4) {
        info.spirv = std::span(k_palette_assign_vec4_comp_spv);
    } else {
        info.spirv = std::span(k_palette_assign_comp_spv);
    }
    info.push_constant_bytes = sizeof(Push);
    info.set_layouts = set_layouts;
    info.workgroup_size = workgroup_size;
    if (Status s = m_pipeline.init_compute(device, info); !s.ok()) return s;

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = context.queue_family();
    if (vkCreateCommandPool(device, &pool_info, nullptr, &m_cmd_pool) != VK_SUCCESS) {
        return Status::failure("palette assigner: command pool creation failed");
    }
    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool = m_cmd_pool;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device, &alloc_info, &m_cmd) != VK_SUCCESS) {
        return Status::failure("palette assigner: command buffer allocation failed");
    }
    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(device, &fence_info, nullptr, &m_fence) != VK_SUCCESS) {
        return Status::failure("palette assigner: fence creation failed");
    }
    VkQueryPoolCreateInfo query_info{};
    query_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    query_info.queryCount = 2;
    if (vkCreateQueryPool(device, &query_info, nullptr, &m_queries) != VK_SUCCESS) {
        return Status::failure("palette assigner: query pool creation failed");
    }
    return Status::success();
}

void PaletteAssigner::destroy() {
    if (m_context != nullptr) {
        const VkDevice device = m_context->device();
        if (m_queries != VK_NULL_HANDLE) vkDestroyQueryPool(device, m_queries, nullptr);
        if (m_fence != VK_NULL_HANDLE) vkDestroyFence(device, m_fence, nullptr);
        if (m_cmd_pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, m_cmd_pool, nullptr);
    }
    m_queries = VK_NULL_HANDLE;
    m_fence = VK_NULL_HANDLE;
    m_cmd_pool = VK_NULL_HANDLE;
    m_cmd = VK_NULL_HANDLE;
    m_pipeline.destroy();
    m_pool.destroy();
    m_layout.destroy();
    m_set = VK_NULL_HANDLE;
    for (Buffer* b :
         {&m_points, &m_points_staging, &m_centroids, &m_centroids_staging, &m_labels, &m_labels_readback}) {
        b->destroy();
    }
    m_context = nullptr;
    m_slice_points = 0;
    m_max_k = 0;
}

Status PaletteAssigner::assign(const float* points, std::size_t n, const splatcore::CentroidSoa& soa,
                               std::uint16_t* labels) {
    if (m_context == nullptr) return Status::failure("palette assigner: not initialised");
    if (soa.k == 0 || soa.k > m_max_k || soa.stride < soa.k)
        return Status::failure("palette assigner: bad palette");
    const auto start = std::chrono::steady_clock::now();
    // Centroids once per call: 9 rows of `stride`, then the half norms.
    m_centroid_bytes = static_cast<std::size_t>(soa.stride) * (splatcore::kSh1Dims + 1) * sizeof(float);
    auto* dst = static_cast<char*>(m_centroids_staging.mapped());
    std::memcpy(dst, soa.c.data(), soa.c.size() * sizeof(float));
    std::memcpy(dst + soa.c.size() * sizeof(float), soa.half_norm.data(),
                soa.half_norm.size() * sizeof(float));
    m_centroids_dirty = true;
    // Submits bounded by pairs (points x k), so one call never queues long GPU work ahead of a frame.
    const auto by_pairs = static_cast<std::size_t>(std::max<std::uint64_t>(1024, m_pairs_per_submit / soa.k));
    const std::size_t slice = std::min(m_slice_points, by_pairs);
    for (std::size_t s0 = 0; s0 < n; s0 += slice) {
        const std::size_t sn = std::min(slice, n - s0);
        if (Status s = run_slice(points + s0 * splatcore::kSh1Dims, sn, soa.k, soa.stride); !s.ok()) return s;
        m_labels_readback.invalidate();
        const auto* out = static_cast<const std::uint32_t*>(m_labels_readback.mapped());
        for (std::size_t i = 0; i < sn; ++i) labels[s0 + i] = static_cast<std::uint16_t>(out[i]);
    }
    ++m_calls;
    m_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return Status::success();
}

Status PaletteAssigner::run_slice(const float* points, std::size_t n, std::uint32_t k, std::uint32_t stride) {
    const VkDevice device = m_context->device();
    const VkDeviceSize point_bytes = static_cast<VkDeviceSize>(n) * kPointBytes;
    std::memcpy(m_points_staging.mapped(), points, static_cast<std::size_t>(point_bytes));

    vkResetCommandBuffer(m_cmd, 0);
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(m_cmd, &begin_info);
    vkCmdResetQueryPool(m_cmd, m_queries, 0, 2);
    vkCmdWriteTimestamp2(m_cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, m_queries, 0);
    const VkBufferCopy point_region{0, 0, point_bytes};
    vkCmdCopyBuffer(m_cmd, m_points_staging.handle(), m_points.handle(), 1, &point_region);
    if (m_centroids_dirty) {
        const VkBufferCopy centroid_region{0, 0, static_cast<VkDeviceSize>(m_centroid_bytes)};
        vkCmdCopyBuffer(m_cmd, m_centroids_staging.handle(), m_centroids.handle(), 1, &centroid_region);
        m_centroids_dirty = false;
    }
    memory_barrier(m_cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    vkCmdBindPipeline(m_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline.handle());
    vkCmdBindDescriptorSets(m_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline.layout(), 0, 1, &m_set, 0,
                            nullptr);
    // Dispatches of at most maxComputeWorkGroupCount[0] workgroups (the 830 runs more without error;
    // others may drop them silently, CLAUDE.md).
    const std::size_t per_dispatch =
        static_cast<std::size_t>(m_context->max_compute_workgroup_count_x()) * m_workgroup;
    for (std::size_t b = 0; b < n; b += per_dispatch) {
        const std::size_t count = std::min(per_dispatch, n - b);
        const Push push{static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(count), k, stride};
        vkCmdPushConstants(m_cmd, m_pipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(m_cmd, static_cast<std::uint32_t>((count + m_workgroup - 1) / m_workgroup), 1, 1);
    }
    memory_barrier(m_cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    const VkBufferCopy label_region{0, 0, static_cast<VkDeviceSize>(n) * 4u};
    vkCmdCopyBuffer(m_cmd, m_labels.handle(), m_labels_readback.handle(), 1, &label_region);
    memory_barrier(m_cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    vkCmdWriteTimestamp2(m_cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, m_queries, 1);
    vkEndCommandBuffer(m_cmd);

    VkCommandBufferSubmitInfo cmd_info{};
    cmd_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cmd_info.commandBuffer = m_cmd;
    VkSubmitInfo2 submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit_info.commandBufferInfoCount = 1;
    submit_info.pCommandBufferInfos = &cmd_info;
    vkResetFences(device, 1, &m_fence);
    VkResult submitted = VK_SUCCESS;
    {
        const std::lock_guard<std::mutex> lock(m_context->queue_mutex());
        submitted = vkQueueSubmit2(m_context->queue(), 1, &submit_info, m_fence);
    }
    if (submitted != VK_SUCCESS) {
        return Status::failure("palette assigner: submit failed");
    }
    // A submit carries ~50 ms of work: 5 s means something is wrong (hang, device lost). The caller
    // then stops using the GPU; the fence is waited out before anything is reused or destroyed.
    const VkResult waited = vkWaitForFences(device, 1, &m_fence, VK_TRUE, 5'000'000'000ull);
    if (waited != VK_SUCCESS) {
        if (waited == VK_TIMEOUT) vkWaitForFences(device, 1, &m_fence, VK_TRUE, UINT64_MAX);
        return Status::failure("palette assigner: fence wait failed or timed out");
    }
    std::uint64_t stamps[2] = {};
    if (vkGetQueryPoolResults(device, m_queries, 0, 2, sizeof(stamps), stamps, sizeof(std::uint64_t),
                              VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        m_gpu_ms += static_cast<double>(stamps[1] - stamps[0]) * m_context->timestamp_period_ns() / 1e6;
    }
    ++m_submits;
    return Status::success();
}

splatcore::PaletteAssigner PaletteAssigner::as_assigner() {
    return [this](const float* points, std::size_t n, const splatcore::CentroidSoa& soa,
                  std::uint16_t* labels) { return assign(points, n, soa, labels).ok(); };
}

Status PaletteAssigner::verify() {
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 0.05f);
    const std::size_t n = 4096;
    const auto quantize = [&]() { return std::round(normal(rng) * 127.0f) / 127.0f; };  // snorm8 steps: ties
    std::vector<float> points(n * splatcore::kSh1Dims), base(200 * splatcore::kSh1Dims);
    for (float& v : points) v = quantize();
    for (float& v : base) v = quantize();
    std::vector<float> centroids(base);
    centroids.insert(centroids.end(), base.begin(), base.end());               // every entry twice
    centroids.resize(centroids.size() + 3 * splatcore::kSh1Dims, 0.0f);        // zero entries; k = 403
    std::copy_n(centroids.begin(), 50 * splatcore::kSh1Dims, points.begin());  // points on entries
    const auto k = static_cast<std::uint32_t>(centroids.size() / splatcore::kSh1Dims);
    if (k > m_max_k) return Status::failure("palette assigner: verify needs k " + std::to_string(k));
    std::vector<std::uint16_t> cpu(n), gpu(n);
    splatcore::assign_nearest(points.data(), n, centroids.data(), k, cpu.data(), nullptr, 1);
    splatcore::CentroidSoa soa;
    splatcore::fill_centroid_soa(soa, centroids.data(), k);
    if (Status s = assign(points.data(), n, soa, gpu.data()); !s.ok()) return s;
    std::size_t differ = 0;
    for (std::size_t i = 0; i < n; ++i) differ += cpu[i] != gpu[i];
    if (differ != 0) {
        return Status::failure("palette assigner: " + std::to_string(differ) + " of " + std::to_string(n) +
                               " labels differ from the CPU kernel");
    }
    return Status::success();
}

void PaletteAssignService::attach(Context* context) {
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_assigner.reset();
    m_context = context;
    m_disabled = false;
    m_note = context != nullptr ? "" : "no GPU context";
}

void PaletteAssignService::detach(const Context* context) {
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (context != m_context) return;
    m_assigner.reset();
    m_context = nullptr;
    m_note = "no GPU context";
}

splatcore::PaletteAssigner PaletteAssignService::hook() {
    return [this](const float* points, std::size_t n, const splatcore::CentroidSoa& soa,
                  std::uint16_t* labels) { return assign(points, n, soa, labels); };
}

void PaletteAssignService::reset_counters() {
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_gpu_calls = 0;
    m_declined = 0;
    m_small = 0;
    m_gpu_ms = 0.0;
    m_wall_ms = 0.0;
}

void PaletteAssignService::set_min_pairs_per_call(std::uint64_t pairs) {
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_min_pairs = pairs;
}

std::uint64_t PaletteAssignService::small_calls() const {
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_small;
}

double PaletteAssignService::gpu_ms() const {
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_gpu_ms;
}

double PaletteAssignService::wall_ms() const {
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_wall_ms;
}

std::uint64_t PaletteAssignService::gpu_calls() const {
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_gpu_calls;
}

std::uint64_t PaletteAssignService::declined_calls() const {
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_declined;
}

std::string PaletteAssignService::note() const {
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_note;
}

bool PaletteAssignService::assign(const float* points, std::size_t n, const splatcore::CentroidSoa& soa,
                                  std::uint16_t* labels) {
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (m_context == nullptr || m_disabled) {
        ++m_declined;
        return false;
    }
    if (static_cast<std::uint64_t>(n) * soa.k < m_min_pairs) {
        ++m_declined;
        ++m_small;
        return false;
    }
    if (!m_assigner) {
        auto assigner = std::make_unique<PaletteAssigner>();
        // 128 Ki points per slice: ~4.7 MB of points on the GPU, the same staged, 0.5 MB of labels.
        Status s = assigner->init(*m_context, 131072, splatcore::kMaxPaletteSize);
        if (s.ok()) s = assigner->verify();
        if (!s.ok()) {
            m_disabled = true;
            m_note = s.error();
            ++m_declined;
            return false;
        }
        m_assigner = std::move(assigner);
    }
    const double gpu_before = m_assigner->gpu_ms();
    const double wall_before = m_assigner->wall_ms();
    if (Status s = m_assigner->assign(points, n, soa, labels); !s.ok()) {
        m_disabled = true;
        m_note = s.error();
        m_assigner.reset();
        ++m_declined;
        return false;
    }
    m_gpu_ms += m_assigner->gpu_ms() - gpu_before;
    m_wall_ms += m_assigner->wall_ms() - wall_before;
    ++m_gpu_calls;
    return true;
}

}  // namespace splatrender
