#define GLM_FORCE_DEPTH_ZERO_TO_ONE  // Vulkan depth [0, 1], as in every host
#include "splatrender/conformance.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <numeric>
#include <random>
#include <span>

#include "splatrender/splat_renderer.h"
#include "splatrender/vk_descriptors.h"
#include "splatrender/vk_pipeline.h"
#include "subgroup_probe_comp.spv.h"

namespace splatrender {

OneShot::OneShot(Context& context) : m_context(context) {
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = context.queue_family();
    if (vkCreateCommandPool(context.device(), &pool_info, nullptr, &m_pool) != VK_SUCCESS) return;
    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool = m_pool;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(context.device(), &alloc_info, &m_cmd) != VK_SUCCESS) m_cmd = VK_NULL_HANDLE;

    VkQueryPoolCreateInfo query_info{};
    query_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    query_info.queryCount = kMaxStamps;
    if (vkCreateQueryPool(context.device(), &query_info, nullptr, &m_queries) != VK_SUCCESS) {
        m_queries = VK_NULL_HANDLE;
    }
}

OneShot::~OneShot() {
    if (m_queries != VK_NULL_HANDLE) vkDestroyQueryPool(m_context.device(), m_queries, nullptr);
    if (m_pool != VK_NULL_HANDLE) vkDestroyCommandPool(m_context.device(), m_pool, nullptr);
}

VkCommandBuffer OneShot::begin() {
    vkResetCommandBuffer(m_cmd, 0);
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(m_cmd, &begin_info);
    vkCmdResetQueryPool(m_cmd, m_queries, 0, kMaxStamps);
    vkCmdWriteTimestamp2(m_cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, m_queries, 0);
    m_stamps = 1;
    return m_cmd;
}

void OneShot::stamp(VkPipelineStageFlags2 stage) {
    if (m_stamps < kMaxStamps - 1) vkCmdWriteTimestamp2(m_cmd, stage, m_queries, m_stamps++);
}

double OneShot::finish() {
    vkCmdWriteTimestamp2(m_cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, m_queries, m_stamps++);
    vkEndCommandBuffer(m_cmd);
    VkCommandBufferSubmitInfo cmd_info{};
    cmd_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cmd_info.commandBuffer = m_cmd;
    VkSubmitInfo2 submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit_info.commandBufferInfoCount = 1;
    submit_info.pCommandBufferInfos = &cmd_info;
    {
        std::lock_guard<std::mutex> lock(m_context.queue_mutex());
        vkQueueSubmit2(m_context.queue(), 1, &submit_info, VK_NULL_HANDLE);
        vkQueueWaitIdle(m_context.queue());
    }
    std::uint64_t stamps[kMaxStamps] = {};
    vkGetQueryPoolResults(m_context.device(), m_queries, 0, m_stamps, sizeof(stamps), stamps,
                          sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT);
    const double period_ms = static_cast<double>(m_context.timestamp_period_ns()) / 1e6;
    m_segments.clear();
    for (std::uint32_t i = 1; i < m_stamps; ++i) {
        m_segments.push_back(static_cast<double>(stamps[i] - stamps[i - 1]) * period_ms);
    }
    return static_cast<double>(stamps[m_stamps - 1] - stamps[0]) * period_ms;
}

bool download_buffer(Context& context, OneShot& shot, const Buffer& src, void* dst, VkDeviceSize bytes) {
    Buffer staging;
    if (!staging
             .init(context.allocator(), bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT)
             .ok()) {
        return false;
    }
    VkCommandBuffer cmd = shot.begin();
    VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer(cmd, src.handle(), staging.handle(), 1, &region);
    shot.finish();
    staging.invalidate();
    std::memcpy(dst, staging.mapped(), static_cast<std::size_t>(bytes));
    return true;
}

namespace {

std::string version_string(std::uint32_t version) {
    return std::to_string(VK_API_VERSION_MAJOR(version)) + "." +
           std::to_string(VK_API_VERSION_MINOR(version)) + "." +
           std::to_string(VK_API_VERSION_PATCH(version));
}

}  // namespace

DeviceReport describe_device(const Context& context) {
    VkPhysicalDeviceVulkan11Properties properties11{};
    properties11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    VkPhysicalDeviceVulkan12Properties properties12{};
    properties12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
    properties12.pNext = &properties11;
    VkPhysicalDeviceVulkan13Properties properties13{};
    properties13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    properties13.pNext = &properties12;
    VkPhysicalDeviceProperties2 properties2{};
    properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties2.pNext = &properties13;
    vkGetPhysicalDeviceProperties2(context.physical_device(), &properties2);
    const VkPhysicalDeviceProperties& p = properties2.properties;

    DeviceReport report;
    report.name = p.deviceName;
    report.vendor_id = p.vendorID;
    report.device_id = p.deviceID;
    report.api_version = version_string(p.apiVersion);
    report.driver_id = static_cast<std::uint32_t>(properties12.driverID);
    report.driver_name = properties12.driverName;
    report.driver_info = properties12.driverInfo;
    report.driver_version = p.driverVersion;
    report.subgroup_size = properties11.subgroupSize;
    report.min_subgroup_size = properties13.minSubgroupSize;
    report.max_subgroup_size = properties13.maxSubgroupSize;
    report.compute_subgroup_size_control =
        (properties13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    report.subgroup_operations = properties11.subgroupSupportedOperations;
    report.max_compute_shared_memory = p.limits.maxComputeSharedMemorySize;
    report.max_storage_buffer_range = p.limits.maxStorageBufferRange;
    report.max_workgroup_count_x = p.limits.maxComputeWorkGroupCount[0];
    report.timestamp_period_ns = p.limits.timestampPeriod;
    return report;
}

SubgroupProbeReport run_subgroup_probe(Context& context, OneShot& shot) {
    constexpr std::uint32_t kGroups = 64, kLocal = 256, kFields = 8;
    SubgroupProbeReport report;
    const VkDeviceSize bytes = VkDeviceSize{kGroups} * kLocal * kFields * sizeof(std::uint32_t);
    Buffer rows;
    DescriptorSetLayout layout;
    DescriptorPool pool;
    Pipeline pipeline;
    const VkDescriptorSetLayoutBinding bindings[] = {storage_binding(0, VK_SHADER_STAGE_COMPUTE_BIT)};
    const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
    if (!rows.init(context.allocator(), bytes,
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
             .ok() ||
        !layout.init(context.device(), bindings).ok() || !pool.init(context.device(), sizes, 1).ok()) {
        report.error = "buffer or descriptor setup failed";
        return report;
    }
    splatcore::Result<VkDescriptorSet> set = pool.allocate(layout.handle());
    if (!set) {
        report.error = "descriptor set allocation failed";
        return report;
    }
    write_buffer_descriptor(context.device(), set.value(), 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            rows.handle());
    ComputePipelineCreateInfo info;
    info.spirv = std::span(k_subgroup_probe_comp_spv);
    const VkDescriptorSetLayout layouts[] = {layout.handle()};
    info.set_layouts = layouts;
    info.workgroup_size = kLocal;
    if (splatcore::Status s = pipeline.init_compute(context.device(), info); !s.ok()) {
        report.error = "probe pipeline: " + s.error();
        return report;
    }

    VkCommandBuffer cmd = shot.begin();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
    VkDescriptorSet handle = set.value();
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout(), 0, 1, &handle, 0,
                            nullptr);
    vkCmdDispatch(cmd, kGroups, 1, 1);
    shot.finish();
    std::vector<std::uint32_t> data(static_cast<std::size_t>(bytes / sizeof(std::uint32_t)));
    if (!download_buffer(context, shot, rows, data.data(), bytes)) {
        report.error = "readback failed";
        return report;
    }

    report.total = kGroups * kLocal;
    for (std::uint32_t i = 0; i < report.total; ++i) {
        const std::uint32_t* r = &data[static_cast<std::size_t>(i) * kFields];
        report.linear_ok += r[0] == r[1] * r[3] + r[2] && r[7] == r[1] * r[3] ? 1u : 0u;
        report.rank_ok += r[2] == r[6] ? 1u : 0u;
        report.full_ok += r[5] == r[3] ? 1u : 0u;
        const std::string shape = "size " + std::to_string(r[3]) + " x " + std::to_string(r[4]) +
                                  " subgroups, " + std::to_string(r[5]) + " active";
        if (std::find(report.shapes.begin(), report.shapes.end(), shape) == report.shapes.end()) {
            report.shapes.push_back(shape);
        }
    }
    if (!report.ok()) {
        for (const std::uint32_t i : {0u, 1u, 31u, 32u, 63u, 64u, 65u, 127u, 128u, 129u, 255u}) {
            std::array<std::uint32_t, 8> row{};
            std::copy_n(&data[static_cast<std::size_t>(i) * kFields], kFields, row.begin());
            report.sample_rows.push_back(row);
        }
    }
    return report;
}

void SortInput::restore(OneShot& shot) const {
    VkCommandBuffer cmd = shot.begin();
    const VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer(cmd, pristine_keys.handle(), keys_buffer.handle(), 1, &region);
    vkCmdCopyBuffer(cmd, pristine_values.handle(), values_buffer.handle(), 1, &region);
    shot.finish();
}

bool make_sort_input(Context& context, std::uint32_t n, int key_bits, SortInput& input) {
    std::mt19937 rng(12345u + n);
    const std::uint32_t key_mask = key_bits == 16 ? 0xFFFFu : 0xFFFFFFFFu;
    input.n = n;
    input.key_bits = key_bits;
    input.bytes = VkDeviceSize{n} * sizeof(std::uint32_t);
    input.keys.resize(n);
    // Half full-range, half low-range to force duplicate keys (stability coverage).
    for (std::uint32_t i = 0; i < n; ++i) {
        input.keys[i] = (rng() & key_mask) & (i % 2 == 0 ? key_mask : 0x3FFu);
    }
    std::vector<std::uint32_t> values(n);
    std::iota(values.begin(), values.end(), 0u);

    const VkBufferUsageFlags work_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    return create_device_buffer(context, input.keys.data(), input.bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                input.pristine_keys)
               .ok() &&
           create_device_buffer(context, values.data(), input.bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                input.pristine_values)
               .ok() &&
           input.keys_buffer.init(context.allocator(), input.bytes, work_usage).ok() &&
           input.values_buffer.init(context.allocator(), input.bytes, work_usage).ok();
}

SortCheck check_sort(Context& context, RadixSort& sort, OneShot& shot, SortInput& input) {
    const std::uint32_t n = input.n;
    SortCheck check;
    check.n = n;
    check.key_bits = input.key_bits;
    std::vector<std::uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(),
                     [&input](std::uint32_t a, std::uint32_t b) { return input.keys[a] < input.keys[b]; });
    std::vector<std::uint32_t> gpu_keys(n), gpu_values(n);
    // The renderer's values-only mode first, then with the sorted keys kept (the state timing
    // runs of already sorted data start from).
    for (const bool keep : {false, true}) {
        input.restore(shot);
        VkCommandBuffer cmd = shot.begin();
        sort.record(cmd, input.keys_buffer, input.values_buffer, n, input.key_bits, keep);
        shot.finish();
        if (!download_buffer(context, shot, input.values_buffer, gpu_values.data(), input.bytes) ||
            (keep && !download_buffer(context, shot, input.keys_buffer, gpu_keys.data(), input.bytes))) {
            check.failure = "readback failed";
            return check;
        }
        for (std::uint32_t i = 0; i < n; ++i) {
            if (gpu_values[i] == order[i] && (!keep || gpu_keys[i] == input.keys[order[i]])) continue;
            char text[256];
            std::snprintf(
                text, sizeof(text),
                "MISMATCH n=%u bits=%d keep_keys=%d at %u: gpu value %u (key %u), expected value %u "
                "(key %u)",
                n, input.key_bits, keep ? 1 : 0, i, gpu_values[i], keep ? gpu_keys[i] : 0u, order[i],
                input.keys[order[i]]);
            check.failure = text;
            std::vector<std::uint8_t> seen(n, 0);
            for (std::uint32_t j = 0; j < n; ++j) {
                check.wrong += gpu_values[j] != order[j] ? 1u : 0u;
                check.zeros += gpu_values[j] == 0u ? 1u : 0u;
                if (gpu_values[j] < n) seen[gpu_values[j]] = 1;
            }
            for (std::uint32_t j = 0; j < n; ++j) check.missing += seen[j] == 0 ? 1u : 0u;
            return check;
        }
    }
    check.passed = true;
    return check;
}

namespace {

void image_barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to,
                   VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                   VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = src_stage;
    barrier.srcAccessMask = src_access;
    barrier.dstStageMask = dst_stage;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

// Colour target + view, destroyed with the scope.
struct ColorTarget {
    VmaAllocator allocator = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    ColorTarget() = default;
    ColorTarget(const ColorTarget&) = delete;
    ColorTarget& operator=(const ColorTarget&) = delete;
    ~ColorTarget() {
        if (view != VK_NULL_HANDLE) vkDestroyImageView(device, view, nullptr);
        if (image != VK_NULL_HANDLE) vmaDestroyImage(allocator, image, allocation);
    }
    bool init(Context& context, std::uint32_t width, std::uint32_t height, VkFormat format) {
        allocator = context.allocator();
        device = context.device();
        VkImageCreateInfo image_info{};
        image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        image_info.imageType = VK_IMAGE_TYPE_2D;
        image_info.format = format;
        image_info.extent = {width, height, 1};
        image_info.mipLevels = 1;
        image_info.arrayLayers = 1;
        image_info.samples = VK_SAMPLE_COUNT_1_BIT;
        image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        image_info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo alloc_info{};
        alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (vmaCreateImage(allocator, &image_info, &alloc_info, &image, &allocation, nullptr) != VK_SUCCESS) {
            image = VK_NULL_HANDLE;
            return false;
        }
        VkImageViewCreateInfo view_info{};
        view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view_info.image = image;
        view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_info.format = format;
        view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return vkCreateImageView(device, &view_info, nullptr, &view) == VK_SUCCESS;
    }
};

// The desktop host's camera_params (desktop/src/main.cpp), so probe images and the host's
// screenshots of the same pose agree.
SplatCameraParams look_at_camera(const RenderSpec& spec) {
    const glm::vec3 eye(spec.eye[0], spec.eye[1], spec.eye[2]);
    const glm::vec3 target(spec.target[0], spec.target[1], spec.target[2]);
    const glm::mat4 view = glm::lookAt(eye, target, glm::vec3(spec.up[0], spec.up[1], spec.up[2]));
    const float aspect = static_cast<float>(spec.width) / static_cast<float>(spec.height);
    glm::mat4 proj = glm::perspective(spec.fov_y, aspect, 0.05f, 1000.0f);
    proj[1][1] *= -1.0f;  // Vulkan NDC y down - handled in the projection, never in data
    const glm::mat4 proj_view = proj * view;
    SplatCameraParams params;
    std::memcpy(params.view, glm::value_ptr(view), sizeof(params.view));
    std::memcpy(params.proj_view, glm::value_ptr(proj_view), sizeof(params.proj_view));
    std::memcpy(params.cam_pos, glm::value_ptr(eye), sizeof(params.cam_pos));
    params.focal_y = 0.5f * static_cast<float>(spec.height) / std::tan(0.5f * spec.fov_y);
    params.focal_x = params.focal_y;
    params.viewport_w = static_cast<float>(spec.width);
    params.viewport_h = static_cast<float>(spec.height);
    return params;
}

std::uint32_t crc32(const std::uint8_t* data, std::size_t size) {
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

void put_be32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v >> 24));
    out.push_back(static_cast<std::uint8_t>(v >> 16));
    out.push_back(static_cast<std::uint8_t>(v >> 8));
    out.push_back(static_cast<std::uint8_t>(v));
}

void put_chunk(std::vector<std::uint8_t>& out, const char* type, const std::vector<std::uint8_t>& data) {
    put_be32(out, static_cast<std::uint32_t>(data.size()));
    const std::size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    put_be32(out, crc32(out.data() + start, out.size() - start));
}

}  // namespace

void set_orbit(RenderSpec& spec, const float target[3], float distance, float yaw, float pitch) {
    const float cp = std::cos(pitch), sp = std::sin(pitch);
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float offset[3] = {cp * sy, sp, cp * cy};
    for (int c = 0; c < 3; ++c) {
        spec.target[c] = target[c];
        spec.eye[c] = target[c] + distance * offset[c];
        spec.up[c] = c == 1 ? 1.0f : 0.0f;
    }
}

RenderResult render_offscreen(Context& context, const splatcore::GpuPack& pack, const RenderSpec& spec) {
    RenderResult result;
    constexpr VkFormat kFormat = VK_FORMAT_R8G8B8A8_UNORM;
    SplatRenderer splats;
    if (splatcore::Status s = splats.init(context, pack, kFormat); !s.ok()) {
        result.error = "renderer init: " + s.error();
        return result;
    }
    splats.set_key_bits(spec.key_bits);
    splats.set_min_contribution(spec.min_contribution);
    splats.set_chunk_cull(spec.chunk_cull);
    ColorTarget target;
    if (!target.init(context, spec.width, spec.height, kFormat)) {
        result.error = "colour target creation failed";
        return result;
    }
    const VkDeviceSize bytes = VkDeviceSize{4} * spec.width * spec.height;
    Buffer readback;
    if (!readback
             .init(context.allocator(), bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT)
             .ok()) {
        result.error = "readback buffer creation failed";
        return result;
    }
    OneShot shot(context);
    if (!shot.valid()) {
        result.error = "command buffer creation failed";
        return result;
    }

    const SplatCameraParams camera = look_at_camera(spec);
    splats.prepare_frame(0, camera);
    VkCommandBuffer cmd = shot.begin();
    splats.record_compute(cmd, 0);
    image_barrier(cmd, target.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                  VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
                  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    VkRenderingAttachmentInfo color{};
    color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color.imageView = target.view;
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.clearValue.color = {{spec.background[0], spec.background[1], spec.background[2], 1.0f}};
    VkRenderingInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea = {{0, 0}, {spec.width, spec.height}};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &color;
    vkCmdBeginRendering(cmd, &rendering);
    const VkViewport viewport{0.0f, 0.0f, static_cast<float>(spec.width), static_cast<float>(spec.height),
                              0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, {spec.width, spec.height}};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    splats.record_draw(cmd, 0);
    vkCmdEndRendering(cmd);
    image_barrier(cmd, target.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                  VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {spec.width, spec.height, 1};
    vkCmdCopyImageToBuffer(cmd, target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle(), 1,
                           &region);
    result.gpu_ms = shot.finish();

    readback.invalidate();
    result.rgba.resize(static_cast<std::size_t>(bytes));
    std::memcpy(result.rgba.data(), readback.mapped(), result.rgba.size());
    splats.prepare_frame(0, camera);  // the slot has completed: refreshes the visible-count copy
    result.visible = splats.last_visible_count();
    return result;
}

double psnr_rgb(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double sum = 0.0;
    std::size_t samples = 0;
    for (std::size_t i = 0; i + 3 < a.size(); i += 4) {
        for (std::size_t c = 0; c < 3; ++c) {
            const double d = static_cast<double>(a[i + c]) - static_cast<double>(b[i + c]);
            sum += d * d;
        }
        samples += 3;
    }
    const double mse = sum / static_cast<double>(samples);
    return mse <= 0.0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
}

ChiralMeasure measure_chiral(const std::vector<std::uint8_t>& rgba, std::uint32_t width,
                             std::uint32_t height) {
    ChiralMeasure measure;
    struct Px {
        double x, y, w;
    };
    std::vector<Px> bright;
    double sw = 0.0, sx = 0.0, sy = 0.0;
    for (std::uint32_t y = height / 4; y < 3 * height / 4; ++y) {
        for (std::uint32_t x = width / 4; x < 3 * width / 4; ++x) {
            const std::uint8_t* p = &rgba[(static_cast<std::size_t>(y) * width + x) * 4];
            const double luma = (p[0] + p[1] + p[2]) / 3.0;
            if (luma <= 30.0) continue;
            const double px = static_cast<double>(x), py = static_cast<double>(y);
            bright.push_back({px, py, luma});
            sw += luma;
            sx += luma * px;
            sy += luma * py;
        }
    }
    measure.bright_pixels = static_cast<std::uint32_t>(bright.size());
    if (bright.empty()) return measure;
    const double mx = sx / sw, my = sy / sw;
    double cxx = 0.0, cyy = 0.0, cxy = 0.0;
    for (const Px& p : bright) {
        cxx += p.w * (p.x - mx) * (p.x - mx);
        cyy += p.w * (p.y - my) * (p.y - my);
        cxy += p.w * (p.x - mx) * (p.y - my);
    }
    measure.correlation = cxy / std::sqrt(std::max(cxx * cyy, 1e-12));
    return measure;
}

std::vector<std::uint8_t> encode_png_rgb(const std::vector<std::uint8_t>& rgba, std::uint32_t width,
                                         std::uint32_t height) {
    // Raw scanlines: filter byte 0, then RGB.
    const std::size_t row_bytes = 1 + std::size_t{3} * width;
    std::vector<std::uint8_t> raw(row_bytes * height);
    for (std::uint32_t y = 0; y < height; ++y) {
        std::uint8_t* dst = &raw[row_bytes * y];
        dst[0] = 0;
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::uint8_t* src = &rgba[(static_cast<std::size_t>(y) * width + x) * 4];
            dst[1 + 3 * x] = src[0];
            dst[2 + 3 * x] = src[1];
            dst[3 + 3 * x] = src[2];
        }
    }
    // zlib stream (RFC 1950) of stored deflate blocks (RFC 1951), at most 65,535 bytes each.
    std::vector<std::uint8_t> z = {0x78, 0x01};
    std::size_t offset = 0;
    do {
        const std::size_t len = std::min<std::size_t>(65535, raw.size() - offset);
        const bool last = offset + len == raw.size();
        const std::uint16_t len16 = static_cast<std::uint16_t>(len),
                            nlen16 = static_cast<std::uint16_t>(~len16);
        z.insert(z.end(), {static_cast<std::uint8_t>(last ? 1 : 0), static_cast<std::uint8_t>(len16 & 0xFF),
                           static_cast<std::uint8_t>(len16 >> 8), static_cast<std::uint8_t>(nlen16 & 0xFF),
                           static_cast<std::uint8_t>(nlen16 >> 8)});
        z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(offset),
                 raw.begin() + static_cast<std::ptrdiff_t>(offset + len));
        offset += len;
    } while (offset < raw.size());
    std::uint32_t a = 1, b = 0;
    for (const std::uint8_t byte : raw) {
        a = (a + byte) % 65521u;
        b = (b + a) % 65521u;
    }
    put_be32(z, (b << 16) | a);

    std::vector<std::uint8_t> png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    std::vector<std::uint8_t> header;
    put_be32(header, width);
    put_be32(header, height);
    header.insert(header.end(), {8, 2, 0, 0, 0});  // 8-bit RGB, deflate, adaptive filtering, no interlace
    put_chunk(png, "IHDR", header);
    put_chunk(png, "IDAT", z);
    put_chunk(png, "IEND", {});
    return png;
}

const char* ranking_name(RadixRanking ranking) {
    return ranking == RadixRanking::mask ? "mask" : "ballot";
}
const char* scatter_name(RadixScatter scatter) {
    return scatter == RadixScatter::staged ? "staged" : "direct";
}

}  // namespace splatrender
