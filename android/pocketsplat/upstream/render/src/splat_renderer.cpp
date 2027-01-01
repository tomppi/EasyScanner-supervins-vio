#include "splatrender/splat_renderer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "point_cloud_frag.spv.h"
#include "point_cloud_vert.spv.h"
#include "point_pick_comp.spv.h"
#include "splat_chunk_cull_comp.spv.h"
#include "splat_frag.spv.h"
#include "splat_pick_comp.spv.h"
#include "splat_prepare_indirect_comp.spv.h"
#include "splat_preprocess16_comp.spv.h"
#include "splat_preprocess_comp.spv.h"
#include "splat_reproject_comp.spv.h"
#include "splat_sorted_copy_comp.spv.h"
#include "splat_vert.spv.h"

namespace splatrender {
namespace {

constexpr std::uint32_t kWorkgroupSize = 256;
constexpr float kNearClip = 0.005f;  // view-space near clip (5 mm for close-up scans)
static_assert(kWorkgroupSize == splatcore::kPackChunkSize);

constexpr float kCos1_5Deg = 0.99965732f;  // cos(1.5 deg) for view-direction sort reuse

struct CameraUbo {
    float view[16];
    float proj_view[16];
    float cam_pos[4];
    float focal_viewport[4];
};
static_assert(sizeof(CameraUbo) == 160);

struct PreprocessPush {
    std::uint32_t count;
    std::uint32_t sh_degree;
    float sh1_scale;
    float near_clip;
    std::uint32_t key_bits;
    float log_depth_min;
    float log_depth_inv_range;
    std::uint32_t use_chunk_cull;
    float min_contribution;
    float coverage_strength;
    float coverage_cos_full;
    float coverage_cos_zero;
    std::uint32_t capacity;
    std::uint32_t sh1_palette;
    std::uint32_t list_base;
    std::uint32_t splat_base;
    std::uint32_t write_values;  // 0 = elide values[slot] = slot when sort uses identity_pass0
};

struct ReprojectPush {
    std::uint32_t count;
    std::uint32_t sh_degree;
    float sh1_scale;
    float near_clip;
    float min_contribution;
    float coverage_strength;
    float coverage_cos_full;
    float coverage_cos_zero;
    std::uint32_t sh1_palette;
    std::uint32_t splat_base;
    std::uint32_t elements_per_block;
};

struct ChunkCullPush {
    std::uint32_t chunk_count;
    float min_contribution;
    float near_clip;
    std::uint32_t segment_chunks;
};

struct PreparePush {
    std::uint32_t elements_per_block;
    std::uint32_t draw_mode;
    std::uint32_t quads_per_batch;
    std::uint32_t capacity;
};

struct SortedCopyPush {
    std::uint32_t elements_per_block;
};

struct PickPush {
    float pixel[2];
    float viewport[2];
    std::uint32_t key_bits;
    std::uint32_t keys_are_16bit;
    float log_depth_min;
    float log_depth_inv_range;
    std::uint32_t capacity;
};

struct PointCloudDrawPush {
    std::uint32_t point_count;
    std::uint32_t chunk_list_offset;
    float point_radius_m;
    float point_size_scale;
};

struct PointPickPush {
    float pixel[2];
    std::uint32_t point_count;
    std::uint32_t chunk_list_offset;
    float point_radius_m;
    float point_size_scale;
    std::uint32_t capacity;
};

constexpr std::uint32_t kDrawCmdUints = 6;  // 5 indirect args + trailing draw_visible_count
constexpr std::uint32_t kPickCapacity = 1u << 16;
constexpr VkDeviceSize kPickBytes =
    2 * sizeof(std::uint32_t) + VkDeviceSize{kPickCapacity} * 2 * sizeof(float);

void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                    VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = src_stage;
    barrier.srcAccessMask = src_access;
    barrier.dstStageMask = dst_stage;
    barrier.dstAccessMask = dst_access;
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

void extract_frustum_planes(const float pv[16], float planes[6][4]) {
    const float r0[4] = {pv[0], pv[4], pv[8], pv[12]};
    const float r1[4] = {pv[1], pv[5], pv[9], pv[13]};
    const float r2[4] = {pv[2], pv[6], pv[10], pv[14]};
    const float r3[4] = {pv[3], pv[7], pv[11], pv[15]};
    for (int i = 0; i < 4; ++i) {
        planes[0][i] = r3[i] + r0[i];
        planes[1][i] = r3[i] - r0[i];
        planes[2][i] = r3[i] + r1[i];
        planes[3][i] = r3[i] - r1[i];
        planes[4][i] = r2[i];
        planes[5][i] = r3[i] - r2[i];
    }
}

void unproject_pick_world(const CameraUbo& camera, const float pick_px[2], float depth, float out_world[3]) {
    const float fx = camera.focal_viewport[0], fy = camera.focal_viewport[1];
    const float w = camera.focal_viewport[2], h = camera.focal_viewport[3];
    const float view_pos[3] = {(pick_px[0] - 0.5f * w) / fx * depth, (0.5f * h - pick_px[1]) / fy * depth,
                               -depth};
    const float* m = camera.view;
    for (int c = 0; c < 3; ++c) {
        out_world[c] = 0.0f;
        for (int r = 0; r < 3; ++r) out_world[c] += m[4 * c + r] * (view_pos[r] - m[12 + r]);
    }
}

}  // namespace

std::uint64_t SplatRenderer::max_splats(const Context& context, std::uint64_t bytes_per_splat,
                                        std::uint64_t available) {
    if (available == 0) available = context.device_local_available();
    if (available <= kFixedSlackBytes) return 0;
    const std::uint64_t budget = available - kFixedSlackBytes;
    const std::uint64_t visible = max_visible(context);
    std::uint64_t n = splatcore::max_splats_for_memory(budget, 0, bytes_per_splat + kBytesPerVisibleSlot);
    if (n > visible) {
        n = splatcore::max_splats_for_memory(budget, visible * kBytesPerVisibleSlot, bytes_per_splat);
    }
    return n;
}

std::uint64_t SplatRenderer::max_point_cloud_points(const Context& context, std::uint64_t available) {
    if (available == 0) available = context.device_local_available();
    if (available <= kFixedSlackBytes) return 0;
    const std::uint64_t budget = available - kFixedSlackBytes;
    // 16 B/pt PointCloudVertex on GPU + tiny chunk list overhead (~0.1 B/pt -> 17 B conservative).
    return splatcore::max_splats_for_memory(budget, 0, sizeof(splatcore::PointCloudVertex) + 1u);
}

splatcore::Status SplatRenderer::ensure_preprocess_pipeline(bool use_16bit) {
    using splatcore::Status;
    if (m_context == nullptr || m_is_point_cloud) return Status::success();
    Pipeline& target = use_16bit ? m_preprocess16 : m_preprocess;
    if (target.handle() != VK_NULL_HANDLE) return Status::success();
    const VkDescriptorSetLayout compute_layouts[] = {m_compute_layout.handle()};
    ComputePipelineCreateInfo info;
    info.spirv = use_16bit ? std::span<const std::uint32_t>(k_splat_preprocess16_comp_spv)
                           : std::span<const std::uint32_t>(k_splat_preprocess_comp_spv);
    info.push_constant_bytes = sizeof(PreprocessPush);
    info.set_layouts = compute_layouts;
    info.workgroup_size = kWorkgroupSize;
    info.required_subgroup_size = m_required_subgroup;
    info.pipeline_cache = m_context->pipeline_cache();
    return target.init_compute(m_context->device(), info);
}

splatcore::Status SplatRenderer::ensure_draw_pipeline(DrawMode mode) {
    using splatcore::Status;
    if (m_context == nullptr || m_is_point_cloud) return Status::success();
    const auto idx = static_cast<std::uint32_t>(mode);
    if (idx >= kDrawModeCount) return Status::failure("invalid draw mode");
    if (m_draw[idx].handle() != VK_NULL_HANDLE) return Status::success();
    const VkDescriptorSetLayout draw_layouts[] = {m_draw_layout.handle()};
    const std::uint32_t constants[] = {idx, kQuadsPerBatch, 0u};
    GraphicsPipelineCreateInfo draw_info;
    draw_info.vertex_spirv = std::span(k_splat_vert_spv);
    draw_info.fragment_spirv = std::span(k_splat_frag_spv);
    draw_info.color_format = m_color_format;
    draw_info.alpha_blend = true;
    draw_info.set_layouts = draw_layouts;
    draw_info.vertex_constants = constants;
    draw_info.topology = mode == DrawMode::kInstanced4 ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
                                                       : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    draw_info.pipeline_cache = m_context->pipeline_cache();
    return m_draw[idx].init_graphics(m_context->device(), draw_info);
}

splatcore::Status SplatRenderer::ensure_draw_probe_pipeline(DrawProbe probe) {
    using splatcore::Status;
    if (m_context == nullptr || m_is_point_cloud) return Status::success();
    const auto idx = static_cast<std::uint32_t>(probe);
    if (idx == 0 || idx >= kDrawProbeCount) return Status::success();
    if (m_draw_probes[idx].handle() == VK_NULL_HANDLE) {
        const VkDescriptorSetLayout draw_layouts[] = {m_draw_layout.handle()};
        const std::uint32_t constants[] = {static_cast<std::uint32_t>(DrawMode::kTriangle), kQuadsPerBatch,
                                           idx};
        const std::uint32_t fragment_constants[] = {idx};
        GraphicsPipelineCreateInfo draw_info;
        draw_info.vertex_spirv = std::span(k_splat_vert_spv);
        draw_info.fragment_spirv = std::span(k_splat_frag_spv);
        draw_info.color_format = m_color_format;
        draw_info.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        draw_info.alpha_blend = probe != DrawProbe::kNoBlend;
        draw_info.set_layouts = draw_layouts;
        draw_info.vertex_constants = constants;
        draw_info.fragment_constants = fragment_constants;
        draw_info.pipeline_cache = m_context->pipeline_cache();
        Status s = m_draw_probes[idx].init_graphics(m_context->device(), draw_info);
        if (!s.ok()) return s;
    }
    if (probe == DrawProbe::kSortedCopy && m_copy_pipe.handle() == VK_NULL_HANDLE) {
        const VkDescriptorSetLayout copy_layouts[] = {m_copy_layout.handle()};
        ComputePipelineCreateInfo copy_info;
        copy_info.spirv = std::span(k_splat_sorted_copy_comp_spv);
        copy_info.push_constant_bytes = sizeof(SortedCopyPush);
        copy_info.set_layouts = copy_layouts;
        copy_info.workgroup_size = kWorkgroupSize;
        copy_info.pipeline_cache = m_context->pipeline_cache();
        Status s = m_copy_pipe.init_compute(m_context->device(), copy_info);
        if (!s.ok()) return s;
    }
    return Status::success();
}

void SplatRenderer::set_key_bits(int bits) {
    const int next = bits == 16 ? 16 : 32;
    if (next == m_key_bits) return;
    m_key_bits = next;
    m_compute_dirty = true;
    m_sorted_valid = false;
    if (m_context != nullptr && !m_is_point_cloud) {
        const bool use_16bit = (m_key_bits == 16 && m_sort.supports_16bit_keys());
        if (!ensure_preprocess_pipeline(use_16bit).ok() && use_16bit) {
            (void)ensure_preprocess_pipeline(false);
        }
    }
}

void SplatRenderer::set_draw_mode(DrawMode mode) {
    if (m_context != nullptr && !m_is_point_cloud) {
        (void)ensure_draw_pipeline(mode);
    }
    m_draw_mode = mode;
    m_compute_dirty = true;
    m_sorted_valid = false;
}

splatcore::Status SplatRenderer::init(Context& context, const splatcore::GpuPack& pack, VkFormat color_format,
                                      const std::vector<std::uint32_t>* coverage,
                                      std::uint32_t visible_capacity, std::uint32_t segment_splats) {
    using splatcore::Status;
    destroy();
    m_context = &context;
    m_color_format = color_format;
    m_is_point_cloud = false;
    if (coverage != nullptr && coverage->size() != pack.header.count) {
        return Status::failure("coverage masks do not match the scene's splat count");
    }
    m_has_coverage = coverage != nullptr && !coverage->empty();
    m_coverage_strength = 0.0f;
    set_coverage_angles(kDefaultCoverageFullDeg, kDefaultCoverageZeroDeg);
    m_count = pack.header.count;
    m_clip_floor = 0.0f;
    m_clip_floor_calm = 0;
    m_clip_floor_pending = false;
    m_clip_floor_raised_from = 0;
    m_clip_floor_ratio = kClipFloorDefaultRatio;
    m_chunk_count = static_cast<std::uint32_t>(pack.chunk_count());
    m_sh_degree = pack.header.sh_degree;
    m_sh1_scale = pack.header.sh1_scale;
    m_sh1_palette = pack.header.palette_count();
    m_compute_dirty = true;
    m_sorted_valid = false;
    m_has_last_camera = false;
    m_last_visible = 0;
    m_last_visible_chunks = 0;
    m_active_rec_buf = 0;
    m_sorted_buf = 0;
    m_active_sequential = false;
    if (m_count == 0) return Status::failure("cannot render an empty pack");

    // Subgroup size >= 16 required by our 2-barrier subgroup scans (chunk_cull, preprocess, sort).
    m_required_subgroup = 0;
    if (context.min_subgroup_size() < 16) {
        if (context.max_subgroup_size() >= 16 && context.compute_subgroup_size_control()) {
            m_required_subgroup = 16;
        } else {
            return Status::failure("renderer needs a minimum subgroup size of >= 16 lanes");
        }
    }

    splatcore::Result<splatcore::SegmentPlan> plan = splatcore::plan_segments(
        m_count, context.max_storage_buffer_range(), context.max_compute_workgroup_count_x(),
        kSegmentBytesPerSplat, segment_splats);
    if (!plan) return Status::failure(plan.error());
    m_segment_splats = plan.value().segment_splats;
    m_capacity = static_cast<std::uint32_t>(std::min<std::uint64_t>(m_count, max_visible(context)));
    if (visible_capacity > 0) m_capacity = std::min(m_capacity, visible_capacity);
    if (pack.header.chunk_size != splatcore::kPackChunkSize) {
        return Status::failure("pack chunk size does not match the renderer's workgroup mapping");
    }
    std::memcpy(m_aabb_min, pack.header.aabb_min, sizeof(m_aabb_min));
    std::memcpy(m_aabb_max, pack.header.aabb_max, sizeof(m_aabb_max));

    const VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const bool direct_sh1 = !pack.sh1.empty() && !pack.has_palette();
    static const std::uint32_t kDummy = 0;

    // Upload all static GPU buffers in one UploadBatch (UMA zero-copy on Android, 1 fence on discrete).
    UploadBatch upload;
    Status s = direct_sh1 || pack.sh1.empty()
                   ? upload.add(context, &kDummy, sizeof(kDummy), storage, m_sh1)
                   : upload.add(context, pack.sh1.data(), pack.sh1.size() * sizeof(std::uint32_t), storage,
                                m_sh1);
    if (s.ok()) s = upload.add(context, &kDummy, sizeof(kDummy), storage, m_coverage);
    if (s.ok()) s = upload.add(context, pack.chunks.data(), pack.chunks.size() * sizeof(float), storage, m_chunks);

    m_segments.resize(plan.value().segment_count);
    for (std::size_t g = 0; g < m_segments.size() && s.ok(); ++g) {
        Segment& seg = m_segments[g];
        seg.first = static_cast<std::uint32_t>(g) * m_segment_splats;
        seg.count = std::min(m_segment_splats, m_count - seg.first);
        const std::size_t first = seg.first, n = seg.count;
        s = upload.add(context, pack.positions.data() + 3 * first, 3 * n * sizeof(float), storage,
                       seg.positions);
        if (s.ok()) {
            s = upload.add(context, pack.color.data() + first, n * sizeof(std::uint32_t), storage, seg.color);
        }
        if (s.ok() && direct_sh1) {
            // 8 B direct SH1 optimization: pack the 9th snorm8 byte (c2.b) into bits 24..31 of
            // scale_rot[3*i + 2] and upload only 2 x uint32 (8 B/splat) into seg.sh1.
            // On UMA devices, write directly into DEVICE_LOCAL | HOST_VISIBLE memory (0 extra RAM!).
            const std::uint32_t* src_sr = pack.scale_rot.data() + 3 * first;
            const std::uint32_t* src_sh = pack.sh1.data() + 3 * first;
            bool uploaded_direct_uma = false;
            if (context.is_uma()) {
                s = seg.scale_rot.init_uma_or_device(context, 3 * n * sizeof(std::uint32_t), storage);
                if (s.ok()) s = seg.sh1.init_uma_or_device(context, 2 * n * sizeof(std::uint32_t), storage);
                if (s.ok() && seg.scale_rot.is_device_local_host_visible() &&
                    seg.sh1.is_device_local_host_visible()) {
                    auto* dst_sr = static_cast<std::uint32_t*>(seg.scale_rot.mapped());
                    auto* dst_sh = static_cast<std::uint32_t*>(seg.sh1.mapped());
                    for (std::size_t i = 0; i < n; ++i) {
                        dst_sr[3 * i + 0] = src_sr[3 * i + 0];
                        dst_sr[3 * i + 1] = src_sr[3 * i + 1];
                        dst_sr[3 * i + 2] =
                            (src_sr[3 * i + 2] & 0x00FFFFFFu) | ((src_sh[3 * i + 2] & 0xFFu) << 24u);
                        dst_sh[2 * i + 0] = src_sh[3 * i + 0];
                        dst_sh[2 * i + 1] = src_sh[3 * i + 1];
                    }
                    seg.scale_rot.flush();
                    seg.sh1.flush();
                    uploaded_direct_uma = true;
                }
            }
            if (s.ok() && !uploaded_direct_uma) {
                std::vector<std::uint32_t> packed_sr(3 * n);
                std::vector<std::uint32_t> packed_sh(2 * n);
                for (std::size_t i = 0; i < n; ++i) {
                    packed_sr[3 * i + 0] = src_sr[3 * i + 0];
                    packed_sr[3 * i + 1] = src_sr[3 * i + 1];
                    packed_sr[3 * i + 2] =
                        (src_sr[3 * i + 2] & 0x00FFFFFFu) | ((src_sh[3 * i + 2] & 0xFFu) << 24u);
                    packed_sh[2 * i + 0] = src_sh[3 * i + 0];
                    packed_sh[2 * i + 1] = src_sh[3 * i + 1];
                }
                s = upload.add(context, packed_sr.data(), packed_sr.size() * sizeof(std::uint32_t), storage,
                               seg.scale_rot);
                if (s.ok()) {
                    s = upload.add(context, packed_sh.data(), packed_sh.size() * sizeof(std::uint32_t),
                                   storage, seg.sh1);
                }
            }
        } else if (s.ok()) {
            s = upload.add(context, pack.scale_rot.data() + 3 * first, 3 * n * sizeof(std::uint32_t), storage,
                           seg.scale_rot);
        }
        if (s.ok() && m_has_coverage) {
            s = upload.add(context, coverage->data() + first, n * sizeof(std::uint32_t), storage,
                           seg.coverage);
        }
    }
    if (s.ok()) s = upload.flush(context);
    if (!s.ok()) return s;

    // Allocate primary [0] dynamic buffers.
    const VkBufferUsageFlags draw_cmd_usage = storage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                              VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    s = m_records[0].init(context.allocator(), VkDeviceSize{m_capacity} * kRecordBytes, storage);
    if (s.ok()) s = m_keys.init(context.allocator(), VkDeviceSize{m_capacity} * sizeof(std::uint32_t), storage);
    if (s.ok()) s = m_values[0].init(context.allocator(), VkDeviceSize{m_capacity} * sizeof(std::uint32_t), storage);
    if (s.ok()) {
        s = m_visible_ids[0].init(context.allocator(), VkDeviceSize{m_capacity} * sizeof(std::uint32_t), storage);
    }
    if (s.ok()) {
        s = m_chunk_list.init(context.allocator(), VkDeviceSize{m_chunk_count} * sizeof(std::uint32_t), storage);
    }
    if (s.ok()) {
        s = m_cull_dispatch.init(context.allocator(),
                                 VkDeviceSize{3} * sizeof(std::uint32_t) * m_segments.size(),
                                 storage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    }
    if (s.ok()) {
        s = m_counter.init(context.allocator(), 2 * sizeof(std::uint32_t),
                           storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    }
    for (std::uint32_t f = 0; f < kFramesInFlight && s.ok(); ++f) {
        s = m_counter_readback[f].init(
            context.allocator(), 2 * sizeof(std::uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
        m_readback_pending[f] = false;
    }
    if (s.ok()) {
        s = m_sort_dispatch.init(context.allocator(), 3 * sizeof(std::uint32_t),
                                 storage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    }
    if (s.ok()) {
        s = m_draw_cmd[0].init(context.allocator(), kDrawCmdUints * sizeof(std::uint32_t), draw_cmd_usage);
    }
    const VmaAllocationCreateFlags host_flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    if (s.ok()) {
        s = m_quad_indices.init(context.allocator(), 6 * kQuadsPerBatch * sizeof(std::uint16_t),
                                VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host_flags);
        if (s.ok()) {
            auto* indices = static_cast<std::uint16_t*>(m_quad_indices.mapped());
            constexpr std::uint16_t kQuad[6] = {0, 1, 2, 0, 2, 3};
            for (std::uint32_t q = 0; q < kQuadsPerBatch; ++q) {
                for (std::uint32_t i = 0; i < 6; ++i) {
                    indices[6 * q + i] = static_cast<std::uint16_t>(4 * q + kQuad[i]);
                }
            }
            m_quad_indices.flush();
        }
    }
    for (std::uint32_t f = 0; f < kFramesInFlight && s.ok(); ++f) {
        s = m_camera[f].init(context.allocator(), sizeof(CameraUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                             host_flags);
    }
    if (s.ok()) {
        s = m_pick.init(context.allocator(), kPickBytes,
                        storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    }
    for (std::uint32_t f = 0; f < kFramesInFlight && s.ok(); ++f) {
        s = m_pick_readback[f].init(
            context.allocator(), kPickBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    }
    if (s.ok()) s = m_sort.init(context, m_capacity);
    if (!s.ok()) return s;

    // Optional double-buffered [1] compute->draw sets (overlaps Frame N compute with Frame N-1 draw).
    // Only enabled when the extra 24 B/slot comfortably fits in remaining available device memory.
    m_double_buffered = false;
    const std::uint64_t extra_bytes =
        std::uint64_t{m_capacity} * (kRecordBytes + sizeof(std::uint32_t) + sizeof(std::uint32_t)) +
        kDrawCmdUints * sizeof(std::uint32_t);
    if (extra_bytes * 3ull <= context.device_local_available()) {
        if (m_records[1].init(context.allocator(), VkDeviceSize{m_capacity} * kRecordBytes, storage).ok() &&
            m_values[1].init(context.allocator(), VkDeviceSize{m_capacity} * sizeof(std::uint32_t), storage).ok() &&
            m_visible_ids[1]
                .init(context.allocator(), VkDeviceSize{m_capacity} * sizeof(std::uint32_t), storage)
                .ok() &&
            m_draw_cmd[1]
                .init(context.allocator(), kDrawCmdUints * sizeof(std::uint32_t), draw_cmd_usage)
                .ok()) {
            m_double_buffered = true;
        } else {
            m_records[1].destroy();
            m_values[1].destroy();
            m_visible_ids[1].destroy();
            m_draw_cmd[1].destroy();
        }
    }

    const VkDescriptorSetLayoutBinding compute_bindings[] = {
        storage_binding(0, VK_SHADER_STAGE_COMPUTE_BIT),  storage_binding(1, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(2, VK_SHADER_STAGE_COMPUTE_BIT),  storage_binding(3, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(4, VK_SHADER_STAGE_COMPUTE_BIT),  storage_binding(5, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(6, VK_SHADER_STAGE_COMPUTE_BIT),  storage_binding(7, VK_SHADER_STAGE_COMPUTE_BIT),
        uniform_binding(8, VK_SHADER_STAGE_COMPUTE_BIT),  storage_binding(9, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(10, VK_SHADER_STAGE_COMPUTE_BIT), storage_binding(11, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(12, VK_SHADER_STAGE_COMPUTE_BIT), storage_binding(13, VK_SHADER_STAGE_COMPUTE_BIT)};
    const VkDescriptorSetLayoutBinding reproject_bindings[] = {
        storage_binding(0, VK_SHADER_STAGE_COMPUTE_BIT), storage_binding(1, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(2, VK_SHADER_STAGE_COMPUTE_BIT), storage_binding(3, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(4, VK_SHADER_STAGE_COMPUTE_BIT), uniform_binding(5, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(6, VK_SHADER_STAGE_COMPUTE_BIT), storage_binding(7, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(8, VK_SHADER_STAGE_COMPUTE_BIT), storage_binding(9, VK_SHADER_STAGE_COMPUTE_BIT)};
    const VkDescriptorSetLayoutBinding prepare_bindings[] = {
        storage_binding(0, VK_SHADER_STAGE_COMPUTE_BIT), storage_binding(1, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(2, VK_SHADER_STAGE_COMPUTE_BIT), storage_binding(3, VK_SHADER_STAGE_COMPUTE_BIT)};
    const VkDescriptorSetLayoutBinding draw_bindings[] = {storage_binding(0, VK_SHADER_STAGE_VERTEX_BIT),
                                                          storage_binding(1, VK_SHADER_STAGE_VERTEX_BIT),
                                                          storage_binding(2, VK_SHADER_STAGE_VERTEX_BIT)};
    const VkDescriptorSetLayoutBinding pick_bindings[] = {
        storage_binding(0, VK_SHADER_STAGE_COMPUTE_BIT), storage_binding(1, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(2, VK_SHADER_STAGE_COMPUTE_BIT), storage_binding(3, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(4, VK_SHADER_STAGE_COMPUTE_BIT)};
    const VkDescriptorSetLayoutBinding copy_bindings[] = {
        storage_binding(0, VK_SHADER_STAGE_COMPUTE_BIT), storage_binding(1, VK_SHADER_STAGE_COMPUTE_BIT),
        storage_binding(2, VK_SHADER_STAGE_COMPUTE_BIT), storage_binding(3, VK_SHADER_STAGE_COMPUTE_BIT)};

    s = m_compute_layout.init(context.device(), compute_bindings);
    if (s.ok()) s = m_reproject_layout.init(context.device(), reproject_bindings);
    if (s.ok()) s = m_prepare_layout.init(context.device(), prepare_bindings);
    if (s.ok()) s = m_draw_layout.init(context.device(), draw_bindings);
    if (s.ok()) s = m_pick_layout.init(context.device(), pick_bindings);
    if (s.ok()) s = m_copy_layout.init(context.device(), copy_bindings);
    if (!s.ok()) return s;

    const std::uint32_t nb = buf_count();
    const auto seg_count = static_cast<std::uint32_t>(m_segments.size());
    const std::uint32_t compute_sets = kFramesInFlight * nb * seg_count;
    const std::uint32_t reproj_sets = kFramesInFlight * nb * nb * seg_count;
    const std::uint32_t total_sets = compute_sets + reproj_sets + 5u * nb;
    const VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 13u * compute_sets + 9u * reproj_sets + 19u * nb},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, compute_sets + reproj_sets}};
    s = m_pool.init(context.device(), pool_sizes, total_sets);
    if (!s.ok()) return s;

    for (Segment& seg : m_segments) {
        const VkBuffer sh1_buf = seg.sh1.handle() != VK_NULL_HANDLE ? seg.sh1.handle() : m_sh1.handle();
        const VkBuffer cov_buf =
            seg.coverage.handle() != VK_NULL_HANDLE ? seg.coverage.handle() : m_coverage.handle();
        for (std::uint32_t f = 0; f < kFramesInFlight; ++f) {
            for (std::uint32_t b = 0; b < nb; ++b) {
                splatcore::Result<VkDescriptorSet> set = m_pool.allocate(m_compute_layout.handle());
                if (!set) return Status::failure(set.error());
                seg.compute_sets[f][b] = set.value();
                const VkBuffer buffers[] = {seg.positions.handle(),
                                            seg.scale_rot.handle(),
                                            seg.color.handle(),
                                            sh1_buf,
                                            m_records[b].handle(),
                                            m_keys.handle(),
                                            m_values[b].handle(),
                                            m_counter.handle(),
                                            m_camera[f].handle(),
                                            m_chunks.handle(),
                                            m_chunk_list.handle(),
                                            m_cull_dispatch.handle(),
                                            cov_buf,
                                            m_visible_ids[b].handle()};
                for (std::uint32_t idx = 0; idx < 14; ++idx) {
                    write_buffer_descriptor(
                        context.device(), seg.compute_sets[f][b], idx,
                        idx == 8 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        buffers[idx]);
                }
            }
            for (std::uint32_t src = 0; src < nb; ++src) {
                for (std::uint32_t dst = 0; dst < nb; ++dst) {
                    splatcore::Result<VkDescriptorSet> set = m_pool.allocate(m_reproject_layout.handle());
                    if (!set) return Status::failure(set.error());
                    seg.reproject_sets[f][src][dst] = set.value();
                    const VkBuffer rbufs[] = {seg.positions.handle(),
                                              seg.scale_rot.handle(),
                                              seg.color.handle(),
                                              sh1_buf,
                                              cov_buf,
                                              m_camera[f].handle(),
                                              m_visible_ids[src].handle(),
                                              m_values[src].handle(),
                                              m_sort.args_buffer().handle(),
                                              m_records[dst].handle()};
                    for (std::uint32_t idx = 0; idx < 10; ++idx) {
                        write_buffer_descriptor(
                            context.device(), seg.reproject_sets[f][src][dst], idx,
                            idx == 5 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            rbufs[idx]);
                    }
                }
            }
        }
    }
    for (std::uint32_t b = 0; b < nb; ++b) {
        splatcore::Result<VkDescriptorSet> prep = m_pool.allocate(m_prepare_layout.handle());
        splatcore::Result<VkDescriptorSet> draw = m_pool.allocate(m_draw_layout.handle());
        splatcore::Result<VkDescriptorSet> pick = m_pool.allocate(m_pick_layout.handle());
        if (!prep || !draw || !pick) return Status::failure("renderer descriptor allocation failed");
        m_prepare_sets[b] = prep.value();
        m_draw_sets[b] = draw.value();
        m_pick_sets[b] = pick.value();

        write_buffer_descriptor(context.device(), m_prepare_sets[b], 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                m_counter.handle());
        write_buffer_descriptor(context.device(), m_prepare_sets[b], 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                m_sort.args_buffer().handle());
        write_buffer_descriptor(context.device(), m_prepare_sets[b], 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                m_sort_dispatch.handle());
        write_buffer_descriptor(context.device(), m_prepare_sets[b], 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                m_draw_cmd[b].handle());

        write_buffer_descriptor(context.device(), m_draw_sets[b], 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                m_records[b].handle());
        write_buffer_descriptor(context.device(), m_draw_sets[b], 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                m_values[b].handle());
        write_buffer_descriptor(context.device(), m_draw_sets[b], 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                m_draw_cmd[b].handle());

        const VkBuffer pick_buffers[] = {m_records[b].handle(), m_keys.handle(), m_values[b].handle(),
                                         m_sort.args_buffer().handle(), m_pick.handle()};
        for (std::uint32_t idx = 0; idx < 5; ++idx) {
            write_buffer_descriptor(context.device(), m_pick_sets[b], idx, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    pick_buffers[idx]);
        }
    }

    // Compile ONLY the active pipelines up front (other DrawModes / DrawProbes / preprocess16 are
    // compiled lazily on demand) and share context.pipeline_cache() across every pipeline!
    const bool use_16bit_now = (m_key_bits == 16 && m_sort.supports_16bit_keys());
    s = ensure_preprocess_pipeline(use_16bit_now);
    if (!s.ok() && use_16bit_now) s = ensure_preprocess_pipeline(false);
    if (!s.ok()) return s;

    const VkDescriptorSetLayout compute_layouts[] = {m_compute_layout.handle()};
    ComputePipelineCreateInfo cull_info;
    cull_info.spirv = std::span(k_splat_chunk_cull_comp_spv);
    cull_info.push_constant_bytes = sizeof(ChunkCullPush);
    cull_info.set_layouts = compute_layouts;
    cull_info.workgroup_size = kWorkgroupSize;
    cull_info.required_subgroup_size = m_required_subgroup;
    cull_info.pipeline_cache = context.pipeline_cache();
    s = m_chunk_cull_pipe.init_compute(context.device(), cull_info);
    if (!s.ok()) return s;

    const VkDescriptorSetLayout reproj_layouts[] = {m_reproject_layout.handle()};
    ComputePipelineCreateInfo reproj_info;
    reproj_info.spirv = std::span(k_splat_reproject_comp_spv);
    reproj_info.push_constant_bytes = sizeof(ReprojectPush);
    reproj_info.set_layouts = reproj_layouts;
    reproj_info.workgroup_size = kWorkgroupSize;
    reproj_info.pipeline_cache = context.pipeline_cache();
    s = m_reproject_pipe.init_compute(context.device(), reproj_info);
    if (!s.ok()) return s;

    const VkDescriptorSetLayout prepare_layouts[] = {m_prepare_layout.handle()};
    ComputePipelineCreateInfo prepare_info;
    prepare_info.spirv = std::span(k_splat_prepare_indirect_comp_spv);
    prepare_info.push_constant_bytes = sizeof(PreparePush);
    prepare_info.set_layouts = prepare_layouts;
    prepare_info.pipeline_cache = context.pipeline_cache();
    s = m_prepare.init_compute(context.device(), prepare_info);
    if (!s.ok()) return s;

    const VkDescriptorSetLayout pick_layouts[] = {m_pick_layout.handle()};
    ComputePipelineCreateInfo pick_info;
    pick_info.spirv = std::span(k_splat_pick_comp_spv);
    pick_info.push_constant_bytes = sizeof(PickPush);
    pick_info.set_layouts = pick_layouts;
    pick_info.workgroup_size = kWorkgroupSize;
    pick_info.pipeline_cache = context.pipeline_cache();
    s = m_pick_pipe.init_compute(context.device(), pick_info);
    if (!s.ok()) return s;

    s = ensure_draw_pipeline(m_draw_mode);
    if (s.ok()) s = ensure_draw_probe_pipeline(DrawProbe::kSequential);  // used by splat_reproject
    return s;
}

splatcore::Status SplatRenderer::init_point_cloud(Context& context, const splatcore::PointCloudPack& pack,
                                                  VkFormat color_format, VkFormat depth_format) {
    using splatcore::Status;
    destroy();
    if (pack.count == 0 || pack.points.size() != pack.count) {
        return Status::failure("cannot render an empty or malformed point cloud");
    }
    const std::size_t expected_chunks = pack.chunk_count();
    if (pack.chunks.size() != expected_chunks * splatcore::kPointCloudChunkFloats) {
        return Status::failure("point cloud chunk bounds do not match point count");
    }

    m_context = &context;
    m_color_format = color_format;
    m_depth_format = depth_format;
    m_is_point_cloud = true;
    m_count = pack.count;
    m_capacity = pack.count;  // ZERO 4.19M cap: multi-segment SSBOs hold all points
    m_chunk_count = static_cast<std::uint32_t>(expected_chunks);
    m_sh_degree = 0;
    m_sh1_palette = 0;
    m_has_coverage = false;
    m_pc_point_radius_m = pack.point_radius_m > 0.0f ? pack.point_radius_m : 0.0005f;
    m_last_visible = 0;
    m_last_visible_chunks = 0;
    m_has_last_camera = false;
    std::memcpy(m_aabb_min, pack.aabb_min, sizeof(m_aabb_min));
    std::memcpy(m_aabb_max, pack.aabb_max, sizeof(m_aabb_max));

    // Precompute compact CPU chunk center + half-extent (24 B per 256-pt chunk).
    m_pc_chunks.resize(m_chunk_count);
    for (std::uint32_t c = 0; c < m_chunk_count; ++c) {
        const float* b = pack.chunks.data() + static_cast<std::size_t>(c) * splatcore::kPointCloudChunkFloats;
        m_pc_chunks[c] = PcChunkBounds{
            0.5f * (b[0] + b[3]), 0.5f * (b[1] + b[4]), 0.5f * (b[2] + b[5]),
            0.5f * (b[3] - b[0]), 0.5f * (b[4] - b[1]), 0.5f * (b[5] - b[2]),
        };
    }

    // Split points into segments each <= maxStorageBufferRange (e.g. 8,388,608 pts/seg @ 128 MB).
    const std::uint32_t raw_max =
        context.max_storage_buffer_range() / static_cast<std::uint32_t>(sizeof(splatcore::PointCloudVertex));
    const std::uint32_t max_pts_per_seg = (raw_max / splatcore::kPackChunkSize) * splatcore::kPackChunkSize;
    if (max_pts_per_seg == 0) {
        return Status::failure("maxStorageBufferRange too small for one point-cloud chunk");
    }
    m_segment_splats = max_pts_per_seg;
    const std::uint32_t seg_count = (m_count + max_pts_per_seg - 1u) / max_pts_per_seg;
    m_pc_segments.resize(seg_count);

    const VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    UploadBatch upload;
    Status s = Status::success();
    for (std::uint32_t g = 0; g < seg_count && s.ok(); ++g) {
        PcSegment& seg = m_pc_segments[g];
        seg.first_point = g * max_pts_per_seg;
        seg.point_count = std::min(max_pts_per_seg, m_count - seg.first_point);
        seg.first_chunk = seg.first_point / splatcore::kPackChunkSize;
        seg.chunk_count = (seg.point_count + splatcore::kPackChunkSize - 1u) / splatcore::kPackChunkSize;
        s = upload.add(context, pack.points.data() + seg.first_point,
                       VkDeviceSize{seg.point_count} * sizeof(splatcore::PointCloudVertex), storage,
                       seg.points);
    }
    if (s.ok()) s = upload.flush(context);
    if (!s.ok()) return s;

    const VmaAllocationCreateFlags host_flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    for (std::uint32_t f = 0; f < kFramesInFlight && s.ok(); ++f) {
        s = m_camera[f].init(context.allocator(), sizeof(CameraUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                             host_flags);
        if (s.ok()) {
            s = m_pc_chunk_list[f].init(context.allocator(),
                                        VkDeviceSize{m_chunk_count} * sizeof(std::uint32_t), storage,
                                        host_flags);
        }
        if (s.ok()) {
            s = m_pick_readback[f].init(
                context.allocator(), kPickBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
        }
        m_pc_draw_order[f].resize(seg_count);
        std::iota(m_pc_draw_order[f].begin(), m_pc_draw_order[f].end(), 0u);
    }
    if (s.ok()) {
        s = m_pick.init(context.allocator(), kPickBytes,
                        storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    }
    if (!s.ok()) return s;

    const VkDescriptorSetLayoutBinding draw_bindings[] = {storage_binding(0, VK_SHADER_STAGE_VERTEX_BIT),
                                                          storage_binding(1, VK_SHADER_STAGE_VERTEX_BIT),
                                                          uniform_binding(2, VK_SHADER_STAGE_VERTEX_BIT)};
    const VkDescriptorSetLayoutBinding pick_bindings[] = {storage_binding(0, VK_SHADER_STAGE_COMPUTE_BIT),
                                                          storage_binding(1, VK_SHADER_STAGE_COMPUTE_BIT),
                                                          uniform_binding(2, VK_SHADER_STAGE_COMPUTE_BIT),
                                                          storage_binding(3, VK_SHADER_STAGE_COMPUTE_BIT)};
    s = m_pc_draw_layout.init(context.device(), draw_bindings);
    if (s.ok()) s = m_pc_pick_layout.init(context.device(), pick_bindings);
    if (!s.ok()) return s;

    const std::uint32_t per_kind = seg_count * kFramesInFlight;
    const VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5u * per_kind},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2u * per_kind}};
    s = m_pool.init(context.device(), pool_sizes, 2u * per_kind);
    if (!s.ok()) return s;

    for (PcSegment& seg : m_pc_segments) {
        for (std::uint32_t f = 0; f < kFramesInFlight; ++f) {
            splatcore::Result<VkDescriptorSet> dset = m_pool.allocate(m_pc_draw_layout.handle());
            splatcore::Result<VkDescriptorSet> pset = m_pool.allocate(m_pc_pick_layout.handle());
            if (!dset || !pset) return Status::failure("point-cloud descriptor allocation failed");
            seg.draw_sets[f] = dset.value();
            seg.pick_sets[f] = pset.value();

            write_buffer_descriptor(context.device(), seg.draw_sets[f], 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    seg.points.handle());
            write_buffer_descriptor(context.device(), seg.draw_sets[f], 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    m_pc_chunk_list[f].handle());
            write_buffer_descriptor(context.device(), seg.draw_sets[f], 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                    m_camera[f].handle());

            write_buffer_descriptor(context.device(), seg.pick_sets[f], 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    seg.points.handle());
            write_buffer_descriptor(context.device(), seg.pick_sets[f], 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    m_pc_chunk_list[f].handle());
            write_buffer_descriptor(context.device(), seg.pick_sets[f], 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                    m_camera[f].handle());
            write_buffer_descriptor(context.device(), seg.pick_sets[f], 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    m_pick.handle());
        }
    }

    const VkDescriptorSetLayout draw_layouts[] = {m_pc_draw_layout.handle()};
    GraphicsPipelineCreateInfo draw_info;
    draw_info.vertex_spirv = std::span(k_point_cloud_vert_spv);
    draw_info.fragment_spirv = std::span(k_point_cloud_frag_spv);
    draw_info.color_format = color_format;
    draw_info.depth_format = depth_format;
    draw_info.depth_test = depth_format != VK_FORMAT_UNDEFINED;
    draw_info.depth_write = depth_format != VK_FORMAT_UNDEFINED;
    draw_info.depth_compare_op = VK_COMPARE_OP_LESS;
    draw_info.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    draw_info.alpha_blend = false;
    draw_info.push_constant_bytes = sizeof(PointCloudDrawPush);
    draw_info.push_constant_stages = VK_SHADER_STAGE_VERTEX_BIT;
    draw_info.set_layouts = draw_layouts;
    draw_info.pipeline_cache = context.pipeline_cache();
    s = m_pc_draw_pipe.init_graphics(context.device(), draw_info);
    if (!s.ok()) return s;

    const VkDescriptorSetLayout pick_layouts[] = {m_pc_pick_layout.handle()};
    ComputePipelineCreateInfo pick_info;
    pick_info.spirv = std::span(k_point_pick_comp_spv);
    pick_info.push_constant_bytes = sizeof(PointPickPush);
    pick_info.set_layouts = pick_layouts;
    pick_info.workgroup_size = kWorkgroupSize;
    pick_info.pipeline_cache = context.pipeline_cache();
    s = m_pc_pick_pipe.init_compute(context.device(), pick_info);
    if (!s.ok()) return s;

    m_pc_vis_tmp.reserve(std::min<std::uint32_t>(m_chunk_count, 65536u));
    return Status::success();
}

void SplatRenderer::prepare_point_cloud_frame(std::uint32_t slot, const SplatCameraParams& camera) {
    CameraUbo ubo{};
    std::memcpy(ubo.view, camera.view, sizeof(ubo.view));
    std::memcpy(ubo.proj_view, camera.proj_view, sizeof(ubo.proj_view));
    std::memcpy(ubo.cam_pos, camera.cam_pos, sizeof(ubo.cam_pos));
    ubo.focal_viewport[0] = camera.focal_x;
    ubo.focal_viewport[1] = camera.focal_y;
    ubo.focal_viewport[2] = camera.viewport_w;
    ubo.focal_viewport[3] = camera.viewport_h;
    std::memcpy(m_camera[slot].mapped(), &ubo, sizeof(ubo));
    m_camera[slot].flush();
    std::memcpy(m_last_camera, &ubo, sizeof(ubo));
    m_has_last_camera = true;
    m_last_viewport[0] = camera.viewport_w;
    m_last_viewport[1] = camera.viewport_h;

    float planes[6][4];
    extract_frustum_planes(camera.proj_view, planes);
    float abs_planes[6][3];
    for (int p = 0; p < 6; ++p) {
        abs_planes[p][0] = std::fabs(planes[p][0]);
        abs_planes[p][1] = std::fabs(planes[p][1]);
        abs_planes[p][2] = std::fabs(planes[p][2]);
    }
    const float vz0 = -camera.view[2], vz1 = -camera.view[6], vz2 = -camera.view[10], vz3 = -camera.view[14];

    auto* dst_list = static_cast<std::uint32_t*>(m_pc_chunk_list[slot].mapped());
    std::uint32_t cursor = 0;
    std::uint32_t total_vis_chunks = 0;
    std::uint32_t total_vis_points = 0;
    std::vector<std::pair<float, std::uint32_t>> seg_depths;
    seg_depths.reserve(m_pc_segments.size());

    for (std::uint32_t g = 0; g < m_pc_segments.size(); ++g) {
        PcSegment& seg = m_pc_segments[g];
        m_pc_vis_tmp.clear();
        float min_d = std::numeric_limits<float>::max();
        float max_d = -std::numeric_limits<float>::max();

        for (std::uint32_t local_c = 0; local_c < seg.chunk_count; ++local_c) {
            const PcChunkBounds& b = m_pc_chunks[seg.first_chunk + local_c];
            bool visible = true;
            for (int p = 0; p < 6; ++p) {
                const float dist = planes[p][0] * b.cx + planes[p][1] * b.cy + planes[p][2] * b.cz +
                                   planes[p][3];
                const float rad = abs_planes[p][0] * b.rx + abs_planes[p][1] * b.ry + abs_planes[p][2] * b.rz;
                if (dist + rad < 0.0f) {
                    visible = false;
                    break;
                }
            }
            if (!visible) continue;
            const float d = vz0 * b.cx + vz1 * b.cy + vz2 * b.cz + vz3;
            min_d = std::min(min_d, d);
            max_d = std::max(max_d, d);
            m_pc_vis_tmp.emplace_back(local_c, d);
        }

        const auto vis_count = static_cast<std::uint32_t>(m_pc_vis_tmp.size());
        seg.list_offset[slot] = cursor;
        seg.visible_chunks[slot] = vis_count;
        seg_depths.emplace_back(vis_count > 0 ? min_d : std::numeric_limits<float>::max(), g);

        if (vis_count > 0) {
            // O(C) front-to-back 256-bin bucket sort so Adreno Early-Z + LRZ rejects back points.
            std::uint32_t counts[256] = {};
            const float span = max_d - min_d;
            const float inv_span = span > 1e-6f ? 255.0f / span : 0.0f;
            for (const auto& [cid, d] : m_pc_vis_tmp) {
                const int bin = std::clamp(static_cast<int>((d - min_d) * inv_span), 0, 255);
                ++counts[bin];
            }
            std::uint32_t offsets[256];
            std::uint32_t sum = 0;
            for (int b = 0; b < 256; ++b) {
                offsets[b] = sum;
                sum += counts[b];
            }
            std::uint32_t* out = dst_list + cursor;
            for (const auto& [cid, d] : m_pc_vis_tmp) {
                const int bin = std::clamp(static_cast<int>((d - min_d) * inv_span), 0, 255);
                out[offsets[bin]++] = cid;
            }
            cursor += vis_count;
            total_vis_chunks += vis_count;
            const std::uint32_t last_local = seg.chunk_count - 1u;
            const std::uint32_t tail_pts = seg.point_count - last_local * splatcore::kPackChunkSize;
            std::uint32_t seg_pts = vis_count * splatcore::kPackChunkSize;
            if (tail_pts < splatcore::kPackChunkSize) {
                // Adjust if the partial tail chunk is among the visible chunks.
                for (const auto& [cid, d] : m_pc_vis_tmp) {
                    if (cid == last_local) {
                        seg_pts -= (splatcore::kPackChunkSize - tail_pts);
                        break;
                    }
                }
            }
            total_vis_points += seg_pts;
        }
    }
    m_pc_chunk_list[slot].flush();

    std::sort(seg_depths.begin(), seg_depths.end());
    m_pc_draw_order[slot].clear();
    for (const auto& [d, g] : seg_depths) m_pc_draw_order[slot].push_back(g);

    m_last_visible_chunks = total_vis_chunks;
    m_last_visible = total_vis_points;
    if (m_pick_slot == static_cast<int>(slot)) resolve_pick(slot);
}

void SplatRenderer::prepare_frame(std::uint32_t slot, const SplatCameraParams& camera) {
    if (m_is_point_cloud) {
        prepare_point_cloud_frame(slot, camera);
        return;
    }
    CameraUbo ubo{};
    std::memcpy(ubo.view, camera.view, sizeof(ubo.view));
    std::memcpy(ubo.proj_view, camera.proj_view, sizeof(ubo.proj_view));
    std::memcpy(ubo.cam_pos, camera.cam_pos, sizeof(ubo.cam_pos));
    ubo.focal_viewport[0] = camera.focal_x;
    ubo.focal_viewport[1] = camera.focal_y;
    ubo.focal_viewport[2] = camera.viewport_w;
    ubo.focal_viewport[3] = camera.viewport_h;
    std::memcpy(m_camera[slot].mapped(), &ubo, sizeof(ubo));
    m_camera[slot].flush();
    if (!m_has_last_camera || std::memcmp(m_last_camera, &ubo, sizeof(ubo)) != 0) {
        std::memcpy(m_last_camera, &ubo, sizeof(ubo));
        m_has_last_camera = true;
        m_compute_dirty = true;
    }
    m_last_viewport[0] = camera.viewport_w;
    m_last_viewport[1] = camera.viewport_h;

    // Camera forward vector (-view row 2) for view-direction-gated sort reuse.
    {
        const float fx = -camera.view[2], fy = -camera.view[6], fz = -camera.view[10];
        const float flen = std::sqrt(fx * fx + fy * fy + fz * fz);
        if (flen > 1e-6f) {
            m_cur_fwd[0] = fx / flen;
            m_cur_fwd[1] = fy / flen;
            m_cur_fwd[2] = fz / flen;
        }
    }

    // Scene AABB 8-corner depth range (for 16-bit log-depth keys) + all-in-frustum test
    // (lets us skip splat_chunk_cull.comp completely when all 8 corners are inside the frustum).
    {
        float planes[6][4];
        extract_frustum_planes(camera.proj_view, planes);
        bool all_in = true;
        float near_depth = 3.4e38f, far_depth = 0.0f;
        for (int corner = 0; corner < 8; ++corner) {
            const float x = (corner & 1) ? m_aabb_max[0] : m_aabb_min[0];
            const float y = (corner & 2) ? m_aabb_max[1] : m_aabb_min[1];
            const float z = (corner & 4) ? m_aabb_max[2] : m_aabb_min[2];
            const float depth =
                -(camera.view[2] * x + camera.view[6] * y + camera.view[10] * z + camera.view[14]);
            near_depth = std::min(near_depth, depth);
            far_depth = std::max(far_depth, depth);
            if (depth < kNearClip) all_in = false;
            if (all_in) {
                for (int p = 0; p < 6; ++p) {
                    if (planes[p][0] * x + planes[p][1] * y + planes[p][2] * z + planes[p][3] < 0.0f) {
                        all_in = false;
                        break;
                    }
                }
            }
        }
        m_all_in_frustum = all_in;
        near_depth = std::max(near_depth, kNearClip);
        far_depth = std::max(far_depth, near_depth * 1.001f);
        m_log_depth_min = std::log(near_depth);
        m_log_depth_inv_range = 1.0f / (std::log(far_depth) - m_log_depth_min);
    }

    if (m_readback_pending[slot]) {
        m_counter_readback[slot].invalidate();
        std::uint32_t counts[2];
        std::memcpy(counts, m_counter_readback[slot].mapped(), sizeof(counts));
        m_last_visible = counts[0];
        m_last_visible_chunks = counts[1];
        m_readback_pending[slot] = false;
        update_clip_floor(m_slot_floor[slot], counts[0]);
    }
    if (m_pick_slot == static_cast<int>(slot)) resolve_pick(slot);
}

void SplatRenderer::update_clip_floor(float frame_floor, std::uint32_t visible) {
    if (!m_clip_floor_enabled || frame_floor != m_clip_floor) return;
    if (m_clip_floor_pending && m_clip_floor_raised_from > 0) {
        m_clip_floor_ratio = std::max(
            1.0f, static_cast<float>(m_clip_floor_raised_from) / static_cast<float>(std::max(visible, 1u)));
        m_clip_floor_raised_from = 0;
    }
    m_clip_floor_pending = false;
    if (visible > m_capacity) {
        const float factor = visible - m_capacity > m_capacity / 4 ? 4.0f : 2.0f;
        m_clip_floor = std::min(std::max(kClipFloorStart, effective_min_contribution() * factor), 1.0e4f);
        m_clip_floor_raised_from = visible;
        m_clip_floor_calm = 0;
        m_clip_floor_pending = true;
        m_compute_dirty = true;
        m_sorted_valid = false;
    } else if (m_clip_floor > 0.0f &&
               static_cast<float>(visible) * m_clip_floor_ratio < 0.9f * static_cast<float>(m_capacity)) {
        if (++m_clip_floor_calm >= kClipFloorCalmFrames) {
            m_clip_floor /= 1.5f;
            if (m_clip_floor < kClipFloorStart || m_clip_floor <= m_min_contribution) m_clip_floor = 0.0f;
            m_clip_floor_calm = 0;
            m_clip_floor_pending = true;
            m_compute_dirty = true;
            m_sorted_valid = false;
        }
    } else {
        m_clip_floor_calm = 0;
    }
}

bool SplatRenderer::record_point_cloud_compute(VkCommandBuffer cmd, std::uint32_t slot, GpuTimer* timer) {
    if (!m_pick_requested) {
        if (timer != nullptr) {
            timer->stamp(cmd, slot);
            timer->stamp(cmd, slot);
        }
        return false;
    }

    if (timer != nullptr) timer->stamp(cmd, slot);  // cull = 0
    vkCmdFillBuffer(cmd, m_pick.handle(), 0, sizeof(std::uint32_t), 0);
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pc_pick_pipe.handle());
    for (const PcSegment& seg : m_pc_segments) {
        const std::uint32_t vis_chunks = seg.visible_chunks[slot];
        if (vis_chunks == 0) continue;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pc_pick_pipe.layout(), 0, 1,
                                &seg.pick_sets[slot], 0, nullptr);
        const PointPickPush push{{m_pick_px[0], m_pick_px[1]},
                                 seg.point_count,
                                 seg.list_offset[slot],
                                 m_pc_point_radius_m,
                                 m_pc_point_size_scale,
                                 kPickCapacity};
        vkCmdPushConstants(cmd, m_pc_pick_pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, vis_chunks, 1, 1);
    }
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    const VkBufferCopy region{0, 0, kPickBytes};
    vkCmdCopyBuffer(cmd, m_pick.handle(), m_pick_readback[slot].handle(), 1, &region);
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    std::memcpy(m_pick_camera, m_last_camera, sizeof(m_pick_camera));
    m_pick_slot = static_cast<int>(slot);
    m_pick_requested = false;
    if (timer != nullptr) timer->stamp(cmd, slot);
    return true;
}

bool SplatRenderer::record_compute(VkCommandBuffer cmd, std::uint32_t slot, GpuTimer* timer) {
    if (m_is_point_cloud) {
        return record_point_cloud_compute(cmd, slot, timer);
    }
    if (!m_compute_dirty) {
        if (timer != nullptr) {
            timer->stamp(cmd, slot);
            timer->stamp(cmd, slot);
        }
        return false;
    }
    m_compute_dirty = false;

    const float eff_min_contrib = effective_min_contribution();
    const float scaled_min_contribution =
        eff_min_contrib * m_last_viewport[0] * m_last_viewport[1] / kContributionReferencePixels;
    const float cov_strength =
        m_has_coverage ? 1.0f - (1.0f - m_coverage_strength) * (1.0f - m_coverage_strength) : 0.0f;

    // View-direction-gated sort reuse: when all chunks are in the sorted set and the camera's
    // forward vector stayed within 1.5 deg (true on pan, pinch-zoom, and roll!), skip chunk_cull,
    // preprocess, prepare, and ALL radix sort passes — just reproject directly into draw order!
    const float fwd_dot =
        m_cur_fwd[0] * m_sorted_fwd[0] + m_cur_fwd[1] * m_sorted_fwd[1] + m_cur_fwd[2] * m_sorted_fwd[2];
    const bool can_reproject = m_sorted_valid && m_sorted_all_in_frustum && fwd_dot >= kCos1_5Deg &&
                               !m_pick_requested && m_draw_probe == DrawProbe::kNone &&
                               m_draw_mode == DrawMode::kTriangle && m_key_bits == m_sorted_key_bits &&
                               eff_min_contrib == m_sorted_min_contrib &&
                               m_coverage_strength == m_sorted_cov_strength &&
                               m_coverage_cos_full == m_sorted_cov_cos_full &&
                               m_coverage_cos_zero == m_sorted_cov_cos_zero;

    const std::uint32_t dst = m_double_buffered ? (1u - m_active_rec_buf) : 0u;
    const bool need_vertex_barrier =
        !m_double_buffered || (m_draw_mode == DrawMode::kTriangle && m_draw_probe == DrawProbe::kSortedCopy);

    if (can_reproject) {
        const std::uint32_t src = m_sorted_buf;
        memory_barrier(
            cmd,
            (need_vertex_barrier ? (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT)
                                 : VkPipelineStageFlags2{0}) |
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                (need_vertex_barrier ? VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT : VkAccessFlags2{0}),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);

        if (timer != nullptr) timer->stamp(cmd, slot);  // cull = 0 ms

        if (dst != src) {
            const VkBufferCopy copy_cmd{0, 0, kDrawCmdUints * sizeof(std::uint32_t)};
            vkCmdCopyBuffer(cmd, m_draw_cmd[src].handle(), m_draw_cmd[dst].handle(), 1, &copy_cmd);
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_reproject_pipe.handle());
        ReprojectPush rpush{0,
                            m_sh_degree,
                            m_sh1_scale,
                            kNearClip,
                            scaled_min_contribution,
                            cov_strength,
                            m_coverage_cos_full,
                            m_coverage_cos_zero,
                            m_sh1_palette != 0 ? 1u : 0u,
                            0,
                            kSortElementsPerBlock};
        for (const Segment& seg : m_segments) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_reproject_pipe.layout(), 0, 1,
                                    &seg.reproject_sets[slot][src][dst], 0, nullptr);
            rpush.count = seg.count;
            rpush.splat_base = seg.first;
            vkCmdPushConstants(cmd, m_reproject_pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpush),
                               &rpush);
            vkCmdDispatchIndirect(cmd, m_sort_dispatch.handle(), 0);
        }

        if (timer != nullptr) timer->stamp(cmd, slot);  // preprocess = reproject, sort = 0 ms

        memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

        m_active_rec_buf = dst;
        m_active_sequential = true;
        return true;
    }

    // Full compute + radix sort path. With double-buffered records/values/draw_cmd, we only wait
    // on prior COMPUTE | COPY work — Frame N compute overlaps Frame N-1's TBDR tile draw!
    memory_barrier(
        cmd,
        (need_vertex_barrier ? (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT)
                             : VkPipelineStageFlags2{0}) |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            (need_vertex_barrier ? VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT : VkAccessFlags2{0}),
        VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    // Skip splat_chunk_cull.comp when all 8 scene AABB corners are inside the frustum and
    // chunk contribution culling is inactive.
    const bool skip_chunk_cull =
        m_all_in_frustum && (scaled_min_contribution <= 0.0f || !m_chunk_contribution_cull);
    const bool run_chunk_cull = m_chunk_cull && !skip_chunk_cull;

    if (run_chunk_cull) {
        vkCmdFillBuffer(cmd, m_counter.handle(), 0, 2 * sizeof(std::uint32_t), 0);
    } else {
        vkCmdFillBuffer(cmd, m_counter.handle(), 0, sizeof(std::uint32_t), 0);
        vkCmdFillBuffer(cmd, m_counter.handle(), sizeof(std::uint32_t), sizeof(std::uint32_t), m_chunk_count);
    }
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    m_slot_floor[slot] = m_clip_floor;
    if (run_chunk_cull) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_chunk_cull_pipe.handle());
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_chunk_cull_pipe.layout(), 0, 1,
                                &m_segments[0].compute_sets[slot][dst], 0, nullptr);
        const ChunkCullPush cull_push{m_chunk_count,
                                      m_chunk_contribution_cull ? scaled_min_contribution : 0.0f, kNearClip,
                                      m_segment_splats / splatcore::kPackChunkSize};
        vkCmdPushConstants(cmd, m_chunk_cull_pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cull_push),
                           &cull_push);
        vkCmdDispatch(cmd, 1, 1, 1);
        memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    }
    if (timer != nullptr) timer->stamp(cmd, slot);  // boundary: chunk cull / preprocess

    const bool use_16bit_keys = (m_key_bits == 16 && m_sort.supports_16bit_keys() &&
                                 m_preprocess16.handle() != VK_NULL_HANDLE);
    const Pipeline& preprocess_pipe = use_16bit_keys ? m_preprocess16 : m_preprocess;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, preprocess_pipe.handle());
    PreprocessPush push{0,
                        m_sh_degree,
                        m_sh1_scale,
                        kNearClip,
                        static_cast<std::uint32_t>(m_key_bits),
                        m_log_depth_min,
                        m_log_depth_inv_range,
                        run_chunk_cull ? 1u : 0u,
                        scaled_min_contribution,
                        cov_strength,
                        m_coverage_cos_full,
                        m_coverage_cos_zero,
                        m_capacity,
                        m_sh1_palette != 0 ? 1u : 0u,
                        0,
                        0,
                        0u};  // write_values = 0 (elided via RadixSort identity_pass0!)
    for (std::size_t g = 0; g < m_segments.size(); ++g) {
        const Segment& seg = m_segments[g];
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, preprocess_pipe.layout(), 0, 1,
                                &seg.compute_sets[slot][dst], 0, nullptr);
        push.count = seg.count;
        push.list_base = seg.first / splatcore::kPackChunkSize;
        push.splat_base = seg.first;
        vkCmdPushConstants(cmd, preprocess_pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        if (run_chunk_cull) {
            vkCmdDispatchIndirect(cmd, m_cull_dispatch.handle(), VkDeviceSize{3} * sizeof(std::uint32_t) * g);
        } else {
            vkCmdDispatch(cmd, (seg.count + kWorkgroupSize - 1) / kWorkgroupSize, 1, 1);
        }
    }
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                       VK_ACCESS_2_TRANSFER_READ_BIT);
    if (timer != nullptr) timer->stamp(cmd, slot);  // boundary: preprocess / prepare+sort

    const VkBufferCopy counter_region{0, 0, 2 * sizeof(std::uint32_t)};
    vkCmdCopyBuffer(cmd, m_counter.handle(), m_counter_readback[slot].handle(), 1, &counter_region);
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    m_readback_pending[slot] = true;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_prepare.handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_prepare.layout(), 0, 1, &m_prepare_sets[dst],
                            0, nullptr);
    const PreparePush prepare_push{kSortElementsPerBlock, static_cast<std::uint32_t>(m_draw_mode),
                                   kQuadsPerBatch, m_capacity};
    vkCmdPushConstants(cmd, m_prepare.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prepare_push),
                       &prepare_push);
    vkCmdDispatch(cmd, 1, 1, 1);
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

    const bool pick = m_pick_requested;
    m_sort.record_indirect(cmd, m_keys, m_values[dst], m_sort_dispatch, m_key_bits, pick,
                           /*identity_pass0=*/true, /*keys_are_16bit=*/use_16bit_keys,
                           /*binding_slot=*/dst);

    memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    if (m_draw_mode == DrawMode::kTriangle && m_draw_probe == DrawProbe::kSortedCopy) {
        record_sorted_copy(cmd, dst);
    }
    if (pick) record_pick(cmd, slot, dst, use_16bit_keys);

    m_active_rec_buf = dst;
    m_sorted_buf = dst;
    m_active_sequential = false;
    m_sorted_valid = true;
    std::memcpy(m_sorted_fwd, m_cur_fwd, sizeof(m_sorted_fwd));
    m_sorted_all_in_frustum = m_all_in_frustum && (m_count <= m_capacity) && (eff_min_contrib <= 0.0f);
    m_sorted_key_bits = m_key_bits;
    m_sorted_min_contrib = eff_min_contrib;
    m_sorted_cov_strength = m_coverage_strength;
    m_sorted_cov_cos_full = m_coverage_cos_full;
    m_sorted_cov_cos_zero = m_coverage_cos_zero;
    return true;
}

splatcore::Status SplatRenderer::set_draw_probe(DrawProbe probe) {
    if (m_is_point_cloud) {
        m_draw_probe = probe;
        return splatcore::Status::success();
    }
    if (probe != DrawProbe::kNone && m_context != nullptr) {
        if (splatcore::Status ps = ensure_draw_probe_pipeline(probe); !ps.ok()) return ps;
    }
    if (probe == DrawProbe::kSortedCopy && m_context == nullptr) {
        return splatcore::Status::failure("the sorted-copy draw probe needs an initialized renderer");
    }
    if (probe == DrawProbe::kSortedCopy && m_sorted_records.handle() == VK_NULL_HANDLE) {
        const VkDevice device = m_context->device();
        splatcore::Status s =
            m_sorted_records.init(m_context->allocator(), VkDeviceSize{m_capacity} * kRecordBytes,
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        if (!s.ok()) return s;
        const std::uint32_t nb = buf_count();
        for (std::uint32_t b = 0; b < nb; ++b) {
            splatcore::Result<VkDescriptorSet> copy_set = m_pool.allocate(m_copy_layout.handle());
            splatcore::Result<VkDescriptorSet> draw_set = m_pool.allocate(m_draw_layout.handle());
            if (!copy_set || !draw_set) {
                m_sorted_records.destroy();
                return splatcore::Status::failure(!copy_set ? copy_set.error() : draw_set.error());
            }
            m_copy_sets[b] = copy_set.value();
            m_draw_copy_sets[b] = draw_set.value();
            const VkBuffer copy_buffers[] = {m_records[b].handle(), m_values[b].handle(),
                                             m_sort.args_buffer().handle(), m_sorted_records.handle()};
            for (std::uint32_t idx = 0; idx < 4; ++idx) {
                write_buffer_descriptor(device, m_copy_sets[b], idx, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                        copy_buffers[idx]);
            }
            const VkBuffer draw_buffers[] = {m_sorted_records.handle(), m_values[b].handle(),
                                             m_draw_cmd[b].handle()};
            for (std::uint32_t idx = 0; idx < 3; ++idx) {
                write_buffer_descriptor(device, m_draw_copy_sets[b], idx, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                        draw_buffers[idx]);
            }
        }
    }
    m_draw_probe = probe;
    m_compute_dirty = true;
    m_sorted_valid = false;
    return splatcore::Status::success();
}

void SplatRenderer::record_sorted_copy(VkCommandBuffer cmd, std::uint32_t buf) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_copy_pipe.handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_copy_pipe.layout(), 0, 1, &m_copy_sets[buf],
                            0, nullptr);
    const SortedCopyPush push{kSortElementsPerBlock};
    vkCmdPushConstants(cmd, m_copy_pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatchIndirect(cmd, m_sort_dispatch.handle(), 0);
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

void SplatRenderer::request_pick(float x_px, float y_px) {
    m_pick_px[0] = x_px;
    m_pick_px[1] = y_px;
    m_pick_requested = true;
    m_pick_result = PickResult::kNone;
    m_compute_dirty = true;
}

SplatRenderer::PickResult SplatRenderer::take_pick(float world[3]) {
    if (m_pick_result == PickResult::kHit || m_pick_result == PickResult::kMiss) {
        const PickResult result = m_pick_result;
        if (result == PickResult::kHit) std::memcpy(world, m_pick_world, sizeof(m_pick_world));
        m_pick_result = PickResult::kNone;
        return result;
    }
    return m_pick_requested || m_pick_slot >= 0 ? PickResult::kPending : PickResult::kNone;
}

void SplatRenderer::record_pick(VkCommandBuffer cmd, std::uint32_t slot, std::uint32_t buf,
                                bool keys_are_16bit) {
    vkCmdFillBuffer(cmd, m_pick.handle(), 0, sizeof(std::uint32_t), 0);
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pick_pipe.handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pick_pipe.layout(), 0, 1, &m_pick_sets[buf],
                            0, nullptr);
    const PickPush push{{m_pick_px[0], m_pick_px[1]},
                        {m_last_viewport[0], m_last_viewport[1]},
                        static_cast<std::uint32_t>(m_key_bits),
                        keys_are_16bit ? 1u : 0u,
                        m_log_depth_min,
                        m_log_depth_inv_range,
                        kPickCapacity};
    vkCmdPushConstants(cmd, m_pick_pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (m_capacity + kWorkgroupSize - 1) / kWorkgroupSize, 1, 1);
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    const VkBufferCopy region{0, 0, kPickBytes};
    vkCmdCopyBuffer(cmd, m_pick.handle(), m_pick_readback[slot].handle(), 1, &region);
    memory_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    std::memcpy(m_pick_camera, m_last_camera, sizeof(m_pick_camera));
    m_pick_slot = static_cast<int>(slot);
    m_pick_requested = false;
}

void SplatRenderer::resolve_pick(std::uint32_t slot) {
    m_pick_slot = -1;
    m_pick_readback[slot].invalidate();
    const auto* data = static_cast<const unsigned char*>(m_pick_readback[slot].mapped());
    std::uint32_t count = 0;
    std::memcpy(&count, data, sizeof(count));
    count = std::min(count, kPickCapacity);
    m_pick_result = PickResult::kMiss;
    if (count == 0) return;

    struct PickHit {
        float first;
        float second;
        bool operator<(const PickHit& o) const {
            return first < o.first || (first == o.first && second < o.second);
        }
    };
    static_assert(sizeof(PickHit) == 8);
    std::vector<PickHit> hits(count);
    std::memcpy(hits.data(), data + 2 * sizeof(std::uint32_t), count * sizeof(hits[0]));

    CameraUbo camera;
    std::memcpy(&camera, m_pick_camera, sizeof(camera));

    if (m_is_point_cloud) {
        // Prefer the frontmost point within 5 px of the tap; fall back to closest ray distance.
        float tight_depth = std::numeric_limits<float>::max();
        bool has_tight = false;
        float best_dist = std::numeric_limits<float>::max();
        float fallback_depth = 0.0f;
        for (const auto& [depth, dist_px] : hits) {
            if (dist_px <= 5.0f && depth < tight_depth) {
                tight_depth = depth;
                has_tight = true;
            }
            if (dist_px < best_dist || (dist_px == best_dist && depth < fallback_depth)) {
                best_dist = dist_px;
                fallback_depth = depth;
            }
        }
        const float depth = has_tight ? tight_depth : fallback_depth;
        unproject_pick_world(camera, m_pick_px, depth, m_pick_world);
        m_pick_result = PickResult::kHit;
        return;
    }

    std::sort(hits.begin(), hits.end());  // front to back: (depth, alpha)
    float transmittance = 1.0f;
    for (const auto& [depth, alpha] : hits) transmittance *= 1.0f - alpha;
    const float covered = 1.0f - transmittance;
    if (covered < 0.1f) return;
    float depth = hits.back().first;
    transmittance = 1.0f;
    for (const auto& [d, alpha] : hits) {
        transmittance *= 1.0f - alpha;
        if (1.0f - transmittance >= 0.5f * covered) {
            depth = d;
            break;
        }
    }
    unproject_pick_world(camera, m_pick_px, depth, m_pick_world);
    m_pick_result = PickResult::kHit;
}

void SplatRenderer::record_point_cloud_draw(VkCommandBuffer cmd, std::uint32_t slot) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pc_draw_pipe.handle());
    for (const std::uint32_t g : m_pc_draw_order[slot]) {
        const PcSegment& seg = m_pc_segments[g];
        const std::uint32_t vis_chunks = seg.visible_chunks[slot];
        if (vis_chunks == 0) continue;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pc_draw_pipe.layout(), 0, 1,
                                &seg.draw_sets[slot], 0, nullptr);
        const PointCloudDrawPush push{seg.point_count, seg.list_offset[slot], m_pc_point_radius_m,
                                      m_pc_point_size_scale};
        vkCmdPushConstants(cmd, m_pc_draw_pipe.layout(), VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
        vkCmdDraw(cmd, vis_chunks * splatcore::kPackChunkSize, 1, 0, 0);
    }
}

void SplatRenderer::record_draw(VkCommandBuffer cmd, std::uint32_t slot) {
    if (m_is_point_cloud) {
        record_point_cloud_draw(cmd, slot);
        return;
    }
    const std::uint32_t buf = m_active_rec_buf;
    const bool use_seq = m_active_sequential && m_draw_mode == DrawMode::kTriangle &&
                         m_draw_probe == DrawProbe::kNone;
    const bool probe = m_draw_mode == DrawMode::kTriangle && (m_draw_probe != DrawProbe::kNone || use_seq);
    const DrawProbe active_probe = use_seq ? DrawProbe::kSequential : m_draw_probe;
    const Pipeline& draw = probe ? m_draw_probes[static_cast<std::uint32_t>(active_probe)]
                                 : m_draw[static_cast<std::uint32_t>(m_draw_mode)];
    const VkDescriptorSet set =
        probe && active_probe == DrawProbe::kSortedCopy ? m_draw_copy_sets[buf] : m_draw_sets[buf];
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw.handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw.layout(), 0, 1, &set, 0, nullptr);
    if (m_draw_mode == DrawMode::kIndexedBatch) {
        vkCmdBindIndexBuffer(cmd, m_quad_indices.handle(), 0, VK_INDEX_TYPE_UINT16);
        vkCmdDrawIndexedIndirect(cmd, m_draw_cmd[buf].handle(), 0, 1, 5 * sizeof(std::uint32_t));
    } else {
        vkCmdDrawIndirect(cmd, m_draw_cmd[buf].handle(), 0, 1, 4 * sizeof(std::uint32_t));
    }
}

void SplatRenderer::set_coverage_angles(float full_deg, float zero_deg) {
    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    const float full = std::clamp(full_deg, 0.0f, 180.0f);
    const float zero = std::clamp(zero_deg, full + 0.1f, 180.0f);
    m_coverage_cos_full = std::cos(full * kDegToRad);
    m_coverage_cos_zero = std::cos(zero * kDegToRad);
    m_compute_dirty = true;
    m_sorted_valid = false;
}

void SplatRenderer::destroy() {
    if (m_context == nullptr) return;
    m_context->wait_idle();
    m_chunk_cull_pipe.destroy();
    m_preprocess.destroy();
    m_preprocess16.destroy();
    m_reproject_pipe.destroy();
    m_prepare.destroy();
    for (Pipeline& draw : m_draw) draw.destroy();
    for (Pipeline& draw : m_draw_probes) draw.destroy();
    m_copy_pipe.destroy();
    m_pick_pipe.destroy();
    m_pc_draw_pipe.destroy();
    m_pc_pick_pipe.destroy();
    m_sort.destroy();
    m_pool.destroy();
    for (std::uint32_t b = 0; b < kNumRecBufs; ++b) {
        m_prepare_sets[b] = VK_NULL_HANDLE;
        m_draw_sets[b] = VK_NULL_HANDLE;
        m_pick_sets[b] = VK_NULL_HANDLE;
        m_copy_sets[b] = VK_NULL_HANDLE;
        m_draw_copy_sets[b] = VK_NULL_HANDLE;
        m_records[b].destroy();
        m_values[b].destroy();
        m_visible_ids[b].destroy();
        m_draw_cmd[b].destroy();
    }
    m_copy_layout.destroy();
    m_sorted_records.destroy();
    m_draw_probe = DrawProbe::kNone;
    m_compute_layout.destroy();
    m_reproject_layout.destroy();
    m_prepare_layout.destroy();
    m_draw_layout.destroy();
    m_pick_layout.destroy();
    m_pc_draw_layout.destroy();
    m_pc_pick_layout.destroy();
    m_segments.clear();
    m_pc_segments.clear();
    m_pc_chunks.clear();
    m_pc_vis_tmp.clear();
    for (std::uint32_t f = 0; f < kFramesInFlight; ++f) {
        m_pc_chunk_list[f].destroy();
        m_pc_draw_order[f].clear();
        m_counter_readback[f].destroy();
        m_camera[f].destroy();
        m_pick_readback[f].destroy();
        m_readback_pending[f] = false;
    }
    m_segment_splats = 0;
    m_sh1.destroy();
    m_coverage.destroy();
    m_keys.destroy();
    m_chunks.destroy();
    m_chunk_list.destroy();
    m_cull_dispatch.destroy();
    m_counter.destroy();
    m_sort_dispatch.destroy();
    m_quad_indices.destroy();
    m_pick.destroy();
    m_pick_slot = -1;
    m_pick_requested = false;
    m_pick_result = PickResult::kNone;
    m_is_point_cloud = false;
    m_double_buffered = false;
    m_sorted_valid = false;
    m_active_rec_buf = 0;
    m_sorted_buf = 0;
    m_active_sequential = false;
    m_has_last_camera = false;
    m_color_format = VK_FORMAT_UNDEFINED;
    m_depth_format = VK_FORMAT_UNDEFINED;
    m_required_subgroup = 0;
    m_context = nullptr;
}

}  // namespace splatrender
