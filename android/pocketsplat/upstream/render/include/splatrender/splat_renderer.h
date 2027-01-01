#pragma once

#include <volk.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "splatcore/pack.h"
#include "splatcore/result.h"
#include "splatrender/radix_sort.h"
#include "splatrender/vk_buffer.h"
#include "splatrender/vk_context.h"
#include "splatrender/vk_descriptors.h"
#include "splatrender/vk_frame.h"
#include "splatrender/vk_pipeline.h"
#include "splatrender/vk_timer.h"

namespace splatrender {

// Pixel count that SplatRenderer::set_min_contribution's unit refers to: the phone protocol's
// 864x1872 internal image.
inline constexpr float kContributionReferencePixels = 864.0f * 1872.0f;

// Everything in RUB world space; matrices column-major.
struct SplatCameraParams {
    float view[16];       // world -> view (camera looks along -z)
    float proj_view[16];  // Vulkan NDC: y down, depth [0,1]
    float cam_pos[3];
    float focal_x = 0.0f, focal_y = 0.0f;  // pixels
    float viewport_w = 0.0f, viewport_h = 0.0f;
};

// Renders either a 3DGS GpuPack (GPU-driven cull/preprocess/sort/draw with 16 B uvec4 draw
// records, 16-bit native keys, double-buffered compute->draw overlap, and view-direction sort
// reuse) OR a PointCloudPack (opaque hardware-depth point-cloud fast path with CPU front-to-back
// chunk sorting, zero compute/sort passes, and multi-segment SSBOs supporting 10M-20M+ points).
class SplatRenderer {
public:
    SplatRenderer() = default;
    ~SplatRenderer() { destroy(); }
    SplatRenderer(const SplatRenderer&) = delete;
    SplatRenderer& operator=(const SplatRenderer&) = delete;

    // Size limits. Per-splat arrays are split into segments capped by maxStorageBufferRange
    // (Adreno 740/750: 128 MB). With 16 B uvec4 draw records, max_visible doubles from 4.19M
    // to 8.38M visible splats on 128 MB devices.
    static constexpr std::uint32_t kRecordBytes = 16;
    static constexpr std::uint32_t kSegmentBytesPerSplat = 12;  // widest per-splat array (one binding)
    static constexpr std::uint64_t kMaxBytesPerSplat = 45;      // conservative upper bound (direct SH1 + cov)
    // Per visible slot: 16 B record, 4 B value, 4 B visible_id, 2-4 B key, plus sort scratch.
    static constexpr std::uint64_t kBytesPerVisibleSlot = 48;
    static constexpr std::uint64_t kFixedSlackBytes = 32ull << 20;  // palette, chunk lists, pick, UBOs

    // `available`: the memory to fit in; 0 = context.device_local_available().
    static std::uint64_t max_splats(const Context& context, std::uint64_t bytes_per_splat = kMaxBytesPerSplat,
                                    std::uint64_t available = 0);
    static std::uint64_t max_visible(const Context& context) {
        return context.max_storage_buffer_range() / kRecordBytes;
    }
    // Memory-bounded point count for Track A opaque point clouds (16 B/pt GPU, multi-segment).
    static std::uint64_t max_point_cloud_points(const Context& context, std::uint64_t available = 0);

    // 3DGS scene init.
    // `coverage`: optional per-splat observed-direction masks (splatcore/coverage.h, pack order).
    // `visible_capacity`: 0 = min(splat count, max_visible).
    // `segment_splats`: 0 = the device's segment size.
    splatcore::Status init(Context& context, const splatcore::GpuPack& pack, VkFormat color_format,
                           const std::vector<std::uint32_t>* coverage = nullptr,
                           std::uint32_t visible_capacity = 0, std::uint32_t segment_splats = 0);

    // Track A: opaque hardware-depth point-cloud fast path (zero sort passes, zero point drops,
    // multi-segment SSBOs for 10M-20M+ points). The host attaches a depth image matching
    // `depth_format` when `is_point_cloud()` is true.
    splatcore::Status init_point_cloud(Context& context, const splatcore::PointCloudPack& pack,
                                       VkFormat color_format, VkFormat depth_format);

    void destroy();

    bool is_point_cloud() const { return m_is_point_cloud; }
    void set_point_size_scale(float s) { m_pc_point_size_scale = std::clamp(s, 0.25f, 8.0f); }
    float point_size_scale() const { return m_pc_point_size_scale; }

    // 32 (exact float depth order) or 16 (2 sort passes, native uint16_t log depth when supported).
    void set_key_bits(int bits);
    int key_bits() const { return m_key_bits; }

    // Contribution culling threshold (reference pixels on 864x1872). 0 = 100%-visibility mode
    // (never drops distant fine splats on ext < 0.5 or dilation alpha decay).
    void set_min_contribution(float pixels) {
        const float p = pixels > 0.0f ? pixels : 0.0f;
        if (p != m_min_contribution) {
            m_min_contribution = p;
            m_compute_dirty = true;
            m_sorted_valid = false;
        }
    }
    float min_contribution() const { return m_min_contribution; }

    // Clip guard (ADR-0016).
    void set_clip_floor_enabled(bool enabled) {
        m_clip_floor_enabled = enabled;
        if (!enabled && m_clip_floor > 0.0f) {
            m_clip_floor = 0.0f;
            m_compute_dirty = true;
            m_sorted_valid = false;
        }
    }
    float clip_floor() const { return m_clip_floor; }
    float effective_min_contribution() const { return std::max(m_min_contribution, m_clip_floor); }
    bool wants_frame() const { return !m_is_point_cloud && m_clip_floor_pending; }
    static constexpr float kClipFloorStart = 0.1f;
    static constexpr std::uint32_t kClipFloorCalmFrames = 30;

    // Coverage fade (ADR-0013).
    void set_coverage_strength(float strength) {
        const float s = strength < 0.0f ? 0.0f : (strength > 1.0f ? 1.0f : strength);
        if (s != m_coverage_strength) {
            m_coverage_strength = s;
            m_compute_dirty = true;
            m_sorted_valid = false;
        }
    }
    float coverage_strength() const { return m_coverage_strength; }
    bool has_coverage() const { return m_has_coverage; }
    void set_coverage_angles(float full_deg, float zero_deg);
    static constexpr float kDefaultCoverageFullDeg = 35.0f;
    static constexpr float kDefaultCoverageZeroDeg = 90.0f;

    void set_chunk_contribution_cull(bool enabled) {
        m_chunk_contribution_cull = enabled;
        m_compute_dirty = true;
        m_sorted_valid = false;
    }

    void set_chunk_cull(bool enabled) {
        m_chunk_cull = enabled;
        m_compute_dirty = true;
        m_sorted_valid = false;
    }
    bool chunk_cull() const { return m_chunk_cull; }

    enum class DrawMode : std::uint32_t {
        kVertex6 = 0,       // two triangles, 6 vertices per splat
        kInstanced4 = 1,    // one instance per splat, 4-vertex triangle strip
        kIndexedBatch = 2,  // shared index buffer of kQuadsPerBatch quads
        kTriangle = 3,      // one equilateral triangle per splat (default)
    };
    static constexpr std::uint32_t kDrawModeCount = 4;
    static constexpr DrawMode kDefaultDrawMode = DrawMode::kTriangle;
    static constexpr std::uint32_t kQuadsPerBatch = 1024;
    void set_draw_mode(DrawMode mode);
    DrawMode draw_mode() const { return m_draw_mode; }

    enum class DrawProbe : std::uint32_t {
        kNone = 0,
        kSequential = 1,
        kTiny = 2,
        kClip = 3,
        kNoBlend = 4,
        kNoFragment = 5,
        kSortedCopy = 6,
    };
    static constexpr std::uint32_t kDrawProbeCount = 7;
    splatcore::Status set_draw_probe(DrawProbe probe);
    DrawProbe draw_probe() const { return m_draw_probe; }

    void prepare_frame(std::uint32_t slot, const SplatCameraParams& camera);

    // Outside dynamic rendering. Returns false in point-cloud mode (except on a double-tap pick
    // frame) and on idle 3DGS frames where camera/settings are unchanged.
    bool record_compute(VkCommandBuffer cmd, std::uint32_t slot, GpuTimer* timer = nullptr);
    void record_draw(VkCommandBuffer cmd, std::uint32_t slot);  // inside dynamic rendering

    std::uint32_t splat_count() const { return m_count; }
    std::uint32_t visible_capacity() const { return m_capacity; }
    std::uint32_t chunk_count() const { return m_chunk_count; }
    std::uint32_t segment_count() const {
        return m_is_point_cloud ? static_cast<std::uint32_t>(m_pc_segments.size())
                                : static_cast<std::uint32_t>(m_segments.size());
    }
    std::uint32_t segment_splats() const { return m_segment_splats; }
    std::uint32_t sh_degree() const { return m_sh_degree; }
    std::uint32_t sh1_palette() const { return m_sh1_palette; }
    std::uint32_t last_visible_count() const { return m_last_visible; }
    std::uint32_t last_visible_chunks() const { return m_last_visible_chunks; }
    std::uint32_t last_clipped_count() const {
        return m_last_visible > m_capacity ? m_last_visible - m_capacity : 0;
    }

    // Depth pick (double-tap pivot): works for both 3DGS scenes and Track A point clouds.
    enum class PickResult { kNone, kPending, kHit, kMiss };
    void request_pick(float x_px, float y_px);  // framebuffer pixels, y down
    PickResult take_pick(float world[3]);

private:
    static constexpr std::uint32_t kNumRecBufs = 2;

    std::uint32_t buf_count() const { return m_double_buffered ? kNumRecBufs : 1u; }
    splatcore::Status ensure_preprocess_pipeline(bool use_16bit);
    splatcore::Status ensure_draw_pipeline(DrawMode mode);
    splatcore::Status ensure_draw_probe_pipeline(DrawProbe probe);

    void prepare_point_cloud_frame(std::uint32_t slot, const SplatCameraParams& camera);
    bool record_point_cloud_compute(VkCommandBuffer cmd, std::uint32_t slot, GpuTimer* timer);
    void record_point_cloud_draw(VkCommandBuffer cmd, std::uint32_t slot);

    Context* m_context = nullptr;
    VkFormat m_color_format = VK_FORMAT_UNDEFINED;
    VkFormat m_depth_format = VK_FORMAT_UNDEFINED;
    std::uint32_t m_required_subgroup = 0;
    bool m_is_point_cloud = false;

    std::uint32_t m_count = 0;
    std::uint32_t m_capacity = 0;
    std::uint32_t m_chunk_count = 0;
    std::uint32_t m_sh_degree = 0;
    float m_sh1_scale = 0.0f;
    std::uint32_t m_sh1_palette = 0;
    float m_aabb_min[3] = {}, m_aabb_max[3] = {};
    float m_log_depth_min = 0.0f, m_log_depth_inv_range = 1.0f;
    int m_key_bits = 32;
    float m_min_contribution = 0.0f;
    bool m_clip_floor_enabled = true;
    float m_clip_floor = 0.0f;
    float m_slot_floor[kFramesInFlight] = {};
    std::uint32_t m_clip_floor_calm = 0;
    bool m_clip_floor_pending = false;
    std::uint32_t m_clip_floor_raised_from = 0;
    static constexpr float kClipFloorDefaultRatio = 1.0f / 0.6f;
    float m_clip_floor_ratio = kClipFloorDefaultRatio;
    void update_clip_floor(float frame_floor, std::uint32_t visible);
    bool m_has_coverage = false;
    float m_coverage_strength = 0.0f;
    float m_coverage_cos_full = 0.0f, m_coverage_cos_zero = 0.0f;
    bool m_chunk_cull = true;
    bool m_chunk_contribution_cull = true;
    DrawMode m_draw_mode = kDefaultDrawMode;
    DrawProbe m_draw_probe = DrawProbe::kNone;
    bool m_compute_dirty = true;
    std::uint32_t m_last_visible = 0;
    std::uint32_t m_last_visible_chunks = 0;

    // Frustum & view-direction-gated sort reuse state.
    bool m_all_in_frustum = false;
    float m_cur_fwd[3] = {0.0f, 0.0f, -1.0f};
    bool m_sorted_valid = false;
    bool m_sorted_all_in_frustum = false;
    float m_sorted_fwd[3] = {0.0f, 0.0f, -1.0f};
    int m_sorted_key_bits = 32;
    float m_sorted_min_contrib = 0.0f;
    float m_sorted_cov_strength = 0.0f;
    float m_sorted_cov_cos_full = 0.0f;
    float m_sorted_cov_cos_zero = 0.0f;

    // Double-buffered compute->draw state (m_double_buffered == true when VRAM permits).
    bool m_double_buffered = false;
    std::uint32_t m_active_rec_buf = 0;
    std::uint32_t m_sorted_buf = 0;
    bool m_active_sequential = false;

    // 3DGS per-segment static data + descriptor sets.
    struct Segment {
        std::uint32_t first = 0, count = 0;
        Buffer positions, scale_rot, color, sh1, coverage;
        VkDescriptorSet compute_sets[kFramesInFlight][kNumRecBufs] = {};
        VkDescriptorSet reproject_sets[kFramesInFlight][kNumRecBufs][kNumRecBufs] = {};
    };
    std::vector<Segment> m_segments;
    std::uint32_t m_segment_splats = 0;
    Buffer m_sh1;
    Buffer m_coverage;
    Buffer m_records[kNumRecBufs];
    Buffer m_values[kNumRecBufs];
    Buffer m_visible_ids[kNumRecBufs];
    Buffer m_draw_cmd[kNumRecBufs];
    Buffer m_keys;
    Buffer m_chunks;
    Buffer m_chunk_list;
    Buffer m_cull_dispatch;
    Buffer m_counter;
    Buffer m_sort_dispatch;
    Buffer m_quad_indices;
    Buffer m_camera[kFramesInFlight];
    Buffer m_counter_readback[kFramesInFlight];
    bool m_readback_pending[kFramesInFlight] = {};
    DescriptorSetLayout m_compute_layout, m_reproject_layout, m_prepare_layout, m_draw_layout;
    DescriptorPool m_pool;
    VkDescriptorSet m_prepare_sets[kNumRecBufs] = {};
    VkDescriptorSet m_draw_sets[kNumRecBufs] = {};
    Pipeline m_chunk_cull_pipe, m_preprocess, m_preprocess16, m_reproject_pipe, m_prepare;
    Pipeline m_draw[kDrawModeCount];
    Pipeline m_draw_probes[kDrawProbeCount];
    RadixSort m_sort;

    // DrawProbe::kSortedCopy (allocated lazily).
    void record_sorted_copy(VkCommandBuffer cmd, std::uint32_t buf);
    Buffer m_sorted_records;
    DescriptorSetLayout m_copy_layout;
    VkDescriptorSet m_copy_sets[kNumRecBufs] = {};
    VkDescriptorSet m_draw_copy_sets[kNumRecBufs] = {};
    Pipeline m_copy_pipe;

    // Depth pick (shared by 3DGS and Track A point clouds).
    void record_pick(VkCommandBuffer cmd, std::uint32_t slot, std::uint32_t buf, bool keys_are_16bit);
    void resolve_pick(std::uint32_t slot);
    Buffer m_pick;
    Buffer m_pick_readback[kFramesInFlight];
    DescriptorSetLayout m_pick_layout;
    VkDescriptorSet m_pick_sets[kNumRecBufs] = {};
    Pipeline m_pick_pipe;
    bool m_pick_requested = false;
    float m_pick_px[2] = {};
    int m_pick_slot = -1;
    unsigned char m_pick_camera[160] = {};
    PickResult m_pick_result = PickResult::kNone;
    float m_pick_world[3] = {};

    // Track A: opaque hardware-depth point-cloud state.
    struct PcChunkBounds {
        float cx, cy, cz;
        float rx, ry, rz;
    };
    struct PcSegment {
        std::uint32_t first_chunk = 0, chunk_count = 0;
        std::uint32_t first_point = 0, point_count = 0;
        Buffer points;
        VkDescriptorSet draw_sets[kFramesInFlight] = {};
        VkDescriptorSet pick_sets[kFramesInFlight] = {};
        std::uint32_t visible_chunks[kFramesInFlight] = {};
        std::uint32_t list_offset[kFramesInFlight] = {};
    };
    std::vector<PcChunkBounds> m_pc_chunks;
    std::vector<PcSegment> m_pc_segments;
    std::vector<std::uint32_t> m_pc_draw_order[kFramesInFlight];
    std::vector<std::pair<std::uint32_t, float>> m_pc_vis_tmp;
    Buffer m_pc_chunk_list[kFramesInFlight];
    DescriptorSetLayout m_pc_draw_layout, m_pc_pick_layout;
    Pipeline m_pc_draw_pipe, m_pc_pick_pipe;
    float m_pc_point_radius_m = 0.0005f;
    float m_pc_point_size_scale = 1.0f;

    float m_last_viewport[2] = {1.0f, 1.0f};
    unsigned char m_last_camera[160] = {};
    bool m_has_last_camera = false;
};

}  // namespace splatrender
