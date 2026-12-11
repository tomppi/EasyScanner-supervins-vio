#pragma once

#include <volk.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "splatcore/palette.h"
#include "splatcore/result.h"
#include "splatrender/vk_buffer.h"
#include "splatrender/vk_context.h"
#include "splatrender/vk_descriptors.h"
#include "splatrender/vk_pipeline.h"

namespace splatrender {

// direct: centroids read from the storage buffer by every invocation (palette_assign.comp);
// tiled: the workgroup stages `tile` centroids in shared memory per step (palette_assign_tiled.comp;
// slower on the Adreno 750, docs/benchmarks); vec4: four centroids per load (palette_assign_vec4.comp;
// neutral on the 750); lanes: vec4 with four independent best-trackers (palette_assign_lanes.comp).
// fast: direct without `precise` (measurement only: not bit-identical to the CPU, palettegpu only).
enum class PaletteKernel { direct, tiled, vec4, lanes, fast };

// SH1 palette assignment on the GPU (Phase 10; shaders/palette_assign.comp): the nearest palette
// entry of each point, scored exactly as splatcore's CPU kernel scores it, so the labels - and a
// palette trained with them - can equal the CPU's bit for bit (checked by tools, not assumed).
// One blocking call per batch: upload points and centroids, dispatch, read the labels back. Calls
// above the per-call capacity (bounded by maxStorageBufferRange: 36 B per point) run in slices.
// Use as splatcore::PaletteParams::assigner through as_assigner(). Not thread-safe.
class PaletteAssigner {
public:
    PaletteAssigner() = default;
    ~PaletteAssigner() { destroy(); }
    PaletteAssigner(const PaletteAssigner&) = delete;
    PaletteAssigner& operator=(const PaletteAssigner&) = delete;

    // max_points: points per slice (clamped to the storage-buffer range); max_k: palette entries.
    splatcore::Status init(Context& context, std::size_t max_points, std::uint32_t max_k,
                           std::uint32_t workgroup_size = 64, PaletteKernel kernel = PaletteKernel::direct,
                           std::uint32_t tile = 256);
    void destroy();

    // Labels n points (kSh1Dims floats each) against soa (soa.k <= max_k). Blocks until done.
    splatcore::Status assign(const float* points, std::size_t n, const splatcore::CentroidSoa& soa,
                             std::uint16_t* labels);

    // The hook for splatcore::PaletteParams::assigner; a failed call falls back to the CPU kernel.
    splatcore::PaletteAssigner as_assigner();

    // Labels a small synthetic set built to expose a near-miss kernel (duplicate entries, zeros,
    // snorm8-quantized values, k not a multiple of 8) and compares with splatcore's CPU kernel.
    // Success = every label equal; hosts use the GPU only after it passes on their device.
    splatcore::Status verify();

    // Most point-centroid pairs one submit may carry (default 5e8, ~50 ms on an Adreno 750): bounds
    // how long the GPU work of one call sits ahead of a frame on a shared queue.
    void set_pairs_per_submit(std::uint64_t pairs) { m_pairs_per_submit = pairs; }

    std::size_t slice_points() const { return m_slice_points; }
    std::uint32_t max_k() const { return m_max_k; }
    // Totals since init: GPU time inside the dispatches' command buffers (upload copies, dispatches,
    // label copy) and host wall time of assign() calls, both in ms; calls and slices submitted.
    double gpu_ms() const { return m_gpu_ms; }
    double wall_ms() const { return m_wall_ms; }
    std::uint64_t calls() const { return m_calls; }
    std::uint64_t submits() const { return m_submits; }

private:
    splatcore::Status run_slice(const float* points, std::size_t n, std::uint32_t k, std::uint32_t stride);

    Context* m_context = nullptr;
    std::size_t m_slice_points = 0;
    std::uint32_t m_max_k = 0;
    std::uint32_t m_workgroup = 64;
    Buffer m_points, m_points_staging;
    Buffer m_centroids, m_centroids_staging;
    Buffer m_labels, m_labels_readback;
    DescriptorSetLayout m_layout;
    DescriptorPool m_pool;
    VkDescriptorSet m_set = VK_NULL_HANDLE;
    Pipeline m_pipeline;
    VkCommandPool m_cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer m_cmd = VK_NULL_HANDLE;
    VkFence m_fence = VK_NULL_HANDLE;
    VkQueryPool m_queries = VK_NULL_HANDLE;
    double m_gpu_ms = 0.0;
    double m_wall_ms = 0.0;
    std::uint64_t m_calls = 0;
    std::uint64_t m_submits = 0;
    std::uint64_t m_pairs_per_submit = 500'000'000;
    bool m_centroids_dirty = true;  // upload the centroids with the next slice
    std::size_t m_centroid_bytes = 0;
};

// The GPU assigner as a process-wide service for imports that run beside a live renderer (Phase 10):
// the host attaches its Context after init and detaches it before tearing the Context down; the
// import gets hook() and may outlive either. The assigner is created on first use (sized for
// short submits, a few MB) and checked once with verify(); if that check or any later call fails,
// the service disables itself for the Context and every call returns false (the CPU kernel then
// labels; the labels are identical either way, so a palette half-trained on the GPU stays the
// CPU's). Thread-safe: one mutex around attach, detach and every call.
class PaletteAssignService {
public:
    void attach(Context* context);
    void detach(const Context* context);  // that context only; waits for a call in progress
    splatcore::PaletteAssigner hook();
    void reset_counters();
    // Calls with fewer than this many point-centroid pairs stay on the CPU (0 = none): small e-means
    // batches cost more in submit and queue overhead than they save.
    void set_min_pairs_per_call(std::uint64_t pairs);
    std::uint64_t gpu_calls() const;
    std::uint64_t declined_calls() const;  // every call the CPU kernel labelled
    std::uint64_t small_calls() const;     // of those, declined for min_pairs_per_call
    double gpu_ms() const;                 // GPU time of the GPU calls (timestamps)
    double wall_ms() const;                // host wall time of the GPU calls
    std::string note() const;              // why the GPU is not used ("" while it may be)

private:
    bool assign(const float* points, std::size_t n, const splatcore::CentroidSoa& soa, std::uint16_t* labels);

    mutable std::mutex m_mutex;
    Context* m_context = nullptr;
    std::unique_ptr<PaletteAssigner> m_assigner;
    bool m_disabled = false;
    std::string m_note = "no GPU context";
    std::uint64_t m_gpu_calls = 0;
    std::uint64_t m_declined = 0;
    std::uint64_t m_small = 0;
    std::uint64_t m_min_pairs = 0;
    double m_gpu_ms = 0.0;
    double m_wall_ms = 0.0;
};

}  // namespace splatrender
