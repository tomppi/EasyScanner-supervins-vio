#pragma once

// Cross-vendor conformance checks (Phase 12): what a GPU reports about itself, whether its
// subgroups map the way the ballot-ranked sort assumes, and whether the radix sort orders random
// keys exactly and stably. Shared by sortbench, the headless probe tool and the Android app's
// probe, so every device - including cloud-lab phones without a shell - runs the same checks.
// Blocking, one submission at a time: test and measurement code, never on the frame path.

#include <volk.h>

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "splatcore/pack.h"
#include "splatrender/radix_sort.h"
#include "splatrender/vk_buffer.h"
#include "splatrender/vk_context.h"

namespace splatrender {

// One-shot command submission with a timestamp at the start, optional intermediate stamps and one
// at the end. finish() submits, waits for the queue and returns the GPU milliseconds in between.
class OneShot {
public:
    static constexpr std::uint32_t kMaxStamps = 16;

    explicit OneShot(Context& context);
    ~OneShot();
    OneShot(const OneShot&) = delete;
    OneShot& operator=(const OneShot&) = delete;

    bool valid() const { return m_cmd != VK_NULL_HANDLE && m_queries != VK_NULL_HANDLE; }
    VkCommandBuffer begin();
    void stamp(VkPipelineStageFlags2 stage);  // a segment boundary for segments()
    double finish();
    const std::vector<double>& segments() const { return m_segments; }

private:
    Context& m_context;
    VkCommandPool m_pool = VK_NULL_HANDLE;
    VkCommandBuffer m_cmd = VK_NULL_HANDLE;
    VkQueryPool m_queries = VK_NULL_HANDLE;
    std::uint32_t m_stamps = 0;
    std::vector<double> m_segments;
};

// Copies `bytes` of a device buffer into host memory through a staging buffer (one submission).
bool download_buffer(Context& context, OneShot& shot, const Buffer& src, void* dst, VkDeviceSize bytes);

// What the selected GPU and its driver report (Vulkan 1.1-1.3 core properties).
struct DeviceReport {
    std::string name;
    std::uint32_t vendor_id = 0, device_id = 0;
    std::string api_version;      // "1.3.x"
    std::uint32_t driver_id = 0;  // VkDriverId
    std::string driver_name, driver_info;
    std::uint32_t driver_version = 0;  // vendor-encoded, raw
    std::uint32_t subgroup_size = 0;   // default (1.1 subgroupSize)
    std::uint32_t min_subgroup_size = 0, max_subgroup_size = 0;
    bool compute_subgroup_size_control = false;
    std::uint32_t subgroup_operations = 0;  // VkSubgroupFeatureFlags
    std::uint32_t max_compute_shared_memory = 0;
    std::uint32_t max_storage_buffer_range = 0;
    std::uint32_t max_workgroup_count_x = 0;
    float timestamp_period_ns = 0.0f;
};
DeviceReport describe_device(const Context& context);

// The ballot-ranked downsweeps are stable only if local invocation index == SubgroupID *
// SubgroupSize + SubgroupInvocationID; nothing in Vulkan guarantees it (docs/sorting.md section 8).
// One 256-wide dispatch of 64 workgroups records what every invocation sees.
struct SubgroupProbeReport {
    std::string error;                // set when the probe could not run (pipeline, memory)
    std::vector<std::string> shapes;  // distinct "size S x N subgroups, A active" layouts seen
    std::uint32_t total = 0, linear_ok = 0, rank_ok = 0, full_ok = 0;
    // Rows of selected invocations when the mapping is not linear: {local index, SubgroupID,
    // SubgroupInvocationID, SubgroupSize, NumSubgroups, active lanes, ballot rank, lowest index}.
    std::vector<std::array<std::uint32_t, 8>> sample_rows;
    bool ok() const { return error.empty() && total > 0 && linear_ok == total && rank_ok == total; }
};
SubgroupProbeReport run_subgroup_probe(Context& context, OneShot& shot);

// Device copies of one random input: pristine originals plus the working pair the sort permutes.
// Half the keys are full-range, half low-range (duplicates, so stability is exercised).
struct SortInput {
    std::uint32_t n = 0;
    int key_bits = 32;
    VkDeviceSize bytes = 0;
    std::vector<std::uint32_t> keys;
    Buffer pristine_keys, pristine_values, keys_buffer, values_buffer;

    // Untimed submission that puts the original (unsorted) order back into the working pair.
    void restore(OneShot& shot) const;
};
bool make_sort_input(Context& context, std::uint32_t n, int key_bits, SortInput& input);

// Exact order and stability against std::stable_sort of (key, original index), in the renderer's
// values-only mode and with the sorted keys kept. Leaves the working pair sorted (keys kept).
struct SortCheck {
    std::uint32_t n = 0;
    int key_bits = 32;
    bool passed = false;
    std::string failure;  // first mismatch or setup failure
    // Shape of a mismatch: how much is wrong, and whether the values are still a permutation
    // (misplaced) or not (lost / overwritten).
    std::uint32_t wrong = 0, zeros = 0, missing = 0;
};
SortCheck check_sort(Context& context, RadixSort& sort, OneShot& shot, SortInput& input);

const char* ranking_name(RadixRanking ranking);
const char* scatter_name(RadixScatter scatter);

// One offscreen frame of a pack: a look-at camera (RUB), drawn into an R8G8B8A8_UNORM image with
// the desktop host's projection (vertical FOV, near 0.05, far 1000) and read back.
struct RenderSpec {
    std::uint32_t width = 400, height = 400;
    float eye[3] = {0.0f, 0.0f, 5.0f};
    float target[3] = {0.0f, 0.0f, 0.0f};
    float up[3] = {0.0f, 1.0f, 0.0f};
    float fov_y = 1.0471976f;  // 60 deg
    int key_bits = 32;
    float min_contribution = 0.0f;
    bool chunk_cull = true;
    float background[3] = {0.05f, 0.06f, 0.08f};  // the desktop host's default clear colour
};
// The desktop host's orbit camera: `distance` from `target` at `yaw` about +y and `pitch` above
// the horizon (radians), up +y.
void set_orbit(RenderSpec& spec, const float target[3], float distance, float yaw, float pitch);
struct RenderResult {
    std::string error;
    std::vector<std::uint8_t> rgba;  // width * height * 4, top row first
    std::uint32_t visible = 0;       // splats that passed the culls
    double gpu_ms = 0.0;             // indicative: one cold frame
};
RenderResult render_offscreen(Context& context, const splatcore::GpuPack& pack, const RenderSpec& spec);

// PSNR over the RGB channels of two equally sized RGBA8 images (99 dB when identical).
double psnr_rgb(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b);

// Chiral gate (scripts/chiral_check.py): luma-weighted pixel correlation of x and y over the
// central crop's bright pixels. The make_chiral_scene streak must give a strongly negative value.
struct ChiralMeasure {
    std::uint32_t bright_pixels = 0;
    double correlation = 0.0;
    bool passed() const { return bright_pixels >= 500 && correlation <= -0.5; }
};
ChiralMeasure measure_chiral(const std::vector<std::uint8_t>& rgba, std::uint32_t width,
                             std::uint32_t height);

// Uncompressed (stored-deflate) RGB PNG of an RGBA8 image; no dependency.
std::vector<std::uint8_t> encode_png_rgb(const std::vector<std::uint8_t>& rgba, std::uint32_t width,
                                         std::uint32_t height);

// The whole probe on one device: context (its failure is a result, with the GPUs found), device
// report, subgroup probe, sort checks per variant (ballot/direct = the renderer's, mask/direct,
// ballot/staged; an init refusal such as "subgroup < 16" is a result), and renders of the
// synthetic scenes (chiral gate measured on the device) and of an optional real scene at its home
// view, with 32- and 16-bit keys. Images go to `image` as PNGs; the poses are in the report, so a
// reference can be rendered elsewhere at exactly the same pose (pocketsplat-probe --pose).
struct ProbeOptions {
    std::string host;  // free text for the report, e.g. "desktop" or "android 15 / SM-S928B"; no serials
    bool validation = false;
    std::string preferred_device;
    std::vector<std::uint32_t> sizes32 = {100'000u, 262'144u, 1'000'000u, 2'000'000u, 4'000'000u};
    std::vector<std::uint32_t> sizes16 = {100'000u, 1'000'000u};
    std::string scene_path;  // .spz/.ply/.pspk loaded at SH 1; empty = synthetic scenes only
    // Pose for the real scene instead of its home view (reference renders of a device's pose).
    bool scene_pose_given = false;
    float scene_eye[3] = {}, scene_target[3] = {}, scene_up[3] = {0.0f, 1.0f, 0.0f};
    std::uint32_t scene_width = 540, scene_height = 975;  // the phone bench canvas
    std::function<void(const std::string& line)> log;     // progress, one line each; may be empty
    std::function<void(const std::string& name, const std::vector<std::uint8_t>& png)> image;  // may be empty
};
struct ProbeResult {
    std::string json;
    bool all_passed = false;
};
ProbeResult run_probe(const ProbeOptions& options);

}  // namespace splatrender
