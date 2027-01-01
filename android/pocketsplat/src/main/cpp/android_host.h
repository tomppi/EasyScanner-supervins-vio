#pragma once

#include <android/native_window.h>
#include <android/thermal.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "splatcore/home_view.h"
#include "splatcore/quality_controller.h"
#include "splatcore/result.h"
#include "splatcore/scene_load.h"
#include "splatrender/palette_assigner.h"
#include "splatrender/splat_renderer.h"
#include "splatrender/vk_context.h"
#include "splatrender/vk_frame.h"
#include "splatrender/vk_swapchain.h"
#include "splatrender/vk_timer.h"

namespace pocketsplat {

// The process-wide GPU palette assigner (Phase 10): the host attaches its Context while it lives,
// the handle-free import (jni_bridge.cpp) uses it when a host is up and the CPU kernel otherwise.
splatrender::PaletteAssignService& palette_assign_service();
// Import state the renderer consults (jni_bridge.cpp): whether an import runs, whether frames may be
// drawn meanwhile (debug.pocketsplat.import_draw, read when the import starts), and a count of
// frames drawn during the current import.
bool import_blocks_drawing();
void count_frame_during_import();

// Interactive renderer settings on the phone: 16-bit log-depth sort keys and 0.0 px contribution
// threshold (100%-visibility mode — zero visible points/splats dropped). Lossless thermal/frame
// adaptation steps the render resolution scale along kDefaultInteractiveScaleLadder instead of
// culling geometry. The bench sets its own values per run.
inline constexpr int kDefaultKeyBits = 16;
inline constexpr float kDefaultMinContribution = 0.0f;
inline constexpr float kDefaultInteractiveRenderScale = 0.85f;

// Thermal-adaptive quality in interactive use (ADR-0009): the controller moves the threshold
// along its ladder (kDefaultMinContribution is its best rung) to hold kInteractiveTargetFps
// without reaching thermal throttling. Frames are drawn on demand, so the first frame after more
// than kIdleGapS without one starts a new interaction and its interval is not counted.
// Interactive frames are paced at kInteractiveTargetFps, not the display's rate: the ladder saves
// work per frame only at a fixed frame rate, and a drag on the S24U's 120 Hz panel rendered at
// 104 fps (S21). The surface asks the compositor for that rate too, and the render thread skips
// the vsyncs in between when the panel stays faster (interactive_target_fps()).
inline constexpr bool kDefaultAdaptiveQuality = true;
inline constexpr float kInteractiveTargetFps = 60.0f;
inline constexpr double kIdleGapS = 0.25;

// Pure-CPU scene bundle produced off the render thread by AndroidHost::prepare_scene_cpu() and
// handed to AndroidHost::commit_prepared_scene() on the render thread.
struct PreparedScene {
    splatcore::LoadedScene scene;
    std::optional<std::vector<std::uint32_t>> coverage;
    int coverage_source = -1;
    std::string scene_name;
    std::uint32_t file_splat_count = 0;
};

// The Android render host: one Vulkan context for the process lifetime of the engine object, a
// swapchain bound to whatever ANativeWindow the SurfaceView currently provides, and the shared
// splat pipeline. Every method except the stats getters and prepare_scene_cpu must be called on
// the app's single render thread (the Kotlin side owns that contract); stats are atomics readable
// from any thread. Scene and surface may arrive in either order - the renderer is created when
// both are present.
class AndroidHost {
public:
    AndroidHost() = default;
    ~AndroidHost() { destroy(); }
    AndroidHost(const AndroidHost&) = delete;
    AndroidHost& operator=(const AndroidHost&) = delete;

    // Initializes the Vulkan context (no validation layers on device). When `cache_dir` is
    // non-empty, loads/saves a persistent VkPipelineCache at `<cache_dir>/vk_pipeline_cache.bin`.
    splatcore::Status init(const std::string& cache_dir = "");
    void destroy();

    // Pure CPU, cancellable scene preparation safe from any background thread (ZERO Vulkan calls).
    static splatcore::Result<std::unique_ptr<PreparedScene>> prepare_scene_cpu(
        const std::string& path, const std::atomic<bool>* cancel = nullptr);
    // Commits a CPU-prepared scene on the render thread (budget check, GPU upload, pipeline cache save).
    splatcore::Status commit_prepared_scene(std::unique_ptr<PreparedScene> prepared);
    // Convenience synchronous wrapper (prepare_scene_cpu + commit_prepared_scene).
    splatcore::Status open_scene(const std::string& path);
    // Takes ownership of `window` (released on the next set_surface/destroy); null releases the
    // swapchain and surface (the Kotlin side blocks surfaceDestroyed on this call).
    splatcore::Status set_surface(ANativeWindow* window);

    // Interactive camera: eye position and camera-to-world orientation (unit quaternion w, x, y,
    // z; the camera looks down its -z), RUB world. The Kotlin trackball owns the pose; the bench
    // ignores it and runs its own orbit.
    // fov_rad spans the view's long side, so turning the phone keeps the scale and shows more
    // across (in portrait, the vertical FOV as before).
    void set_camera_pose(const float eye[3], const float orientation[4], float fov_rad);
    // Start view of the open scene (splatcore::estimate_home_view), computed at open_scene.
    const splatcore::HomeView& home_view() const { return m_home; }
    // Its camera-to-world orientation (w, x, y, z): looking at the focus, level with home.up.
    void home_orientation(float out[4]) const {
        for (int i = 0; i < 4; ++i) out[i] = m_home_orientation[i];
    }
    // Depth pick for the double-tap pivot: request_pick at a point of the view (0..1, y down);
    // take_pick reports kPending until the result is back (a few frames; frames must keep
    // being drawn), then kHit with the world point or kMiss once.
    void request_pick(float u, float v);
    splatrender::SplatRenderer::PickResult take_pick(float world[3]);
    // One frame; no-op without a surface (clears without a scene). True when the renderer wants
    // another frame on its own (the clip guard settling), so an idle on-demand loop keeps going.
    bool render();

    // Interactive quality controller (ADR-0009), fed after every rendered frame and by
    // thermal_tick(), which the render thread calls about once a second whether or not it draws:
    // Android drops its headroom forecast history after 10 s without a call, and an idle phone
    // that cooled down should be back on a better rung before the next drag. thermal_tick()
    // returns true when the rung changed (the caller redraws). The bench pauses the interactive
    // controller and runs its own.
    void set_adaptive_quality(bool on);
    // Coverage fade (ADR-0013) strength, 0..1; kept across scenes, effective for scenes with a
    // <stem>.pscov sidecar next to the pack (has_coverage), bench runs included.
    void set_coverage_strength(float strength);
    // Background clear color (linear RGB in [0,1]).
    void set_background_color(float r, float g, float b);
    // Gates GPU timestamp queries (BOTTOM_OF_PIPE drains) when stats HUD, bench, trace, and
    // adaptive quality are all off.
    void set_stats_enabled(bool enabled);
    // Point-cloud screen-space point size multiplier (Track A opaque point-cloud fast path).
    void set_point_size_scale(float scale);
    float point_size_scale() const { return m_pc_point_size_scale; }
    // Manual interactive quality settings (used when adaptive quality is OFF): key_bits (16 or 32)
    // and min_contribution (0.0 = draw every splat, 0.1 = legacy mobile cull).
    void set_quality_params(int key_bits, float min_contribution);
    // Testing only (ADR-0018): segment size for scenes opened from now on (a multiple of
    // splatcore::kSegmentGranule); 0 = the device's own.
    void set_segment_splats(std::uint32_t splats) { m_segment_splats = splats; }
    bool has_coverage() const { return m_renderer_ready ? m_splats.has_coverage() : m_coverage.has_value(); }
    // Where the open scene's sidecar came from (splatcore::CaptureSource: 0 capture cameras,
    // 1 inferred room, 2 inferred object), -1 without one.
    int coverage_source() const { return has_coverage() ? m_coverage_source : -1; }
    bool adaptive_quality() const { return m_adaptive.has_value(); }
    bool thermal_tick();
    // Rate the render thread paces interactive frames at; 0 = free-running (bench).
    float interactive_target_fps() const { return m_bench_active ? 0.0f : kInteractiveTargetFps; }

    // Interactive trace: every sample of interactive use - rendered frames and thermal ticks - as
    // rows of the bench CSV (column `drawn` tells them apart), so `splatconv replay` reproduces
    // the controller's decisions over a hand-held session. Starting a trace restarts the
    // interactive controller, so the file holds its whole history. Rows are appended to the file
    // by flush_trace(), which thermal_tick() calls every few seconds and the host calls on pause.
    splatcore::Status start_trace(const std::string& path);
    void flush_trace();
    void stop_trace();

    // Benchmark mode: deterministic auto-orbit (2*pi/600 per frame, the desktop --bench rate),
    // vsync off (MAILBOX on Android), per-frame rows recorded in memory and written as a CSV on
    // stop. Touch camera input is ignored while active. Requires an open scene and a surface.
    // With a frame cap the render thread sleeps to a fixed schedule, so an equal-work run against
    // a paced viewer renders the same frames per second instead of as many as the GPU allows.
    struct BenchConfig {
        std::string csv_path;    // final CSV path (written atomically via .tmp + rename)
        std::string meta;        // host-side metadata appended to the CSV header (model, soc, ...)
        std::string scene_name;  // scene basename recorded in the header
        int key_bits = 32;
        float min_contribution = 0.0f;  // contribution cull threshold, pixels (0 = off)
        float target_fps = 0.0f;        // frame cap (0 = uncapped)
        // splatrender::SplatRenderer::DrawMode (0..3) + 4 x DrawProbe (timing-only variants of the
        // triangle draw; bench_android.py --draw-probe). Carried in one value so the intent extra
        // and the JNI call stay as they were.
        int draw_mode = 0;
        // Thermal-adaptive quality controller (ADR-0009): starts on the ladder's best rung and
        // moves the contribution threshold; min_contribution is ignored while it runs.
        bool controller = false;
        // Ask the compositor for target_fps, as interactive frames do (the panel then runs at
        // that rate). Off, the panel stays at the compositor's choice: 120 Hz at every cap on
        // both phones, as in every run before S21.
        bool vote_fps = false;
        // Camera path. false: the framing orbit (full turn about +y every 600 frames, every run
        // before S26). true: a swing about the open scene's start view (splatcore::HomeView), the
        // eye turned about home.up through home.focus by kHomeSwingDeg * tri(k / 600) at rendered
        // frame k (triangle wave 0 -> 1 -> 0 -> -1 -> 0: a constant 0.2 deg per frame, so every frame
        // moves the camera - SuperSplat's on-demand renderer skips frames whose pose barely changes,
        // which stalled a sine swing at its turning points) - near the capture trajectory for scenes whose up
        // is not +y, the pose bench_web.py --pose home gives the SuperSplat viewer.
        bool home_swing = false;
    };
    static constexpr float kHomeSwingDeg = 30.0f;
    splatcore::Status start_bench(const BenchConfig& config);
    std::string stop_bench();  // writes the CSV; returns a one-line summary ("" = nothing ran)
    bool bench_active() const { return m_bench_active; }

    bool has_scene() const { return m_pack.has_value() || m_point_cloud.has_value() || m_renderer_ready; }
    const splatcore::SceneFraming& framing() const { return m_framing; }
    std::uint32_t splat_count() const { return m_splat_count; }
    // Splats in the scene file; above splat_count() when the GPU limit cut the scene at open.
    std::uint32_t file_splat_count() const { return m_file_splat_count; }
    std::uint32_t sh_degree() const { return m_sh_degree; }
    // Point-cloud metadata (Track A plain PLY fast path) for SplatPlyCropper transform reconstruction.
    bool is_point_cloud() const { return m_is_point_cloud; }
    void point_cloud_src_center(float out[3]) const {
        out[0] = m_pc_src_center[0];
        out[1] = m_pc_src_center[1];
        out[2] = m_pc_src_center[2];
    }
    bool point_cloud_swap_flip_yz() const { return m_pc_swap_flip_yz; }
    float point_cloud_point_radius_m() const { return m_pc_point_radius_m; }
    float render_scale() const { return m_stats.render_scale.load(std::memory_order_relaxed); }

    // Readable from any thread (HUD polling).
    struct Stats {
        std::atomic<float> gpu_ms{0.0f};
        std::atomic<float> cull_ms{0.0f};
        std::atomic<float> preprocess_ms{0.0f};
        std::atomic<float> sort_ms{0.0f};
        std::atomic<float> draw_ms{0.0f};
        std::atomic<std::uint32_t> visible{0};
        std::atomic<std::uint32_t> visible_chunks{0};
        std::atomic<std::uint32_t> clipped{0};  // visible splats not drawn (visible capacity)
        std::atomic<float> clip_floor{0.0f};    // clip guard floor in reference pixels, 0 = off
        std::atomic<std::uint64_t> frames{0};
        std::atomic<float> min_contribution{0.0f};  // threshold the last frame rendered with
        std::atomic<std::int32_t> rung{-1};         // interactive controller rung, -1 = off
        std::atomic<float> render_scale{kDefaultInteractiveRenderScale};  // lossless resolution scale
    };
    const Stats& stats() const { return m_stats; }

private:
    splatcore::Status ensure_renderer();  // creates the splat renderer once scene + swapchain exist
    splatcore::Status ensure_depth_attachment();
    void destroy_depth_attachment();
    void release_surface();
    void update_timer_enabled();
    splatcore::QualityControllerConfig controller_config(float target_fps, bool lossless_interactive = false) const;
    // Reads thermal status, headroom and the kgsl clock at most once per second (AThermal returns
    // NaN when polled faster): even readings take the controller's 30 s forecast, odd ones the
    // current headroom that every earlier bench CSV logged. Returns the bench CSV's
    // thermal_sample code: 0 no reading, 1 forecast, 2 current, 3 NaN.
    std::uint8_t sample_platform(std::chrono::steady_clock::time_point now);
    // One interactive sample (a rendered frame, or a thermal tick with frame = false): feeds the
    // interactive controller and the trace. Returns true when the rung changed.
    bool interactive_update(std::chrono::steady_clock::time_point now, bool frame);
    void vote_frame_rate();  // asks the compositor for the interactive or the bench rate

    splatrender::Context m_context;
    bool m_context_ready = false;
    splatrender::Swapchain m_swapchain;
    splatrender::FrameRing m_ring;
    splatrender::GpuTimer m_timer;
    splatrender::SplatRenderer m_splats;
    bool m_ring_ready = false;
    bool m_swapchain_ready = false;
    bool m_renderer_ready = false;
    bool m_needs_recreate = false;

    ANativeWindow* m_window = nullptr;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;

    // Transient GMEM-only hardware depth attachment used by Track A point clouds.
    VkImage m_depth_image = VK_NULL_HANDLE;
    VmaAllocation m_depth_alloc = VK_NULL_HANDLE;
    VkImageView m_depth_view = VK_NULL_HANDLE;
    VkExtent2D m_depth_extent{0, 0};
    VkFormat m_depth_format = VK_FORMAT_UNDEFINED;

    std::optional<splatcore::GpuPack> m_pack;              // held until the renderer can be created
    std::optional<splatcore::PointCloudPack> m_point_cloud;  // held until point-cloud renderer is created
    std::optional<std::vector<std::uint32_t>> m_coverage;  // the pack's sidecar masks, likewise
    float m_coverage_strength = 0.0f;
    std::uint32_t m_segment_splats = 0;  // set_segment_splats (testing)
    int m_coverage_source = -1;
    bool m_is_point_cloud = false;
    float m_pc_src_center[3] = {0.0f, 0.0f, 0.0f};
    bool m_pc_swap_flip_yz = false;
    float m_pc_point_radius_m = 0.0005f;
    float m_pc_point_size_scale = 1.0f;
    bool m_stats_enabled = false;
    std::string m_scene_name;  // file name of the open scene (trace header)
    splatcore::SceneFraming m_framing{{0.0f, 0.0f, 0.0f}, 1.0f, {-0.5f, -0.5f, -0.5f}, {0.5f, 0.5f, 0.5f}};
    std::uint32_t m_splat_count = 0;
    std::uint32_t m_file_splat_count = 0;
    std::uint32_t m_sh_degree = 0;

    // Orbit camera state (RUB world, matching the desktop host).
    // Bench orbit (deterministic, the desktop --bench path).
    float m_yaw = 0.6f, m_pitch = 0.3f, m_distance = 5.0f;
    std::uint64_t m_bench_frame = 0;  // rendered bench frames (the home swing's phase)
    float m_target[3] = {0.0f, 0.0f, 0.0f};
    float m_fov = 1.0471976f;  // 60 deg across the long side (= vertical in portrait)
    // Interactive pose (set_camera_pose), the home view until the Kotlin side sends one.
    float m_eye[3] = {0.0f, 0.0f, 5.0f};
    float m_orientation[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    splatcore::HomeView m_home{};
    float m_home_orientation[4] = {1.0f, 0.0f, 0.0f, 0.0f};

    // Benchmark recording (render-thread state; GPU columns trail by the frames in flight).
    struct BenchRow {
        float t_s, cpu_ms, gpu_ms, cull_ms, preprocess_ms, sort_ms, draw_ms;
        std::uint32_t visible, visible_chunks;
        std::uint32_t clipped;  // visible splats past the renderer's visible capacity (not drawn)
        float clip_floor;       // the clip guard's contribution floor this frame (0 = inactive)
        std::uint8_t compute_ran, thermal_status;
        float headroom;               // current headroom at the last reading
        std::int32_t gpu_mhz;         // kgsl clock at the last 1 Hz sample, -1 when unreadable
        float min_contribution;       // the threshold this frame rendered with
        std::int8_t rung;             // controller rung this frame rendered with, -1 = no controller
        std::uint8_t reason;          // splatcore::QualityReason decided after this frame
        float forecast;               // 30 s headroom forecast at the last reading
        std::uint8_t thermal_sample;  // reading taken with this frame: 0 none, 1 forecast, 2 current, 3 NaN
        std::uint8_t drawn;           // 1 = a rendered frame, 0 = a thermal tick (interactive trace)
    };
    // Bench and trace CSVs share the controller header line, the notes, the columns and the row
    // format.
    void write_csv_controller_header(std::ostream& csv, const splatcore::QualityControllerConfig& config,
                                     bool on) const;
    static void write_csv_columns(std::ostream& csv);
    static void write_csv_rows(std::ostream& csv, const std::vector<BenchRow>& rows, std::size_t first_index);
    void write_trace_scene();  // '# scene=...' line whenever a renderer is created while tracing
    void bench_pace();         // frame cap: sleeps to the next deadline
    void bench_record_frame();
    bool m_bench_active = false;
    BenchConfig m_bench_config;
    int m_interactive_key_bits = kDefaultKeyBits;  // renderer settings restored when the bench stops
    splatrender::SplatRenderer::DrawMode m_interactive_draw_mode =
        splatrender::SplatRenderer::kDefaultDrawMode;
    // What the bench ran with, for the CSV header (written after the interactive mode is back).
    splatrender::SplatRenderer::DrawMode m_bench_draw_mode = splatrender::SplatRenderer::kDefaultDrawMode;
    splatrender::SplatRenderer::DrawProbe m_bench_draw_probe = splatrender::SplatRenderer::DrawProbe::kNone;
    float m_interactive_min_contribution = kDefaultMinContribution;
    float m_bg_color[3] = {0.06f, 0.07f, 0.09f};
    std::vector<BenchRow> m_bench_rows;
    std::chrono::steady_clock::time_point m_bench_start, m_bench_last_frame, m_bench_next_frame;
    AThermalManager* m_thermal = nullptr;  // acquired for the host's lifetime
    std::chrono::steady_clock::time_point m_thermal_sampled_at;
    bool m_thermal_sampled = false;    // no reading yet (since init or the bench start)
    std::uint32_t m_thermal_tick = 0;  // even ticks read the forecast, odd ones the current value
    std::uint8_t m_thermal_status = 0;
    float m_thermal_headroom = 0.0f;
    float m_thermal_forecast = 0.0f;
    std::int32_t m_gpu_mhz = -1;  // sampled with the thermal state (Phase 4 controller input)
    std::optional<splatcore::QualityController> m_controller;  // bench runs with config.controller
    float m_light_headroom = 0.0f;  // controller LIGHT threshold and where it came from
    const char* m_light_source = "";
    std::int32_t m_max_gpu_mhz = 0;  // 0 = unreadable

    std::optional<splatcore::QualityController> m_adaptive;  // interactive controller, empty = off
    std::chrono::steady_clock::time_point m_epoch;           // its time base (init or trace start)
    std::chrono::steady_clock::time_point m_last_frame_at;
    bool m_has_last_frame = false;
    bool m_last_compute_ran = false;  // record_compute of the last rendered frame

    std::ofstream m_trace;               // interactive trace, open while recording
    std::vector<BenchRow> m_trace_rows;  // rows since the last flush
    std::size_t m_trace_written = 0;     // rows already in the file (the frame column continues)
    std::chrono::steady_clock::time_point m_trace_flushed_at;

    Stats m_stats;
};

}  // namespace pocketsplat
