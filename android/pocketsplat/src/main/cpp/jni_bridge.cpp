// JNI surface for com.pocketsplat.app.SplatEngine. Thin translation layer only: no exceptions
// cross this boundary (splatcore Status/Result carries errors; failures log to logcat and return
// false/0). All calls except nativeGetStats arrive on the app's render thread.
#include <android/log.h>
#include <android/native_window_jni.h>
#include <jni.h>
#include <sys/system_properties.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "android_host.h"
#include "mem_info.h"
#include "splatcore/capture.h"
#include "splatcore/scene_import.h"
#include "splatcore/scene_load.h"
#include "splatrender/conformance.h"

namespace {}  // namespace

namespace {
// Import state shared with the render thread (pocketsplat::import_blocks_drawing).
std::atomic<bool> g_import_running{false};
std::atomic<bool> g_import_draw{true};
std::atomic<unsigned long long> g_import_frames{0};

// A debug.* system property (settable with `adb shell setprop`; bench toggles, no UI).
std::string system_property(const char* name) {
    char value[PROP_VALUE_MAX] = {};
    return __system_property_get(name, value) > 0 ? std::string(value) : std::string();
}
}  // namespace

namespace pocketsplat {
bool import_blocks_drawing() {
    return g_import_running.load() && !g_import_draw.load();
}
void count_frame_during_import() {
    if (g_import_running.load()) g_import_frames.fetch_add(1);
}
splatrender::PaletteAssignService& palette_assign_service() {
    static splatrender::PaletteAssignService service;
    return service;
}
}  // namespace pocketsplat

namespace {

pocketsplat::AndroidHost* host_of(jlong handle) {
    return reinterpret_cast<pocketsplat::AndroidHost*>(handle);
}

std::string to_string(JNIEnv* env, jstring text) {
    const char* chars = env->GetStringUTFChars(text, nullptr);
    std::string out = chars != nullptr ? chars : "";
    if (chars != nullptr) env->ReleaseStringUTFChars(text, chars);
    return out;
}

void log_failure(const char* what, const splatcore::Status& status) {
    __android_log_print(ANDROID_LOG_ERROR, "PocketSplat", "%s: %s", what, status.error().c_str());
}

// Import runs synchronously on whatever background thread Kotlin calls it from (never the render
// thread); the UI polls the stage and requests cancellation through these. One import at a time.
std::atomic<int> g_import_stage{-1};       // ImportStage as int, -1 = no import running
std::atomic<float> g_import_share{-1.0f};  // share of the palette stage done, -1 = not in it
std::atomic<bool> g_import_cancel{false};
std::atomic<bool> g_import_active{false};
std::string g_open_error;  // last nativeOpenScene / nativeCommitPreparedScene failure, render thread only

// Owns either a CPU-prepared scene or its preparation error across the background -> render thread
// handoff without any shared global mutable error state.
struct PreparedHandle {
    std::unique_ptr<pocketsplat::PreparedScene> scene;
    std::string error;
};

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_com_pocketsplat_app_SplatEngine_nativeCreate(JNIEnv* env, jobject,
                                                                          jstring cache_dir) {
    auto* host = new pocketsplat::AndroidHost();
    const std::string dir = cache_dir != nullptr ? to_string(env, cache_dir) : std::string();
    const splatcore::Status status = host->init(dir);
    if (!status.ok()) {
        log_failure("engine init", status);
        delete host;
        return 0;
    }
    return reinterpret_cast<jlong>(host);
}

JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeDestroy(JNIEnv*, jobject, jlong handle) {
    delete host_of(handle);
}

JNIEXPORT jlong JNICALL Java_com_pocketsplat_app_SplatEngine_nativeCreateCancelToken(JNIEnv*, jobject) {
    return reinterpret_cast<jlong>(new std::atomic<bool>(false));
}

JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeCancel(JNIEnv*, jobject, jlong token) {
    if (token != 0) {
        reinterpret_cast<std::atomic<bool>*>(token)->store(true, std::memory_order_relaxed);
    }
}

JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeDestroyCancelToken(JNIEnv*, jobject,
                                                                                     jlong token) {
    delete reinterpret_cast<std::atomic<bool>*>(token);
}

// Pure CPU, cancellable scene preparation — safe from any background thread (ZERO Vulkan calls).
// Always returns a non-zero PreparedHandle* that must be consumed by nativeCommitPreparedScene
// or freed with nativeFreePreparedScene.
JNIEXPORT jlong JNICALL Java_com_pocketsplat_app_SplatEngine_nativePrepareScene(JNIEnv* env, jobject,
                                                                                jstring path,
                                                                                jlong cancel_token) {
    const auto* cancel =
        cancel_token != 0 ? reinterpret_cast<const std::atomic<bool>*>(cancel_token) : nullptr;
    splatcore::Result<std::unique_ptr<pocketsplat::PreparedScene>> prepared =
        pocketsplat::AndroidHost::prepare_scene_cpu(to_string(env, path), cancel);
    auto* box = new PreparedHandle();
    if (prepared) {
        box->scene = std::move(prepared.value());
    } else {
        box->error = prepared.error();
    }
    return reinterpret_cast<jlong>(box);
}

// Returns null when `prepared_ptr` holds a valid PreparedScene, or its error string otherwise.
JNIEXPORT jstring JNICALL Java_com_pocketsplat_app_SplatEngine_nativePreparedError(JNIEnv* env, jobject,
                                                                                   jlong prepared_ptr) {
    if (prepared_ptr == 0) return env->NewStringUTF("null prepared scene");
    const auto* box = reinterpret_cast<const PreparedHandle*>(prepared_ptr);
    if (box->scene) return nullptr;
    return env->NewStringUTF(box->error.c_str());
}

// Takes ownership of `prepared_ptr` (always freeing it), commits the scene on the render thread,
// and returns null on success or the error string on failure.
JNIEXPORT jstring JNICALL Java_com_pocketsplat_app_SplatEngine_nativeCommitPreparedScene(
    JNIEnv* env, jobject, jlong handle, jlong prepared_ptr) {
    std::unique_ptr<PreparedHandle> box(reinterpret_cast<PreparedHandle*>(prepared_ptr));
    if (!box) {
        g_open_error = "null prepared scene";
        return env->NewStringUTF(g_open_error.c_str());
    }
    if (!box->scene) {
        g_open_error = box->error.empty() ? "scene preparation failed" : box->error;
        if (g_open_error != "cancelled") {
            __android_log_print(ANDROID_LOG_ERROR, "PocketSplat", "prepare scene: %s", g_open_error.c_str());
        }
        return env->NewStringUTF(g_open_error.c_str());
    }
    if (handle == 0) {
        g_open_error = "engine not initialized";
        return env->NewStringUTF(g_open_error.c_str());
    }
    const splatcore::Status status = host_of(handle)->commit_prepared_scene(std::move(box->scene));
    g_open_error = status.ok() ? "" : status.error();
    if (!status.ok()) {
        log_failure("commit scene", status);
        return env->NewStringUTF(g_open_error.c_str());
    }
    return nullptr;
}

JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeFreePreparedScene(JNIEnv*, jobject,
                                                                                    jlong prepared_ptr) {
    delete reinterpret_cast<PreparedHandle*>(prepared_ptr);
}

JNIEXPORT jboolean JNICALL Java_com_pocketsplat_app_SplatEngine_nativeOpenScene(JNIEnv* env, jobject,
                                                                                jlong handle, jstring path) {
    const splatcore::Status status = host_of(handle)->open_scene(to_string(env, path));
    g_open_error = status.ok() ? "" : status.error();
    if (!status.ok()) log_failure("open scene", status);
    return status.ok() ? JNI_TRUE : JNI_FALSE;
}

// The error of the last failed nativeOpenScene, for the UI (render thread, like the open itself).
JNIEXPORT jstring JNICALL Java_com_pocketsplat_app_SplatEngine_nativeLastOpenError(JNIEnv* env, jobject) {
    return env->NewStringUTF(g_open_error.c_str());
}

// [splat count, SH degree, pivot x, y, z, framing diagonal, eye x, y, z, orientation w, x, y, z,
//  scene up x, y, z, has coverage, coverage source, file splat count,
//  aabb_min x, y, z, aabb_max x, y, z]: the home view (splatcore::estimate_home_view)
// as a trackball pose, the fitted ground normal a level orbit turns about, 1 when the scene has a
// coverage sidecar (the fade slider applies), where it came from (splatcore::CaptureSource:
// 0 capture cameras, 1 inferred room, 2 inferred object; -1 none), the scene file's splat
// count (above the first entry when the GPU limit cut the scene at open), and the 5th-95th
// percentile RUB bounding box for crop box initialization.
JNIEXPORT jfloatArray JNICALL Java_com_pocketsplat_app_SplatEngine_nativeSceneInfo(JNIEnv* env, jobject,
                                                                                   jlong handle) {
    const pocketsplat::AndroidHost* host = host_of(handle);
    const splatcore::HomeView& home = host->home_view();
    const splatcore::SceneFraming& framing = host->framing();
    float orientation[4];
    host->home_orientation(orientation);
    const float values[25] = {static_cast<float>(host->splat_count()),
                              static_cast<float>(host->sh_degree()),
                              home.focus[0],
                              home.focus[1],
                              home.focus[2],
                              framing.diagonal,
                              home.eye[0],
                              home.eye[1],
                              home.eye[2],
                              orientation[0],
                              orientation[1],
                              orientation[2],
                              orientation[3],
                              home.up[0],
                              home.up[1],
                              home.up[2],
                              host->has_coverage() ? 1.0f : 0.0f,
                              static_cast<float>(host->coverage_source()),
                              static_cast<float>(host->file_splat_count()),
                              framing.aabb_min[0],
                              framing.aabb_min[1],
                              framing.aabb_min[2],
                              framing.aabb_max[0],
                              framing.aabb_max[1],
                              framing.aabb_max[2]};
    jfloatArray out = env->NewFloatArray(25);
    env->SetFloatArrayRegion(out, 0, 25, values);
    return out;
}

JNIEXPORT jboolean JNICALL Java_com_pocketsplat_app_SplatEngine_nativeSetSurface(JNIEnv* env, jobject,
                                                                                 jlong handle,
                                                                                 jobject surface) {
    ANativeWindow* window = surface != nullptr ? ANativeWindow_fromSurface(env, surface) : nullptr;
    const splatcore::Status status = host_of(handle)->set_surface(window);
    if (!status.ok()) log_failure("set surface", status);
    return status.ok() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeSetCameraPose(
    JNIEnv*, jobject, jlong handle, jfloat ex, jfloat ey, jfloat ez, jfloat qw, jfloat qx, jfloat qy,
    jfloat qz, jfloat fov_rad) {
    const float eye[3] = {ex, ey, ez};
    const float orientation[4] = {qw, qx, qy, qz};
    host_of(handle)->set_camera_pose(eye, orientation, fov_rad);
}

// Depth pick at a point of the view (0..1, y down) for the double-tap pivot.
JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeRequestPick(JNIEnv*, jobject, jlong handle,
                                                                              jfloat u, jfloat v) {
    host_of(handle)->request_pick(u, v);
}

// null = no result yet (keep drawing frames) or nothing requested; [x, y, z] = hit; [] = miss.
JNIEXPORT jfloatArray JNICALL Java_com_pocketsplat_app_SplatEngine_nativeTakePick(JNIEnv* env, jobject,
                                                                                  jlong handle) {
    float world[3];
    const auto result = host_of(handle)->take_pick(world);
    if (result == splatrender::SplatRenderer::PickResult::kHit) {
        jfloatArray out = env->NewFloatArray(3);
        env->SetFloatArrayRegion(out, 0, 3, world);
        return out;
    }
    return result == splatrender::SplatRenderer::PickResult::kMiss ? env->NewFloatArray(0) : nullptr;
}

JNIEXPORT jboolean JNICALL Java_com_pocketsplat_app_SplatEngine_nativeRender(JNIEnv*, jobject, jlong handle) {
    return host_of(handle)->render() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeSetAdaptive(JNIEnv*, jobject, jlong handle,
                                                                              jboolean on) {
    host_of(handle)->set_adaptive_quality(on == JNI_TRUE);
}

JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeSetCoverageStrength(JNIEnv*, jobject,
                                                                                      jlong handle,
                                                                                      jfloat strength) {
    host_of(handle)->set_coverage_strength(strength);
}

JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeSetBackgroundColor(JNIEnv*, jobject,
                                                                                     jlong handle,
                                                                                     jfloat r, jfloat g,
                                                                                     jfloat b) {
    host_of(handle)->set_background_color(r, g, b);
}

JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeSetStatsEnabled(JNIEnv*, jobject,
                                                                                  jlong handle,
                                                                                  jboolean enabled) {
    host_of(handle)->set_stats_enabled(enabled == JNI_TRUE);
}

JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeSetPointSizeScale(JNIEnv*, jobject,
                                                                                    jlong handle,
                                                                                    jfloat scale) {
    host_of(handle)->set_point_size_scale(scale);
}

// [isPointCloud (1/0), srcCx, srcCy, srcCz, swapFlipYz (1/0), pointRadiusM]
JNIEXPORT jfloatArray JNICALL Java_com_pocketsplat_app_SplatEngine_nativeGetPointCloudInfo(JNIEnv* env,
                                                                                           jobject,
                                                                                           jlong handle) {
    const pocketsplat::AndroidHost* host = host_of(handle);
    float center[3] = {0.0f, 0.0f, 0.0f};
    host->point_cloud_src_center(center);
    const float values[6] = {
        host->is_point_cloud() ? 1.0f : 0.0f,
        center[0],
        center[1],
        center[2],
        host->point_cloud_swap_flip_yz() ? 1.0f : 0.0f,
        host->point_cloud_point_radius_m(),
    };
    jfloatArray out = env->NewFloatArray(6);
    env->SetFloatArrayRegion(out, 0, 6, values);
    return out;
}

// Lock-free atomic read safe from any thread.
JNIEXPORT jfloat JNICALL Java_com_pocketsplat_app_SplatEngine_nativeGetRenderScale(JNIEnv*, jobject,
                                                                                   jlong handle) {
    return host_of(handle)->render_scale();
}

JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeSetQualityParams(JNIEnv*, jobject,
                                                                                   jlong handle,
                                                                                   jint key_bits,
                                                                                   jfloat min_contribution) {
    host_of(handle)->set_quality_params(key_bits, min_contribution);
}

// Testing only (ADR-0018): segment size for scenes opened from now on; 0 = the device's own.
JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeSetSegmentSplats(JNIEnv*, jobject,
                                                                                   jlong handle,
                                                                                   jint splats) {
    host_of(handle)->set_segment_splats(splats > 0 ? static_cast<std::uint32_t>(splats) : 0u);
}

// About once a second while resumed; true = the quality rung changed (redraw).
JNIEXPORT jboolean JNICALL Java_com_pocketsplat_app_SplatEngine_nativeThermalTick(JNIEnv*, jobject,
                                                                                  jlong handle) {
    return host_of(handle)->thermal_tick() ? JNI_TRUE : JNI_FALSE;
}

// Rate interactive frames are paced at; 0 = free-running (bench).
JNIEXPORT jfloat JNICALL Java_com_pocketsplat_app_SplatEngine_nativeTargetFps(JNIEnv*, jobject,
                                                                              jlong handle) {
    return host_of(handle)->interactive_target_fps();
}

JNIEXPORT jboolean JNICALL Java_com_pocketsplat_app_SplatEngine_nativeStartTrace(JNIEnv* env, jobject,
                                                                                 jlong handle, jstring path) {
    const splatcore::Status status = host_of(handle)->start_trace(to_string(env, path));
    if (!status.ok()) log_failure("start trace", status);
    return status.ok() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeFlushTrace(JNIEnv*, jobject, jlong handle) {
    host_of(handle)->flush_trace();
}

JNIEXPORT jboolean JNICALL Java_com_pocketsplat_app_SplatEngine_nativeStartBench(
    JNIEnv* env, jobject, jlong handle, jstring csv_path, jstring meta, jstring scene_name, jint key_bits,
    jfloat min_contribution, jfloat target_fps, jint draw_mode, jboolean controller, jboolean vote_fps,
    jboolean home_swing) {
    pocketsplat::AndroidHost::BenchConfig config;
    config.csv_path = to_string(env, csv_path);
    config.meta = to_string(env, meta);
    config.scene_name = to_string(env, scene_name);
    config.key_bits = key_bits;
    config.min_contribution = min_contribution;
    config.target_fps = target_fps;
    config.draw_mode = draw_mode;
    config.controller = controller == JNI_TRUE;
    config.vote_fps = vote_fps == JNI_TRUE;
    config.home_swing = home_swing == JNI_TRUE;
    const splatcore::Status status = host_of(handle)->start_bench(config);
    if (!status.ok()) log_failure("start bench", status);
    return status.ok() ? JNI_TRUE : JNI_FALSE;
}

// Writes the CSV; returns the one-line summary, or "" if nothing was recorded.
JNIEXPORT jstring JNICALL Java_com_pocketsplat_app_SplatEngine_nativeStopBench(JNIEnv* env, jobject,
                                                                               jlong handle) {
    return env->NewStringUTF(host_of(handle)->stop_bench().c_str());
}

// Header-only probe: [splat count, SH degree, file bytes], or null when the file is not a
// loadable scene (the reason goes to logcat). Safe from any thread; touches no AndroidHost.
JNIEXPORT jlongArray JNICALL Java_com_pocketsplat_app_SplatEngine_nativeProbeScene(JNIEnv* env, jobject,
                                                                                   jstring path) {
    const splatcore::Result<splatcore::SceneProbe> probe = splatcore::probe_scene(to_string(env, path));
    if (!probe.ok()) {
        __android_log_print(ANDROID_LOG_ERROR, "PocketSplat", "probe: %s", probe.error().c_str());
        return nullptr;
    }
    const jlong values[3] = {static_cast<jlong>(probe.value().count),
                             static_cast<jlong>(probe.value().sh_degree),
                             static_cast<jlong>(probe.value().file_bytes)};
    jlongArray out = env->NewLongArray(3);
    env->SetLongArrayRegion(out, 0, 3, values);
    return out;
}

// Full import pipeline (splatcore::import_scene), synchronous on the calling thread. Returns ""
// on success (the cleaning report goes to logcat) or the error message; "import cancelled" after
// nativeImportCancel. max_splats <= 0 disables the budget prune. sh1_palette > 0 trains an SH1
// palette of that many entries for an SH 1 scene (pack v3, Phase 8); 0 = direct SH1.
JNIEXPORT jstring JNICALL Java_com_pocketsplat_app_SplatEngine_nativeImportScene(
    JNIEnv* env, jobject, jstring src, jstring dst, jint sh_target, jboolean deep_clean, jlong max_splats,
    jint sh1_palette) {
    bool expected = false;
    if (!g_import_active.compare_exchange_strong(expected, true)) {
        return env->NewStringUTF("an import is already running");
    }
    g_import_cancel.store(false);
    splatcore::ImportOptions options;
    options.sh_target = static_cast<int>(sh_target);
    options.deep_clean = deep_clean == JNI_TRUE;
    options.max_splats = max_splats > 0 ? static_cast<std::size_t>(max_splats) : 0;
    // The source must fit half of MemAvailable at the import's measured peak per input splat
    // (scene_import.h), the share the scene-open limit uses (ADR-0018); the fixed 8 M default only
    // when /proc/meminfo is unreadable. S24U at 3.7 GB MemAvailable: ~10.9 M splats.
    if (const std::uint64_t available = pocketsplat::mem_available_bytes(); available > 0) {
        options.refuse_above = splatcore::import_limit_for_memory(available / 2);
    }
    __android_log_print(ANDROID_LOG_INFO, "PocketSplat", "import limit %llu splats (MemAvailable %llu MB)",
                        static_cast<unsigned long long>(options.refuse_above),
                        static_cast<unsigned long long>(pocketsplat::mem_available_bytes() >> 20));
    // Stage timings for logcat ("import timing"): scripted imports (bench) read them from there.
    using Clock = std::chrono::steady_clock;
    const Clock::time_point import_start = Clock::now();
    std::vector<std::pair<int, Clock::time_point>> marks;
    options.progress = [&marks](splatcore::ImportStage stage) {
        marks.emplace_back(static_cast<int>(stage), Clock::now());
        g_import_stage.store(static_cast<int>(stage));
        return !g_import_cancel.load();
    };
    // < 0: palette size by the imported splat count (ADR-0017 amendment, docs/palette-size.md).
    options.sh1_palette = sh1_palette < 0   ? splatcore::kSh1PaletteByCount
                          : sh1_palette > 0 ? static_cast<std::uint32_t>(sh1_palette)
                                            : 0u;
    // Bench toggle (Phase 10 threshold check): debug.pocketsplat.palette_entries=N trains N entries
    // whatever the count, for imports that ask for a palette at all.
    if (const std::string k_prop = system_property("debug.pocketsplat.palette_entries");
        !k_prop.empty() && options.sh1_palette != 0) {
        options.sh1_palette = static_cast<std::uint32_t>(std::stoul(k_prop));
        __android_log_print(ANDROID_LOG_INFO, "PocketSplat", "import palette entries forced to %u",
                            options.sh1_palette);
    }
    pocketsplat::palette_assign_service().reset_counters();
    // Bench toggles (Phase 10): debug.pocketsplat.import_draw=0 stops drawing while the import runs;
    // debug.pocketsplat.gpu_min_pairs=N keeps palette calls under N pairs on the CPU.
    // Default 1e8 pairs: on the S24U the e-means batches of a 4.05 M import at 4,096 entries (6.7e7 pairs)
    // ran faster on the CPU, those of a 1 M import at 16,384 (1.3e8) on the GPU (S36, sh1-palette-research).
    constexpr unsigned long long kGpuMinPairsPerCall = 100'000'000ull;
    const std::string draw_prop = system_property("debug.pocketsplat.import_draw");
    const std::string pairs_prop = system_property("debug.pocketsplat.gpu_min_pairs");
    g_import_draw.store(draw_prop != "0");
    pocketsplat::palette_assign_service().set_min_pairs_per_call(
        pairs_prop.empty() ? kGpuMinPairsPerCall : std::stoull(pairs_prop));
    g_import_frames.store(0);
    g_import_running.store(true);
    options.palette_assigner = pocketsplat::palette_assign_service().hook();
    options.palette_progress = [](double share) {
        g_import_share.store(static_cast<float>(share));
        return !g_import_cancel.load();
    };
    const splatcore::Result<splatcore::ImportReport> report =
        splatcore::import_scene(to_string(env, src), to_string(env, dst), options);
    g_import_stage.store(-1);
    g_import_share.store(-1.0f);
    g_import_running.store(false);
    {
        static const char* const kStageNames[] = {"read", "clean", "sor", "pack", "write", "palette"};
        const Clock::time_point end = Clock::now();
        std::string line;
        for (std::size_t i = 0; i < marks.size(); ++i) {
            const Clock::time_point next = i + 1 < marks.size() ? marks[i + 1].second : end;
            const int s = marks[i].first;
            char part[48];
            std::snprintf(part, sizeof(part), "%s%s %.0f ms", line.empty() ? "" : ", ",
                          s >= 0 && s < 6 ? kStageNames[s] : "?",
                          std::chrono::duration<double, std::milli>(next - marks[i].second).count());
            line += part;
        }
        __android_log_print(ANDROID_LOG_INFO, "PocketSplat", "import timing: %s; total %.0f ms (%s)",
                            line.c_str(),
                            std::chrono::duration<double, std::milli>(end - import_start).count(),
                            report.ok() ? "ok" : report.error().c_str());
    }
    g_import_active.store(false);
    if (!report.ok()) {
        __android_log_print(ANDROID_LOG_ERROR, "PocketSplat", "import: %s", report.error().c_str());
        return env->NewStringUTF(report.error().c_str());
    }
    for (const splatcore::CleanOpStats& op : report.value().ops) {
        __android_log_print(ANDROID_LOG_INFO, "PocketSplat", "import op %s: in %zu, affected %zu (%s)",
                            op.op.c_str(), op.input_count, op.removed, op.params.c_str());
    }
    __android_log_print(ANDROID_LOG_INFO, "PocketSplat", "import done: %llu -> %u splats, SH %d",
                        static_cast<unsigned long long>(report.value().input_count), report.value().count,
                        report.value().sh_degree);
    if (report.value().palette_count != 0) {
        const splatcore::PaletteStats& p = report.value().palette;
        __android_log_print(
            ANDROID_LOG_INFO, "PocketSplat",
            "import palette: %u entries, e-means %u epochs, mse %.6g, dead %u, train %.0f ms, "
            "train + assign %.0f ms",
            report.value().palette_count, p.epochs_run, p.mse, p.dead, p.train_ms, p.wall_ms);
        const splatrender::PaletteAssignService& gpu = pocketsplat::palette_assign_service();
        const std::string note = gpu.note();
        __android_log_print(ANDROID_LOG_INFO, "PocketSplat",
                            "import palette gpu: %llu calls on the GPU (gpu %.0f ms, wall %.0f ms), %llu on "
                            "the CPU (%llu below %s "
                            "pairs), frames drawn during the import %llu, draw %d%s%s",
                            static_cast<unsigned long long>(gpu.gpu_calls()), gpu.gpu_ms(), gpu.wall_ms(),
                            static_cast<unsigned long long>(gpu.declined_calls()),
                            static_cast<unsigned long long>(gpu.small_calls()),
                            pairs_prop.empty() ? "1e8 (default)" : pairs_prop.c_str(), g_import_frames.load(),
                            g_import_draw.load() ? 1 : 0, note.empty() ? "" : " - ", note.c_str());
    }
    return env->NewStringUTF("");
}

// Backside info for a scene (ADR-0015): writes <scene stem>.pscov next to `scene` from capture
// camera files (source 0: cameras.json, transforms.json, or COLMAP cameras + images) or from
// virtual cameras for a scene type (1 room, 2 object; `camera_files` ignored). Runs on a
// background thread. Returns "ok: <summary>" or the error.
JNIEXPORT jstring JNICALL Java_com_pocketsplat_app_SplatEngine_nativeComputeCoverage(
    JNIEnv* env, jobject, jstring scene, jint source, jobjectArray camera_files) {
    const auto start = std::chrono::steady_clock::now();
    const std::string path = to_string(env, scene);
    splatcore::Result<splatcore::GpuPack> pack = splatcore::load_scene_pack(path, 0);
    if (!pack) return env->NewStringUTF(pack.error().c_str());
    std::vector<splatcore::CaptureFile> files;
    const jsize n = camera_files != nullptr ? env->GetArrayLength(camera_files) : 0;
    for (jsize i = 0; i < n; ++i) {
        auto* item = static_cast<jstring>(env->GetObjectArrayElement(camera_files, i));
        splatcore::CaptureFile f;
        const std::string file_path = to_string(env, item);
        env->DeleteLocalRef(item);
        f.name = file_path.substr(file_path.find_last_of('/') + 1);
        std::ifstream in(file_path, std::ios::binary);
        if (!in) return env->NewStringUTF(("cannot read " + f.name).c_str());
        f.bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        files.push_back(std::move(f));
    }
    const auto kind = static_cast<splatcore::CaptureSource>(std::clamp(static_cast<int>(source), 0, 2));
    splatcore::Result<splatcore::CoverageSidecar> sidecar =
        splatcore::make_coverage_sidecar(pack.value(), kind, files);
    if (!sidecar) {
        __android_log_print(ANDROID_LOG_ERROR, "PocketSplat", "coverage: %s", sidecar.error().c_str());
        return env->NewStringUTF(sidecar.error().c_str());
    }
    const std::string out_path = path.substr(0, path.find_last_of('.')) + ".pscov";
    const std::string tmp = out_path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(sidecar.value().bytes.data()),
                  static_cast<std::streamsize>(sidecar.value().bytes.size()));
        if (!out.flush()) return env->NewStringUTF("cannot write the backside file");
    }
    if (std::rename(tmp.c_str(), out_path.c_str()) != 0)
        return env->NewStringUTF("cannot write the backside file");
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const char* what = kind == splatcore::CaptureSource::kCameras ? "capture cameras"
                       : kind == splatcore::CaptureSource::kRoom  ? "virtual cameras (room)"
                                                                  : "virtual cameras (object)";
    char summary[160];
    std::snprintf(summary, sizeof(summary), "ok: %zu %s, they see %.0f %% of the scene, %.1f s",
                  sidecar.value().cameras, what, 100.0 * sidecar.value().fit, seconds);
    __android_log_print(ANDROID_LOG_INFO, "PocketSplat", "coverage %s: %s", out_path.c_str(), summary);
    return env->NewStringUTF(summary);
}

// Stage of the running import as an ImportStage ordinal (0 read, 1 clean, 2 SOR, 3 pack,
// 4 write, 5 SH1 palette), or -1 when no import is running. Safe from any thread.
JNIEXPORT jint JNICALL Java_com_pocketsplat_app_SplatEngine_nativeImportStage(JNIEnv*, jobject) {
    return g_import_stage.load();
}

// Share of the palette stage done (0..1), or -1 outside it. Safe from any thread.
JNIEXPORT jfloat JNICALL Java_com_pocketsplat_app_SplatEngine_nativeImportShare(JNIEnv*, jobject) {
    return g_import_share.load();
}

// Asks the running import to stop at its next stage boundary (the long ops themselves finish).
JNIEXPORT void JNICALL Java_com_pocketsplat_app_SplatEngine_nativeImportCancel(JNIEnv*, jobject) {
    g_import_cancel.store(true);
}

// [gpu ms, cull ms, preprocess ms, prepare+sort ms, draw ms, visible, visible chunks, frames,
//  contribution threshold px, adaptive-quality rung (-1 = off), visible splats not drawn (clipped),
//  clip guard floor px (0 = inactive), render_scale (lossless adaptive scale, default 0.85)]
JNIEXPORT jfloatArray JNICALL Java_com_pocketsplat_app_SplatEngine_nativeGetStats(JNIEnv* env, jobject,
                                                                                  jlong handle) {
    const pocketsplat::AndroidHost::Stats& stats = host_of(handle)->stats();
    const float values[13] = {stats.gpu_ms.load(std::memory_order_relaxed),
                              stats.cull_ms.load(std::memory_order_relaxed),
                              stats.preprocess_ms.load(std::memory_order_relaxed),
                              stats.sort_ms.load(std::memory_order_relaxed),
                              stats.draw_ms.load(std::memory_order_relaxed),
                              static_cast<float>(stats.visible.load(std::memory_order_relaxed)),
                              static_cast<float>(stats.visible_chunks.load(std::memory_order_relaxed)),
                              static_cast<float>(stats.frames.load(std::memory_order_relaxed)),
                              stats.min_contribution.load(std::memory_order_relaxed),
                              static_cast<float>(stats.rung.load(std::memory_order_relaxed)),
                              static_cast<float>(stats.clipped.load(std::memory_order_relaxed)),
                              stats.clip_floor.load(std::memory_order_relaxed),
                              stats.render_scale.load(std::memory_order_relaxed)};
    jfloatArray out = env->NewFloatArray(13);
    env->SetFloatArrayRegion(out, 0, 13, values);
    return out;
}

// Cross-vendor conformance probe (Phase 12, splatrender::run_probe) on its own Vulkan device:
// progress to logcat ("conformance: ..."), one PNG per render into `out_dir`, the JSON report
// returned. `scene` may be empty (synthetic scenes only). Blocks for the whole run (seconds).
JNIEXPORT jstring JNICALL Java_com_pocketsplat_app_SplatEngine_nativeRunProbe(JNIEnv* env, jobject,
                                                                              jstring scene, jstring out_dir,
                                                                              jstring host) {
    splatrender::ProbeOptions options;
    options.scene_path = to_string(env, scene);
    options.host = to_string(env, host);
    const std::string dir = to_string(env, out_dir);
    options.log = [](const std::string& line) {
        __android_log_print(ANDROID_LOG_INFO, "PocketSplat", "conformance: %s", line.c_str());
    };
    options.image = [&dir](const std::string& name, const std::vector<std::uint8_t>& png) {
        std::ofstream file(dir + "/" + name + ".png", std::ios::binary);
        file.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
        if (!file)
            __android_log_print(ANDROID_LOG_ERROR, "PocketSplat", "conformance: cannot write %s.png",
                                name.c_str());
    };
    const splatrender::ProbeResult result = splatrender::run_probe(options);
    return env->NewStringUTF(result.json.c_str());
}

}  // extern "C"
