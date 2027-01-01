#pragma once

#include <atomic>
#include <filesystem>
#include <optional>

#include "splatcore/home_view.h"
#include "splatcore/pack.h"
#include "splatcore/result.h"

namespace splatcore {

// Peeks only the PLY header (up to 64 KB) and returns true when the file is a .ply with x, y, z
// vertex properties and without 3DGS properties (f_dc_0, or both opacity and scale_0).
bool is_plain_point_cloud_ply(const std::filesystem::path& path);

// Loads 100% of finite vertices from a binary little-endian or ASCII point-cloud PLY into a
// Morton-ordered PointCloudPack in upright RUB world coordinates (Z-up -> Y-up via
// (x - cx, +(z - cz), -(y - cy))), with per-256-point chunk AABBs for frustum culling.
Result<PointCloudPack> load_point_cloud_ply(const std::filesystem::path& path,
                                            const std::atomic<bool>* cancel = nullptr);

// Loads a scene file into a GPU pack, dispatching on the extension: .pspk streams directly;
// .ply (RDF assumed), .splat (RDF assumed), and .spz go through splatcore IO with SH truncation
// to sh_target (0 or 1, applied only when the input degree exceeds it) and a fused Morton-order
// pack build. This is the one 3DGS load path shared by every renderer host (desktop GLFW, Android).
Result<GpuPack> load_scene_pack(const std::filesystem::path& path, int sh_target,
                                const std::atomic<bool>* cancel = nullptr);

// Default-camera framing box of the packed positions (per-axis 5th-95th percentile): captures
// often carry background splats hundreds of units out, so the raw AABB over-frames the content.
struct SceneFraming {
    float target[3] = {0.0f, 0.0f, 0.0f};       // box center
    float diagonal = 1e-3f;                     // box diagonal, >= 1e-3
    float aabb_min[3] = {-0.5f, -0.5f, -0.5f};  // 5th-percentile min corner (RUB world)
    float aabb_max[3] = {0.5f, 0.5f, 0.5f};     // 95th-percentile max corner (RUB world)
};
SceneFraming robust_framing(const GpuPack& pack);
SceneFraming robust_framing(const PointCloudPack& pack);

struct LoadedScene {
    std::optional<GpuPack> splats;
    std::optional<PointCloudPack> point_cloud;
    SceneFraming framing;
    HomeView home;
    bool is_point_cloud() const { return point_cloud.has_value(); }
};

// Unified scene loader: dispatches plain point-cloud .ply files to load_point_cloud_ply and all
// other scene files (3DGS .ply, .spz, .pspk, .splat) to load_scene_pack.
Result<LoadedScene> load_scene_any(const std::filesystem::path& path, int sh_target,
                                   const std::atomic<bool>* cancel = nullptr);

}  // namespace splatcore
