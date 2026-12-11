#include "splatcore/scene_load.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

#include "splatcore/cleaning.h"
#include "splatcore/coords.h"
#include "splatcore/ply_io.h"
#include "splatcore/spz_io.h"

namespace splatcore {
namespace {

std::string lower_ext(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

// Reads antimatter15 32-byte binary `.splat` records (used for EasyScanner laser/fused clouds
// and converted point-cloud previews):
//   float pos[3], float scale[3] (linear), uint8 rgba[4], uint8 rot[4] ((q + 1) * 128, wxyz).
Result<SplatCloud> read_splat(const std::filesystem::path& path) {
    using R = Result<SplatCloud>;
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return R::failure("cannot open '" + path.string() + "'");
    const std::streamoff total_bytes = file.tellg();
    if (total_bytes < 32) return R::failure("empty .splat file '" + path.string() + "'");
    const std::size_t n = static_cast<std::size_t>(total_bytes) / 32u;
    std::vector<std::uint8_t> raw(n * 32u);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!file) return R::failure("read failed for '" + path.string() + "'");

    SplatCloud cloud;
    cloud.count = n;
    cloud.sh_degree = 0;
    cloud.positions.resize(n * 3u);
    cloud.log_scales.resize(n * 3u);
    cloud.rotations.resize(n * 4u);
    cloud.opacities.resize(n);
    cloud.dc.resize(n * 3u);

    constexpr float kInvC0 = 1.0f / kShC0;
    constexpr float kInv255 = 1.0f / 255.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t* p = raw.data() + i * 32u;
        float pos[3], sc[3];
        std::memcpy(pos, p, 12);
        std::memcpy(sc, p + 12, 12);
        cloud.positions[3 * i + 0] = std::isfinite(pos[0]) ? pos[0] : 0.0f;
        cloud.positions[3 * i + 1] = std::isfinite(pos[1]) ? pos[1] : 0.0f;
        cloud.positions[3 * i + 2] = std::isfinite(pos[2]) ? pos[2] : 0.0f;

        for (int k = 0; k < 3; ++k) {
            const float s = (std::isfinite(sc[k]) && sc[k] > 1e-6f) ? sc[k] : 1e-4f;
            cloud.log_scales[3 * i + static_cast<std::size_t>(k)] = std::log(s);
        }

        const float r = static_cast<float>(p[24]) * kInv255;
        const float g = static_cast<float>(p[25]) * kInv255;
        const float b = static_cast<float>(p[26]) * kInv255;
        const float a = std::clamp(static_cast<float>(p[27]) * kInv255, 1e-4f, 1.0f - 1e-4f);
        cloud.dc[3 * i + 0] = (r - 0.5f) * kInvC0;
        cloud.dc[3 * i + 1] = (g - 0.5f) * kInvC0;
        cloud.dc[3 * i + 2] = (b - 0.5f) * kInvC0;
        cloud.opacities[i] = std::log(a / (1.0f - a));

        float qw = (static_cast<float>(p[28]) - 128.0f) / 128.0f;
        float qx = (static_cast<float>(p[29]) - 128.0f) / 128.0f;
        float qy = (static_cast<float>(p[30]) - 128.0f) / 128.0f;
        float qz = (static_cast<float>(p[31]) - 128.0f) / 128.0f;
        const float qn = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (qn > 1e-5f) {
            qw /= qn;
            qx /= qn;
            qy /= qn;
            qz /= qn;
        } else {
            qw = 1.0f;
            qx = qy = qz = 0.0f;
        }
        cloud.rotations[4 * i + 0] = qw;
        cloud.rotations[4 * i + 1] = qx;
        cloud.rotations[4 * i + 2] = qy;
        cloud.rotations[4 * i + 3] = qz;
    }
    return R::success(std::move(cloud));
}

}  // namespace

Result<GpuPack> load_scene_pack(const std::filesystem::path& path, int sh_target) {
    using R = Result<GpuPack>;
    if (sh_target != 0 && sh_target != 1) {
        return R::failure("SH target must be 0 or 1, got " + std::to_string(sh_target));
    }
    const std::string ext = lower_ext(path);

    if (ext == ".pspk") {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) return R::failure("cannot open '" + path.string() + "'");
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(file.tellg()));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!file) return R::failure("read failed for '" + path.string() + "'");
        return parse_pack(bytes);
    }

    PlyReadOptions ply_options;  // keep only the target's SH bands while reading (ply_io.h)
    ply_options.max_sh_degree = sh_target;
    Result<SplatCloud> cloud = ext == ".spz"     ? read_spz(path)
                               : ext == ".splat" ? read_splat(path)
                                                 : read_ply(path, ply_options);
    if (!cloud) return R::failure(cloud.error());
    if (ext != ".spz") {
        // PLY and .splat interchange files carry RDF convention; runtime is RUB.
        convert_coordinates(cloud.value(), CoordSystem::kRdf, CoordSystem::kRub);
    }
    if (cloud.value().sh_degree > sh_target) {
        truncate_sh(cloud.value(), sh_target);
    }
    reorder_morton(cloud.value(), robust_aabb(cloud.value()));
    return build_pack(cloud.value());
}

SceneFraming robust_framing(const GpuPack& pack) {
    SceneFraming framing{{0.0f, 0.0f, 0.0f}, 1e-3f, {-0.5f, -0.5f, -0.5f}, {0.5f, 0.5f, 0.5f}};
    const std::size_t n = pack.header.count;
    if (n == 0) return framing;
    float lo[3] = {}, hi[3] = {};
    std::vector<float> axis(n);
    for (int c = 0; c < 3; ++c) {
        for (std::size_t i = 0; i < n; ++i) axis[i] = pack.positions[3 * i + static_cast<std::size_t>(c)];
        const std::size_t p_lo = n / 20, p_hi = n - 1 - n / 20;
        std::nth_element(axis.begin(), axis.begin() + static_cast<std::ptrdiff_t>(p_lo), axis.end());
        lo[c] = axis[p_lo];
        std::nth_element(axis.begin(), axis.begin() + static_cast<std::ptrdiff_t>(p_hi), axis.end());
        hi[c] = axis[p_hi];
        framing.aabb_min[c] = lo[c];
        framing.aabb_max[c] = hi[c];
        framing.target[c] = 0.5f * (lo[c] + hi[c]);
    }
    const float dx = hi[0] - lo[0], dy = hi[1] - lo[1], dz = hi[2] - lo[2];
    framing.diagonal = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-3f);
    return framing;
}

}  // namespace splatcore
