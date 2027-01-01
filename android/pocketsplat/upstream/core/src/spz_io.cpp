#include "splatcore/spz_io.h"

#include <algorithm>
#include <cstring>
#include <string>

#include "load-spz.h"

namespace splatcore {

Result<SplatCloud> read_spz(const std::filesystem::path& path) {
    using R = Result<SplatCloud>;
    spz::UnpackOptions options;
    options.to = spz::CoordinateSystem::RUB;  // SPZ native; explicit no-op conversion
    spz::GaussianCloud gaussians = spz::loadSpz(path.string(), options);
    if (gaussians.numPoints <= 0) {
        // The library returns an empty cloud (and logs) on any failure; it cannot distinguish a
        // genuinely empty file, which we treat as an error too.
        return R::failure("cannot read SPZ '" + path.string() + "' (missing, corrupt, or empty)");
    }
    if (gaussians.shDegree < 0 || gaussians.shDegree > 3) {
        return R::failure("SPZ SH degree " + std::to_string(gaussians.shDegree) +
                          " is outside the supported range 0-3");
    }

    const std::size_t n = static_cast<std::size_t>(gaussians.numPoints);
    const std::size_t expected_sh = 3 * static_cast<std::size_t>(sh_rest_coeffs(gaussians.shDegree)) * n;
    if (gaussians.positions.size() != 3 * n || gaussians.scales.size() != 3 * n ||
        gaussians.rotations.size() != 4 * n || gaussians.alphas.size() != n ||
        gaussians.colors.size() != 3 * n || gaussians.sh.size() != expected_sh) {
        return R::failure("SPZ '" + path.string() + "' has inconsistent array sizes");
    }

    // Zero-copy steal of every array from spz::GaussianCloud (1x RAM instead of 2x for SH3):
    // same conventions on both sides (log scales, logit alphas, f_dc colors, coefficient-major SH
    // with channel fastest); only opacity clamping and quaternion (x,y,z,w)->(w,x,y,z) run in place.
    SplatCloud cloud;
    cloud.count = n;
    cloud.sh_degree = gaussians.shDegree;
    cloud.antialiased = gaussians.antialiased;
    cloud.positions = std::move(gaussians.positions);
    cloud.log_scales = std::move(gaussians.scales);
    cloud.opacities = std::move(gaussians.alphas);
    cloud.dc = std::move(gaussians.colors);
    cloud.sh = std::move(gaussians.sh);
    cloud.rotations = std::move(gaussians.rotations);
    // spz's invSigmoid returns +-inf for alphas that saturate the 8-bit encoding (byte 0 or 255).
    // Those are legitimate fully-transparent/fully-opaque splats, not garbage - clamp to a finite
    // logit far beyond the format's resolution (sigmoid(15) differs from 1 by ~3e-7).
    for (float& opacity : cloud.opacities) opacity = std::clamp(opacity, -15.0f, 15.0f);
    for (std::size_t i = 0; i < n; ++i) {
        float* q = cloud.rotations.data() + 4 * i;
        const float w = q[3];
        q[3] = q[2];
        q[2] = q[1];
        q[1] = q[0];
        q[0] = w;
    }
    return R::success(std::move(cloud));
}

Status write_spz(const SplatCloud& cloud, const std::filesystem::path& path) {
    if (cloud.sh_degree != 0 && cloud.sh_degree != 1) {
        return Status::failure("SPZ export supports SH degree 0 or 1 only, got degree " +
                               std::to_string(cloud.sh_degree) + " (truncate first)");
    }
    if (!cloud.valid_sizes()) return Status::failure("SplatCloud has inconsistent array sizes");

    spz::GaussianCloud gaussians;
    gaussians.numPoints = static_cast<int32_t>(cloud.count);
    gaussians.shDegree = cloud.sh_degree;
    gaussians.antialiased = cloud.antialiased;
    gaussians.positions = cloud.positions;
    gaussians.scales = cloud.log_scales;
    gaussians.alphas = cloud.opacities;
    gaussians.colors = cloud.dc;
    gaussians.sh = cloud.sh;
    gaussians.rotations.resize(4 * cloud.count);
    for (std::size_t i = 0; i < cloud.count; ++i) {
        gaussians.rotations[4 * i + 0] = cloud.rotations[4 * i + 1];
        gaussians.rotations[4 * i + 1] = cloud.rotations[4 * i + 2];
        gaussians.rotations[4 * i + 2] = cloud.rotations[4 * i + 3];
        gaussians.rotations[4 * i + 3] = cloud.rotations[4 * i + 0];
    }

    spz::PackOptions options;
    options.from = spz::CoordinateSystem::RUB;  // our clouds are RUB at export time; no conversion
    if (!spz::saveSpz(gaussians, options, path.string())) {
        return Status::failure("failed to write SPZ '" + path.string() + "'");
    }
    return Status::success();
}

}  // namespace splatcore
