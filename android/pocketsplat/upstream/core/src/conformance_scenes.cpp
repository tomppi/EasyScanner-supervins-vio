#include "splatcore/conformance_scenes.h"

#include <cmath>

#include "splatcore/cleaning.h"

namespace splatcore {

namespace {

// SplitMix64 (Steele, Lea, Flood 2014): fixed output on every platform.
class Rng {
public:
    explicit Rng(std::uint64_t seed) : m_state(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (m_state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    // Uniform in [lo, hi): 24 random bits, exact in float.
    float uniform(float lo, float hi) {
        const float unit = static_cast<float>(next() >> 40) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * unit;
    }

private:
    std::uint64_t m_state;
};

}  // namespace

SplatCloud make_chiral_scene() {
    SplatCloud cloud;
    cloud.resize(5, 0);
    // Central splat: log-scales (major, minor, minor), major axis = local x rotated +45 deg about
    // +z (quaternion w = cos 22.5, z = sin 22.5) -> world +x+y.
    const float half_cos = 0.92387953f, half_sin = 0.38268343f;
    const float rows[5][14] = {
        {0.0f, 0.0f, 0.0f, 1.6f, 1.6f, 1.6f, 3.0f, -1.3862944f, -3.9120230f, -3.9120230f, half_cos, 0.0f,
         0.0f, half_sin},
        {-1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, -2.0f, -3.9120230f, -3.9120230f, -3.9120230f, 1.0f, 0.0f, 0.0f,
         0.0f},
        {-1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, -2.0f, -3.9120230f, -3.9120230f, -3.9120230f, 1.0f, 0.0f, 0.0f,
         0.0f},
        {1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, -2.0f, -3.9120230f, -3.9120230f, -3.9120230f, 1.0f, 0.0f, 0.0f,
         0.0f},
        {1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, -2.0f, -3.9120230f, -3.9120230f, -3.9120230f, 1.0f, 0.0f, 0.0f,
         0.0f},
    };
    for (std::size_t i = 0; i < 5; ++i) {
        const float* r = rows[i];
        for (std::size_t c = 0; c < 3; ++c) {
            cloud.positions[3 * i + c] = r[c];
            cloud.dc[3 * i + c] = r[3 + c];
            cloud.log_scales[3 * i + c] = r[7 + c];
        }
        cloud.opacities[i] = r[6];
        for (std::size_t c = 0; c < 4; ++c) cloud.rotations[4 * i + c] = r[10 + c];
    }
    return cloud;
}

SplatCloud make_overlap_scene(std::uint32_t count, std::uint64_t seed) {
    SplatCloud cloud;
    cloud.resize(count, 1);
    Rng rng(seed);
    const std::size_t sh_per_splat = 3 * static_cast<std::size_t>(sh_rest_coeffs(1));
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t c = 0; c < 3; ++c) {
            cloud.positions[3 * i + c] = rng.uniform(-1.0f, 1.0f);
            cloud.dc[3 * i + c] = rng.uniform(-1.6f, 1.6f);
            // Sizes from ~0.004 to ~0.05 (log-uniform), so a frame holds both needles and blobs.
            cloud.log_scales[3 * i + c] = rng.uniform(-5.5f, -3.0f);
        }
        cloud.opacities[i] = rng.uniform(-2.0f, 4.0f);  // logit: alpha ~0.12 .. ~0.98
        float q[4];
        float norm = 0.0f;
        for (float& v : q) {
            v = rng.uniform(-1.0f, 1.0f);
            norm += v * v;
        }
        norm = std::sqrt(norm > 1e-12f ? norm : 1.0f);
        for (std::size_t c = 0; c < 4; ++c) cloud.rotations[4 * i + c] = q[c] / norm;
        for (std::size_t k = 0; k < sh_per_splat; ++k)
            cloud.sh[sh_per_splat * i + k] = rng.uniform(-0.4f, 0.4f);
    }
    return cloud;
}

Result<GpuPack> pack_synthetic(SplatCloud cloud) {
    reorder_morton(cloud, robust_aabb(cloud));
    return build_pack(cloud);
}

}  // namespace splatcore
