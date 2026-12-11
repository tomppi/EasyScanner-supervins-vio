#include "splatcore/conformance_scenes.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace splatcore {
namespace {

// FNV-1a 64 over every array of a cloud, bit patterns of the floats.
std::uint64_t cloud_hash(const SplatCloud& cloud) {
    std::uint64_t h = 0xCBF29CE484222325ull;
    for (const std::vector<float>* array :
         {&cloud.positions, &cloud.log_scales, &cloud.rotations, &cloud.opacities, &cloud.dc, &cloud.sh}) {
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(array->data());
        for (std::size_t i = 0; i < array->size() * sizeof(float); ++i) {
            h ^= bytes[i];
            h *= 0x100000001B3ull;
        }
    }
    return h;
}

TEST(ConformanceScenes, ChiralSceneMatchesTheScriptScene) {
    const SplatCloud cloud = make_chiral_scene();
    ASSERT_TRUE(cloud.valid_sizes());
    ASSERT_EQ(cloud.count, 5u);
    EXPECT_EQ(cloud.sh_degree, 0);
    // Central streak: log(0.25) major axis, quaternion rotating +x onto +x+y.
    EXPECT_NEAR(cloud.log_scales[0], std::log(0.25f), 1e-6f);
    EXPECT_NEAR(cloud.rotations[0] * cloud.rotations[0] - cloud.rotations[3] * cloud.rotations[3],
                std::cos(0.7853982f), 1e-6f);
    Result<GpuPack> pack = pack_synthetic(cloud);
    ASSERT_TRUE(pack);
    EXPECT_EQ(pack.value().header.count, 5u);
}

TEST(ConformanceScenes, OverlapSceneIsInsideTheCubeAndDeterministic) {
    const SplatCloud a = make_overlap_scene(4096, 1);
    const SplatCloud b = make_overlap_scene(4096, 1);
    const SplatCloud c = make_overlap_scene(4096, 2);
    ASSERT_TRUE(a.valid_sizes());
    EXPECT_EQ(a.sh_degree, 1);
    EXPECT_EQ(a.positions, b.positions);
    EXPECT_EQ(a.sh, b.sh);
    EXPECT_NE(a.positions, c.positions);
    for (const float p : a.positions) {
        EXPECT_GE(p, -1.0f);
        EXPECT_LT(p, 1.0f);
    }
    for (std::size_t i = 0; i < a.count; ++i) {
        const float* q = &a.rotations[4 * i];
        EXPECT_NEAR(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3], 1.0f, 1e-5f);
    }
}

// The probe compares images across GPUs, so every platform must generate the same splats: the
// generators use only IEEE-exact arithmetic (+ - * / sqrt), so their output is pinned bit for bit
// (MSVC, gcc in CI, the NDK's clang). The packs are not: build_pack's sigmoid and chunk bounds
// call std::exp, which C libraries round differently in the last bit (docs/cross-vendor.md).
TEST(ConformanceScenes, GeneratedSplatsArePinned) {
    EXPECT_EQ(cloud_hash(make_chiral_scene()), 11859416823249425416ull);
    EXPECT_EQ(cloud_hash(make_overlap_scene(200'000, 1)), 7993362757102038792ull);
    Result<GpuPack> overlap = pack_synthetic(make_overlap_scene(200'000, 1));
    ASSERT_TRUE(overlap);
    EXPECT_EQ(overlap.value().header.count, 200'000u);
}

}  // namespace
}  // namespace splatcore
