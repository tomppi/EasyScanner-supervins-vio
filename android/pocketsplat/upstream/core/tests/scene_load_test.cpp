#include "splatcore/scene_load.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "splatcore/cleaning.h"
#include "splatcore/coords.h"
#include "splatcore/pack.h"
#include "splatcore/ply_io.h"
#include "splatcore/spz_io.h"

namespace splatcore {
namespace {

namespace fs = std::filesystem;

fs::path temp_file(const std::string& name) {
    return fs::temp_directory_path() / ("pocketsplat_sceneload_" + name);
}

void write_bytes(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(out.flush()) << path;
}

TEST(SceneLoad, IsPlainPointCloudPlyDetection) {
    const fs::path plain_bin = temp_file("detect_plain.ply");
    write_bytes(plain_bin,
                "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                "element face 1\nproperty list uchar int vertex_indices\nend_header\n");
    EXPECT_TRUE(is_plain_point_cloud_ply(plain_bin));
    fs::remove(plain_bin);

    // Plain PLY with opacity alone (no scale_0 and no f_dc_0) is still a plain point cloud.
    const fs::path plain_op = temp_file("detect_plain_opacity.ply");
    write_bytes(plain_op,
                "ply\r\nformat ascii 1.0\r\nelement vertex 1\r\n"
                "property float x\r\nproperty float y\r\nproperty float z\r\n"
                "property float opacity\r\nend_header\r\n0 0 0 1\r\n");
    EXPECT_TRUE(is_plain_point_cloud_ply(plain_op));
    fs::remove(plain_op);

    // 3DGS PLY with f_dc_0 -> false.
    const fs::path gs_fdc = temp_file("detect_3dgs_fdc.ply");
    write_bytes(gs_fdc,
                "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property float f_dc_0\nend_header\n");
    EXPECT_FALSE(is_plain_point_cloud_ply(gs_fdc));
    fs::remove(gs_fdc);

    // 3DGS PLY with both opacity and scale_0 -> false.
    const fs::path gs_ops = temp_file("detect_3dgs_ops.ply");
    write_bytes(gs_ops,
                "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property float opacity\nproperty float scale_0\nend_header\n");
    EXPECT_FALSE(is_plain_point_cloud_ply(gs_ops));
    fs::remove(gs_ops);

    // Non-.ply extension -> false even with PLY contents.
    const fs::path not_ply = temp_file("detect_plain.spz");
    write_bytes(not_ply,
                "ply\nformat ascii 1.0\nelement vertex 1\n"
                "property float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n");
    EXPECT_FALSE(is_plain_point_cloud_ply(not_ply));
    fs::remove(not_ply);
}

TEST(SceneLoad, LoadPointCloudPlyBinaryLeCoordsColorsChunksAndMultiThread) {
    // 20,000 vertices + 1 NaN vertex + trailing face element (ignored).
    const std::size_t finite_n = 20000;
    const std::size_t total_n = finite_n + 1;
    std::string data =
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment test scan\n"
        "element vertex " +
        std::to_string(total_n) +
        "\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "element face 1\n"
        "property list uchar int vertex_indices\n"
        "end_header\n";

    float raw_min[3] = {1e9f, 1e9f, 1e9f};
    float raw_max[3] = {-1e9f, -1e9f, -1e9f};
    for (std::size_t i = 0; i < finite_n; ++i) {
        const float x = 10.0f + static_cast<float>((i * 37) % 1000) * 0.002f;
        const float y = -5.0f + static_cast<float>((i * 53) % 1000) * 0.004f;
        const float z = 2.0f + static_cast<float>((i * 19) % 1000) * 0.006f;
        raw_min[0] = std::min(raw_min[0], x);
        raw_min[1] = std::min(raw_min[1], y);
        raw_min[2] = std::min(raw_min[2], z);
        raw_max[0] = std::max(raw_max[0], x);
        raw_max[1] = std::max(raw_max[1], y);
        raw_max[2] = std::max(raw_max[2], z);
        std::uint8_t rec[15];
        std::memcpy(rec + 0, &x, 4);
        std::memcpy(rec + 4, &y, 4);
        std::memcpy(rec + 8, &z, 4);
        rec[12] = static_cast<std::uint8_t>(i & 0xFFu);
        rec[13] = static_cast<std::uint8_t>((i >> 4) & 0xFFu);
        rec[14] = 180u;
        data.append(reinterpret_cast<const char*>(rec), sizeof(rec));
    }
    // Non-finite vertex (skipped cleanly).
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::uint8_t rec[15] = {};
        std::memcpy(rec, &nan, 4);
        data.append(reinterpret_cast<const char*>(rec), sizeof(rec));
    }
    // Dummy face record (must be ignored cleanly).
    const std::uint8_t face[13] = {3, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0};
    data.append(reinterpret_cast<const char*>(face), sizeof(face));

    const fs::path p = temp_file("bin_le.ply");
    write_bytes(p, data);

    Result<PointCloudPack> res = load_point_cloud_ply(p);
    fs::remove(p);
    ASSERT_TRUE(res.ok()) << res.error();
    const PointCloudPack& pc = res.value();
    EXPECT_EQ(pc.count, finite_n);
    EXPECT_EQ(pc.points.size(), finite_n);
    EXPECT_TRUE(pc.swap_flip_yz);
    EXPECT_GT(pc.point_radius_m, 0.0f);

    const float cx = 0.5f * (raw_min[0] + raw_max[0]);
    const float cy = 0.5f * (raw_min[1] + raw_max[1]);
    const float cz = 0.5f * (raw_min[2] + raw_max[2]);
    EXPECT_NEAR(pc.src_center[0], cx, 1e-5f);
    EXPECT_NEAR(pc.src_center[1], cy, 1e-5f);
    EXPECT_NEAR(pc.src_center[2], cz, 1e-5f);

    // RUB bounds match (x - cx, +(z - cz), -(y - cy)).
    EXPECT_NEAR(pc.aabb_min[0], raw_min[0] - cx, 1e-5f);
    EXPECT_NEAR(pc.aabb_max[0], raw_max[0] - cx, 1e-5f);
    EXPECT_NEAR(pc.aabb_min[1], raw_min[2] - cz, 1e-5f);
    EXPECT_NEAR(pc.aabb_max[1], raw_max[2] - cz, 1e-5f);
    EXPECT_NEAR(pc.aabb_min[2], -(raw_max[1] - cy), 1e-5f);
    EXPECT_NEAR(pc.aabb_max[2], -(raw_min[1] - cy), 1e-5f);

    ASSERT_EQ(pc.chunks.size(), pc.chunk_count() * 6u);
    for (std::size_t i = 0; i < pc.points.size(); ++i) {
        const PointCloudVertex& pt = pc.points[i];
        const float* ch = pc.chunks.data() + 6u * (i / kPackChunkSize);
        EXPECT_GE(pt.x, ch[0]);
        EXPECT_GE(pt.y, ch[1]);
        EXPECT_GE(pt.z, ch[2]);
        EXPECT_LE(pt.x, ch[3]);
        EXPECT_LE(pt.y, ch[4]);
        EXPECT_LE(pt.z, ch[5]);
        EXPECT_EQ(pt.rgba8 >> 24, 0xFFu);
        EXPECT_EQ((pt.rgba8 >> 16) & 0xFFu, 180u);
    }
}

TEST(SceneLoad, LoadPointCloudPlyBinaryDoubleAndSpecialColors) {
    // f64 xyz + f32 diffuse_red/green/blue
    {
        std::string data =
            "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
            "property double x\nproperty double y\nproperty double z\n"
            "property float diffuse_red\nproperty float diffuse_green\nproperty float diffuse_blue\n"
            "end_header\n";
        const double pts[2][3] = {{1.0, 2.0, 3.0}, {3.0, 6.0, 9.0}};
        const float rgb[2][3] = {{1.0f, 0.5f, 0.0f}, {0.0f, 1.0f, 0.25f}};
        for (int i = 0; i < 2; ++i) {
            data.append(reinterpret_cast<const char*>(pts[i]), sizeof(pts[i]));
            data.append(reinterpret_cast<const char*>(rgb[i]), sizeof(rgb[i]));
        }
        const fs::path p = temp_file("bin_f64_rgb.ply");
        write_bytes(p, data);
        Result<PointCloudPack> res = load_point_cloud_ply(p);
        fs::remove(p);
        ASSERT_TRUE(res.ok()) << res.error();
        ASSERT_EQ(res.value().count, 2u);
        // Verify exact transformed coords: center = (2, 4, 6)
        // pt 0 (1,2,3) -> (-1, -3, +2); pt 1 (3,6,9) -> (+1, +3, -2)
        bool saw_p0 = false, saw_p1 = false;
        for (const PointCloudVertex& v : res.value().points) {
            if (std::abs(v.x - (-1.0f)) < 1e-5f) {
                EXPECT_FLOAT_EQ(v.y, -3.0f);
                EXPECT_FLOAT_EQ(v.z, 2.0f);
                EXPECT_EQ(v.rgba8 & 0xFFu, 255u);
                EXPECT_EQ((v.rgba8 >> 8) & 0xFFu, 128u);
                EXPECT_EQ((v.rgba8 >> 16) & 0xFFu, 0u);
                saw_p0 = true;
            } else {
                EXPECT_FLOAT_EQ(v.x, 1.0f);
                EXPECT_FLOAT_EQ(v.y, 3.0f);
                EXPECT_FLOAT_EQ(v.z, -2.0f);
                EXPECT_EQ(v.rgba8 & 0xFFu, 0u);
                EXPECT_EQ((v.rgba8 >> 8) & 0xFFu, 255u);
                EXPECT_EQ((v.rgba8 >> 16) & 0xFFu, 64u);
                saw_p1 = true;
            }
        }
        EXPECT_TRUE(saw_p0 && saw_p1);
    }

    // No RGB, with intensity -> grayscale
    {
        std::string data =
            "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property ushort intensity\nend_header\n";
        const float xyz[3] = {1.0f, 2.0f, 3.0f};
        const std::uint16_t inten = 0x8000u;  // >> 8 -> 128
        data.append(reinterpret_cast<const char*>(xyz), sizeof(xyz));
        data.append(reinterpret_cast<const char*>(&inten), sizeof(inten));
        const fs::path p = temp_file("bin_intensity.ply");
        write_bytes(p, data);
        Result<PointCloudPack> res = load_point_cloud_ply(p);
        fs::remove(p);
        ASSERT_TRUE(res.ok()) << res.error();
        EXPECT_EQ(res.value().points[0].rgba8, 0xFF808080u);
    }

    // No RGB and no intensity -> default light clay (220, 224, 232, 255)
    {
        std::string data =
            "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
            "property float x\nproperty float y\nproperty float z\nend_header\n";
        const float xyz[3] = {0.0f, 0.0f, 0.0f};
        data.append(reinterpret_cast<const char*>(xyz), sizeof(xyz));
        const fs::path p = temp_file("bin_clay.ply");
        write_bytes(p, data);
        Result<PointCloudPack> res = load_point_cloud_ply(p);
        fs::remove(p);
        ASSERT_TRUE(res.ok()) << res.error();
        const std::uint32_t expected = 220u | (224u << 8) | (232u << 16) | (255u << 24);
        EXPECT_EQ(res.value().points[0].rgba8, expected);
    }
}

TEST(SceneLoad, LoadPointCloudPlyAsciiHandlesCrlfSciNotationAndFaces) {
    const std::string data =
        "ply\r\n"
        "format ascii 1.0\r\n"
        "element vertex 4\r\n"
        "property float x\r\n"
        "property float y\r\n"
        "property float z\r\n"
        "property float nx\r\n"
        "property uchar red\r\n"
        "property uchar green\r\n"
        "property uchar blue\r\n"
        "element face 1\r\n"
        "property list uchar int vertex_indices\r\n"
        "end_header\r\n"
        "  1.0e+0\t2.0  3.0  0.5  10 20 30\r\n"
        "3.0 6.0 9.0 0.5 250 128 64\r\n"
        "nan 0.0 0.0 0.0 1 2 3\r\n"
        "2.0 4.0 6.0 0.0 100 110 120\r\n"
        "3 0 1 2\r\n";

    const fs::path p = temp_file("ascii_scan.ply");
    write_bytes(p, data);
    Result<PointCloudPack> res = load_point_cloud_ply(p);
    fs::remove(p);
    ASSERT_TRUE(res.ok()) << res.error();
    const PointCloudPack& pc = res.value();
    ASSERT_EQ(pc.count, 3u);
    EXPECT_TRUE(pc.swap_flip_yz);
    EXPECT_FLOAT_EQ(pc.src_center[0], 2.0f);
    EXPECT_FLOAT_EQ(pc.src_center[1], 4.0f);
    EXPECT_FLOAT_EQ(pc.src_center[2], 6.0f);

    bool saw_mid = false;
    for (const PointCloudVertex& v : pc.points) {
        if (std::abs(v.x) < 1e-5f && std::abs(v.y) < 1e-5f && std::abs(v.z) < 1e-5f) {
            EXPECT_EQ(v.rgba8, 100u | (110u << 8) | (120u << 16) | (255u << 24));
            saw_mid = true;
        }
    }
    EXPECT_TRUE(saw_mid);
}

TEST(SceneLoad, LoadPointCloudPlyCancellation) {
    const fs::path p = temp_file("cancel_pc.ply");
    write_bytes(p, "ply\nformat ascii 1.0\nelement vertex 1\n"
                   "property float x\nproperty float y\nproperty float z\nend_header\n1 2 3\n");
    std::atomic<bool> cancel{true};
    Result<PointCloudPack> res = load_point_cloud_ply(p, &cancel);
    fs::remove(p);
    EXPECT_FALSE(res.ok());
}

TEST(SceneLoad, LoadSceneAnyDispatchesPointCloudAnd3dgsFormats) {
    // 1. Plain PLY -> point_cloud
    const fs::path pc_path = temp_file("any_pc.ply");
    write_bytes(pc_path,
                "ply\nformat ascii 1.0\nelement vertex 3\n"
                "property float x\nproperty float y\nproperty float z\nend_header\n"
                "0 0 0\n2 0 0\n0 2 2\n");
    Result<LoadedScene> loaded_pc = load_scene_any(pc_path, 1);
    fs::remove(pc_path);
    ASSERT_TRUE(loaded_pc.ok()) << loaded_pc.error();
    EXPECT_TRUE(loaded_pc.value().is_point_cloud());
    EXPECT_FALSE(loaded_pc.value().splats.has_value());
    EXPECT_EQ(loaded_pc.value().point_cloud->count, 3u);
    EXPECT_GT(loaded_pc.value().framing.diagonal, 0.0f);
    EXPECT_GT(loaded_pc.value().home.distance, 0.0f);

    // 2. 3DGS PLY -> splats
    SplatCloud cloud;
    cloud.resize(32, 1);
    for (std::size_t i = 0; i < 32; ++i) {
        const float fi = static_cast<float>(i);
        cloud.positions[3 * i + 0] = fi * 0.25f;
        cloud.positions[3 * i + 1] = -fi * 0.1f;
        cloud.positions[3 * i + 2] = fi * 0.2f;
        for (int c = 0; c < 3; ++c) {
            cloud.log_scales[3 * i + c] = -3.0f;
            cloud.dc[3 * i + c] = 0.2f;
        }
        cloud.opacities[i] = 2.0f;
        cloud.rotations[4 * i + 0] = 1.0f;
    }
    const fs::path gs_ply = temp_file("any_3dgs.ply");
    ASSERT_TRUE(write_ply(cloud, gs_ply).ok());
    Result<LoadedScene> loaded_gs = load_scene_any(gs_ply, 1);
    fs::remove(gs_ply);
    ASSERT_TRUE(loaded_gs.ok()) << loaded_gs.error();
    EXPECT_FALSE(loaded_gs.value().is_point_cloud());
    ASSERT_TRUE(loaded_gs.value().splats.has_value());
    EXPECT_EQ(loaded_gs.value().splats->header.count, 32u);
    EXPECT_EQ(loaded_gs.value().splats->header.sh_degree, 1u);

    // 3. .pspk -> streaming parse_pack_file
    const fs::path pspk_path = temp_file("any_scene.pspk");
    const std::vector<std::uint8_t> bytes = loaded_gs.value().splats->serialize();
    write_bytes(pspk_path, std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
    Result<LoadedScene> loaded_pspk = load_scene_any(pspk_path, 1);
    fs::remove(pspk_path);
    ASSERT_TRUE(loaded_pspk.ok()) << loaded_pspk.error();
    EXPECT_FALSE(loaded_pspk.value().is_point_cloud());
    EXPECT_EQ(loaded_pspk.value().splats->serialize(), bytes);

    // 4. .spz -> zero-copy read_spz
    const fs::path spz_path = temp_file("any_scene.spz");
    ASSERT_TRUE(write_spz(cloud, spz_path).ok());
    Result<LoadedScene> loaded_spz = load_scene_any(spz_path, 0);
    fs::remove(spz_path);
    ASSERT_TRUE(loaded_spz.ok()) << loaded_spz.error();
    EXPECT_FALSE(loaded_spz.value().is_point_cloud());
    EXPECT_EQ(loaded_spz.value().splats->header.count, 32u);
    EXPECT_EQ(loaded_spz.value().splats->header.sh_degree, 0u);
}

TEST(SceneLoad, RobustFramingStridedLargePointCloud) {
    PointCloudPack pc;
    pc.points.reserve(70000);
    for (std::size_t i = 0; i < 70000; ++i) {
        const float t = static_cast<float>(i) / 69999.0f;
        pc.points.push_back({-2.0f + 4.0f * t, -1.0f + 2.0f * t, 0.0f + 2.0f * t, 0xFFFFFFFFu});
    }
    pc.points[0].x = -1e6f;      // outlier
    pc.points[69999].x = 1e6f;   // outlier
    pc.count = static_cast<std::uint32_t>(pc.points.size());

    const SceneFraming f = robust_framing(pc);
    EXPECT_NEAR(f.target[0], 0.0f, 0.05f);
    EXPECT_NEAR(f.target[1], 0.0f, 0.05f);
    EXPECT_NEAR(f.target[2], 1.0f, 0.05f);
    EXPECT_GT(f.diagonal, 3.0f);
    EXPECT_LT(f.diagonal, 6.0f);
}

}  // namespace
}  // namespace splatcore
